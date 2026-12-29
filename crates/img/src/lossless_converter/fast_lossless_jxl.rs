//! Fast IMG direct pixel encoding for sources with proven lossless compression.
use super::{
    ConvertFlags, ConvertOptions, decode_avif_for_cjxl, ensure_avif_jxl_metadata_preservable,
    jpeg_encode_threads, run_image_process,
};
use anyhow::{Context, Result, ensure};
use foundation::ToolBuilder;
use foundation::image::format_detect::{FormatKind, detect_regular_file_format};
use foundation::image::modern_lossy_static::{PixelInput, StaticProbe, inspect_advanced_static};
use foundation::image::orientation::{
    PixelDiffResult, read_exif_orientation, verify_lossless_png_rasters,
};
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use tempfile::NamedTempFile;

fn scratch(suffix: &str) -> std::io::Result<NamedTempFile> {
    foundation::media_conversion_gate::delivery_named_tempfile_in_scratch_or_err(
        "fast_lossless_pixel_jxl",
        None,
        Some(suffix),
    )
}

fn png_header(path: &Path, source_png: bool) -> Result<(png::Info<'static>, bool)> {
    let mut options = png::DecodeOptions::default();
    options.set_ignore_text_chunk(true);
    options.set_skip_ancillary_crc_failures(false);
    let decoder = png::Decoder::new_with_options(BufReader::new(File::open(path)?), options);
    let mut info = decoder.read_info()?.info().clone();
    let mut recover_icc = false;
    // A permissive raster decoder may discard malformed ancillary color chunks,
    // notably a broken deflate stream in iCCP. Absence must be proven separately.
    let mut missing = None;
    let mut saw_idat = false;
    let mut saw_phys = false;
    foundation::image::png_validation::has_matching_chunk(path, |kind| {
        saw_idat |= kind == b"IDAT";
        missing = match kind {
            b"pHYs" if saw_phys || saw_idat || info.pixel_dims.is_none() => Some("pHYs"),
            b"pHYs" => {
                saw_phys = true;
                None
            }
            b"iCCP" if saw_idat => Some("iCCP (after image data)"),
            b"iCCP" if info.icc_profile.is_none() => {
                recover_icc = true;
                None
            }
            b"cICP" if info.coding_independent_code_points.is_none() => Some("cICP"),
            b"sRGB" if info.srgb.is_none() => Some("sRGB"),
            b"cHRM" if info.chrm_chunk.is_none() => Some("cHRM"),
            b"gAMA" if info.gama_chunk.is_none() => Some("gAMA"),
            b"mDCV" if info.mastering_display_color_volume.is_none() => Some("mDCV"),
            b"cLLI" if info.content_light_level.is_none() => Some("cLLI"),
            b"sBIT" if info.sbit.is_none() => Some("sBIT"),
            _ => None,
        };
        missing.is_some()
    })?;
    if let Some(field) = missing {
        anyhow::bail!("could not read declared PNG {field} field");
    }
    if recover_icc {
        ensure!(
            source_png && info.srgb.is_none(),
            "could not read declared PNG iCCP color field"
        );
        let profile = foundation::image::png_validation::icc_without_zlib_checksum(path)?.context(
            "could not read declared PNG iCCP (incomplete stream, bad checksum or decoder limit)",
        )?;
        info.icc_profile = Some(profile.into());
        tracing::info!(
            "Recovered complete RGB profile from CRC-verified PNG iCCP without Adler-32 footer"
        );
    }
    Ok((info, recover_icc))
}

// Compare the color transform to the local ColorSync reference. Creation time,
// creator signature, profile ID and descriptions do not define color. The original
// profile, including these fields, must still survive both independent reads.
#[cfg(target_os = "macos")]
fn color_transform_tags(profile: &[u8]) -> Option<std::collections::BTreeMap<&[u8], &[u8]>> {
    let word = |bytes: &[u8]| usize::try_from(u32::from_be_bytes(bytes.try_into().ok()?)).ok();
    let end = 132usize.checked_add(word(profile.get(128..132)?)?.checked_mul(12)?)?;
    let mut tags = std::collections::BTreeMap::new();
    for entry in profile.get(132..end)?.as_chunks::<12>().0 {
        let signature = &entry[..4];
        let offset = word(&entry[4..8])?;
        let length = word(&entry[8..])?;
        if offset < end || !offset.is_multiple_of(4) || length < 8 {
            return None;
        }
        let payload = profile.get(offset..)?.get(..length)?;
        let value = match signature {
            b"desc" | b"cprt" => &payload[..8],
            _ => payload,
        };
        if tags.insert(signature, value).is_some() {
            return None;
        }
    }
    Some(tags)
}

// A decoder may represent the same CICP declaration solely inside an ICC profile.
fn icc_cicp(profile: &[u8]) -> Option<[u8; 4]> {
    let word = |bytes: &[u8]| usize::try_from(u32::from_be_bytes(bytes.try_into().ok()?)).ok();
    if word(profile.get(..4)?)? != profile.len() || profile.get(36..40)? != b"acsp" {
        return None;
    }
    #[cfg(target_os = "macos")]
    for (path, primaries) in [
        ("/System/Library/ColorSync/Profiles/Display P3.icc", 12),
        ("/System/Library/ColorSync/Profiles/sRGB Profile.icc", 1),
    ] {
        if let Ok(reference) = fs::read(path)
            && profile.len() >= 132
            && reference.len() >= 132
            && reference[4..24] == profile[4..24]
            && reference[36..80] == profile[36..80]
            && reference[100..132] == profile[100..132]
            && let Some(tags) = color_transform_tags(&reference)
            && color_transform_tags(profile).as_ref() == Some(&tags)
        {
            return Some([primaries, 13, 0, 1]);
        }
    }
    let count = word(profile.get(128..132)?)?;
    let end = 132usize.checked_add(count.checked_mul(12)?)?;
    let mut tags = profile
        .get(132..end)?
        .as_chunks::<12>()
        .0
        .iter()
        .filter(|entry| &entry[..4] == b"cicp");
    let tag = tags.next()?;
    let offset = word(&tag[4..8])?;
    if tags.next().is_some() || offset < end || !offset.is_multiple_of(4) || word(&tag[8..])? != 12
    {
        return None;
    }
    let data = profile.get(offset..)?.get(..12)?;
    if &data[..8] != b"cicp\0\0\0\0" || data[11] > 1 {
        return None;
    }
    data[8..].try_into().ok()
}

fn png_cicp(cicp: png::CodingIndependentCodePoints) -> [u8; 4] {
    [
        cicp.color_primaries,
        cicp.transfer_function,
        cicp.matrix_coefficients,
        u8::from(cicp.is_video_full_range_image),
    ]
}

// The PNG reference keeps its native integer precision. avifdec uses its sample-transform
// aware 16-bit mode. dwebp exports all VP8L channels but omits the source ICC.
struct SourceRaster {
    path: PathBuf,
    _temp_png: Option<NamedTempFile>,
    color: png::Info<'static>,
    recovered_icc: bool,
}

// Some readers treat a reserved byte as alpha. Compare the decoder's RGB
// samples with the packed rows before using them as a deletion witness.
fn verify_bgrx(source: &Path, pixels: &image::DynamicImage) -> Result<()> {
    let mut file = BufReader::new(foundation::io_utils::open_regular_nofollow(source)?);
    let mut header = [0u8; 54];
    file.read_exact(&mut header)?;
    let width = u32::from_le_bytes(header[18..22].try_into()?);
    let height = i32::from_le_bytes(header[22..26].try_into()?);
    let rgb = pixels.as_rgb8().context("BGRX must decode as opaque RGB")?;
    ensure!(
        rgb.dimensions() == (width, height.unsigned_abs()),
        "BGRX geometry changed"
    );
    let width = usize::try_from(width)?;
    let mut row = vec![0; width.checked_mul(4).context("BGRX row too wide")?];
    for y in 0..rgb.height() {
        file.read_exact(&mut row)?;
        let line = if height > 0 { rgb.height() - 1 - y } else { y };
        let start = line as usize * width * 3;
        ensure!(
            row.as_chunks::<4>()
                .0
                .iter()
                .zip(rgb.as_raw()[start..].as_chunks::<3>().0)
                .all(|(bgrx, pixel)| *bgrx == [pixel[2], pixel[1], pixel[0], 0]),
            "BGRX samples or reserved bytes changed"
        );
    }
    ensure!(file.read(&mut [0])? == 0, "Unexpected trailing BGRX data");
    Ok(())
}

impl SourceRaster {
    fn read(source: &Path) -> Result<Self> {
        let format = detect_regular_file_format(source)?;
        let mut bmp_intent = None;
        let (path, temp) = match format {
            FormatKind::Png => (source.to_owned(), None),
            FormatKind::Gif | FormatKind::Bmp | FormatKind::Pnm | FormatKind::Tiff => {
                // Never use a decoder's first frame alone as evidence of a still.
                let StaticProbe::Admitted(_, Some(evidence)) =
                    inspect_advanced_static(source, format)?
                else {
                    anyhow::bail!(
                        "{format:?} requires one complete lossless raster without protected extensions"
                    );
                };
                if let PixelInput::BmpSrgb(intent) = evidence {
                    bmp_intent = Some(match intent {
                        1 => png::SrgbRenderingIntent::Saturation,
                        2 => png::SrgbRenderingIntent::RelativeColorimetric,
                        4 => png::SrgbRenderingIntent::Perceptual,
                        8 => png::SrgbRenderingIntent::AbsoluteColorimetric,
                        _ => anyhow::bail!("Unknown BMP rendering intent"),
                    });
                }
                let mut png = scratch(".png")?;
                let pixels = if format == FormatKind::Gif {
                    foundation::image_detection::open_lossless_gif_frame(source)?
                        .context("GIF canvas cannot be preserved")?
                } else {
                    foundation::image_detection::open_image_with_limits(source)?
                };
                if matches!(evidence, PixelInput::BmpBgrx) {
                    verify_bgrx(source, &pixels)?;
                }
                pixels.write_to(&mut png, image::ImageFormat::Png)?;
                (png.path().to_owned(), Some(png))
            }
            FormatKind::WebP => {
                let png = scratch(".png")?;
                let process = run_image_process(
                    foundation::image_builders::DwebpBuilder::new()
                        .input(source)
                        .output(png.path())
                        .build(),
                )?;
                ensure!(
                    process.status.success(),
                    "dwebp could not decode the lossless source: {}",
                    String::from_utf8_lossy(&process.stderr).trim()
                );
                (png.path().to_owned(), Some(png))
            }
            FormatKind::Avif => {
                ensure_avif_jxl_metadata_preservable(source)?;
                decode_avif_for_cjxl(source)?
            }
            _ => anyhow::bail!("unsupported lossless pixel source: {format:?}"),
        };
        let (mut color, recovered_icc) = match png_header(&path, format == FormatKind::Png) {
            Err(error)
                if format == FormatKind::Png && foundation::runtime_config::lossless_repair() =>
            {
                let Ok(copy) = foundation::image::png_validation::repair_profile_crc(source) else {
                    return Err(error);
                };
                return Self::with_repaired_profile(copy);
            }
            result => result?,
        };
        // An intermediate renderer's default DPI is not a source declaration.
        if format != FormatKind::Png {
            color.pixel_dims = None;
        }
        if let Some(intent) = bmp_intent {
            color.srgb = Some(intent);
        } else if format == FormatKind::WebP {
            use image::ImageDecoder;
            let mut decoder =
                image::codecs::webp::WebPDecoder::new(BufReader::new(File::open(source)?))?;
            color.icc_profile = decoder.icc_profile()?.map(Into::into);
        } else if format == FormatKind::Tiff
            && foundation::image_formats::tiff_family::declares_icc(source)?
        {
            use image::ImageDecoder;
            let mut decoder =
                image::codecs::tiff::TiffDecoder::new(BufReader::new(File::open(source)?))?;
            let profile = decoder
                .icc_profile()?
                .filter(|icc| !icc.is_empty())
                .context("TIFF ICC profile is unreadable")?;
            color.icc_profile = Some(profile.into());
        } else if format == FormatKind::Avif {
            let capture = run_image_process(
                foundation::ExiftoolBuilder::new()
                    .extract_icc_profile()
                    .input(source)
                    .build(),
            )?;
            ensure!(
                capture.status.success() && capture.stderr.is_empty(),
                "could not establish the original color profile"
            );
            if !capture.stdout.is_empty() {
                color.icc_profile = Some(capture.stdout.into());
            }
        }
        Ok(Self {
            path,
            _temp_png: temp,
            color,
            recovered_icc,
        })
    }

    fn with_repaired_profile(copy: NamedTempFile) -> Result<Self> {
        let (color, _) = png_header(copy.path(), false)?;
        ensure!(color.icc_profile.is_some(), "Missing repaired PNG profile");
        Ok(Self {
            path: copy.path().to_owned(),
            _temp_png: Some(copy),
            color,
            recovered_icc: true,
        })
    }

    fn check_color(
        &self,
        output: &png::Info<'_>,
        original_icc: Option<&Path>,
        codestream_cicp: Option<[u8; 4]>,
    ) -> Result<()> {
        let source = &self.color;
        if let Some(before) = source.pixel_dims {
            ensure!(
                output
                    .pixel_dims
                    .is_some_and(|after| (before.xppu, before.yppu, before.unit)
                        == (after.xppu, after.yppu, after.unit)),
                "JXL does not preserve PNG pHYs density or pixel aspect ratio"
            );
        }
        if let Some(profile) = source.icc_profile.as_deref() {
            ensure!(
                !profile.is_empty()
                    && fs::read(original_icc.context("missing JXL ICC witness")?)? == profile,
                "JXL original ICC profile differs from the source"
            );
            ensure!(
                !self.recovered_icc || output.icc_profile.as_deref() == Some(profile),
                "Decoded JXL did not retain the recovered PNG ICC profile"
            );
        }
        if let Some(cicp) = source.coding_independent_code_points {
            let expected = png_cicp(cicp);
            let decoded = output.coding_independent_code_points.map(png_cicp);
            // The original ICC witness was checked byte-for-byte above. Use its
            // tag only when the independently decoded PNG also carries those exact bytes.
            let profile = source
                .icc_profile
                .as_deref()
                .filter(|bytes| Some(*bytes) == output.icc_profile.as_deref())
                .and_then(icc_cicp);
            let evidence = [decoded, codestream_cicp, profile];
            ensure!(evidence.iter().any(Option::is_some), MissingCicpEvidence);
            ensure!(
                evidence.contains(&Some(expected))
                    && evidence.iter().flatten().all(|v| *v == expected)
                    && (!matches!(expected[1], 16 | 18) || codestream_cicp == Some(expected)),
                "JXL decoded color space does not match source CICP: source={expected:?}, decoded PNG={decoded:?}, JXL={codestream_cicp:?}, preserved ICC={profile:?}"
            );
        }
        if let Some(intent) = source.srgb {
            ensure!(
                output.srgb == Some(intent),
                "JXL sRGB rendering intent changed"
            );
        }
        ensure!(
            source
                .source_gamma
                .is_none_or(|g| output.source_gamma == Some(g))
                && source
                    .source_chromaticities
                    .is_none_or(|c| output.source_chromaticities == Some(c))
                && source
                    .mastering_display_color_volume
                    .is_none_or(|v| output.mastering_display_color_volume == Some(v))
                && source
                    .content_light_level
                    .is_none_or(|l| output.content_light_level == Some(l)),
            "JXL lost a source gamma, chromaticity or HDR declaration"
        );
        if source.icc_profile.is_none()
            && source.coding_independent_code_points.is_none()
            && source.chrm_chunk.is_none()
            && source.gama_chunk.is_none()
            && source.srgb.is_none()
        {
            ensure!(
                output.srgb.is_some(),
                "untagged source requires the default sRGB output"
            );
        }
        Ok(())
    }

    fn verify(&self, source: &Path, candidate: &Path) -> Result<()> {
        ensure!(
            detect_regular_file_format(candidate)? == FormatKind::Jxl,
            "expected a JXL candidate"
        );
        let cicp = foundation::image_formats::jxl::static_pixel_color_encoding(candidate)?;
        let decoded = scratch(".png")?;
        let icc = self
            .color
            .icc_profile
            .as_ref()
            .map(|_| scratch(".icc"))
            .transpose()?;
        let mut command = foundation::DjxlBuilder::new()
            .input(candidate)
            .output(decoded.path())
            .build();
        if let Some(icc) = &icc {
            command.arg("--orig_icc_out").arg(icc.path());
        }
        let process = run_image_process(command)?;
        ensure!(
            process.status.success(),
            "djxl pixel proof failed: {}",
            String::from_utf8_lossy(&process.stderr).trim()
        );
        self.check_color(
            &png_header(decoded.path(), false)?.0,
            icc.as_ref().map(NamedTempFile::path),
            cicp,
        )?;
        let proof = verify_lossless_png_rasters(source, &self.path, decoded.path())?;
        match proof {
            PixelDiffResult::Match => Ok(()),
            PixelDiffResult::Mismatch { channel, .. } => anyhow::bail!(
                "lossless source/JXL samples differ in RGBA channel {channel} (zero-based). Original retained."
            ),
            other => anyhow::bail!("Missing lossless JXL sample proof: {other:?}"),
        }
    }
}

#[derive(Debug)]
pub struct MissingCicpEvidence;

impl std::fmt::Display for MissingCicpEvidence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Missing independent color evidence for source CICP in JXL, decoded PNG and verified ICC. Original retained")
    }
}

impl std::error::Error for MissingCicpEvidence {}

/// Independently decode the source and the final JXL, checking displayed sample and color identity.
/// # Errors
/// Rejects unavailable, incomplete or different raster and color evidence.
pub fn verify_fast_lossless_jxl_pixels(source: &Path, output: &Path) -> Result<()> {
    SourceRaster::read(source)?.verify(source, output)
}

/// Compare complete file sizes after final metadata delivery; an empty file is never eligible.
#[must_use]
pub const fn fast_lossless_jxl_fits(source_bytes: u64, finalized_bytes: u64) -> bool {
    finalized_bytes > 0 && finalized_bytes < source_bytes
}

/// Encode the authoritative input raster at fixed d=0, exploring only compression effort.
///
/// `staged_output` is a private caller-owned staging path. Publication and the final
/// metadata-inclusive size decision belong to the delivery transaction.
/// Returns the source and candidate BLAKE3 identities after exact verification.
/// # Errors
/// Rejects unproven sources, encoder failures, drift, or a failed sample/color proof.
pub fn encode_fast_lossless_jxl(
    source: &Path,
    staged_output: &Path,
    options: &ConvertOptions,
) -> Result<(String, String)> {
    let before = foundation::common_utils::calculate_blake3_hash(source)?;
    let format = detect_regular_file_format(source)?;
    let (prepared, raster) = match inspect_advanced_static(source, format)? {
        StaticProbe::Admitted(_, Some(PixelInput::PngProfileCrc)) => {
            super::record_media_repair("png_profile_crc");
            let copy = foundation::image::png_validation::repair_profile_crc(source)?;
            (
                PixelInput::Original,
                SourceRaster::with_repaired_profile(copy)?,
            )
        }
        StaticProbe::Admitted(_, Some(input)) => (input, SourceRaster::read(source)?),
        _ => anyhow::bail!("source lacks static lossless evidence"),
    };
    if staged_output.try_exists()? {
        ensure!(
            fs::symlink_metadata(staged_output)?.file_type().is_file()
                && fs::metadata(staged_output)?.len() == 0,
            "lossless JXL staging must be empty"
        );
    }
    let orientation = read_exif_orientation(source)?;
    let mut icc = raster
        .color
        .icc_profile
        .as_ref()
        .map(|_| scratch(".icc"))
        .transpose()?;
    if let (Some(file), Some(profile)) = (&mut icc, raster.color.icc_profile.as_deref()) {
        file.write_all(profile)?;
    }
    // cjxl can reduce stored precision to sBIT even at d=0. Feed the full
    // decoded samples to preserve low bits and let metadata delivery carry sBIT.
    let mut pam = None;
    let mut space = None;
    if orientation != 1
        || icc.is_some()
        || raster.color.srgb.is_some()
        || raster.color.sbit.is_some()
    {
        let mut pixels = foundation::image_detection::open_image_with_limits(&raster.path)?;
        pixels.apply_orientation(
            image::metadata::Orientation::from_exif(orientation)
                .context("invalid source orientation")?,
        );
        if let Some(intent) = raster.color.srgb {
            let intent = match intent {
                png::SrgbRenderingIntent::Perceptual => "Per",
                png::SrgbRenderingIntent::RelativeColorimetric => "Rel",
                png::SrgbRenderingIntent::Saturation => "Sat",
                png::SrgbRenderingIntent::AbsoluteColorimetric => "Abs",
            };
            let model = if pixels.color().has_color() {
                "RGB_D65_SRG"
            } else {
                "Gra_D65"
            };
            space = Some(format!("{model}_{intent}_SRG"));
        }
        // A PAM carries no color declarations. Restore supported CICP spaces
        // when orienting a tagged PNG. The final codestream must still match.
        if space.is_none()
            && pixels.color().has_color()
            && let Some(cicp) = raster.color.coding_independent_code_points
            && cicp.matrix_coefficients == 0
            && cicp.is_video_full_range_image
        {
            space = match (cicp.color_primaries, cicp.transfer_function) {
                (1, 13) => Some("sRGB".to_owned()),
                (12, 13) => Some("DisplayP3".to_owned()),
                (9, 16) => Some("Rec2100PQ".to_owned()),
                (9, 18) => Some("Rec2100HLG".to_owned()),
                _ => None,
            };
        }
        let mut file = scratch(".pam")?;
        pixels.write_to(&mut file, image::ImageFormat::Pnm)?;
        pam = Some(file);
    }
    let input = match (&pam, &prepared) {
        (Some(file), _) | (None, PixelInput::NormalizedPng(file)) => file.path(),
        (None, _) => raster.path.as_path(),
    };
    let efforts = foundation::jxl_effort_policy::pixel_effort_candidates();
    let basis = foundation::jxl_effort_policy::JxlSizeBasis::for_conversion(options);
    let ((), effort) = foundation::jxl_effort_policy::run_effort_search_observed(
        source,
        staged_output,
        &efforts,
        basis,
        |effort, output| {
            let trial = foundation::candidate_trace::Trial::new("jxl", "pixel")
                .effort(effort)
                .distance(0.0);
            let mut encoder = foundation::CjxlBuilder::new();
            encoder
                .input(input)
                .output(output)
                .distance(0.0)
                .effort(effort)
                .threads(jpeg_encode_threads(options))
                .apple_compat(options.flags.contains(ConvertFlags::APPLE_COMPAT))
                .fixed_features(options.flags.contains(ConvertFlags::JXL_FIXED_FEATURES))
                .arg("--keep_invisible=1");
            if let Some(icc) = &icc {
                encoder.icc_profile(icc.path());
            } else if let Some(space) = &space {
                encoder.color_space(space);
            }
            let process = run_image_process(encoder.build())?;
            ensure!(
                process.status.success(),
                "cjxl d=0 effort {effort} failed: {}",
                String::from_utf8_lossy(&process.stderr).trim()
            );
            Ok(((), trial))
        },
        |()| true,
        |candidate| basis.measure(candidate),
    )?;
    let candidate_hash = foundation::common_utils::calculate_blake3_hash(staged_output)?;
    raster.verify(source, staged_output).inspect_err(|_| {
        foundation::candidate_trace::selected().reason("verification_failed");
    })?;
    ensure!(
        foundation::common_utils::calculate_blake3_hash(source)? == before,
        "lossless source changed during encoding"
    );
    ensure!(
        foundation::common_utils::calculate_blake3_hash(staged_output)? == candidate_hash,
        "lossless candidate changed during verification"
    );
    foundation::log_detail!(&format!(
        "JXL d=0 candidate passed pixel and color verification: effort={effort}, bytes={}, metadata and final size checks pending",
        fs::metadata(staged_output)?.len()
    ));
    foundation::candidate_trace::selected().proof("pixels");
    Ok((before, candidate_hash))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_density_and_pixel_aspect_are_not_disposable_color_hints() -> Result<()> {
        use foundation::image::special_media::{jxl_retention, original_only, require_replaceable};
        use png::{PixelDimensions, Unit};

        let dir = tempfile::tempdir()?;
        let source = dir.path().join("dimensions.png");
        for (xppu, yppu, unit) in [
            (4, 3, Unit::Unspecified),
            (3, 4, Unit::Unspecified),
            (1, 1, Unit::Unspecified),
            (3780, 3780, Unit::Meter),
            (1000, 2000, Unit::Meter),
        ] {
            let mut png = png::Encoder::new(File::create(&source)?, 1, 1);
            png.set_color(png::ColorType::Rgb);
            png.set_pixel_dims(Some(PixelDimensions { xppu, yppu, unit }));
            let mut writer = png.write_header()?;
            writer.write_image_data(b"RGB")?;
            writer.finish()?;

            assert!(original_only(&source)?.is_none());
            assert!(jxl_retention(&source)?.is_some_and(|reason| reason.contains("pHYs")));
            assert!(require_replaceable(&source).is_err());

            let raster = SourceRaster::read(&source)?;
            let mut decoded = raster.color.clone();
            decoded.srgb = Some(png::SrgbRenderingIntent::Perceptual);
            raster.check_color(&decoded, None, None)?;
            for dims in [
                None,
                Some(PixelDimensions {
                    xppu: xppu + 1,
                    yppu,
                    unit,
                }),
                Some(PixelDimensions {
                    xppu,
                    yppu: yppu + 1,
                    unit,
                }),
                Some(PixelDimensions {
                    xppu,
                    yppu,
                    unit: if unit == Unit::Meter {
                        Unit::Unspecified
                    } else {
                        Unit::Meter
                    },
                }),
            ] {
                decoded.pixel_dims = dims;
                assert!(raster.check_color(&decoded, None, None).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn bgrx_proves_reserved_bytes_and_both_row_orders() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("sample.bmp");
        let mut data = vec![0; 54];
        data[..2].copy_from_slice(b"BM");
        data[10] = 54;
        data[14] = 40;
        data[18] = 64;
        data[26] = 1;
        data[28] = 32;
        for y in 0..32u8 {
            data.extend([0, y, 127, 0].repeat(64));
        }
        let len = u32::try_from(data.len())?;
        data[2..6].copy_from_slice(&len.to_le_bytes());
        for height in [32i32, -32] {
            data[22..26].copy_from_slice(&height.to_le_bytes());
            fs::write(&path, &data)?;
            let shared = foundation::runtime_config::lossless_repair();
            assert_eq!(foundation::probe_fast_img_lossless_static(&path)?, shared);
            assert_eq!(
                foundation::delivery_codec_strategy::covered_by_regular(&path)?,
                shared || foundation::delivery_codec_strategy::exclude_regular()
            );
            if foundation::delivery_codec_strategy::exclude_regular() {
                assert!(SourceRaster::read(&path).is_err());
                continue;
            }
            let raster = SourceRaster::read(&path)?;
            let mut pixels = image::open(raster.path)?;
            verify_bgrx(&path, &pixels)?;
            pixels.as_mut_rgb8().unwrap().get_pixel_mut(63, 31)[1] ^= 1;
            assert!(verify_bgrx(&path, &pixels).is_err());
        }
        *data.last_mut().unwrap() = 255;
        fs::write(&path, data)?;
        assert!(SourceRaster::read(&path).is_err());
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn colorsync_requires_matching_color_tags_and_header() -> Result<()> {
        for (name, primaries) in [("Display P3", 12), ("sRGB Profile", 1)] {
            let mut profile = fs::read(format!("/System/Library/ColorSync/Profiles/{name}.icc"))?;
            let expected = Some([primaries, 13, 0, 1]);
            assert_eq!(icc_cicp(&profile), expected);
            profile[80..84].copy_from_slice(b"TEST");
            assert_eq!(icc_cicp(&profile), expected);
            profile[79] ^= 1;
            assert_eq!(icc_cicp(&profile), None);
            profile[79] ^= 1;
            profile[84] ^= 1;
            assert_eq!(icc_cicp(&profile), expected);
            profile[100] ^= 1;
            assert_eq!(icc_cicp(&profile), None);
            profile[100] ^= 1;
            profile[20] ^= 1;
            assert_eq!(icc_cicp(&profile), None);
            profile[20] ^= 1;
            let timestamp = [2022_u16, 7, 3, 14, 20, 13].map(u16::to_be_bytes);
            profile[24..36].copy_from_slice(timestamp.as_flattened());
            assert_eq!(icc_cicp(&profile), expected);
            let offset = |tag: &[u8]| -> Result<usize> {
                let record = profile[132..]
                    .as_chunks::<12>()
                    .0
                    .iter()
                    .find(|record| &record[..4] == tag)
                    .context("missing profile tag")?;
                Ok(usize::try_from(u32::from_be_bytes(
                    record[4..8].try_into()?,
                ))?)
            };
            let copyright = offset(b"cprt")?;
            let curve = offset(b"rTRC")?;
            let primary = offset(b"rXYZ")?;
            profile[copyright + 31] ^= 1;
            assert_eq!(icc_cicp(&profile), expected);
            profile[curve + 15] ^= 1;
            assert_eq!(icc_cicp(&profile), None);
            profile[curve + 15] ^= 1;
            profile[primary + 11] ^= 1;
            assert_eq!(icc_cicp(&profile), None);
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn colorsync_reference_match_still_requires_exact_icc_custody() -> Result<()> {
        let mut profile = fs::read("/System/Library/ColorSync/Profiles/Display P3.icc")?;
        let mut color = png::Info::with_size(1, 1);
        color.icc_profile = Some(profile.clone().into());
        color.coding_independent_code_points = Some(png::CodingIndependentCodePoints {
            color_primaries: 12,
            transfer_function: 13,
            matrix_coefficients: 0,
            is_video_full_range_image: true,
        });
        let mut output = color.clone();
        output.coding_independent_code_points = None;
        let source = SourceRaster {
            path: PathBuf::new(),
            _temp_png: None,
            color,
            recovered_icc: false,
        };
        let witness = NamedTempFile::new()?;
        let check = |png: &png::Info<'_>| source.check_color(png, Some(witness.path()), None);
        fs::write(witness.path(), &profile)?;
        check(&output)?;
        profile[80] ^= 1;
        fs::write(witness.path(), &profile)?;
        assert!(check(&output).is_err());
        profile[80] ^= 1;
        profile[35] ^= 1;
        fs::write(witness.path(), &profile)?;
        assert!(check(&output).is_err());
        profile[35] ^= 1;
        fs::write(witness.path(), &profile)?;
        profile[84] ^= 1;
        output.icc_profile = Some(profile.into());
        assert!(check(&output).is_err());
        Ok(())
    }

    #[test]
    fn cicp_evidence_requires_a_single_well_formed_icc_tag() {
        let mut profile = [0u8; 168];
        profile[..4].copy_from_slice(&168u32.to_be_bytes());
        profile[36..40].copy_from_slice(b"acsp");
        profile[128..132].copy_from_slice(&1u32.to_be_bytes());
        profile[132..136].copy_from_slice(b"cicp");
        profile[136..140].copy_from_slice(&156u32.to_be_bytes());
        profile[140..144].copy_from_slice(&12u32.to_be_bytes());
        profile[156..160].copy_from_slice(b"cicp");
        profile[164..].copy_from_slice(&[12, 13, 0, 1]);
        assert_eq!(icc_cicp(&profile), Some([12, 13, 0, 1]));
        assert!(icc_cicp(&profile[..167]).is_none());
        profile[160] = 1;
        assert!(icc_cicp(&profile).is_none());
        profile[160] = 0;
        profile.copy_within(132..144, 144);
        profile[128..132].copy_from_slice(&2u32.to_be_bytes());
        assert!(icc_cicp(&profile).is_none());
    }

    #[test]
    fn missing_cicp_evidence_is_distinct_from_conflicting_primaries() -> Result<()> {
        let mut color = png::Info::with_size(1, 1);
        color.coding_independent_code_points = Some(png::CodingIndependentCodePoints {
            color_primaries: 12,
            transfer_function: 13,
            matrix_coefficients: 0,
            is_video_full_range_image: true,
        });
        let raster = SourceRaster {
            path: PathBuf::new(),
            _temp_png: None,
            color,
            recovered_icc: false,
        };
        let output = png::Info::with_size(1, 1);
        let reason = |cicp| {
            raster
                .check_color(&output, None, cicp)
                .unwrap_err()
                .to_string()
        };
        assert!(reason(None).contains("Missing independent color evidence"));
        assert!(reason(Some([1, 13, 0, 1])).contains("does not match source CICP"));
        raster.check_color(&output, None, Some([12, 13, 0, 1]))
    }

    #[test]
    fn complete_file_requires_at_least_one_byte_saved() {
        assert!(!fast_lossless_jxl_fits(42, 42));
        assert!(fast_lossless_jxl_fits(42, 41));
        assert!(!fast_lossless_jxl_fits(42, 43));
        assert!(!fast_lossless_jxl_fits(0, 0));
    }

    #[test]
    fn late_iccp_cannot_hide_behind_a_readable_profile() -> Result<()> {
        let file = NamedTempFile::new()?;
        let mut info = png::Info::with_size(1, 1);
        info.color_type = png::ColorType::Rgb;
        info.icc_profile = Some(vec![0u8; 132].into());
        let mut writer = png::Encoder::with_info(file.reopen()?, info)?.write_header()?;
        writer.write_image_data(b"RGB")?;
        writer.write_chunk(png::chunk::iCCP, b"late\0\0invalid-deflate")?;
        writer.finish()?;
        assert!(png_header(file.path(), true).is_err());
        Ok(())
    }

    #[test]
    fn malformed_embedded_profile_is_not_assumed_srgb() -> Result<()> {
        let file = tempfile::NamedTempFile::new()?;
        let mut encoder = png::Encoder::new(file.reopen()?, 1, 1);
        encoder.set_color(png::ColorType::Rgb);
        let mut writer = encoder.write_header()?;
        writer.write_chunk(png::chunk::iCCP, b"profile\0\0invalid-deflate")?;
        writer.write_image_data(&[11, 22, 33])?;
        writer.finish()?;
        assert!(
            png_header(file.path(), true)
                .unwrap_err()
                .to_string()
                .contains("iCCP")
        );
        Ok(())
    }

    #[test]
    #[ignore = "uses cjxl to create a genuine animated candidate"]
    fn matching_first_frame_does_not_prove_a_static_jxl() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let first = dir.path().join("still.png");
        image::RgbImage::from_pixel(1, 1, image::Rgb([1, 2, 3])).save(&first)?;
        let animation = dir.path().join("animation.png");
        let mut png = png::Encoder::new(File::create(&animation)?, 1, 1);
        png.set_color(png::ColorType::Rgb);
        png.set_animated(2, 0)?;
        let mut frames = png.write_header()?;
        frames.write_image_data(&[1, 2, 3])?;
        frames.write_image_data(&[4, 5, 6])?;
        frames.finish()?;
        let candidate = dir.path().join("animated.jxl");
        let encoded = run_image_process(
            foundation::CjxlBuilder::new()
                .input(animation)
                .output(&candidate)
                .distance(0.0)
                .effort(2)
                .build(),
        )?;
        ensure!(
            encoded.status.success(),
            "could not encode two-frame JXL fixture"
        );
        let err = verify_fast_lossless_jxl_pixels(&first, &candidate).unwrap_err();
        assert!(
            err.to_string().contains("single-image pixel contract"),
            "unexpected rejection of animated JXL: {err}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "uses cjxl, djxl, pngcheck and exiftool"]
    fn custom_synthetic_icc_survives_lossless_jxl() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let raw = dir.path().join("reference.ppm");
        let reference = dir.path().join("reference.jxl");
        let profile_path = dir.path().join("synthetic.icc");
        fs::write(&raw, b"P6\n1 1\n255\nRGB")?;
        let encoded = run_image_process(
            foundation::CjxlBuilder::new()
                .input(&raw)
                .output(&reference)
                .distance(0.0)
                .effort(2)
                .build(),
        )?;
        ensure!(
            encoded.status.success(),
            "synthetic ICC reference encode failed"
        );
        let mut decoder = foundation::DjxlBuilder::new()
            .input(&reference)
            .output(dir.path().join("reference.png"))
            .build();
        decoder.arg("--orig_icc_out").arg(&profile_path);
        ensure!(
            run_image_process(decoder)?.status.success(),
            "could not generate reference ICC"
        );
        let mut profile = fs::read(profile_path)?;
        ensure!(profile.len() >= 128, "missing synthetic ICC header");
        profile[48..52].copy_from_slice(b"MFB!"); // unique synthetic device manufacturer
        profile[84..100].fill(0); // optional profile ID
        let mut info = png::Info::with_size(1, 1);
        info.color_type = png::ColorType::Rgb;
        info.icc_profile = Some(profile.into());
        let source = dir.path().join("custom.png");
        let mut png =
            png::Encoder::with_info(File::create(&source)?, info.clone())?.write_header()?;
        png.write_chunk(png::chunk::cICP, &[1, 13, 0, 1])?;
        png.write_image_data(b"RGB")?;
        png.finish()?;
        let candidate = dir.path().join("custom.jxl");
        encode_fast_lossless_jxl(&source, &candidate, &ConvertOptions::default())?;
        verify_fast_lossless_jxl_pixels(&source, &candidate)?;
        // Identical sample bytes and ICC, but the PNG declares different primaries.
        let conflict = dir.path().join("conflicting.png");
        let mut png = png::Encoder::with_info(File::create(&conflict)?, info)?.write_header()?;
        png.write_chunk(png::chunk::cICP, &[12, 13, 0, 1])?;
        png.write_image_data(b"RGB")?;
        png.finish()?;
        let err = verify_fast_lossless_jxl_pixels(&conflict, &candidate).unwrap_err();
        assert!(err.to_string().contains("does not match source CICP"));
        // Exactly the same visible samples, but the baseline has another profile.
        assert!(verify_fast_lossless_jxl_pixels(&source, &reference).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "uses cjxl, djxl, pngcheck and exiftool"]
    fn special_media_png_hdr_cannot_be_replaced_by_the_other_transfer() -> Result<()> {
        use foundation::image::special_media::{jxl_retention, require_verified_replacement};
        let dir = tempfile::tempdir()?;
        let output = dir.path().join("candidate.jxl");
        for transfer in [16, 18] {
            let source = dir.path().join(format!("image-{transfer}.png"));
            let mut png = png::Encoder::new(File::create(&source)?, 2, 1);
            png.set_color(png::ColorType::Rgb);
            png.set_depth(png::BitDepth::Sixteen);
            let mut writer = png.write_header()?;
            writer.write_chunk(png::chunk::cICP, &[9, transfer, 0, 1])?;
            writer.write_image_data(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 255, 254])?;
            writer.finish()?;
            assert!(jxl_retention(&source)?.is_none());
            if transfer == 16 {
                encode_fast_lossless_jxl(&source, &output, &ConvertOptions::default())?;
                require_verified_replacement(&source, &output)?;
            } else {
                assert!(require_verified_replacement(&source, &output).is_err());
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "uses cjxl, djxl, pngcheck and exiftool"]
    fn rotated_cicp_png_preserves_color_and_samples() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("source.png");
        let output = dir.path().join("candidate.jxl");
        let mut png = png::Encoder::new(File::create(&source)?, 2, 1);
        png.set_color(png::ColorType::Rgb);
        let mut writer = png.write_header()?;
        writer.write_chunk(png::chunk::cICP, &[12, 13, 0, 1])?;
        writer.write_image_data(&[90, 31, 22, 15, 70, 202])?;
        writer.finish()?;
        let set_orientation = foundation::ExiftoolBuilder::new()
            .arg("-IFD0:Orientation#=6")
            .overwrite_original()
            .input(&source)
            .build()
            .output()?;
        ensure!(
            set_orientation.status.success(),
            "fixture orientation write failed"
        );
        assert_eq!(read_exif_orientation(&source)?, 6);
        encode_fast_lossless_jxl(&source, &output, &ConvertOptions::default())?;
        assert_eq!(
            foundation::image_formats::jxl::static_pixel_color_encoding(&output)?,
            Some([12, 13, 0, 1])
        );
        verify_fast_lossless_jxl_pixels(&source, &output)?;
        let dci = dir.path().join("dci-white-point.png");
        let mut png = png::Encoder::new(File::create(&dci)?, 1, 2);
        png.set_color(png::ColorType::Rgb);
        let mut writer = png.write_header()?;
        writer.write_chunk(png::chunk::cICP, &[11, 13, 0, 1])?;
        writer.write_image_data(&[90, 31, 22, 15, 70, 202])?;
        writer.finish()?;
        assert!(
            verify_fast_lossless_jxl_pixels(&dci, &output)
                .unwrap_err()
                .to_string()
                .contains("does not match source CICP")
        );
        Ok(())
    }

    #[test]
    #[ignore = "uses cjxl, djxl, pngcheck and exiftool"]
    fn lossless_jxl_preserves_stored_samples_beyond_png_significant_bits() -> Result<()> {
        use foundation::metadata::{
            MetadataOutputPolicy, preserve_internal, verify_output_embedded_metadata,
        };
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("significant.png");
        let output = dir.path().join("candidate.jxl");
        let mut png = png::Encoder::new(File::create(&source)?, 2, 1);
        png.set_color(png::ColorType::Rgb);
        let mut writer = png.write_header()?;
        writer.write_chunk(png::chunk::sBIT, &[5, 6, 5])?;
        writer.write_image_data(&[8, 109, 197, 127, 1, 2])?;
        writer.finish()?;
        encode_fast_lossless_jxl(&source, &output, &ConvertOptions::default())?;
        assert!(
            verify_output_embedded_metadata(&source, &output, MetadataOutputPolicy::PreserveSource)
                .is_err()
        );
        preserve_internal(&source, &output)?;
        verify_output_embedded_metadata(&source, &output, MetadataOutputPolicy::PreserveSource)?;
        verify_fast_lossless_jxl_pixels(&source, &output)
    }

    #[test]
    #[ignore = "uses cjxl, djxl, pngcheck and exiftool"]
    fn lossless_jxl_keeps_low_bits_hidden_rgb_and_srgb_intent() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("rgba16-without-extension");
        let output = dir.path().join("candidate.jxl");
        let samples: Vec<u16> = (0..30_u16)
            .flat_map(|i| {
                [
                    0x1001 + i,
                    i,
                    0xff00 + i,
                    if i % 2 == 0 { 0 } else { 0xffff },
                ]
            })
            .collect();
        let write_fixture = |samples: &[u16], intent| -> Result<()> {
            let mut png = png::Encoder::new(File::create(&source)?, 6, 5);
            png.set_depth(png::BitDepth::Sixteen);
            png.set_color(png::ColorType::Rgba);
            png.set_source_srgb(intent);
            png.write_header()?.write_image_data(
                &samples
                    .iter()
                    .flat_map(|s| s.to_be_bytes())
                    .collect::<Vec<_>>(),
            )?;
            Ok(())
        };
        let intent = png::SrgbRenderingIntent::Perceptual;
        write_fixture(&samples, intent)?;
        let original = fs::read(&source)?;
        encode_fast_lossless_jxl(
            &source,
            &output,
            &ConvertOptions {
                child_threads: 1,
                ..Default::default()
            },
        )?;
        verify_fast_lossless_jxl_pixels(&source, &output)?;
        assert_eq!(fs::read(&source)?, original);
        write_fixture(&samples, png::SrgbRenderingIntent::RelativeColorimetric)?;
        assert!(verify_fast_lossless_jxl_pixels(&source, &output).is_err());
        let mut altered = samples;
        altered[0] ^= 1; // RGB below fully transparent alpha, a single 16-bit LSB.
        write_fixture(&altered, intent)?;
        assert!(verify_fast_lossless_jxl_pixels(&source, &output).is_err());
        Ok(())
    }
}
