//! Admission for transformations that replace the original presentation.
//! Byte-identical custody, including MOV/GIF import, is a separate operation.
use super::format_detect::{FormatKind, detect_true_format};
use super::modern_lossy_static::read_static_probe_input;
use crate::MediaPrecision;
use anyhow::{Result, ensure};
use std::io::Read;
use std::path::Path;

pub(super) const SPATIAL: &str = "Panorama, stereo or spatial calibration cannot be verified after conversion. Original retained";
pub(super) const HDR: &str =
    "HDR brightness or color declarations require verified HDR delivery. Original retained";
const GAIN_MAP: &str =
    "HDR gain map or tone mapping cannot be verified after conversion. Original retained";
const AUXILIARY: &str = "Source contains depth or other auxiliary layers. Original retained";
pub(super) const MOTION: &str =
    "A still image cannot preserve motion data or Live Photo pairing. Original retained";
const COLLECTION: &str = "Multiple images or unverified image relationships. Original retained";
const DOLBY: &str =
    "Ordinary image encoding cannot retain Dolby Vision dynamic metadata. Original retained";

// Only inspect XMP packets or declared metadata fields. A wide aspect
// ratio, a filename, and words in arbitrary compressed data are not proof.
pub(super) fn xmp_reason(xmp: &[u8]) -> Option<&'static str> {
    xmp_without_gain_map(xmp).or_else(|| declares_gain_map(xmp).then_some(GAIN_MAP))
}

pub(super) fn declares_gain_map(xmp: &[u8]) -> bool {
    let text = String::from_utf8_lossy(xmp);
    text.contains("http://ns.adobe.com/hdr-gain-map/")
        || text.contains("urn:com:apple:photo:2020:aux:hdrgainmap")
        || text.contains("hdrgm:")
        || xmp_property(&text, ":Semantic", "GainMap")
}

pub(super) fn xmp_without_gain_map(xmp: &[u8]) -> Option<&'static str> {
    if crate::metadata::xmp_references_manifest(xmp) {
        return Some(
            "XMP refers to provenance that may bind the original bytes. Original retained",
        );
    }
    let text = String::from_utf8_lossy(xmp);
    if [
        "http://ns.google.com/photos/1.0/panorama/",
        "http://ns.google.com/photos/1.0/image/",
        "http://ns.google.com/videos/1.0/spherical/",
        "GPano:ProjectionType",
        "GImage:Data",
        "GSpherical:ProjectionType",
    ]
    .iter()
    .any(|marker| text.contains(marker))
    {
        return Some(SPATIAL);
    }
    if text.contains("http://ns.google.com/photos/1.0/depthmap/")
        || text.contains("urn:mpeg:hevc:2015:auxid:2")
        || text.contains("urn:com:apple:photo:2018:aux:semanticskinmatte")
        || text.contains("GDepth:Data")
        || text.contains("http://ns.google.com/photos/dd/1.0/depthmap/")
        || text.contains("DepthMap:Data")
        || text.contains("urn:com:apple:photo:2018:aux:portraiteffectsmatte")
    {
        return Some(AUXILIARY);
    }
    if text.contains("http://ns.google.com/photos/1.0/container/item/")
        && xmp_property(&text, ":Semantic", "MotionPhoto")
    {
        return Some(MOTION);
    }
    // XMP namespace prefixes are not fixed. Do not classify MotionPhoto=0,
    // the presentation timestamp or a title containing the word as motion.
    if (text.contains("http://ns.google.com/photos/1.0/camera/") || text.contains("Camera:"))
        && [":MotionPhoto", ":MicroVideo"]
            .iter()
            .any(|tag| xmp_property(&text, tag, "1") || xmp_property(&text, tag, "true"))
    {
        return Some(MOTION);
    }
    None
}

// Packet fragments in some containers omit the XML envelope.
fn xmp_property(packet: &str, suffix: &str, expected: &str) -> bool {
    packet.split(suffix).skip(1).any(|tail| {
        let tail = tail.trim_start();
        let value = if let Some(attr) = tail.strip_prefix('=').map(str::trim_start) {
            attr.strip_prefix('"')
                .and_then(|v| v.split_once('"'))
                .or_else(|| attr.strip_prefix('\'').and_then(|v| v.split_once('\'')))
        } else {
            tail.strip_prefix('>').and_then(|v| v.split_once('<'))
        };
        value.is_some_and(|(raw, _)| {
            quick_xml::escape::unescape(raw.trim()).is_ok_and(|v| v.eq_ignore_ascii_case(expected))
        })
    })
}

/// Check declarations carried exclusively by a companion file.
///
/// # Errors
/// Returns an error if the sidecar cannot be read safely.
pub fn sidecar_reason(path: &Path) -> Result<Option<&'static str>> {
    let mut bytes = Vec::new();
    crate::io_utils::open_regular_nofollow(path)?
        .take(crate::metadata::MAX_XMP_PREVIEW_BYTES + 1)
        .read_to_end(&mut bytes)?;
    ensure!(
        crate::numeric_cast::usize_to_u64(bytes.len()) <= crate::metadata::MAX_XMP_PREVIEW_BYTES,
        "Companion XMP exceeds the inspection limit. Original retained"
    );
    Ok(xmp_reason(&bytes))
}

/// External XMP belongs to the asset even if the main file has no embedded XMP.
/// Batch IMG scans use their indexed observation with [`sidecar_reason`].
///
/// # Errors
/// Ambiguous or unreadable companion metadata cannot authorize replacement.
pub fn advanced_original_only(source: &Path) -> Result<Option<&'static str>> {
    if let Some(reason) = original_only(source)? {
        return Ok(Some(reason));
    }
    adjacent_reason(source)
}

/// Check a lossless JXL plan including companion metadata.
/// # Errors
/// Returns an error for inaccessible or ambiguous input.
pub fn advanced_jxl_retention(source: &Path) -> Result<Option<&'static str>> {
    if let Some(reason) = jxl_retention(source)? {
        return Ok(Some(reason));
    }
    adjacent_reason(source)
}

fn adjacent_reason(source: &Path) -> Result<Option<&'static str>> {
    let adjacent = crate::metadata::preflight_sidecars(source)?;
    if adjacent.aae.is_some() {
        return Ok(Some(
            "Apple edit records require the original asset. Original retained",
        ));
    }
    if !crate::live_photo::find_live_companions(source)?.is_empty() {
        return Ok(Some(MOTION));
    }
    adjacent
        .xmp
        .as_deref()
        .map(sidecar_reason)
        .transpose()
        .map(Option::flatten)
}

/// Look at the actual container, independent of the extension and encoding effort.
/// An absent reason is not proof of losslessness. Normal delivery checks still apply.
///
/// # Errors
/// Returns an error if required structural evidence cannot be read.
pub fn original_only(path: &Path) -> Result<Option<&'static str>> {
    retention(path, Protection::Original)
}

/// Admit only HDR representations with a matching final JXL proof.
/// # Errors
/// Returns an error when the source cannot be inspected.
pub fn jxl_retention(path: &Path) -> Result<Option<&'static str>> {
    retention(path, Protection::Jxl)
}

#[derive(Clone, Copy)]
enum Protection<'a> {
    Original,
    Jxl,
    Replacement(Option<&'a Path>),
}

fn retention(path: &Path, proof: Protection<'_>) -> Result<Option<&'static str>> {
    let jxl = matches!(proof, Protection::Jxl);
    let kind = detect_true_format(path)?;
    if kind == FormatKind::Jpeg
        && let Some(reason) = crate::xmp_merger::reference_image_reason(path)?
    {
        return Ok(Some(reason));
    }
    if matches!(
        kind,
        FormatKind::Png
            | FormatKind::Jxl
            | FormatKind::Heic
            | FormatKind::Heif
            | FormatKind::Avif
            | FormatKind::Gif
    ) && let Some(reason) = crate::xmp_merger::protected_container_reason(path, kind)?
    {
        return Ok(Some(reason));
    }
    match kind {
        FormatKind::Gif if let Protection::Replacement(destination) = proof => {
            let protected =
                crate::media_meta_utils::scan_gif_headers(path).map(|scan| scan.flat_limit);
            if matches!(protected, Ok(None)) {
                return Ok(None);
            }
            if let Some(output) = destination
                && detect_true_format(output)? == FormatKind::Gif
            {
                crate::gif_recovery::verify_repair_content(path, output)?;
                return Ok(None);
            }
            Ok(protected?)
        }
        FormatKind::Jpeg => Ok(super::image_jpeg_analysis::presentation_reason(
            &read_static_probe_input(path)?,
            jxl,
        )),
        FormatKind::Png => {
            // Multi-frame posters can still take the exact APNG repack path.
            // A flat replacement or a static JXL cannot prove both roles.
            if let Some(animation) = super::png_validation::apng_presentation(path)?
                && (animation.info.frame_count == 1 || !matches!(proof, Protection::Original))
                && let Some(reason) = animation.archive_limit()
            {
                return Ok(Some(reason));
            }
            let pixel_jxl = match proof {
                Protection::Original => false,
                Protection::Replacement(Some(output)) => {
                    detect_true_format(output)? == FormatKind::Jxl
                }
                Protection::Jxl | Protection::Replacement(None) => true,
            };
            let reason = super::png_validation::presentation_reason(path, pixel_jxl)?;
            if jxl && reason == Some(HDR) && super::png_validation::archival_hdr(path)?.is_some() {
                return Ok(None);
            }
            Ok(reason)
        }
        FormatKind::WebP => {
            let bytes = read_static_probe_input(path)?;
            if super::image_formats::webp::contains_top_level_chunk(&bytes, *b"C2PA")? {
                return Ok(Some("WebP contains content credentials. Original retained"));
            }
            Ok(super::image_formats::webp::xmp_reason(&bytes)?)
        }
        FormatKind::Heic | FormatKind::Heif | FormatKind::Avif => {
            let data = read_static_probe_input(path)?;
            let reason = heif_reason(&data)?;
            if reason.is_none()
                && kind == FormatKind::Avif
                && crate::common_utils::find_any_box_recursive(&data, *b"moov")
                && super::image_formats::heif_items::primary_starts_sequence(&data).is_none()
            {
                return Ok(Some(
                    "AVIF primary image or its display properties differ from playback or are unverified. Original retained",
                ));
            }
            Ok(reason)
        }
        FormatKind::Jxl => jxl_reason(path),
        FormatKind::Tiff | FormatKind::Ico => {
            Ok(super::image_formats::original_archive_reason(path)?)
        }
        FormatKind::Dds => Ok(Some(
            "DDS may contain cubemaps, floating-point channels or mipmaps. Original retained",
        )),
        FormatKind::Unknown => {
            let mut prefix = [0; 12];
            let n = crate::io_utils::open_regular_nofollow(path)?.read(&mut prefix)?;
            let data = &prefix[..n];
            Ok((data.starts_with(b"#?RADIANCE")
                || data.starts_with(b"#?RGBE")
                || matches!(data, [b'P', b'F' | b'f', b'\n' | b'\r' | b' ', ..]))
            .then_some("Full dynamic range of floating-point or shared-exponent samples cannot be guaranteed. Original retained"))
        }
        FormatKind::Psd => Ok(Some("PSD layers and edits require the original file")),
        FormatKind::Exr => Ok(Some(
            "EXR floating-point luminance and additional layers require the original file",
        )),
        FormatKind::Mov | FormatKind::Mp4 | FormatKind::Mkv | FormatKind::Webm => {
            let (probe, reason) = crate::ffprobe::probe_presentation(path)?;
            Ok(reason.or_else(|| probe.is_hdr().then_some(HDR)))
        }
        _ => Ok(None),
    }
}

/// Only a video encoder with a matching, current HDR plan may attempt a conversion.
///
/// # Errors
/// Returns an error when the presentation cannot be established.
pub fn video_retention(
    path: &Path,
    plan: &crate::video_detection::Detection,
    target: crate::conversion_types::TargetVideoFormat,
) -> Result<Option<&'static str>> {
    use crate::conversion_types::TargetVideoFormat::{Av1Mp4, HevcMov, HevcMp4};

    if !matches!(
        detect_true_format(path)?,
        FormatKind::Mov
            | FormatKind::Mp4
            | FormatKind::Mkv
            | FormatKind::Webm
            | FormatKind::Unknown
    ) {
        return advanced_original_only(path);
    }
    if let Some(reason) = adjacent_reason(path)? {
        return Ok(Some(reason));
    }
    let (probe, reason) = if matches!(target, HevcMov | HevcMp4 | Av1Mp4) {
        crate::ffprobe::probe_for_encode(path)?
    } else {
        crate::ffprobe::probe_presentation(path)?
    };
    if reason.is_some() {
        return Ok(reason);
    }
    if probe.audio.he_preroll && target != crate::conversion_types::TargetVideoFormat::HevcMov {
        return Ok(Some(
            "HE-AAC preroll requires verified HEVC MOV playback. Original retained",
        ));
    }
    if probe.audio.present && !plan.flags.streams.has_audio {
        return Ok(Some(
            "Encoding plan would remove source audio. Original retained",
        ));
    }
    if probe.should_preserve_high_bit_depth() && !plan.should_preserve_high_bit_depth() {
        return Ok(Some(
            "Source bit depth exceeds the encoding plan. Original retained",
        ));
    }
    let hdr = &probe.hdr;
    if probe.is_hdr() != plan.is_hdr()
        || hdr.is_dolby_vision() != plan.flags.hdr.is_dolby_vision
        || hdr.hdr10_plus != plan.flags.hdr.is_hdr10_plus
        || hdr.dv_profile() != plan.dv_profile
        || hdr.dv_bl_signal_compatibility_id() != plan.dv_bl_signal_compatibility_id
    {
        return Ok(Some(
            "Current HDR properties differ from the encoding plan. Original retained",
        ));
    }
    Ok(None)
}

// Old receipts predate the encoder's final presentation check.
pub(crate) fn verify_advanced_replacement(source: &Path, output: &Path) -> Result<()> {
    // The ordinary timeline reader rejects the damaged first AAC packet by design.
    // Reconstruct the permitted byte change and compare decoded audio on every clock.
    if crate::runtime_config::advanced_vid_repair()
        && detect_true_format(source)? == FormatKind::Mp4
        && crate::ffprobe::first_aac_is_config(source)
    {
        let _fresh = crate::common_utils::UncachedVerificationScope::new()?;
        let xmp = crate::metadata::standalone_delivery_xmp(source)?
            .as_deref()
            .map(crate::pipeline::verification::FinalInputObservation::capture)
            .transpose()?;
        if let Some(packet) = &xmp
            && let Some(reason) = sidecar_reason(packet.path())?
        {
            anyhow::bail!("XMP sidecar declares special media: {reason}");
        }
        let embedded = std::fs::metadata(source)?.len() != std::fs::metadata(output)?.len();
        return crate::ffprobe::verify_aac_delivery(
            source,
            output,
            xmp.as_ref().filter(|_| embedded),
        );
    }
    verify_delivery(source, output, false)
}

/// Recheck the finished media after muxing and metadata transfer.
///
/// # Errors
/// Rejects a derivative that cannot replace the source presentation.
pub fn verify_delivery(source: &Path, output: &Path, static_fallback: bool) -> Result<()> {
    let xmp = crate::metadata::standalone_delivery_xmp(source)?;
    verify_with_companion(source, output, static_fallback, xmp.as_deref()).map(|_| ())
}

pub(crate) enum ReplacementProof {
    Presentation,
    ExactAnimation,
}

// Reuse only the directory inventory made for this final verification pass.
// Always reopen the observed companion and independently inspect its contents.
pub(crate) fn verify_indexed_replacement(
    source: &Path,
    output: &Path,
    index: &crate::metadata::XmpSidecarIndex,
) -> Result<ReplacementProof> {
    ensure!(
        index.find_aae(source)?.is_none(),
        "Standalone delivery cannot preserve edit history. Original retained"
    );
    let xmp = index.find(source)?;
    verify_with_companion(source, output, false, xmp.as_deref())
}

fn verify_with_companion(
    source: &Path,
    output: &Path,
    static_fallback: bool,
    xmp: Option<&Path>,
) -> Result<ReplacementProof> {
    let video = |kind| {
        matches!(
            kind,
            FormatKind::Mov | FormatKind::Mp4 | FormatKind::Mkv | FormatKind::Webm
        )
    };
    if let Some(path) = xmp
        && let Some(reason) = sidecar_reason(path)?
    {
        anyhow::bail!("XMP sidecar declares special media: {reason}");
    }
    let format = detect_true_format(source)?;
    if matches!(format, FormatKind::Png | FormatKind::WebP)
        && detect_true_format(output)? == format
        && super::vid_delivery::is_animation(source, format)?
    {
        ensure!(
            original_only(source)?.is_none(),
            "Protected animation. Original retained"
        );
        super::vid_delivery::repack::verify(format, source, output, xmp)?;
        return Ok(ReplacementProof::ExactAnimation);
    }
    if format == FormatKind::Psd
        && detect_true_format(output)? == FormatKind::Psd
        && let Some(sidecar) = xmp
    {
        // Layer data and the composite must still be identical. Reconstruct the
        // sole permitted resource insertion rather than trusting a raster match.
        let _uncached = crate::common_utils::UncachedVerificationScope::new()?;
        let digest = crate::common_utils::calculate_blake3_hash;
        let expected =
            super::psd::with_sidecar(source, sidecar, &digest(source)?, &digest(sidecar)?, None)?;
        ensure!(
            expected.to_hex().as_str() == digest(output)?,
            "PSD document or XMP differs from the exact delivery"
        );
        return Ok(ReplacementProof::Presentation);
    }
    if video(format) || (format == FormatKind::Unknown && video(detect_true_format(output)?)) {
        let _uncached = crate::common_utils::UncachedVerificationScope::new()?;
        let (probe, after) = crate::ffprobe::verified_video_pair(source, output, static_fallback)?;
        if probe.should_preserve_high_bit_depth() {
            crate::hdr::verify_hdr_candidate(source, output, &probe, &after, static_fallback)?;
        } else {
            ensure!(
                !after.is_hdr(),
                "Output introduced an unexpected HDR declaration. Original retained"
            );
        }
    } else {
        require_verified_replacement(source, output)?;
        let gif = (matches!(
            format,
            FormatKind::Png | FormatKind::WebP | FormatKind::Avif
        ) && detect_true_format(output)? == FormatKind::Gif)
            .then_some(output);
        if let Some(reason) = super::vid_delivery::checked_flat_animation(source, gif)?.retention()
        {
            anyhow::bail!("{reason}");
        }
    }
    Ok(ReplacementProof::Presentation)
}

/// Re-prove HDR from current files even when resuming an already verified batch.
/// # Errors
/// Rejects a change of representation without a complete matching proof.
pub fn require_verified_replacement(source: &Path, output: &Path) -> Result<()> {
    use super::orientation::{self, DiffTolerance, PixelDiffResult};
    let Some(reason) = retention(source, Protection::Replacement(Some(output)))? else {
        return Ok(());
    };
    let _uncached = crate::common_utils::UncachedVerificationScope::new()?;
    ensure!(
        detect_true_format(output)? == FormatKind::Jxl && jxl_retention(source)?.is_none(),
        "{reason}"
    );
    match detect_true_format(source)? {
        FormatKind::Jpeg => {
            super::fast_img::verify_final_jxl_delivery_integrity(source, output)?;
        }
        FormatKind::Png => {
            let Some(expected) = super::png_validation::archival_hdr(source)? else {
                anyhow::bail!("{reason}");
            };
            ensure!(
                super::image_formats::jxl::static_pixel_color_encoding(output)? == Some(expected),
                "{reason}"
            );
            orientation::verify_pixel_jxl_orientation_metadata(output)?;
            ensure!(
                orientation::verify_orientation_pixel_diff(
                    source,
                    output,
                    FormatKind::Jxl,
                    DiffTolerance::Exact
                )? == PixelDiffResult::Match,
                "HDR samples differ or could not be verified. Original retained"
            );
        }
        _ => anyhow::bail!("{reason}"),
    }
    Ok(())
}

/// Re-evaluate old deliveries against the source, even if hashes and receipts match.
///
/// # Errors
/// Rejects replacing a protected original with a previously generated derivative.
pub fn require_replaceable(path: &Path) -> Result<()> {
    // A changed digest alone cannot establish exact same-container repacking.
    if let Some(reason) = retention(path, Protection::Replacement(None))? {
        anyhow::bail!("{reason}. This derivative cannot authorize delivery or source deletion");
    }
    Ok(())
}

// A reader may expose just the primary picture and omit an appended video or
// independent images. An auxiliary plane alone is still a single picture.
pub(super) fn heif_has_multiple_assets(data: &[u8]) -> Result<bool> {
    Ok(heif_properties(data)?.multiple_assets)
}

fn heif_reason(data: &[u8]) -> Result<Option<&'static str>> {
    Ok(heif_properties(data)?.reason)
}

struct HeifProperties {
    reason: Option<&'static str>,
    multiple_assets: bool,
}

fn heif_properties(data: &[u8]) -> Result<HeifProperties> {
    let mut reason = None;
    let mut multiple_assets = false;
    let mut has_xmp = false;
    let mut has_exif = false;
    let valid = crate::common_utils::visit_isobmff_boxes(data, 0, &mut |kind, payload| {
        let found = match &kind {
            b"dvcC" | b"dvvC" | b"dvwC" => DOLBY,
            b"mdcv" | b"clli" => HDR,
            b"mpvd" => {
                multiple_assets = true;
                MOTION
            }
            b"hdlr"
                if matches!(
                    payload.get(8..12),
                    Some(b"soun" | b"meta" | b"tmcd" | b"subt")
                ) =>
            {
                multiple_assets = true;
                MOTION
            }
            b"vexu" | b"eyes" | b"ster" | b"sv3d" | b"st3d" | b"cmin" | b"cmex" | b"povd" => {
                SPATIAL
            }
            b"pixi"
                if payload
                    .get(5..)
                    .is_some_and(|depths| depths.iter().any(|&depth| depth > 16)) =>
            {
                "Image channel depth exceeds 16 bits. Original retained"
            }
            b"uncC" => "Uncompressed image sample format cannot be preserved. Original retained",
            b"colr"
                if matches!(payload.get(..4), Some(b"nclx" | b"nclc"))
                    && matches!(payload.get(6..8), Some([0, 16 | 18])) =>
            {
                HDR
            }
            b"auxC" => {
                // FullBox header, NUL-terminated auxiliary type, optional subtype.
                let role = payload
                    .get(4..)
                    .and_then(|p| p.get(..p.iter().position(|b| *b == 0)?));
                match role {
                    Some(
                        b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha"
                        | b"urn:mpeg:hevc:2015:auxid:1",
                    ) => return,
                    Some(b"urn:com:apple:photo:2020:aux:hdrgainmap") => GAIN_MAP,
                    _ => AUXILIARY,
                }
            }
            b"meta" => {
                let Some(items) = payload
                    .get(4..)
                    .and_then(super::image_formats::heif_items::item_table)
                else {
                    return;
                };
                has_xmp |= items.values().any(|(item, _)| item == b"mime");
                has_exif |= items.values().any(|(item, _)| item == b"Exif");
                if items.values().any(|(item, _)| item == b"tmap") {
                    GAIN_MAP
                } else if !super::image_formats::heif_items::single_picture(&payload[4..], &items) {
                    multiple_assets = true;
                    COLLECTION
                } else {
                    return;
                }
            }
            _ => return,
        };
        if reason.is_none() || matches!(found, DOLBY | SPATIAL | MOTION) || reason == Some(HDR) {
            reason = Some(found);
        }
    });
    ensure!(valid, "invalid image property boxes, original retained");
    if has_exif && super::live_photo::apple_pairing_tag(data) {
        multiple_assets = true;
        reason = Some(MOTION);
    }
    if has_xmp && let Some(xmp) = super::image_heic_analysis::extract_xmp_from_heic_data(data) {
        let external = xmp_reason(xmp.as_bytes());
        multiple_assets |= external == Some(MOTION);
        reason = reason.or(external);
    }
    Ok(HeifProperties {
        reason,
        multiple_assets,
    })
}

fn jxl_reason(path: &Path) -> Result<Option<&'static str>> {
    if super::static_payload::has_jxl_box(path, *b"jhgm")? {
        return Ok(Some(GAIN_MAP));
    }
    let limit = usize::try_from(crate::constants::MAX_IMAGE_DECODE_ALLOC_BYTES)?;
    let image = jxl_oxide::JxlImage::builder()
        .alloc_tracker(jxl_oxide::AllocTracker::with_limit(limit))
        .read(crate::io_utils::open_regular_nofollow(path)?)
        .map_err(anyhow::Error::from_boxed)?;
    ensure!(
        image.is_loading_done(),
        "incomplete JXL bitstream, original retained"
    );
    if let jxl_oxide::AuxBoxData::Data(exif) = image
        .aux_boxes()
        .first_exif()
        .map_err(anyhow::Error::from_boxed)?
        && super::live_photo::apple_pairing_tag(exif.payload())
    {
        return Ok(Some(MOTION));
    }
    if let jxl_oxide::AuxBoxData::Data(xmp) = image.aux_boxes().first_xml()
        && let Some(reason) = xmp_reason(xmp)
    {
        return Ok(Some(reason));
    }
    let metadata = &image.image_header().metadata;
    if std::iter::once(metadata.bit_depth)
        .chain(metadata.ec_info.iter().map(|e| e.bit_depth))
        .any(|depth| {
            !matches!(
                depth,
                jxl_oxide::image::BitDepth::IntegerSample {
                    bits_per_sample: 1..=16
                }
            )
        })
    {
        return Ok(Some(
            "JPEG XL contains floating-point or over-16-bit samples. Original retained",
        ));
    }
    if let Some(animation) = &metadata.animation {
        let mut delays = (0..image.num_loaded_frames()).filter_map(|index| {
            image
                .frame(index)
                .map(|f| f.header().duration)
                .filter(|&duration| duration > 0)
        });
        if let Some(first) = delays.next()
            && delays.any(|d| d != first)
        {
            return Ok(Some(
                "Animated JXL has variable frame durations. Original retained",
            ));
        }
        if animation.num_loops != 0 {
            return Ok(Some(
                "Animated JXL has a finite loop count. Original retained",
            ));
        }
        if !metadata.ec_info.is_empty() || metadata.bit_depth.bits_per_sample() > 8 {
            return Ok(Some(
                "Animated JXL contains auxiliary channels, transparency or high bit depth. Original retained",
            ));
        }
    }
    if metadata.ec_info.len() > 1
        || metadata
            .ec_info
            .iter()
            .any(|e| e.alpha_associated() != Some(false))
    {
        return Ok(Some(AUXILIARY));
    }
    if let jxl_oxide::color::ColourEncoding::Enum(color) = &metadata.colour_encoding
        && matches!(color.tf.cicp(), Some(16 | 18))
    {
        return Ok(Some(HDR));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn boxed(tag: &[u8], payload: &[u8]) -> Vec<u8> {
        let size = u32::try_from(payload.len() + 8).unwrap();
        [&size.to_be_bytes()[..], tag, payload].concat()
    }

    #[test]
    fn avif_cover_must_reference_the_first_coded_sample() {
        use crate::image::image_formats::heif_items::primary_starts_sequence;
        let movie = |item_start: u32, item_length: u32, wide: bool| {
            // Two identical payloads, so even comparing pixels cannot prove
            // that the primary item and the timed first sample share a role.
            let mut items = vec![0, 0, 0, 0, 0, 1];
            items.extend(boxed(b"infe", b"\x02\0\0\0\0\x01\0\0av01\0"));
            let mut locations = vec![0, 0, 0, 0, 0x44, 0, 0, 1, 0, 1, 0, 0, 0, 1];
            locations.extend(item_start.to_be_bytes());
            locations.extend(item_length.to_be_bytes());
            let mut meta = vec![0; 4];
            meta.extend(boxed(b"pitm", &[0, 0, 0, 0, 0, 1]));
            meta.extend(boxed(b"iinf", &items));
            meta.extend(boxed(b"iloc", &locations));
            let config = boxed(b"av1C", &[129, 32, 0, 0]);
            let mut props = boxed(b"ispe", &[0, 0, 0, 0, 0, 0, 0, 32, 0, 0, 0, 24]);
            props.extend_from_slice(&config);
            props.extend(boxed(b"irot", &[1]));
            let mut associations = boxed(b"ipco", &props);
            // Property 3 is unused until the rotation negative control below.
            associations.extend(boxed(b"ipma", &[0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 3, 1, 2, 0]));
            meta.extend(boxed(b"iprp", &associations));
            let mut offsets = vec![0, 0, 0, 0, 0, 0, 0, 1];
            if wide {
                offsets.extend([0; 4]);
            }
            offsets.extend(8_u32.to_be_bytes());
            let mut table = boxed(if wide { b"co64" } else { b"stco" }, &offsets);
            table.extend(boxed(b"stsz", &[0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 2]));
            table.extend(boxed(
                b"stsc",
                &[0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1],
            ));
            let mut entry = vec![0; 78];
            entry[24..28].copy_from_slice(&[0, 32, 0, 24]);
            entry.extend(config);
            let mut descriptions = vec![0, 0, 0, 0, 0, 0, 0, 1];
            descriptions.extend(boxed(b"av01", &entry));
            table.extend(boxed(b"stsd", &descriptions));
            let mut media = boxed(b"hdlr", b"\0\0\0\0\0\0\0\0pict");
            media.extend(boxed(b"minf", &boxed(b"stbl", &table)));
            // v1 expands both timestamps and the duration by four bytes each.
            let extra = usize::from(wide) * 12;
            let mut mvhd = vec![0; 100 + extra];
            let mut tkhd = vec![0; 84 + extra];
            for (header, start) in [(&mut mvhd, 36 + extra), (&mut tkhd, 40 + extra)] {
                header[0] = u8::from(wide);
                header[start + 1] = 1;
                header[start + 17] = 1;
                header[start + 32] = 64;
            }
            tkhd[76 + extra..].copy_from_slice(&[0, 32, 0, 0, 0, 24, 0, 0]);
            let mut track = boxed(b"tkhd", &tkhd);
            track.extend(boxed(b"mdia", &media));
            let mut movie = boxed(b"mvhd", &mvhd);
            movie.extend(boxed(b"trak", &track));
            [
                boxed(b"mdat", b"abcdabcd"),
                boxed(b"meta", &meta),
                boxed(b"moov", &movie),
            ]
            .concat()
        };
        for wide in [false, true] {
            let sample = movie(8, 4, wide);
            assert!(primary_starts_sequence(&sample).is_some());
            let extra = usize::from(wide) * 12;
            for (kind, byte, replacement) in [
                (b"mvhd", 37 + extra, 0),
                (b"tkhd", 41 + extra, 0),
                (b"tkhd", 77 + extra, 64),
                (b"tkhd", 0, 2),
                (b"ipma", 13, 3),
                (b"ispe", 7, 31),
                (b"av1C", 1, 33),
                (b"stsc", 11, 2),
            ] {
                let mut altered = sample.clone();
                let payload = altered.windows(4).position(|tag| tag == kind).unwrap() + 4;
                altered[payload + byte] = replacement;
                assert!(primary_starts_sequence(&altered).is_none());
            }
            for (start, length) in [(12, 4), (8, 3), (9, 4), (0, 4), (8, 0), (u32::MAX, 4)] {
                assert!(primary_starts_sequence(&movie(start, length, wide)).is_none());
            }
        }
    }

    #[test]
    fn special_media_heif_walks_properties_and_items_not_picture_bytes() -> Result<()> {
        let property = |tag: &[u8; 4], payload: &[u8]| {
            let ipco = boxed(b"ipco", &boxed(tag, payload));
            boxed(b"meta", &[&[0; 4][..], &boxed(b"iprp", &ipco)].concat())
        };
        for tag in [b"dvcC", b"dvvC", b"dvwC"] {
            assert_eq!(heif_reason(&property(tag, &[1, 0]))?, Some(DOLBY));
        }
        let group = boxed(b"grpl", &boxed(b"ster", &[0; 20]));
        let stereo = boxed(b"meta", &[&[0; 4][..], &group].concat());
        assert_eq!(heif_reason(&stereo)?, Some(SPATIAL));
        assert_eq!(heif_reason(&boxed(b"mdat", &stereo))?, None);
        for tag in [b"povd", b"cmin", b"cmex"] {
            assert_eq!(heif_reason(&property(tag, &[0; 4]))?, Some(SPATIAL));
        }
        for tag in [b"mdcv", b"clli"] {
            assert_eq!(heif_reason(&property(tag, &[0; 4]))?, Some(HDR));
        }
        for trc in [16, 18, 13] {
            let color = [b"nclx".as_slice(), &[0, 9, 0, trc, 0, 9, 0]].concat();
            assert_eq!(
                heif_reason(&property(b"colr", &color))?,
                (trc != 13).then_some(HDR)
            );
        }
        let aux = |uri: &str| property(b"auxC", &[&[0; 4][..], uri.as_bytes(), &[0]].concat());
        assert_eq!(
            heif_reason(&aux("urn:com:apple:photo:2020:aux:hdrgainmap"))?,
            Some(GAIN_MAP)
        );
        assert_eq!(
            heif_reason(&aux("urn:mpeg:hevc:2015:auxid:2"))?,
            Some(AUXILIARY)
        );
        assert_eq!(
            heif_reason(&aux("urn:mpeg:mpegB:cicp:systems:auxiliary:alpha"))?,
            None
        );
        let infe = boxed(b"infe", b"\x02\0\0\0\0\x01\0\0tmap\0");
        let iinf = boxed(b"iinf", &[&[0, 0, 0, 0, 0, 1][..], &infe].concat());
        let meta = boxed(b"meta", &[&[0; 4][..], &iinf].concat());
        assert_eq!(heif_reason(&meta)?, Some(GAIN_MAP));
        assert_eq!(heif_reason(&boxed(b"mdat", &meta))?, None);
        assert!(heif_reason(&meta[..meta.len() - 1]).is_err());
        Ok(())
    }

    #[test]
    fn special_media_heif_distinguishes_independent_pictures_and_components() -> Result<()> {
        let primary = boxed(b"pitm", &[0, 0, 0, 0, 0, 1]);
        let collection = |role: Option<&[u8; 4]>| {
            let mut items = vec![0, 0, 0, 0, 0, 2];
            for id in 1..=2 {
                let kind = if id == 1 && role == Some(b"dimg") {
                    b"grid"
                } else {
                    b"hvc1"
                };
                items.extend(boxed(
                    b"infe",
                    &[&[2, 0, 0, 0, 0, id, 0, 0][..], kind, b"\0"].concat(),
                ));
            }
            let mut meta = [&[0; 4][..], &primary, &boxed(b"iinf", &items)].concat();
            if let Some(role) = role {
                let (a, b) = if role == b"dimg" { (1, 2) } else { (2, 1) };
                let relation = boxed(role, &[0, a, 0, 1, 0, b]);
                meta.extend(boxed(b"iref", &[&[0; 4][..], &relation].concat()));
            }
            boxed(b"meta", &meta)
        };
        assert_eq!(heif_reason(&collection(None))?, Some(COLLECTION));
        assert!(heif_has_multiple_assets(&collection(None))?);
        for tag in [b"thmb", b"auxl", b"dimg"] {
            assert_eq!(heif_reason(&collection(Some(tag)))?, None);
        }
        assert_eq!(heif_reason(&collection(Some(b"cdsc")))?, Some(COLLECTION));
        let motion = boxed(b"mpvd", &boxed(b"ftyp", b"isom\0\0\0\0"));
        assert_eq!(heif_reason(&motion)?, Some(MOTION));
        assert!(heif_has_multiple_assets(&motion)?);
        assert!(heif_has_multiple_assets(
            &[motion.clone(), boxed(b"st3d", &[0; 5])].concat()
        )?);
        assert!(!heif_has_multiple_assets(&boxed(b"mdat", &motion))?);
        assert_eq!(heif_reason(&boxed(b"mdat", &motion))?, None);
        assert_eq!(
            heif_reason(&boxed(b"hdlr", b"\0\0\0\0\0\0\0\0soun"))?,
            Some(MOTION)
        );
        Ok(())
    }

    #[test]
    fn special_media_xmp_preserves_alternate_field_encodings() {
        for packet in [
            r#"<r xmlns:cam="http://ns.google.com/photos/1.0/camera/" cam:MotionPhoto = "&#49;"/>"#,
            "<GCamera:MicroVideo> True </GCamera:MicroVideo>",
            r#"<r xmlns:i="http://ns.google.com/photos/1.0/container/item/"><i:Semantic>MotionPhoto</i:Semantic></r>"#,
        ] {
            assert_eq!(xmp_reason(packet.as_bytes()), Some(MOTION));
        }
        assert_eq!(
            xmp_reason(b"GCamera:MotionPhoto='0' GCamera:MotionPhotoVersion='1'"),
            None
        );
        assert_eq!(
            xmp_reason(b"urn:com:apple:photo:2020:aux:hdrgainmap"),
            Some(GAIN_MAP)
        );
    }

    #[test]
    fn special_media_motion_sidecar_blocks_publication_and_legacy_replacement() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("frame.jpg");
        image::RgbImage::new(8, 8).save(&src)?;
        let sidecar = src.with_extension("xmp");
        for value in [
            "cam:MotionPhoto = '1'",
            "<cam:MicroVideo> 1 </cam:MicroVideo>",
        ] {
            fs::write(
                &sidecar,
                format!(r#"<r xmlns:cam="http://ns.google.com/photos/1.0/camera/" {value}/>"#),
            )?;
            assert_eq!(advanced_original_only(&src)?, Some(MOTION));
            assert!(verify_advanced_replacement(&src, &src.with_extension("jxl")).is_err());
        }
        fs::write(
            &sidecar,
            r#"<r xmlns:cam="http://ns.google.com/photos/1.0/camera/" cam:MotionPhoto="0" cam:MotionPhotoVersion="1"/>"#,
        )?;
        assert_eq!(advanced_original_only(&src)?, None);
        Ok(())
    }

    #[test]
    fn special_media_jpeg_invalid_single_part_icc_stops_before_encoding() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("image.jpg");
        image::RgbImage::new(8, 8).save(&path)?;
        let rgb = fs::read(&path)?;
        for (size, count, blocked) in [(548u32, 1, true), (128, 1, false), (548, 2, true)] {
            let mut data = rgb[..2].to_vec();
            data.extend_from_slice(b"\xff\xe2\0\x90ICC_PROFILE\0\x01");
            data.push(count);
            data.extend_from_slice(&size.to_be_bytes());
            data.extend_from_slice(&[0; 124]);
            data.extend_from_slice(&rgb[2..]);
            fs::write(&path, data)?;
            assert_eq!(
                original_only(&path)?.is_some_and(|s| s.contains("ICC")),
                blocked
            );
        }
        Ok(())
    }

    #[test]
    fn special_media_jpeg_multipart_icc_checks_logical_header_and_all_parts() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("split.jpg");
        image::RgbImage::new(8, 8).save(&path)?;
        let jpeg = fs::read(&path)?;
        let check = |parts: &[(u8, u8, &[u8])]| -> Result<Option<&'static str>> {
            let mut data = jpeg[..2].to_vec();
            for &(index, count, part) in parts {
                data.extend_from_slice(b"\xff\xe2");
                data.extend_from_slice(&u16::try_from(16 + part.len())?.to_be_bytes());
                data.extend_from_slice(b"ICC_PROFILE\0");
                data.extend([index, count]);
                data.extend_from_slice(part);
            }
            data.extend_from_slice(&jpeg[2..]);
            fs::write(&path, data)?;
            let result = original_only(&path)?;
            assert_eq!(jxl_retention(&path)?, result);
            Ok(result)
        };
        let mut profile = [0_u8; 132];
        profile[..4].copy_from_slice(&132_u32.to_be_bytes());
        profile[16..20].copy_from_slice(b"RGB ");
        profile[36..40].copy_from_slice(b"acsp");
        let a = (1, 2, &profile[..3]);
        let b = (2, 2, &profile[3..]);
        assert_eq!(check(&[a, b])?, None);
        assert_eq!(check(&[b, a])?, None);
        for parts in [
            [a, a],
            [a, (2, 3, b.2)],
            [a, (0, 2, b.2)],
            [a, (2, 2, &profile[3..131])],
        ] {
            assert!(check(&parts)?.is_some_and(|reason| reason.contains("ICC")));
        }
        profile[16..20].copy_from_slice(b"CMYK");
        assert!(
            check(&[(2, 2, &profile[18..]), (1, 2, &profile[..18])])?
                .is_some_and(|reason| reason.contains("CMYK"))
        );
        Ok(())
    }

    #[test]
    fn special_media_jpeg_precision_and_components_are_not_guessed_from_names() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("image.jpg");
        image::RgbImage::new(8, 8).save(&path)?;
        let rgb = fs::read(&path)?;
        let sof = rgb.windows(2).position(|b| b == [0xff, 0xc0]).unwrap();
        for (precision, channels, protect) in [(8, 3, false), (8, 4, true), (12, 3, true)] {
            let mut data = rgb.clone();
            data[sof + 4] = precision;
            data[sof + 9] = channels;
            fs::write(&path, data)?;
            assert_eq!(original_only(&path)?.is_some(), protect);
        }
        Ok(())
    }

    #[test]
    fn special_media_jxl_gain_map_in_plain_or_compressed_box() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("picture");
        for name in [b"jhgm", b"brob"] {
            fs::write(
                &path,
                [
                    boxed(b"JXL ", b"\r\n\x87\n"),
                    boxed(name, b"jhgm\0"),
                    boxed(b"jxlc", b"\xff\x0a"),
                ]
                .concat(),
            )?;
            assert_eq!(jxl_reason(&path)?, Some(GAIN_MAP));
        }
        Ok(())
    }

    #[test]
    fn special_media_png_transfer_and_luminance_survive_extension_mismatch() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("picture.png");
        image::RgbImage::new(8, 8).save(&path)?;
        let data = fs::read(&path)?;
        let input = dir.path().join("picture.jpg");
        for (kind, values, protected) in [
            (b"cICP", &[9, 16, 0, 1][..], true),
            (b"cICP", &[9, 18, 0, 1], true),
            (b"cICP", &[1, 13, 0, 1], false),
            (b"cLLI", &[0; 8], true),
            (b"mDCV", &[0; 24], true),
            (b"tEXt", b"Note\0cICP", false),
        ] {
            let payload = [kind.as_slice(), values].concat();
            let len = u32::try_from(values.len())?.to_be_bytes();
            let crc = crc32fast::hash(&payload).to_be_bytes();
            fs::write(
                &input,
                [&data[..33], &len, &payload, &crc, &data[33..]].concat(),
            )?;
            assert_eq!(original_only(&input)?, protected.then_some(HDR));
            assert_eq!(jxl_retention(&input)?, protected.then_some(HDR));
            assert_eq!(require_replaceable(&input).is_err(), protected);
        }
        Ok(())
    }

    #[test]
    fn special_media_hdr_requires_an_unambiguous_source_and_a_verified_output() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("source.png");
        image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::new(8, 8).save(&path)?;
        let png = fs::read(&path)?;
        let chunk = |data: &[u8]| {
            [
                &u32::try_from(data.len() - 4).unwrap().to_be_bytes()[..],
                data,
                &crc32fast::hash(data).to_be_bytes(),
            ]
            .concat()
        };
        for transfer in [16, 18] {
            let cicp = chunk(&[b'c', b'I', b'C', b'P', 9, transfer, 0, 1]);
            for extra in [
                Vec::new(),
                cicp.clone(),
                chunk(b"sTER\0"),
                chunk(b"cLLI\0\0\0\0\0\0\0\0"),
            ] {
                fs::write(&path, [&png[..33], &cicp, &extra, &png[33..]].concat())?;
                assert_eq!(original_only(&path)?, Some(HDR));
                assert_eq!(jxl_retention(&path)?.is_none(), extra.is_empty());
                assert!(require_verified_replacement(&path, &path).is_err());
            }
        }
        let mixed = b"hdrgm:Version GPano:ProjectionType";
        assert!(declares_gain_map(mixed));
        assert_eq!(xmp_without_gain_map(mixed), Some(SPATIAL));
        Ok(())
    }

    #[test]
    fn special_media_stereo_png_and_compressed_xmp_cannot_authorize_old_cleanup() -> Result<()> {
        use std::io::Write;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("panorama.png");
        image::ImageBuffer::<image::Rgba<u16>, Vec<u16>>::new(16, 8).save(&path)?;
        assert_eq!(original_only(&path)?, None);
        let png = fs::read(&path)?;
        let mut compressor =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        compressor.write_all(b"<GPano:ProjectionType>equirectangular</GPano:ProjectionType>")?;
        let compressed = compressor.finish()?;
        for chunk in [
            b"sTER\0".to_vec(),
            b"tEXtXML:com.adobe.xmp\0GPano:ProjectionType".to_vec(),
            [b"zTXtXML:com.adobe.xmp\0\0".as_slice(), &compressed].concat(),
            b"iTXtXML:com.adobe.xmp\0\0\0\0\0GPano:ProjectionType".to_vec(),
            [b"iTXtXML:com.adobe.xmp\0\x01\0\0\0".as_slice(), &compressed].concat(),
        ] {
            let len = u32::try_from(chunk.len() - 4)?.to_be_bytes();
            let crc = crc32fast::hash(&chunk).to_be_bytes();
            fs::write(&path, [&png[..33], &len, &chunk, &crc, &png[33..]].concat())?;
            assert_eq!(original_only(&path)?, Some(SPATIAL));
            assert!(require_replaceable(&path).is_err());
        }
        Ok(())
    }

    #[test]
    fn special_media_non_raster_hdr_and_sidecar_only_vr() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("flat.jpg");
        for bytes in [
            b"PF\n8 8\n-1\n".as_slice(),
            b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n",
            b"DDS synthetic",
        ] {
            fs::write(&src, bytes)?;
            assert!(original_only(&src)?.is_some());
        }
        let xmp = src.with_extension("xmp");
        fs::write(&xmp, "<dc:title>VR tour</dc:title>")?;
        assert_eq!(sidecar_reason(&xmp)?, None);
        fs::write(
            &xmp,
            r#"<rdf:Description xmlns:p="http://ns.google.com/photos/1.0/panorama/" p:ProjectionType="equirectangular"/>"#,
        )?;
        assert_eq!(sidecar_reason(&xmp)?, Some(SPATIAL));
        Ok(())
    }

    #[test]
    fn special_media_jpeg_uses_structured_markers() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("proof.jpg");
        image::RgbImage::new(8, 8).save(&path)?;
        let jpeg = fs::read(&path)?;
        for (marker, payload, protected) in [
            (0xe2, b"MPF\0".as_slice(), true),
            (0xe2, b"urn:iso:std:iso:ts:21496:-1\0", true),
            (0xe1, b"http://ns.adobe.com/xap/1.0/\0hdrgm:Version", true),
            (
                0xe1,
                b"http://ns.adobe.com/xap/1.0/\0GCamera:MotionPhoto=\"1\"",
                true,
            ),
            (0xe1, b"http://ns.adobe.com/xap/1.0/\0GDepth:Data", true),
            (
                0xe1,
                b"http://ns.adobe.com/xap/1.0/\0GPano:ProjectionType",
                true,
            ),
            (
                0xe1,
                b"http://ns.adobe.com/xap/1.0/\0http://ns.google.com/photos/1.0/panorama/",
                true,
            ),
            (0xe1, b"http://ns.adobe.com/xap/1.0/\0GImage:Data", true),
            (0xfe, b"GPano:ProjectionType", false),
            (
                0xe1,
                b"http://ns.adobe.com/xap/1.0/\0GCamera:MotionPhoto=\"0\" title=\"gainmap\"",
                false,
            ),
            (0xfe, b"MPF\0hdrgm:Version", false),
        ] {
            let len = u16::try_from(payload.len() + 2)?.to_be_bytes();
            fs::write(
                &path,
                [&jpeg[..2], &[0xff, marker], &len, payload, &jpeg[2..]].concat(),
            )?;
            assert_eq!(original_only(&path)?.is_some(), protected);
        }
        Ok(())
    }
}

#[cfg(test)]
mod association_tests {
    use super::*;
    #[test]
    fn special_media_pairing_remains_identifiable_after_an_independent_rename() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let photo = tmp.path().join("single.bin");
        let note = b"Apple iOS\0\0\x01MM\0\x01\0\x11\0\x02\0\0\0\x05\0\0\0\x20\0\0\0\0TEST\0";
        let exif = [b"Exif\0\0".as_slice(), note].concat();
        let length = u16::try_from(exif.len() + 2)?.to_be_bytes();
        std::fs::write(
            &photo,
            [b"\xff\xd8\xff\xe1".as_slice(), &length, &exif, b"\xff\xd9"].concat(),
        )?;
        assert_eq!(original_only(&photo)?, Some(MOTION));
        let mut other = note.to_vec();
        other[17] = 0x10;
        assert!(!super::super::live_photo::apple_pairing_tag(&other));
        assert!(!super::super::live_photo::apple_pairing_tag(b"Apple iOS\0"));
        assert!(xmp_reason(br#"<x title="Portrait MotionPhoto apple"/>"#).is_none());
        assert_eq!(xmp_reason(br#"<i xmlns:t="http://ns.google.com/photos/1.0/container/item/" t:Semantic="MotionPhoto"/>"#),Some(MOTION));
        Ok(())
    }
}
