//! Positive compression evidence for a decoded static AVIF. A 4:4:4 codec
//! property alone says nothing about quantization inside the AV1 frame.

use crate::common_utils::{find_any_box_recursive, resolve_tool_path};
use crate::image_detection::CompressionType;
use crate::unified_error::{ImgQualityError, Result};
use std::{collections::BTreeMap, path::Path, process::Command, time::Duration};

/// Called after the strict still-container/avifdec checks and before the
/// post-probe source hash. Only a simple image can prove pixel losslessness.
pub(super) fn proven_static_compression(
    path: &Path,
    data: &[u8],
    tiles: Vec<u32>,
) -> Result<CompressionType> {
    let Some(ffmpeg) = resolve_tool_path(crate::constants::TOOL_FFMPEG) else {
        return Ok(CompressionType::Unknown);
    };
    if resolve_tool_path(crate::constants::TOOL_AVIFDEC).is_none() {
        return Ok(CompressionType::Unknown);
    }
    // Bound the number of temporary streams and decoder probes for a derived
    // grid. Subsampled grids have already been decided without spawning FFmpeg.
    let grid = !tiles.is_empty();
    let (item_ids, lossless_layout) = if grid {
        if tiles.len() > 16 {
            tracing::debug!(
                tile_count = tiles.len(),
                "AVIF grid exceeds the frame inspection budget"
            );
            return Ok(CompressionType::Unknown);
        }
        (tiles, false)
    } else if let Some(planes) = simple_plane_ids(data)? {
        planes
    } else {
        tracing::debug!("AVIF item layout does not prove which coded planes to inspect");
        return Ok(CompressionType::Unknown);
    };
    // Select by HEIF item ID. Older demuxers which cannot expose an alpha
    // item individually cannot establish the required evidence.
    let scratch = crate::media_conversion_gate::private_media_tempdir("mfb-av1-")?;
    let mut extract = Command::new(&ffmpeg);
    extract
        .args([
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "file",
            "-f",
            "mov",
            "-i",
        ])
        .arg(crate::safe_path_arg(path).as_ref());
    let mut streams = Vec::with_capacity(item_ids.len());
    for id in &item_ids {
        let target = scratch.path().join(format!("{id}.obu"));
        extract
            .arg("-map")
            .arg(format!("0:i:{id}"))
            .args(["-c", "copy", "-f", "obu"])
            .arg(&target);
        streams.push(target);
    }
    let run = |command: &mut Command| {
        crate::process_runner::run_command_with_liveness_timeout(
            command,
            Duration::from_secs(15),
            Duration::from_secs(60),
            "AV1 frame inspection",
        )
    };
    if !run(&mut extract)?.status.success() {
        tracing::debug!(
            ?item_ids,
            "AVIF coded streams could not be isolated by item ID"
        );
        return Ok(CompressionType::Unknown);
    }
    let mut all_lossless = true;
    let mut any_lossy = false;
    for (index, stream) in streams.iter().enumerate() {
        // Inspect only the selected elementary stream. Container metadata and
        // filenames are never interpreted as evidence in the field parser.
        let output = run(Command::new(&ffmpeg)
            .args([
                "-nostdin",
                "-hide_banner",
                "-nostats",
                "-xerror",
                "-f",
                "obu",
                "-i",
            ])
            .arg(stream)
            .args([
                "-map",
                "0:v:0",
                "-c",
                "copy",
                "-bsf:v",
                "trace_headers",
                "-f",
                "null",
                "-",
            ]))?;
        if !output.status.success() {
            tracing::debug!(
                item_id = item_ids[index],
                "AVIF frame header inspection failed"
            );
            return Ok(CompressionType::Unknown);
        }
        let trace = String::from_utf8_lossy(&output.stderr);
        let (frames, fields) = trace_fields(&trace);
        let lossy = frame_trace_lossy(frames, &fields);
        tracing::debug!(item_id = item_ids[index], grid, frames,
            base_q_idx = ?fields.get("base_q_idx"), lossy, "AVIF frame inspection");
        if grid && lossy {
            // One quantized constituent proves loss. Never infer a lossless
            // assembled image from the absence of a quantized tile.
            return Ok(CompressionType::Lossy);
        }
        all_lossless &= frame_trace_lossless(frames, &fields, index > 0);
        any_lossy |= lossy;
    }
    if any_lossy {
        Ok(CompressionType::Lossy)
    } else if all_lossless && lossless_layout {
        Ok(CompressionType::Lossless)
    } else {
        Ok(CompressionType::Unknown)
    }
}

fn simple_plane_ids(data: &[u8]) -> Result<Option<(Vec<u32>, bool)>> {
    if [*b"clap", *b"a1lx", *b"lsel", *b"tmap", *b"moov"]
        .iter()
        .any(|kind| find_any_box_recursive(data, *kind))
    {
        return Ok(None);
    }
    let context = super::image_heic_analysis::read_heif_context_with_project_limits(data)?;
    let primary = context
        .primary_image_handle()
        .map_err(|e| ImgQualityError::AnalysisError(format!("AVIF primary image: {e}")))?;
    if context.image_ids() != [primary.item_id()]
        || primary.number_of_thumbnails() != 0
        || primary.number_of_depth_images() != 0
        || primary.is_premultiplied_alpha()
    {
        return Ok(None);
    }
    // The container's nclx profile may override what the AV1 sequence says.
    // A limited range or non-identity RGB conversion is insufficient proof.
    // Rotation and mirroring leave frame quantization observable for original-format
    // delivery. A flattened lossless conversion still needs the display transform.
    let transformed = [*b"irot", *b"imir"]
        .iter()
        .any(|kind| find_any_box_recursive(data, *kind));
    let lossless_layout = !transformed
        && !primary.color_profile_nclx().is_some_and(|profile| {
            profile.full_range_flag() == 0
                || (profile.matrix_coefficients() != libheif_rs::MatrixCoefficients::RGB_GBR
                    && !matches!(
                        primary.preferred_decoding_colorspace(),
                        Ok(libheif_rs::ColorSpace::Monochrome)
                    ))
        });
    let mut item_ids = vec![primary.item_id()];
    let aux = primary.auxiliary_images(None);
    if aux.len() != usize::from(primary.has_alpha_channel()) {
        return Ok(None);
    }
    for plane in aux {
        if plane.auxiliary_type().ok().as_deref()
            != Some("urn:mpeg:mpegB:cicp:systems:auxiliary:alpha")
            || (plane.width(), plane.height()) != (primary.width(), primary.height())
        {
            return Ok(None);
        }
        item_ids.push(plane.item_id());
    }
    if !super::image_formats::heif_items::only_coded_planes(data, &item_ids) {
        return Ok(None);
    }
    Ok(Some((item_ids, lossless_layout)))
}

// Conflicting repeated fields are not evidence.
fn trace_fields(trace: &str) -> (usize, BTreeMap<&str, Option<&str>>) {
    let mut fields = BTreeMap::new();
    let mut frames = 0;
    for line in trace.lines() {
        let Some((_, body)) = line
            .strip_prefix("[trace_headers @ ")
            .and_then(|line| line.split_once("] "))
        else {
            continue;
        };
        if body == "Frame Header" {
            frames += 1;
        }
        let Some((syntax, value)) = body.rsplit_once(" = ") else {
            continue;
        };
        let Some(name) = syntax.split_ascii_whitespace().nth(1) else {
            continue;
        };
        // The demuxer may repeat the sequence header as codec extradata.
        // A conflicting repeated field supplies no positive evidence.
        fields
            .entry(name)
            .and_modify(|prior| {
                if *prior != Some(value) {
                    *prior = None;
                }
            })
            .or_insert(Some(value));
    }
    (frames, fields)
}

fn frame_trace_lossy(frames: usize, fields: &BTreeMap<&str, Option<&str>>) -> bool {
    frames == 1
        && fields.get("still_picture") == Some(&Some("1"))
        && fields.get("segmentation_enabled") == Some(&Some("0"))
        && matches!(fields.get("delta_q_present"), Some(Some("0" | "1")))
        && fields
            .get("base_q_idx")
            .and_then(|value| *value)
            .and_then(|value| value.parse::<u8>().ok())
            .is_some_and(|value| value > 0)
}

/// Conservative subset of AV1 `AllLossless`: a single still frame with no
/// quantizer deltas, segment overrides, super-resolution or synthesized grain.
fn frame_trace_lossless(frames: usize, fields: &BTreeMap<&str, Option<&str>>, alpha: bool) -> bool {
    let is = |name: &str, value: &str| fields.get(name) == Some(&Some(value));
    let inactive = |enabled: &str, used: &str| {
        (is(enabled, "0") && !fields.contains_key(used)) || (is(enabled, "1") && is(used, "0"))
    };
    if frames != 1
        || !is("still_picture", "1")
        || !inactive("enable_superres", "use_superres")
        || !inactive("film_grain_params_present", "apply_grain")
        || fields.contains_key("delta_q_present")
        || !is("base_q_idx", "0")
        || !is("segmentation_enabled", "0")
        || !is("delta_q_y_dc.delta_coded", "0")
    {
        return false;
    }
    if is("mono_chrome", "1") {
        return is("color_range", "1")
            && !is("seq_profile", "1")
            && !fields.contains_key("delta_q_u_dc.delta_coded");
    }
    // BT.709 primaries + sRGB transfer + identity matrix imply full range
    // and no subsampling; AV1 omits the color_range bit in that branch.
    let implicit_rgb = is("color_primaries", "1")
        && is("transfer_characteristics", "13")
        && is("matrix_coefficients", "0");
    // Profile 1 omits mono_chrome. A missing or contradictory signalled
    // field must never be interpreted as an implied zero.
    let rgb = if is("seq_profile", "1") {
        !fields.contains_key("mono_chrome")
    } else {
        is("mono_chrome", "0")
    };
    let separate = is("separate_uv_delta_q", "1");
    let v_coded = fields.contains_key("delta_q_v_dc.delta_coded")
        || fields.contains_key("delta_q_v_ac.delta_coded");
    !alpha
        && rgb
        && is("matrix_coefficients", "0")
        && (implicit_rgb
            || (is("color_range", "1") && (is("seq_profile", "1") || is("subsampling_x", "0"))))
        && is("delta_q_u_dc.delta_coded", "0")
        && is("delta_q_u_ac.delta_coded", "0")
        && if separate && is("diff_uv_delta", "1") {
            is("delta_q_v_dc.delta_coded", "0") && is("delta_q_v_ac.delta_coded", "0")
        } else {
            !v_coded
                && ((separate && is("diff_uv_delta", "0"))
                    || (is("separate_uv_delta_q", "0") && !fields.contains_key("diff_uv_delta")))
        }
}

#[cfg(test)]
mod tests {
    use super::{frame_trace_lossy, trace_fields};
    use crate::ToolBuilder;

    #[test]
    fn lossless_requires_consistent_chroma_and_frame_controls() {
        let mut fields = [
            "segmentation_enabled",
            "base_q_idx",
            "delta_q_y_dc.delta_coded",
            "delta_q_u_dc.delta_coded",
            "delta_q_u_ac.delta_coded",
            "matrix_coefficients",
            "enable_superres",
            "film_grain_params_present",
            "separate_uv_delta_q",
        ]
        .into_iter()
        .map(|key| (key, Some("0")))
        .collect::<std::collections::BTreeMap<_, _>>();
        for key in ["seq_profile", "still_picture", "color_range"] {
            fields.insert(key, Some("1"));
        }
        assert!(super::frame_trace_lossless(1, &fields, false));
        fields.insert("enable_superres", Some("1"));
        assert!(!super::frame_trace_lossless(1, &fields, false));
        fields.insert("use_superres", Some("0"));
        assert!(super::frame_trace_lossless(1, &fields, false));
        fields.insert("delta_q_v_dc.delta_coded", Some("1"));
        assert!(!super::frame_trace_lossless(1, &fields, false));
        fields.remove("delta_q_v_dc.delta_coded");
        fields.insert("diff_uv_delta", None);
        assert!(!super::frame_trace_lossless(1, &fields, false));
    }

    #[test]
    fn oriented_avif_accepts_lossy_frame_proof_without_admitting_a_flattened_lossless_copy()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let png = root.path().join("source.png");
        image::RgbImage::from_fn(48, 32, |x, y| {
            image::Rgb([
                x.to_le_bytes()[0],
                y.to_le_bytes()[0],
                (x ^ y).to_le_bytes()[0],
            ])
        })
        .save(&png)?;
        for (transform, quality, expected) in [
            ("--irot", 70, super::CompressionType::Lossy),
            ("--imir", 100, super::CompressionType::Unknown),
        ] {
            let avif = root.path().join(format!("oriented-{quality}.avif"));
            let mut encoder = crate::AvifencBuilder::new();
            let run = encoder
                .jobs("1")
                .speed(8)
                .quality(quality)
                .yuv("444")
                .cicp("1/13/0")
                .arg(transform)
                .arg("1")
                .input(&png)
                .output(&avif)
                .build()
                .output()?;
            anyhow::ensure!(
                run.status.success(),
                "synthetic AVIF encode failed: {}",
                String::from_utf8_lossy(&run.stderr)
            );
            assert_eq!(
                super::proven_static_compression(&avif, &std::fs::read(&avif)?, Vec::new())?,
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn avif_grid_checks_the_referenced_tiles_before_admission() -> anyhow::Result<()> {
        use super::CompressionType;
        use crate::image::modern_lossy_static::scan_fast_img_static_candidates;
        let root = tempfile::tempdir()?;
        let png = root.path().join("source.png");
        image::RgbImage::from_fn(256, 256, |x, y| {
            image::Rgb([x.to_le_bytes()[0], y.to_le_bytes()[0], 100])
        })
        .save(&png)?;
        for (yuv, quality, expected) in [
            ("420", 70, CompressionType::Lossy),
            ("444", 70, CompressionType::Lossy),
            ("444", 100, CompressionType::Unknown),
        ] {
            let path = root.path().join(format!("grid-{yuv}-{quality}.avif"));
            let run = crate::AvifencBuilder::new()
                .jobs("1")
                .speed(8)
                .quality(quality)
                .yuv(yuv)
                .arg("--grid")
                .arg("2x2")
                .input(&png)
                .output(&path)
                .build()
                .output()?;
            anyhow::ensure!(
                run.status.success(),
                "synthetic AVIF grid encode failed: {}",
                String::from_utf8_lossy(&run.stderr)
            );
            let bytes = std::fs::read(&path)?;
            let (header, tiles) = crate::image_formats::avif::compression_evidence(&bytes, &path)?;
            assert_eq!(tiles.len(), 4);
            assert_eq!(
                header,
                if yuv == "420" {
                    CompressionType::Lossy
                } else {
                    CompressionType::Unknown
                }
            );
            let scan = scan_fast_img_static_candidates(root.path(), std::slice::from_ref(&path))?;
            assert!(scan.probe_failures.is_empty(), "{:?}", scan.probe_failures);
            assert!(scan.lossless_sources.is_empty());
            assert_eq!(
                scan.candidates.len(),
                usize::from(expected == CompressionType::Lossy)
            );
            assert_eq!(
                scan.retained.len(),
                usize::from(expected == CompressionType::Unknown)
            );
            if yuv == "420" {
                // Replace the second tile ID with a duplicate of the first.
                let mut malformed = bytes;
                let ids = malformed
                    .windows(4)
                    .position(|part| part == b"dimg")
                    .unwrap()
                    + 8;
                malformed.copy_within(ids..ids + 2, ids + 2);
                assert_eq!(
                    crate::image_formats::avif::classify_compression(&malformed, &path)?,
                    CompressionType::Unknown
                );
            }
        }
        Ok(())
    }

    fn is_lossy(trace: &str) -> bool {
        let (frames, fields) = trace_fields(trace);
        frame_trace_lossy(frames, &fields)
    }

    #[test]
    fn lossy_requires_unambiguous_nonzero_frame_quantizer() {
        let trace = "[trace_headers @ 1] Frame Header\n\
[trace_headers @ 1] 0 still_picture 1 = 1\n\
[trace_headers @ 1] 0 base_q_idx 00000001 = 1\n\
[trace_headers @ 1] 0 segmentation_enabled 0 = 0\n\
[trace_headers @ 1] 0 delta_q_present 0 = 0\n";
        assert!(is_lossy(trace));
        assert!(!is_lossy(&trace.replace("00000001 = 1", "00000000 = 0")));
        assert!(is_lossy(
            &trace.replace("delta_q_present 0 = 0", "delta_q_present 1 = 1")
        ));
        assert!(!is_lossy(&trace.replace(
            "segmentation_enabled 0 = 0",
            "segmentation_enabled 1 = 1"
        )));
        assert!(!is_lossy(&format!(
            "{trace}[trace_headers @ 1] 0 base_q_idx 00000000 = 0\n"
        )));
        assert!(!is_lossy(&format!(
            "{trace}[trace_headers @ 1] Frame Header\n"
        )));
        assert!(!is_lossy(
            &trace.replace("base_q_idx 00000001 = 1", "base_q_idx 999 = 999")
        ));
        assert!(!is_lossy(
            &trace.replace("delta_q_present", "unknown_field")
        ));
        assert!(!is_lossy(&format!(
            "{trace}[trace_headers @ 1] 0 delta_q_present 1 = 1\n"
        )));
    }
}
