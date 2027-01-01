//! Advanced workers can restrict their inventory to sources outside regular delivery.
//! Apply this before checkpoints, disk reservation and any output publication.
use super::FastVidOriginal;
use crate::batch::{AdmittedMediaFile, Summary};
use crate::image::format_detect::FormatKind;
use crate::live_photo::LivePhotoScan;
use crate::media_meta_utils::GifMotion;
use anyhow::Result;
use std::path::Path;

/// Part of both the delivery fingerprint and the cleanup authorization.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Deserialize, serde::Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct AdvancedRegularPolicy {
    pub merge_xmp: bool,
    pub prefer_mov: bool,
    pub special_media: bool,
    pub allow_lossy: bool,
    pub include_veryslow: bool,
    pub av1: bool,
    /// Legacy checkpoints never admitted repaired GIFs.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub vid_repair: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub regular_vid_only: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub lossless_repair: bool,
    /// Bind resume to the original quality policy. Old records use the default limits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_quality_bits: Option<[u64; 4]>,
}

#[must_use]
pub fn advanced_allows_lossy() -> bool {
    std::env::var_os("PEMIA_ADVANCED_ALLOW_LOSSY").is_some_and(|v| v == "1")
        && std::env::var_os("PEMIA_ADVANCED_DELETE_SOURCE").is_none()
        && std::env::var_os("PEMIA_VERIFY_IN_PLACE_REMOVAL").is_none()
}

#[must_use]
pub fn advanced_regular_policy() -> AdvancedRegularPolicy {
    let enabled = |name| std::env::var_os(name).is_none_or(|v| v == "1");
    AdvancedRegularPolicy {
        merge_xmp: enabled("PEMIA_ADVANCED_MERGE_XMP"),
        prefer_mov: enabled("PEMIA_ADVANCED_PREFER_MOV"),
        special_media: enabled("PEMIA_ADVANCED_SPECIAL_MEDIA"),
        allow_lossy: advanced_allows_lossy(),
        include_veryslow: std::env::var_os("PEMIA_VID_VERYSLOW").is_some_and(|v| v == "1"),
        av1: std::env::var_os("PEMIA_ADVANCED_AV1").is_some_and(|v| v == "1"),
        vid_repair: crate::runtime_config::advanced_vid_repair(),
        regular_vid_only: crate::runtime_config::regular_vid_only(),
        lossless_repair: crate::runtime_config::lossless_repair(),
        video_quality_bits: crate::video_explorer::VideoQualityLimits::current()
            .ok()
            .and_then(crate::video_explorer::VideoQualityLimits::binding),
    }
}

#[must_use]
pub fn exclude_regular() -> bool {
    std::env::var_os("PEMIA_ADVANCED_EXCLUDE_REGULAR").is_some_and(|v| v == "1")
}

/// # Errors
/// Rejects overwrites that could replace a same-stem excluded original.
pub fn check_advanced_overwrite(force: bool, in_place: bool) -> Result<()> {
    anyhow::ensure!(
        !(force && in_place && exclude_regular()),
        "Disable force overwrite or use a separate output for advanced-only processing"
    );
    Ok(())
}

pub enum OriginalProbe {
    Eligible(FormatKind),
    Lossless(FormatKind),
    StaticGif,
    Outside,
}

/// Share the regular VID classifier with advanced exclusion, including historical checkpoints.
///
/// # Errors
/// A failed content probe must not widen the processing scope.
pub fn probe_original(
    original: FastVidOriginal,
    path: &Path,
    lossless: bool,
) -> Result<OriginalProbe> {
    if original != FastVidOriginal::HevcMov {
        match crate::media_meta_utils::gif_motion(path)? {
            GifMotion::Animated => return Ok(OriginalProbe::Eligible(FormatKind::Gif)),
            GifMotion::Still => return Ok(OriginalProbe::StaticGif),
            GifMotion::NotGif if original == FastVidOriginal::AnimatedGif => {
                return Ok(OriginalProbe::Outside);
            }
            GifMotion::NotGif => {}
        }
    }
    if let Some(kind) = crate::ffprobe::validate_hvc1_video(path)? {
        return Ok(OriginalProbe::Eligible(kind));
    }
    if original == FastVidOriginal::AppleVid
        && lossless
        && let Some(kind) = crate::image::vid_delivery::lossless_mov::admit(path)?
    {
        return Ok(OriginalProbe::Lossless(kind));
    }
    Ok(OriginalProbe::Outside)
}

#[derive(Clone, Copy)]
pub enum RegularScope {
    Image,
    Video,
}

/// Check both regular routes by content before either advanced worker runs.
///
/// Reuse one directory index per scan and call `live.verify_unchanged()` at the end.
///
/// # Errors
/// Propagates inconclusive probes. The source must stay outside both queues.
pub fn regular_coverage(path: &Path, live: &mut LivePhotoScan) -> Result<bool> {
    use crate::image::format_detect::detect_regular_file_format;
    crate::media_conversion_gate::reject_suspected_apate_wrapper(path)?;
    let kind = detect_regular_file_format(path)?;
    // The regular VID probe also recognizes AVI, which has no FormatKind variant.
    if matches!(
        kind,
        FormatKind::Gif
            | FormatKind::Mov
            | FormatKind::Mp4
            | FormatKind::Mkv
            | FormatKind::Webm
            | FormatKind::Unknown
    ) && matches!(
        probe_original(FastVidOriginal::AppleVid, path, true)?,
        OriginalProbe::Eligible(_) | OriginalProbe::Lossless(_)
    ) {
        return Ok(!live.is_live(path)?);
    }
    Ok(crate::image::modern_lossy_static::regular_scope(
        path, kind, live,
    )?)
}

/// # Errors
/// Rejects inconclusive or changed content during a single-file inspection.
pub fn covered_by_regular(path: &Path) -> Result<bool> {
    let mut live = LivePhotoScan::default();
    let observed = AdmittedMediaFile::from_metadata(path, &std::fs::symlink_metadata(path)?)?;
    let covered = regular_coverage(path, &mut live)?;
    observed.verify_regular_file_unchanged()?;
    live.verify_unchanged()?;
    Ok(covered)
}

/// Keep the original validation diagnosis when advanced-only admission runs first.
#[must_use]
pub fn regular_probe_failure_code(error: &anyhow::Error) -> &'static str {
    if let Some(crate::UnifiedError::AnalysisError(reason)) = error.downcast_ref()
        && let Some(code) = crate::image::modern_lossy_static::static_failure_code(reason)
    {
        return code;
    }
    crate::ffprobe::movie_failure_code(error).unwrap_or("regular_scope_probe_failed")
}

/// Both inventory and final verification must apply the same direction of the filter.
/// # Errors
/// Propagates uncertain media identity or pairing.
pub fn scope_excludes(path: &Path, live: &mut LivePhotoScan) -> Result<bool> {
    if crate::runtime_config::regular_vid_only() {
        crate::media_conversion_gate::reject_suspected_apate_wrapper(path)?;
        return Ok(!matches!(
            probe_original(FastVidOriginal::AppleVid, path, true)?,
            OriginalProbe::Eligible(_) | OriginalProbe::Lossless(_)
        ) || live.is_live(path)?);
    }
    regular_coverage(path, live)
}

impl RegularScope {
    /// Filter the admitted snapshot and return outcomes for the entries removed from the queue.
    ///
    /// # Errors
    /// Refuses changed files, interrupted scans and fail-fast probe failures.
    pub fn filter(
        self,
        files: &mut Vec<AdmittedMediaFile>,
        errors: crate::BatchErrorMode,
    ) -> Result<Summary> {
        if !exclude_regular() && !crate::runtime_config::regular_vid_only() {
            return Ok(Summary::new());
        }
        self.filter_enabled(files, errors)
    }

    fn filter_enabled(
        self,
        files: &mut Vec<AdmittedMediaFile>,
        errors: crate::BatchErrorMode,
    ) -> Result<Summary> {
        let mut summary = Summary::new();
        let mut live = LivePhotoScan::default();
        let pipeline = match self {
            Self::Image => "img",
            Self::Video => "vid",
        };
        let progress = crate::progress::FileStageProgress::new(
            crate::numeric_cast::usize_to_u64(files.len()),
            crate::progress::FileProgressStage::StandardInputInventory,
        );
        for (index, file) in std::mem::take(files).into_iter().enumerate() {
            crate::batch_control::checkpoint()?;
            file.verify_regular_file_unchanged()?;
            let path = file.path();
            let decision = scope_excludes(path, &mut live);
            file.verify_regular_file_unchanged()?;
            match decision {
                Ok(true) => {
                    self.report_exclusion(path);
                    summary.ignore();
                }
                Ok(false) => files.push(file),
                Err(error) => {
                    let code = regular_probe_failure_code(&error);
                    let reason = format!("Regular scope check failed, source retained: {code}");
                    crate::infra::static_logs::log_file_failure_with_source_hash(
                        pipeline,
                        path,
                        &reason,
                        Some(code),
                        crate::infra::static_logs::FileFailurePhase::Admission,
                        None,
                    );
                    crate::batch_control::checkpoint()?;
                    if errors.is_fail_fast() {
                        return Err(error.context("Regular scope could not be verified"));
                    }
                    summary.fail(path.to_owned(), reason);
                }
            }
            progress.inspected_file();
            progress.set(crate::numeric_cast::usize_to_u64(index + 1));
        }
        progress.finish();
        live.verify_unchanged()?;
        tracing::info!(
            pipeline,
            excluded = summary.ignored,
            failed = summary.failed,
            selected = files.len(),
            "Delivery scope applied"
        );
        Ok(summary)
    }

    pub fn report_exclusion(self, path: &Path) {
        let reason = if crate::runtime_config::regular_vid_only() {
            "Outside regular VID coverage"
        } else {
            "Covered by regular processing, excluded from advanced scope"
        };
        match self {
            Self::Image => crate::progress_mode::image_ignored(path, reason, Some("regular_scope")),
            Self::Video => crate::progress_mode::video_ignored(path, reason, Some("regular_scope")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BatchErrorMode::LogAndContinue;
    use std::fs;

    const HEADER: &[u8] = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff";
    const FIRST: &[u8] = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x44\x01\x00";
    const SECOND: &[u8] = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x4c\x01\x00";

    #[test]
    fn regular_probe_failure_preserves_only_recognized_validation_reasons() {
        use crate::image::{format_detect, png_validation};
        for (reason, expected) in [
            (format_detect::AVIF_GRID_DIMENSIONS, "avif_grid_dimensions"),
            (png_validation::PNG_EDIT_DATA, "png_edit_data"),
            (png_validation::PNG_EXTRA_IEND, "png_extra_iend"),
            (png_validation::PNG_RANGE_HINTS, "png_range_hints"),
            ("PNG IDAT chunk CRC mismatch", "png_crc_mismatch"),
            (png_validation::PNG_TRAILING_DATA, "png_trailing_data"),
            (
                "failed to read PNG IDAT chunk CRC mismatch",
                "regular_scope_probe_failed",
            ),
        ] {
            let error = anyhow::Error::new(crate::UnifiedError::AnalysisError(reason.into()));
            assert_eq!(regular_probe_failure_code(&error), expected);
        }
        let error = anyhow::anyhow!(png_validation::PNG_EDIT_DATA);
        assert_eq!(
            regular_probe_failure_code(&error),
            "regular_scope_probe_failed"
        );
    }

    fn admit(path: &Path) -> Result<AdmittedMediaFile> {
        Ok(AdmittedMediaFile::from_metadata(
            path,
            &fs::symlink_metadata(path)?,
        )?)
    }

    #[test]
    fn excludes_regular_images_by_content_and_rejects_replaced_sources() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let jpeg = dir.path().join("misnamed.bmp");
        let bmp = dir.path().join("legacy.bmp");
        let annotated = dir.path().join("annotated.ppm");
        let pixels = image::RgbImage::new(4, 4);
        pixels.save_with_format(&jpeg, image::ImageFormat::Jpeg)?;
        pixels.save_with_format(&bmp, image::ImageFormat::Bmp)?;
        fs::write(&annotated, b"P6\n# synthetic note\n1 1\n255\nRGB")?;
        assert!(covered_by_regular(&jpeg)?);
        assert!(covered_by_regular(&bmp)?);
        assert!(!covered_by_regular(&annotated)?);
        let mut files = vec![admit(&jpeg)?, admit(&bmp)?, admit(&annotated)?];
        let summary = RegularScope::Image.filter_enabled(&mut files, LogAndContinue)?;
        assert_eq!((summary.ignored, summary.failed, files.len()), (2, 0, 1));
        assert_eq!(files[0].path(), annotated);
        fs::write(&annotated, b"changed")?;
        assert!(
            RegularScope::Image
                .filter_enabled(&mut files, LogAndContinue)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn excludes_animated_gif_and_never_queues_failed_probes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let animation = dir.path().join("motion.mp4");
        let still = dir.path().join("still.gif");
        let invalid = dir.path().join("trailing.gif");
        fs::write(&animation, [HEADER, FIRST, SECOND, b";"].concat())?;
        fs::write(&still, [HEADER, FIRST, b";"].concat())?;
        fs::write(&invalid, [HEADER, FIRST, SECOND, b";trailing"].concat())?;
        assert!(covered_by_regular(&animation)?);
        assert!(covered_by_regular(&still)?);
        assert!(covered_by_regular(&invalid).is_err());
        let mut files = vec![admit(&invalid)?, admit(&animation)?, admit(&still)?];
        let summary = RegularScope::Video.filter_enabled(&mut files, LogAndContinue)?;
        assert_eq!((summary.ignored, summary.failed, files.len()), (2, 1, 0));
        assert!(animation.exists() && invalid.exists());
        Ok(())
    }
}
