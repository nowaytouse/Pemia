//! Executes video conversions based on detection results (HEVC and AV1 support).

use crate::detection_api::Detection;
use crate::{Rational, Result, VidQualityError};

use foundation::MediaPrecision;
use foundation::analysis_cache::AnalysisCache;
use foundation::conversion_types::{
    ConversionConfig, ConversionOutput, ConversionStrategy, SelectedCodec, TargetVideoFormat,
};
use foundation::image::vid_delivery::{FlatAnimation, flat_animation_playback};
use foundation::{log_detail, log_success};
use std::path::Path;
use std::path::PathBuf;
// no-op (removed tracing::info)

fn convert_options_from_config(
    config: &ConversionConfig,
) -> foundation::conversion::ConvertOptions {
    foundation::delivery_codec_strategy::build_video_convert_options(
        &foundation::delivery_codec_strategy::RunDeliveryFlags::from_conversion_config(config),
    )
}

/// True when the asset is an animated **raster** (not a video container) that needs
/// `animated_image::convert_to_mp4_matched` preprocessing (JXL→APNG, WebP mux, etc.).
fn should_delegate_to_animated_mp4_matched(input: &Path, detection: &Detection) -> Result<bool> {
    match foundation::quality_matcher::SourceCodec::identify_by_content(input).map_err(|err| {
        VidQualityError::ConversionError(format!(
            "Failed to identify source codec for {}: {err}",
            input.display()
        ))
    })? {
        Some(codec) if codec.is_video() => return Ok(false),
        Some(codec) if codec.can_be_animated() => return Ok(true),
        _ => {}
    }
    let fmt = detection.format.to_ascii_lowercase();
    Ok(matches!(
        fmt.as_str(),
        "gif" | "webp" | "jxl" | "avif" | "heic" | "heif" | "apng" | "png" | "bmp"
    ))
}

fn animated_raster_has_alpha(input: &Path) -> bool {
    let ext = foundation::media_conversion_gate::path_extension_lowercase_or_empty(
        input,
        "animated_raster_alpha",
    );
    matches!(
        ext.as_str(),
        "webp" | "gif" | "jxl" | "apng" | "png" | "avif"
    )
}

fn concurrent_output_skip_conversion_output(
    input: &Path,
    detection: &Detection,
    strategy: ConversionStrategy,
) -> ConversionOutput {
    ConversionOutput {
        input_path: input.display().to_string(),
        output_path: String::new(),
        strategy,
        input_size: detection.file_size,
        output_size: 0,
        size_ratio: 1.0,
        success: true,
        message: "Skipped: output was created concurrently".to_string(),
        final_crf: 0.0,
        exploration_attempts: 0,
        blake3: None,
        ignored: false,
    }
}

fn task_result_to_conversion_output(
    input: &Path,
    detection: &Detection,
    strategy: ConversionStrategy,
    result: foundation::conversion::TaskResult,
    final_crf: f32,
    exploration_attempts: u8,
    cache: Option<&AnalysisCache>,
) -> Result<ConversionOutput> {
    if result.ignored {
        return Ok(ConversionOutput {
            input_path: input.display().to_string(),
            output_path: String::new(),
            strategy,
            input_size: detection.file_size,
            output_size: 0,
            size_ratio: 0.0,
            success: false,
            message: result.message,
            final_crf: 0.0,
            exploration_attempts: 0,
            blake3: result.blake3,
            ignored: true,
        });
    }

    if !result.success {
        let output_size = result.output_size.unwrap_or(detection.file_size);
        return Ok(ConversionOutput {
            input_path: input.display().to_string(),
            output_path: result
                .output_path
                .unwrap_or_else(|| input.display().to_string()),
            strategy,
            input_size: detection.file_size,
            output_size,
            size_ratio: if detection.file_size == 0 {
                1.0
            } else {
                Rational::from((output_size, detection.file_size)).to_f64()
            },
            success: false,
            message: result.message,
            final_crf: 0.0,
            exploration_attempts: 0,
            blake3: result.blake3,
            ignored: false,
        });
    }

    if result.skipped {
        // A carried-over original can have a nonempty output path and size.
        let strategy = ConversionStrategy {
            target: TargetVideoFormat::Skip,
            reason: result.message.clone(),
            ..strategy
        };
        let output_path = result.output_path.unwrap_or_else(|| {
            foundation::media_conversion_gate::delivery_pipeline_batch_audit(
                "animated_task_skip_missing_output_path",
                format!(
                    "{}: skip result missing output_path; reporting empty",
                    input.display()
                ),
            );
            String::new()
        });
        let (output_size, size_ratio) = if let Some(size) = result.output_size {
            let ratio = if detection.file_size > 0 {
                Rational::from((size, detection.file_size)).to_f64()
            } else {
                1.0_f64
            };
            (size, ratio)
        } else if Path::new(&output_path) == input {
            // In-place retention and Photos-incompatible skips create no output.
            (0, 1.0)
        } else {
            foundation::media_conversion_gate::delivery_pipeline_batch_audit(
                "animated_task_skip_missing_output_size",
                format!(
                    "{}: skip result missing output_size; size_ratio=1.0 (not fabricated 0/input)",
                    input.display()
                ),
            );
            (0, 1.0_f64)
        };
        foundation::progress_mode::video_skipped(input, &result.message);
        return Ok(ConversionOutput {
            input_path: input.display().to_string(),
            output_path,
            strategy,
            input_size: detection.file_size,
            output_size,
            size_ratio,
            success: result.success,
            message: result.message,
            final_crf: 0.0,
            exploration_attempts: 0,
            blake3: result.blake3,
            ignored: false,
        });
    }

    let output_path = result.output_path.ok_or_else(|| {
        VidQualityError::ConversionError(
            "animated raster conversion succeeded but output path is missing".to_string(),
        )
    })?;
    let output_size = result.output_size.ok_or_else(|| {
        VidQualityError::ConversionError(
            "animated raster conversion succeeded but output size is missing".to_string(),
        )
    })?;
    let size_ratio = if detection.file_size > 0 {
        Rational::from((output_size, detection.file_size)).to_f64()
    } else {
        1.0_f64
    };

    if result.success
        && let Some(cache) = cache
    {
        let mut det = detection.clone();
        det.precision.last_best_crf = Some(final_crf);
        det.precision.last_best_effort_crf = None;
        if let Err(e) = cache.store_video_analysis(input, &det) {
            foundation::media_conversion_gate::video_cache_store_failed_audit(
                input,
                "animated-mp4-matched-crf-hint",
                e,
            );
        }
    }

    Ok(ConversionOutput {
        input_path: input.display().to_string(),
        output_path,
        strategy,
        input_size: detection.file_size,
        output_size,
        size_ratio,
        success: result.success,
        message: result.message,
        final_crf,
        exploration_attempts,
        blake3: result.blake3,
        ignored: false,
    })
}

pub(crate) fn record_no_candidate(input: &Path, expected_size: u64, size_only: bool) -> Result<()> {
    let retained = std::fs::symlink_metadata(input)?;
    if !retained.is_file() || retained.len() != expected_size || expected_size == 0 {
        return Err(VidQualityError::ConversionError(
            "Cannot confirm retained input after candidate rejection".into(),
        ));
    }
    if size_only {
        foundation::candidate_trace::selected().reason("no_saving");
    }
    foundation::candidate_trace::no_candidate();
    Ok(())
}

pub(crate) struct ExploreGateRejectionDecision {
    pub(crate) failed: bool,
    reason: String,
    pub(crate) message: String,
    pub(crate) label: &'static str,
}

impl ExploreGateRejectionDecision {
    pub(crate) fn inspect_and_log(input: &Path, result: &foundation::ExploreResult) -> Self {
        let size = result.measured_size_rejection();
        let failed = !size && !result.measured_quality_rejection();
        let reason = if size {
            result
                .size_target_met
                .failure_reason()
                .unwrap_or("Media payload exceeds size limit")
        } else {
            result
                .enhanced_verify_fail_reason
                .as_deref()
                .or_else(|| result.ultimate_quality_passed.failure_reason())
                .or_else(|| result.ms_ssim_passed.failure_reason())
                .or_else(|| result.quality_passed.failure_reason())
                .unwrap_or("Incomplete final quality evidence")
        };
        let mut reason = reason.to_owned();
        if !size && result.uses_ultimate_quality_contract() {
            let detail = result
                .ultimate_quality_summary()
                .unwrap_or_else(|| "VMAF-Y, CAMBI and PSNR-UV unavailable".to_owned());
            reason = format!("{reason} ({detail})");
        }
        if failed {
            foundation::media_conversion_gate::explore_quality_gate_audit(
                "explore_verification_failed",
                input,
                &reason,
            );
        }
        let label = if failed {
            foundation::infra::static_logs::messages::LABEL_QUALITY_FAIL
        } else {
            "No qualifying candidate"
        };
        let message = if failed {
            format!("Failed: {reason}. Original retained")
        } else {
            format!("Skipped: {label}. {reason}. Original retained")
        };
        Self {
            failed,
            reason,
            message,
            label,
        }
    }

    pub(crate) fn emit_summary(&self) {
        if self.failed {
            foundation::media_conversion_gate::explore_quality_skip_summary_audit(
                self.label,
                foundation::infra::static_logs::messages::PROTECTING_ORIGINAL,
                foundation::infra::static_logs::messages::DISCARDING_OUTPUT,
            );
        } else {
            foundation::log_info!(self.label, &self.reason);
        }
    }

    fn into_output(
        self,
        input: &Path,
        detection: &Detection,
        explore_result: &foundation::ExploreResult,
    ) -> Result<ConversionOutput> {
        Ok(ConversionOutput {
            input_path: input.display().to_string(),
            output_path: input.display().to_string(),
            strategy: ConversionStrategy {
                target: TargetVideoFormat::Skip,
                reason: self.reason,
                command: String::new(),
                preserve_audio: detection.flags.streams.has_audio,
                crf: explore_result.optimal_crf,
                lossless: false,
            },
            input_size: detection.file_size,
            output_size: detection.file_size,
            size_ratio: 1.0,
            success: !self.failed,
            message: self.message,
            final_crf: explore_result.optimal_crf,
            exploration_attempts: u8::try_from(explore_result.iterations).map_err(|_| {
                foundation::unified_error::UnifiedError::IterationLimitExceeded(
                    foundation::IterationError {
                        current: explore_result.iterations,
                        max: foundation::constants::EXPLORATION_ITERATION_LIMIT,
                        context: format!("Exploration attempts overflow for {}", input.display()),
                    },
                )
            })?,
            blake3: None,
            ignored: false,
        })
    }
}

/// Build `FFmpeg` HDR metadata arguments from detection results.
/// Preserves primaries, transfer characteristics, matrix, and static HDR10 metadata.
fn build_hdr_ffmpeg_args(detection: &Detection) -> Vec<String> {
    foundation::build_yuv_output_ffmpeg_color_args(
        detection.color_space.yuv_output_colorspace(),
        detection.color_transfer.as_deref(),
        detection.color_primaries.as_deref(),
    )
}

#[cfg(test)]
fn requires_high_bit_depth_encode(detection: &Detection) -> bool {
    detection.should_preserve_high_bit_depth()
}

fn build_hevc_x265_extra_params(
    detection: &Detection,
    output_pix_fmt: &str,
    dv_rpu: Option<&DvRpuResult>,
    hdr10plus: Option<&Hdr10PlusResult>,
) -> String {
    let mut extra_x265_params = String::new();

    if let Some(dv) = dv_rpu {
        foundation::x265_params::push_param(
            &mut extra_x265_params,
            &format!(
                "dolby-vision-rpu={}:dolby-vision-profile={}",
                dv.rpu_path.display(),
                dv.profile_str
            ),
        );
    }

    foundation::append_x265_hdr10_params(
        &mut extra_x265_params,
        Some(detection.color_space.as_str()),
        detection.color_transfer.as_deref(),
        detection.color_primaries.as_deref(),
        detection.mastering_display.as_deref(),
        detection.max_cll.as_deref(),
        detection.flags.hdr.is_hdr10_plus,
        output_pix_fmt,
        hdr10plus.map(|hdr| hdr.json_path.as_path()),
    );

    extra_x265_params
}

/// Return the correct pixel format (10-bit for HDR/high-precision preservation,
/// otherwise 8-bit).
fn hdr_pix_fmt(detection: &Detection) -> &'static str {
    foundation::hevc_yuv420_output_pix_fmt(detection)
}

pub(crate) enum VideoCommit {
    Published(u64),
    Existing,
    SizeRejected(String),
}

// Both normal and best-effort publication must inspect the final, metadata-mutated
// file. An encoder can exit successfully after ignoring an RPU option.
fn commit_video_candidate(
    staged: &Path,
    output: &Path,
    config: &ConversionConfig,
    source: &Path,
    static_fallback: bool,
    strategy: &ConversionStrategy,
) -> Result<VideoCommit> {
    let policy = foundation::exploration_policy::SizePolicy::strict_or_allow_growth(
        config.allow_size_tolerance(),
        foundation::exploration_policy::configured_size_tolerance_bytes(),
    );
    commit_sized_video(
        staged,
        output,
        source,
        config.force(),
        policy,
        |candidate| {
            foundation::image::special_media::verify_delivery(source, candidate, static_fallback)
                .map_err(VidQualityError::verification_io_error)?;
            if strategy.lossless && strategy.target != TargetVideoFormat::Gif {
                foundation::image::vid_delivery::advanced::verify_lossless_samples(
                    source, candidate,
                )
                .map_err(VidQualityError::verification_io_error)?;
            }
            Ok(())
        },
    )
    // Only typed, pre-publication rejections are file-local. A write or sync
    // failure may leave publication uncertain and must stop the batch.
    .map_err(VidQualityError::from)
}

fn video_payload_fits(
    original: foundation::StrictPureMediaMeasurement,
    delivered: foundation::StrictPureMediaMeasurement,
    policy: foundation::exploration_policy::SizePolicy,
) -> std::io::Result<bool> {
    if original.video_packet_bytes == 0
        || delivered.video_packet_bytes == 0
        || (original.audio_packet_bytes == 0) != (delivered.audio_packet_bytes == 0)
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            VidQualityError::analysis_error(
                "Missing video payload or changed audio presence. Original retained",
            ),
        ));
    }
    Ok(policy.fits(delivered.pure_media_size(), original.pure_media_size()))
}

pub(crate) fn commit_sized_video(
    staged: &Path,
    output: &Path,
    source: &Path,
    force: bool,
    policy: foundation::exploration_policy::SizePolicy,
    verify: impl FnOnce(&Path) -> std::io::Result<()>,
) -> std::io::Result<VideoCommit> {
    let mut rejection = None;
    let mut output_size = None;
    let published = foundation::conversion::commit_temp_to_output_with_metadata_checked(
        staged,
        output,
        force,
        Some(source),
        false,
        false,
        |candidate| {
            // This is the final metadata-mutated candidate, still private. A failed
            // measurement must never replace (or delete) a pre-existing delivery.
            let original =
                foundation::measure_strict_pure_media(source).map_err(std::io::Error::other)?;
            let delivered =
                foundation::measure_strict_pure_media(candidate).map_err(std::io::Error::other)?;
            tracing::info!(
                ?policy,
                source_video = original.video_packet_bytes,
                source_audio = original.audio_packet_bytes,
                output_video = delivered.video_packet_bytes,
                output_audio = delivered.audio_packet_bytes,
                source_file = original.total_file_size,
                output_file = delivered.total_file_size,
                "VID delivery size check uses video and audio payload only"
            );
            if !video_payload_fits(original, delivered, policy)? {
                rejection = Some((
                    original.total_file_size,
                    format!(
                        "No qualifying candidate. Video and audio payload exceeds size policy {policy:?} ({} to {} bytes). Original retained",
                        original.pure_media_size(),
                        delivered.pure_media_size()
                    ),
                ));
                return Ok(false);
            }
            verify(candidate)?;
            output_size = Some(delivered.total_file_size);
            Ok(true)
        },
    )?;
    Ok(if published {
        VideoCommit::Published(
            output_size
                .ok_or_else(|| std::io::Error::other("Missing VID delivery size receipt"))?,
        )
    } else if let Some((source_size, reason)) = rejection {
        record_no_candidate(source, source_size, true).map_err(std::io::Error::other)?;
        VideoCommit::SizeRejected(reason)
    } else {
        VideoCommit::Existing
    })
}

/// Result of attempting to prepare DV RPU data for x265 injection.
struct DvRpuResult {
    /// Path to the RPU .bin file for --dolby-vision-rpu
    rpu_path: PathBuf,
    /// x265 dolby-vision-profile string (e.g. "8.1")
    profile_str: String,
    /// Temp directory that must be kept alive until encode completes
    _temp_dir: tempfile::TempDir,
}

/// Extraction is mandatory on the Dolby Vision encode path. Converting profile
/// 7 to 8.1 would discard the enhancement layer, so it is never a replacement.
fn prepare_dv_rpu(detection: &Detection) -> Result<Option<DvRpuResult>> {
    if !detection.flags.hdr.is_dolby_vision {
        return Ok(None);
    }
    let prepare = || -> anyhow::Result<DvRpuResult> {
        let profile_str = foundation::dv_x265_profile_string(
            detection.dv_profile,
            detection.dv_bl_signal_compatibility_id,
        )
        .ok_or_else(|| anyhow::anyhow!("unsupported Dolby Vision profile"))?;
        anyhow::ensure!(
            foundation::is_dovi_tool_available(),
            "dovi_tool unavailable"
        );
        let temp_dir = foundation::media_conversion_gate::delivery_temp_dir_in_scratch_or_err(
            "dv_rpu_temp_dir",
            "mfb-dv-",
        )?;
        let raw =
            foundation::extract_hevc_bitstream(Path::new(&detection.file_path), temp_dir.path())?;
        let rpu_path = foundation::extract_dv_rpu(&raw, temp_dir.path(), detection.dv_profile)?;
        Ok(DvRpuResult {
            rpu_path,
            profile_str,
            _temp_dir: temp_dir,
        })
    };
    prepare().map(Some).map_err(|error| {
        VidQualityError::ConversionError(format!(
            "Dolby Vision RPU extraction failed, original retained: {error:#}"
        ))
    })
}

/// Result of attempting to prepare HDR10+ dynamic metadata for x265 injection.
struct Hdr10PlusResult {
    /// Path to the metadata .json file for --dhdr10-info
    json_path: PathBuf,
    /// Temp directory that must be kept alive until encode completes
    _temp_dir: tempfile::TempDir,
}

fn hdr10plus_fail_closed_error(detection: &Detection, detail: impl AsRef<str>) -> VidQualityError {
    VidQualityError::ConversionError(format!(
        "HDR10+ dynamic metadata extraction failed closed for {}: {}. Static HDR10 fallback requires explicit opt-in.",
        detection.file_path,
        detail.as_ref()
    ))
}

fn hdr10plus_tool_missing_decision(detection: &Detection) -> Result<()> {
    Err(hdr10plus_fail_closed_error(
        detection,
        "hdr10plus_tool unavailable; fail closed",
    ))
}

/// Attempt to extract HDR10+ dynamic metadata for injection into x265.
/// Returns `Ok(None)` only if content is not HDR10+ or static HDR10 fallback was explicitly allowed.
fn prepare_hdr10plus_metadata(
    detection: &Detection,
    allow_static_fallback: bool,
) -> Result<Option<Hdr10PlusResult>> {
    if !detection.flags.hdr.is_hdr10_plus {
        return Ok(None);
    }

    if !foundation::hdr::is_hdr10plus_tool_available() {
        foundation::log_static!(
            warn,
            foundation::infra::static_logs::messages::HDR10PLUS_TOOL_MISSING
        );
        if allow_static_fallback {
            foundation::media_conversion_gate::hdr_metadata_fallback_audit(
                "hdr10plus_tool_missing_static_fallback_opt_in",
                Path::new(&detection.file_path),
                "caller explicitly allowed static HDR10 fallback",
            );
            return Ok(None);
        }
        return hdr10plus_tool_missing_decision(detection).map(|()| None);
    }

    let temp_dir = match foundation::media_conversion_gate::delivery_temp_dir_in_scratch_or_err(
        "hdr10plus_temp_dir",
        "mfb-hdr10p-",
    ) {
        Ok(d) => d,
        Err(e) => {
            foundation::media_conversion_gate::hdr_metadata_fallback_audit(
                "hdr10plus_temp_dir",
                Path::new(&detection.file_path),
                format!("failed to create temp dir: {e}"),
            );
            if allow_static_fallback {
                return Ok(None);
            }
            return Err(hdr10plus_fail_closed_error(
                detection,
                format!("failed to create temp dir: {e}"),
            ));
        }
    };

    let input_path = Path::new(&detection.file_path);

    // Step 1: Extract raw HEVC Annex-B bitstream
    let raw_hevc = match foundation::extract_hevc_bitstream(input_path, temp_dir.path()) {
        Ok(p) => p,
        Err(e) => {
            foundation::media_conversion_gate::hdr_metadata_fallback_audit(
                "hdr10plus_bitstream",
                input_path,
                format!("bitstream extraction failed: {e}"),
            );
            if allow_static_fallback {
                return Ok(None);
            }
            return Err(hdr10plus_fail_closed_error(
                detection,
                format!("bitstream extraction failed: {e}"),
            ));
        }
    };

    // Step 2: Extract HDR10+ JSON
    let json_path = match foundation::hdr::extract_hdr10plus_metadata(&raw_hevc, temp_dir.path()) {
        Ok(p) => p,
        Err(e) => {
            foundation::media_conversion_gate::hdr_metadata_fallback_audit(
                "hdr10plus_extract",
                input_path,
                e.to_string(),
            );
            if allow_static_fallback {
                return Ok(None);
            }
            return Err(hdr10plus_fail_closed_error(detection, e.to_string()));
        }
    };

    foundation::log_success!(
        foundation::infra::static_logs::messages::LABEL_METADATA,
        foundation::infra::static_logs::messages::MSG_HDR10PLUS_HARVEST_SUCCESS
    );

    Ok(Some(Hdr10PlusResult {
        json_path,
        _temp_dir: temp_dir,
    }))
}

#[inline]
const fn hevc_delivery_target(apple_compat: bool) -> TargetVideoFormat {
    if apple_compat {
        TargetVideoFormat::HevcMov
    } else {
        TargetVideoFormat::HevcMp4
    }
}

#[must_use]
pub fn determine_strategy_with_apple_compat(
    result: &Detection,
    input: &Path,
    apple_compat: bool,
    force: bool,
    codec: SelectedCodec,
) -> ConversionStrategy {
    let format = foundation::image_detection::detect_format_from_bytes(input).ok();
    let playback = format.as_ref().map_or(FlatAnimation::Other, |_| {
        flat_animation_playback(input).unwrap_or(FlatAnimation::Retain(
            "Animation playback could not be confirmed. Original retained",
        ))
    });
    strategy_for_format(
        result,
        input,
        apple_compat,
        force,
        codec,
        format.as_ref(),
        playback,
    )
}

fn strategy_for_format(
    result: &Detection,
    input: &Path,
    apple_compat: bool,
    force: bool,
    codec: SelectedCodec,
    format: Option<&foundation::image_detection::DetectedFormat>,
    playback: FlatAnimation,
) -> ConversionStrategy {
    use foundation::image_detection::DetectedFormat;
    log_detail!(&format!(
        "Pipeline Decision: Analyzing optimal strategy for {} (AppleCompat={}, Force={}, Codec={})",
        input.display(),
        apple_compat,
        force,
        codec.as_str()
    ));
    if let Err(reason) = codec.validate_delivery_flags(apple_compat) {
        return ConversionStrategy {
            target: TargetVideoFormat::Skip,
            reason: reason.to_string(),
            command: String::new(),
            preserve_audio: false,
            crf: 0.0,
            lossless: false,
        };
    }

    let skip_decision = if apple_compat {
        foundation::should_skip_video_codec_apple_compat(result.codec.as_str())
    } else {
        foundation::should_skip_video_codec(result.codec.as_str())
    };

    if let Some(reason) = playback.retention() {
        return ConversionStrategy {
            target: TargetVideoFormat::Skip,
            reason: reason.to_owned(),
            command: String::new(),
            preserve_audio: false,
            crf: 0.0,
            lossless: false,
        };
    }

    // Preserve real GIFs independently of duration. Only explicit repeat
    // metadata from a supported animation can authorize a new looping GIF.
    let native_gif =
        matches!(format, Some(DetectedFormat::GIF)) && result.frame_count.is_some_and(|n| n > 1);
    let apple_animation = apple_compat
        && matches!(
            format,
            Some(DetectedFormat::PNG | DetectedFormat::WebP | DetectedFormat::AVIF)
        )
        && matches!(playback, FlatAnimation::Infinite { .. });
    if !force
        && !result.should_preserve_high_bit_depth()
        && !result.flags.streams.has_audio
        && (native_gif || apple_animation)
    {
        if apple_animation && playback.gif_delay_ms().is_none() {
            return ConversionStrategy {
                target: TargetVideoFormat::Skip,
                reason: "GIF cannot represent the source frame duration. Original retained"
                    .to_owned(),
                command: String::new(),
                preserve_audio: false,
                crf: 0.0,
                lossless: false,
            };
        }
        return ConversionStrategy {
            target: TargetVideoFormat::Gif,
            reason: if native_gif {
                "Native animated GIF retained".to_owned()
            } else {
                "Apple compatibility: verified infinite animation playback".to_owned()
            },
            command: String::new(),
            preserve_audio: false,
            crf: 0.0,
            lossless: native_gif,
        };
    }

    // Force may override an efficiency preference, never missing codec evidence.
    if skip_decision.should_skip && (!force || skip_decision.codec == foundation::SourceCodec::Av2)
    {
        return ConversionStrategy {
            target: TargetVideoFormat::Skip,
            reason: skip_decision.reason,
            command: String::new(),
            preserve_audio: false,
            crf: 0.0,
            lossless: false,
        };
    }

    if let crate::detection_api::DetectedCodec::Unknown(ref s) = result.codec {
        let unknown_skip = if apple_compat {
            foundation::should_skip_video_codec_apple_compat(s)
        } else {
            foundation::should_skip_video_codec(s)
        };
        if unknown_skip.should_skip {
            return ConversionStrategy {
                target: TargetVideoFormat::Skip,
                reason: unknown_skip.reason,
                command: String::new(),
                preserve_audio: false,
                crf: 0.0,
                lossless: false,
            };
        }
    }

    let (target, reason, crf, lossless) = if let (
        crate::detection_api::CompressionType::Lossless,
        _,
    ) = (result.compression, result.format.as_str())
    {
        if !codec.supports_lossless_archival_mkv() {
            return ConversionStrategy {
                target: TargetVideoFormat::Skip,
                reason: format!(
                    "Source is lossless but --codec {} cannot use archival MKV; re-run with --codec hevc",
                    codec.as_str()
                ),
                command: String::new(),
                preserve_audio: false,
                crf: 0.0,
                lossless: false,
            };
        }
        let target = codec.delivery_target(apple_compat, true);
        (
            target,
            format!(
                "Source is lossless - using {} Lossless MKV (delivery archival container)",
                codec.delivery_label_prefix()
            ),
            0.0_f32,
            true,
        )
    } else {
        let target = codec.delivery_target(apple_compat, false);
        let reason_prefix = codec.delivery_label_prefix();
        if result.flags.content.archival_candidate
            || result.quality_score >= foundation::constants::QUALITY_SCORE_HIGH_THRESHOLD
        {
            (
                target,
                format!(
                    "Source is high quality ({}) - compressing with {} CRF {} (visually lossless)",
                    result.codec.as_str(),
                    reason_prefix,
                    foundation::constants::CRF_TARGET_VISUALLY_LOSSLESS
                ),
                foundation::constants::CRF_TARGET_VISUALLY_LOSSLESS,
                false,
            )
        } else {
            (
                target,
                format!(
                    "Source is {} ({}) - compressing with {} CRF {}",
                    result.codec.as_str(),
                    result.compression.as_str(),
                    reason_prefix,
                    foundation::constants::CRF_TARGET_STANDARD
                ),
                foundation::constants::CRF_TARGET_STANDARD,
                false,
            )
        }
    };

    ConversionStrategy {
        target,
        reason,
        command: String::new(),
        preserve_audio: result.flags.streams.has_audio,
        crf,
        lossless,
    }
}

/// Report retained input without publishing another artifact or authorizing cleanup.
pub fn retained_output(
    input: &Path,
    output: Option<&Path>,
    reason: &str,
) -> Result<ConversionOutput> {
    let file_size = std::fs::metadata(input)
        .map_err(|err| VidQualityError::ConversionError(err.to_string()))?
        .len();
    foundation::progress_mode::video_skipped(input, reason);
    Ok(ConversionOutput {
        input_path: input.display().to_string(),
        output_path: output.map_or_else(String::new, |path| path.display().to_string()),
        strategy: ConversionStrategy {
            target: TargetVideoFormat::Skip,
            reason: reason.to_string(),
            command: String::new(),
            preserve_audio: false,
            crf: 0.0,
            lossless: false,
        },
        input_size: file_size,
        output_size: 0,
        size_ratio: 0.0,
        success: true,
        message: reason.into(),
        final_crf: 0.0,
        exploration_attempts: 0,
        blake3: None,
        ignored: false,
    })
}

fn ignored_static_output(
    input: &Path,
    reason: &str,
    ignore_class: Option<&'static str>,
) -> Result<ConversionOutput> {
    let file_size = std::fs::metadata(input)
        .map_err(|e| {
            VidQualityError::ConversionError(format!("Failed to read metadata for size: {e}"))
        })?
        .len();
    foundation::progress_mode::video_ignored(input, reason, ignore_class);
    Ok(ConversionOutput {
        input_path: input.display().to_string(),
        output_path: String::new(),
        strategy: ConversionStrategy {
            target: TargetVideoFormat::Ignored,
            reason: reason.to_string(),
            command: String::new(),
            preserve_audio: false,
            crf: 0.0,
            lossless: false,
        },
        input_size: file_size,
        output_size: 0,
        size_ratio: 0.0,
        success: false,
        message: format!("IGNORED: {reason}"),
        final_crf: 0.0,
        exploration_attempts: 0,
        blake3: None,
        ignored: true,
    })
}

// Only archival MKV is eligible for source removal. The small-movie
// fallback preserves decoded samples but cannot reconstruct the input file.
fn has_exact_video_route(strategy: &ConversionStrategy) -> bool {
    strategy.lossless && strategy.target == TargetVideoFormat::HevcLosslessMkv
}

fn delivery_filename(
    input: &Path,
    target: TargetVideoFormat,
    apple_compat: bool,
    separate_output: bool,
) -> String {
    let stem = foundation::media_conversion_gate::output_stem_for_delivery(input);
    let ext = target.extension();
    // Directory verification matches the relative stem. Reserve codec suffixes for in-place collisions.
    if separate_output {
        return format!("{stem}.{ext}");
    }
    let source = foundation::media_conversion_gate::path_extension_label(input);
    let suffix = if source.eq_ignore_ascii_case(ext)
        || (apple_compat && source.eq_ignore_ascii_case("mov"))
    {
        match target {
            TargetVideoFormat::HevcMov
            | TargetVideoFormat::HevcMp4
            | TargetVideoFormat::HevcLosslessMkv => "_hevc",
            TargetVideoFormat::Av1Mp4 => "_av1",
            TargetVideoFormat::Av2Mp4 => "_av2",
            TargetVideoFormat::VvcMp4 => "_vvc",
            TargetVideoFormat::Ffv1Mkv => "_ffv1",
            TargetVideoFormat::Gif => "_gif",
            TargetVideoFormat::Apng | TargetVideoFormat::AnimatedWebP => "_pemia",
            TargetVideoFormat::Ignored | TargetVideoFormat::Skip => "",
        }
    } else {
        ""
    };
    format!("{stem}{suffix}.{ext}")
}

/// Automatically convert video with caching.
///
/// # Errors
/// Returns an error if video detection fails, strategy cannot be determined, or conversion execution fails.
///
/// # Panics
///
/// Panics if internal string formatting fails during x265 parameter construction.
/// This is considered a logic error as standard formatting to a string should be infallible.
pub fn auto_convert_with_cache(
    input: &Path,
    config: &ConversionConfig,
    cache: Option<&AnalysisCache>,
) -> Result<ConversionOutput> {
    convert_inner(input, config, cache, None)
}

/// Fixed diagnostic codes only. Never include input names, tool output or metadata.
#[derive(Debug)]
pub struct RehearsalResult {
    pub status: &'static str,
    pub reason: Option<&'static str>,
    stage: &'static str,
    media: Option<serde_json::Value>,
    comparison: Option<foundation::video_explorer::gpu_coarse_search::RehearsalComparison>,
    no_saving: bool,
    sample_frames: Option<(usize, foundation::video_explorer::LocalFrameCounts)>,
    tool_exit: Option<i32>,
}

impl RehearsalResult {
    /// Only numeric properties and controlled identifiers cross the process boundary.
    #[must_use]
    pub fn evidence(&self) -> Option<serde_json::Value> {
        if let Some((frames, local)) = self.sample_frames.filter(|_| self.status != "error") {
            return Some(serde_json::json!({ "sampleFrames": frames, "local": local }));
        }
        if self.status == "quality" && self.no_saving {
            return Some(serde_json::json!({
                "noSaving": true, "comparison": self.comparison
            }));
        }
        (self.status == "error" || self.comparison.is_some()).then(|| {
            serde_json::json!({
                "media": self.media, "toolExit": self.tool_exit,
                "comparison": self.comparison
            })
        })
    }

    fn failed(&mut self, error: &anyhow::Error) {
        use foundation::ffprobe::FFprobeError;
        let error = match error.downcast_ref::<VidQualityError>() {
            Some(VidQualityError::Other(inner)) => inner,
            _ => error,
        };
        self.status = "error";
        self.reason = Some(
            foundation::ffprobe::movie_failure_code(error).unwrap_or_else(|| {
                match error.downcast_ref::<FFprobeError>() {
                    Some(FFprobeError::ToolNotFound(_)) => "tool_missing",
                    Some(FFprobeError::ExecutionFailed(_)) => "probe_execution",
                    Some(FFprobeError::ParseError(_)) => "probe_data",
                    _ => self.stage,
                }
            }),
        );
        if let Some(VidQualityError::FFmpegError { exit_code, .. }) = error.downcast_ref() {
            self.tool_exit = *exit_code;
        } else if let Some(status) = error.downcast_ref::<std::process::ExitStatus>() {
            self.tool_exit = status.code();
            #[cfg(unix)]
            if self.tool_exit.is_none() {
                use std::os::unix::process::ExitStatusExt;
                self.tool_exit = status.signal().map(|signal| -signal);
            }
        }
    }
}

/// Run disposable checks without returning source names or tool diagnostics.
#[must_use]
pub fn rehearse_video(input: &Path) -> RehearsalResult {
    rehearse(input, false)
}

/// A fragment is diagnostic only, even if its visual checks are clean.
#[must_use]
pub fn rehearse_sample(input: &Path) -> RehearsalResult {
    rehearse(input, true)
}

fn rehearse(input: &Path, sample: bool) -> RehearsalResult {
    let mut report = RehearsalResult {
        status: "retained",
        reason: None,
        stage: "settings",
        media: None,
        comparison: None,
        no_saving: false,
        sample_frames: None,
        tool_exit: None,
    };
    match try_rehearsal(input, &mut report, sample) {
        Ok(status) => report.status = status,
        Err(error) => report.failed(&error),
    }
    report
}

fn try_rehearsal(
    input: &Path,
    report: &mut RehearsalResult,
    sample: bool,
) -> anyhow::Result<&'static str> {
    use foundation::conversion::Outcome;
    use foundation::conversion_types::ConfigFlags;
    use foundation::delivery_codec_strategy::advanced_regular_policy;
    use foundation::image::format_detect::{FormatKind, detect_regular_file_format};
    use foundation::pipeline::verification::FinalInputObservation;

    let policy = advanced_regular_policy();
    anyhow::ensure!(
        policy.allow_lossy
            && std::env::var_os("PEMIA_ADVANCED_PHOTOS").is_none()
            && std::env::var_os("PEMIA_DELIVERY_INTENT").is_some_and(|v| v == "local"),
        "Rehearsal requires local retained-source exploration"
    );
    report.stage = "input";
    let format = detect_regular_file_format(input)?;
    if !matches!(
        format,
        FormatKind::Mp4
            | FormatKind::Mov
            | FormatKind::Mkv
            | FormatKind::Webm
            | FormatKind::Unknown
    ) {
        return Ok("excluded");
    }
    report.stage = "staging";
    let workspace = foundation::media_conversion_gate::private_media_tempdir("pemia-trial-")?;
    let stage = |path: &Path, extension: &str| -> anyhow::Result<PathBuf> {
        let observed = FinalInputObservation::capture(path)?;
        let mut file = tempfile::NamedTempFile::new_in(workspace.path())?;
        foundation::metadata::copy_observed_file_to_stage(&observed, &mut file)?;
        let dest = workspace.path().join("trial").with_extension(extension);
        file.persist_noclobber(&dest)?;
        Ok(dest)
    };
    report.stage = "companions";
    let sidecars = foundation::metadata::find_xmp_and_aae(input)?;
    if !foundation::live_photo::find_live_companions(input)?.is_empty() {
        return Ok("paired");
    }
    if let Some(xmp) = sidecars.xmp {
        if foundation::metadata::xmp_has_other_source(input, &xmp)? {
            return Ok("ambiguous");
        }
        stage(&xmp, "xmp")?;
    }
    if let Some(aae) = sidecars.aae {
        stage(&aae, "aae")?;
    }
    report.stage = "staging";
    let source = stage(input, format.canonical_extension().unwrap_or("bin"))?;
    anyhow::ensure!(
        detect_regular_file_format(&source)? == format,
        "Input changed during rehearsal"
    );
    if sample {
        use foundation::video_explorer::gpu_coarse_search::{
            SampleCheck, TrialStage, check_video_sample,
        };
        report.stage = "admission";
        foundation::media_conversion_gate::reject_suspected_apate_wrapper(&source)?;
        if format == FormatKind::Unknown {
            return Ok("excluded");
        }
        report.stage = "probe";
        let check = check_video_sample(&source, policy.av1).inspect_err(|error| {
            report.stage = match error.downcast_ref::<TrialStage>() {
                Some(TrialStage::Encode) => "encode",
                Some(TrialStage::Verify) => "quality_check",
                None => "probe",
            };
        })?;
        report.stage = "cleanup";
        workspace.close()?;
        return Ok(match check {
            SampleCheck::Excluded => "excluded",
            SampleCheck::Retained(reason) => {
                report.reason = Some(reason);
                "retained"
            }
            SampleCheck::Measured {
                frames,
                issue,
                local,
            } => {
                report.sample_frames = Some((frames, local));
                report.reason = issue;
                if issue.is_some() {
                    "sample_quality"
                } else {
                    "sample_clear"
                }
            }
        });
    }
    let mut flags = ConfigFlags::EXPLORE_SMALLER
        | ConfigFlags::MATCH_QUALITY
        | ConfigFlags::REQUIRE_COMPRESSION
        | ConfigFlags::ULTIMATE_MODE;
    flags.set(ConfigFlags::APPLE_COMPAT, !policy.av1);
    let config = ConversionConfig {
        base_dir: Some(workspace.path().to_owned()),
        output_dir: Some(workspace.path().join("outputs")),
        codec: if policy.av1 {
            SelectedCodec::Av1
        } else {
            SelectedCodec::Hevc
        },
        flags,
        child_threads: 2,
        ..ConversionConfig::default()
    };
    report.stage = "admission";
    let output = foundation::progress_mode::with_deferred_skip_reporting(|| {
        convert_inner(&source, &config, None, Some(report))
    })?;
    report.stage = "cleanup";
    workspace.close()?;
    Ok(match output.outcome() {
        Outcome::Converted => "candidate",
        Outcome::Ignored => "excluded",
        Outcome::Skipped => report.status,
        Outcome::Failed => {
            report.reason = Some("conversion");
            "error"
        }
    })
}

fn convert_inner(
    input: &Path,
    config: &ConversionConfig,
    cache: Option<&AnalysisCache>,
    mut rehearsal: Option<&mut RehearsalResult>,
) -> Result<ConversionOutput> {
    use foundation::delivery_codec_strategy::{FastVidOriginal, OriginalProbe, probe_original};
    use foundation::image_detection::DetectedFormat;
    let span = tracing::info_span!("video_conversion", file = %input.display());
    let _enter = span.enter();

    // Pause if the user is being prompted to exit via Ctrl+C
    foundation::ctrlc_guard::wait_if_prompt_active();

    foundation::media_conversion_gate::reject_suspected_apate_wrapper(input)?;

    // Validate input file (check symlinks, file type, readability)
    if let Err(e) = foundation::conversion::validate_input_file(input) {
        return Err(VidQualityError::ConversionError(e));
    }
    if config.output_dir.is_none() || config.should_delete_original() {
        foundation::media_conversion_gate::verify_source_write_scope(
            input,
            config.base_dir.as_deref(),
        )?;
    }

    let label = foundation::media_conversion_gate::path_file_name_for_log(input);
    foundation::progress_mode::set_log_context(&label);
    let _log_guard = foundation::progress_mode::LogContextGuard;

    let detected_input_format = foundation::image_detection::detect_format_from_bytes(input)
        .map_err(|err| {
            foundation::media_conversion_gate::probe_image_format_audit(
                "vid_conversion_format_detect_failed",
                input,
                format!("vid conversion refused routing guess after format detection error: {err}"),
            );
            VidQualityError::ConversionError(format!(
                "Failed to detect true input format for {}: {err}",
                input.display()
            ))
        })?;
    let regular = match detected_input_format {
        DetectedFormat::GIF
        | DetectedFormat::MOV
        | DetectedFormat::MP4
        | DetectedFormat::MKV
        | DetectedFormat::WEBM
        | DetectedFormat::Unknown(_) => probe_original(
            FastVidOriginal::AppleVid,
            input,
            config.apple_compat()
                || !config.codec.supports_lossless_archival_mkv()
                || foundation::delivery_codec_strategy::exclude_regular(),
        )?,
        _ => OriginalProbe::Outside,
    };
    if foundation::runtime_config::regular_vid_only() && matches!(regular, OriginalProbe::Outside) {
        return ignored_static_output(
            input,
            "Outside regular VID coverage",
            Some(foundation::infra::static_logs::audit_ignore_class::VID_OUT_OF_DOMAIN),
        );
    }
    if matches!(regular, OriginalProbe::StaticGif) {
        return ignored_static_output(
            input,
            "GIF has no displayed motion; use IMG",
            Some(foundation::infra::static_logs::audit_ignore_class::VID_OUT_OF_DOMAIN),
        );
    }

    // A component of a Live Photo is never an independent original delivery.
    if (config.apple_compat() || !matches!(regular, OriginalProbe::Outside))
        && foundation::live_photo::LivePhotoScan::default().is_live(input)?
    {
        let reason = "Live Photo Audit: Asset skipped in Apple Compatibility mode to preserve paired HEIC/MOV association and avoid sidecar fragmentation.";
        foundation::progress_mode::video_skipped(input, reason);

        let file_size = std::fs::metadata(input)
            .map_err(|e| {
                VidQualityError::ConversionError(format!(
                    "Failed to read Live Photo metadata for {}: {e}",
                    input.display()
                ))
            })?
            .len();

        foundation::copy_on_skip_or_fail(
            input,
            config.output_dir.as_deref(),
            config.base_dir.as_deref(),
            false,
        )
        .map_err(VidQualityError::verification_io_error)?;

        return Ok(ConversionOutput {
            input_path: input.display().to_string(),
            output_path: input.display().to_string(),
            strategy: ConversionStrategy {
                target: TargetVideoFormat::Skip,
                reason: reason.to_string(),
                command: String::new(),
                preserve_audio: false,
                crf: 0.0,
                lossless: false,
            },
            input_size: file_size,
            output_size: 0,
            size_ratio: 0.0,
            success: true,
            message: format!("Skipped Live Photo in Apple compat mode: {reason}"),
            final_crf: 0.0,
            exploration_attempts: 0,
            blake3: None,
            ignored: false,
        });
    }
    let rehearsing = rehearsal.is_some();
    let keep_original = |reason: &str| -> Result<ConversionOutput> {
        if rehearsing {
            return retained_output(input, Some(input), reason);
        }
        let copied = foundation::copy_original_on_skip(
            input,
            config.output_dir.as_deref(),
            config.base_dir.as_deref(),
        )
        .map_err(VidQualityError::verification_io_error)?;
        retained_output(input, copied.as_deref().or(Some(input)), reason)
    };
    if let OriginalProbe::Eligible(kind) | OriginalProbe::Lossless(kind) = regular {
        if foundation::delivery_codec_strategy::exclude_regular() {
            return ignored_static_output(input, "Covered by regular VID", None);
        }
        let encode = matches!(regular, OriginalProbe::Lossless(_));
        if rehearsal.is_some() {
            return ignored_static_output(input, "Regular VID not rehearsed", None);
        }
        if encode && !config.codec.supports_lossless_archival_mkv() {
            return keep_original(
                "Distribution cannot preserve this lossless source. Original retained",
            );
        }
        if let Some(result) =
            foundation::image::vid_delivery::advanced::deliver(input, config, kind, encode)
                .map_err(VidQualityError::verification_io_error)?
        {
            return Ok(result);
        }
        return keep_original(if encode {
            "No smaller verified lossless MOV delivery. Original retained"
        } else {
            "Verified VID original retained in place or with its companions"
        });
    }
    if foundation::ffprobe::validate_hevc_quicktime_mov(input).map_err(|err| {
        VidQualityError::ConversionError(format!("MOV original verification failed: {err}"))
    })? {
        return keep_original("Legacy HEVC MOV retained without transcoding");
    }
    if let Some(report) = &mut rehearsal {
        report.stage = "probe";
    }
    let mut detection =
        crate::detection_api::detect_video_with_cache(input, cache).map_err(|error| {
            if rehearsing {
                return VidQualityError::Other(anyhow::Error::new(error));
            }
            VidQualityError::from(error)
        })?;
    if let Some(report) = &mut rehearsal {
        report.stage = "presentation_check";
        let codec = match detection.codec {
            crate::detection_api::DetectedCodec::Unknown(_) => "other",
            _ => detection.codec.as_str(),
        };
        report.media = Some(serde_json::json!({
            "codec": codec, "width": detection.width, "height": detection.height,
            "depth": detection.bit_depth, "frames": detection.frame_count,
            "audio": detection.flags.streams.has_audio, "hdr": detection.is_hdr(),
        }));
    }

    // Return on verified stills before any cached video probe can promote them.
    match &detected_input_format {
        foundation::image_detection::DetectedFormat::PNG
        | foundation::image_detection::DetectedFormat::JPEG
        | foundation::image_detection::DetectedFormat::WebP
        | foundation::image_detection::DetectedFormat::AVIF
        | foundation::image_detection::DetectedFormat::JXL
        | foundation::image_detection::DetectedFormat::TIFF
        | foundation::image_detection::DetectedFormat::BMP
        | foundation::image_detection::DetectedFormat::ICO
        | foundation::image_detection::DetectedFormat::EXR
        | foundation::image_detection::DetectedFormat::QOI
        | foundation::image_detection::DetectedFormat::JP2
        | foundation::image_detection::DetectedFormat::HEIC
        | foundation::image_detection::DetectedFormat::HEIF => {
            match foundation::image_detection::detect_animation(input, &detected_input_format) {
                Ok((false, native_frames, _)) => match native_frames {
                    Some(n) if n <= 1 => {
                        log_info!(
                            foundation::infra::static_logs::messages::LABEL_VID_SAFEGUARD,
                            &format!(
                                "Static image safeguard: measured frame_count={n} for {}; vid will ignore",
                                input.display()
                            )
                        );
                        return ignored_static_output(input, "Static image detected - vid ignores static media", Some(foundation::infra::static_logs::audit_ignore_class::VID_STATIC_SINGLE_FRAME));
                    }
                    None => {
                        log_info!(
                            foundation::infra::static_logs::messages::LABEL_VID_SAFEGUARD,
                            &format!(
                                "Static image safeguard: animation probe static, frame_count absent for {}; vid will ignore without forging fc=1",
                                input.display()
                            )
                        );
                        return ignored_static_output(input, "Static image confirmed - vid ignores static media", Some(foundation::infra::static_logs::audit_ignore_class::VID_OUT_OF_DOMAIN));
                    }
                    Some(n) => {
                        foundation::media_conversion_gate::probe_layer_audit(
                            "vid_static_safeguard_implausible_frames",
                            input,
                            format!(
                                "Static safeguard skipped: implausible measured frame_count={n}"
                            ),
                        );
                    }
                },
                Ok((true, _, _)) => {}
                Err(err) => {
                    foundation::media_conversion_gate::probe_image_format_audit(
                        "vid_static_safeguard_animation_detect_failed",
                        input,
                        format!(
                            "vid conversion refused static-image safeguard guess after animation detection error: {err}"
                        ),
                    );
                    return Err(VidQualityError::ConversionError(format!(
                        "Failed to verify animation state for {}: {err}",
                        input.display()
                    )));
                }
            }
        }
        _ => {}
    }

    // Internal judgment reconciliation:
    // If vid sees single-frame on a format that can be animated, re-check with image_detection
    // (which includes structural + penetration animation verification) before static isolation.
    let content_codec = foundation::quality_matcher::SourceCodec::identify_by_content(input)
        .map_err(|err| {
            VidQualityError::ConversionError(format!(
                "Failed to identify source codec for {} during animation reconciliation: {err}",
                input.display()
            ))
        })?;
    let content_codec_can_be_animated = content_codec.is_some_and(|codec| codec.can_be_animated());
    if detection.frame_count.is_none_or(|fc| fc <= 1) && content_codec_can_be_animated {
        if matches!(
            &detected_input_format,
            foundation::image_detection::DetectedFormat::PNG
                | foundation::image_detection::DetectedFormat::JPEG
                | foundation::image_detection::DetectedFormat::GIF
                | foundation::image_detection::DetectedFormat::WebP
        ) {
            let image_det = foundation::image_detection::detect_image(input).map_err(|err| {
                foundation::media_conversion_gate::probe_image_format_audit(
                    "vid_reconciliation_image_detect_failed",
                    input,
                    format!(
                        "vid conversion refused animated/static reconciliation guess after image detection error: {err}"
                    ),
                );
                VidQualityError::ConversionError(format!(
                    "Failed to reconcile animated image metadata for {}: {err}",
                    input.display()
                ))
            })?;
            let image_is_animated = matches!(
                image_det.image_type,
                foundation::image_detection::ImageType::Animated
            );
            let decoded_frame_count =
                if image_is_animated && image_det.frame_count.is_none_or(|count| count <= 1) {
                    match foundation::media_penetration::detect_real_frame_count(
                        input,
                        image_det.frame_count.map(u64::from),
                    ) {
                        foundation::media_penetration::PenetrationResult::Verified(count) => {
                            Some(count)
                        }
                        foundation::media_penetration::PenetrationResult::Failed
                        | foundation::media_penetration::PenetrationResult::Skipped => None,
                    }
                } else {
                    image_det.frame_count.map(u64::from)
                };

            if let Some(corrected) = decoded_frame_count.filter(|count| *count > 1) {
                foundation::media_conversion_gate::delivery_api_path_fallback_audit(
                    "media_reconciliation_frame_count",
                    input,
                    format!(
                        "structure mismatch (vid {}, image penetration {corrected}); applying frame_count correction",
                        foundation::media_conversion_gate::delivery_frame_count_label_u64(
                            detection.frame_count,
                            &format!("vid reconciliation {}", input.display()),
                        ),
                    ),
                );
                detection.frame_count = Some(corrected);

                if detection.duration_secs.is_none_or(|d| d <= 0.0_f64)
                    && let Some(dur) = image_det.duration
                    && dur > 0.0
                {
                    detection.duration_secs = Some(f64::from(dur));
                }
            } else if image_is_animated {
                foundation::media_conversion_gate::delivery_api_path_fallback_audit(
                    "animated_frame_count_unverified",
                    input,
                    format!(
                        "animated image evidence but penetration could not verify frame count; leaving vid metadata (vid saw {})",
                        foundation::media_conversion_gate::delivery_frame_count_label_u64(
                            detection.frame_count,
                            &format!("vid animated evidence {}", input.display()),
                        )
                    ),
                );
            }
        } else {
            foundation::log_detail!(&format!(
                "[VID-RECONCILIATION] Bypassing deep pixel decode for modern format {detected_input_format:?} (not natively supported by standard image decoder)",
            ));
        }
    }

    match foundation::promote_animated_container_for_vid(input, &mut detection) {
        Ok(true) => {
            foundation::log_detail!(&format!(
                "Animated container promoted for vid after ffprobe/frame_count gap: {}",
                input.display()
            ));
        }
        Ok(false) => {}
        Err(err) => {
            let message = format!(
                "animated container promotion failed for {}: {err}",
                input.display()
            );
            foundation::media_conversion_gate::probe_layer_batch_audit(
                "animated_container_promotion_failed",
                &message,
            );
            return Err(VidQualityError::ConversionError(message));
        }
    }

    // Short clips may over-report frame_count on first pass; refresh sparse structural signals
    // before static isolation.
    // Sparse video probes must not overwrite a native animation frame count.
    if !matches!(
        detected_input_format,
        DetectedFormat::PNG | DetectedFormat::WebP
    ) && (detection.pkt_sizes.len() < 3 || detection.pts_deltas.len() < 3)
    {
        detection = crate::detection_api::detect_video_with_cache(input, cache).map_err(|err| {
            let message = format!(
                "static isolation structural refresh failed for {}: {err}",
                input.display()
            );
            foundation::media_conversion_gate::probe_layer_batch_audit(
                "static_isolation_signal_refresh_failed",
                &message,
            );
            VidQualityError::ConversionError(message)
        })?;
        detection.file_path = input.display().to_string();
    }

    // WebM often omits nb_frames. Multiple decoded pictures prove motion
    // eligibility but the sampled frame count must never become a duration.
    if detection.frame_count.is_none_or(|n| n <= 1)
        && detection.frame_types.len() >= 2
        && matches!(
            detected_input_format,
            foundation::image_detection::DetectedFormat::MOV
                | foundation::image_detection::DetectedFormat::MP4
                | foundation::image_detection::DetectedFormat::MKV
                | foundation::image_detection::DetectedFormat::WEBM
        )
    {
        let reason = foundation::image::special_media::video_retention(
            input,
            &detection,
            TargetVideoFormat::Skip,
        )
        .map_err(|e| VidQualityError::ConversionError(e.to_string()))?;
        if let Some(report) = rehearsal {
            report.reason =
                Some(reason.map_or("frame_count", foundation::ffprobe::presentation_code));
        }
        return keep_original(reason.unwrap_or("Multiple frames decoded but the total frame count could not be confirmed. Original retained"));
    }

    // --- Strict Animated Isolation: Ignore static images in vid ---
    if detection.frame_count.is_none_or(|fc| fc <= 1) {
        let (reason, ignore_class) = if detection.frame_count == Some(1) {
            (
                "Static image detected (1 frame) - vid ignores static media",
                Some(foundation::infra::static_logs::audit_ignore_class::VID_STATIC_SINGLE_FRAME),
            )
        } else {
            (
                "Unknown or zero frame count - vid ignores potentially non-animated media",
                Some(foundation::infra::static_logs::audit_ignore_class::VID_STATIC_UNKNOWN_FRAMES),
            )
        };

        return ignored_static_output(input, reason, ignore_class);
    }

    if rehearsal.is_some() && should_delegate_to_animated_mp4_matched(input, &detection)? {
        return ignored_static_output(input, "Animation not rehearsed", None);
    }
    let playback = flat_animation_playback(input)
        .map_err(|e| VidQualityError::ConversionError(e.to_string()))?;
    if matches!(
        detected_input_format,
        DetectedFormat::PNG | DetectedFormat::WebP
    ) && !matches!(playback, FlatAnimation::Other)
        && (playback.retention().is_some()
            || (config.apple_compat() && playback.gif_delay_ms().is_none()))
    {
        if !foundation::delivery_codec_strategy::advanced_regular_policy().special_media {
            return keep_original("Special media processing disabled. Animation retained");
        }
        if let Some(result) =
            foundation::image::vid_delivery::advanced::repack_animation(input, config)
                .map_err(VidQualityError::verification_io_error)?
        {
            return Ok(result);
        }
        let reason = playback
            .retention()
            .unwrap_or("GIF cannot represent this frame delay");
        return keep_original(&format!(
            "{reason}. No smaller verified animation in the original format"
        ));
    }
    if let Some(reason) = playback.retention() {
        return keep_original(reason);
    }
    if detection.is_hdr()
        && !foundation::delivery_codec_strategy::advanced_regular_policy().special_media
    {
        return keep_original("Special media processing disabled. HDR original retained");
    }
    if detection.flags.hdr.is_dolby_vision && !foundation::is_dovi_tool_available() {
        if rehearsing && config.codec == SelectedCodec::Hevc {
            if let Some(report) = &mut rehearsal {
                report.stage = "tool_missing";
            }
            return Err(VidQualityError::ConversionError(
                "Dolby Vision dynamic metadata tool unavailable".into(),
            ));
        }
        return keep_original("Dolby Vision dynamic metadata tool unavailable. Original retained");
    }
    if (detection.is_hdr() && config.codec != SelectedCodec::Hevc)
        || (detection.should_preserve_high_bit_depth()
            && !rehearsing
            && should_delegate_to_animated_mp4_matched(input, &detection)?)
    {
        return keep_original(
            "Selected encoder or animation preprocessing cannot preserve HDR or bit depth. Original retained",
        );
    }

    detection.file_path = input.display().to_string();

    let mut strategy = strategy_for_format(
        &detection,
        input,
        config.apple_compat(),
        config.force(),
        config.codec,
        Some(&detected_input_format),
        playback,
    );

    let removal_requested = config.should_delete_original()
        || std::env::var_os("PEMIA_VERIFY_IN_PLACE_REMOVAL").is_some()
        || std::env::var_os("PEMIA_ADVANCED_DELETE_SOURCE").is_some();
    let small_movie = matches!(
        strategy.target,
        TargetVideoFormat::HevcMov | TargetVideoFormat::HevcMp4 | TargetVideoFormat::Av1Mp4
    ) && matches!(
        detected_input_format,
        DetectedFormat::MOV | DetectedFormat::MP4 | DetectedFormat::MKV | DetectedFormat::WEBM
    ) && detection.width.zip(detection.height).is_some_and(|(w, h)| {
        foundation::video_explorer::ssim_calculator::cambi_resolution_issue(w, h).is_some()
    });
    let small_lossy = small_movie
        && !strategy.lossless
        && config.ultimate_mode()
        && detection.compression != crate::detection_api::CompressionType::Lossless
        && foundation::delivery_codec_strategy::advanced_allows_lossy()
        && !removal_requested
        && !detection.is_hdr()
        && matches!(detection.pix_fmt.as_str(), "yuv420p" | "yuv420p10le")
        && detection.width.zip(detection.height).is_some_and(|(w, h)| {
            foundation::video_explorer::ssim_calculator::small_movie_guard_supported(w, h)
        });
    if small_lossy {
        foundation::log_detail!(
            "Small SDR movie: retain original and check every frame with mirrored CAMBI and native luma contours"
        );
    }
    let small_exact = small_movie && !small_lossy;
    if small_exact {
        if matches!(
            strategy.target,
            TargetVideoFormat::HevcMov | TargetVideoFormat::HevcMp4
        ) && detection
            .width
            .zip(detection.height)
            .is_some_and(|(w, h)| w.min(h) < 16 || !w.is_multiple_of(2) || !h.is_multiple_of(2))
        {
            return keep_original(
                "Exact 4:2:0 HEVC requires even dimensions of at least 16 pixels. Original retained without resizing",
            );
        }
        if removal_requested {
            return keep_original(
                "CAMBI unsupported at this size. Decoded-sample verification requires retaining the original. Disable source removal to try it",
            );
        }
        strategy.lossless = true;
        strategy.crf = 0.0;
        strategy.reason = "CAMBI unsupported at this size. Require exact decoded samples and timing. Original retained".into();
    }

    log_detail!(&format!(
        "Conversion strategy determined for {}: Target={}, Reason={}, CRF={}, Lossless={}",
        input.display(),
        strategy.target.extension(),
        strategy.reason,
        if strategy.lossless {
            "not applicable".to_owned()
        } else {
            format!("{:.1}", strategy.crf)
        },
        strategy.lossless
    ));

    if let Err(e) = config.codec.validate_delivery_flags(config.apple_compat()) {
        foundation::media_conversion_gate::delivery_api_path_fallback_audit(
            "av1_apple_compat_conflict",
            input,
            e.to_string(),
        );
        foundation::log_hint!("remove --apple-compat or change codec to hevc.");
        return Err(VidQualityError::GeneralError(e.to_string()));
    }

    if detection.compression == crate::detection_api::CompressionType::Lossless
        && !config.codec.supports_lossless_archival_mkv()
    {
        return keep_original(
            "Distribution cannot preserve this lossless source. Original retained",
        );
    }
    if detection.should_preserve_high_bit_depth() && strategy.target == TargetVideoFormat::Gif {
        return keep_original(
            "GIF cannot preserve high bit depth or HDR video color. Original retained",
        );
    }
    let lossless_only =
        !foundation::delivery_codec_strategy::advanced_allows_lossy() || removal_requested;
    if strategy.target == TargetVideoFormat::HevcLosslessMkv
        && std::env::var_os("PEMIA_ADVANCED_PHOTOS").is_some()
    {
        return keep_original("Lossless MKV requires local delivery. Original retained");
    }
    if strategy.target != TargetVideoFormat::Skip && lossless_only {
        if !small_exact && !has_exact_video_route(&strategy) {
            return keep_original(
                "This route can change samples. Lossy encoding requires explicit consent and retained sources",
            );
        }
        if !rehearsing && should_delegate_to_animated_mp4_matched(input, &detection)? {
            return keep_original(
                "Animated preprocessing cannot prove exact samples and timing. Original retained",
            );
        }
    }
    // Avoid another presentation probe (up to 300 packets) for policy-only retention.
    if let Some(reason) =
        foundation::image::special_media::video_retention(input, &detection, strategy.target)
            .map_err(|error| {
                // Recover typed sidecar refusals without hiding the probe's exit status.
                error
                    .downcast::<std::io::Error>()
                    .map_or_else(VidQualityError::Other, VidQualityError::from)
            })?
    {
        if let Some(report) = rehearsal {
            report.reason = Some(foundation::ffprobe::presentation_code(reason));
        }
        return keep_original(reason);
    }
    if strategy.target == TargetVideoFormat::Skip {
        if let Some(report) = rehearsal {
            report.reason = Some("strategy");
        }
        return keep_original(&strategy.reason);
    }
    if rehearsal.is_some()
        && (strategy.lossless
            || !matches!(
                strategy.target,
                TargetVideoFormat::HevcMov | TargetVideoFormat::HevcMp4 | TargetVideoFormat::Av1Mp4
            ))
    {
        return ignored_static_output(input, "Only lossy movie candidates are rehearsed", None);
    }

    if let Some(report) = &mut rehearsal {
        report.stage = "prepare";
    }
    let removal_input = config
        .should_delete_original()
        .then(|| foundation::pipeline::verification::FinalInputObservation::capture(input))
        .transpose()?;
    let output_dir = foundation::media_conversion_gate::resolve_output_dir_for_delivery(
        input,
        config.base_dir.as_deref(),
        config.output_dir.as_deref(),
    )?;

    std::fs::create_dir_all(&output_dir)?;

    // GIF as source has no Apple compatibility issue; use the already-sniffed codec, not its suffix.
    let source_is_gif = content_codec == Some(foundation::quality_matcher::SourceCodec::Gif);

    let separate_output = config.output_dir.is_some()
        && !config.in_place()
        && input
            .parent()
            .and_then(|p| p.canonicalize().ok())
            .zip(output_dir.canonicalize().ok())
            .is_some_and(|(source, dest)| source != dest);
    let output_path = output_dir.join(delivery_filename(
        input,
        strategy.target,
        config.apple_compat(),
        separate_output,
    ));
    let output_path = foundation::conversion::reserve_output_path(input, &output_path);
    foundation::conversion::validate_output_path(&output_path, config.base_dir.as_deref())
        .map_err(VidQualityError::ConversionError)?;

    foundation::path_validator::check_input_output_conflict(input, &output_path)
        .map_err(|e| VidQualityError::ConversionError(e.to_string()))?;

    if output_path.exists() && !config.force() {
        let skip_reason = format!("Output exists: {}", output_path.display());
        foundation::progress_mode::video_skipped(input, &skip_reason);
        return Ok(ConversionOutput {
            input_path: input.display().to_string(),
            output_path: String::new(),
            strategy,
            input_size: detection.file_size,
            output_size: 0,
            size_ratio: 1.0,
            success: true,
            message: format!(
                " Pipeline Guard: Output path occupied ({}); skipping redundant processing",
                output_path.display()
            ),
            final_crf: 0.0,
            exploration_attempts: 0,
            blake3: None,
            ignored: false,
        });
    }

    let temp_path = foundation::path_safety::isolated_temp_path_for_search(&output_path)
        .map_err(|e| VidQualityError::conversion_error(e.to_string()))?;
    let _temp_guard = foundation::conversion::TempOutputGuard::new(temp_path.clone());

    foundation::infra::static_logs::log_stage(
        "🎬",
        "Auto Mode",
        &format!("{} → {}", input.display(), strategy.target.as_str()),
    );
    foundation::log_detail!(&format!(
        "{} {}",
        foundation::infra::static_logs::messages::REASON_STR,
        strategy.reason
    ));

    let allow_static = config.allow_hdr10plus_static_fallback() && !lossless_only;
    let static_fallback;
    let (pre_metadata_size, final_crf, attempts, explore_result_opt) = match strategy.target {
        _ if small_exact => {
            static_fallback = false;
            if !foundation::image::vid_delivery::lossless_mov::encode_exact_movie(
                input,
                &temp_path,
                strategy.target,
                config.archive_mode(),
            )? {
                return keep_original(
                    "CAMBI unsupported at this size and exact encoding cannot preserve these tracks. Original retained",
                );
            }
            (std::fs::metadata(&temp_path)?.len(), 0.0, 0, None)
        }
        TargetVideoFormat::Ignored | TargetVideoFormat::Apng | TargetVideoFormat::AnimatedWebP => {
            return Err(VidQualityError::GeneralError(
                "Unexpected non-video target reached in video encoding".to_string(),
            ));
        }
        TargetVideoFormat::HevcLosslessMkv => {
            foundation::infra::static_logs::log_stage(
                "",
                "Lossless Mode",
                &format!(
                    "Using {} Lossless Mode",
                    config.codec.as_str().to_uppercase()
                ),
            );
            // The disposable input was already checked before search.
            if !rehearsing && should_delegate_to_animated_mp4_matched(input, &detection)? {
                foundation::media_conversion_gate::delivery_pipeline_batch_audit(
                    "animated_mkv_lossless_route",
                    format!(
                        "{}: routing animated raster to convert_to_mkv_lossless (JXL/WebP preprocess + HEVC lossless MKV)",
                        input.display()
                    ),
                );
                let convert_options = convert_options_from_config(config);
                let task = crate::animated_image::convert_to_mkv_lossless(input, &convert_options)?;
                return task_result_to_conversion_output(
                    input, &detection, strategy, task, 0.0, 0, cache,
                );
            }
            let (size, downgraded) = execute_lossless(
                &detection,
                &temp_path,
                config.child_threads,
                config.codec,
                config.apple_compat(),
                foundation::delivery_codec_strategy::EncoderModeFlags::empty()
                    | if config.ultimate_mode() {
                        foundation::delivery_codec_strategy::EncoderModeFlags::ULTIMATE
                    } else {
                        foundation::delivery_codec_strategy::EncoderModeFlags::empty()
                    }
                    | if config.archive_mode() {
                        foundation::delivery_codec_strategy::EncoderModeFlags::ARCHIVE
                    } else {
                        foundation::delivery_codec_strategy::EncoderModeFlags::empty()
                    },
                allow_static,
            )?;
            static_fallback = downgraded;
            (size, 0.0, 0, None)
        }
        TargetVideoFormat::Gif => {
            let result = crate::animated_image::convert_to_gif_with_playback(
                input,
                &convert_options_from_config(config),
                playback,
            )?;

            if result.outcome() != foundation::conversion::Outcome::Converted {
                return task_result_to_conversion_output(
                    input, &detection, strategy, result, 0.0, 0, cache,
                );
            }

            let output_size = result.output_size.ok_or_else(|| {
                VidQualityError::ConversionError(
                    "GIF conversion success but missing output size".to_string(),
                )
            })?;
            let output_path = result.output_path.ok_or_else(|| {
                VidQualityError::ConversionError(
                    "GIF conversion success but missing output path".to_string(),
                )
            })?;
            let size_ratio = if detection.file_size > 0 {
                let ratio = Rational::from((output_size, detection.file_size));
                ratio.to_f64()
            } else {
                1.0_f64
            };

            log_success!(&format!(
                "GIF Recovery: Restoration finalized ({} → {} | Ratio: {:.1}%)",
                foundation::format_bytes(detection.file_size),
                foundation::format_bytes(output_size),
                size_ratio * 100.0_f64
            ));

            // Update cache hint for successful GIF recovery (no fabricated CRF; GIF path has no CRF grid)
            if result.success {
                detection.precision.last_best_crf = None;
                detection.precision.last_best_effort_crf = None;
                if let Some(cache) = cache {
                    if let Err(e) = cache.store_video_analysis(input, &detection) {
                        foundation::media_conversion_gate::video_cache_store_failed_audit(
                            input,
                            "gif-recovery-hint",
                            e,
                        );
                    } else {
                        log_detail!(
                            "Cache Sync: Persisted GIF recovery telemetry to analysis repository"
                        );
                    }
                }
            }

            return Ok(ConversionOutput {
                input_path: input.display().to_string(),
                output_path,
                strategy,
                input_size: detection.file_size,
                output_size,
                size_ratio,
                success: result.success,
                message: result.message,
                final_crf: 0.0,
                exploration_attempts: 0,
                blake3: None,
                ignored: false,
            });
        }
        TargetVideoFormat::HevcMov
        | TargetVideoFormat::HevcMp4
        | TargetVideoFormat::Av1Mp4
        | TargetVideoFormat::Av2Mp4
        | TargetVideoFormat::VvcMp4 => {
            if !rehearsing && should_delegate_to_animated_mp4_matched(input, &detection)? {
                let convert_options = convert_options_from_config(config);
                if !config.explore_smaller() && !config.match_quality() {
                    foundation::media_conversion_gate::delivery_pipeline_batch_audit(
                        "animated_mp4_crf0_route",
                        format!(
                            "{}: routing animated raster to convert_to_mp4 (CRF 0 deconstruct, no GPU explore)",
                            input.display()
                        ),
                    );
                    let task = crate::animated_image::convert_to_mp4(input, &convert_options)?;
                    return task_result_to_conversion_output(
                        input, &detection, strategy, task, 0.0, 0, cache,
                    );
                }
                foundation::media_conversion_gate::delivery_pipeline_batch_audit(
                    "animated_mp4_matched_route",
                    format!(
                        "{}: routing animated raster to convert_to_mp4_matched (JXL/WebP/AVIF preprocess + GPU explore)",
                        input.display()
                    ),
                );
                let (initial_crf, source) = measured_crf(input, &detection, config.codec)?;
                let task = crate::animated_image::convert_to_mp4_matched(
                    input,
                    &convert_options,
                    initial_crf,
                    source,
                    animated_raster_has_alpha(input),
                )?;
                let (final_crf, exploration_attempts) = if task.skipped || !task.success {
                    (0.0_f32, 0_u8)
                } else {
                    let final_crf = task.explore_final_crf.ok_or_else(|| {
                        VidQualityError::ConversionError(format!(
                            "{}: animated GPU explore succeeded but explore_final_crf is missing",
                            input.display()
                        ))
                    })?;
                    let iterations = task.explore_iterations.ok_or_else(|| {
                        VidQualityError::ConversionError(format!(
                            "{}: animated GPU explore succeeded but explore_iterations is missing",
                            input.display()
                        ))
                    })?;
                    let exploration_attempts = u8::try_from(iterations).map_err(|_| {
                        VidQualityError::ConversionError(format!(
                            "Exploration iteration limit exceeded ({iterations} > 255) for {}",
                            input.display()
                        ))
                    })?;
                    (final_crf, exploration_attempts)
                };
                return task_result_to_conversion_output(
                    input,
                    &detection,
                    strategy,
                    task,
                    final_crf,
                    exploration_attempts,
                    cache,
                );
            }

            let width = detection
                .width
                .ok_or_else(|| anyhow::anyhow!("ffprobe returned no width"))?;
            let height = detection
                .height
                .ok_or_else(|| anyhow::anyhow!("ffprobe returned no height"))?;
            let vf_args = foundation::get_ffmpeg_dimension_args(width, height, false);
            let input_path = Path::new(&detection.file_path);

            // Log media info to log file only (for SSIM/quality context); not shown on terminal.
            match foundation::analyze_video_quality_from_detection(&detection) {
                Ok(quality_analysis) => {
                    foundation::log_media_info_for_quality(&quality_analysis, input_path);
                }
                Err(err) => {
                    foundation::media_conversion_gate::probe_layer_batch_audit(
                        "video_quality_log_analysis_failed",
                        format!(
                            "quality log analysis failed for {}: {err}",
                            input_path.display()
                        ),
                    );
                }
            }

            let flag_mode =
                foundation::validate_flags_result_with_ultimate(foundation::FlagRequest {
                    base: foundation::FlagBase {
                        explore: config.explore_smaller(),
                        match_quality: config.match_quality(),
                        compress: config.require_compression(),
                    },
                    tier: foundation::FlagTier {
                        ultimate: config.ultimate_mode(),
                    },
                })
                .map_err(VidQualityError::ConversionError)?;

            let ultimate = flag_mode.is_ultimate();
            if ultimate
                && !small_lossy
                && let Some(reason) =
                    foundation::video_explorer::ssim_calculator::cambi_resolution_issue(
                        width, height,
                    )
            {
                return keep_original(&format!(
                    "{reason} Skipped before encoding. Original retained"
                ));
            }

            let use_gpu = config.use_gpu();
            if !use_gpu {
                let encoder_name = config.codec.cpu_encoder_name();
                if ultimate {
                    foundation::log_detail!(&format!(
                        "Compute Strategy: Utilizing {encoder_name} (CPU) with 3D quality gate (VMAF/CAMBI/PSNR-UV)",
                    ));
                } else {
                    foundation::log_detail!(&format!(
                        "Compute Strategy: Utilizing {} (CPU) for maximum structural fidelity (SSIM ≥ {:.2})",
                        encoder_name,
                        foundation::constants::UI_QUALITY_GOOD_THRESHOLD
                    ));
                }
            }

            let (predicted_crf, source) = measured_crf(input, &detection, config.codec)?;
            let warm_start_crf = if let Some(hint) = detection.precision.last_best_crf {
                foundation::log_hint!(&format!(
                    "Warm Start: Utilizing cached CRF hint ({hint:.2}) for accelerated anchor search"
                ));
                Some(hint)
            } else if let Some(hint) = detection.precision.last_best_effort_crf {
                foundation::log_hint!(&format!(
                    "Warm Start: Utilizing best-effort CRF hint ({hint:.2}) for accelerated anchor search"
                ));
                Some(hint)
            } else if let Some(hint) = config.codec.warm_start_crf_hint() {
                foundation::log_hint!(&format!(
                    "Warm Start: Utilizing global {} success CRF ({hint:.2}) for anchor convergence",
                    config.codec.as_str().to_uppercase()
                ));
                Some(foundation::numeric_cast::f64_to_f32_lossy(hint))
            } else {
                None
            };
            let search_crf = foundation::media_conversion_gate::warm_start_crf_or_predicted(
                warm_start_crf,
                predicted_crf,
                input,
                config.codec.as_str(),
            );
            foundation::log_detail!(&format!(
                "{} {}: base CRF {:.2} → search anchor {:.2}",
                if ultimate { "[Ultimate]" } else { "[Precise]" },
                flag_mode.description_en(),
                predicted_crf,
                search_crf
            ));
            let dv_rpu = prepare_dv_rpu(&detection)?;
            let hdr10plus = prepare_hdr10plus_metadata(&detection, allow_static)?;
            static_fallback = detection.flags.hdr.is_hdr10_plus && hdr10plus.is_none();
            let hdr_x265_params = build_hevc_x265_extra_params(
                &detection,
                hdr_pix_fmt(&detection),
                dv_rpu.as_ref(),
                hdr10plus.as_ref(),
            );

            let hdr_x265_params_opt = if hdr_x265_params.is_empty() {
                None
            } else {
                Some(hdr_x265_params)
            };

            let explore_preset = if config.archive_mode() {
                foundation::EncoderPreset::Veryslow
            } else if ultimate {
                foundation::EncoderPreset::Slower
            } else {
                foundation::EncoderPreset::Medium
            };
            let request = foundation::GpuSearchRequest {
                input: input.to_path_buf(),
                source,
                prepared_input: None,
                output: temp_path.clone(),
                vf_args,
                baseline_crf: search_crf,
                warm_start_crf,
                flags: foundation::delivery_codec_strategy::gpu_search_flags_for_codec(
                    config.codec,
                    foundation::GpuSearchFeatures {
                        ultimate_mode: ultimate,
                        apple_compat: config.apple_compat(),
                        archive_mode: config.archive_mode(),
                    },
                    foundation::GpuSearchValidation {
                        force_ms_ssim_long: config.force_ms_ssim_long(),
                        allow_size_tolerance: config.allow_size_tolerance(),
                    },
                ),
                min_ssim: config.min_ssim,
                max_threads: config.child_threads,
                hdr_x265_params: if config.codec == SelectedCodec::Hevc {
                    hdr_x265_params_opt
                } else {
                    None
                },
                preset: explore_preset,
            };
            let explore_result = if let Some(report) = &mut rehearsal {
                use foundation::video_explorer::VideoEncoder;
                use foundation::video_explorer::gpu_coarse_search::TrialStage;
                let encoder = if config.codec == SelectedCodec::Av1 {
                    VideoEncoder::Av1
                } else {
                    VideoEncoder::Hevc
                };
                request
                    .rehearse(encoder, &mut report.comparison)
                    .inspect_err(|error| {
                        report.stage = match error.downcast_ref::<TrialStage>() {
                            Some(TrialStage::Encode) => "encode",
                            Some(TrialStage::Verify) => "quality_check",
                            None => "prepare",
                        };
                    })
                    .map_err(VidQualityError::Other)
            } else {
                config
                    .codec
                    .explore_with_gpu(&request)
                    .map_err(|e| VidQualityError::ConversionError(e.to_string()))
            }?;

            for log_line in &explore_result.log {
                foundation::log_detail!(log_line);
            }

            // Refuse missing or failed quality evidence before either publication path.
            let quality_required =
                config.match_quality() || explore_result.uses_ultimate_quality_contract();
            let quality_block = explore_result.perceptual_quality_failed()
                || explore_result.measured_quality_rejection()
                || (quality_required && !explore_result.perceptual_quality_met())
                || explore_result.enhanced_verify_fail_reason.is_some();
            if quality_block
                || ((quality_required || config.explore_smaller())
                    && !explore_result
                        .pipeline_acceptable(quality_required, config.explore_smaller()))
            {
                let decision =
                    ExploreGateRejectionDecision::inspect_and_log(input, &explore_result);
                if let Some(report) = rehearsal {
                    report.status = if decision.failed
                        || explore_result.enhanced_verify_fail_reason.is_some()
                    {
                        report.reason = Some("quality_check");
                        "error"
                    } else if explore_result.measured_quality_rejection() {
                        report.reason = explore_result.quality_rejection_code;
                        report.no_saving = explore_result.output_pure_media_size
                            >= explore_result.input_pure_media_size;
                        "quality"
                    } else {
                        "size"
                    };
                    return retained_output(input, Some(input), report.status);
                }

                // Compatibility fallback still requires measured quality and a final payload size check.
                if !quality_block
                    && explore_result.measured_size_rejection()
                    && foundation::should_keep_apple_fallback_hevc_output(
                        foundation::AppleFallbackKeepRequest {
                            codec_str: detection.codec.as_str(),
                            input_pure_media_size: explore_result.input_pure_media_size,
                            output_pure_media_size: explore_result.output_pure_media_size,
                            flags: foundation::AppleFallbackFlags {
                                outcome: foundation::AppleOutcomeFlags {
                                    allow_size_tolerance: config.allow_size_tolerance(),
                                },
                                context: foundation::AppleContextFlags {
                                    apple_compat: config.apple_compat(),
                                    source_is_gif,
                                    ultimate_explore: explore_result.ultimate_mode,
                                },
                            },
                        },
                    )
                {
                    foundation::media_conversion_gate::apple_compat_fallback_audit(
                        "apple_compat_hevc_quality",
                        input,
                        format!(
                            "checking best-effort HEVC (CRF {:.2}, {} iters) against the delivery policy",
                            explore_result.optimal_crf, explore_result.iterations
                        ),
                    );
                    let output_size = match commit_video_candidate(
                        &temp_path,
                        &output_path,
                        config,
                        input,
                        static_fallback,
                        &strategy,
                    )? {
                        VideoCommit::Published(size) => size,
                        VideoCommit::SizeRejected(reason) => return keep_original(&reason),
                        VideoCommit::Existing => return Ok(concurrent_output_skip_conversion_output(
                            input,
                            &detection,
                            ConversionStrategy {
                                target: hevc_delivery_target(config.apple_compat()),
                                reason: "Apple compat fallback: best-effort HEVC passed delivery checks".to_string(),
                                command: String::new(),
                                preserve_audio: detection.flags.streams.has_audio,
                                crf: explore_result.optimal_crf,
                                lossless: false,
                            },
                        )),
                    };
                    return Ok(ConversionOutput {
                        input_path: input.display().to_string(),
                        output_path: output_path.display().to_string(),
                        strategy: ConversionStrategy {
                            target: hevc_delivery_target(config.apple_compat()),
                            reason:
                                "Apple compat fallback: best-effort HEVC passed delivery checks"
                                    .to_string(),
                            command: String::new(),
                            preserve_audio: detection.flags.streams.has_audio,
                            crf: explore_result.optimal_crf,
                            lossless: false,
                        },
                        input_size: detection.file_size,
                        output_size,
                        size_ratio: {
                            let ratio = Rational::from((output_size, detection.file_size.max(1)));
                            ratio.to_f64()
                        },
                        success: true,
                        message: format!(
                            "Apple compat fallback: kept best-effort output (CRF {:.2}, {} iters); quality and payload checks passed",
                            explore_result.optimal_crf, explore_result.iterations
                        ),
                        final_crf: explore_result.optimal_crf,
                        exploration_attempts: u8::try_from(explore_result.iterations).map_err(
                            |_| {
                                VidQualityError::ConversionError(format!(
                                    "Exploration iteration limit exceeded ({} > 255) for {}",
                                    explore_result.iterations,
                                    input.display()
                                ))
                            },
                        )?,
                        blake3: None,
                        ignored: false,
                    });
                }

                foundation::media_conversion_gate::delivery_remove_file_or_audit(
                    "explore_gate_rejected_temp",
                    &temp_path,
                );
                foundation::copy_on_skip_or_fail(
                    input,
                    config.output_dir.as_deref(),
                    config.base_dir.as_deref(),
                    false,
                )
                .map_err(VidQualityError::verification_io_error)?;

                if !decision.failed {
                    record_no_candidate(
                        input,
                        detection.file_size,
                        explore_result.measured_size_rejection(),
                    )?;
                    foundation::progress_mode::video_skipped(input, &decision.message);
                }
                decision.emit_summary();
                return decision.into_output(input, &detection, &explore_result);
            }

            (
                explore_result.output_size,
                explore_result.optimal_crf,
                u8::try_from(explore_result.iterations).map_err(|_| {
                    VidQualityError::ConversionError(format!(
                        "Exploration iteration limit exceeded ({} > 255) for {}",
                        explore_result.iterations,
                        input.display()
                    ))
                })?,
                Some(explore_result),
            )
        }

        TargetVideoFormat::Ffv1Mkv => {
            return Err(VidQualityError::GeneralError(format!(
                "Invalid HEVC delivery target for {}: strategy selected FFV1/MKV",
                input.display()
            )));
        }
        TargetVideoFormat::Skip => {
            return Err(VidQualityError::GeneralError(format!(
                "Invalid conversion state for {}: Skip target reached after skip handling",
                input.display()
            )));
        }
    };

    if let Some(report) = &mut rehearsal {
        report.stage = "delivery_check";
    }
    // Verify temp file exists before commit
    if !temp_path.try_exists()? {
        foundation::media_conversion_gate::delivery_api_path_fallback_audit(
            "temp_missing_before_commit",
            input,
            format!(
                "temp output missing before commit ({})",
                temp_path.display()
            ),
        );
        return Err(VidQualityError::ConversionError(format!(
            "Temp file not found: {}",
            temp_path.display()
        )));
    }

    let output_size = match commit_video_candidate(
        &temp_path,
        &output_path,
        config,
        input,
        static_fallback,
        &strategy,
    )? {
        VideoCommit::Published(size) => size,
        VideoCommit::SizeRejected(reason) => {
            if let Some(report) = rehearsal {
                report.status = "size";
                report.reason = Some("final_size");
            }
            return keep_original(&reason);
        }
        VideoCommit::Existing => {
            log_detail!("Output was created concurrently, skipping overwrite");
            return Ok(concurrent_output_skip_conversion_output(
                input, &detection, strategy,
            ));
        }
    };

    let metadata_delta =
        foundation::video_explorer::detect_metadata_size(pre_metadata_size, output_size);
    if metadata_delta > 0 {
        foundation::log_detail!(&format!("Metadata: +{metadata_delta} bytes"));
    }
    let size_ratio = {
        let ratio = Rational::from((output_size, detection.file_size.max(1)));
        ratio.to_f64()
    };

    // Only published and verified candidates may seed the next search.
    let cache_exact_hint = success_status_for_cache(
        strategy.target,
        explore_result_opt.as_ref(),
        config.match_quality(),
        config.explore_smaller(),
    );
    let cache_best_effort_hint = best_effort_status_for_cache(
        strategy.target,
        explore_result_opt.as_ref(),
        final_crf,
        config.match_quality(),
        config.explore_smaller(),
    );

    if cache_exact_hint && rehearsal.is_none() {
        config.codec.record_global_crf_hit(final_crf);
    }
    if let Some(cache) = cache
        && (cache_exact_hint || cache_best_effort_hint)
    {
        if cache_exact_hint {
            detection.precision.last_best_crf = Some(final_crf);
            detection.precision.last_best_effort_crf = None;
        } else {
            detection.precision.last_best_effort_crf = Some(final_crf);
        }
        if let Err(e) = cache.store_video_analysis(input, &detection) {
            foundation::media_conversion_gate::video_cache_store_failed_audit(
                input,
                &format!("crf-hint; exact={cache_exact_hint}"),
                e,
            );
        } else {
            log_detail!(&format!(
                "Updated video cache with {} CRF hint: {:.2}",
                if cache_exact_hint {
                    "exact"
                } else {
                    "best-effort"
                },
                final_crf
            ));
        }
    }

    if let Some(source) = removal_input {
        let delivered =
            foundation::pipeline::verification::FinalInputObservation::capture(&output_path)?;
        if !has_exact_video_route(&strategy)
            || !foundation::live_photo::find_live_companions(input)?.is_empty()
        {
            return Err(VidQualityError::ConversionError(
                "Source removal requires a standalone lossless video".into(),
            ));
        }
        foundation::image::vid_delivery::advanced::verify_lossless_samples(input, &output_path)?;
        foundation::checkpoint::safe_delete_original_observed(
            input,
            &output_path,
            foundation::MIN_OUTPUT_SIZE_BEFORE_DELETE_VIDEO,
            &source,
            &delivered,
        )?;
        foundation::log_detail!(
            foundation::infra::static_logs::messages::ORIGINAL_DELETED_VERIFIED
        );
    }

    foundation::log_detail!(&format!(
        "Complete file including metadata: {} → {output_size} bytes ({:+} bytes)",
        detection.file_size,
        i128::from(output_size) - i128::from(detection.file_size)
    ));

    Ok(ConversionOutput {
        input_path: input.display().to_string(),
        output_path: output_path.display().to_string(),
        strategy: ConversionStrategy {
            target: strategy.target,
            reason: strategy.reason,
            command: String::new(),
            preserve_audio: detection.flags.streams.has_audio,
            crf: final_crf,
            lossless: strategy.lossless,
        },
        input_size: detection.file_size,
        output_size,
        size_ratio,
        success: true,
        message: if small_exact {
            "Decoded video samples, timing and tracks verified. Original retained".to_owned()
        } else if attempts > 0 {
            format!("Explored {attempts} CRF values, final CRF: {final_crf}")
        } else {
            "Conversion successful".to_string()
        },
        final_crf,
        exploration_attempts: attempts,
        blake3: None,
        ignored: false,
    })
}

fn success_status_for_cache(
    target: TargetVideoFormat,
    explore_result: Option<&foundation::ExploreResult>,
    match_quality: bool,
    explore_smaller: bool,
) -> bool {
    matches!(target, TargetVideoFormat::Gif)
        || (matches!(
            target,
            TargetVideoFormat::HevcMov | TargetVideoFormat::HevcMp4 | TargetVideoFormat::Av1Mp4
        ) && explore_result
            .is_some_and(|r| r.pipeline_acceptable(match_quality, explore_smaller)))
}

fn best_effort_status_for_cache(
    target: TargetVideoFormat,
    explore_result: Option<&foundation::ExploreResult>,
    final_crf: f32,
    match_quality: bool,
    explore_smaller: bool,
) -> bool {
    matches!(
        target,
        TargetVideoFormat::HevcMov | TargetVideoFormat::HevcMp4 | TargetVideoFormat::Av1Mp4
    ) && final_crf > 0.0
        && explore_result.is_some_and(|r| {
            !r.pipeline_acceptable(match_quality, explore_smaller) && r.quality_passed.is_failed()
        })
}

// Use the same packet measurement for the initial estimate and the search.
// A container bitrate includes tags, artwork, audio and mux overhead.
fn measured_crf(
    input: &Path,
    detection: &Detection,
    codec: SelectedCodec,
) -> Result<(f32, foundation::StrictPureMediaMeasurement)> {
    let source = foundation::measure_strict_pure_media(input)?;
    let mut media = detection.clone();
    media.file_size = source.video_packet_bytes;
    media.bitrate = foundation::media_conversion_gate::probe_ffprobe_bit_rate_or_derived_from_size(
        None,
        media.file_size,
        media.duration_secs,
    );
    media.video_bitrate = media.bitrate.or(detection.video_bitrate);
    Ok((calculate_matched_crf(&media, &codec)?, source))
}

/// Calculate matched CRF based on detection results and selected codec.
///
/// # Errors
/// Returns an error if calculation fails.
///
/// # Panics
/// Panics if the ffprobe-backed detection is missing `width` or `height`.
pub fn calculate_matched_crf(detection: &Detection, codec: &SelectedCodec) -> Result<f32> {
    let mut builder = foundation::VideoAnalysisBuilder::new()
        .basic(
            detection.codec.as_str(),
            detection.width.ok_or_else(|| {
                anyhow::anyhow!(
                    "calculate_matched_crf: ffprobe returned no width for {}",
                    detection.file_path
                )
            })?,
            detection.height.ok_or_else(|| {
                anyhow::anyhow!(
                    "calculate_matched_crf: ffprobe returned no height for {}",
                    detection.file_path
                )
            })?,
            detection.fps,
            detection.duration_secs,
        )
        .bit_depth(detection.bit_depth)
        .file_size(detection.file_size);

    if let Some(vbr) = detection.video_bitrate {
        builder = builder.video_bitrate(vbr);
    } else if let Some(br) = detection.bitrate {
        builder = builder.video_bitrate(br);
    }

    if !detection.pix_fmt.is_empty() {
        builder = builder.pix_fmt(&detection.pix_fmt);
    }

    if let Some((color_space_str, is_hdr)) = detection.color_space.quality_matcher_color_profile() {
        builder = builder.color(color_space_str, is_hdr);
    }
    if detection.is_hdr() {
        builder = builder.hdr(true);
    }

    if detection.flags.content.has_b_frames {
        builder = builder.gop(Some(60), Some(2));
    }

    let analysis = builder.build();

    let result = codec
        .calculate_crf_from_quality_analysis(&analysis)
        .map_err(|e| VidQualityError::GeneralError(e.to_string()))?;

    let encoder = codec.quality_encoder_type().ok_or_else(|| {
        VidQualityError::GeneralError(format!(
            "{} encoder type not yet implemented",
            codec.as_str().to_uppercase()
        ))
    })?;
    foundation::log_quality_analysis(&analysis, &result, encoder);
    Ok(result.crf)
}

fn execute_lossless(
    detection: &Detection,
    output: &Path,
    max_threads: usize,
    codec: SelectedCodec,
    apple_compat: bool,
    encoder_modes: foundation::delivery_codec_strategy::EncoderModeFlags,
    allow_hdr10plus_static_fallback: bool,
) -> Result<(u64, bool)> {
    if !codec.supports_lossless_archival_mkv() {
        return Err(VidQualityError::ConversionError(format!(
            "lossless archival encode requires --codec hevc; got {}",
            codec.as_str()
        )));
    }

    let codec_name = codec.as_str().to_uppercase();
    foundation::media_conversion_gate::delivery_api_path_fallback_audit(
        "lossless_encode_warning",
        Path::new(&detection.file_path),
        format!("{codec_name} lossless encode: slow path with large output expected"),
    );

    let dv_rpu = prepare_dv_rpu(detection)?;

    // Attempt to extract HDR10+ metadata for injection
    let hdr10plus = prepare_hdr10plus_metadata(detection, allow_hdr10plus_static_fallback)?;

    let x265_memory_profile = foundation::x265_params::memory_profile_for_detection(detection);
    if x265_memory_profile.is_low_memory() {
        foundation::log_info!(
            label = "x265",
            "Applying low-memory x265 profile for large/archival-grade source: size={:.2} GB, codec={}, path={}",
            foundation::numeric_cast::u64_to_f64(detection.file_size)
                / foundation::numeric_cast::u64_to_f64(foundation::constants::BYTES_PER_GB),
            detection.codec.as_str(),
            detection.file_path
        );
    }
    let extra_x265_params = build_hevc_x265_extra_params(
        detection,
        hdr_pix_fmt(detection),
        dv_rpu.as_ref(),
        hdr10plus.as_ref(),
    );
    let x265_params = foundation::x265_params::format_x265_lossless_params(
        max_threads,
        (!extra_x265_params.is_empty()).then_some(extra_x265_params.as_str()),
        x265_memory_profile,
    );

    let pix_fmt = hdr_pix_fmt(detection);
    let vf_args = foundation::get_ffmpeg_dimension_args(
        detection.width.ok_or_else(|| {
            anyhow::anyhow!("ffprobe returned no width for {}", detection.file_path)
        })?,
        detection.height.ok_or_else(|| {
            anyhow::anyhow!("ffprobe returned no height for {}", detection.file_path)
        })?,
        false,
    );

    let input_arg = foundation::safe_path_arg(Path::new(&detection.file_path))
        .as_ref()
        .to_string();
    let ultimate =
        encoder_modes.contains(foundation::delivery_codec_strategy::EncoderModeFlags::ULTIMATE);
    let archive =
        encoder_modes.contains(foundation::delivery_codec_strategy::EncoderModeFlags::ARCHIVE);
    let mut args = vec![
        "-y".to_string(),
        "-threads".to_string(),
        max_threads.to_string(),
        "-i".to_string(),
        input_arg,
        "-c:v".to_string(),
        foundation::constants::LIB_X265.to_string(),
        "-pix_fmt".to_string(),
        pix_fmt.to_string(),
        foundation::constants::FFMPEG_ARG_X265_PARAMS.to_string(),
        x265_params,
        foundation::constants::FFMPEG_ARG_PRESET.to_string(),
        if archive {
            foundation::constants::FFMPEG_PRESET_VERYSLOW.to_string()
        } else if ultimate {
            foundation::constants::FFMPEG_PRESET_SLOWER.to_string()
        } else {
            foundation::constants::FFMPEG_PRESET_MEDIUM.to_string()
        },
    ];
    if apple_compat {
        args.extend([
            foundation::constants::FFMPEG_ARG_TAG_VIDEO.to_string(),
            foundation::constants::FFMPEG_TAG_HVC1.to_string(),
        ]);
    }

    // Forward all HDR colour metadata
    args.extend(build_hdr_ffmpeg_args(detection));

    for arg in &vf_args {
        args.push(arg.clone());
    }

    if detection.flags.streams.has_audio {
        // MKV supports all codecs — always copy
        args.extend(foundation::audio_args_for_container(
            detection.audio_codec.as_deref(),
            "mkv",
        ));
    } else {
        args.push("-an".to_string());
    }

    // Subtitles: MKV supports all subtitle formats — always copy
    args.extend(foundation::subtitle_args_for_container(
        detection.flags.streams.has_subtitles,
        detection.subtitle_codec.as_deref(),
        "mkv",
    ));

    let mut builder = foundation::FfmpegBuilder::new();
    builder.args(args).output(output);
    let (status, stderr) = builder.spawn()?.wait_with_output()?;

    if !status.success() {
        return Err(VidQualityError::FFmpegError {
            message: "FFmpeg command failed".to_string(),
            stderr,
            exit_code: status.code(),
            command: None,
            file_path: None,
        });
    }

    Ok((
        std::fs::metadata(output)?.len(),
        detection.flags.hdr.is_hdr10_plus && hdr10plus.is_none(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::Builder;

    #[test]
    fn final_video_gate_counts_audio_but_ignores_metadata_growth() {
        use foundation::exploration_policy::SizePolicy;
        let media = |video, audio, total| foundation::StrictPureMediaMeasurement {
            video_packet_bytes: video,
            audio_packet_bytes: audio,
            total_file_size: total,
        };
        let source = media(900, 100, 4096);
        let strict = SizePolicy::StrictlySmaller;
        assert!(video_payload_fits(source, media(899, 100, 8192), strict).unwrap());
        assert!(!video_payload_fits(source, media(800, 200, 1200), strict).unwrap());
        let larger = media(800, 201, 1200);
        assert!(!video_payload_fits(source, larger, strict).unwrap());
        let allowance = SizePolicy::AllowGrowth { max_extra_bytes: 1 };
        assert!(video_payload_fits(source, larger, allowance).unwrap());
        for invalid in [media(800, 0, 1200), media(0, 100, 1200)] {
            let error = video_payload_fits(source, invalid, allowance).unwrap_err();
            assert!(matches!(
                VidQualityError::from(error),
                VidQualityError::AnalysisError(_)
            ));
        }
    }

    #[test]
    fn video_commit_keeps_unclassified_io_fatal() {
        let dir = tempfile::tempdir().unwrap();
        let staged = dir.path().join("empty.mov");
        let output = dir.path().join("output.mov");
        std::fs::write(&staged, []).unwrap();
        let result = commit_video_candidate(
            &staged,
            &output,
            &ConversionConfig::default(),
            &dir.path().join("source.mov"),
            false,
            &ConversionStrategy {
                target: TargetVideoFormat::HevcMov,
                reason: String::new(),
                command: String::new(),
                preserve_audio: true,
                crf: 18.0,
                lossless: false,
            },
        );
        assert!(matches!(
            result,
            Err(VidQualityError::IoError(err)) if err.kind() == std::io::ErrorKind::InvalidData
        ));
        assert!(!output.exists());
    }

    const MINIMAL_TRANSPARENT_LOOP_GIF: &[u8] = &[
        b'G', b'I', b'F', b'8', b'9', b'a', // Header
        0x01, 0x00, 0x01, 0x00, // Logical screen: 1x1
        0x80, 0x00, 0x00, // Global color table, background, aspect
        0x00, 0x00, 0x00, // Color #0
        0xFF, 0xFF, 0xFF, // Color #1
        0x21, 0xFF, 0x0B, // App extension introducer
        b'N', b'E', b'T', b'S', b'C', b'A', b'P', b'E', b'2', b'.', b'0', 0x03, 0x01, 0x00, 0x00,
        0x00, // Infinite loop
        0x21, 0xF9, 0x04, 0x01, 0x0A, 0x00, 0x00, 0x00, // Frame 1 GCE, transparency + 100 ms
        0x2C, // Frame 1 image descriptor
        0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x02, 0x01, 0x00,
        0x00, // Minimal image data block
        0x21, 0xF9, 0x04, 0x01, 0x0A, 0x00, 0x00, 0x00, // Frame 2 GCE, transparency + 100 ms
        0x2C, // Frame 2 image descriptor
        0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x02, 0x01, 0x00,
        0x00, // Minimal image data block
        0x3B, // Trailer
    ];

    fn test_pts_deltas() -> Vec<f64> {
        vec![1.0 / 30.0, 1.0 / 30.0, 1.0 / 30.0]
    }

    fn test_pkt_sizes() -> Vec<u64> {
        vec![10_000, 10_100, 9_900]
    }

    #[test]
    fn special_media_short_high_depth_sdr_and_hdr_never_select_gif() {
        let mut detection = Detection {
            format: "mp4".into(),
            frame_count: Some(12),
            duration_secs: Some(1.0),
            fps: Some(12.0),
            pkt_sizes: test_pkt_sizes(),
            pts_deltas: test_pts_deltas(),
            ..Detection::default()
        };
        detection.bit_depth = Some(10);
        for hdr in [false, true] {
            detection.flags.hdr.is_dolby_vision = hdr;
            assert_eq!(detection.is_hdr(), hdr);
            for apple in [true, false] {
                let plan = determine_strategy_with_apple_compat(
                    &detection,
                    Path::new("short.mp4"),
                    apple,
                    false,
                    SelectedCodec::Hevc,
                );
                assert_ne!(plan.target, TargetVideoFormat::Gif);
            }
        }
    }

    #[test]
    fn special_media_dolby_does_not_downgrade_on_missing_or_unsupported_profile() {
        let mut detection = Detection::default();
        assert!(matches!(prepare_dv_rpu(&detection), Ok(None)));
        detection.flags.hdr.is_dolby_vision = true;
        assert!(prepare_dv_rpu(&detection).is_err());
        detection.dv_profile = Some(7);
        detection.dv_bl_signal_compatibility_id = Some(6);
        assert!(prepare_dv_rpu(&detection).is_err());
    }

    #[test]
    fn test_target_format() {
        assert_eq!(TargetVideoFormat::HevcLosslessMkv.extension(), "MKV");
        assert_eq!(TargetVideoFormat::HevcMov.extension(), "MOV");
        assert_eq!(TargetVideoFormat::HevcMp4.extension(), "MP4");
    }

    #[test]
    fn delivery_filename_uses_target_for_collision_suffix() {
        use TargetVideoFormat::{Av1Mp4, Gif, HevcLosslessMkv, HevcMov, HevcMp4};

        for (input, target, apple, expected) in [
            ("clip.Mp4", Av1Mp4, false, "clip_av1.MP4"),
            ("clip.mp4", HevcMp4, false, "clip_hevc.MP4"),
            ("clip.mov", HevcMov, true, "clip_hevc.MOV"),
            ("clip.mov", HevcLosslessMkv, true, "clip_hevc.MKV"),
            ("clip.mov", Gif, true, "clip_gif.GIF"),
            ("clip.mov", Av1Mp4, false, "clip.MP4"),
        ] {
            assert_eq!(
                delivery_filename(Path::new(input), target, apple, false),
                expected
            );
            assert_eq!(
                delivery_filename(Path::new(input), target, apple, true),
                format!("clip.{}", target.extension())
            );
        }
        assert_eq!(
            delivery_filename(Path::new("clip_av1.mp4"), Av1Mp4, false, true),
            "clip_av1.MP4"
        );
    }

    #[test]
    fn test_config_default_apple_compat() {
        let config = ConversionConfig::default();
        assert!(
            !config.apple_compat(),
            "Default apple_compat should be false"
        );
    }

    #[test]
    fn experimental_av2_cannot_be_forced_into_a_delivery_strategy() -> anyhow::Result<()> {
        let detection = crate::detection_api::Detection {
            codec: crate::detection_api::DetectedCodec::AV2,
            ..Default::default()
        };
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("source.mp4");
        for apple in [false, true] {
            for force in [false, true] {
                let strategy = determine_strategy_with_apple_compat(
                    &detection,
                    &input,
                    apple,
                    force,
                    SelectedCodec::Hevc,
                );
                assert_eq!(strategy.target, TargetVideoFormat::Skip);
                assert!(strategy.command.is_empty() && strategy.reason.contains("AV2"));
            }
        }
        Ok(())
    }

    #[test]
    fn test_strategy_normal_mode_skips_vp9() {
        let detection = crate::detection_api::Detection {
            file_path: "/test/video.webm".to_string(),
            format: "webm".to_string(),
            codec: crate::detection_api::DetectedCodec::VP9,
            codec_long: "Google VP9".to_string(),
            compression: crate::detection_api::CompressionType::Standard,
            width: Some(1920),
            height: Some(1080),
            frame_count: Some(1800),
            fps: Some(30.0),
            duration_secs: Some(60.0),
            bit_depth: Some(8),
            pix_fmt: "yuv420p".to_string(),
            file_size: 50_000_000,
            bitrate: Some(6_666_666),
            audio_codec: Some("opus".to_string()),
            quality_score: 75,
            color_space: crate::detection_api::ColorSpace::BT709,
            video_bitrate: Some(6_000_000),
            profile: None,
            bits_per_pixel: foundation::constants::VIDEO_BITS_PER_PIXEL_STANDARD,
            color_primaries: None,
            color_transfer: None,
            mastering_display: None,
            max_cll: None,
            dv_profile: None,
            dv_bl_signal_compatibility_id: None,
            subtitle_codec: None,
            max_b_frames: Some(0),
            encoder_params: None,
            audio_channels: None,
            precision: foundation::video_detection::VideoPrecisionMetadata::default(),
            tags: std::collections::HashMap::new(),
            pts_deltas: test_pts_deltas(),
            pkt_sizes: test_pkt_sizes(),
            ..Default::default()
        };

        let strategy = determine_strategy_with_apple_compat(
            &detection,
            Path::new(&detection.file_path),
            false,
            false,
            SelectedCodec::Hevc,
        );
        assert_eq!(
            strategy.target,
            TargetVideoFormat::Skip,
            "VP9 skipped in normal mode (modern format; use Apple-compat to convert)"
        );
    }

    #[test]
    fn test_strategy_apple_compat_converts_vp9() {
        let detection = crate::detection_api::Detection {
            file_path: "/test/video.webm".to_string(),
            format: "webm".to_string(),
            codec: crate::detection_api::DetectedCodec::VP9,
            codec_long: "Google VP9".to_string(),
            compression: crate::detection_api::CompressionType::Standard,
            width: Some(1920),
            height: Some(1080),
            frame_count: Some(1800),
            fps: Some(30.0),
            duration_secs: Some(60.0),
            bit_depth: Some(8),
            pix_fmt: "yuv420p".to_string(),
            file_size: 50_000_000,
            bitrate: Some(6_666_666),
            audio_codec: Some("opus".to_string()),
            quality_score: 75,
            color_space: crate::detection_api::ColorSpace::BT709,
            video_bitrate: Some(6_000_000),
            profile: None,
            bits_per_pixel: foundation::constants::VIDEO_BITS_PER_PIXEL_STANDARD,
            color_primaries: None,
            color_transfer: None,
            mastering_display: None,
            max_cll: None,
            dv_profile: None,
            dv_bl_signal_compatibility_id: None,
            subtitle_codec: None,
            max_b_frames: Some(0),
            encoder_params: None,
            audio_channels: None,
            precision: foundation::video_detection::VideoPrecisionMetadata::default(),
            tags: std::collections::HashMap::new(),
            pts_deltas: test_pts_deltas(),
            pkt_sizes: test_pkt_sizes(),
            ..Default::default()
        };

        let strategy = determine_strategy_with_apple_compat(
            &detection,
            Path::new(&detection.file_path),
            true,
            false,
            SelectedCodec::Hevc,
        );
        assert_ne!(
            strategy.target,
            TargetVideoFormat::Skip,
            "VP9 should NOT be skipped in Apple compat mode"
        );
        assert_eq!(
            strategy.target,
            TargetVideoFormat::HevcMov,
            "VP9 should be converted to HEVC MOV in Apple compat mode"
        );
    }

    #[test]
    fn test_strategy_hevc_skipped_both_modes() {
        let detection = crate::detection_api::Detection {
            file_path: "/test/video.mp4".to_string(),
            format: "mp4".to_string(),
            codec: crate::detection_api::DetectedCodec::H265,
            codec_long: "HEVC".to_string(),
            compression: crate::detection_api::CompressionType::Standard,
            width: Some(1920),
            height: Some(1080),
            frame_count: Some(1800),
            fps: Some(30.0),
            duration_secs: Some(60.0),
            bit_depth: Some(8),
            pix_fmt: "yuv420p".to_string(),
            file_size: 50_000_000,
            bitrate: Some(6_666_666),
            audio_codec: Some("aac".to_string()),
            quality_score: 80,
            color_space: crate::detection_api::ColorSpace::BT709,
            video_bitrate: Some(6_000_000),
            profile: None,
            bits_per_pixel: foundation::constants::VIDEO_BITS_PER_PIXEL_STANDARD,
            color_primaries: None,
            color_transfer: None,
            mastering_display: None,
            max_cll: None,
            dv_profile: None,
            dv_bl_signal_compatibility_id: None,
            subtitle_codec: None,
            max_b_frames: Some(0),
            encoder_params: None,
            audio_channels: None,
            precision: foundation::video_detection::VideoPrecisionMetadata::default(),
            tags: std::collections::HashMap::new(),
            pts_deltas: test_pts_deltas(),
            pkt_sizes: test_pkt_sizes(),
            ..Default::default()
        };

        let normal = determine_strategy_with_apple_compat(
            &detection,
            Path::new(&detection.file_path),
            false,
            false,
            SelectedCodec::Hevc,
        );
        assert_eq!(
            normal.target,
            TargetVideoFormat::Skip,
            "HEVC should be skipped in normal mode"
        );

        let apple = determine_strategy_with_apple_compat(
            &detection,
            Path::new(&detection.file_path),
            true,
            false,
            SelectedCodec::Hevc,
        );
        assert_eq!(
            apple.target,
            TargetVideoFormat::Skip,
            "HEVC should be skipped in Apple compat mode too"
        );
    }

    #[test]
    fn test_strategy_h264_converted_both_modes() {
        let detection = crate::detection_api::Detection {
            file_path: "/test/video.mp4".to_string(),
            format: "mp4".to_string(),
            codec: crate::detection_api::DetectedCodec::H264,
            codec_long: "H.264/AVC".to_string(),
            compression: crate::detection_api::CompressionType::Standard,
            width: Some(1920),
            height: Some(1080),
            frame_count: Some(1800),
            fps: Some(30.0),
            duration_secs: Some(60.0),
            bit_depth: Some(8),
            pix_fmt: "yuv420p".to_string(),
            file_size: 50_000_000,
            bitrate: Some(6_666_666),
            audio_codec: Some("aac".to_string()),
            quality_score: 70,
            color_space: crate::detection_api::ColorSpace::BT709,
            video_bitrate: Some(6_000_000),
            profile: None,
            bits_per_pixel: foundation::constants::VIDEO_BITS_PER_PIXEL_STANDARD,
            color_primaries: None,
            color_transfer: None,
            mastering_display: None,
            max_cll: None,
            dv_profile: None,
            dv_bl_signal_compatibility_id: None,
            subtitle_codec: None,
            max_b_frames: Some(0),
            encoder_params: None,
            audio_channels: None,
            precision: foundation::video_detection::VideoPrecisionMetadata::default(),
            tags: std::collections::HashMap::new(),
            pts_deltas: test_pts_deltas(),
            pkt_sizes: test_pkt_sizes(),
            ..Default::default()
        };

        let normal = determine_strategy_with_apple_compat(
            &detection,
            Path::new(&detection.file_path),
            false,
            false,
            SelectedCodec::Hevc,
        );
        assert_ne!(
            normal.target,
            TargetVideoFormat::Skip,
            "H.264 should NOT be skipped in normal mode"
        );

        let apple = determine_strategy_with_apple_compat(
            &detection,
            Path::new(&detection.file_path),
            true,
            false,
            SelectedCodec::Hevc,
        );
        assert_ne!(
            apple.target,
            TargetVideoFormat::Skip,
            "H.264 should NOT be skipped in Apple compat mode"
        );
    }

    #[test]
    fn test_strict_apple_compat_routing() {
        use crate::detection_api::{ColorSpace, CompressionType, DetectedCodec};

        let make_detection = |codec: DetectedCodec| -> crate::detection_api::Detection {
            crate::detection_api::Detection {
                file_path: "/test/video.mp4".to_string(),
                format: "mp4".to_string(),
                codec,
                codec_long: "Test".to_string(),
                compression: CompressionType::Standard,
                width: Some(1920),
                height: Some(1080),
                frame_count: Some(1800),
                fps: Some(30.0),
                duration_secs: Some(60.0),
                bit_depth: Some(8),
                pix_fmt: "yuv420p".to_string(),
                file_size: 50_000_000,
                bitrate: Some(6_666_666),
                audio_codec: None,
                quality_score: 70,
                color_space: ColorSpace::BT709,
                video_bitrate: Some(6_000_000),
                profile: None,
                bits_per_pixel: foundation::constants::VIDEO_BITS_PER_PIXEL_STANDARD,
                color_primaries: None,
                color_transfer: None,
                mastering_display: None,
                max_cll: None,
                dv_profile: None,
                dv_bl_signal_compatibility_id: None,
                subtitle_codec: None,
                max_b_frames: Some(0),
                encoder_params: None,
                audio_channels: None,
                precision: foundation::video_detection::VideoPrecisionMetadata::default(),
                tags: std::collections::HashMap::new(),
                pts_deltas: test_pts_deltas(),
                pkt_sizes: test_pkt_sizes(),
                ..Default::default()
            }
        };

        let test_cases = [
            (DetectedCodec::H264, false, false),
            (DetectedCodec::H265, true, true),
            (DetectedCodec::VP9, true, false),
            (DetectedCodec::AV1, true, false),
        ];

        for (codec, expected_skip_normal, expected_skip_apple) in test_cases {
            let detection = make_detection(codec.clone());

            let normal = determine_strategy_with_apple_compat(
                &detection,
                Path::new(&detection.file_path),
                false,
                false,
                SelectedCodec::Hevc,
            );
            let apple = determine_strategy_with_apple_compat(
                &detection,
                Path::new(&detection.file_path),
                true,
                false,
                SelectedCodec::Hevc,
            );

            let is_skip_normal = normal.target == TargetVideoFormat::Skip;
            let is_skip_apple = apple.target == TargetVideoFormat::Skip;

            assert_eq!(
                is_skip_normal, expected_skip_normal,
                "STRICT: {codec:?} normal mode: expected skip={expected_skip_normal}, got skip={is_skip_normal}"
            );

            assert_eq!(
                is_skip_apple, expected_skip_apple,
                "STRICT: {codec:?} Apple compat mode: expected skip={expected_skip_apple}, got skip={is_skip_apple}"
            );
        }
    }

    #[test]
    fn test_apple_compat_av1_to_hevc() {
        use crate::detection_api::{ColorSpace, CompressionType, DetectedCodec};
        let det = crate::detection_api::Detection {
            file_path: "/t.mp4".into(),
            format: "mp4".into(),
            codec: DetectedCodec::AV1,
            codec_long: "AV1".into(),
            compression: CompressionType::Standard,
            width: Some(1920),
            height: Some(1080),
            frame_count: Some(1800),
            fps: Some(30.0),
            duration_secs: Some(60.0),
            bit_depth: Some(8),
            pix_fmt: "yuv420p".into(),
            file_size: 50_000_000,
            bitrate: Some(6_666_666),
            audio_codec: Some("opus".into()),
            quality_score: 85,
            color_space: ColorSpace::BT709,
            video_bitrate: Some(6_000_000),
            profile: None,
            bits_per_pixel: foundation::constants::VIDEO_BITS_PER_PIXEL_STANDARD,
            color_primaries: None,
            color_transfer: None,
            mastering_display: None,
            max_cll: None,
            dv_profile: None,
            dv_bl_signal_compatibility_id: None,
            subtitle_codec: None,
            max_b_frames: Some(0),
            encoder_params: None,
            audio_channels: None,
            precision: foundation::video_detection::VideoPrecisionMetadata::default(),
            tags: std::collections::HashMap::new(),
            pts_deltas: test_pts_deltas(),
            pkt_sizes: test_pkt_sizes(),
            ..Default::default()
        };
        let s = determine_strategy_with_apple_compat(
            &det,
            Path::new(&det.file_path),
            true,
            false,
            SelectedCodec::Hevc,
        );
        assert_eq!(s.target, TargetVideoFormat::HevcMov);
        assert!(!s.lossless);
    }

    #[test]
    fn test_apple_compat_vvc_to_hevc() {
        use crate::detection_api::{ColorSpace, CompressionType, DetectedCodec};
        let det = crate::detection_api::Detection {
            file_path: "/t.mp4".into(),
            format: "mp4".into(),
            codec: DetectedCodec::VVC,
            codec_long: "VVC".into(),
            compression: CompressionType::Standard,
            width: Some(3840),
            height: Some(2160),
            frame_count: Some(3600),
            fps: Some(60.0),
            duration_secs: Some(60.0),
            bit_depth: Some(10),
            pix_fmt: "yuv420p10le".into(),
            file_size: 100_000_000,
            bitrate: Some(13_333_333),
            audio_codec: Some("aac".into()),
            quality_score: 90,
            color_space: ColorSpace::BT2020,
            video_bitrate: Some(12_000_000),
            profile: None,
            bits_per_pixel: foundation::constants::VIDEO_BITS_PER_PIXEL_LOW,
            color_primaries: None,
            color_transfer: None,
            mastering_display: None,
            max_cll: None,
            dv_profile: None,
            dv_bl_signal_compatibility_id: None,
            subtitle_codec: None,
            max_b_frames: Some(0),
            encoder_params: None,
            audio_channels: None,
            precision: foundation::video_detection::VideoPrecisionMetadata::default(),
            tags: std::collections::HashMap::new(),
            pts_deltas: test_pts_deltas(),
            pkt_sizes: test_pkt_sizes(),
            ..Default::default()
        };
        let s = determine_strategy_with_apple_compat(
            &det,
            Path::new(&det.file_path),
            true,
            false,
            SelectedCodec::Hevc,
        );
        assert_ne!(
            s.target,
            TargetVideoFormat::Skip,
            "VVC should convert in Apple compat mode"
        );
    }

    #[test]
    fn test_apple_compat_crf_precision_vp9() {
        use crate::detection_api::{ColorSpace, CompressionType, DetectedCodec};
        let det = crate::detection_api::Detection {
            file_path: "/t.webm".into(),
            format: "webm".into(),
            codec: DetectedCodec::VP9,
            codec_long: "VP9".into(),
            compression: CompressionType::Standard,
            width: Some(1920),
            height: Some(1080),
            frame_count: Some(1800),
            fps: Some(30.0),
            duration_secs: Some(60.0),
            bit_depth: Some(8),
            pix_fmt: "yuv420p".into(),
            file_size: 50_000_000,
            bitrate: Some(6_666_666),
            audio_codec: None,
            quality_score: 75,
            color_space: ColorSpace::BT709,
            video_bitrate: Some(6_000_000),
            profile: None,
            bits_per_pixel: 0.1,
            color_primaries: None,
            color_transfer: None,
            mastering_display: None,
            max_cll: None,
            dv_profile: None,
            dv_bl_signal_compatibility_id: None,
            subtitle_codec: None,
            max_b_frames: Some(0),
            encoder_params: None,
            audio_channels: None,
            precision: foundation::video_detection::VideoPrecisionMetadata::default(),
            tags: std::collections::HashMap::new(),
            pts_deltas: test_pts_deltas(),
            pkt_sizes: test_pkt_sizes(),
            ..Default::default()
        };
        let crf = calculate_matched_crf(&det, &SelectedCodec::Hevc)
            .unwrap_or_else(|e| panic!("error: {e:?}"));
        assert!(
            (0.0..=35.0).contains(&crf),
            "CRF {crf:.1} should be in [0, 35]"
        );
        assert!(
            (18.0..=28.0).contains(&crf),
            "CRF {crf:.1} should be ~18-28 for 6Mbps 1080p"
        );
    }

    #[test]
    fn test_apple_compat_crf_precision_av1_high_bitrate() {
        use crate::detection_api::{ColorSpace, CompressionType, DetectedCodec};
        let det = crate::detection_api::Detection {
            file_path: "/t.mp4".into(),
            format: "mp4".into(),
            codec: DetectedCodec::AV1,
            codec_long: "AV1".into(),
            compression: CompressionType::VisuallyLossless,
            width: Some(3840),
            height: Some(2160),
            frame_count: Some(3600),
            fps: Some(60.0),
            duration_secs: Some(60.0),
            bit_depth: Some(10),
            pix_fmt: "yuv420p10le".into(),
            file_size: 500_000_000,
            bitrate: Some(66_666_666),
            audio_codec: Some("opus".into()),
            quality_score: 95,
            color_space: ColorSpace::BT2020,
            video_bitrate: Some(60_000_000),
            profile: None,
            bits_per_pixel: foundation::constants::VIDEO_BITS_PER_PIXEL_HIGH,
            color_primaries: None,
            color_transfer: None,
            mastering_display: None,
            max_cll: None,
            dv_profile: None,
            dv_bl_signal_compatibility_id: None,
            subtitle_codec: None,
            max_b_frames: Some(0),
            encoder_params: None,
            audio_channels: None,
            precision: foundation::video_detection::VideoPrecisionMetadata::default(),
            tags: std::collections::HashMap::new(),
            pts_deltas: test_pts_deltas(),
            pkt_sizes: test_pkt_sizes(),
            ..Default::default()
        };
        let crf = calculate_matched_crf(&det, &SelectedCodec::Hevc)
            .unwrap_or_else(|e| panic!("error: {e:?}"));
        assert!(
            (0.0..=22.0).contains(&crf),
            "High bitrate AV1 should get CRF <= 22, got {crf:.1}"
        );
    }

    #[test]
    fn test_apple_compat_lossless_source() {
        use crate::detection_api::{ColorSpace, CompressionType, DetectedCodec};
        let det = crate::detection_api::Detection {
            file_path: "/t.mkv".into(),
            format: "mkv".into(),
            codec: DetectedCodec::FFV1,
            codec_long: "FFV1".into(),
            compression: CompressionType::Lossless,
            width: Some(1920),
            height: Some(1080),
            frame_count: Some(900),
            fps: Some(30.0),
            duration_secs: Some(30.0),
            bit_depth: Some(10),
            pix_fmt: "yuv444p10le".into(),
            file_size: 2_000_000_000,
            bitrate: Some(533_333_333),
            audio_codec: None,
            quality_score: 100,
            color_space: ColorSpace::BT709,
            video_bitrate: Some(533_333_333),
            profile: None,
            bits_per_pixel: 8.5,
            color_primaries: None,
            color_transfer: None,
            mastering_display: None,
            max_cll: None,
            dv_profile: None,
            dv_bl_signal_compatibility_id: None,
            subtitle_codec: None,
            max_b_frames: Some(0),
            encoder_params: None,
            audio_channels: None,
            precision: foundation::video_detection::VideoPrecisionMetadata::default(),
            tags: std::collections::HashMap::new(),
            pts_deltas: test_pts_deltas(),
            pkt_sizes: test_pkt_sizes(),
            ..Default::default()
        };
        let s = determine_strategy_with_apple_compat(
            &det,
            Path::new(&det.file_path),
            true,
            false,
            SelectedCodec::Hevc,
        );
        assert_eq!(
            s.target,
            TargetVideoFormat::HevcLosslessMkv,
            "Lossless source should use HEVC Lossless"
        );
        assert!(s.lossless);
    }

    #[test]
    fn test_apple_compat_visually_lossless() {
        use crate::detection_api::{ColorSpace, CompressionType, DetectedCodec};
        let det = crate::detection_api::Detection {
            file_path: "/t.mov".into(),
            format: "mov".into(),
            codec: DetectedCodec::ProRes,
            codec_long: "ProRes".into(),
            compression: CompressionType::VisuallyLossless,
            width: Some(1920),
            height: Some(1080),
            frame_count: Some(1800),
            fps: Some(30.0),
            duration_secs: Some(60.0),
            bit_depth: Some(10),
            pix_fmt: "yuv422p10le".into(),
            file_size: 1_000_000_000,
            bitrate: Some(133_333_333),
            audio_codec: Some("pcm_s24le".into()),
            quality_score: 98,
            color_space: ColorSpace::BT709,
            video_bitrate: Some(130_000_000),
            profile: None,
            bits_per_pixel: 2.1,
            color_primaries: None,
            color_transfer: None,
            mastering_display: None,
            max_cll: None,
            dv_profile: None,
            dv_bl_signal_compatibility_id: None,
            subtitle_codec: None,
            max_b_frames: Some(0),
            encoder_params: None,
            audio_channels: None,
            precision: foundation::video_detection::VideoPrecisionMetadata::default(),
            tags: std::collections::HashMap::new(),
            pts_deltas: test_pts_deltas(),
            pkt_sizes: test_pkt_sizes(),
            ..Default::default()
        };
        let s = determine_strategy_with_apple_compat(
            &det,
            Path::new(&det.file_path),
            true,
            false,
            SelectedCodec::Hevc,
        );
        assert_eq!(s.target, TargetVideoFormat::HevcMov);
        assert!(
            (s.crf - 18.0).abs() < 0.1,
            "Visually lossless should use CRF 18, got {:.1}",
            s.crf
        );
    }

    #[test]
    fn test_apple_compat_unknown_codec_parsing() {
        use crate::detection_api::{ColorSpace, CompressionType, DetectedCodec};
        let det = crate::detection_api::Detection {
            file_path: "/t.webm".into(),
            format: "webm".into(),
            codec: DetectedCodec::Unknown("vp9".into()),
            codec_long: "VP9".into(),
            compression: CompressionType::Standard,
            width: Some(1280),
            height: Some(720),
            frame_count: Some(900),
            fps: Some(30.0),
            duration_secs: Some(30.0),
            bit_depth: Some(8),
            pix_fmt: "yuv420p".into(),
            file_size: 10_000_000,
            bitrate: Some(2_666_666),
            audio_codec: None,
            quality_score: 70,
            color_space: ColorSpace::BT709,
            video_bitrate: Some(2_500_000),
            profile: None,
            bits_per_pixel: 0.09,
            color_primaries: None,
            color_transfer: None,
            mastering_display: None,
            max_cll: None,
            dv_profile: None,
            dv_bl_signal_compatibility_id: None,
            subtitle_codec: None,
            max_b_frames: Some(0),
            encoder_params: None,
            audio_channels: None,
            precision: foundation::video_detection::VideoPrecisionMetadata::default(),
            tags: std::collections::HashMap::new(),
            pts_deltas: test_pts_deltas(),
            pkt_sizes: test_pkt_sizes(),
            ..Default::default()
        };
        let normal = determine_strategy_with_apple_compat(
            &det,
            Path::new(&det.file_path),
            false,
            false,
            SelectedCodec::Hevc,
        );
        assert_eq!(
            normal.target,
            TargetVideoFormat::Skip,
            "Unknown(\"vp9\") skipped in normal mode"
        );
        let apple = determine_strategy_with_apple_compat(
            &det,
            Path::new(&det.file_path),
            true,
            false,
            SelectedCodec::Hevc,
        );
        assert_ne!(apple.target, TargetVideoFormat::Skip);
    }

    #[test]
    fn test_hdr10plus_injection_logic() {
        use crate::detection_api::{ColorSpace, Detection, VideoFlags, VideoHdrFlags};
        use std::path::PathBuf;

        // Mock a 10-bit HDR10+ result
        let detection = Detection {
            file_path: "test.mp4".to_string(),
            bit_depth: Some(10),
            color_space: ColorSpace::BT2020,
            color_primaries: Some("bt2020".to_string()),
            color_transfer: Some("smpte2084".to_string()),
            flags: VideoFlags {
                hdr: VideoHdrFlags {
                    is_hdr10_plus: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        };

        let mock_json_path = PathBuf::from("/tmp/hdr10plus.json");
        let hdr10plus = Hdr10PlusResult {
            json_path: mock_json_path,
            _temp_dir: tempfile::tempdir().unwrap_or_else(|e| panic!("error: {e:?}")),
        };
        let hdr_x265_params_opt = Some(build_hevc_x265_extra_params(
            &detection,
            hdr_pix_fmt(&detection),
            None,
            Some(&hdr10plus),
        ));

        // Verify the result
        let Some(final_params) = hdr_x265_params_opt else {
            panic!("missing params");
        };
        assert!(final_params.contains("hdr10=1"));
        assert!(final_params.contains("hdr-opt=1"));
        assert!(final_params.contains("repeat-headers=1"));
        assert!(final_params.contains("dhdr10-info=/tmp/hdr10plus.json"));

        log_detail!("HDR10+ x265-params injection verified: {final_params}");
    }

    #[test]
    fn hdr10plus_tool_missing_fails_closed_without_static_hdr10_fallback() {
        use crate::detection_api::{Detection, VideoFlags, VideoHdrFlags};

        let detection = Detection {
            file_path: "/tmp/hdr10plus-source.mp4".to_string(),
            flags: VideoFlags {
                hdr: VideoHdrFlags {
                    is_hdr10_plus: true,
                    ..Default::default()
                },
                ..Default::default()
            },
            ..Default::default()
        };

        let Err(err) = hdr10plus_tool_missing_decision(&detection) else {
            panic!("HDR10+ missing-tool path unexpectedly allowed static HDR10 fallback");
        };

        let message = err.to_string();
        assert!(message.contains("HDR10+ dynamic metadata"));
        assert!(message.contains("hdr10plus_tool unavailable"));
        assert!(message.contains("fail closed"));
    }

    #[test]
    fn concurrent_output_skip_has_empty_output_path() {
        let detection = Detection {
            file_path: "/tmp/input.mp4".to_string(),
            file_size: 42,
            ..Default::default()
        };
        let strategy = ConversionStrategy {
            target: TargetVideoFormat::HevcMov,
            reason: "test".to_string(),
            command: String::new(),
            preserve_audio: false,
            crf: 23.0,
            lossless: false,
        };

        let output = concurrent_output_skip_conversion_output(
            Path::new("/tmp/input.mp4"),
            &detection,
            strategy,
        );

        assert_eq!(output.output_path, "");
        assert_eq!(output.output_size, 0);
        assert_eq!(output.message, "Skipped: output was created concurrently");
    }

    #[test]
    fn test_build_hdr_ffmpeg_args_normalizes_bt2020_yuv_output() {
        use crate::detection_api::ColorSpace;

        let detection = Detection {
            color_space: ColorSpace::BT2020,
            color_primaries: Some("bt2020".to_string()),
            color_transfer: Some("smpte2084".to_string()),
            ..Default::default()
        };

        assert_eq!(
            build_hdr_ffmpeg_args(&detection),
            vec![
                "-colorspace",
                "bt2020nc",
                "-color_trc",
                "smpte2084",
                "-color_primaries",
                "bt2020"
            ]
        );
    }

    #[test]
    fn test_build_hdr_ffmpeg_args_skips_rgb_colorspace_for_yuv_output() {
        use crate::detection_api::ColorSpace;

        let detection = Detection {
            color_space: ColorSpace::Unknown("rgb".to_string()),
            color_primaries: Some("bt709".to_string()),
            color_transfer: Some("bt709".to_string()),
            ..Default::default()
        };

        assert_eq!(
            build_hdr_ffmpeg_args(&detection),
            vec!["-color_trc", "bt709", "-color_primaries", "bt709"]
        );
    }

    #[test]
    fn test_non_hdr_10_bit_does_not_inject_hdr_x265_params() {
        let detection = Detection {
            file_path: "sdr-10bit.mov".to_string(),
            bit_depth: Some(10),
            ..Default::default()
        };

        let hdr_x265_params =
            build_hevc_x265_extra_params(&detection, hdr_pix_fmt(&detection), None, None);

        assert!(requires_high_bit_depth_encode(&detection));
        assert_eq!(hdr_x265_params, "");
        assert_eq!(
            hdr_pix_fmt(&detection),
            foundation::constants::PIX_FMT_YUV420P10LE
        );
    }

    #[test]
    fn test_hlg_10_bit_preserves_precision_without_injecting_hdr_x265_params() {
        use crate::detection_api::ColorSpace;

        let detection = Detection {
            file_path: "hlg-10bit.mov".to_string(),
            bit_depth: Some(10),
            color_space: ColorSpace::BT2020,
            color_primaries: Some("bt2020".to_string()),
            color_transfer: Some(foundation::constants::HDR_TRANSFER_HLG.to_string()),
            ..Default::default()
        };

        let hdr_x265_params =
            build_hevc_x265_extra_params(&detection, hdr_pix_fmt(&detection), None, None);

        assert!(requires_high_bit_depth_encode(&detection));
        assert!(detection.is_hdr());
        assert_eq!(hdr_x265_params, "");
        assert_eq!(
            hdr_pix_fmt(&detection),
            foundation::constants::PIX_FMT_YUV420P10LE
        );
    }

    #[test]
    fn test_bt2020_sdr_10_bit_preserves_precision_without_injecting_hdr_x265_params() {
        use crate::detection_api::ColorSpace;

        let detection = Detection {
            file_path: "bt2020-sdr-10bit.mov".to_string(),
            bit_depth: Some(10),
            color_space: ColorSpace::BT2020,
            color_primaries: Some("bt2020".to_string()),
            color_transfer: Some("bt709".to_string()),
            ..Default::default()
        };

        let hdr_x265_params =
            build_hevc_x265_extra_params(&detection, hdr_pix_fmt(&detection), None, None);

        assert!(requires_high_bit_depth_encode(&detection));
        assert!(!detection.is_hdr());
        assert_eq!(hdr_x265_params, "");
        assert_eq!(
            hdr_pix_fmt(&detection),
            foundation::constants::PIX_FMT_YUV420P10LE
        );
    }

    #[test]
    fn test_hlg_static_metadata_does_not_inject_hdr10_x265_params() {
        use crate::detection_api::ColorSpace;

        let detection = Detection {
            file_path: "hlg-static-metadata.mov".to_string(),
            bit_depth: Some(10),
            color_space: ColorSpace::BT2020,
            color_primaries: Some("bt2020".to_string()),
            color_transfer: Some(foundation::constants::HDR_TRANSFER_HLG.to_string()),
            mastering_display: Some(
                "G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,1)".to_string(),
            ),
            max_cll: Some("1000,400".to_string()),
            ..Default::default()
        };

        let params = build_hevc_x265_extra_params(&detection, hdr_pix_fmt(&detection), None, None);

        assert_eq!(params, "");
    }

    #[test]
    fn short_silent_movie_uses_the_selected_video_codec() {
        use foundation::image_detection::DetectedFormat;
        let detection = Detection {
            codec: crate::detection_api::DetectedCodec::H264,
            compression: crate::detection_api::CompressionType::Standard,
            format: "mov,mp4,m4a,3gp,3g2,mj2".into(),
            width: Some(160),
            height: Some(96),
            frame_count: Some(4),
            duration_secs: Some(1.0),
            fps: Some(4.0),
            file_size: 8037,
            loop_count: Some(0),
            pkt_sizes: test_pkt_sizes(),
            pts_deltas: test_pts_deltas(),
            ..Detection::default()
        };
        for (apple, codec, expected) in [
            (true, SelectedCodec::Hevc, TargetVideoFormat::HevcMov),
            (false, SelectedCodec::Av1, TargetVideoFormat::Av1Mp4),
        ] {
            for format in [
                Some(DetectedFormat::MP4),
                Some(DetectedFormat::Unknown("mpegts".into())),
                None,
            ] {
                let plan = super::strategy_for_format(
                    &detection,
                    Path::new("synthetic.gif"),
                    apple,
                    false,
                    codec,
                    format.as_ref(),
                    FlatAnimation::Other,
                );
                assert_eq!(plan.target, expected, "{format:?}");
            }
        }
    }

    #[test]
    fn native_gif_detection_uses_input_bytes_without_loop_scoring() -> anyhow::Result<()> {
        let mut gif = Builder::new().suffix(".mp4").tempfile()?;
        gif.write_all(MINIMAL_TRANSPARENT_LOOP_GIF)?;
        let detection = Detection {
            file_path: "stale.mp4".into(),
            frame_count: Some(2),
            ..Detection::default()
        };
        for apple in [false, true] {
            let plan = determine_strategy_with_apple_compat(
                &detection,
                gif.path(),
                apple,
                false,
                SelectedCodec::Hevc,
            );
            assert_eq!(plan.target, TargetVideoFormat::Gif);
            assert!(plan.lossless);
        }
        Ok(())
    }

    #[test]
    fn apple_gif_conversion_needs_native_playback_evidence() {
        use foundation::image_detection::DetectedFormat;
        let mut detection = Detection {
            format: "webp".into(),
            codec: crate::detection_api::DetectedCodec::Unknown("webp".into()),
            compression: crate::detection_api::CompressionType::Standard,
            frame_count: Some(50),
            loop_count: Some(0),
            ..Detection::default()
        };
        let plan = |detection: &Detection, apple, playback| {
            strategy_for_format(
                detection,
                Path::new("sticker.webp"),
                apple,
                false,
                SelectedCodec::Hevc,
                Some(&DetectedFormat::WebP),
                playback,
            )
            .target
        };
        let infinite = FlatAnimation::Infinite {
            frames: 50,
            frame_ticks: 40,
            timescale: 1000,
        };
        for duration in [2.0, 600.0] {
            detection.duration_secs = Some(duration);
            assert_ne!(
                plan(&detection, true, FlatAnimation::Other),
                TargetVideoFormat::Gif
            );
            assert_eq!(plan(&detection, true, infinite), TargetVideoFormat::Gif);
            assert_ne!(plan(&detection, false, infinite), TargetVideoFormat::Gif);
            assert_eq!(
                plan(&detection, true, FlatAnimation::Retain("finite loop")),
                TargetVideoFormat::Skip
            );
        }
        detection.flags.streams.has_audio = true;
        assert_ne!(plan(&detection, true, infinite), TargetVideoFormat::Gif);
    }

    #[test]
    fn test_explore_quality_failure_reports_pure_media_reason() {
        let explore_result = foundation::ExploreResult {
            quality_passed: foundation::types::CheckResult::Failed(
                "Pure media not smaller than input".to_string(),
            ),
            size_target_met: foundation::types::CheckResult::Failed(
                "Pure media not smaller than input".into(),
            ),
            ssim: Some(0.99_f64),
            ssim_all: Some(0.99),
            ms_ssim_score: Some(0.99),
            ms_ssim_passed: foundation::types::CheckResult::Passed,
            actual_min_ssim: 0.95,
            input_pure_media_size: 1_000_000,
            output_pure_media_size: 1_100_000,
            ..Default::default()
        };
        let decision = ExploreGateRejectionDecision::inspect_and_log(
            Path::new("/tmp/test.mov"),
            &explore_result,
        );

        assert_eq!(
            decision.message,
            "Skipped: No qualifying candidate. Pure media not smaller than input. Original retained"
        );
        assert!(
            decision
                .reason
                .contains("Pure media not smaller than input")
        );
        assert!(!decision.failed);
        assert!(!decision.message.contains("total file"));
        let output = decision
            .into_output(
                Path::new("/tmp/test.mov"),
                &Detection {
                    file_size: 1_000_000,
                    ..Default::default()
                },
                &explore_result,
            )
            .expect("size gate output");
        assert_eq!(output.outcome(), foundation::conversion::Outcome::Skipped);
    }

    #[test]
    fn oversize_is_a_skip_only_when_all_quality_evidence_is_present() {
        use foundation::types::CheckResult;
        let mut result = foundation::ExploreResult {
            ultimate_mode: true,
            size_target_met: CheckResult::Failed("Size".into()),
            ultimate_quality_passed: CheckResult::Passed,
            input_pure_media_size: 100,
            output_pure_media_size: 120,
            vmaf_y_score: Some(99.0),
            vmaf_mean: Some(99.0),
            psnr_uv_score: Some((45.0, 46.0)),
            cambi_score: Some(0.0),
            cambi_source: Some(0.0),
            cambi_added: Some(0.0),
            ..Default::default()
        };
        let inspect = |r: &foundation::ExploreResult| {
            ExploreGateRejectionDecision::inspect_and_log(Path::new("synthetic.mov"), r)
        };
        assert!(!inspect(&result).failed);
        result.enhanced_verify_fail_reason = Some("Wrong duration".into());
        assert!(inspect(&result).failed);
        result.enhanced_verify_fail_reason = None;
        result.cambi_score = None;
        assert!(inspect(&result).failed);
    }

    #[test]
    fn incomplete_video_quality_proof_names_missing_metric() {
        let result = foundation::ExploreResult {
            ultimate_mode: true,
            quality_passed: foundation::types::CheckResult::Failed("3D quality gate failed".into()),
            vmaf_y_score: Some(98.0),
            psnr_uv_score: Some((44.0, 45.0)),
            ..Default::default()
        };
        let decision =
            ExploreGateRejectionDecision::inspect_and_log(Path::new("synthetic.mov"), &result);
        assert!(decision.failed);
        assert!(decision.message.contains("CAMBI=N/A"));
        assert!(decision.message.contains("Original retained"));
    }

    #[test]
    fn failed_perceptual_check_is_not_an_apple_size_fallback() {
        let result = foundation::ExploreResult {
            ssim: Some(0.99),
            actual_min_ssim: 0.95,
            ms_ssim_passed: foundation::types::CheckResult::Failed("Chroma mismatch".into()),
            ..Default::default()
        };
        let decision =
            ExploreGateRejectionDecision::inspect_and_log(Path::new("synthetic.mov"), &result);
        assert!(decision.failed);
        assert!(decision.message.contains("Chroma mismatch"));
    }

    #[test]
    fn incomplete_ssim_rejection_is_failed_not_skipped() {
        let explore_result = foundation::ExploreResult {
            quality_passed: foundation::types::CheckResult::Failed(
                "SSIM below threshold".to_string(),
            ),
            ssim: Some(0.80),
            actual_min_ssim: 0.95,
            ..Default::default()
        };
        let decision = ExploreGateRejectionDecision::inspect_and_log(
            Path::new("/tmp/test.mov"),
            &explore_result,
        );

        assert!(decision.failed);
        assert!(decision.message.starts_with("Failed:"));
        let output = decision
            .into_output(
                Path::new("/tmp/test.mov"),
                &Detection {
                    file_size: 1_000_000,
                    ..Default::default()
                },
                &explore_result,
            )
            .expect("quality failure output");
        assert_eq!(output.outcome(), foundation::conversion::Outcome::Failed);
    }

    #[test]
    fn measured_ssim_rejection_retains_without_reporting_a_crash() {
        let mut result = foundation::ExploreResult {
            input_pure_media_size: 100,
            output_pure_media_size: 95,
            size_target_met: foundation::types::CheckResult::Passed,
            ms_ssim_passed: foundation::types::CheckResult::Failed("low similarity".into()),
            ssim: Some(0.96),
            ssim_all: Some(0.93),
            ms_ssim_score: Some(0.93),
            actual_min_ssim: 0.95,
            ..Default::default()
        };
        let inspect = |r: &foundation::ExploreResult| {
            ExploreGateRejectionDecision::inspect_and_log(Path::new("synthetic.mov"), r)
        };
        let decision = inspect(&result);
        assert!(!decision.failed);
        assert!(decision.message.contains("No qualifying candidate"));
        result.used_fallback = true;
        assert!(inspect(&result).failed);
        result.used_fallback = false;
        result.ssim_all = None;
        assert!(inspect(&result).failed);
    }

    #[test]
    fn no_candidate_requires_retained_nonempty_source() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("synthetic.mov");
        assert!(record_no_candidate(&input, 5, false).is_err());
        std::fs::write(&input, b"")?;
        assert!(record_no_candidate(&input, 0, false).is_err());
        std::fs::write(&input, b"frame")?;
        assert!(record_no_candidate(&input, 6, true).is_err());
        record_no_candidate(&input, 5, true)?;
        assert_eq!(std::fs::read(&input)?, b"frame");
        Ok(())
    }

    #[test]
    fn copied_animation_skip_is_not_an_encoded_delivery() {
        let input = Path::new("synthetic.gif");
        let mut task =
            foundation::TaskResult::skipped_custom(input, 100, "quality", "quality_gate");
        task.output_path = Some("copy.gif".into());
        task.output_size = Some(100);
        let output = task_result_to_conversion_output(
            input,
            &Detection {
                file_size: 100,
                ..Default::default()
            },
            ConversionStrategy {
                target: TargetVideoFormat::HevcMov,
                reason: "animated conversion".into(),
                command: String::new(),
                preserve_audio: false,
                crf: 12.0,
                lossless: false,
            },
            task,
            0.0,
            0,
            None,
        )
        .expect("retained original");
        assert_eq!(output.outcome(), foundation::conversion::Outcome::Skipped);
        assert_eq!(output.strategy.target, TargetVideoFormat::Skip);
        assert_eq!(output.strategy.reason, "quality");
        assert_eq!(output.message, output.strategy.reason);
    }

    #[test]
    fn animated_task_failure_remains_failed_in_video_adapter() {
        let input = Path::new("/tmp/corrupt.gif");
        let output = task_result_to_conversion_output(
            input,
            &Detection {
                file_size: 100,
                ..Default::default()
            },
            ConversionStrategy {
                target: TargetVideoFormat::Skip,
                reason: "decode failure".to_string(),
                command: String::new(),
                preserve_audio: false,
                crf: 0.0,
                lossless: false,
            },
            foundation::TaskResult::failed(input, 100, "decode failed", "decode_failed"),
            0.0,
            0,
            None,
        )
        .expect("failed task output");

        assert_eq!(output.outcome(), foundation::conversion::Outcome::Failed);
        assert_eq!(output.message, "decode failed");
    }

    #[test]
    fn test_hdr_pix_fmt_uses_10_bit_when_hdr_metadata_exists_without_explicit_bit_depth() {
        let detection = crate::detection_api::Detection {
            file_path: "/test/hdr.mov".to_string(),
            color_transfer: Some("smpte2084".to_string()),
            bit_depth: None,
            ..Default::default()
        };

        assert_eq!(
            hdr_pix_fmt(&detection),
            foundation::constants::PIX_FMT_YUV420P10LE
        );
    }

    #[test]
    fn test_inferred_10_bit_preserves_pix_fmt_without_requesting_hdr_signaling() {
        let detection = crate::detection_api::Detection {
            file_path: "/test/inferred-10bit.mov".to_string(),
            bit_depth: Some(10),
            precision: crate::detection_api::VideoPrecisionMetadata {
                bit_depth_inferred_from_pix_fmt: true,
                ..Default::default()
            },
            ..Default::default()
        };

        assert!(requires_high_bit_depth_encode(&detection));
        assert_eq!(
            build_hevc_x265_extra_params(&detection, hdr_pix_fmt(&detection), None, None),
            ""
        );
        assert_eq!(
            hdr_pix_fmt(&detection),
            foundation::constants::PIX_FMT_YUV420P10LE
        );
    }

    #[test]
    fn vid_ignores_visually_static_gif_with_video_extension_before_processing() -> anyhow::Result<()>
    {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("repeated.mp4");
        let header = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff";
        let frame = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x44\x01\x00";
        let data = [header.as_slice(), frame, frame, b";"].concat();
        std::fs::write(&path, &data)?;
        let result = auto_convert_with_cache(&path, &ConversionConfig::default(), None)?;
        assert!(result.ignored);
        assert_eq!(result.output_path, "");
        assert_eq!(std::fs::read(&path)?, data);
        Ok(())
    }

    #[test]
    fn wide_vid_preserves_animated_gif_original() -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("animated.mp4");
        let header = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff";
        let frame = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x44\x01\x00";
        let other = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x4c\x01\x00";
        let data = [header.as_slice(), frame, other, b";"].concat();
        std::fs::write(&path, &data)?;
        let result = auto_convert_with_cache(&path, &ConversionConfig::default(), None)?;
        assert!(result.success && !result.ignored);
        assert_eq!(result.strategy.target, TargetVideoFormat::Skip);
        assert_eq!(std::fs::read(&path)?, data);

        // A separately staged original must reach the Photos receipt path.
        let output = directory.path().join("delivery");
        let config = ConversionConfig {
            output_dir: Some(output.clone()),
            base_dir: Some(directory.path().to_path_buf()),
            ..Default::default()
        };
        let delivered = auto_convert_with_cache(&path, &config, None)?;
        assert_eq!(delivered.strategy.target, TargetVideoFormat::Gif);
        assert_eq!(
            delivered.outcome(),
            foundation::conversion::Outcome::Converted
        );
        assert_eq!(
            delivered.strategy.reason,
            foundation::image::vid_delivery::advanced::ORIGINAL
        );
        assert_eq!(std::fs::read(output.join("animated.gif"))?, data);
        assert_eq!(std::fs::read(&path)?, data);
        std::fs::write(output.join("animated.gif"), b"unrelated")?;
        assert!(auto_convert_with_cache(&path, &config, None).is_err());
        assert_eq!(std::fs::read(&path)?, data);
        assert_eq!(std::fs::read(output.join("animated.gif"))?, b"unrelated");
        Ok(())
    }

    #[test]
    fn wide_vid_conflicting_movie_xmp_is_a_file_rejection() -> anyhow::Result<()> {
        use std::{fs, process::Command};
        if !foundation::ExiftoolBuilder::check_available()
            || !foundation::FfmpegBuilder::list_encoders()
                .is_ok_and(|list| list.split_whitespace().any(|name| name == "libx265"))
        {
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("clip.mov");
        let xmp = input.with_extension("xmp");
        let output = dir.path().join("out");
        let movie = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=160x120:r=10:d=0.5",
            ])
            .args(["-c:v", "libx265", "-preset", "ultrafast", "-tag:v", "hvc1"])
            .args(["-x265-params", "pools=none:frame-threads=1"])
            .arg(&input)
            .output()?;
        assert!(movie.status.success());
        let embedded = Command::new("exiftool")
            .args(["-overwrite_original", "-XMP-xmp:Rating=3"])
            .arg(&input)
            .output()?;
        assert!(embedded.status.success());
        let xml = b"<x:xmpmeta xmlns:x='adobe:ns:meta/'><rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'><rdf:Description rdf:about='' xmlns:xmp='http://ns.adobe.com/xap/1.0/' xmp:Rating='4'/></rdf:RDF></x:xmpmeta>";
        fs::write(&xmp, xml)?;
        let before = fs::read(&input)?;
        let config = ConversionConfig {
            output_dir: Some(output.clone()),
            base_dir: Some(dir.path().to_owned()),
            ..Default::default()
        };
        let error = auto_convert_with_cache(&input, &config, None).unwrap_err();
        assert!(error.is_recoverable(), "{error:?}");
        assert_eq!(fs::read(input)?, before);
        assert_eq!(fs::read(xmp)?, xml);
        assert!(!output.join("clip.mov").exists());
        Ok(())
    }

    #[test]
    fn wide_vid_requires_a_proven_lossless_target_for_cleanup() {
        use TargetVideoFormat::{Av1Mp4, Gif, HevcLosslessMkv, HevcMov};
        for (target, lossless, eligible) in [
            (Av1Mp4, false, false),
            (Gif, true, false),
            (HevcMov, true, false),
            (HevcLosslessMkv, false, false),
            (HevcLosslessMkv, true, true),
        ] {
            let strategy = ConversionStrategy {
                target,
                lossless,
                reason: String::new(),
                command: String::new(),
                preserve_audio: false,
                crf: 0.0,
            };
            assert_eq!(has_exact_video_route(&strategy), eligible);
        }
    }

    #[test]
    fn wide_vid_original_copy_preserves_plain_and_compound_xmp_after_extension_fix()
    -> anyhow::Result<()> {
        for compound in [false, true] {
            let directory = tempfile::tempdir()?;
            let source_dir = directory.path().join("input");
            let output_dir = directory.path().join("output");
            std::fs::create_dir(&source_dir)?;
            std::fs::create_dir(&output_dir)?;
            let source = source_dir.join("animated.mp4");
            let header = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff";
            let first = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x44\x01\x00";
            let second = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x4c\x01\x00";
            let bytes = [header.as_slice(), first, second, b";"].concat();
            std::fs::write(&source, &bytes)?;
            let xmp = source_dir.join(if compound {
                "animated.mp4.xmp"
            } else {
                "animated.xmp"
            });
            let metadata = b"<xmp>synthetic</xmp>";
            std::fs::write(&xmp, metadata)?;
            let aae = source_dir.join("animated.AAE");
            std::fs::write(&aae, b"synthetic adjustment")?;
            let config = ConversionConfig {
                output_dir: Some(output_dir.clone()),
                base_dir: Some(source_dir),
                ..Default::default()
            };
            let result = auto_convert_with_cache(&source, &config, None)?;
            let output = std::path::PathBuf::from(result.output_path);
            assert_eq!(output, output_dir.join("animated.gif"));
            assert_eq!(std::fs::read(&output)?, bytes);
            let expected = output_dir.join(if compound {
                "animated.gif.xmp"
            } else {
                "animated.xmp"
            });
            assert_eq!(
                foundation::metadata::find_xmp_sidecar(&output)?,
                Some(expected.clone())
            );
            assert_eq!(std::fs::read(expected)?, metadata);
            assert_eq!(
                foundation::metadata::find_aae_sidecar(&output)?,
                Some(output_dir.join("animated.AAE"))
            );
            assert_eq!(
                std::fs::read(output_dir.join("animated.AAE"))?,
                b"synthetic adjustment"
            );
            assert_eq!(std::fs::read(&source)?, bytes);
            assert_eq!(std::fs::read(xmp)?, metadata);
        }
        Ok(())
    }

    #[test]
    fn wide_vid_original_copy_refuses_ambiguous_companion_and_keeps_adjacent_input()
    -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let source = directory.path().join("animated.mp4");
        let header = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff";
        let first = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x44\x01\x00";
        let second = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x4c\x01\x00";
        let bytes = [header.as_slice(), first, second, b";"].concat();
        std::fs::write(&source, &bytes)?;
        std::fs::write(directory.path().join("animated.xmp"), b"synthetic")?;
        std::fs::write(directory.path().join("animated.jpg"), b"other source")?;
        let output_dir = directory.path().join("output");
        std::fs::create_dir(&output_dir)?;
        let config = ConversionConfig {
            output_dir: Some(output_dir.clone()),
            base_dir: Some(directory.path().to_path_buf()),
            ..Default::default()
        };
        assert!(auto_convert_with_cache(&source, &config, None).is_err());
        assert_eq!(std::fs::read(&source)?, bytes);
        assert_eq!(std::fs::read_dir(&output_dir)?.count(), 0);
        let adjacent = ConversionConfig {
            output_dir: Some(directory.path().to_path_buf()),
            ..Default::default()
        };
        let result = auto_convert_with_cache(&source, &adjacent, None)?;
        assert_eq!(std::path::Path::new(&result.output_path), source);
        assert_eq!(std::fs::read(&source)?, bytes);
        Ok(())
    }

    #[test]
    fn test_vid_ignores_unsupported_static_image_cleanly() {
        use tempfile::TempDir;

        let temp = TempDir::new().unwrap();
        let heic_path = temp.path().join("test.heic");

        // We need to write a valid minimal MP4 header disguised as HEIC so ffprobe doesn't crash
        // immediately with "Invalid data" but instead returns 0 frames and no duration.
        // Even simpler: create a 1-frame MP4 using ffmpeg, name it .heic
        // We write a pre-computed minimal 1-frame MP4 (generated by ffmpeg) disguised as HEIC
        // so ffprobe does not crash with "Invalid data" but instead returns 0 duration or ignores it safely.
        let minimal_mp4: &[u8] = &[
            0x00, 0x00, 0x00, 0x20, 0x66, 0x74, 0x79, 0x70, 0x69, 0x73, 0x6f, 0x6d, 0x00, 0x00,
            0x02, 0x00, 0x69, 0x73, 0x6f, 0x6d, 0x69, 0x73, 0x6f, 0x32, 0x61, 0x76, 0x63, 0x31,
            0x6d, 0x70, 0x34, 0x31, 0x00, 0x00, 0x00, 0x08, 0x66, 0x72, 0x65, 0x65, 0x00, 0x00,
            0x02, 0xcd, 0x6d, 0x64, 0x61, 0x74, 0x00, 0x00, 0x02, 0xae, 0x06, 0x05, 0xff, 0xff,
            0xaa, 0xdc, 0x45, 0xe9, 0xbd, 0xe6, 0xd9, 0x48, 0xb7, 0x96, 0x2c, 0xd8, 0x20, 0xd9,
            0x23, 0xee, 0xef, 0x78, 0x32, 0x36, 0x34, 0x20, 0x2d, 0x20, 0x63, 0x6f, 0x72, 0x65,
            0x20, 0x31, 0x36, 0x35, 0x20, 0x72, 0x33, 0x32, 0x32, 0x32, 0x20, 0x62, 0x33, 0x35,
            0x36, 0x30, 0x35, 0x61, 0x20, 0x2d, 0x20, 0x48, 0x2e, 0x32, 0x36, 0x34, 0x2f, 0x4d,
            0x50, 0x45, 0x47, 0x2d, 0x34, 0x20, 0x41, 0x56, 0x43, 0x20, 0x63, 0x6f, 0x64, 0x65,
            0x63, 0x20, 0x2d, 0x20, 0x43, 0x6f, 0x70, 0x79, 0x6c, 0x65, 0x66, 0x74, 0x20, 0x32,
            0x30, 0x30, 0x33, 0x2d, 0x32, 0x30, 0x32, 0x35, 0x20, 0x2d, 0x20, 0x68, 0x74, 0x74,
            0x70, 0x3a, 0x2f, 0x2f, 0x77, 0x77, 0x77, 0x2e, 0x76, 0x69, 0x64, 0x65, 0x6f, 0x6c,
            0x61, 0x6e, 0x2e, 0x6f, 0x72, 0x67, 0x2f, 0x78, 0x32, 0x36, 0x34, 0x2e, 0x68, 0x74,
            0x6d, 0x6c, 0x20, 0x2d, 0x20, 0x6f, 0x70, 0x74, 0x69, 0x6f, 0x6e, 0x73, 0x3a, 0x20,
            0x63, 0x61, 0x62, 0x61, 0x63, 0x3d, 0x31, 0x20, 0x72, 0x65, 0x66, 0x3d, 0x33, 0x20,
            0x64, 0x65, 0x62, 0x6c, 0x6f, 0x63, 0x6b, 0x3d, 0x31, 0x3a, 0x30, 0x3a, 0x30, 0x20,
            0x61, 0x6e, 0x61, 0x6c, 0x79, 0x73, 0x65, 0x3d, 0x30, 0x78, 0x33, 0x3a, 0x30, 0x78,
            0x31, 0x31, 0x33, 0x20, 0x6d, 0x65, 0x3d, 0x68, 0x65, 0x78, 0x20, 0x73, 0x75, 0x62,
            0x6d, 0x65, 0x3d, 0x37, 0x20, 0x70, 0x73, 0x79, 0x3d, 0x31, 0x20, 0x70, 0x73, 0x79,
            0x5f, 0x72, 0x64, 0x3d, 0x31, 0x2e, 0x30, 0x30, 0x3a, 0x30, 0x2e, 0x30, 0x30, 0x20,
            0x6d, 0x69, 0x78, 0x65, 0x64, 0x5f, 0x72, 0x65, 0x66, 0x3d, 0x31, 0x20, 0x6d, 0x65,
            0x5f, 0x72, 0x61, 0x6e, 0x67, 0x65, 0x3d, 0x31, 0x36, 0x20, 0x63, 0x68, 0x72, 0x6f,
            0x6d, 0x61, 0x5f, 0x6d, 0x65, 0x3d, 0x31, 0x20, 0x74, 0x72, 0x65, 0x6c, 0x6c, 0x69,
            0x73, 0x3d, 0x31, 0x20, 0x38, 0x78, 0x38, 0x64, 0x63, 0x74, 0x3d, 0x31, 0x20, 0x63,
            0x71, 0x6d, 0x3d, 0x30, 0x20, 0x64, 0x65, 0x61, 0x64, 0x7a, 0x6f, 0x6e, 0x65, 0x3d,
            0x32, 0x31, 0x2c, 0x31, 0x31, 0x20, 0x66, 0x61, 0x73, 0x74, 0x5f, 0x70, 0x73, 0x6b,
            0x69, 0x70, 0x3d, 0x31, 0x20, 0x63, 0x68, 0x72, 0x6f, 0x6d, 0x61, 0x5f, 0x71, 0x70,
            0x5f, 0x6f, 0x66, 0x66, 0x73, 0x65, 0x74, 0x3d, 0x2d, 0x32, 0x20, 0x74, 0x68, 0x72,
            0x65, 0x61, 0x64, 0x73, 0x3d, 0x31, 0x20, 0x6c, 0x6f, 0x6f, 0x6b, 0x61, 0x68, 0x65,
            0x61, 0x64, 0x5f, 0x74, 0x68, 0x72, 0x65, 0x61, 0x64, 0x73, 0x3d, 0x31, 0x20, 0x73,
            0x6c, 0x69, 0x63, 0x65, 0x64, 0x5f, 0x74, 0x68, 0x72, 0x65, 0x61, 0x64, 0x73, 0x3d,
            0x30, 0x20, 0x6e, 0x72, 0x3d, 0x30, 0x20, 0x64, 0x65, 0x63, 0x69, 0x6d, 0x61, 0x74,
            0x65, 0x3d, 0x31, 0x20, 0x69, 0x6e, 0x74, 0x65, 0x72, 0x6c, 0x61, 0x63, 0x65, 0x64,
            0x3d, 0x30, 0x20, 0x62, 0x6c, 0x75, 0x72, 0x61, 0x79, 0x5f, 0x63, 0x6f, 0x6d, 0x70,
            0x61, 0x74, 0x3d, 0x30, 0x20, 0x63, 0x6f, 0x6e, 0x73, 0x74, 0x72, 0x61, 0x69, 0x6e,
            0x65, 0x64, 0x5f, 0x69, 0x6e, 0x74, 0x72, 0x61, 0x3d, 0x30, 0x20, 0x62, 0x66, 0x72,
            0x61, 0x6d, 0x65, 0x73, 0x3d, 0x33, 0x20, 0x62, 0x5f, 0x70, 0x79, 0x72, 0x61, 0x6d,
            0x69, 0x64, 0x3d, 0x32, 0x20, 0x62, 0x5f, 0x61, 0x64, 0x61, 0x70, 0x74, 0x3d, 0x31,
            0x20, 0x62, 0x5f, 0x62, 0x69, 0x61, 0x73, 0x3d, 0x30, 0x20, 0x64, 0x69, 0x72, 0x65,
            0x63, 0x74, 0x3d, 0x31, 0x20, 0x77, 0x65, 0x69, 0x67, 0x68, 0x74, 0x62, 0x3d, 0x31,
            0x20, 0x6f, 0x70, 0x65, 0x6e, 0x5f, 0x67, 0x6f, 0x70, 0x3d, 0x30, 0x20, 0x77, 0x65,
            0x69, 0x67, 0x68, 0x74, 0x70, 0x3d, 0x32, 0x20, 0x6b, 0x65, 0x79, 0x69, 0x6e, 0x74,
            0x3d, 0x32, 0x35, 0x30, 0x20, 0x6b, 0x65, 0x79, 0x69, 0x6e, 0x74, 0x5f, 0x6d, 0x69,
            0x6e, 0x3d, 0x32, 0x35, 0x20, 0x73, 0x63, 0x65, 0x6e, 0x65, 0x63, 0x75, 0x74, 0x3d,
            0x34, 0x30, 0x20, 0x69, 0x6e, 0x74, 0x72, 0x61, 0x5f, 0x72, 0x65, 0x66, 0x72, 0x65,
            0x73, 0x68, 0x3d, 0x30, 0x20, 0x72, 0x63, 0x5f, 0x6c, 0x6f, 0x6f, 0x6b, 0x61, 0x68,
            0x65, 0x61, 0x64, 0x3d, 0x34, 0x30, 0x20, 0x72, 0x63, 0x3d, 0x63, 0x72, 0x66, 0x20,
            0x6d, 0x62, 0x74, 0x72, 0x65, 0x65, 0x3d, 0x31, 0x20, 0x63, 0x72, 0x66, 0x3d, 0x32,
            0x33, 0x2e, 0x30, 0x20, 0x71, 0x63, 0x6f, 0x6d, 0x70, 0x3d, 0x30, 0x2e, 0x36, 0x30,
            0x20, 0x71, 0x70, 0x6d, 0x69, 0x6e, 0x3d, 0x30, 0x20, 0x71, 0x70, 0x6d, 0x61, 0x78,
            0x3d, 0x36, 0x39, 0x20, 0x71, 0x70, 0x73, 0x74, 0x65, 0x70, 0x3d, 0x34, 0x20, 0x69,
            0x70, 0x5f, 0x72, 0x61, 0x74, 0x69, 0x6f, 0x3d, 0x31, 0x2e, 0x34, 0x30, 0x20, 0x61,
            0x71, 0x3d, 0x31, 0x3a, 0x31, 0x2e, 0x30, 0x30, 0x00, 0x80, 0x00, 0x00, 0x00, 0x0f,
            0x65, 0x88, 0x84, 0x00, 0x2b, 0xff, 0xfe, 0xf6, 0x73, 0x7c, 0x0a, 0x6b, 0x6d, 0xb1,
            0x81, 0x00, 0x00, 0x03, 0x17, 0x6d, 0x6f, 0x6f, 0x76, 0x00, 0x00, 0x00, 0x6c, 0x6d,
            0x76, 0x68, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x03, 0xe8, 0x00, 0x00, 0x00, 0x28, 0x00, 0x01, 0x00, 0x00, 0x01,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x02, 0x41, 0x74, 0x72, 0x61, 0x6b, 0x00,
            0x00, 0x00, 0x5c, 0x74, 0x6b, 0x68, 0x64, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x28, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00,
            0x02, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x24, 0x65, 0x64, 0x74,
            0x73, 0x00, 0x00, 0x00, 0x1c, 0x65, 0x6c, 0x73, 0x74, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x28, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00,
            0x00, 0x00, 0x00, 0x01, 0xb9, 0x6d, 0x64, 0x69, 0x61, 0x00, 0x00, 0x00, 0x20, 0x6d,
            0x64, 0x68, 0x64, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x32, 0x00, 0x00, 0x00, 0x02, 0x00, 0x55, 0xc4, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x2d, 0x68, 0x64, 0x6c, 0x72, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x76, 0x69, 0x64, 0x65, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x56, 0x69, 0x64, 0x65, 0x6f, 0x48, 0x61, 0x6e, 0x64, 0x6c, 0x65,
            0x72, 0x00, 0x00, 0x00, 0x01, 0x64, 0x6d, 0x69, 0x6e, 0x66, 0x00, 0x00, 0x00, 0x14,
            0x76, 0x6d, 0x68, 0x64, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x24, 0x64, 0x69, 0x6e, 0x66, 0x00, 0x00, 0x00, 0x1c,
            0x64, 0x72, 0x65, 0x66, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
            0x00, 0x0c, 0x75, 0x72, 0x6c, 0x20, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x01, 0x24,
            0x73, 0x74, 0x62, 0x6c, 0x00, 0x00, 0x00, 0xc0, 0x73, 0x74, 0x73, 0x64, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xb0, 0x61, 0x76, 0x63, 0x31,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x02,
            0x00, 0x48, 0x00, 0x00, 0x00, 0x48, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
            0x15, 0x4c, 0x61, 0x76, 0x63, 0x36, 0x32, 0x2e, 0x32, 0x38, 0x2e, 0x31, 0x30, 0x31,
            0x20, 0x6c, 0x69, 0x62, 0x78, 0x32, 0x36, 0x34, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0xff, 0xff, 0x00, 0x00, 0x00, 0x36, 0x61, 0x76,
            0x63, 0x43, 0x01, 0x64, 0x00, 0x0a, 0xff, 0xe1, 0x00, 0x19, 0x67, 0x64, 0x00, 0x0a,
            0xac, 0xd9, 0x5f, 0x88, 0x88, 0xc0, 0x44, 0x00, 0x00, 0x03, 0x00, 0x04, 0x00, 0x00,
            0x03, 0x00, 0xc8, 0x3c, 0x48, 0x96, 0x58, 0x01, 0x00, 0x06, 0x68, 0xeb, 0xe3, 0xcb,
            0x22, 0xc0, 0xfd, 0xf8, 0xf8, 0x00, 0x00, 0x00, 0x00, 0x10, 0x70, 0x61, 0x73, 0x70,
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x14, 0x62, 0x74,
            0x72, 0x74, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x29, 0xe8, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x18, 0x73, 0x74, 0x74, 0x73, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x1c,
            0x73, 0x74, 0x73, 0x63, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00,
            0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x14,
            0x73, 0x74, 0x73, 0x7a, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0xc5, 0x00, 0x00,
            0x00, 0x01, 0x00, 0x00, 0x00, 0x14, 0x73, 0x74, 0x63, 0x6f, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x30, 0x00, 0x00, 0x00, 0x62, 0x75, 0x64,
            0x74, 0x61, 0x00, 0x00, 0x00, 0x5a, 0x6d, 0x65, 0x74, 0x61, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x21, 0x68, 0x64, 0x6c, 0x72, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x6d, 0x64, 0x69, 0x72, 0x61, 0x70, 0x70, 0x6c, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x2d, 0x69, 0x6c, 0x73, 0x74, 0x00,
            0x00, 0x00, 0x25, 0xa9, 0x74, 0x6f, 0x6f, 0x00, 0x00, 0x00, 0x1d, 0x64, 0x61, 0x74,
            0x61, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x4c, 0x61, 0x76, 0x66, 0x36,
            0x32, 0x2e, 0x31, 0x32, 0x2e, 0x31, 0x30, 0x31,
        ];
        std::fs::write(&heic_path, minimal_mp4).expect("failed to write dummy MP4");

        let config = ConversionConfig {
            codec: SelectedCodec::Hevc,
            ..Default::default()
        };

        // Call the main conversion function without a cache connection
        let result =
            crate::conversion_api::auto_convert_with_cache(&heic_path, &config, None).unwrap();

        // It MUST return Ignored without copying or attempting a video encode.
        assert!(result.ignored, "Should be cleanly ignored by vid module");
        assert_eq!(result.strategy.target, TargetVideoFormat::Ignored);
        assert!(
            result
                .message
                .contains("vid ignores potentially non-animated media")
                || result.message.contains("vid ignores static media")
        );
    }

    #[test]
    fn cache_exact_hint_uses_pipeline_acceptable_not_quality_or_size_or() {
        use foundation::ExploreResult;
        use foundation::types::CheckResult;

        let size_only_ok = ExploreResult {
            size_target_met: CheckResult::Passed,
            quality_passed: CheckResult::Failed("below SSIM floor".into()),
            size_change_pct: -8.0,
            confidence: Some(1.0),
            ..Default::default()
        };
        assert!(
            !success_status_for_cache(TargetVideoFormat::HevcMp4, Some(&size_only_ok), true, false,),
            "match_quality mode must not treat size-only pass as exact cache hit"
        );
        assert!(success_status_for_cache(
            TargetVideoFormat::HevcMp4,
            Some(&size_only_ok),
            false,
            true,
        ));

        let both_failed = ExploreResult {
            quality_passed: CheckResult::Failed("quality".into()),
            size_target_met: CheckResult::Failed("size".into()),
            confidence: Some(1.0),
            ..Default::default()
        };
        assert!(!success_status_for_cache(
            TargetVideoFormat::HevcMp4,
            Some(&both_failed),
            true,
            true,
        ));
    }
}
