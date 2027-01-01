//! GPU coarse search and CPU fine-tuning for CRF exploration
//!
//! HEVC/AV1 ultimate mode: Search with an efficient preset, then render the
//! final output once with the requested delivery preset.
//!
//! For HEVC ultimate `slower`, the pipeline now uses:
//! - search/exploration: `slow`
//! - final render after CRF settles: `slower`
//!
//! ## Unified Selection Philosophy
//!
//! Final output selection follows the same priorities as the rest of the
//! explorers:
//!
//! 1. **Evidence Gate**: the candidate must belong to the final encoder domain
//! 2. **Size Gate**: output must satisfy the active shared size policy
//! 3. **Quality Gates**: standard → `ms_ssim_passed` / SSIM fusion; ultimate →
//!    `ultimate_quality_passed` (VMAF/CAMBI/PSNR-UV)
//! 4. **Finalists**: prefer measured dominance, then smaller payload on
//!    equal scores. Keep the CRF preference when measurements conflict.
//!
//! Search-preset or sampled-timeline CRF values are locator hints.  A changed
//! preset/timeline establishes fresh anchors and a bracket in the final domain.

use crate::builder_base::ToolBuilder;
use crate::candidate_trace::{self as trace, Scores, Trial};
use anyhow::{Context, Result};
use std::fs;
use std::io::{BufRead, BufReader, Write as _};
use std::path::Path;
use std::process::Stdio;

use super::calibration;
use super::dynamic_mapping;
use super::precheck;
use super::{
    ABSOLUTE_MIN_CRF, CheckResult, CrfCache, ExploreResult, NORMAL_MAX_WALL_HITS, VideoEncoder,
    bail, calculate_adaptive_max_walls, calculate_max_iterations_for_duration,
    calculate_ms_ssim_yuv, calculate_smart_thresholds, calculate_ssim_all, calculate_ssim_enhanced,
    calculate_zero_gains_for_duration_and_range,
};
use crate::constants::{
    ANIMATED_IMAGE_EXPLORATION_SAMPLING_MIN_DURATION_SECS,
    ANIMATED_IMAGE_EXPLORATION_SEGMENT_FRACTION,
    ANIMATED_IMAGE_EXPLORATION_SEGMENT_FRACTION_ULTIMATE, HEAVY_VIDEO_THRESHOLD_SECS,
    LONG_VIDEO_THRESHOLD_SECS, VERY_LONG_VIDEO_THRESHOLD_SECS, VMAF_SKIP_THRESHOLD_SECS,
};
use crate::exploration_policy::{
    DomainCoordinate, ProbeOutcome, SizePolicy, TimelineDomain, VideoCodecDomain,
};
use crate::types::EncoderPreset;

mod sample;
pub use sample::{SampleCheck, check_video_sample};

const MAX_CONSECUTIVE_COMPRESSIONS: u32 = crate::constants::GPU_COARSE_MAX_CONSECUTIVE_COMPRESSIONS;
const MAX_CONSECUTIVE_FAILURES: u32 = crate::constants::GPU_COARSE_MAX_CONSECUTIVE_FAILURES;
const PHASE4_ULTIMATE_MAX_FINE_FAILURES: u32 = crate::constants::PHASE4_ULTIMATE_MAX_FINE_FAILURES;
const PHASE4_MAX_BACKTRACK_RETRIES: u32 = crate::constants::PHASE4_MAX_BACKTRACK_RETRIES;
const PHASE4_MAX_ATTEMPTS: u32 = crate::constants::PHASE4_MAX_ATTEMPTS;
/// Maximum number of consecutive failed final-domain probes before retaining
/// the last verified candidate.
const PHASE5_MAX_CONSECUTIVE_FAILURES: u32 = crate::constants::PHASE5_MAX_CONSECUTIVE_FAILURES;
/// Bound the walk to find anchors. A bracket has its own finite encoder grid.
const PHASE5_MAX_TOTAL_ATTEMPTS: u32 = crate::constants::PHASE5_MAX_TOTAL_ATTEMPTS;
const UPWARD_SIZE_STAGNATION_THRESHOLD: u32 =
    crate::constants::GPU_COARSE_UPWARD_SIZE_STAGNATION_THRESHOLD;
const UPWARD_DIRECTION_SWITCH_LIMIT: u32 =
    crate::constants::GPU_COARSE_UPWARD_DIRECTION_SWITCH_LIMIT;

mod crf_ui {
    /// Plain-aware glyphs for CRF probe / phase log lines (M58 — routed via
    /// delivery gate).
    #[inline]
    #[must_use]
    pub(super) fn pass_prefix() -> String {
        crate::media_conversion_gate::ui_icon_pick("✓", "[+]")
    }

    #[inline]
    #[must_use]
    pub(super) fn fail_prefix() -> String {
        crate::media_conversion_gate::ui_icon_pick("✗", "[x]")
    }

    #[inline]
    #[must_use]
    pub(super) fn pass_tag() -> String {
        use crate::modern_ui::symbols::{self, plain};
        crate::media_conversion_gate::ui_icon_pick(symbols::SUCCESS, plain::SUCCESS)
    }

    #[inline]
    #[must_use]
    pub(super) fn fail_tag() -> String {
        use crate::modern_ui::symbols::{self, plain};
        crate::media_conversion_gate::ui_icon_pick(symbols::ERROR, plain::ERROR)
    }
}

#[inline]
#[must_use]
fn crf_pass_prefix() -> String {
    crf_ui::pass_prefix()
}

#[inline]
#[must_use]
fn crf_fail_prefix() -> String {
    crf_ui::fail_prefix()
}

#[inline]
#[must_use]
fn crf_pass_tag() -> String {
    crf_ui::pass_tag()
}

#[inline]
#[must_use]
fn crf_fail_tag() -> String {
    crf_ui::fail_tag()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UpwardSearchCadence {
    Adaptive,
    Jogging,
    Paused,
    Normal,
}

#[derive(Debug, Clone)]
struct UpwardSearchFeedback {
    size_stagnation_count: u32,
    upward_iteration_count: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct UltimateQualityBaselines {
    source_cambi: Option<f64>,
}

#[derive(Debug, Clone, Copy, Default)]
struct UltimateQualityMetrics {
    vmaf_y: Option<f64>,
    psnr_uv: Option<(f64, f64)>,
    cambi: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
struct UltimateQualityEvaluation {
    vmaf_floor: Option<f64>,
    psnr_uv_floor: Option<(f64, f64)>,
    cambi_ceiling: Option<f64>,
    vmaf_ok: bool,
    chroma_ok: bool,
    cambi_ok: bool,
}

impl UltimateQualityEvaluation {
    const fn all_passed(self) -> bool {
        self.vmaf_ok && self.chroma_ok && self.cambi_ok
    }

    fn trace_reason(self, metrics: UltimateQualityMetrics, contour: bool) -> &'static str {
        if !metrics.vmaf_y.is_some_and(f64::is_finite)
            || !metrics
                .psnr_uv
                .is_some_and(|(u, v)| u.is_finite() && v.is_finite())
            || !metrics.cambi.is_some_and(f64::is_finite)
            || self.cambi_ceiling.is_none()
        {
            "metrics_missing"
        } else if !self.vmaf_ok {
            "vmaf_low"
        } else if !self.chroma_ok {
            "chroma_low"
        } else if contour {
            "contour"
        } else if !self.cambi_ok {
            "banding"
        } else {
            "superseded"
        }
    }
}

fn should_probe_crf_zero_from_phase4(best_crf: f32) -> bool {
    best_crf > 0.0 && best_crf <= crate::constants::EXPLORATION_PHASE4_MAX_DISTANCE
}

#[cfg(test)]
fn evaluate_ultimate_quality_gate(
    metrics: UltimateQualityMetrics,
    baselines: UltimateQualityBaselines,
) -> UltimateQualityEvaluation {
    evaluate_ultimate_quality_gate_with_limits(
        metrics,
        baselines,
        super::VideoQualityLimits::DEFAULT,
        false,
    )
}

fn evaluate_ultimate_quality_gate_with_limits(
    metrics: UltimateQualityMetrics,
    baselines: UltimateQualityBaselines,
    limits: super::VideoQualityLimits,
    exact: bool,
) -> UltimateQualityEvaluation {
    let vmaf_floor = Some(limits.vmaf);
    let psnr_uv_floor = Some((limits.psnr, limits.psnr));
    let cambi_ceiling = baselines
        .source_cambi
        .filter(|s| super::precision::is_valid_cambi(*s))
        .map(|s| limits.ceiling(s, exact));

    let vmaf_ok = match (metrics.vmaf_y, vmaf_floor) {
        (Some(v), Some(floor)) => v >= floor,
        _ => false,
    };
    let cambi_ok = match (metrics.cambi, cambi_ceiling) {
        (Some(c), Some(ceiling)) => super::precision::is_valid_cambi(c) && c <= ceiling,
        _ => false,
    };
    let chroma_ok = match (metrics.psnr_uv, psnr_uv_floor) {
        (Some((u, v)), Some((floor_u, floor_v))) => u >= floor_u && v >= floor_v,
        _ => false,
    };

    UltimateQualityEvaluation {
        vmaf_floor,
        psnr_uv_floor,
        cambi_ceiling,
        vmaf_ok,
        chroma_ok,
        cambi_ok,
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct NormalQualityBaseline {
    /// Search-phase SSIM from GPU/CPU exploration (pre-processing reference).
    explore_ssim: Option<f64>,
    /// Caller-configured minimum SSIM floor (from `actual_min_ssim`).
    min_ssim_config: f64,
}

#[derive(Debug, Clone, Copy, Default)]
struct NormalQualityMeasurement {
    /// Weighted average of Y/U/V MS-SSIM channels.
    ms_ssim_avg: Option<f64>,
    /// SSIM-All composite (includes chroma).
    ssim_all: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
struct NormalQualityEvaluation {
    /// Weighted fusion of available measurements; `None` when both are missing.
    fusion_score: Option<f64>,
    /// The pass threshold: baseline-relative drop tolerance, bounded by config
    /// and sanity floors.
    fusion_floor: f64,
    passed: bool,
}

/// Construct a [`NormalQualityEvaluation`] from pre- and post-processing data.
///
/// The pass threshold is derived from the search-phase SSIM baseline so the
/// gate is "tailor-made" per file rather than relying solely on a global
/// absolute floor. When no baseline is available the config floor (or sanity
/// floor) is used instead.
fn build_normal_quality_evaluation(
    baseline: NormalQualityBaseline,
    measurement: NormalQualityMeasurement,
) -> NormalQualityEvaluation {
    let fusion_score = match (measurement.ms_ssim_avg, measurement.ssim_all) {
        (Some(ms), Some(ss)) => Some(
            crate::constants::EXPLORATION_MS_SSIM_WEIGHT
                .mul_add(ms, crate::constants::EXPLORATION_SSIM_ALL_WEIGHT * ss),
        ),
        (Some(ms), None) => Some(ms),
        (None, Some(ss)) => Some(ss),
        (None, None) => None,
    };

    // Use the explore-phase SSIM as the reference: allow a fixed drop below it,
    // but never go below the config floor or the hard sanity floor.
    let fusion_floor = crate::media_conversion_gate::explore_fusion_ssim_floor(
        baseline.explore_ssim,
        baseline.min_ssim_config,
    );

    let passed = fusion_score.is_some_and(|s| s >= fusion_floor);

    NormalQualityEvaluation {
        fusion_score,
        fusion_floor,
        passed,
    }
}

#[derive(Debug, Clone)]
enum AudioTranscodeStrategy {
    Copy,
    Alac,
    AacHigh,
    AacMedium,
}

/// Build the container-level colour `FFmpeg` arguments from an `FFprobeResult`.
/// This only emits the CICP triple for YUV output encodes; HDR10-family
/// metadata is injected separately through encoder-specific params.
fn build_color_args_from_probe(probe: &crate::ffprobe::FFprobeResult) -> Vec<String> {
    crate::build_yuv_output_ffmpeg_color_args(
        probe.color_space.as_deref(),
        probe.color_transfer.as_deref(),
        probe.color_primaries.as_deref(),
    )
}

/// Return the correct pixel format for encoding: yuv420p10le when HDR metadata
/// or high-bit-depth source precision should be preserved, otherwise yuv420p.
fn pick_pix_fmt(probe: &crate::ffprobe::FFprobeResult) -> &'static str {
    crate::hevc_yuv420_output_pix_fmt(probe)
}

/// Percentage change from input stream size (returns `NaN` when input size is
/// unknown/zero).
#[inline]
fn stream_size_change_pct(output_size: u64, input_size: u64) -> f64 {
    super::calc_change_pct_for_input_size(input_size, output_size)
}

#[derive(Debug, Clone, Default)]
pub struct GpuSearchFlags {
    pub features: GpuSearchFeatures,
    pub validation: GpuSearchValidation,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GpuSearchFeatures {
    pub ultimate_mode: bool,
    pub apple_compat: bool,
    pub archive_mode: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GpuSearchValidation {
    pub force_ms_ssim_long: bool,
    pub allow_size_tolerance: bool,
}

/// Arguments for GPU-accelerated CRF exploration.
#[derive(Debug, Clone)]
pub struct GpuSearchArgs<'a> {
    /// Encoder input and pixel comparison reference, possibly a decoded animation.
    pub input: &'a Path,
    /// Original media, used for size thresholds and measured again at settlement.
    pub payload_source: &'a Path,
    pub source: crate::StrictPureMediaMeasurement,
    pub output: &'a Path,
    pub encoder: VideoEncoder,
    pub vf_args: Vec<String>,
    pub initial_crf: f32,
    pub max_crf: f32,
    pub min_ssim: f64,
    pub flags: GpuSearchFlags,
    pub max_threads: usize,
    pub hdr_x265_params: Option<String>,
    pub preset: EncoderPreset,
    pub final_output_preset: EncoderPreset,
}

/// A request for a GPU-backed video quality exploration.
#[derive(Debug, Clone)]
pub struct GpuSearchRequest {
    /// Original media. Only this file sets the size budget.
    pub input: std::path::PathBuf,
    pub source: crate::StrictPureMediaMeasurement,
    /// Optional decoded or extracted stream used for encoding and visual metrics.
    pub prepared_input: Option<std::path::PathBuf>,
    pub output: std::path::PathBuf,
    pub vf_args: Vec<String>,
    pub baseline_crf: f32,
    pub warm_start_crf: Option<f32>,
    pub flags: GpuSearchFlags,
    pub min_ssim: f64,
    pub max_threads: usize,
    pub hdr_x265_params: Option<String>,
    pub preset: EncoderPreset,
}

/// Only rejected measurements and the parameters actually attempted cross the worker boundary.
#[derive(Debug, serde::Serialize)]
pub struct RehearsalComparison {
    reason: &'static str,
    first: f32,
    second: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    extra: Option<RehearsalTarget>,
}

#[derive(Debug, serde::Serialize)]
struct RehearsalTarget {
    reason: &'static str,
    crf: f32,
}

#[derive(Debug, Clone, Copy)]
pub enum TrialStage {
    Encode,
    Verify,
}

impl std::fmt::Display for TrialStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Encode => "Trial encode failed",
            Self::Verify => "Trial verification failed",
        })
    }
}

impl GpuSearchRequest {
    /// Check up to three full-timeline trials. None can authorize production delivery.
    ///
    /// # Errors
    /// Returns an error on incomplete input, encoding or verification.
    pub fn rehearse(
        &self,
        encoder: VideoEncoder,
        first_rejection: &mut Option<RehearsalComparison>,
    ) -> Result<ExploreResult> {
        *first_rejection = None;
        let (max_crf, min_ssim) = self.thresholds(encoder)?;
        ExploreSession::new(GpuSearchArgs {
            input: self.prepared_input.as_deref().unwrap_or(&self.input),
            payload_source: &self.input,
            source: self.source,
            output: &self.output,
            encoder,
            vf_args: self.vf_args.clone(),
            initial_crf: self.baseline_crf.clamp(ABSOLUTE_MIN_CRF, max_crf),
            max_crf,
            min_ssim,
            flags: self.flags.clone(),
            max_threads: self.max_threads,
            hdr_x265_params: self.hdr_x265_params.clone(),
            preset: EncoderPreset::Medium,
            final_output_preset: EncoderPreset::Medium,
        })?
        .run(Some(first_rejection))
    }

    fn thresholds(&self, encoder: VideoEncoder) -> Result<(f32, f64)> {
        let (max_crf, adaptive) = calculate_smart_thresholds(self.baseline_crf, encoder);
        if self.flags.features.ultimate_mode {
            return Ok((max_crf, adaptive));
        }
        anyhow::ensure!(
            (0.0..=1.0).contains(&self.min_ssim),
            "Invalid minimum SSIM: {}",
            self.min_ssim
        );
        Ok((max_crf, adaptive.max(self.min_ssim)))
    }
}

#[derive(Debug, Clone, Default)]
struct FineTuneFlags {
    pub features: FineTuneFeatures,
    pub gpu_executed: bool,
}

#[derive(Debug, Clone, Default)]
struct FineTuneFeatures {
    pub ultimate_mode: bool,
    pub apple_compat: bool,
    pub is_gif_magic: bool,
}

/// Arguments for CPU fine-tuning phase.
struct FineTuneArgs<'a> {
    input: &'a Path,
    input_size: u64,
    input_pure_media_size: u64,
    output: &'a Path,
    encoder: VideoEncoder,
    vf_args: Vec<String>,
    gpu_boundary_crf: f32,
    min_crf: f32,
    max_crf: f32,
    min_ssim: f64,
    flags: FineTuneFlags,
    archive_mode: bool,
    max_threads: usize,
    duration: f32,
    probe_info: Option<&'a crate::ffprobe::FFprobeResult>,
    hdr_x265_params: Option<String>,
    preset: EncoderPreset,
    final_output_preset: EncoderPreset,
}

/// Mutable tracking state during search.
///
/// Maintains best-found quality metrics across search phases.
///
/// **Invariants**:
/// - `best_vmaf`: Updated when a new lower CRF improves the search-time VMAF
///   reference
/// - `best_psnr_uv`: Updated when a new lower CRF improves the search-time
///   chroma reference
/// - Both fields are monotonically non-decreasing (once set to a value, never
///   set to worse)
/// - Used only during ultimate mode for baseline-aware gating decisions; not in
///   normal mode
#[derive(Debug, Default, Clone)]
struct TrackingState {
    pub best_vmaf: Option<f64>,
    pub best_psnr_uv: Option<(f64, f64)>,
}

fn similarity_summary(score: f64, predicted: bool) -> String {
    let kind = if predicted {
        "predicted SSIM"
    } else {
        "measured SSIM-based score"
    };
    format!("   Quality: {kind}={score} (similarity only, pixel equality unverified)")
}

/// Format the `QualityCheck` log line from result; used for logging and unit
/// tests (regression: enhanced failure shows reason, not "pure media not
/// smaller").
///
/// Diagnostic only — exploration accept/reject uses
/// [`ExploreResult::pipeline_acceptable`](crate::ExploreResult::pipeline_acceptable),
/// not this formatter.
pub(crate) fn format_quality_check_line(result: &ExploreResult) -> String {
    if result.uses_ultimate_quality_contract() {
        if result.ultimate_quality_passed.is_failed() {
            return crate::media_conversion_gate::explore_quality_check_failed_line(
                result.ultimate_quality_passed.failure_reason(),
                "3D quality gate",
                "ultimate_quality_check",
            );
        }
        if result.ultimate_quality_passed.is_passed() && result.quality_passed.is_passed() {
            return "   QualityCheck: PASSED (3D gate + pure media size target met)".to_string();
        }
        if result.quality_passed.is_failed() {
            return crate::media_conversion_gate::explore_quality_check_failed_line(
                result.quality_passed.failure_reason(),
                "3D gate pending or size target",
                "ultimate_quality_size_check",
            );
        }
        return "   QualityCheck: N/A (3D gate pending Phase 3 verification)".to_string();
    }
    if result.ms_ssim_passed.is_failed() {
        return crate::media_conversion_gate::explore_quality_check_failed_line(
            result.ms_ssim_passed.failure_reason(),
            "quality metrics below target",
            "ms_ssim_quality_check",
        );
    }
    if result.quality_passed.is_passed() {
        return "   QualityCheck: PASSED (quality + pure media size target met)".to_string();
    }
    if result.size_target_met.is_passed() && result.quality_passed.is_skipped() {
        return "   QualityCheck: PASSED (size target met; quality gate not required)".to_string();
    }
    if result.quality_passed.is_failed() {
        return match result.quality_passed.failure_reason() {
            Some(reason) => format!("   QualityCheck: FAILED ({reason})"),
            None => match result.enhanced_verify_fail_reason.as_deref() {
                Some(reason) => format!(
                    "   QualityCheck: FAILED (quality met but enhanced verification failed: \
                     {reason})"
                ),
                None => crate::media_conversion_gate::explore_quality_check_failed_line(
                    None,
                    "quality met but pure media not smaller",
                    "quality_passed_enhanced",
                ),
            },
        };
    }
    if result.quality_passed.is_skipped() {
        return "   QualityCheck: N/A (quality not verified)".to_string();
    }
    "   QualityCheck: FAILED (quality not verified)".to_string()
}

#[derive(Clone, Copy)]
struct CpuSearchPlan {
    min_crf: f32,
    max_crf: f32,
    center_crf: f32,
    gpu_executed: bool,
}

#[derive(Clone, Copy)]
struct CpuCalibration {
    start_crf: f32,
}

struct ExploreSession<'a> {
    input: &'a Path,
    payload_source: &'a Path,
    encoder_input_size: u64,
    output: &'a Path,
    encoder: VideoEncoder,
    vf_args: Vec<String>,
    initial_crf: f32,
    max_crf: f32,
    min_ssim: f64,
    flags: GpuSearchFlags,
    max_threads: usize,
    hdr_x265_params: Option<String>,
    preset: EncoderPreset,
    final_output_preset: EncoderPreset,
    input_size: u64,
    input_pure_media_size: u64,
    gpu: crate::gpu_accel::GpuAccel,
    encoder_name: &'static str,
    has_gpu_encoder: bool,
    probe_result: Option<crate::ffprobe::FFprobeResult>,
    duration: f32,
    is_gif_magic: bool,
}

impl<'a> ExploreSession<'a> {
    fn new(args: GpuSearchArgs<'a>) -> Result<Self> {
        let GpuSearchArgs {
            input,
            payload_source,
            source,
            output,
            encoder,
            vf_args,
            initial_crf,
            max_crf,
            min_ssim,
            flags,
            max_threads,
            hdr_x265_params,
            preset,
            final_output_preset,
        } = args;

        let _ = precheck::run(input)?;
        anyhow::ensure!(
            source.video_packet_bytes > 0
                && fs::metadata(payload_source)?.len() == source.total_file_size,
            "Source changed before exploration"
        );
        let encoder_input_size = if input == payload_source {
            source.total_file_size
        } else {
            fs::metadata(input)?.len()
        };
        let gpu = crate::gpu_accel::GpuAccel::for_coarse_search();
        let encoder_name = match encoder {
            VideoEncoder::Hevc => "hevc",
            VideoEncoder::Av1 => "av1",
            VideoEncoder::H264 => "h264",
        };
        let has_gpu_encoder = match encoder {
            VideoEncoder::Hevc => gpu.get_hevc_encoder().is_some(),
            VideoEncoder::Av1 => gpu.get_av1_encoder().is_some(),
            VideoEncoder::H264 => gpu.get_h264_encoder().is_some(),
        };
        if crate::progress_mode::is_verbose_mode() {
            gpu.print_detection_info();
        }

        let probe_result = match crate::ffprobe::probe_stream_properties(input) {
            Ok(probe) => Some(probe),
            Err(err) => {
                crate::media_conversion_gate::explore_gpu_coarse_audit(
                    "explore_gpu_ffprobe",
                    input,
                    format!(
                        "ffprobe precheck failed for {path}: {err}",
                        path = input.display()
                    ),
                );
                None
            }
        };
        let duration = crate::media_conversion_gate::explore_gpu_sample_duration_optional(
            probe_result.as_ref().and_then(|probe| probe.duration),
            "gpu_coarse_search session",
        )
        .ok_or_else(|| {
            anyhow::anyhow!(
                "GPU coarse search requires measured ffprobe duration for {}",
                input.display()
            )
        })?;
        let hdr_x265_params = if matches!(encoder, VideoEncoder::Hevc) {
            if let Some(probe) = probe_result.as_ref() {
                crate::hdr::merge_hevc_x265_params_from_probe(hdr_x265_params.as_deref(), probe)
            } else {
                hdr_x265_params
            }
        } else {
            hdr_x265_params
        };

        Ok(Self {
            input,
            output,
            encoder,
            vf_args,
            initial_crf,
            max_crf,
            min_ssim,
            flags,
            max_threads,
            hdr_x265_params,
            preset,
            final_output_preset,
            payload_source,
            encoder_input_size,
            input_size: source.total_file_size,
            input_pure_media_size: source.pure_media_size(),
            gpu,
            encoder_name,
            has_gpu_encoder,
            probe_result,
            duration,
            is_gif_magic: super::stream_analysis::is_gif_magic(input)
                .with_context(|| format!("Failed to probe GIF magic for {}", input.display()))?,
        })
    }

    fn run(self, rehearsal: Option<&mut Option<RehearsalComparison>>) -> Result<ExploreResult> {
        trace::source_payload(self.input_pure_media_size);
        self.log_start();
        let plan = if rehearsal.is_some() {
            self.cpu_only_search_plan(self.actual_initial_crf())
        } else {
            self.cpu_search_plan()?
        };
        Self::log_cpu_fine_tune_start(plan);

        anyhow::ensure!(
            fs::metadata(self.input)?.len() == self.encoder_input_size,
            "Encoder input size changed during video search"
        );
        let mut tracking = TrackingState::default();
        let mut session = CpuFineTuneSession::new(self.build_fine_tune_args(plan), &mut tracking)?;
        let verifier = ExploreQualityVerifier {
            input: self.input,
            output: self.output,
            probe_result: self.probe_result.as_ref(),
            flags: self.flags.clone(),
        };
        if let Some(first_rejection) = rehearsal {
            let anchor = session.gpu_boundary_crf;
            let mut check = |crf| -> Result<(ExploreResult, u64)> {
                let payload = session
                    .encode_final_domain(crf)
                    .context(TrialStage::Encode)?;
                let mut result = session
                    .build_result(crf, payload, self.payload_source, self.output, false)
                    .context(TrialStage::Verify)?;
                let trial = session.current_trial();
                verifier
                    .verify(&mut result, self.encoder, trial)
                    .context(TrialStage::Verify)?;
                let audio = session
                    .rendered_candidate
                    .context(TrialStage::Verify)?
                    .audio_bytes;
                Ok((seal_finalist(result, trial), audio))
            };
            let (primary, audio) = check(anchor)?;
            let Some((reason, first, second)) = rehearsal_retry(self.encoder, &primary) else {
                return Ok(primary);
            };
            let clear_rejected = || -> Result<()> {
                crate::batch_control::checkpoint()?;
                // A zero-exit encoder that emits nothing must not reuse the rejected product.
                fs::remove_file(self.output).context(TrialStage::Encode)
            };
            clear_rejected()?;
            let receipt = first_rejection.insert(RehearsalComparison {
                reason,
                first,
                second,
                extra: None,
            });
            let (other, other_audio) = check(second)?;
            if audio == other_audio
                && let Some(target) = measured_retry(self.encoder, &primary, &other, audio)
            {
                let next = target.crf;
                clear_rejected()?;
                receipt.extra = Some(target);
                return check(next).map(|(result, _)| result);
            }
            return Ok(other);
        }
        let (crf, payload) = session.search()?;
        let (mut result, mut reason) =
            session.verify_selection(crf, payload, self.payload_source, &verifier)?;
        if let Some(retry) = session.retry_spatial(&result, self.payload_source, &verifier)? {
            result = retry;
            reason = "measured_fallback";
        }
        result.iterations = session.iterations;
        session.cpu_progress.finish_iteration(
            result.optimal_crf,
            result.output_pure_media_size,
            result.ssim,
        );
        self.append_result_log_lines(&mut result)?;
        self.log_gpu_mapping(&result);
        if result.quality_passed.is_passed()
            && result.perceptual_quality_met()
            && result.size_target_met.is_passed()
            && result.enhanced_verify_fail_reason.is_none()
        {
            session.current_trial().select(reason);
        }
        Ok(result)
    }

    fn log_start(&self) {
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_GPU,
            &format!("Smart GPU+CPU Explore v5.1 ({:?})", self.encoder)
        );
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_GPU,
            &format!(
                "Input: {} bytes ({size_mb:.2} MB)",
                self.input_size,
                size_mb =
                    crate::numeric_cast::u64_to_f64(self.input_size) / 1_024.0_f64 / 1_024.0_f64
            )
        );
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_STRATEGY,
            if self.has_gpu_encoder && self.gpu.is_available() {
                "Hardware coarse search available for eligible inputs; CPU fine search and quality verification"
            } else {
                "CPU search; hardware coarse search disabled or unavailable"
            }
        );
    }

    fn cpu_search_plan(&self) -> Result<CpuSearchPlan> {
        let actual_initial_crf = self.actual_initial_crf();
        match self.gpu_search_plan(actual_initial_crf)? {
            Some(plan) => Ok(plan),
            None => Ok(self.cpu_only_search_plan(actual_initial_crf)),
        }
    }

    fn actual_initial_crf(&self) -> f32 {
        if !self.is_gif_magic {
            return self.initial_crf;
        }

        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_SYSTEM,
            "GIF magic bytes detected — using CPU-only exploration"
        );
        if self.flags.features.ultimate_mode {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_SYSTEM,
                "🚀 GIF Lossless-First Path: Probing CRF 0.0 for maximum efficiency"
            );
            0.0
        } else {
            self.initial_crf
        }
    }

    fn gpu_search_plan(&self, actual_initial_crf: f32) -> Result<Option<CpuSearchPlan>> {
        if !(self.gpu.is_available() && self.has_gpu_encoder && self.is_high_complexity()) {
            self.log_gpu_skip_reason(actual_initial_crf);
            return Ok(None);
        }

        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_1,
            "GPU Coarse Search"
        );
        let gpu_result = self.run_gpu_coarse_phase(actual_initial_crf)?;
        self.derive_cpu_search_plan_from_gpu(&gpu_result, actual_initial_crf)
            .map(Some)
    }

    fn is_high_complexity(&self) -> bool {
        self.bitrate_bps() > crate::constants::GPU_SEARCH_HIGH_COMPLEXITY_BITRATE_THRESHOLD
            && !self.is_gif_magic
    }

    fn bitrate_bps(&self) -> f64 {
        if self.duration > 0.0 {
            (crate::numeric_cast::u64_to_f64(self.input_pure_media_size) * 8.0_f64)
                / f64::from(self.duration)
        } else {
            0.0_f64
        }
    }

    fn log_gpu_skip_reason(&self, actual_initial_crf: f32) {
        if !self.is_high_complexity() {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_STRATEGY,
                &format!(
                    "OPTIMIZATION: Low complexity video ({rate:.1} Mbps <= 5.0 Mbps)",
                    rate = self.bitrate_bps() / 1_000_000.0_f64
                )
            );
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_STRATEGY,
                "Skipping GPU coarse search (CPU is faster for low-bitrate animation/PPT)"
            );
        } else if !self.gpu.is_available() {
            self.gpu.print_detection_info();
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_GPU,
                "FALLBACK: No GPU available (skipping GPU coarse phase)"
            );
        } else {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_GPU,
                &format!(
                    "FALLBACK: No GPU encoder for {:?} (skipping GPU coarse phase)",
                    self.encoder
                )
            );
        }

        // Reserved: skip-reason logging does not currently vary by initial CRF;
        // parameter kept for signature parity with the GPU-executed path.
        let _ = actual_initial_crf;
    }

    fn cpu_only_search_plan(&self, actual_initial_crf: f32) -> CpuSearchPlan {
        let center_crf =
            if self.is_gif_magic && crate::float_compare::approx_eq_crf(actual_initial_crf, 0.0) {
                0.0
            } else {
                actual_initial_crf
            };
        let min_crf = if crate::float_compare::approx_eq_crf(center_crf, 0.0) {
            0.0
        } else {
            ABSOLUTE_MIN_CRF
        };
        CpuSearchPlan {
            min_crf,
            max_crf: self.max_crf,
            center_crf,
            gpu_executed: false,
        }
    }

    fn run_gpu_coarse_phase(
        &self,
        actual_initial_crf: f32,
    ) -> Result<crate::gpu_accel::GpuCoarseResult> {
        let temp_output = self
            .output
            .with_extension(crate::gpu_accel::derive_gpu_temp_extension(self.output));
        let sample_dur = if self.flags.features.ultimate_mode {
            crate::constants::GPU_SAMPLE_DURATION_ULTIMATE
        } else {
            crate::constants::GPU_SAMPLE_DURATION
        };
        let gpu_sample_input_size = if self.duration <= sample_dur {
            self.input_pure_media_size
        } else {
            let ratio = sample_dur / self.duration;
            crate::numeric_cast::f64_to_u64_strict(
                crate::numeric_cast::u64_to_f64(self.input_pure_media_size) * f64::from(ratio),
                "gpu_sample_input_size",
            )
            .ok_or_else(|| anyhow::anyhow!("GPU sample input size calculation overflowed u64"))?
        };
        let gpu_config = crate::gpu_accel::GpuCoarseConfig {
            initial_crf: actual_initial_crf,
            min_crf: 0.0,
            max_crf: self.max_crf,
            step: if self.flags.features.ultimate_mode {
                crate::constants::GPU_SEARCH_ULTIMATE_STEP
            } else {
                crate::constants::GPU_SEARCH_NORMAL_STEP
            },
            max_iterations: crate::constants::GPU_ABSOLUTE_MAX_ITERATIONS,
            ultimate_mode: self.flags.features.ultimate_mode,
            preset: self.preset,
        };
        let gpu_progress = crate::UnifiedProgressBar::new_iteration(
            "[GPU] Coarse Search",
            gpu_sample_input_size,
            u64::from(gpu_config.max_iterations),
        );
        let progress_callback = |crf: f32, size: u64| {
            gpu_progress.inc_iteration(crf, size, None);
        };
        let log_callback = |msg: &str| {
            gpu_progress.println(msg);
        };

        let gpu_result = crate::gpu_accel::gpu_coarse_search_with_log(
            self.input,
            &temp_output,
            self.encoder_name,
            self.input_pure_media_size,
            &gpu_config,
            &self.vf_args,
            Some(&progress_callback),
            Some(&log_callback),
        )?;
        let (final_crf, final_size) = if gpu_result.found_boundary {
            let crf = gpu_result.gpu_boundary_crf.ok_or_else(|| {
                anyhow::anyhow!("GPU search reported boundary found but missing boundary CRF")
            })?;
            let size = gpu_result.gpu_best_size.ok_or_else(|| {
                anyhow::anyhow!("GPU search reported boundary found but missing best size metadata")
            })?;
            (crf, size)
        } else {
            (gpu_config.max_crf, self.input_pure_media_size)
        };
        gpu_progress.finish_iteration(final_crf, final_size, None);
        Ok(gpu_result)
    }

    fn derive_cpu_search_plan_from_gpu(
        &self,
        gpu_result: &crate::gpu_accel::GpuCoarseResult,
        _actual_initial_crf: f32,
    ) -> Result<CpuSearchPlan> {
        if !gpu_result.found_boundary {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_GPU,
                "GPU coarse search: no boundary found, using full CRF range for CPU search"
            );
            return Ok(CpuSearchPlan {
                min_crf: ABSOLUTE_MIN_CRF,
                max_crf: self.max_crf,
                center_crf: self.initial_crf,
                gpu_executed: true,
            });
        }

        let gpu_crf = gpu_result.gpu_boundary_crf.ok_or_else(|| {
            anyhow::anyhow!(
                "Inconsistent GPU result: boundary found but boundary CRF missing in \
                 post-processing"
            )
        })?;
        let gpu_size = gpu_result.gpu_best_size.ok_or_else(|| {
            anyhow::anyhow!(
                "Inconsistent GPU result: boundary found but size missing in post-processing"
            )
        })?;
        let gpu_encoder = self.selected_gpu_encoder().ok_or_else(|| {
            anyhow::anyhow!(
                "GPU encoder became unavailable during calibration; refusing CPU-only fabrication \
                 fallback"
            )
        })?;

        let calibration = self.calibrate_cpu_start(gpu_result, gpu_encoder, gpu_crf, gpu_size)?;
        Self::log_gpu_boundary_details(gpu_result, gpu_crf, calibration.start_crf);
        let (cpu_min, cpu_max) = Self::derive_cpu_range(
            self.flags.features.ultimate_mode,
            self.max_crf,
            gpu_result.gpu_best_ssim,
            gpu_result.fine_tuned,
            calibration.start_crf,
        );
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_1,
            &format!(
                "CPU search range: [{cpu_min:.1}, {cpu_max:.1}] (start: {cpu_start:.1})",
                cpu_start = calibration.start_crf
            )
        );

        Ok(CpuSearchPlan {
            min_crf: cpu_min,
            max_crf: cpu_max,
            center_crf: calibration.start_crf,
            gpu_executed: true,
        })
    }

    const fn selected_gpu_encoder(&self) -> Option<&crate::gpu_accel::GpuEncoder> {
        match self.encoder {
            VideoEncoder::Hevc => self.gpu.get_hevc_encoder(),
            VideoEncoder::Av1 => self.gpu.get_av1_encoder(),
            VideoEncoder::H264 => self.gpu.get_h264_encoder(),
        }
    }

    fn calibrate_cpu_start(
        &self,
        gpu_result: &crate::gpu_accel::GpuCoarseResult,
        gpu_encoder: &crate::gpu_accel::GpuEncoder,
        gpu_crf: f32,
        gpu_size: u64,
    ) -> Result<CpuCalibration> {
        let sample_dur = if self.flags.features.ultimate_mode {
            crate::constants::GPU_SAMPLE_DURATION_ULTIMATE
        } else {
            crate::constants::GPU_SAMPLE_DURATION
        };
        let dynamic_mapper = dynamic_mapping::quick_calibrate(
            self.input,
            self.input_pure_media_size,
            self.encoder,
            &self.vf_args,
            gpu_encoder,
            sample_dur,
            self.flags.features.ultimate_mode,
            self.flags.features.apple_compat,
        )?;
        let mapping = match self.encoder {
            VideoEncoder::Av1 => crate::gpu_accel::CrfMapping::av1(self.gpu.gpu_type),
            VideoEncoder::Hevc | VideoEncoder::H264 => {
                crate::gpu_accel::CrfMapping::hevc(self.gpu.gpu_type)
            }
        };
        let codec_max_crf = match self.encoder {
            VideoEncoder::Av1 => {
                crate::numeric_cast::f64_to_f32_lossy(crate::constants::AV1_CRF_MAX_F64)
            }
            VideoEncoder::Hevc | VideoEncoder::H264 => {
                crate::numeric_cast::f64_to_f32_lossy(crate::constants::HEVC_CRF_MAX_F64)
            }
        };
        let cpu_start = if dynamic_mapper.calibrated {
            dynamic_mapper.print_calibration_report();
            dynamic_mapper
                .gpu_to_cpu(gpu_crf, mapping.offset, codec_max_crf)
                .0
        } else {
            let calibration = calibration::Point::from_gpu_result(
                gpu_crf,
                gpu_size,
                self.input_pure_media_size,
                if self.flags.features.ultimate_mode {
                    None
                } else {
                    gpu_result.gpu_best_ssim
                },
                mapping.offset,
            );
            calibration.print_report(self.input_pure_media_size);
            calibration.predicted_cpu_crf
        };

        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_DYNAMIC,
            &format!("Dynamic mapping: GPU {gpu_crf:.1} → CPU {cpu_start:.1}")
        );
        Ok(CpuCalibration {
            start_crf: cpu_start,
        })
    }

    fn log_gpu_boundary_details(
        gpu_result: &crate::gpu_accel::GpuCoarseResult,
        gpu_crf: f32,
        cpu_start: f32,
    ) {
        if let Some(ceiling_crf) = gpu_result.quality_ceiling_crf {
            if (ceiling_crf - gpu_crf).abs() < f32::EPSILON {
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_GPU,
                    &format!(
                        "GPU Boundary = Quality Ceiling: CRF {gpu_crf:.2} (GPU reached quality \
                         limit, no bloat beyond this point)"
                    )
                );
            } else {
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_GPU,
                    &format!("GPU Boundary: CRF {gpu_crf:.2} (stopped before quality ceiling)")
                );
            }
        } else {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_GPU,
                &format!("GPU Boundary: CRF {gpu_crf:.2} (quality ceiling not detected)")
            );
        }

        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_1,
            &format!(
                "GPU found boundary: CRF {:.2} (fine-tuned: {})",
                gpu_crf, gpu_result.fine_tuned
            )
        );
        if let Some(size) = gpu_result.gpu_best_size {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_GPU,
                &format!("GPU best size: {size} bytes")
            );
        }
        if let Some((ceiling_crf, ceiling_psnr)) = gpu_result
            .quality_ceiling_crf
            .zip(gpu_result.quality_ceiling_psnr)
        {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_GPU_QUALITY,
                &format!(
                    "CRF {ceiling_crf:.2}, PSNR {ceiling_psnr:.2}dB (GPU PSNR plateau, CPU can \
                     still break through)"
                )
            );
        }
        // Reserved: boundary-detail logging reports GPU results only; the CPU start
        // CRF is logged by derive_cpu_range. Parameter kept for call-site symmetry.
        let _ = cpu_start;
    }

    fn derive_cpu_range(
        ultimate: bool,
        max_crf: f32,
        gpu_best_ssim: Option<f64>,
        fine_tuned: bool,
        cpu_start: f32,
    ) -> (f32, f32) {
        // A GPU encode may locate a starting point. It cannot prove that
        // another point on the CPU preset's grid is ineligible.
        if ultimate {
            return (ABSOLUTE_MIN_CRF, max_crf);
        }
        let cpu_start = cpu_start.clamp(ABSOLUTE_MIN_CRF, max_crf);

        if let Some(ssim) = gpu_best_ssim {
            let quality_hint = if ssim >= crate::constants::GPU_SEARCH_CEILING_SSIM_THRESHOLD {
                "Near GPU ceiling"
            } else if ssim >= crate::constants::GPU_SEARCH_GOOD_SSIM_THRESHOLD {
                "Good"
            } else {
                "Below expected"
            };
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_1,
                &format!("GPU best SSIM: {ssim:.6} {quality_hint}")
            );

            if ssim < crate::constants::GPU_SEARCH_LOW_SSIM_CRITICAL_THRESHOLD {
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_1,
                    crate::infra::static_logs::messages::MSG_GPU_LOW_SSIM_EXPAND
                );
                return (
                    ABSOLUTE_MIN_CRF,
                    (cpu_start + crate::constants::CPU_SEARCH_EXTENSION_RANGE).min(max_crf),
                );
            }
            if fine_tuned {
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_1,
                    crate::infra::static_logs::messages::MSG_GPU_FINE_TUNED_NARROW
                );
                return (
                    (cpu_start - crate::constants::CPU_SEARCH_NARROW_RANGE).max(ABSOLUTE_MIN_CRF),
                    (cpu_start + crate::constants::CPU_SEARCH_NARROW_RANGE).min(max_crf),
                );
            }

            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_1,
                &format!(
                    "CPU will achieve SSIM {}+ (GPU max ~{})",
                    crate::constants::SSIM_GRADE_EXCELLENT,
                    crate::constants::GPU_SEARCH_CEILING_SSIM_THRESHOLD
                )
            );
            return (
                (cpu_start - crate::constants::CPU_SEARCH_NORMAL_RANGE).max(ABSOLUTE_MIN_CRF),
                (cpu_start + 5.0).min(max_crf),
            );
        }

        if fine_tuned {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_STRATEGY,
                crate::infra::static_logs::messages::MSG_GPU_FINE_TUNED_NARROW
            );
            (
                (cpu_start - 3.0).max(ABSOLUTE_MIN_CRF),
                (cpu_start + 3.0).min(max_crf),
            )
        } else {
            (
                (cpu_start - 15.0).max(ABSOLUTE_MIN_CRF),
                (cpu_start + 5.0).min(max_crf),
            )
        }
    }

    fn log_cpu_fine_tune_start(plan: CpuSearchPlan) {
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_2,
            &format!(
                "{} CPU candidate search",
                crate::media_conversion_gate::ui_icon_pick("🖥️", "[CPU]")
            )
        );
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_2,
            &format!(
                "Search reference CRF {:.2}, GPU preselection executed: {}",
                plan.center_crf, plan.gpu_executed
            )
        );
        let clamped = plan.center_crf.clamp(plan.min_crf, plan.max_crf);
        if (clamped - plan.center_crf).abs() > 0.01 {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_2,
                &format!(
                    "CPU start CRF {:.2} clamped to {:.1} (range [{:.1}, {:.1}])",
                    plan.center_crf, clamped, plan.min_crf, plan.max_crf
                )
            );
        }
    }

    fn build_fine_tune_args(&self, plan: CpuSearchPlan) -> FineTuneArgs<'_> {
        FineTuneArgs {
            input: self.input,
            input_size: self.input_size,
            input_pure_media_size: self.input_pure_media_size,
            output: self.output,
            encoder: self.encoder,
            vf_args: self.vf_args.clone(),
            gpu_boundary_crf: plan.center_crf.clamp(plan.min_crf, plan.max_crf),
            min_crf: plan.min_crf,
            max_crf: plan.max_crf,
            min_ssim: self.min_ssim,
            flags: FineTuneFlags {
                features: FineTuneFeatures {
                    ultimate_mode: self.flags.features.ultimate_mode,
                    apple_compat: self.flags.features.apple_compat,
                    is_gif_magic: self.is_gif_magic,
                },
                gpu_executed: plan.gpu_executed,
            },
            archive_mode: self.flags.features.archive_mode,
            max_threads: self.max_threads,
            duration: self.duration,
            probe_info: self.probe_result.as_ref(),
            hdr_x265_params: self.hdr_x265_params.clone(),
            preset: self.preset,
            final_output_preset: self.final_output_preset,
        }
    }

    fn append_result_log_lines(&self, result: &mut ExploreResult) -> Result<()> {
        let output_size_actual = fs::metadata(self.output)
            .with_context(|| {
                format!(
                    "Failed to read GPU output metadata: {}",
                    self.output.display()
                )
            })?
            .len();
        let size_change_line = if result.input_pure_media_size == 0 {
            "   PureMediaChange: N/A (zero input payload)".to_string()
        } else {
            let ratio = crate::numeric_cast::u64_to_f64(result.output_pure_media_size)
                / crate::numeric_cast::u64_to_f64(result.input_pure_media_size);
            let pct = (ratio - 1.0_f64) * 100.0_f64;
            let before = result.input_pure_media_size;
            let after = result.output_pure_media_size;
            let delta = i128::from(after) - i128::from(before);
            format!("   PureMediaChange: {before} → {after} bytes ({delta:+} bytes, {pct:+.2}%)")
        };
        result.log.push(size_change_line);
        result.log.push(format!(
            "   TotalFile (before metadata transfer): {} → {}",
            crate::format_bytes(self.input_size),
            crate::format_bytes(output_size_actual)
        ));

        let quality_line = if let Some(summary) = result.ultimate_quality_summary() {
            format!("   Quality: {summary}")
        } else if !result.uses_ultimate_quality_contract()
            && result.ms_ssim_passed.is_failed()
            && result.ms_ssim_score.is_none()
            && result.ssim.is_none()
        {
            "   Quality: N/A (quality check failed)".to_string()
        } else if let Some(score) = result.ms_ssim_score {
            similarity_summary(score, false)
        } else if let Some(ssim) = result.ssim {
            similarity_summary(ssim, result.used_fallback)
        } else if result.quality_passed.is_passed()
            && result.ssim.is_none()
            && result.ms_ssim_passed.is_passed()
        {
            "   Quality: passed (lossless integrity gate, SSIM not measured)".to_string()
        } else {
            "   Quality: N/A (quality check failed)".to_string()
        };
        result.log.push(quality_line);
        result.log.push(format_quality_check_line(result));
        Ok(())
    }

    fn log_gpu_mapping(&self, result: &ExploreResult) {
        if !(self.gpu.is_available() && self.has_gpu_encoder) {
            return;
        }

        let mapping = match self.encoder {
            VideoEncoder::Av1 => crate::gpu_accel::CrfMapping::av1(self.gpu.gpu_type),
            VideoEncoder::Hevc | VideoEncoder::H264 => {
                crate::gpu_accel::CrfMapping::hevc(self.gpu.gpu_type)
            }
        };
        let equivalent_gpu_crf = mapping.cpu_to_gpu(result.optimal_crf);
        let crf_display = format!("{:.2}", result.optimal_crf);
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_GPU,
            &format!("CRF Mapping: CPU {crf_display} ≈ GPU {equivalent_gpu_crf:.1}")
        );
    }
}

struct ExploreQualityVerifier<'a> {
    input: &'a Path,
    output: &'a Path,
    probe_result: Option<&'a crate::ffprobe::FFprobeResult>,
    flags: GpuSearchFlags,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CandidateRole {
    Finalist,
    Retry,
    Sample(usize),
}

enum QualityCheck {
    Complete { seek_alternative: bool },
    DiscardRetry,
}

fn record_quality_pair(trial: trace::Id, measured: &super::ssim_calculator::VideoMeasurements) {
    trial.score(Scores {
        vmaf: measured.mean,
        psnr_u: measured.chroma.map(|(u, _)| u),
        psnr_v: measured.chroma.map(|(_, v)| v),
        checked_frames: measured.checked_frames,
        worst_frame: measured.worst_frame,
        frame_p95: measured.frame_p95,
        frame_peak: measured.frame_peak,
        bias_y: measured.bias_y,
        bias_u: measured.bias_u,
        bias_v: measured.bias_v,
        vid_edge_loss: measured.vid_edge_loss,
        full_scan: measured.full_scan,
        plane_bias: measured.checked_frames.map(|_| measured.plane_bias),
        detail_drop: measured.checked_frames.map(|_| measured.detail_drop),
        tile_steps: measured.checked_frames.map(|_| measured.tile_steps),
        patch_bias: measured.patch_bias,
        patch_limit: measured.patch_limit,
        bias_limit: measured.bias_limit,
        loss_limit: measured.loss_limit,
        steps_limit: measured.steps_limit,
        defect_frame: measured
            .defect
            .map(|(_, n)| crate::numeric_cast::usize_to_f64(n)),
        ..Scores::default()
    });
}

impl ExploreQualityVerifier<'_> {
    /// Measured visual defects can reopen the final CRF search.
    fn verify(
        &self,
        result: &mut ExploreResult,
        encoder: VideoEncoder,
        trial: trace::Id,
    ) -> anyhow::Result<bool> {
        match self.check(result, encoder, trial, CandidateRole::Finalist)? {
            QualityCheck::Complete { seek_alternative } => Ok(seek_alternative),
            QualityCheck::DiscardRetry => bail!("Incomplete quality verification for a finalist"),
        }
    }

    fn check(
        &self,
        result: &mut ExploreResult,
        encoder: VideoEncoder,
        trial: trace::Id,
        role: CandidateRole,
    ) -> anyhow::Result<QualityCheck> {
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_3,
            "Quality Verification"
        );

        let duration_opt = self.probe_result.and_then(|probe| probe.duration);
        Self::log_duration(duration_opt);

        let is_animated_image = is_animated_image_like_input(self.input, self.probe_result);
        let animated_lossless = is_animated_image
            && encoder == VideoEncoder::Hevc
            && crate::float_compare::approx_eq_crf(result.optimal_crf, 0.0);

        let mut check = QualityCheck::Complete {
            seek_alternative: false,
        };
        if animated_lossless {
            self.verify_animated_lossless(result);
        } else if self.flags.features.ultimate_mode {
            check = self.run_ultimate_quality_gate(result, duration_opt, trial, role)?;
        } else if is_animated_image {
            let minimum = self.verify_animated_ssim_all(result)?;
            trial.score(Scores {
                similarity: result.ssim_all,
                similarity_min: Some(minimum),
                ..Scores::default()
            });
        } else {
            self.verify_standard_video(result, duration_opt, trial)?;
        }
        if result.enhanced_verify_fail_reason.is_some() {
            trial.reason("verification_failed");
        } else if result.size_target_met.is_failed() && result.quality_rejection_code.is_none() {
            trial.reason("oversize");
        } else if animated_lossless || !self.flags.features.ultimate_mode {
            trial.reason(if animated_lossless && result.perceptual_quality_failed() {
                "verification_failed"
            } else if result.ms_ssim_passed.is_failed()
                || result.ssim.is_some_and(|s| s < result.actual_min_ssim)
            {
                "ssim_low"
            } else if result.quality_passed.is_failed() {
                "quality_failed"
            } else {
                if !animated_lossless
                    && result.size_target_met.is_passed()
                    && result.ms_ssim_passed.is_passed()
                {
                    trial.reason("verification_failed");
                    let spatial = super::ssim_calculator::spatial_check(self.input, self.output)?;
                    result.local_frames = Some(spatial.local_frames);
                    record_quality_pair(trial, &spatial);
                    if Self::apply_spatial_veto(result, &spatial, trial) {
                        return Ok(QualityCheck::Complete {
                            seek_alternative: true,
                        });
                    }
                }
                "superseded"
            });
        }
        Ok(check)
    }

    // This retry can only win by passing every gate. A paired spatial veto
    // survives even a perfect CAMBI score. Keep complete evidence for both
    // finalists and never reinterpret a broken measurement as a visual defect.
    fn discard_spatial_retry(
        role: CandidateRole,
        result: &mut ExploreResult,
        measured: &super::ssim_calculator::VideoMeasurements,
        limits: super::VideoQualityLimits,
        trial: trace::Id,
    ) -> bool {
        if role != CandidateRole::Retry
            || !result.ultimate_mode
            || result.used_fallback
            || result.enhanced_verify_fail_reason.is_some()
            || !result.size_target_met.is_passed()
            || result.input_pure_media_size == 0
            || result.output_pure_media_size == 0
        {
            return false;
        }
        let (Some((_, frame)), Some(count), Some(mean), Some(harmonic), Some((u, v))) = (
            measured.defect,
            measured.checked_frames,
            measured.mean,
            measured.harmonic,
            measured.chroma,
        ) else {
            return false;
        };
        if !count.is_finite()
            || count.fract() != 0.0
            || frame == 0
            || measured.defect_frames == 0
            || crate::numeric_cast::usize_to_f64(frame.max(measured.defect_frames)) > count
            || !super::precision::is_valid_vmaf_y(mean)
            || !super::precision::is_valid_vmaf_y(harmonic)
            || mean.min(harmonic) < limits.vmaf
            || !u.is_finite()
            || !v.is_finite()
            || u.min(v) < limits.psnr
        {
            return false;
        }
        trial.score(Scores {
            vmaf_harmonic: Some(harmonic),
            vmaf_min: Some(limits.vmaf),
            psnr_u_min: Some(limits.psnr),
            psnr_v_min: Some(limits.psnr),
            ..Scores::default()
        });
        let rejected = Self::apply_spatial_veto(result, measured, trial);
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_5,
            "Retry rejected by paired spatial check. CAMBI not measured for this retry"
        );
        rejected
    }

    fn apply_spatial_veto(
        result: &mut ExploreResult,
        measured: &super::ssim_calculator::VideoMeasurements,
        trial: trace::Id,
    ) -> bool {
        let Some((reason, frame)) = measured.defect else {
            return false;
        };
        let coverage = measured.checked_frames.map_or_else(String::new, |total| {
            format!(
                ", {} of {total:.0} frames with any local defect",
                measured.defect_frames
            )
        });
        let message = format!(
            "Visual quality rejected at frame {frame}: {reason} (paired scoring resolution{coverage})"
        );
        crate::log_info!(crate::infra::static_logs::messages::LABEL_PHASE_3, &message);
        let rejection = CheckResult::Failed(message);
        result.quality_rejection_code = Some(reason);
        trial.reason(reason);
        if result.ultimate_mode {
            result.ultimate_quality_passed = rejection.clone();
        } else {
            result.ms_ssim_passed = rejection.clone();
        }
        result.quality_passed = rejection;
        true
    }

    fn log_duration(duration_opt: Option<f64>) {
        if let Some(duration) = duration_opt {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_3,
                &format!(
                    "Video duration: {duration:.1}s ({min:.1} min)",
                    min = duration / 60.0_f64
                )
            );
        }
    }

    fn verify_animated_lossless(&self, result: &mut ExploreResult) {
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_3,
            "Animated HEVC lossless mode: checking stream integrity"
        );
        let integrity_ok = match super::stream_analysis::check_lossless_integrity(
            self.input,
            self.output,
            result.output_size,
            true,
        ) {
            Ok(v) => v,
            Err(err) => {
                crate::media_conversion_gate::explore_gpu_coarse_audit(
                    "explore_gpu_integrity",
                    self.input,
                    format!("Integrity check error: {err}"),
                );
                false
            }
        };

        let ok = crate::media_conversion_gate::ui_icon_pick(
            crate::modern_ui::symbols::SUCCESS,
            crate::modern_ui::symbols::plain::SUCCESS,
        );
        let err = crate::media_conversion_gate::ui_icon_pick(
            crate::modern_ui::symbols::ERROR,
            crate::modern_ui::symbols::plain::ERROR,
        );
        if self.flags.features.ultimate_mode {
            result.ultimate_mode = true;
        }
        if integrity_ok {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_3,
                &format!("{ok} INTEGRITY CHECK: PASSED")
            );
            if self.flags.features.ultimate_mode {
                result.ultimate_quality_passed = CheckResult::Passed;
                if !result.quality_passed.is_failed() {
                    result.quality_passed = CheckResult::Passed;
                }
            } else {
                result.ms_ssim_passed = CheckResult::Passed;
            }
        } else {
            crate::media_conversion_gate::explore_gpu_coarse_audit(
                "explore_gpu_integrity",
                self.input,
                format!("{err} INTEGRITY CHECK: FAILED (possible encode error)"),
            );
            let fail = CheckResult::Failed("Lossless integrity check failed".into());
            if self.flags.features.ultimate_mode {
                result.ultimate_quality_passed = fail.clone();
            } else {
                result.ms_ssim_passed = fail.clone();
            }
            result.quality_passed = fail;
        }
    }

    fn run_ultimate_quality_gate(
        &self,
        result: &mut ExploreResult,
        duration_hint: Option<f64>,
        trial: trace::Id,
        role: CandidateRole,
    ) -> anyhow::Result<QualityCheck> {
        result.ultimate_mode = true;
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_3,
            "Enabling baseline-aware 3D quality gate (Ultimate Mode)..."
        );

        let Some(sample_rate) =
            crate::media_conversion_gate::explore_ultimate_gate_sample_rate_optional(
                duration_hint,
                "gpu coarse ultimate quality gate",
            )
        else {
            crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                "explore_gpu_quality",
                "Ultimate 3D gate refused: duration hint absent (no forged full-frame sample rate)",
            );
            result.ultimate_quality_passed =
                CheckResult::Failed("ultimate gate: missing duration hint".into());
            result.quality_passed =
                CheckResult::Failed("ultimate gate: missing duration hint".into());
            trial.reason("metrics_missing");
            return Ok(QualityCheck::Complete {
                seek_alternative: false,
            });
        };
        let (width, height) = match self.probe_result {
            Some(p) => (p.width, p.height),
            None => {
                crate::conversion::get_input_dimensions(self.input).map_err(anyhow::Error::msg)?
            }
        };
        let small = super::ssim_calculator::small_movie_guard_supported(width, height);
        let sample_rate = if small { 1 } else { sample_rate };
        if sample_rate > 1 {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_3,
                &format!(
                    "Ultimate gate sampling: 1/{sample_rate} frames (lightweight final \
                     verification)"
                )
            );
        } else {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_3,
                "Ultimate gate sampling: full-frame verification"
            );
        }

        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_3,
            "Measuring final-product VMAF-Y and PSNR-UV (search metrics are telemetry only)..."
        );
        // A retry may be rejected on spatial evidence before it needs CAMBI.
        let measured = super::ssim_calculator::final_quality_pair(
            self.input,
            self.output,
            sample_rate,
            (role != CandidateRole::Retry).then_some((width, height)),
        )?;
        record_quality_pair(trial, &measured);
        result.local_frames = Some(measured.local_frames);
        let vmaf_y = measured
            .mean
            .zip(measured.harmonic)
            .map(|(mean, harmonic)| mean.min(harmonic));
        result.vmaf_mean = measured.mean;
        let psnr_uv = measured.chroma;

        let limits = super::VideoQualityLimits::current()?;
        if Self::discard_spatial_retry(role, result, &measured, limits, trial) {
            return Ok(QualityCheck::DiscardRetry);
        }

        // The paired decode counts every frame before metric subsampling.
        let frames = measured
            .checked_frames
            .filter(|n| n.fract() == 0.0)
            .and_then(|n| crate::numeric_cast::f64_to_usize_strict(n, "paired frames"))
            .context("Missing paired frame count for CAMBI")?;
        if let CandidateRole::Sample(expected) = role {
            anyhow::ensure!(
                frames == expected && sample_rate == 1,
                "Incomplete diagnostic clip"
            );
        }
        let banding = super::ssim_calculator::movie_banding(
            self.input,
            self.output,
            (width, height),
            sample_rate,
            frames,
            measured.full_scan == Some(1.0),
            measured.banding,
        )?;
        let source_cambi = Some(banding.source);
        let cambi = Some(banding.output);
        let contour = banding.contour;
        let baselines = UltimateQualityBaselines { source_cambi };
        let metrics = UltimateQualityMetrics {
            vmaf_y,
            psnr_uv,
            cambi,
        };
        result.cambi_source = source_cambi;
        result.cambi_added = Some(banding.added);
        result.exact_samples = None;
        // Only an identical, already-banded source merits an independent proof.
        // An improved or equal average by itself never grants an exception.
        if banding.source > crate::constants::EXPLORATION_CAMBI_MAX
            && banding.output.to_bits() == banding.source.to_bits()
            && banding.added == 0.0
            && contour.is_none()
            && limits.cambi.to_bits() == crate::constants::EXPLORATION_CAMBI_MAX.to_bits()
        {
            match crate::vid_delivery::advanced::verify_candidate_samples(self.input, self.output) {
                Ok(()) => {
                    result.exact_samples = Some(super::ExactSamples(()));
                    trial.proof("frames");
                }
                Err(_) => crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_3,
                    "Existing banding above the cap requires matching samples, timing and stream properties. Proof unavailable"
                ),
            }
        }
        let evaluation = evaluate_ultimate_quality_gate_with_limits(
            metrics,
            baselines,
            limits,
            result.exact_samples.is_some(),
        );
        let excess = banding.added > crate::constants::EXPLORATION_CAMBI_CLEAN_ALLOWED_RISE;
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_3,
            &format!(
                "CAMBI mean positive frame change {:.4}, maximum {:.2}, sample-exact proof {}",
                banding.added,
                crate::constants::EXPLORATION_CAMBI_CLEAN_ALLOWED_RISE,
                result.exact_samples.is_some()
            )
        );
        trial.score(Scores {
            cambi,
            cambi_source: source_cambi,
            cambi_added: result.cambi_added,
            vmaf_harmonic: measured.harmonic,
            vmaf_min: evaluation.vmaf_floor,
            psnr_u_min: evaluation.psnr_uv_floor.map(|(u, _)| u),
            psnr_v_min: evaluation.psnr_uv_floor.map(|(_, v)| v),
            cambi_max: evaluation.cambi_ceiling,
            ..Scores::default()
        });
        let retry_banding = (contour.is_some() || excess || !evaluation.cambi_ok)
            && evaluation.vmaf_ok
            && vmaf_y.is_some_and(f64::is_finite)
            && psnr_uv.is_some_and(|(u, v)| u.is_finite() && v.is_finite())
            && evaluation.chroma_ok
            && source_cambi.is_some_and(|v| v.is_finite() && v >= 0.0)
            && cambi.is_some_and(|v| v.is_finite() && v >= 0.0);

        let reason = if !evaluation.vmaf_ok && measured.mean.is_some_and(|v| v >= limits.vmaf) {
            "vmaf_dips"
        } else if excess && contour.is_none() && evaluation.vmaf_ok && evaluation.chroma_ok {
            "added_banding"
        } else {
            evaluation.trace_reason(metrics, contour.is_some())
        };
        result.quality_rejection_code = (reason != "superseded").then_some(reason);
        trial.reason(reason);
        Self::log_ultimate_quality_metrics(vmaf_y, psnr_uv, cambi, baselines, evaluation);
        if contour.is_some() || excess {
            let reason = if let Some(frame) = contour {
                format!("New luma contour at frame {frame} (zero-based, native luma check)")
            } else {
                format!(
                    "Excess additional banding (mean positive CAMBI change {:.4})",
                    banding.added
                )
            };
            crate::log_info!(crate::infra::static_logs::messages::LABEL_PHASE_3, &reason);
            result.vmaf_y_score = vmaf_y;
            result.cambi_score = cambi;
            result.psnr_uv_score = psnr_uv;
            result.ultimate_quality_passed = CheckResult::Failed(reason.clone());
            result.quality_passed = CheckResult::Failed(reason);
            return Ok(QualityCheck::Complete {
                seek_alternative: retry_banding,
            });
        }
        Self::apply_ultimate_quality_gate(result, vmaf_y, psnr_uv, cambi, evaluation);
        Ok(QualityCheck::Complete {
            seek_alternative: retry_banding
                || (result.ultimate_quality_passed.is_passed()
                    && Self::apply_spatial_veto(result, &measured, trial)),
        })
    }

    fn log_ultimate_quality_metrics(
        vmaf_y: Option<f64>,
        psnr_uv: Option<(f64, f64)>,
        cambi: Option<f64>,
        baselines: UltimateQualityBaselines,
        evaluation: UltimateQualityEvaluation,
    ) {
        match (vmaf_y, evaluation.vmaf_floor) {
            (Some(v), _) if !super::precision::is_valid_vmaf_y(v) => {
                crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                    "explore_gpu_quality",
                    format!("Invalid VMAF-Y measurement: {v}"),
                );
            }
            (Some(v), Some(floor)) => {
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_3,
                    &format!(
                        "VMAF-Y (lower of mean and harmonic): {v:6.2}, minimum {floor:.1} {}",
                        crate::modern_ui::symbols::ok_fail_icon(evaluation.vmaf_ok),
                    )
                );
            }
            (Some(v), None) => {
                crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                    "explore_gpu_quality",
                    format!(
                        "VMAF-Y measured {v:.2} but final floor is absent {}",
                        crf_fail_tag()
                    ),
                );
            }
            (None, _) => {
                crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                    "explore_gpu_quality",
                    format!("VMAF-Y absent (calculation failed) {}", crf_fail_tag()),
                );
            }
        }

        match (cambi, evaluation.cambi_ceiling, baselines.source_cambi) {
            (Some(c), _, _) if !super::precision::is_valid_cambi(c) => {
                crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                    "explore_gpu_crf",
                    format!("Invalid CAMBI measurement: {c}"),
                );
            }
            (Some(c), Some(ceiling), Some(base)) => {
                let comparison = if evaluation.cambi_ok { "≤" } else { ">" };
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_3,
                    &format!(
                        "CAMBI:  {c:6.2} {comparison} {ceiling:.1} {} (source baseline: {base:.2}, \
                         lower=better)",
                        crate::modern_ui::symbols::ok_fail_icon(evaluation.cambi_ok),
                    )
                );
            }
            (Some(c), None, _) => {
                crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                    "explore_gpu_crf",
                    format!(
                        "CAMBI measured {c:.2} but adaptive ceiling refused (source baseline \
                         absent) {}",
                        crf_fail_tag()
                    ),
                );
            }
            (None, _, _) => {
                crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                    "explore_gpu_crf",
                    format!("CAMBI absent (calculation failed) {}", crf_fail_tag()),
                );
            }
            (Some(_), Some(_), None) => {
                crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                    "explore_gpu_crf",
                    format!(
                        "CAMBI gate incomplete: adaptive ceiling present but source baseline \
                         absent {}",
                        crf_fail_tag()
                    ),
                );
            }
        }

        match (psnr_uv, evaluation.psnr_uv_floor) {
            (Some((u, v)), _) if !u.is_finite() || !v.is_finite() || u < 0.0 || v < 0.0 => {
                crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                    "explore_gpu_quality",
                    format!("Invalid PSNR-UV measurement: U={u}/V={v} dB"),
                );
            }
            (Some((pu, pv)), Some((f1, f2))) => {
                let u_pass = pu >= f1;
                let v_pass = pv >= f2;
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_3,
                    &format!(
                        "PSNR-UV: U={pu:.2} dB {}, V={pv:.2} dB {} (final floors ≥ {f1:.1}/{f2:.1} dB)",
                        crate::modern_ui::symbols::ok_fail_icon(u_pass),
                        crate::modern_ui::symbols::ok_fail_icon(v_pass),
                    )
                );
            }
            (Some((pu, pv)), None) => {
                crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                    "explore_gpu_quality",
                    format!(
                        "PSNR-UV measured U={pu:.2}/V={pv:.2} dB but final floors are absent {}",
                        crf_fail_tag()
                    ),
                );
            }
            (None, _) => {
                crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                    "explore_gpu_quality",
                    format!("PSNR-UV absent (calculation failed) {}", crf_fail_tag()),
                );
            }
        }
    }

    fn apply_ultimate_quality_gate(
        result: &mut ExploreResult,
        vmaf_y: Option<f64>,
        psnr_uv: Option<(f64, f64)>,
        cambi: Option<f64>,
        evaluation: UltimateQualityEvaluation,
    ) {
        let ok = crate::media_conversion_gate::ui_icon_pick(
            crate::modern_ui::symbols::SUCCESS,
            crate::modern_ui::symbols::plain::SUCCESS,
        );
        if evaluation.all_passed() {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_3,
                &format!("{ok} VMAF, chroma PSNR and CAMBI checks passed")
            );
            result.ultimate_quality_passed = CheckResult::Passed;
            if !result.quality_passed.is_failed() {
                result.quality_passed = CheckResult::Passed;
            }
        } else {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_3,
                "Candidate rejected by the 3D quality gate."
            );
            result.ultimate_quality_passed = CheckResult::Failed("3D quality gate failed".into());
            result.quality_passed = CheckResult::Failed("3D quality gate failed".into());
        }

        result.vmaf_y_score = vmaf_y;
        result.cambi_score = cambi;
        result.psnr_uv_score = psnr_uv;
    }

    // A measurement error must leave exploration before the size-only or
    // best-effort path can treat a previous candidate's score as final.
    fn required_ssim_all(&self) -> Result<f64> {
        let (y, u, v, all) = calculate_ssim_all(self.input, self.output)
            .context("All-channel SSIM verification failed. Original retained")?
            .context("No valid all-channel SSIM result. Original retained")?;
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_3,
            &format!("SSIM Y/U/V/All: {y:.4}/{u:.4}/{v:.4}/{all:.4}")
        );
        Self::log_chroma_gap("SSIM CHROMA LOSS", y, u, v);
        Ok(all)
    }

    fn verify_animated_ssim_all(&self, result: &mut ExploreResult) -> Result<f64> {
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_3,
            "Animated input: using SSIM-All verification (ffmpeg ssim filter, GIF-compatible)"
        );

        let all = self.required_ssim_all()?;
        let gif_threshold = super::VideoQualityLimits::current()?
            .ssim_floor(result.actual_min_ssim)
            .max(crate::constants::ANIMATED_SSIM_TARGET_MIN);
        if all < gif_threshold {
            crate::media_conversion_gate::explore_gpu_coarse_audit(
                "explore_gpu_quality",
                self.input,
                format!(
                    "{}  SSIM ALL BELOW TARGET! {all:.4} < {gif_threshold:.4}",
                    crf_fail_tag()
                ),
            );
            result.ms_ssim_passed = CheckResult::Failed("SSIM below target".into());
        } else {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_3,
                &format!(
                    "{}  SSIM ALL TARGET MET: {all:.4} ≥ {gif_threshold:.4}",
                    crf_pass_tag()
                )
            );
            result.ms_ssim_passed = CheckResult::Passed;
        }
        result.ssim_all = Some(all);
        result.ms_ssim_score = Some(all);
        Ok(gif_threshold)
    }

    fn verify_standard_video(
        &self,
        result: &mut ExploreResult,
        duration: Option<f64>,
        trial: trace::Id,
    ) -> Result<()> {
        let threshold_secs = f64::from(VMAF_SKIP_THRESHOLD_SECS);
        let ms_ssim_avg = match duration {
            Some(secs) if secs <= threshold_secs || self.flags.validation.force_ms_ssim_long => {
                calculate_ms_ssim_yuv(self.input, self.output, threshold_secs.max(secs) / 60.0)
                    .context("Multi-scale SSIM verification failed. Original retained")?
                    .map(|(_, _, _, avg)| avg)
            }
            _ => {
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_3,
                    "Video exceeds the multi-scale time budget or lacks duration. Using all-channel SSIM"
                );
                None
            }
        };
        let measurement = NormalQualityMeasurement {
            ms_ssim_avg,
            ssim_all: Some(self.required_ssim_all()?),
        };
        let baseline = NormalQualityBaseline {
            explore_ssim: result.ssim,
            min_ssim_config: super::VideoQualityLimits::current()?
                .ssim_floor(result.actual_min_ssim),
        };
        let evaluation = build_normal_quality_evaluation(baseline, measurement);
        result.ms_ssim = measurement.ms_ssim_avg;
        result.ssim_all = measurement.ssim_all;
        trial.score(Scores {
            ssim: measurement.ssim_all,
            ms_ssim: measurement.ms_ssim_avg,
            similarity: evaluation.fusion_score,
            similarity_min: Some(evaluation.fusion_floor),
            ..Scores::default()
        });
        Self::log_fusion_score_details(measurement, evaluation);
        Self::apply_fusion_evaluation(result, baseline, evaluation);
        Ok(())
    }

    fn log_chroma_gap(label: &str, y: f64, u: f64, v: f64) {
        let chroma_loss = (y - u).max(y - v);
        if chroma_loss > 0.02_f64 {
            crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                "explore_gpu_coarse",
                format!("{label}: Y-U={yu:.4}, Y-V={yv:.4}", yu = y - u, yv = y - v),
            );
        }
    }

    fn log_fusion_score_details(
        measurement: NormalQualityMeasurement,
        evaluation: NormalQualityEvaluation,
    ) {
        match (measurement.ms_ssim_avg, measurement.ssim_all) {
            (Some(ms), Some(ss)) => {
                let score_str = crate::media_conversion_gate::ui_f64_or_na(
                    evaluation.fusion_score,
                    "gpu_coarse_fusion_score",
                    8,
                );
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_3,
                    &format!(
                        "FUSION SCORE: {score_str} ({w1:.1}×MS-SSIM + {w2:.1}×SSIM_All = \
                         {w1:.1}×{ms} + {w2:.1}×{ss})",
                        w1 = crate::constants::EXPLORATION_MS_SSIM_WEIGHT,
                        w2 = crate::constants::EXPLORATION_SSIM_ALL_WEIGHT
                    )
                );
            }
            (Some(ms), None) => {
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_3,
                    &format!(
                        "SCORE (MS-SSIM only): {ms:.4} (SSIM All unavailable, using MS-SSIM alone)"
                    )
                );
            }
            (None, Some(ss)) => {
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_3,
                    &format!(
                        "SCORE (SSIM All only): {ss:.4} (MS-SSIM unavailable, using SSIM All \
                         alone)"
                    )
                );
            }
            (None, None) => {}
        }
    }

    fn apply_fusion_evaluation(
        result: &mut ExploreResult,
        baseline: NormalQualityBaseline,
        evaluation: NormalQualityEvaluation,
    ) {
        if let Some(score) = evaluation.fusion_score {
            use crate::infra::static_logs::messages;
            let quality_grade = if score >= crate::constants::SSIM_GRADE_EXCELLENT {
                messages::VAL_EXCELLENT
            } else if score >= crate::constants::SSIM_GRADE_GOOD {
                messages::VAL_VERY_GOOD
            } else if score >= evaluation.fusion_floor {
                messages::VAL_GOOD_MEETS_TARGET
            } else if score >= crate::constants::SSIM_GRADE_FAIR {
                messages::VAL_BELOW_TARGET
            } else {
                messages::VAL_FAILED
            };
            let baseline_note =
                crate::media_conversion_gate::ui_explore_ssim_ref_or_none(baseline.explore_ssim);
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_3,
                &format!(
                    "Grade: {quality_grade} (floor: ≥{floor:.4}, pre-processing ref: \
                     {baseline_note})",
                    floor = evaluation.fusion_floor
                )
            );

            let ok = crate::media_conversion_gate::ui_icon_pick(
                crate::modern_ui::symbols::SUCCESS,
                crate::modern_ui::symbols::plain::SUCCESS,
            );
            let err = crate::media_conversion_gate::ui_icon_pick(
                crate::modern_ui::symbols::ERROR,
                crate::modern_ui::symbols::plain::ERROR,
            );
            if evaluation.passed {
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_3,
                    &format!(
                        "{ok} FUSION SCORE TARGET MET: {score} ≥ {floor}",
                        floor = evaluation.fusion_floor
                    )
                );
                result.ms_ssim_passed = CheckResult::Passed;
            } else {
                crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                    "explore_gpu_quality",
                    format!(
                        "{err} FUSION SCORE BELOW TARGET: {score} < {floor}",
                        floor = evaluation.fusion_floor
                    ),
                );
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_3,
                    "Candidate rejected by the structural similarity check."
                );
                result.ms_ssim_passed = CheckResult::Failed("SSIM below target".into());
            }
            result.ms_ssim_score = Some(score);
            return;
        }

        crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
            "explore_gpu_quality",
            format!(
                "{} ERROR: Fusion verification incomplete (MS-SSIM + SSIM All failed). Refusing \
                 to mark as passed.",
                crate::media_conversion_gate::ui_icon_pick(
                    crate::modern_ui::symbols::ERROR,
                    crate::modern_ui::symbols::plain::ERROR,
                )
            ),
        );
        result.ms_ssim_passed = CheckResult::Failed("SSIM below target".into());
        result.ms_ssim_score = None;
    }
}

/// Explore video quality using GPU coarse search.
///
/// # Errors
/// Returns an error if exploration fails.
// Rationale: This function handles complex, sequential initialization or business logic where
// further fragmentation would hinder readability and maintainability.
/// # Panics
/// Panics if the output path cannot be derived from input path.
pub fn explore(args: GpuSearchArgs<'_>) -> Result<ExploreResult> {
    ExploreSession::new(args)?.run(None)
}

fn is_image_container(path: &Path) -> bool {
    match crate::image::format_detect::detect_true_format(path) {
        Ok(format) => matches!(
            format,
            crate::image::format_detect::FormatKind::Avif
                | crate::image::format_detect::FormatKind::Heic
                | crate::image::format_detect::FormatKind::Heif
                | crate::image::format_detect::FormatKind::Gif
                | crate::image::format_detect::FormatKind::WebP
                | crate::image::format_detect::FormatKind::Png
                | crate::image::format_detect::FormatKind::Jpeg
                | crate::image::format_detect::FormatKind::Bmp
                | crate::image::format_detect::FormatKind::Tiff
        ),
        Err(error) => {
            crate::media_conversion_gate::probe_layer_audit(
                "gpu_coarse_image_container_failed",
                path,
                format!("failed to detect image container for GPU exploration: {error}"),
            );
            false
        }
    }
}

#[inline]
fn is_animated_image_like_input(
    path: &Path,
    probe_info: Option<&crate::ffprobe::FFprobeResult>,
) -> bool {
    if let Some(probe) = probe_info {
        let fmt = probe.format_name.to_ascii_lowercase();
        if fmt.contains("gif")
            || fmt.contains("webp")
            || fmt.contains("avif")
            || fmt.contains("heic")
            || fmt.contains("heif")
            || fmt.contains("apng")
        {
            return true;
        }
    }

    match crate::quality_matcher::SourceCodec::identify_by_content(path) {
        Ok(codec) => codec.is_some_and(|codec| codec.can_be_animated()),
        Err(error) => {
            crate::media_conversion_gate::probe_layer_audit(
                "gpu_coarse_animated_format_failed",
                path,
                format!("failed to identify animated input for GPU exploration: {error}"),
            );
            false
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AnimatedExplorationEncodeMode {
    /// CRF search iterations: three-segment timeline sampling when enabled for
    /// long animated sources.
    ExplorationSample,
    /// One full-length encode at the chosen CRF (deliverable timeline).
    FullTimeline,
}

const fn video_codec_domain(encoder: VideoEncoder) -> VideoCodecDomain {
    match encoder {
        VideoEncoder::Hevc => VideoCodecDomain::Hevc,
        VideoEncoder::Av1 => VideoCodecDomain::Av1,
        VideoEncoder::H264 => VideoCodecDomain::H264,
    }
}

const fn timeline_domain(mode: AnimatedExplorationEncodeMode) -> TimelineDomain {
    match mode {
        AnimatedExplorationEncodeMode::ExplorationSample => TimelineDomain::Sampled,
        AnimatedExplorationEncodeMode::FullTimeline => TimelineDomain::Full,
    }
}

const fn video_domain_coordinate(
    crf: f32,
    encoder: VideoEncoder,
    preset: EncoderPreset,
    mode: AnimatedExplorationEncodeMode,
) -> DomainCoordinate {
    DomainCoordinate::video(
        crf,
        video_codec_domain(encoder),
        preset,
        timeline_domain(mode),
    )
}

fn requires_final_domain_calibration(
    encoder: VideoEncoder,
    search_preset: EncoderPreset,
    search_mode: AnimatedExplorationEncodeMode,
    final_preset: EncoderPreset,
    final_mode: AnimatedExplorationEncodeMode,
) -> bool {
    !video_domain_coordinate(0.0, encoder, search_preset, search_mode).same_unit_as(
        video_domain_coordinate(0.0, encoder, final_preset, final_mode),
    )
}

#[must_use]
fn final_domain_candidate_improves_quality(
    source_size: u64,
    current_crf: f32,
    candidate_crf: f32,
    candidate_size: u64,
) -> bool {
    candidate_crf < current_crf && SizePolicy::SEARCH_TARGET.fits(candidate_size, source_size)
}

#[derive(Clone, Copy)]
struct RenderedCandidate {
    crf: f32,
    payload: u64,
    audio_bytes: u64,
    mode: AnimatedExplorationEncodeMode,
    preset: EncoderPreset,
    // A later probe can fail and restore an earlier product. Keep its evidence with it.
    trial: trace::Id,
}

impl RenderedCandidate {
    fn matches(self, crf: f32, mode: AnimatedExplorationEncodeMode, preset: EncoderPreset) -> bool {
        CrfCache::<u64>::key(self.crf).is_some_and(|key| Some(key) == CrfCache::<u64>::key(crf))
            && self.mode == mode
            && self.preset == preset
    }
}

fn candidate_is_materialized(
    rendered_candidate: Option<RenderedCandidate>,
    crf: f32,
    mode: AnimatedExplorationEncodeMode,
    preset: EncoderPreset,
) -> bool {
    rendered_candidate.is_some_and(|rendered| rendered.matches(crf, mode, preset))
}

/// Keep only one displaced full-length product. Move it in scratch rather
/// than copying its bytes or re-encoding to inspect its actual quality.
struct Finalist {
    product: RenderedCandidate,
    path: std::path::PathBuf,
    _cleanup: crate::conversion::TempOutputGuard,
}

impl Finalist {
    fn retain(path: &Path, product: RenderedCandidate) -> Option<Self> {
        let destination = crate::path_safety::isolated_temp_path_for_search(path).ok()?;
        if !crate::media_conversion_gate::delivery_rename_or_audit(
            "video_finalist_retain",
            path,
            &destination,
        ) {
            return None;
        }
        Some(Self {
            product,
            _cleanup: crate::conversion::TempOutputGuard::new(destination.clone()),
            path: destination,
        })
    }

    fn restore_locator(
        self,
        output: &Path,
        crf: f32,
        payload: u64,
        mode: AnimatedExplorationEncodeMode,
        preset: EncoderPreset,
    ) -> Option<RenderedCandidate> {
        (self.product.payload == payload
            && self.product.matches(crf, mode, preset)
            && crate::media_conversion_gate::delivery_rename_or_audit(
                "video_locator_restore",
                &self.path,
                output,
            ))
        .then_some(self.product)
    }
}

fn seal_finalist(result: ExploreResult, trial: trace::Id) -> ExploreResult {
    let passed = result.quality_passed.is_passed() && result.perceptual_quality_met();
    let result = result.sealed();
    if passed && !result.quality_passed.is_passed() {
        trial.reason("quality_failed");
    }
    result
}

const fn verified_finalist(result: &ExploreResult) -> bool {
    result.quality_passed.is_passed()
        && result.perceptual_quality_met()
        && result.size_target_met.is_passed()
        && result.enhanced_verify_fail_reason.is_none()
        && SizePolicy::SEARCH_TARGET
            .fits(result.output_pure_media_size, result.input_pure_media_size)
}

/// Only two independently passing, comparable final products can set a reference.
/// Short locator probes and rejected products never set a delivery floor.
fn compare_finalist_limits(
    primary: &mut ExploreResult,
    primary_trial: trace::Id,
    other: &mut ExploreResult,
    other_trial: trace::Id,
    limits: super::VideoQualityLimits,
) -> Option<(bool, &'static str)> {
    if !primary.ultimate_mode
        || !other.ultimate_mode
        || !verified_finalist(primary)
        || !verified_finalist(other)
        || primary.exact_samples.is_some()
        || other.exact_samples.is_some()
        || primary.input_pure_media_size != other.input_pure_media_size
        || primary.cambi_source != other.cambi_source
        || primary.cambi_source.is_none()
    {
        return None;
    }

    let (u1, v1) = primary.psnr_uv_score?;
    let (u2, v2) = other.psnr_uv_score?;
    let y = crate::media_conversion_gate::explore_adaptive_vmaf_y_floor_optional(Some(
        primary.vmaf_y_score?.max(other.vmaf_y_score?),
    ))?
    .max(limits.vmaf);
    let (u, v) = crate::media_conversion_gate::explore_adaptive_psnr_uv_floor_optional(Some((
        u1.max(u2),
        v1.max(v2),
    )))?;
    let (u, v) = (u.max(limits.psnr), v.max(limits.psnr));
    crate::log_info!(
        crate::infra::static_logs::messages::LABEL_PHASE_5,
        &format!(
            "Comparable verified finalists: VMAF minimum {y:.6}, chroma minima U={u:.6} V={v:.6} dB"
        )
    );
    let check = |r: &mut ExploreResult, id: trace::Id, peer: trace::Id| {
        id.score(Scores {
            vmaf_min: Some(y),
            psnr_u_min: Some(u),
            psnr_v_min: Some(v),
            peer: peer.ordinal(),
            ..Scores::default()
        });
        if r.vmaf_y_score.is_some_and(|value| value >= y)
            && r.psnr_uv_score.is_some_and(|(a, b)| a >= u && b >= v)
        {
            return true;
        }
        let failed = CheckResult::Failed(format!(
            "Below verified finalist quality limits (VMAF {y:.6}, PSNR U {u:.6}, V {v:.6} dB)"
        ));
        r.ultimate_quality_passed = failed.clone();
        r.quality_passed = failed;
        r.quality_rejection_code = Some("peer_low");
        id.reason("peer_low");
        false
    };
    match (
        check(primary, primary_trial, other_trial),
        check(other, other_trial, primary_trial),
    ) {
        (false, true) => Some((true, "peer_pass")),
        (true, false) => Some((false, "peer_pass")),
        (false, false) => Some((false, "peer_low")),
        (true, true) => finalist_preference(primary, other).or(Some((false, "tradeoff"))),
    }
}

/// Compare only like-for-like, independently verified measurements. Never
/// buy one better metric with a regression on a different axis.
fn finalist_preference(
    primary: &ExploreResult,
    other: &ExploreResult,
) -> Option<(bool, &'static str)> {
    if !verified_finalist(other)
        || primary.ultimate_mode != other.ultimate_mode
        || primary.input_pure_media_size != other.input_pure_media_size
        || primary.enhanced_verify_fail_reason.is_some()
        || !primary.size_target_met.is_passed()
    {
        return None;
    }
    if primary.ultimate_mode
        && (!primary.cambi_source.is_some_and(f64::is_finite)
            || primary.cambi_source != other.cambi_source)
    {
        return None;
    }
    let scores = |r: &ExploreResult| -> Option<_> {
        if r.ultimate_mode {
            let (u, v) = r.psnr_uv_score?;
            Some([
                Some(r.vmaf_y_score?),
                r.vmaf_mean,
                Some(u),
                Some(v),
                Some(-r.cambi_score?),
                Some(-r.cambi_added?),
            ])
        } else {
            Some([
                Some(r.ssim?),
                Some(r.ms_ssim_score?),
                Some(r.ssim_all?),
                r.ms_ssim,
                None,
                None,
            ])
        }
    };
    let (mut better, mut worse) = (false, false);
    for pair in scores(primary)?.into_iter().zip(scores(other)?) {
        match pair {
            (None, None) => {}
            (Some(a), Some(b)) if a.is_finite() && b.is_finite() => {
                better |= b > a;
                worse |= b < a;
            }
            _ => return None,
        }
    }
    if !verified_finalist(primary) {
        return (primary.perceptual_quality_failed()
            || primary.ssim.is_some_and(|s| s < primary.actual_min_ssim))
        .then_some((true, "measured_fallback"));
    }
    if primary.exact_samples != other.exact_samples {
        return Some((other.exact_samples.is_some(), "measured_better"));
    }
    match (better, worse) {
        (true, true) => None,
        (false, false) if other.output_pure_media_size == primary.output_pure_media_size => None,
        (false, false) => Some((
            other.output_pure_media_size < primary.output_pure_media_size,
            "measured_tie",
        )),
        _ => Some((better, "measured_better")),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FineTuneQualityMode {
    Ultimate,
    Standard,
}

impl FineTuneQualityMode {
    const fn is_ultimate(self) -> bool {
        matches!(self, Self::Ultimate)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamMappingMode {
    ImageOnly,
    AllStreams,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GifSourceProfile {
    GifMagic,
    Other,
}

impl GifSourceProfile {
    const fn is_gif_magic(self) -> bool {
        matches!(self, Self::GifMagic)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExplorationSamplingProfile {
    SegmentedSearch,
    FullTimeline,
}

impl ExplorationSamplingProfile {
    const fn uses_segment_sampling(self) -> bool {
        matches!(self, Self::SegmentedSearch)
    }
}

fn encoder_crf(encoder: VideoEncoder, crf: f32) -> f32 {
    if encoder == VideoEncoder::Av1 {
        (crf * 4.0).round() / 4.0
    } else {
        super::precision::seal_exploration_crf(crf)
    }
}

fn crf_stride(encoder: VideoEncoder) -> u32 {
    if encoder == VideoEncoder::Av1 { 25 } else { 1 }
}

fn crf_value(key: u32) -> f32 {
    crate::numeric_cast::u32_to_f32(key) / 100.0
}

// Clamp overshoots to the first allowed encoder tick, then stop even on cache hits.
fn lower_crf(encoder: VideoEncoder, from: f32, step: f32, floor: f32) -> Option<f32> {
    let stride = crf_stride(encoder);
    let floor_key = CrfCache::<u64>::key(floor)?.next_multiple_of(stride);
    let next = encoder_crf(encoder, (from - step.max(crf_value(stride))).max(0.0))
        .max(crf_value(floor_key));
    (next < from).then_some(next)
}

fn rehearsal_retry(
    encoder: VideoEncoder,
    result: &ExploreResult,
) -> Option<(&'static str, f32, f32)> {
    let reason = result.quality_rejection_code?;
    if !result.measured_quality_rejection()
        || !result.size_target_met.is_passed()
        || result.output_pure_media_size >= result.input_pure_media_size
    {
        return None;
    }
    // Spend up to six CRF points in proportion to measured payload savings.
    // This only picks a diagnostic probe. Both products need independent verification.
    let saved = result.input_pure_media_size - result.output_pure_media_size;
    let ratio = crate::numeric_cast::u64_to_f64(saved)
        / crate::numeric_cast::u64_to_f64(result.input_pure_media_size);
    let step = crate::numeric_cast::f64_to_f32_lossy(6.0 * ratio);
    let first = result.optimal_crf;
    // A near-zero HEVC CRF would select x265 lossless instead of a lossy comparison.
    let floor = crate::constants::CRF_EPSILON + crf_value(1);
    let next = lower_crf(encoder, first, step, floor)?;
    Some((reason, first, next))
}

// Reserve the observed audio bytes. Only a measured video rate can guide the next encode.
fn video_ratio(target: u64, payload: u64, audio: u64) -> Option<f64> {
    if target <= audio || payload <= audio {
        return None;
    }
    Some(
        crate::numeric_cast::u64_to_f64(target - audio)
            / crate::numeric_cast::u64_to_f64(payload - audio),
    )
}

// The final-domain search starts with half a six-point rate step per doubling.
fn payload_step(ratio: f64) -> f64 {
    3.0 * ratio.log2().abs()
}

fn measured_retry(
    encoder: VideoEncoder,
    first: &ExploreResult,
    second: &ExploreResult,
    audio: u64,
) -> Option<RehearsalTarget> {
    let reason = second.quality_rejection_code?;
    let target = first.input_pure_media_size;
    let a = first.output_pure_media_size;
    let b = second.output_pure_media_size;
    if target != second.input_pure_media_size
        || !(a < b && b < target)
        || ![first, second]
            .into_iter()
            .all(|r| r.size_target_met.is_passed() && r.measured_quality_rejection())
    {
        return None;
    }
    let delta = f64::from(first.optimal_crf - second.optimal_crf);
    let growth = video_ratio(b, a, audio)?.log2();
    if delta <= 0.0 || growth <= 0.0 {
        return None;
    }
    let room = video_ratio(target, b, audio)?;
    let step = (delta / growth).min(6.0) * room.log2() * 0.75;
    if !step.is_finite() {
        return None;
    }
    // A nearly flat first encode can make the two-point rate slope misleading.
    // In that case try at most one more equal step, still subject to every gate.
    let step = if step >= delta {
        step
    } else {
        let same_change = first
            .local_frames
            .zip(second.local_frames)
            .is_some_and(|(a, b)| (a.detail > 0 && b.detail > 0) || (a.steps > 0 && b.steps > 0));
        if encoder != VideoEncoder::Hevc
            || !same_change
            || payload_step(room) < delta
            || second.vmaf_y_score? <= first.vmaf_y_score?
        {
            return None;
        }
        delta
    };
    let crf = lower_crf(
        encoder,
        second.optimal_crf,
        crate::numeric_cast::f64_to_f32_lossy(step),
        crate::constants::CRF_EPSILON + crf_value(1),
    )?;
    Some(RehearsalTarget { reason, crf })
}

// The correction window is expressed in encoder ticks. For advanced delivery
// every point up to the first verified fit must be tried: visual acceptance
// can reverse even when payload size increases monotonically.
fn quality_retry_offsets(
    encoder: VideoEncoder,
    small: bool,
    duration: f32,
    ultimate: bool,
) -> (u32, &'static [u32]) {
    match (encoder, small) {
        (VideoEncoder::Av1, true) => (8, &[]),
        (VideoEncoder::Av1, false) => (3, &[]),
        (_, true) if ultimate => (400, &[]),
        (_, false) if ultimate => (25, &[]),
        (_, true) if duration <= 3.0 => (25, &[50, 100, 200, 400]),
        (_, true) => (4, &[8, 16, 25, 50, 100, 200, 400]),
        (_, false) => (1, &[10, 25]),
    }
}

// A local size reversal can hide a better point just beyond the binary boundary.
fn refine_crf(
    encoder: VideoEncoder,
    lower: f32,
    upper: f32,
    mut probe: impl FnMut(f32) -> Result<bool>,
) -> Result<()> {
    let stride = crf_stride(encoder);
    let tick = |crf| {
        CrfCache::<u64>::key(crf)
            .context("Invalid final CRF")
            .map(|k| k / stride)
    };
    let mut lo = tick(lower)?;
    let mut hi = tick(upper)?;
    let mut measured = vec![lo];
    // Always finish the bracket. Even 0..63 at hundredth precision takes at most 13 bisections.
    while hi > lo + 1 {
        let mid = u32::midpoint(lo, hi);
        measured.push(mid);
        if probe(crf_value(mid * stride))? {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    for key in hi.saturating_sub(4)..hi {
        if !measured.contains(&key) && probe(crf_value(key * stride))? {
            break;
        }
    }
    Ok(())
}

fn rate_args(encoder: VideoEncoder, crf: f32, mut args: Vec<String>) -> Vec<String> {
    // FFmpeg's generic SVT option rounds to integer CRF and treats zero as unset.
    if encoder == VideoEncoder::Av1 {
        for [option, params] in args.as_chunks_mut::<2>().0 {
            if option == "-svtav1-params" {
                *params = format!("{params}:crf={crf:.2}");
            }
        }
    } else {
        args.extend(["-crf".to_owned(), format!("{crf:.2}")]);
    }
    args
}

fn verify_svt_crf(diagnostic: &str, requested: f32) -> Result<()> {
    let measured = diagnostic
        .lines()
        .filter(|line| line.starts_with("Svt[") && line.contains("[config]"))
        .find_map(|line| {
            line.split_once("CRF /")?
                .1
                .split_whitespace()
                .next()?
                .parse::<f32>()
                .ok()
        })
        .context("SVT-AV1 did not report the active CRF")?;
    anyhow::ensure!(
        (measured - requested).abs() < f32::EPSILON,
        "SVT-AV1 applied CRF {measured:.2}, requested {requested:.2}"
    );
    Ok(())
}

#[derive(Clone)]
struct FineTuneEncoder<'a> {
    input: &'a Path,
    output: &'a Path,
    encoder: VideoEncoder,
    mux_metadata: Vec<String>,
    vf_args: Vec<String>,
    max_threads: usize,
    hdr_x265_params: Option<String>,
    probe_info: Option<&'a crate::ffprobe::FFprobeResult>,
    apple_compat: bool,
    archive_mode: bool,
    input_size: u64,
    duration: f32,
    quality_mode: FineTuneQualityMode,
    stream_mapping: StreamMappingMode,
    media_profile: super::EncodeMediaProfile,
    gif_source: GifSourceProfile,
    sampling_profile: ExplorationSamplingProfile,
    audio_strategy: AudioTranscodeStrategy,
    progress_host: Option<std::sync::Arc<crate::UnifiedProgressBar>>,
}

impl FineTuneEncoder<'_> {
    fn start_trial(&self, crf: f32, preset: EncoderPreset, phase: &'static str) -> Trial {
        match self.encoder {
            VideoEncoder::Hevc => {
                Trial::new("hevc", phase).preset(preset.hevc_name_for_archive(self.archive_mode))
            }
            VideoEncoder::Av1 => Trial::new("av1", phase).preset(
                &preset
                    .svtav1_preset_for_archive(self.archive_mode)
                    .to_string(),
            ),
            VideoEncoder::H264 => Trial::new("h264", phase).preset(preset.x26x_name()),
        }
        .crf(crf)
    }

    fn render(
        &self,
        crf: f32,
        mode: AnimatedExplorationEncodeMode,
        encode_preset: EncoderPreset,
        phase: &'static str,
    ) -> Result<Trial> {
        anyhow::ensure!(crf.is_finite() && crf >= 0.0, "Invalid encoder CRF {crf}");
        let crf = encoder_crf(self.encoder, crf);
        let apply_segment_vf = self.should_apply_segment_sampling(mode);
        let vf_for_encode = self.vf_args_for_mode(mode);

        let mut builder = crate::ffmpeg_builder::FfmpegBuilder::new();
        self.configure_builder(&mut builder, crf, encode_preset, &vf_for_encode);

        let mut cmd = builder.output(self.output).build();
        cmd.stdout(Stdio::piped());

        let stderr_temp = crate::media_conversion_gate::delivery_named_tempfile_in_scratch_or_err(
            "gpu_coarse_stderr_log",
            None,
            Some(".log"),
        )
        .context("Failed to create stderr temp file")?;
        let stderr_path = stderr_temp.path().to_path_buf();
        Self::attach_stderr_capture(&mut cmd, &stderr_temp)?;
        self.ensure_output_parent_exists();

        let phase = if apply_segment_vf { "sample" } else { phase };
        let trial = self.start_trial(crf, encode_preset, phase);
        let mut child = cmd.spawn().context("Failed to spawn ffmpeg")?;
        self.stream_progress(&mut child, crf, apply_segment_vf);

        let status = child.wait().context("Failed to wait for ffmpeg")?;
        self.clear_progress_line();

        if !status.success() {
            let error_detail = Self::read_ffmpeg_error_detail(&stderr_path);
            Self::cleanup_stderr_log(&stderr_path, "after failure");
            return Err(anyhow::Error::msg(status).context(format!(
                "{} Encoding failed at CRF {crf:.2}{error_detail}",
                crf_fail_tag()
            )));
        }

        if self.encoder == VideoEncoder::Av1 {
            let diagnostic = crate::infra::logging::read_bounded_diagnostic_file(&stderr_path)?;
            verify_svt_crf(&diagnostic, crf)?;
        }
        Self::cleanup_stderr_log(&stderr_path, "after success");
        Ok(trial)
    }

    fn should_apply_segment_sampling(&self, mode: AnimatedExplorationEncodeMode) -> bool {
        mode == AnimatedExplorationEncodeMode::ExplorationSample
            && self.sampling_profile.uses_segment_sampling()
    }

    fn vf_args_for_mode(&self, mode: AnimatedExplorationEncodeMode) -> Vec<String> {
        if self.should_apply_segment_sampling(mode) {
            let prefix = animated_exploration_three_segment_vf_prefix(
                f64::from(self.duration),
                self.quality_mode.is_ultimate(),
            );
            merge_vf_with_animated_exploration_prefix(&self.vf_args, &prefix)
        } else {
            self.vf_args.clone()
        }
    }

    fn configure_builder(
        &self,
        builder: &mut crate::ffmpeg_builder::FfmpegBuilder,
        crf: f32,
        encode_preset: EncoderPreset,
        vf_for_encode: &[String],
    ) {
        builder
            .overwrite()
            .arg("-progress")
            .arg("pipe:1")
            .input(self.input);

        self.configure_stream_mapping(builder);
        builder.args(&self.mux_metadata);
        self.configure_video(builder, crf, encode_preset);
        self.configure_probe_metadata(builder);
        Self::append_filter_args(builder, vf_for_encode);
        self.media_profile
            .configure_timeline(builder, vf_for_encode, self.output);
        self.configure_audio(builder);
        self.configure_subtitles(builder);
    }

    fn configure_stream_mapping(&self, builder: &mut crate::ffmpeg_builder::FfmpegBuilder) {
        if self.stream_mapping == StreamMappingMode::ImageOnly {
            builder.arg("-map").arg("0:v");
        } else {
            builder.arg("-map").arg("0");
        }
    }

    fn configure_video(
        &self,
        builder: &mut crate::ffmpeg_builder::FfmpegBuilder,
        crf: f32,
        encode_preset: EncoderPreset,
    ) {
        let adjusted_x265_params = self.adjusted_x265_params(crf);
        let x265_memory_profile = crate::x265_params::memory_profile_for_source(
            self.probe_info.map(|probe| probe.video_codec.as_str()),
            self.input_size,
        );

        let args = self.encoder.extra_args_with_preset(
            self.max_threads,
            encode_preset,
            adjusted_x265_params.as_deref(),
            self.apple_compat,
            self.archive_mode,
            x265_memory_profile,
        );
        builder.codec_video(self.encoder.ffmpeg_name());
        builder.args(rate_args(self.encoder, crf, args));
    }

    fn adjusted_x265_params(&self, crf: f32) -> Option<String> {
        let with_lossless = if crate::float_compare::approx_eq_crf(crf, 0.0)
            && self.encoder == VideoEncoder::Hevc
        {
            let existing = crate::media_conversion_gate::x265_params_segment_or_empty(
                self.hdr_x265_params.as_deref(),
            );
            let mut params = existing.to_owned();
            crate::x265_params::push_param(&mut params, crate::x265_params::LOSSLESS);
            Some(params)
        } else {
            self.hdr_x265_params.clone()
        };

        let with_bframes = if self.should_disable_bframes() && self.encoder == VideoEncoder::Hevc {
            let existing = crate::media_conversion_gate::x265_params_segment_or_empty(
                with_lossless.as_deref(),
            );
            Some(if existing.is_empty() {
                "bframes=0".to_string()
            } else {
                format!("{existing}:bframes=0")
            })
        } else {
            with_lossless
        };

        self.inject_hdr_metadata(with_bframes)
    }

    fn should_disable_bframes(&self) -> bool {
        let vfr_or_unknown = self
            .probe_info
            .is_none_or(|probe| probe.is_variable_frame_rate);
        self.gif_source.is_gif_magic()
            || (self.media_profile.is_animated && vfr_or_unknown)
            || self
                .probe_info
                .is_some_and(|p| p.audio.he_preroll || p.audio.lc_without_edits)
    }

    fn inject_hdr_metadata(&self, params: Option<String>) -> Option<String> {
        if self.encoder != VideoEncoder::Hevc {
            return params;
        }

        let Some(probe) = self.probe_info else {
            return params;
        };

        let base = params.as_deref().or(self.hdr_x265_params.as_deref());
        crate::hdr::merge_hevc_x265_params_from_probe(base, probe)
    }

    fn configure_probe_metadata(&self, builder: &mut crate::ffmpeg_builder::FfmpegBuilder) {
        if let Some(probe) = self.probe_info {
            builder.pix_fmt_str(pick_pix_fmt(probe));
            for arg in build_color_args_from_probe(probe) {
                builder.arg(arg);
            }
        }
    }

    fn append_filter_args(
        builder: &mut crate::ffmpeg_builder::FfmpegBuilder,
        vf_for_encode: &[String],
    ) {
        for arg in vf_for_encode {
            if !arg.is_empty() {
                builder.arg(arg);
            }
        }
    }

    fn configure_audio(&self, builder: &mut crate::ffmpeg_builder::FfmpegBuilder) {
        if self.stream_mapping == StreamMappingMode::ImageOnly {
            builder.codec_audio("none");
            return;
        }

        match &self.audio_strategy {
            AudioTranscodeStrategy::Copy => {
                builder.codec_audio("copy");
                if let Some(audio) = self.probe_info.map(|p| &p.audio)
                    && let Some(scale) = audio.movie_timescale
                    && self.output.extension().is_some_and(|e| {
                        e.eq_ignore_ascii_case("mov") || e.eq_ignore_ascii_case("mp4")
                    })
                {
                    builder.arg("-movie_timescale").arg(scale.to_string());
                    if audio.lc_without_edits {
                        // Don't introduce a new presentation edit before native AAC playback.
                        builder.arg("-use_editlist").arg("0");
                    } else if audio.he_preroll
                        && let Some(rate @ (44100 | 48000)) = audio.sample_rate
                    {
                        // Interleave two AAC packets before the first picture, as in the source.
                        let preload_us = 1_500_000 * 2048_u64 / u64::from(rate);
                        builder
                            .arg("-bsf:a:0")
                            .arg(format!("setts=time_base=1/{rate}"))
                            .arg("-use_editlist")
                            .arg("0")
                            .arg("-audio_preload")
                            .arg(preload_us.to_string());
                    }
                }
            }
            AudioTranscodeStrategy::Alac => {
                builder.codec_audio("alac");
            }
            AudioTranscodeStrategy::AacHigh => {
                builder.codec_audio("aac").arg("-b:a").arg("256k");
            }
            AudioTranscodeStrategy::AacMedium => {
                builder.codec_audio("aac").arg("-b:a").arg("192k");
            }
        }
    }

    fn configure_subtitles(&self, builder: &mut crate::ffmpeg_builder::FfmpegBuilder) {
        let Some(probe) = self.probe_info else {
            return;
        };
        if !probe.subtitles.present {
            return;
        }

        let out_ext =
            crate::media_conversion_gate::path_extension_lowercase_or_empty_unchecked(self.output);
        let container = if out_ext == "mkv" { "mkv" } else { "mp4" };
        let sub_args =
            crate::subtitle_args_for_container(true, probe.subtitles.codec.as_deref(), container);
        for arg in sub_args {
            builder.arg(arg);
        }
    }

    fn attach_stderr_capture(
        cmd: &mut std::process::Command,
        stderr_temp: &tempfile::NamedTempFile,
    ) -> Result<()> {
        let file = stderr_temp
            .reopen()
            .context("failed to open GPU coarse-search stderr capture")?;
        cmd.stderr(file);
        Ok(())
    }

    fn ensure_output_parent_exists(&self) {
        crate::media_conversion_gate::delivery_ensure_output_parent_or_audit(
            "gpu_coarse_output_parent",
            self.output,
        );
    }

    fn stream_progress(&self, child: &mut std::process::Child, crf: f32, apply_segment_vf: bool) {
        let Some(stdout) = child.stdout.take() else {
            return;
        };

        let reader = BufReader::new(stdout);
        let mut progress = super::FfmpegProgressState::default();
        let progress_duration_secs = self.progress_duration_secs(apply_segment_vf);

        for line in reader.lines() {
            let line = match line {
                Ok(line) => line,
                Err(err) => {
                    crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                        "explore_gpu_crf",
                        format!("Failed to read ffmpeg progress stream at CRF {crf:.2}: {err}"),
                    );
                    break;
                }
            };

            if let Some(time_us) = progress.update_from_line(&line) {
                self.print_progress_line(
                    crf,
                    progress_duration_secs,
                    time_us,
                    progress.fps,
                    &progress.speed,
                );
            }
        }
    }

    fn progress_duration_secs(&self, apply_segment_vf: bool) -> f64 {
        if !apply_segment_vf {
            return f64::from(self.duration);
        }

        let segment_fraction = if self.quality_mode.is_ultimate() {
            ANIMATED_IMAGE_EXPLORATION_SEGMENT_FRACTION_ULTIMATE
        } else {
            ANIMATED_IMAGE_EXPLORATION_SEGMENT_FRACTION
        };
        (f64::from(self.duration) * 3.0 * segment_fraction).max(0.5)
    }

    fn print_progress_line(
        &self,
        crf: f32,
        progress_duration_secs: f64,
        last_time_us: u64,
        last_fps: f64,
        last_speed: &str,
    ) {
        let current_secs = crate::numeric_cast::u64_to_f64(last_time_us)
            / crate::constants::MICROSECONDS_PER_SECOND;
        if progress_duration_secs > 0.0_f64 {
            let pct = (current_secs / progress_duration_secs * 100.0).min(100.0);
            let stage = format!(
                "CRF {crf:.2} | {pct:.1}% | {current_secs:.1}s/{progress_duration_secs:.1}s | \
                 {last_fps:.0}fps | {last_speed}"
            );
            if let Some(progress_host) = &self.progress_host {
                progress_host.set_message(&stage);
            } else {
                eprint!("\r      ⏳ {stage}   ");
                let _ = std::io::stderr().flush();
            }
        }
    }

    fn clear_progress_line(&self) {
        if let Some(progress_host) = &self.progress_host {
            progress_host.set_message("");
        } else {
            eprint!(
                "\r                                                                              \
                 \r"
            );
        }
    }

    fn read_ffmpeg_error_detail(stderr_path: &Path) -> String {
        if !stderr_path.exists() {
            return String::new();
        }

        let stderr_content = match crate::infra::logging::read_bounded_diagnostic_file(stderr_path)
        {
            Ok(content) => content,
            Err(err) => {
                crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                    "explore_gpu_coarse",
                    format!(
                        "Failed to read GPU coarse-search stderr log at {}: {}",
                        stderr_path.display(),
                        err
                    ),
                );
                return format!(
                    "\n   FFmpeg stderr capture could not be read from {}: {err}",
                    stderr_path.display()
                );
            }
        };

        let error_lines: Vec<&str> = stderr_content
            .lines()
            .filter(|line| {
                line.contains("Error")
                    || line.contains("error")
                    || line.contains("Invalid")
                    || line.contains("failed")
            })
            .collect();

        if !error_lines.is_empty() {
            return format!("\n   FFmpeg error: {}", error_lines.join("\n   "));
        }

        let last_lines: Vec<&str> = stderr_content.lines().rev().take(3).collect();
        if last_lines.is_empty() {
            String::new()
        } else {
            format!(
                "\n   FFmpeg output: {}",
                last_lines
                    .into_iter()
                    .rev()
                    .collect::<Vec<_>>()
                    .join("\n   ")
            )
        }
    }

    fn cleanup_stderr_log(stderr_path: &Path, _phase: &str) {
        crate::media_conversion_gate::delivery_remove_file_or_audit(
            "gpu_coarse_stderr_log",
            stderr_path,
        );
    }

    fn wait_for_output_payload(&self) -> Result<crate::StrictPureMediaMeasurement> {
        let mut metadata_retry = 0_i32;
        let mut output_ready = false;
        let mut last_metadata_err = None;
        while metadata_retry < 5_i32 {
            match fs::metadata(self.output) {
                Ok(metadata) if metadata.len() > 0 => {
                    output_ready = true;
                    break;
                }
                Ok(_) => {}
                Err(err) => {
                    last_metadata_err = Some(err);
                }
            }
            metadata_retry += 1_i32;
            if metadata_retry < 5_i32 {
                std::thread::sleep(std::time::Duration::from_millis(150));
            }
        }

        if !output_ready {
            anyhow::bail!(
                "{} FFmpeg reported success but output is missing or empty: {}. metadata error: {}",
                crf_fail_tag(),
                self.output.display(),
                last_metadata_err
                    .as_ref()
                    .map_or_else(|| "not recorded".to_string(), ToString::to_string)
            );
        }

        crate::stream_size::measure_strict_pure_media(self.output).with_context(|| {
            format!(
                "Strict pure-media output measurement failed for {}",
                self.output.display()
            )
        })
    }
}

/// `FFmpeg` `-vf` prefix: keep frames in three windows (start / mid / end) and
/// reset PTS for encode.
#[must_use]
fn animated_exploration_three_segment_vf_prefix(dur: f64, ultimate_mode: bool) -> String {
    let segment_pct = if ultimate_mode {
        ANIMATED_IMAGE_EXPLORATION_SEGMENT_FRACTION_ULTIMATE
    } else {
        ANIMATED_IMAGE_EXPLORATION_SEGMENT_FRACTION
    };
    let start_end = dur * segment_pct;
    let mid_start = dur * (0.5_f64 - segment_pct / 2.0_f64);
    let mid_end = dur * (0.5_f64 + segment_pct / 2.0_f64);
    let tail_start = dur * (1.0_f64 - segment_pct);
    format!(
        "select='lt(t\\,{start_end:.3})+between(t\\,{mid_start:.3}\\,{mid_end:.3})+gte(t\\,\
         {tail_start:.3})',setpts=N/FRAME_RATE/TB"
    )
}

/// Prepends `prefix` to the filter chain after `-vf`, or builds `-vf prefix`
/// when no `-vf` pair exists.
#[must_use]
fn merge_vf_with_animated_exploration_prefix(vf_args: &[String], prefix: &str) -> Vec<String> {
    if vf_args.len() >= 2 && vf_args.first().is_some_and(|s| s == "-vf") {
        let Some(vf_chain) = vf_args.get(1) else {
            crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                "explore_gpu_vf",
                format!(
                    "Animated exploration vf merge: expected filter chain after -vf (len={})",
                    vf_args.len()
                ),
            );
            return vec!["-vf".to_string(), prefix.to_string()];
        };
        let merged = format!("{prefix},{vf_chain}");
        vec!["-vf".to_string(), merged]
    } else {
        vec!["-vf".to_string(), prefix.to_string()]
    }
}

// ======================================================================
//  CPU fine-tune session
// ----------------------------------------------------------------------
//  Former `cpu_fine_tune_from_gpu_boundary` was a 2.5k-line state machine.
//  It is now decomposed into an explicit `CpuFineTuneSession` where each
//  phase (boundary verification, compressed-path walk, uncompressed-path
//  exploration, Phase 4 refinement, Phase 5 preset upgrade, finalization)
//  owns its logic but shares progress/iteration state via the session.
// ======================================================================

/// Outcome of the GPU boundary verification phase.
/// Drives which of the two downstream search branches runs.
enum BoundaryOutcome {
    /// GPU boundary already produced a smaller file — walk downward
    /// from it to discover the quality wall.
    Compressed {
        gpu_size: u64,
        gpu_ssim: Option<f64>,
    },
    /// GPU boundary inflated the file — orbit upward to find any
    /// compression point before refining downward.
    Uncompressed { gpu_size: u64, gpu_pct: f64 },
}

#[allow(clippy::struct_excessive_bools)]
struct CpuFineTuneSession<'a> {
    // ---- Inputs (immutable) ----------------------------------------
    input: &'a Path,
    output: &'a Path,
    encoder: VideoEncoder,
    gpu_boundary_crf: f32,
    min_crf: f32,
    max_crf: f32,
    min_ssim: f64,
    duration: f32,
    preset: EncoderPreset,
    final_output_preset: EncoderPreset,
    ultimate_mode: bool,
    archive_mode: bool,
    is_gif_magic: bool,
    gpu_executed: bool,

    // ---- Derived from inputs (immutable) ---------------------------
    input_pure_media_size: u64,
    input_is_animated_image_like: bool,
    exploration_mode: AnimatedExplorationEncodeMode,

    // ---- Owned components ------------------------------------------
    fine_tune_encoder: FineTuneEncoder<'a>,
    cpu_progress: std::sync::Arc<crate::UnifiedProgressBar>,

    // ---- Mutable state threaded across phases ----------------------
    size_cache: CrfCache<u64>,
    iterations: u32,
    best_crf: Option<f32>,
    best_size: Option<u64>,
    rendered_candidate: Option<RenderedCandidate>,
    saved_locator: Option<Finalist>,
    finalist: Option<Finalist>,
    early_insight_triggered: bool,
    prefer_compat_ssim_mode: bool,
    tracking: &'a mut TrackingState,
}

impl<'a> CpuFineTuneSession<'a> {
    const STEP_UPWARD: f32 = 0.25;

    fn new(args: FineTuneArgs<'a>, tracking: &'a mut TrackingState) -> Result<Self> {
        let FineTuneArgs {
            input,
            input_size,
            input_pure_media_size,
            output,
            encoder,
            vf_args,
            gpu_boundary_crf,
            min_crf,
            max_crf,
            min_ssim,
            flags,
            archive_mode,
            max_threads,
            duration,
            probe_info,
            hdr_x265_params,
            preset,
            final_output_preset,
        } = args;

        let FineTuneFlags {
            features:
                FineTuneFeatures {
                    ultimate_mode,
                    apple_compat,
                    is_gif_magic,
                },
            gpu_executed,
        } = flags;

        // Image containers (AVIF, HEIC, GIF, WebP, …) have no audio streams.
        // Mapping all streams (-map 0) causes FFmpeg libx265 to fail with
        // "Not yet implemented in FFmpeg, patches welcome".
        let input_is_image = is_image_container(input);
        let stride = crf_stride(encoder);
        let max_key = CrfCache::<u64>::key(max_crf).context("Invalid maximum CRF")?;
        let max_crf = crf_value(max_key - max_key % stride);
        let gpu_boundary_crf = encoder_crf(encoder, gpu_boundary_crf).min(max_crf);
        let input_is_animated_image_like = is_animated_image_like_input(input, probe_info);

        let (pts_integrity, movie_clock) = crate::ffprobe_json::probe_frame_clock(input)?;
        if pts_integrity != crate::ffprobe_json::PtsIntegrity::Healthy {
            let msg = if pts_integrity == crate::ffprobe_json::PtsIntegrity::Broken {
                "Broken PTS input"
            } else {
                "Duplicate PTS input"
            };
            crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                "explore_gpu_integrity",
                format!("{msg}: {pts_integrity:?}, applying safety measures"),
            );
        }

        let use_animated_exploration_sampling = input_is_animated_image_like
            && duration > ANIMATED_IMAGE_EXPLORATION_SAMPLING_MIN_DURATION_SECS;
        if use_animated_exploration_sampling {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_STRATEGY,
                &format!(
                    "Long animated source ({duration:.1}s > \
                     {ANIMATED_IMAGE_EXPLORATION_SAMPLING_MIN_DURATION_SECS:.1}s): CPU CRF search \
                     uses 3-segment timeline sampling; one full-length encode follows before \
                     quality checks."
                )
            );
        }

        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_DETECTION,
            &format!(
                "Input pure media: {pure_size} (total file: {total_size}, container/metadata: {overhead})",
                pure_size = crate::modern_ui::format_size(input_pure_media_size),
                total_size = crate::modern_ui::format_size(input_size),
                overhead =
                    crate::modern_ui::format_size(input_size.saturating_sub(input_pure_media_size))
            )
        );

        let estimated_iterations = if ultimate_mode {
            let crf_range = max_crf - min_crf;
            let adaptive_walls = calculate_adaptive_max_walls(crf_range)?;
            u64::from(adaptive_walls + 10)
        } else {
            15
        };
        let cpu_progress = crate::UnifiedProgressBar::new_iteration(
            "[CPU] Fine-Tune",
            input_pure_media_size,
            estimated_iterations,
        );

        let audio_strategy = Self::resolve_audio_strategy(output, probe_info);

        let fine_tune_encoder = FineTuneEncoder {
            input,
            output,
            encoder,
            mux_metadata: crate::metadata::quicktime_mux_args(input, output),
            vf_args,
            max_threads,
            hdr_x265_params,
            probe_info,
            apple_compat,
            archive_mode,
            input_size: input_pure_media_size,
            duration,
            quality_mode: if ultimate_mode {
                FineTuneQualityMode::Ultimate
            } else {
                FineTuneQualityMode::Standard
            },
            stream_mapping: if input_is_image {
                StreamMappingMode::ImageOnly
            } else {
                StreamMappingMode::AllStreams
            },
            media_profile: super::EncodeMediaProfile {
                is_animated: input_is_animated_image_like,
                pts_integrity,
                movie_clock,
            },
            gif_source: if is_gif_magic {
                GifSourceProfile::GifMagic
            } else {
                GifSourceProfile::Other
            },
            sampling_profile: if use_animated_exploration_sampling {
                ExplorationSamplingProfile::SegmentedSearch
            } else {
                ExplorationSamplingProfile::FullTimeline
            },
            audio_strategy,
            progress_host: Some(cpu_progress.clone()),
        };

        let cpu_fine_tune_title = if ultimate_mode {
            "CPU Fine-Tune - Ultimate 3D Search"
        } else {
            "CPU Fine-Tune - Maximum SSIM Search"
        };
        let search_goal = if ultimate_mode {
            "Goal: Optimal Compression"
        } else {
            "Goal: Target Quality"
        };
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_2,
            &format!(
                "{cpu_fine_tune_title} ({encoder:?}) | Input: {input_sz} ({input_size} bytes) | \
                 {search_goal}",
                input_sz = crate::modern_ui::format_size(input_size)
            )
        );

        let exploration_mode = if use_animated_exploration_sampling {
            AnimatedExplorationEncodeMode::ExplorationSample
        } else {
            AnimatedExplorationEncodeMode::FullTimeline
        };

        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_2,
            &format!(
                "Initial encoder CRF {gpu_boundary_crf:.2}, precision {step:.2}",
                step = crf_value(crf_stride(encoder))
            )
        );

        Ok(Self {
            input,
            output,
            encoder,
            gpu_boundary_crf,
            min_crf,
            max_crf,
            min_ssim,
            duration,
            preset,
            final_output_preset,
            ultimate_mode,
            archive_mode,
            is_gif_magic,
            gpu_executed,
            input_pure_media_size,
            input_is_animated_image_like,
            exploration_mode,
            fine_tune_encoder,
            cpu_progress,
            size_cache: CrfCache::new(),
            iterations: 0,
            best_crf: None,
            best_size: None,
            rendered_candidate: None,
            saved_locator: None,
            finalist: None,
            early_insight_triggered: false,
            prefer_compat_ssim_mode: false,
            tracking,
        })
    }

    fn resolve_audio_strategy(
        output: &Path,
        probe_info: Option<&crate::ffprobe::FFprobeResult>,
    ) -> AudioTranscodeStrategy {
        let output_ext =
            crate::media_conversion_gate::path_extension_lowercase_or_empty_unchecked(output);
        let is_mov_mp4 = output_ext == "mov" || output_ext == "mp4" || output_ext == "m4v";
        if !is_mov_mp4 || probe_info.is_some_and(|info| !info.audio.present) {
            return AudioTranscodeStrategy::Copy;
        }

        let audio_codec = crate::media_conversion_gate::probe_ffprobe_codec_name_lowercase(
            probe_info.and_then(|info| info.audio.codec.as_deref()),
            "gpu coarse audio strategy",
        );
        let Some(audio_bitrate) =
            crate::media_conversion_gate::explore_gpu_coarse_audio_bitrate_optional(
                probe_info.and_then(|info| info.audio.bit_rate),
            )
        else {
            crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                "audio_bitrate_absent",
                "cannot classify audio encode without measured bit_rate; using Copy",
            );
            return AudioTranscodeStrategy::Copy;
        };

        let incompatible = audio_codec.contains("opus")
            || audio_codec.contains("vorbis")
            || audio_codec.contains("webm");
        let is_lossless = audio_codec.contains("flac")
            || audio_codec.contains("alac")
            || audio_codec.contains("pcm")
            || audio_codec.contains("wav");

        if !incompatible {
            AudioTranscodeStrategy::Copy
        } else if is_lossless || audio_bitrate > 256_000 {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_STRATEGY,
                &format!(
                    "High-quality audio detected ({rate}kbps {codec}), using ALAC (lossless)",
                    rate = audio_bitrate / 1000,
                    codec = audio_codec
                )
            );
            AudioTranscodeStrategy::Alac
        } else if audio_bitrate >= crate::constants::GPU_COARSE_SEARCH_DEFAULT_AUDIO_BITRATE {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_STRATEGY,
                &format!(
                    "Medium-quality audio ({rate}kbps {codec}), using AAC 256k",
                    rate = audio_bitrate / 1000,
                    codec = audio_codec
                )
            );
            AudioTranscodeStrategy::AacHigh
        } else {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_STRATEGY,
                &format!(
                    "Audio codec '{audio_codec}' incompatible with {ext}, using AAC 192k",
                    ext = output_ext.to_uppercase()
                )
            );
            AudioTranscodeStrategy::AacMedium
        }
    }

    fn encode_cached(&mut self, crf: f32) -> Result<u64> {
        let crf = encoder_crf(self.encoder, crf);
        if let Some(&size) = self.size_cache.get(crf)
            && candidate_is_materialized(
                self.rendered_candidate,
                crf,
                self.exploration_mode,
                self.preset,
            )
        {
            return Ok(size);
        }
        let size = self.encode_full(crf, self.exploration_mode, self.preset, "probe")?;
        self.size_cache.insert(crf, size);
        self.iterations += 1;
        self.cpu_progress.inc_iteration(crf, size, None);
        Ok(size)
    }

    fn pure_media_size_pct(&self, size: u64) -> f64 {
        super::calc_change_pct_for_input_size(self.input_pure_media_size, size)
    }

    const fn candidate_fits(&self, size: u64) -> bool {
        SizePolicy::SEARCH_TARGET.fits(size, self.input_pure_media_size)
    }

    fn encode_full(
        &mut self,
        crf: f32,
        mode: AnimatedExplorationEncodeMode,
        preset: EncoderPreset,
        phase: &'static str,
    ) -> Result<u64> {
        let previous = self.rendered_candidate.filter(|prior| {
            !self.input_is_animated_image_like
                && mode == AnimatedExplorationEncodeMode::FullTimeline
                && preset == self.final_output_preset
                && prior.mode == mode
                && prior.preset == preset
                && prior.crf > crf
                && self.candidate_fits(prior.payload)
        });
        let saved = previous.and_then(|product| Finalist::retain(self.output, product));
        let trial = self.fine_tune_encoder.render(crf, mode, preset, phase)?;
        let size = self.measure_candidate(trial, crf, mode, preset)?;
        // In ultimate mode a failed size probe can displace the exact Phase 5
        // starting product. Keep it separate from the finalist comparison.
        if self.candidate_fits(size) {
            if let Some(candidate) = saved.or_else(|| self.saved_locator.take()) {
                self.keep_finalist(candidate);
            }
        } else if self.ultimate_mode && saved.is_some() {
            self.saved_locator = saved;
        }
        Ok(size)
    }

    fn keep_finalist(&mut self, candidate: Finalist) {
        // Normally the displaced product is the nearest fitting neighbor.
        // Preserve a measured inversion (lower CRF *and* smaller payload)
        // for independent verification instead of assuming a monotonic curve.
        if self.rendered_candidate.is_some_and(|current| {
            candidate
                .product
                .matches(current.crf, current.mode, current.preset)
        }) || self.finalist.as_ref().is_some_and(|old| {
            old.product.crf < candidate.product.crf
                && old.product.payload < candidate.product.payload
        }) {
            return;
        }
        self.finalist = Some(candidate);
    }

    fn measure_candidate(
        &mut self,
        trial: Trial,
        crf: f32,
        mode: AnimatedExplorationEncodeMode,
        preset: EncoderPreset,
    ) -> Result<u64> {
        let payload = match self.fine_tune_encoder.wait_for_output_payload() {
            Ok(payload) => payload,
            Err(error) => {
                let _ = trial.finish(None, "payload", "verification_failed");
                return Err(error);
            }
        };
        let size = payload.pure_media_size();
        let reason = if requires_final_domain_calibration(
            self.encoder,
            preset,
            mode,
            self.final_output_preset,
            AnimatedExplorationEncodeMode::FullTimeline,
        ) {
            "tested"
        } else if self.candidate_fits(size) {
            "fits"
        } else {
            "oversize"
        };
        self.rendered_candidate = Some(RenderedCandidate {
            crf,
            payload: size,
            audio_bytes: payload.audio_packet_bytes,
            mode,
            preset,
            trial: trial.finish(Some(size), "payload", reason),
        });
        Ok(size)
    }

    fn current_trial(&self) -> trace::Id {
        self.rendered_candidate
            .map_or_else(trace::Id::default, |product| product.trial)
    }

    fn probe_quality_pair(&self) -> Result<super::ssim_calculator::QualityPair> {
        let probe = super::ssim_calculator::quality_pair(self.input, self.output, 6)?;
        record_quality_pair(self.current_trial(), &probe);
        Ok((probe.mean, probe.chroma))
    }

    fn calculate_ssim_quick(&mut self) -> anyhow::Result<Option<f64>> {
        let ssim = self.measure_ssim_quick()?;
        self.current_trial().score(Scores {
            ssim,
            ..Scores::default()
        });
        Ok(ssim)
    }

    fn measure_ssim_quick(&mut self) -> anyhow::Result<Option<f64>> {
        // For GIF/WebP/AVIF/HEIC-like sources, once quick SSIM fails once,
        // switch to robust SSIM-All path for stable baseline/iteration metrics.
        if self.prefer_compat_ssim_mode {
            return Ok(calculate_ssim_all(self.input, self.output)?.map(|(_, _, _, all)| all));
        }

        for filter in super::stream_analysis::quick_ssim_filters() {
            let ssim_output = crate::ffmpeg_builder::FfmpegBuilder::new()
                .arg("-xerror")
                .input(self.input)
                .input(self.output)
                .arg("-lavfi")
                .arg(filter)
                .arg("-f")
                .arg("null")
                .arg("-an")
                .output_pipe()
                .build()
                .output();

            match ssim_output {
                Ok(out) if out.status.success() => {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    if let Some(line) = stderr.lines().find(|l| l.contains("All:"))
                        && let Some(all_pos) = line.find("All:")
                    {
                        let after_all = &line[all_pos + 4..];
                        if let Some(ssim) =
                            crate::video_explorer::precision::parse_explore_ssim_metric_token(
                                after_all,
                            )
                            .map_err(|err| {
                                anyhow::anyhow!("failed to parse quick SSIM metric token: {err}")
                            })?
                        {
                            return Ok(Some(ssim));
                        }
                    }
                }
                Ok(_) => {}
                Err(err) => {
                    crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                        "explore_gpu_ssim",
                        format!("quick SSIM command failed to start: {err}"),
                    );
                }
            }
        }

        if self.input_is_animated_image_like {
            let compat_ssim =
                calculate_ssim_all(self.input, self.output)?.map(|(_, _, _, all)| all);
            if compat_ssim.is_some() {
                self.prefer_compat_ssim_mode = true;
            }
            return Ok(compat_ssim);
        }

        Ok(None)
    }

    fn search(&mut self) -> Result<(f32, u64)> {
        // Small movies are cheap to encode. Refine directly in the final preset
        // rather than running a second, non-transferable preset search.
        if self.ultimate_mode
            && !self.input_is_animated_image_like
            && self.fine_tune_encoder.probe_info.is_some_and(|p| {
                super::ssim_calculator::small_movie_guard_supported(p.width, p.height)
            })
        {
            let crf = encoder_crf(self.encoder, self.gpu_boundary_crf).min(self.max_crf);
            let size = self.encode_final_domain(crf)?;
            return self.run_phase5(crf, size, true, PHASE5_MAX_TOTAL_ATTEMPTS * 2);
        }
        let outcome = self.verify_boundary()?;
        match outcome {
            BoundaryOutcome::Compressed { gpu_size, gpu_ssim } => {
                self.search_compressed_path(gpu_size, gpu_ssim)?;
            }
            BoundaryOutcome::Uncompressed { gpu_size, gpu_pct } => {
                self.search_uncompressed_path(gpu_size, gpu_pct)?;
            }
        }

        self.run_phase4_refinement()?;
        let (final_crf, final_pure_media_size, run_phase5) = self.prepare_final_settlement()?;
        self.run_phase5(
            final_crf,
            final_pure_media_size,
            run_phase5,
            PHASE5_MAX_TOTAL_ATTEMPTS,
        )
    }

    fn verify_boundary(&mut self) -> Result<BoundaryOutcome> {
        let boundary_label = if self.gpu_executed {
            "GPU boundary"
        } else {
            "initial boundary"
        };
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_1,
            &format!("Verify {boundary_label}")
        );

        let gpu_boundary_crf = self.gpu_boundary_crf;
        let gpu_size = self.encode_cached(gpu_boundary_crf).map_err(|e| {
            crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                "explore_gpu_crf",
                format!("Boundary verification failed at CRF {gpu_boundary_crf:.2}: {e}"),
            );
            e
        })?;
        let gpu_pct = self.pure_media_size_pct(gpu_size);
        let gpu_ssim = if self.ultimate_mode {
            None
        } else {
            self.calculate_ssim_quick()?
        };

        if !self.candidate_fits(gpu_size) {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_1,
                &format!("[CPU] CRF {gpu_boundary_crf:<5.2} {gpu_pct:6.1}% (size target missed)")
            );
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_2,
                crate::infra::static_logs::messages::MSG_PHASE_2_UPWARD
            );
            return Ok(BoundaryOutcome::Uncompressed { gpu_size, gpu_pct });
        }

        self.best_crf = Some(gpu_boundary_crf);
        self.best_size = Some(gpu_size);

        let mut gpu_ultimate_metrics_str = String::new();
        if self.ultimate_mode {
            let (vmaf, psnr_uv) = self.probe_quality_pair()?;
            if let (Some(v), Some((u, v_score))) = (vmaf, psnr_uv) {
                let chroma_avg = f64::midpoint(u, v_score);
                gpu_ultimate_metrics_str = format!("VMAF:{v:.2} UV:{chroma_avg:.2}");
                self.tracking.best_vmaf = Some(v);
                self.tracking.best_psnr_uv = Some((u, v_score));
            }
        }

        let metrics_display = if self.ultimate_mode && !gpu_ultimate_metrics_str.is_empty() {
            format!(" │ {gpu_ultimate_metrics_str}")
        } else if let Some(s) = gpu_ssim {
            format!(" │ SSIM:{s:.4}")
        } else {
            String::new()
        };

        let source_label = if self.gpu_executed {
            "[GPU]"
        } else {
            "[Initial]"
        };
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_1,
            &format!(
                "{} {source_label} CRF {gpu_boundary_crf:<5.2} {gpu_pct:6.1}% {metrics_display} {}",
                crf_pass_prefix(),
                crf_pass_tag()
            )
        );
        let phase2_title = if self.ultimate_mode {
            crate::infra::static_logs::messages::MSG_PHASE_2_ULTIMATE
        } else {
            crate::infra::static_logs::messages::MSG_PHASE_2_SSIM
        };
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_2,
            phase2_title
        );
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_2,
            crate::infra::static_logs::messages::MSG_PHASE_2_STRATEGY
        );

        Ok(BoundaryOutcome::Compressed { gpu_size, gpu_ssim })
    }

    fn search_compressed_path(&mut self, gpu_size: u64, gpu_ssim: Option<f64>) -> Result<()> {
        let gpu_boundary_crf = self.gpu_boundary_crf;
        let search_floor = if self.ultimate_mode {
            0.0
        } else {
            self.min_crf
        };
        let crf_range = gpu_boundary_crf - search_floor;

        let initial_step = (crf_range / 1.5).clamp(8.0, 25.0);
        let max_wall_hits = if self.duration >= VERY_LONG_VIDEO_THRESHOLD_SECS {
            6
        } else if self.duration >= LONG_VIDEO_THRESHOLD_SECS {
            8
        } else if self.ultimate_mode {
            calculate_adaptive_max_walls(crf_range)?
        } else {
            NORMAL_MAX_WALL_HITS
        };

        let required_zero_gains = calculate_zero_gains_for_duration_and_range(
            self.duration,
            crf_range,
            self.ultimate_mode,
        )?;

        let max_iterations_for_video = if self.ultimate_mode {
            500
        } else {
            calculate_max_iterations_for_duration(self.duration, self.ultimate_mode)
        };

        if self.ultimate_mode {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_2,
                "ULTIMATE MODE: searching until 3D quality plateau / domain wall"
            );
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_2,
                &format!("CRF range: {crf_range:.1} → Adaptive max walls: {max_wall_hits}")
            );
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_2,
                &format!(
                    "3D plateau patience: {required_zero_gains} consecutive fine-step \
                     non-improvements"
                )
            );
        } else {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_2,
                &format!(
                    "CRF range: {crf_range:.1} → Initial step: {initial_step:.1} (v6.2 curve \
                     model)"
                )
            );
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_2,
                &format!(
                    "Strategy: Aggressive curve decay (step × 0.4 per wall hit, max \
                     {max_wall_hits} hits)"
                )
            );
        }

        let mut current_step = if self.is_gif_magic && gpu_boundary_crf < 0.1 {
            1.0_f32
        } else {
            initial_step
        };
        let mut wall_hits: u32 = 0;

        let mut cursor = gpu_boundary_crf;

        let mut last_good_crf = gpu_boundary_crf;
        let mut last_good_size = gpu_size;
        let mut last_good_ssim = gpu_ssim;

        let mut consecutive_zero_gains: u32 = 0;
        let mut failure_credibility: f64 = 0.0;
        let mut quality_wall_hit = false;
        let mut domain_wall_hit = false;

        if self.duration >= LONG_VIDEO_THRESHOLD_SECS {
            let long_video_strategy = if self.ultimate_mode {
                "searching until 3D quality plateau stabilizes"
            } else {
                "searching until SSIM saturates"
            };
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_2,
                &format!(
                    "Long video ({min:.1} min) - {long_video_strategy}",
                    min = self.duration / 60.0
                )
            );
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_2,
                &format!(
                    "Fallback limit: {max_iterations_for_video} (emergency only), Max walls: \
                     {max_wall_hits}, Zero-gains: {required_zero_gains}"
                )
            );
        }

        let mut last_logged_int_crf =
            crate::numeric_cast::f32_to_i32_strict(gpu_boundary_crf.floor(), "milestone_crf");
        if let Some(log_crf) = last_logged_int_crf {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_STRATEGY,
                &format!("Entering CRF {log_crf}.x zone")
            );
        }

        while self.iterations < max_iterations_for_video
            && let Some(test_crf) = lower_crf(self.encoder, cursor, current_step, search_floor)
        {
            cursor = test_crf;
            let current_int_crf =
                crate::numeric_cast::f32_to_i32_strict(test_crf.floor(), "current_crf");
            if current_int_crf != last_logged_int_crf {
                last_logged_int_crf = current_int_crf;
                if let Some(log_crf) = last_logged_int_crf {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_STRATEGY,
                        &format!("Entering CRF {log_crf}.x zone")
                    );
                }
            }
            if (test_crf - 0.0).abs() < 0.001
                && self.duration > HEAVY_VIDEO_THRESHOLD_SECS
                && self.tracking.best_vmaf.is_none_or(|c| c >= 5.0_f64)
            {
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_STRATEGY,
                    &format!(
                        "Heavy video ({min:.1} min): skipping CRF 0.00 probe as no high-quality \
                         success (< 5.0) confirmed yet",
                        min = self.duration / 60.0
                    )
                );
                break;
            }

            if self.size_cache.contains_key(test_crf) {
                continue;
            }

            let size = self.encode_cached(test_crf)?;
            let pure_media_size_pct = self.pure_media_size_pct(size);
            let current_ssim_opt = if self.ultimate_mode {
                None
            } else {
                self.calculate_ssim_quick()?
            };

            let is_effectively_compressed = self.candidate_fits(size);

            if is_effectively_compressed {
                let prev_ssim_opt = last_good_ssim;
                last_good_crf = test_crf;
                last_good_size = size;
                last_good_ssim = current_ssim_opt;
                self.best_crf = Some(test_crf);
                self.best_size = Some(size);

                let should_stop = if self.ultimate_mode {
                    let mut ultimate_metrics_str = String::new();
                    let mut quality_plateau = false;
                    let mut metrics_measured = false;

                    let (vmaf, psnr_uv) = self.probe_quality_pair()?;

                    if let (Some(v), Some((u, v_score))) = (vmaf, psnr_uv) {
                        metrics_measured = true;
                        let chroma_avg = f64::midpoint(u, v_score);
                        let prev_best_vmaf_opt = self.tracking.best_vmaf;
                        let prev_best_psnr_opt =
                            self.tracking.best_psnr_uv.map(|(u, v)| f64::midpoint(u, v));
                        let vmaf_improved = prev_best_vmaf_opt.is_none_or(|prev| v > prev);
                        let psnr_improved = prev_best_psnr_opt.is_none_or(|prev| chroma_avg > prev);

                        ultimate_metrics_str = format!("VMAF:{v:.2} UV:{chroma_avg:.2}");

                        if vmaf_improved {
                            self.tracking.best_vmaf = Some(v);
                        }
                        if psnr_improved {
                            self.tracking.best_psnr_uv = Some((u, v_score));
                        }

                        if !vmaf_improved && !psnr_improved {
                            failure_credibility += 1.0_f64;
                            if failure_credibility >= 3.0_f64 {
                                crate::log_info!(
                                    crate::infra::static_logs::messages::LABEL_PHASE_2,
                                    "No quality gain across three probes. Ending coarse search."
                                );
                                self.early_insight_triggered = true;
                                break;
                            }
                        } else {
                            failure_credibility = 0.0_f64;
                        }

                        quality_plateau = (v
                            > crate::constants::EXPLORATION_GPU_QUALITY_PLATEAU_VMAF_HINT
                            || chroma_avg
                                > crate::constants::EXPLORATION_GPU_QUALITY_PLATEAU_PSNR_UV_HINT)
                            && !vmaf_improved
                            && !psnr_improved;
                    }

                    if current_step <= crate::constants::EXPLORATION_MIN_STEP + 0.01 {
                        if quality_plateau {
                            consecutive_zero_gains += 1;
                        } else {
                            consecutive_zero_gains = 0;
                        }
                    }

                    let quality_wall_triggered = metrics_measured
                        && current_step <= crate::constants::EXPLORATION_MIN_STEP + 0.01
                        && consecutive_zero_gains >= required_zero_gains;

                    if quality_wall_triggered {
                        let Some(vmaf_metric) = self.tracking.best_vmaf else {
                            crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                                "explore_gpu_quality",
                                "VMAF not measured at quality wall",
                            );
                            bail!("Quality wall hit but VMAF not measured");
                        };
                        let psnr_uv_min_channel = if let Some((u, v)) = self.tracking.best_psnr_uv {
                            u.min(v)
                        } else {
                            crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                                "explore_gpu_quality",
                                "PSNR UV not measured at quality wall",
                            );
                            bail!("Quality wall hit but PSNR UV not measured");
                        };

                        let vmaf_floor =
                            crate::media_conversion_gate::explore_adaptive_vmaf_y_floor_optional(
                                self.tracking.best_vmaf,
                            );
                        let psnr_floor =
                            crate::media_conversion_gate::explore_adaptive_psnr_uv_floor_optional(
                                self.tracking.best_psnr_uv,
                            );
                        let not_credible =
                            if let (Some(vf), Some((uf, vf2))) = (vmaf_floor, psnr_floor) {
                                vmaf_metric < vf || psnr_uv_min_channel < uf.min(vf2)
                            } else {
                                crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                                    "explore_gpu_quality",
                                    format!(
                                        "QUALITY WALL: VMAF:{vmaf_metric:.2} \
                                         UV:{psnr_uv_min_channel:.2} but search baseline absent; \
                                         refusing sanity-floor credibility check"
                                    ),
                                );
                                false
                            };
                        if not_credible {
                            crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                                "explore_gpu_quality",
                                format!(
                                    "QUALITY CEILING HIT (NOT CREDIBLE): Saturated at \
                                     VMAF:{vmaf_metric:.2}, UV:{psnr_uv_min_channel:.2}. Below \
                                     adaptive floor from search baseline. Aborting."
                                ),
                            );
                            quality_wall_hit = true;
                            break;
                        }
                    }

                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_2,
                        &format!(
                            "{} [CPU] CRF {test_crf:<5.2} {pure_media_size_pct:6.1}% \
                             {metrics_display}{sat_status}",
                            crf_pass_prefix(),
                            metrics_display = if ultimate_metrics_str.is_empty() {
                                "N/A"
                            } else {
                                &ultimate_metrics_str
                            },
                            sat_status = if consecutive_zero_gains > 0
                                && current_step <= crate::constants::EXPLORATION_MIN_STEP + 0.01
                            {
                                format!(" [SAT:{consecutive_zero_gains}/{required_zero_gains}]")
                            } else {
                                String::new()
                            }
                        )
                    );

                    if quality_wall_triggered {
                        quality_wall_hit = true;
                    }
                    quality_wall_triggered
                } else if let (Some(current_ssim), Some(prev_ssim)) =
                    (current_ssim_opt, prev_ssim_opt)
                {
                    let ssim_gain = current_ssim - prev_ssim;

                    if current_step <= crate::constants::EXPLORATION_MIN_STEP + 0.01 {
                        if ssim_gain.abs() < crate::constants::EXPLORATION_ZERO_GAIN_THRESHOLD {
                            consecutive_zero_gains += 1;
                        } else {
                            consecutive_zero_gains = 0;
                        }
                    }

                    let quality_wall_triggered = current_step
                        <= crate::constants::EXPLORATION_MIN_STEP + 0.01
                        && consecutive_zero_gains >= required_zero_gains;

                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_2,
                        &format!(
                            "{} [CPU] CRF {test_crf:<5.2} {pure_media_size_pct:6.1}% │ \
                             SSIM:{current_ssim:.4} Δ{ssim_gain:+.4}{sat_status}",
                            crf_pass_prefix(),
                            sat_status = if consecutive_zero_gains > 0
                                && current_step <= crate::constants::EXPLORATION_MIN_STEP + 0.01
                            {
                                format!(" [SAT:{consecutive_zero_gains}/{required_zero_gains}]")
                            } else {
                                String::new()
                            }
                        )
                    );

                    if quality_wall_triggered {
                        quality_wall_hit = true;
                    }
                    quality_wall_triggered
                } else if let Some(current_ssim) = current_ssim_opt {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_2,
                        &format!(
                            "{} [CPU] CRF {test_crf:<5.2} {pure_media_size_pct:6.1}% │ \
                             SSIM:{current_ssim:.4}",
                            crf_pass_prefix()
                        )
                    );
                    false
                } else {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_2,
                        &format!(
                            "{} [CPU] CRF {test_crf:<5.2} {pure_media_size_pct:6.1}%",
                            crf_pass_prefix()
                        )
                    );
                    false
                };

                if should_stop {
                    if self.ultimate_mode {
                        domain_wall_hit = true;
                        let msg = if consecutive_zero_gains >= required_zero_gains {
                            format!(
                                "3D quality plateau after {consecutive_zero_gains} consecutive \
                                 fine-step non-improvements"
                            )
                        } else {
                            "VMAF(Y) + PSNR(UV) absolute quality ceiling reached".to_string()
                        };
                        crate::log_info!(
                            crate::infra::static_logs::messages::LABEL_PHASE_2,
                            &format!("[CPU] DOMAIN WALL HIT: {msg}")
                        );
                    } else {
                        crate::log_info!(
                            crate::infra::static_logs::messages::LABEL_PHASE_2,
                            &format!(
                                "[CPU] QUALITY WALL HIT: SSIM saturated after \
                                 {consecutive_zero_gains} consecutive zero-gains"
                            )
                        );
                    }
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_2,
                        &format!(
                            "Final: CRF {test_crf:.2}, compression {pure_media_size_pct:+.1}%, \
                             iterations {iter}",
                            iter = self.iterations
                        )
                    );
                    break;
                }
            } else {
                wall_hits += 1;

                let curve_step = initial_step
                    * crate::constants::EXPLORATION_DECAY_FACTOR
                        .powi(crate::numeric_cast::u32_to_i32_sat(wall_hits));
                let new_step = if curve_step < 1.0 {
                    crate::constants::EXPLORATION_MIN_STEP
                } else {
                    curve_step
                };

                let decay_val = crate::constants::EXPLORATION_DECAY_FACTOR;
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_2,
                    &format!(
                        "{} [CPU] CRF {test_crf:<5.2} {pure_media_size_pct:6.1}% │ {} WALL HIT \
                         #{wall_hits} (Backtrack: {current_step:.2} → {new_step:.2} {phase_info})",
                        crf_fail_prefix(),
                        crf_fail_tag(),
                        phase_info = if wall_hits == 1 {
                            format!("decay ×{decay_val:.1}")
                        } else if new_step <= crate::constants::EXPLORATION_MIN_STEP + 0.01 {
                            "→ FINE TUNING".to_string()
                        } else {
                            format!("decay ×{decay_val:.1}^{wall_hits}")
                        }
                    )
                );

                if current_step <= crate::constants::EXPLORATION_MIN_STEP + 0.01
                    && new_step <= crate::constants::EXPLORATION_MIN_STEP + 0.01
                {
                    if self.ultimate_mode {
                        crate::log_info!(
                            crate::infra::static_logs::messages::LABEL_PHASE_2,
                            "[CPU] Size limit reached at the minimum coarse step. Continuing to refinement."
                        );
                        break;
                    }
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_2,
                        "[CPU] 🧱 Minimum step reached and hit capacity wall. Stopping \
                         exploration."
                    );
                    break;
                }

                if wall_hits >= max_wall_hits {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_2,
                        &format!(
                            "[CPU] Adaptive wall limit ({max_wall_hits}) reached. Stopping at \
                             best CRF {last_good_crf:.2}"
                        )
                    );
                    break;
                }

                current_step = new_step;
                cursor = last_good_crf;
            }
        }

        if domain_wall_hit || quality_wall_hit {
            if self.best_crf.is_none_or(|c| c > last_good_crf) {
                self.best_crf = Some(last_good_crf);
                self.best_size = Some(last_good_size);
            }
        } else if wall_hits > 0 {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_2,
                &format!("[CPU] Size wall hit: overshoot at CRF < {last_good_crf:.2}")
            );
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_2,
                &format!(
                    "Final: CRF {last_good_crf:.2}, iterations {iter}",
                    iter = self.iterations
                )
            );
        } else if last_good_crf <= search_floor {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_2,
                &format!(
                    "[CPU] Search floor CRF {last_good_crf:.2} fits the size target. Final checks pending."
                )
            );
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_2,
                &format!(
                    "Final: CRF {last_good_crf:.2}, iterations {iter}",
                    iter = self.iterations
                )
            );

            if self.best_crf.is_none_or(|c| c > last_good_crf) {
                self.best_crf = Some(last_good_crf);
                self.best_size = Some(last_good_size);
            }
        }

        Ok(())
    }

    fn search_uncompressed_path(&mut self, gpu_size: u64, gpu_pct: f64) -> Result<()> {
        let gpu_boundary_crf = self.gpu_boundary_crf;
        let max_crf = self.max_crf;

        let mut current_step = Self::STEP_UPWARD;
        let mut stagnation_count = 0u32;
        let mut backtrack_count = 0u32;
        let mut last_size_pct = gpu_pct;
        let mut test_crf = gpu_boundary_crf + current_step;
        let mut search_cadence = UpwardSearchCadence::Adaptive;
        let mut found_compress_point = false;
        let mut failure_credibility = 0.0_f64;
        let mut best_tested_crf = gpu_boundary_crf;
        let mut best_tested_size = gpu_size;

        let mut feedback = UpwardSearchFeedback {
            size_stagnation_count: 0,
            upward_iteration_count: 0,
        };

        // Bi-directional Pivot / Reverse Exploration: when the initial probe failed by
        // a wide margin, orbit to the ceiling first to see if compression is
        // possible at all.
        if gpu_boundary_crf < 5.0 && gpu_pct > 3.0_f64 {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_STRATEGY,
                &format!(
                    "Bi-directional Pivot: CRF {gpu_boundary_crf:.2} too large ({gpu_pct:.1}%), \
                     probing ceiling CRF {max_crf:.2}..."
                )
            );

            let ceiling_size = self.encode_cached(max_crf)?;
            let ceiling_pct = self.pure_media_size_pct(ceiling_size);

            if ceiling_pct >= 0.0_f64 {
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_2,
                    &format!("No size reduction at maximum CRF {max_crf:.2} ({ceiling_pct:+.1}%).")
                );
                self.best_crf = Some(max_crf);
                self.best_size = Some(ceiling_size);
                self.early_insight_triggered = true;
            } else {
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_2,
                    &format!(
                        "Ceiling hit! Space [0.0, {max_crf:.2}] is compressible. Starting search \
                         from mid-point..."
                    )
                );
                // Mid-Jump Pivot: record the ceiling as a fallback, then jump to a more useful
                // starting CRF to avoid walking from 0 upwards step-by-step.
                self.best_crf = Some(max_crf);
                self.best_size = Some(ceiling_size);
                test_crf = 12.0_f32;
            }
        }

        let max_iterations_for_video = if self.ultimate_mode {
            500
        } else {
            calculate_max_iterations_for_duration(self.duration, self.ultimate_mode)
        };

        while test_crf <= max_crf
            && self.iterations < max_iterations_for_video
            && !self.early_insight_triggered
        {
            let size = self.encode_cached(test_crf)?;
            feedback.upward_iteration_count += 1;

            let pure_media_size_pct = self.pure_media_size_pct(size);

            if pure_media_size_pct < 0.0_f64 {
                found_compress_point = true;
                best_tested_crf = test_crf;
                best_tested_size = size;
                self.best_crf = Some(test_crf);
                self.best_size = Some(size);
                break;
            }

            let size_delta = (pure_media_size_pct - last_size_pct).abs();

            // Size stagnation past the lossless deadzone or sustained upward iteration requests
            // a measured ceiling pivot before any downward sweep.
            if size_delta < 0.5_f64 {
                if test_crf > 12.0 {
                    feedback.size_stagnation_count += 1;
                }
            } else {
                feedback.size_stagnation_count = 0;
            }

            if feedback.size_stagnation_count >= UPWARD_SIZE_STAGNATION_THRESHOLD
                || (feedback.upward_iteration_count >= UPWARD_DIRECTION_SWITCH_LIMIT
                    && test_crf > 20.0)
            {
                let trigger_reason =
                    if feedback.size_stagnation_count >= UPWARD_SIZE_STAGNATION_THRESHOLD {
                        format!("size stagnation ({})", feedback.size_stagnation_count)
                    } else {
                        format!("iteration limit ({})", feedback.upward_iteration_count)
                    };

                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_STRATEGY,
                    &format!(
                        "Search Direction Switch: {trigger_reason} reached. Probing ceiling CRF \
                         {max_crf:.2} before downward search."
                    )
                );

                let ceiling_size = self.encode_cached(max_crf)?;
                if ceiling_size < best_tested_size {
                    best_tested_crf = max_crf;
                    best_tested_size = ceiling_size;
                }
                if self.candidate_fits(ceiling_size) {
                    found_compress_point = true;
                    self.best_crf = Some(max_crf);
                    self.best_size = Some(ceiling_size);
                } else {
                    crate::log_detail!(
                        "Direction switch probe at CRF {max_crf:.2} did not reduce size."
                    );
                }
                break;
            }

            if search_cadence == UpwardSearchCadence::Adaptive {
                if size_delta < 0.1_f64 && pure_media_size_pct > 100.0_f64 {
                    stagnation_count += 1;

                    if test_crf < 15.0 && size_delta < 0.02_f64 && stagnation_count >= 2 {
                        let jump_step = (20.0 - test_crf).max(8.0);
                        crate::log_info!(
                            crate::infra::static_logs::messages::LABEL_STRATEGY,
                            &format!(
                                "Deadzone Burst: jumping {jump_step:.1} units to escape the \
                                 lossless plateau..."
                            )
                        );
                        current_step = jump_step;
                        stagnation_count = 0;
                    } else if stagnation_count >= 2 {
                        let old_step = current_step;
                        current_step = (current_step * 2.0).min(5.0);
                        if current_step > old_step {
                            crate::log_info!(
                                crate::infra::static_logs::messages::LABEL_PHASE_2,
                                &format!(
                                    "Search Accelerated (step: {old_step:.2} → {current_step:.2})"
                                )
                            );
                        }
                    }

                    if stagnation_count >= 6 && pure_media_size_pct > 110.0_f64 && test_crf > 30.0 {
                        crate::log_info!(
                            crate::infra::static_logs::messages::LABEL_PHASE_2,
                            "Size reduction stalled. Ending coarse search."
                        );
                        if self.best_crf.is_none() {
                            self.best_crf = Some(best_tested_crf);
                            self.best_size = Some(best_tested_size);
                        }
                        self.early_insight_triggered = true;
                        break;
                    }
                } else if size_delta > 2.5_f64 && pure_media_size_pct < 110.0_f64 {
                    if current_step > Self::STEP_UPWARD {
                        let jog_step = crate::constants::EXPLORATION_UPWARD_JOG_MIN_STEP
                            .max(Self::STEP_UPWARD);
                        if current_step > jog_step + f32::EPSILON {
                            crate::log_info!(
                                crate::infra::static_logs::messages::LABEL_PHASE_2,
                                &format!(
                                    "Search Decelerating (slope Δ{size_delta:.1} detected, step: \
                                     {current_step:.2} → {jog_step:.2}, entering jog)"
                                )
                            );
                            current_step = jog_step;
                            search_cadence = UpwardSearchCadence::Jogging;
                        } else {
                            crate::log_info!(
                                crate::infra::static_logs::messages::LABEL_PHASE_2,
                                &format!(
                                    "Search Decelerating (slope Δ{size_delta:.1} detected, step: \
                                     {current_step:.2} → {step_up:.2}, entering pause)",
                                    step_up = Self::STEP_UPWARD
                                )
                            );
                            current_step = Self::STEP_UPWARD;
                            search_cadence = UpwardSearchCadence::Paused;
                        }
                    }
                    stagnation_count = 0;
                } else {
                    stagnation_count = 0;
                }
            }

            if size < best_tested_size {
                best_tested_crf = test_crf;
                best_tested_size = size;
            }

            let is_effectively_compressed = self.candidate_fits(size);

            // Ultimate Mode: Insight-Based Credibility Check (Sticky). Only run expensive
            // VMAF/PSNR when we are somewhat close to compression to avoid process
            // exhaustion.
            if self.ultimate_mode
                && !is_effectively_compressed
                && (pure_media_size_pct < 120.0_f64 || self.iterations < 2)
            {
                let (vmaf, psnr_uv) = self.probe_quality_pair()?;

                if let (Some(v), Some((u, v_score))) = (vmaf, psnr_uv) {
                    let chroma_avg = f64::midpoint(u, v_score);

                    let prev_best_vmaf_opt = self.tracking.best_vmaf;
                    let prev_best_psnr_opt =
                        self.tracking.best_psnr_uv.map(|(u, v)| f64::midpoint(u, v));

                    let vmaf_improved = prev_best_vmaf_opt.is_none_or(|prev| v > prev);
                    let psnr_improved = prev_best_psnr_opt.is_none_or(|prev| chroma_avg > prev);
                    let improvement_indicator = if vmaf_improved || psnr_improved {
                        "↑"
                    } else {
                        "→"
                    };
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_2,
                        &format!(
                            "{} [CPU] CRF {test_crf:<5.2} {pure_media_size_pct:6.1}% │ VMAF:{v:.2} \
                             UV:{chroma_avg:.2} ({failure_credibility:.1}/3.0 \
                             {improvement_indicator})",
                            crf_fail_prefix(),
                        )
                    );

                    if vmaf_improved {
                        self.tracking.best_vmaf = Some(v);
                    }
                    if psnr_improved {
                        self.tracking.best_psnr_uv = Some((u, v_score));
                    }

                    if !vmaf_improved && !psnr_improved {
                        failure_credibility += 1.0_f64;
                        if failure_credibility >= 3.0_f64 {
                            crate::log_info!(
                                crate::infra::static_logs::messages::LABEL_PHASE_2,
                                "No quality gain across three probes. Ending coarse search."
                            );
                            if self.best_crf.is_none() {
                                self.best_crf = Some(best_tested_crf);
                                self.best_size = Some(best_tested_size);
                            }
                            self.early_insight_triggered = true;
                            break;
                        }
                    } else {
                        failure_credibility = 0.0_f64;
                    }
                }
            }

            if is_effectively_compressed {
                // Backtrack-on-Overshoot: if we jumped from >105% to <95%, seek precision
                if last_size_pct > 105.0_f64
                    && pure_media_size_pct < 95.0_f64
                    && current_step > 0.5
                    && backtrack_count < 2
                {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_STRATEGY,
                        &format!(
                            "Overshot boundary ({pure_media_size_pct:.1}%): backtracking for \
                             precision... (retry {retry}/2)",
                            retry = backtrack_count + 1
                        )
                    );
                    test_crf -= current_step / 2.0;
                    current_step = Self::STEP_UPWARD;
                    backtrack_count += 1;
                    continue;
                }

                if self.best_crf.is_none_or(|c| test_crf < c) {
                    self.best_crf = Some(test_crf);
                    self.best_size = Some(size);
                }
                found_compress_point = true;
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_2,
                    &format!(
                        "{} [CPU] CRF {test_crf:<5.2} {pure_media_size_pct:6.1}% │ FOUND! {}",
                        crf_pass_prefix(),
                        crf_pass_tag()
                    )
                );
                break;
            } else if !self.ultimate_mode {
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_2,
                    &format!(
                        "{} [CPU] CRF {test_crf:<5.2} {pure_media_size_pct:6.1}% {}",
                        crf_fail_prefix(),
                        crf_fail_tag()
                    )
                );
            }

            match search_cadence {
                UpwardSearchCadence::Jogging => {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_2,
                        &format!(
                            "Search Jogging complete (step: {current_step:.2} → {step_up:.2}); \
                             pausing adaptive changes",
                            step_up = Self::STEP_UPWARD
                        )
                    );
                    current_step = Self::STEP_UPWARD;
                    search_cadence = UpwardSearchCadence::Paused;
                }
                UpwardSearchCadence::Paused => {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_2,
                        &format!(
                            "Search Paused at boundary pace ({current_step:.2}); resuming normal \
                             iteration next step"
                        )
                    );
                    search_cadence = UpwardSearchCadence::Normal;
                }
                UpwardSearchCadence::Adaptive | UpwardSearchCadence::Normal => {}
            }

            last_size_pct = pure_media_size_pct;
            test_crf += current_step;
        }

        if !found_compress_point {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_2,
                &format!("No compression point found below input size (CRF limit {max_crf:.2}).")
            );
            if self.best_crf.is_none() {
                self.best_crf = Some(best_tested_crf);
                self.best_size = Some(best_tested_size);
            }
            return Ok(());
        }

        // ---- Phase 3: Downward sprint-and-backtrack from the compression point ----
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_3,
            &format!(
                "Search DOWNWARD with Sprint & Backtrack (min step {step:.2})",
                step = crate::constants::EXPLORATION_PHASE3_DOWNWARD_STEP
            )
        );

        let compress_point = self.best_crf.ok_or_else(|| {
            crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                "explore_gpu_crf",
                "GPU Coarse Search: Failed to find valid best_crf; sampling logic invalidated",
            );
            anyhow::anyhow!("GPU Coarse Search: best_crf not found")
        })?;
        let compress_size = self.best_size.ok_or_else(|| {
            crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                "explore_gpu_crf",
                "GPU Coarse Search: best_crf exists but best_size is missing; refusing to infer \
                 source-sized baseline",
            );
            anyhow::anyhow!("GPU Coarse Search: best_size not found")
        })?;

        let mut current_step = crate::constants::EXPLORATION_PHASE3_DOWNWARD_STEP;
        let mut last_size_pct = self.pure_media_size_pct(compress_size);
        let mut backtrack_count = 0u32;
        let mut failure_credibility = 0.0_f64;
        let mut consecutive_failures = 0u32;
        let mut consecutive_successes = 0_i32;
        let mut consecutive_compressions = 0u32;
        let mut prev_ssim_opt = if self.ultimate_mode {
            None
        } else {
            self.calculate_ssim_quick()?
        };
        let search_floor = if self.ultimate_mode {
            0.0
        } else {
            self.min_crf
        };
        let mut cursor = compress_point;
        while self.iterations < max_iterations_for_video
            && let Some(test_crf) = lower_crf(self.encoder, cursor, current_step, search_floor)
        {
            cursor = test_crf;
            if self.size_cache.contains_key(test_crf) {
                continue;
            }

            let size = self.encode_cached(test_crf)?;
            let pure_media_size_pct = self.pure_media_size_pct(size);

            let current_ssim_opt = if self.ultimate_mode {
                None
            } else {
                self.calculate_ssim_quick()?
            };

            let mut vmaf_improved = false;
            let mut psnr_improved = false;
            let mut current_vmaf_val = None;
            let mut current_psnr_val = None;

            if self.ultimate_mode {
                let (vmaf, psnr_uv) = self.probe_quality_pair()?;

                if let (Some(v), Some((u, v_score))) = (vmaf, psnr_uv) {
                    let chroma_avg = f64::midpoint(u, v_score);
                    let prev_best_vmaf_opt = self.tracking.best_vmaf;
                    let prev_best_psnr_opt =
                        self.tracking.best_psnr_uv.map(|(u, v)| f64::midpoint(u, v));

                    vmaf_improved = prev_best_vmaf_opt.is_none_or(|prev| v > prev);
                    psnr_improved = prev_best_psnr_opt.is_none_or(|prev| chroma_avg > prev);

                    current_vmaf_val = Some(v);
                    current_psnr_val = Some((u, v_score));
                }
            }

            let is_effectively_compressed = self.candidate_fits(size);
            let size_delta = (pure_media_size_pct - last_size_pct).abs();

            if is_effectively_compressed {
                consecutive_failures = 0;
                consecutive_compressions += 1;

                self.best_crf = Some(test_crf);
                self.best_size = Some(size);

                if self.ultimate_mode {
                    if vmaf_improved {
                        self.tracking.best_vmaf = current_vmaf_val;
                    }
                    if psnr_improved {
                        self.tracking.best_psnr_uv = current_psnr_val;
                    }
                }

                let improvement_indicator = if vmaf_improved || psnr_improved {
                    "↑"
                } else {
                    "→"
                };

                let ssim_gain = match (current_ssim_opt, prev_ssim_opt) {
                    (Some(curr), Some(prev)) => curr - prev,
                    _ => 0.0_f64,
                };

                let metrics_str = if self.ultimate_mode {
                    let vmaf_opt = self.tracking.best_vmaf;
                    let psnr_uv_opt = self.tracking.best_psnr_uv;
                    if let (Some(v), Some((u, v_score))) = (vmaf_opt, psnr_uv_opt) {
                        let chroma_avg = f64::midpoint(u, v_score);
                        format!(
                            " │ VMAF:{v:.2} UV:{chroma_avg:.2} ({failure_credibility:.0}/3 \
                             {improvement_indicator})"
                        )
                    } else {
                        String::new()
                    }
                } else if let Some(current_ssim) = current_ssim_opt {
                    format!(" │ SSIM:{current_ssim:.4} Δ{ssim_gain:+.4}")
                } else {
                    String::new()
                };

                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_3,
                    &format!(
                        "{} [CPU] CRF {test_crf:<5.2} {pure_media_size_pct:6.1}%{metrics_str} (step \
                         {current_step:.2}) {}",
                        crf_pass_prefix(),
                        crf_pass_tag(),
                    )
                );

                if consecutive_compressions >= MAX_CONSECUTIVE_COMPRESSIONS {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_3,
                        &format!(
                            "Efficiency limit reached: {MAX_CONSECUTIVE_COMPRESSIONS} consecutive \
                             compressions found. Stopping."
                        )
                    );
                    break;
                }

                if self.ultimate_mode {
                    if !vmaf_improved && !psnr_improved {
                        failure_credibility += 1.0_f64;
                        if failure_credibility >= 3.0_f64 {
                            crate::log_detail!(
                                "Quality plateau reached after 3 probes. Stopping refinement."
                            );
                            break;
                        }
                    } else {
                        failure_credibility = 0.0_f64;
                    }
                } else if let (Some(s), Some(p)) = (current_ssim_opt, prev_ssim_opt)
                    && s - p < 0.000_1_f64
                    && s >= 0.99_f64
                {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_3,
                        "SSIM plateau → STOP"
                    );
                    break;
                }

                prev_ssim_opt = current_ssim_opt;

                let distance_to_floor = test_crf - search_floor;
                let decelerate_multiplier = if self.ultimate_mode { 1.0 } else { 2.0 };
                let boundary_nearing = distance_to_floor < current_step * decelerate_multiplier;

                if size_delta > 1.0_f64
                    && current_step > crate::constants::EXPLORATION_PHASE3_DOWNWARD_STEP
                {
                    let old_step = current_step;
                    current_step = crate::constants::EXPLORATION_PHASE3_DOWNWARD_STEP;
                    consecutive_successes = 0_i32;
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_3,
                        &format!(
                            "Search Decelerating (slope Δ{size_delta:.1} detected, step reset: \
                             {old_step:.2} → {current_step:.2})"
                        )
                    );
                } else if boundary_nearing
                    && current_step > crate::constants::EXPLORATION_PHASE3_DOWNWARD_STEP + 0.001
                {
                    let old_step = current_step;
                    current_step = (current_step / 2.0)
                        .max(crate::constants::EXPLORATION_PHASE3_DOWNWARD_STEP);
                    consecutive_successes = 0_i32;
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_3,
                        &format!(
                            "Smart deceleration: step {old_step:.2} → {current_step:.2} \
                             (approaching floor {search_floor:.2})"
                        )
                    );
                } else {
                    consecutive_successes += 1_i32;
                    if consecutive_successes >= 2_i32 && current_step < 1.6 {
                        let old_step = current_step;
                        current_step = (current_step * 2.0).min(1.6);
                        crate::log_info!(
                            crate::infra::static_logs::messages::LABEL_PHASE_3,
                            &format!("Sprint activated: step {old_step:.2} → {current_step:.2}")
                        );
                    }
                }
            } else {
                consecutive_failures += 1;

                let metrics_str = if self.ultimate_mode {
                    let vmaf_opt = self.tracking.best_vmaf;
                    let psnr_uv_opt = self.tracking.best_psnr_uv;
                    if let (Some(v), Some((u, v_score))) = (vmaf_opt, psnr_uv_opt) {
                        let chroma_avg = f64::midpoint(u, v_score);
                        format!(" │ VMAF:{v:.2} UV:{chroma_avg:.2} ({failure_credibility:.0}/3 →)")
                    } else {
                        String::new()
                    }
                } else {
                    String::new()
                };

                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_3,
                    &format!(
                        "{} [CPU] CRF {test_crf:<5.2} {pure_media_size_pct:6.1}%{metrics_str} {} (fail \
                         {consecutive_failures}/{MAX_CONSECUTIVE_FAILURES})",
                        crf_fail_prefix(),
                        crf_fail_tag(),
                    )
                );

                if current_step > crate::constants::EXPLORATION_PHASE3_DOWNWARD_STEP + 0.01
                    && backtrack_count < 2
                {
                    let old_step = current_step;
                    current_step = (current_step / 2.0)
                        .max(crate::constants::EXPLORATION_PHASE3_DOWNWARD_STEP);
                    backtrack_count += 1;
                    consecutive_successes = 0_i32;
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_STRATEGY,
                        &format!(
                            "Backtracking for precision (retry {backtrack_count}/2): \
                             {old_step:.2} → {current_step:.2}"
                        )
                    );
                    cursor = crate::media_conversion_gate::explore_best_crf_or_backtrack_anchor(
                        self.best_crf,
                        test_crf,
                        old_step,
                    );
                    continue;
                }

                if !self.ultimate_mode {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_3,
                        &format!(
                            "Capacity exceeded at step {step:.2}. Stopping.",
                            step = crate::constants::EXPLORATION_PHASE3_DOWNWARD_STEP
                        )
                    );
                    break;
                }

                current_step = crate::constants::EXPLORATION_PHASE3_DOWNWARD_STEP;

                if self.ultimate_mode {
                    if !vmaf_improved && !psnr_improved {
                        failure_credibility += 1.0_f64;
                        if failure_credibility >= 3.0_f64 {
                            crate::log_info!(
                                crate::infra::static_logs::messages::LABEL_PHASE_3,
                                "Stopping after three oversized candidates without a quality gain."
                            );
                            self.early_insight_triggered = true;
                            break;
                        }
                    } else {
                        failure_credibility = 0.0_f64;
                    }
                }

                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_3,
                        &format!(
                            "Stopping after {MAX_CONSECUTIVE_FAILURES} consecutive size rejections."
                        )
                    );
                    break;
                }
            }
            last_size_pct = pure_media_size_pct;
        }

        Ok(())
    }

    fn run_phase4_refinement(&mut self) -> Result<()> {
        if !self.ultimate_mode || self.early_insight_triggered {
            return Ok(());
        }
        let Some(best) = self.best_crf else {
            return Ok(());
        };

        let current_ratio = self.best_size.map(|sz| {
            crate::numeric_cast::u64_to_f64(sz)
                / crate::numeric_cast::u64_to_f64(self.input_pure_media_size.max(1))
        });
        if current_ratio.is_none() {
            crate::media_conversion_gate::explore_gpu_coarse_audit(
                "explore_gpu_crf",
                self.input,
                "Skipping ultimate fine-tune because best_crf exists without best_size; refusing \
                 to forge an infinite size ratio",
            );
            return Ok(());
        }
        if !(best < self.max_crf && current_ratio.is_some_and(|ratio| ratio < 1.01_f64)) {
            return Ok(());
        }

        let base_step = crf_value(crf_stride(self.encoder));
        let mut current_step = base_step;
        let max_sprint_step = 1.28_f32;
        let max_fine_failures = PHASE4_ULTIMATE_MAX_FINE_FAILURES;

        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_4,
            &format!(
                "Starting from CRF {best:.2} with adaptive step ({base_step:.2} to \
                 {max_sprint_step:.2} sprint)"
            )
        );

        let Some(mut current_best_size) = self.best_size else {
            crate::media_conversion_gate::explore_gpu_coarse_audit(
                "explore_gpu_crf",
                self.input,
                "Skipping ultimate fine-tune because best_crf exists without best_size; refusing \
                 to continue with forged state",
            );
            return Ok(());
        };
        let mut current_best = best;
        let mut cursor = best;
        let mut fine_failures = 0_i32;
        let mut last_size_pct = self.pure_media_size_pct(current_best_size);
        let mut backtrack_count = 0u32;
        let search_floor = 0.0_f32;
        let mut consecutive_successes = 0_i32;
        let mut phase4_attempts = 0u32;
        let mut phase4_attempt_cap_hit = false;

        while self.iterations < 500
            && let Some(test_crf) = lower_crf(self.encoder, cursor, current_step, search_floor)
        {
            cursor = test_crf;
            if phase4_attempts >= PHASE4_MAX_ATTEMPTS {
                phase4_attempt_cap_hit = true;
                break;
            }
            phase4_attempts += 1;

            if self.size_cache.contains_key(test_crf) {
                continue;
            }

            let size = self.encode_cached(test_crf)?;

            let is_effectively_compressed = self.candidate_fits(size);
            let pure_media_size_pct = self.pure_media_size_pct(size);
            let size_delta = (pure_media_size_pct - last_size_pct).abs();

            if is_effectively_compressed {
                current_best = test_crf;
                current_best_size = size;
                fine_failures = 0_i32;
                consecutive_successes += 1_i32;

                let mut metrics_info = String::new();
                let (vmaf, psnr_uv) = self.probe_quality_pair()?;
                if let (Some(v), Some((u, v_score))) = (vmaf, psnr_uv) {
                    let chroma_avg = f64::midpoint(u, v_score);
                    metrics_info = format!(" │ VMAF:{v:.2} UV:{chroma_avg:.2}");
                }

                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_4,
                    &format!(
                        "{} [CPU] CRF {test_crf:<5.2} {pure_media_size_pct:6.1}%{metrics_info} │ \
                         {step_info}",
                        crf_pass_prefix(),
                        step_info = if current_step > base_step + 0.001 {
                            format!("SPRINT step {current_step:.2}")
                        } else {
                            format!("FINE step {base_step:.2}")
                        }
                    )
                );

                if crate::float_compare::approx_eq_crf(test_crf, 0.0) {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_4,
                        "CRF 0.00 fits the size target. Final checks pending."
                    );
                    break;
                }

                let distance_to_floor = test_crf - search_floor;
                let decel_multiplier = 1.0_f32; // ultimate_mode is true here
                let boundary_nearing = distance_to_floor < current_step * decel_multiplier;

                if size_delta > 1.0_f64 && current_step > base_step + 0.001 {
                    let old_step = current_step;
                    current_step = base_step;
                    consecutive_successes = 0_i32;
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_4,
                        &format!(
                            "Search Decelerating (slope Δ{size_delta:.1} detected, step reset: \
                             {old_step:.3} → {current_step:.3})"
                        )
                    );
                } else if boundary_nearing && current_step > base_step + 0.001 {
                    let old_step = current_step;
                    current_step = (current_step / 2.0).max(base_step);
                    consecutive_successes = 0_i32;
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_4,
                        &format!(
                            "Smart deceleration: step {old_step:.3} → {current_step:.3} (floor in \
                             {distance_to_floor:.2})"
                        )
                    );
                } else if consecutive_successes >= 2_i32 && current_step < max_sprint_step {
                    let old_step = current_step;
                    current_step = (current_step * 2.0).min(max_sprint_step);
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_4,
                        &format!("Sprint activated: step {old_step:.3} → {current_step:.3}")
                    );
                }

                last_size_pct = pure_media_size_pct;
            } else {
                fine_failures += 1_i32;
                consecutive_successes = 0_i32;

                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_4,
                    &format!(
                        "{} [CPU] CRF {test_crf:<5.2} {pure_media_size_pct:6.1}% │ CAPACITY EXCEEDED \
                         ({fine_failures}/{max_fine_failures})",
                        crf_fail_prefix(),
                    )
                );

                if current_step > base_step + 0.001
                    && backtrack_count < PHASE4_MAX_BACKTRACK_RETRIES
                {
                    let old_step = current_step;
                    current_step = (current_step / 2.0).max(base_step);
                    backtrack_count += 1;
                    consecutive_successes = 0_i32;
                    cursor = current_best;
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_STRATEGY,
                        &format!(
                            "Backtracking for extreme precision (retry \
                             {backtrack_count}/{PHASE4_MAX_BACKTRACK_RETRIES}): {old_step:.3} → \
                             {current_step:.3}"
                        )
                    );
                    continue;
                }

                if current_step <= base_step + 0.001 {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_4,
                        "Convergence achieved! Lower CRF sizes exceed limits. Stopping Phase 4."
                    );

                    if should_probe_crf_zero_from_phase4(current_best)
                        && !self.size_cache.contains_key(0.0)
                    {
                        crate::log_info!(
                            crate::infra::static_logs::messages::LABEL_PHASE_4,
                            "Checking the search floor at CRF 0.00"
                        );
                        cursor = current_best;
                        current_step = current_best;
                        continue;
                    }
                    break;
                }

                current_step = (current_step / 2.0).max(base_step);
                cursor = current_best;
            }
        }

        if phase4_attempt_cap_hit {
            crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                "explore_gpu_coarse",
                format!("Phase 4 attempt cap ({PHASE4_MAX_ATTEMPTS}) reached. Stopping."),
            );
        }

        // Mandatory CRF=0 probe (ultimate mode only): guarantee we touch the floor
        // when our best is close enough that the physical wall is plausibly nearby.
        if should_probe_crf_zero_from_phase4(current_best) && self.iterations < 200 {
            let crf0_untested = !self.size_cache.contains_key(0.0_f32);
            if crf0_untested {
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_4,
                    "Forcing mandatory CRF 0.00 probe (floor guarantee)"
                );
                let size = self.encode_cached(0.0)?;
                let pure_media_size_pct = self.pure_media_size_pct(size);
                if self.candidate_fits(size) {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_4,
                        &format!(
                            "{} [CPU] CRF 0.00 {pure_media_size_pct:6.1}% │ size target met",
                            crf_pass_prefix(),
                        )
                    );
                    current_best = 0.0;
                    current_best_size = size;
                } else {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_4,
                        &format!(
                            "{} [CPU] CRF 0.00 {pure_media_size_pct:6.1}% │ CAPACITY EXCEEDED at floor",
                            crf_fail_prefix(),
                        )
                    );
                }
            } else if let Some(&cached_size) = self.size_cache.get(0.0_f32)
                && self.candidate_fits(cached_size)
                && current_best > 0.0
            {
                current_best = 0.0;
                current_best_size = cached_size;
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_4,
                    "CRF 0.00 already in cache and compresses — set as best."
                );
            }
        } else if current_best > crate::constants::EXPLORATION_PHASE4_MAX_DISTANCE {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_4,
                &format!(
                    "Skipping CRF 0.00 probe: best CRF {current_best:.2} is not near the floor."
                )
            );
        }

        self.best_crf = Some(current_best);
        self.best_size = Some(current_best_size);

        Ok(())
    }

    fn encode_final_domain(&mut self, crf: f32) -> Result<u64> {
        let trial = self.render_final_domain(crf, "final")?;
        self.measure_final_domain(trial, crf)
    }

    fn measure_final_domain(&mut self, trial: Trial, crf: f32) -> Result<u64> {
        self.measure_candidate(
            trial,
            crf,
            AnimatedExplorationEncodeMode::FullTimeline,
            self.final_output_preset,
        )
    }

    fn render_final_domain(&mut self, crf: f32, phase: &'static str) -> Result<Trial> {
        let trial = self.fine_tune_encoder.render(
            crf,
            AnimatedExplorationEncodeMode::FullTimeline,
            self.final_output_preset,
            phase,
        )?;
        self.iterations = self.iterations.saturating_add(1);
        Ok(trial)
    }

    const fn classify_final_domain_size(&self, size: u64) -> ProbeOutcome<u64, String> {
        if self.candidate_fits(size) {
            ProbeOutcome::Fits(size)
        } else {
            ProbeOutcome::Oversize(size)
        }
    }

    fn probe_final_domain_preserving_best(
        &mut self,
        crf: f32,
        backup_path: &Path,
    ) -> Result<ProbeOutcome<u64, String>> {
        crate::media_conversion_gate::delivery_remove_file_or_audit(
            "gpu_coarse_final_domain_stale_backup",
            backup_path,
        );
        let backup_candidate = self.rendered_candidate;
        std::fs::rename(self.output, backup_path).with_context(|| {
            format!(
                "Final-domain backup rename failed (src={}, dst={})",
                self.output.display(),
                backup_path.display()
            )
        })?;

        let outcome = match self.encode_final_domain(crf) {
            Ok(size) => self.classify_final_domain_size(size),
            Err(error) => ProbeOutcome::Failed(error.to_string()),
        };
        if matches!(outcome, ProbeOutcome::Fits(_)) {
            if !self.input_is_animated_image_like
                && let Some(previous) = backup_candidate
                && previous.crf > crf
                && previous.mode == AnimatedExplorationEncodeMode::FullTimeline
                && previous.preset == self.final_output_preset
                && self.candidate_fits(previous.payload)
                && let Some(saved) = Finalist::retain(backup_path, previous)
            {
                self.keep_finalist(saved);
            }
            crate::media_conversion_gate::delivery_remove_file_or_audit(
                "gpu_coarse_final_domain_backup_discard",
                backup_path,
            );
            return Ok(outcome);
        }

        crate::media_conversion_gate::delivery_remove_file_or_audit(
            "gpu_coarse_final_domain_probe_discard",
            self.output,
        );
        if !crate::media_conversion_gate::delivery_rename_or_audit(
            "gpu_coarse_final_domain_restore",
            backup_path,
            self.output,
        ) {
            bail!(
                "Failed to restore final-domain best product from {} to {}",
                backup_path.display(),
                self.output.display()
            );
        }
        self.rendered_candidate = backup_candidate;
        Ok(outcome)
    }

    /// Reconcile the search outcome into a concrete (CRF, output size) pair.
    /// Promotes `best_crf` to a final value (or falls back to `max_crf` when
    /// search never produced one), runs the optional preset upgrade encode,
    /// and reports whether Phase 5 should follow.
    fn prepare_final_settlement(&mut self) -> Result<(f32, u64, bool)> {
        let (final_crf, mut final_pure_media_size) = match (self.best_crf, self.best_size) {
            (Some(crf), Some(size)) => {
                if self.candidate_fits(size) {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_3,
                        &format!("Best CRF {crf:.2} selected from search history")
                    );
                } else {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_PHASE_3,
                        "Best tested CRF {crf:.2} missed the size target ({pct:+.1}%)",
                        pct = self.pure_media_size_pct(size)
                    );
                }
                (crf, size)
            }
            (Some(_), None) | (None, Some(_)) => {
                crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                    "explore_gpu_crf",
                    "Search ended with an unpaired best CRF/size; refusing to fabricate a \
                     settlement candidate",
                );
                bail!("GPU coarse search ended with incomplete best candidate state");
            }
            (None, None) => {
                if self.early_insight_triggered {
                    crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                        "explore_gpu_crf",
                        "Early insight ended search without a measured candidate; refusing to \
                         invent a max-CRF size",
                    );
                    bail!("Early insight ended without a measured settlement candidate");
                }
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_3,
                    &format!(
                        "Fallback: using max CRF {max:.2} (no better compression found)",
                        max = self.max_crf
                    )
                );

                let last_output_pure_media =
                    crate::stream_size::measure_strict_pure_media(self.output)
                        .with_context(|| {
                            format!(
                                "Strict pure-media output measurement failed for {}",
                                self.output.display()
                            )
                        })?
                        .pure_media_size();
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_3,
                    &format!(
                        "Pure media: input {in_b} vs output {out_b} ({pct:+.1}%)",
                        in_b = crate::format_bytes(self.input_pure_media_size),
                        out_b = crate::format_bytes(last_output_pure_media),
                        pct = stream_size_change_pct(
                            last_output_pure_media,
                            self.input_pure_media_size
                        )
                    )
                );
                let max_crf = self.max_crf;
                let size = self.encode_cached(max_crf)?;
                (max_crf, size)
            }
        };

        // A search coordinate is a locator only when preset or timeline changes.
        // Materialize it in the final domain, then let Phase 5 establish a fresh
        // final-domain bracket.  Early-insight termination does not waive this
        // contract.
        let final_crf = encoder_crf(self.encoder, final_crf).min(self.max_crf);
        let run_phase5 = self.early_insight_triggered
            || (self.ultimate_mode && !self.input_is_animated_image_like)
            || requires_final_domain_calibration(
                self.encoder,
                self.preset,
                self.exploration_mode,
                self.final_output_preset,
                AnimatedExplorationEncodeMode::FullTimeline,
            );
        let (settlement_mode, settlement_preset) = if run_phase5 {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_3,
                &format!(
                    "Search CRF {final_crf:.2} is a locator only; calibrating full-timeline preset {}",
                    self.final_output_preset
                        .hevc_name_for_archive(self.archive_mode)
                )
            );
            (
                AnimatedExplorationEncodeMode::FullTimeline,
                self.final_output_preset,
            )
        } else {
            (self.exploration_mode, self.preset)
        };
        let selected = |f: &mut Finalist| {
            f.product.payload == final_pure_media_size
                && f.product
                    .matches(final_crf, settlement_mode, settlement_preset)
        };
        if !candidate_is_materialized(
            self.rendered_candidate,
            final_crf,
            settlement_mode,
            settlement_preset,
        ) && let Some(saved) = self
            .saved_locator
            .take_if(selected)
            .or_else(|| self.finalist.take_if(selected))
        {
            // Restoring one retained coordinate must not overwrite a different
            // fitting full-length product before it can be independently scored.
            let displaced = self
                .rendered_candidate
                .filter(|current| {
                    current.mode == AnimatedExplorationEncodeMode::FullTimeline
                        && current.preset == self.final_output_preset
                        && self.candidate_fits(current.payload)
                })
                .and_then(|product| Finalist::retain(self.output, product));
            self.rendered_candidate = saved.restore_locator(
                self.output,
                final_crf,
                final_pure_media_size,
                settlement_mode,
                settlement_preset,
            );
            if let Some(product) = displaced {
                self.keep_finalist(product);
            }
        }
        if let Some(locator) = self.saved_locator.take()
            && !locator
                .product
                .matches(final_crf, settlement_mode, settlement_preset)
        {
            self.keep_finalist(locator);
        }
        if !candidate_is_materialized(
            self.rendered_candidate,
            final_crf,
            settlement_mode,
            settlement_preset,
        ) {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_3,
                &format!("Materializing selected CRF {final_crf:.2} on disk")
            );
            final_pure_media_size = if run_phase5 {
                self.encode_final_domain(final_crf)?
            } else {
                let size =
                    self.encode_full(final_crf, settlement_mode, settlement_preset, "final")?;
                self.iterations = self.iterations.saturating_add(1);
                size
            };
        }

        Ok((final_crf, final_pure_media_size, run_phase5))
    }

    fn run_phase5(
        &mut self,
        mut final_crf: f32,
        mut final_pure_media_size: u64,
        run_phase5: bool,
        max_attempts: u32,
    ) -> Result<(f32, u64)> {
        if !run_phase5 {
            return Ok((final_crf, final_pure_media_size));
        }
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_5,
            &format!(
                "Final-domain calibration with preset {} from locator CRF {final_crf:.2}",
                self.final_output_preset
                    .hevc_name_for_archive(self.archive_mode)
            )
        );
        let backup_path = crate::path_safety::isolated_temp_path_for_search(self.output)?;
        let mut total_attempts = 0u32;
        let mut lower_oversize = (!self.candidate_fits(final_pure_media_size)).then_some(final_crf);
        // Start farther out only when the final preset's own packet count warrants it.
        let initial_step = self
            .rendered_candidate
            .filter(|p| {
                p.matches(
                    final_crf,
                    AnimatedExplorationEncodeMode::FullTimeline,
                    self.final_output_preset,
                ) && p.payload == final_pure_media_size
                    && !self.input_is_animated_image_like
            })
            .and_then(|p| video_ratio(self.input_pure_media_size, p.payload, p.audio_bytes))
            .map_or(0.25, |r| {
                crate::numeric_cast::f64_to_f32_lossy(payload_step(r)).clamp(0.25, 4.0)
            });

        // The locator coordinate may be oversized in the final preset.  Find a
        // real fitting anchor by walking toward lower quality in that domain.
        if lower_oversize.is_some() {
            let mut step = initial_step;
            let mut found_fit = false;
            while total_attempts < max_attempts && final_crf < self.max_crf {
                let test_crf = encoder_crf(self.encoder, final_crf + step).min(self.max_crf);
                total_attempts = total_attempts.saturating_add(1);
                match self.encode_final_domain(test_crf) {
                    Ok(size) if self.candidate_fits(size) => {
                        final_crf = test_crf;
                        final_pure_media_size = size;
                        found_fit = true;
                        break;
                    }
                    Ok(size) => {
                        lower_oversize = Some(test_crf);
                        final_crf = test_crf;
                        final_pure_media_size = size;
                        step = (step * 2.0).min(4.0);
                    }
                    Err(error) => {
                        crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                            "explore_gpu_final_domain",
                            format!(
                                "Final-domain anchor failed at CRF {test_crf:.2}: {error}; boundary unchanged"
                            ),
                        );
                        final_crf = test_crf;
                        step = (step * 2.0).min(4.0);
                    }
                }
            }
            if !found_fit && lower_oversize == Some(final_crf) && final_crf >= self.max_crf {
                // The measured last encode can still be assessed by the delivery
                // policy. A failed probe never supplies such evidence.
                return Ok((final_crf, final_pure_media_size));
            }
            if !found_fit {
                bail!(
                    "Final encoder domain produced no verified fitting candidate through CRF {:.2}",
                    self.max_crf
                );
            }
        }

        // If the locator already fit, locate a real oversized anchor toward
        // higher quality.  Accepted candidates may be larger than the current
        // output as long as the shared size policy still passes.
        if lower_oversize.is_none() && final_crf > 0.0 {
            let mut step = initial_step;
            let mut failures = 0u32;
            while total_attempts < max_attempts && final_crf > 0.0 {
                let test_crf = encoder_crf(self.encoder, (final_crf - step).max(0.0));
                if test_crf >= final_crf {
                    break;
                }
                total_attempts = total_attempts.saturating_add(1);
                match self.probe_final_domain_preserving_best(test_crf, &backup_path)? {
                    ProbeOutcome::Fits(size)
                        if final_domain_candidate_improves_quality(
                            self.input_pure_media_size,
                            final_crf,
                            test_crf,
                            size,
                        ) =>
                    {
                        final_crf = test_crf;
                        final_pure_media_size = size;
                        failures = 0;
                        if crate::float_compare::approx_eq_crf(test_crf, 0.0) {
                            break;
                        }
                        step = (step * 2.0).min(4.0);
                    }
                    ProbeOutcome::Oversize(_) => {
                        lower_oversize = Some(test_crf);
                        break;
                    }
                    ProbeOutcome::Failed(reason) | ProbeOutcome::Unverifiable(reason) => {
                        failures = failures.saturating_add(1);
                        crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                            "explore_gpu_final_domain",
                            format!(
                                "Final-domain quality anchor failed at CRF {test_crf:.2}: {reason}; boundary unchanged"
                            ),
                        );
                        if failures >= PHASE5_MAX_CONSECUTIVE_FAILURES || step <= 0.01 {
                            break;
                        }
                        step = (step / 2.0).max(0.01);
                    }
                    ProbeOutcome::Fits(_) => break,
                }
            }
        }

        if let Some(lower) = lower_oversize {
            refine_crf(self.encoder, lower, final_crf, |test_crf| {
                match self.probe_final_domain_preserving_best(test_crf, &backup_path)? {
                    ProbeOutcome::Fits(size) => {
                        final_crf = test_crf;
                        final_pure_media_size = size;
                        Ok(true)
                    }
                    ProbeOutcome::Oversize(_) => Ok(false),
                    ProbeOutcome::Failed(reason) | ProbeOutcome::Unverifiable(reason) => {
                        bail!("Final-domain refinement failed at CRF {test_crf:.2}: {reason}")
                    }
                }
            })?;
        }

        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_5,
            &format!(
                "Final-domain calibration completed: CRF {final_crf:.2}, {final_pure_media_size} bytes"
            )
        );
        if !candidate_is_materialized(
            self.rendered_candidate,
            final_crf,
            AnimatedExplorationEncodeMode::FullTimeline,
            self.final_output_preset,
        ) {
            bail!(
                "Final-domain calibration selected CRF {final_crf:.2} without a matching materialized product"
            );
        }

        Ok((final_crf, final_pure_media_size))
    }

    fn verify_selection(
        &mut self,
        crf: f32,
        payload: u64,
        source: &Path,
        verifier: &ExploreQualityVerifier<'_>,
    ) -> Result<(ExploreResult, &'static str)> {
        let primary = self.verify_primary(crf, payload, source, verifier)?;
        let mut primary = seal_finalist(primary, self.current_trial());
        let parameter_reason = if primary.optimal_crf > crf {
            "measured_fallback"
        } else {
            "highest_quality"
        };
        let Some(neighbor) = self.finalist.take().filter(|f| {
            self.candidate_fits(primary.output_pure_media_size)
                && primary.enhanced_verify_fail_reason.is_none()
                && f.product.preset == self.final_output_preset
                && f.product.mode == AnimatedExplorationEncodeMode::FullTimeline
                && !f
                    .product
                    .matches(primary.optimal_crf, f.product.mode, f.product.preset)
        }) else {
            return Ok((primary, parameter_reason));
        };
        crate::batch_control::checkpoint()?;
        let assessment = self.verify_finalist(&neighbor, source, verifier);
        crate::batch_control::checkpoint()?;
        let mut other = match assessment {
            Ok((result, _)) => result,
            Err(err) => {
                if !verified_finalist(&primary) {
                    return Err(err);
                }
                tracing::warn!(
                    "Additional finalist comparison unavailable. Keeping verified primary"
                );
                return Ok((primary, parameter_reason));
            }
        };
        if !verified_finalist(&primary) && !verified_finalist(&other) {
            anyhow::ensure!(
                other.measured_quality_rejection() || other.measured_size_rejection(),
                "Alternative candidate verification was incomplete"
            );
        }
        let decision = compare_finalist_limits(
            &mut primary,
            self.current_trial(),
            &mut other,
            neighbor.product.trial,
            super::VideoQualityLimits::current()?,
        );
        let Some((replace, reason)) = decision.or_else(|| finalist_preference(&primary, &other))
        else {
            return Ok((primary, parameter_reason));
        };
        if reason == "peer_low" {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_5,
                "Neither finalist met all relative quality limits"
            );
            return Ok((primary, reason));
        }
        let (selected, rejected) = if replace {
            if !crate::media_conversion_gate::delivery_rename_or_audit(
                "video_finalist_promote",
                &neighbor.path,
                self.output,
            ) {
                neighbor.product.trial.reason("verification_failed");
                anyhow::ensure!(
                    verified_finalist(&primary),
                    "Failed to promote verified video candidate"
                );
                return Ok((primary, parameter_reason));
            }
            let previous = self.current_trial();
            self.rendered_candidate = Some(neighbor.product);
            (other, previous)
        } else {
            (primary, neighbor.product.trial)
        };
        match reason {
            "measured_tie" => rejected.reason("larger"),
            "tradeoff" => rejected.reason("tradeoff_lower"),
            "measured_better" => rejected.reason("measured_lower"),
            _ => {} // Keep the specific failed check.
        }
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_5,
            &format!(
                "Finalist comparison {reason}: selected CRF {:.2}, {} media bytes",
                selected.optimal_crf, selected.output_pure_media_size
            )
        );
        Ok((selected, reason))
    }

    fn verify_finalist(
        &self,
        finalist: &Finalist,
        source: &Path,
        verifier: &ExploreQualityVerifier<'_>,
    ) -> Result<(ExploreResult, bool)> {
        let product = finalist.product;
        product.trial.clear_scores();
        product.trial.reason("verification_failed");
        let mut result =
            self.build_result(product.crf, product.payload, source, &finalist.path, false)?;
        let check = ExploreQualityVerifier {
            input: verifier.input,
            output: &finalist.path,
            probe_result: verifier.probe_result,
            flags: verifier.flags.clone(),
        };
        let banding = check.verify(&mut result, self.encoder, product.trial)?;
        Ok((seal_finalist(result, product.trial), banding))
    }

    fn verify_primary(
        &mut self,
        crf: f32,
        payload: u64,
        source: &Path,
        verifier: &ExploreQualityVerifier<'_>,
    ) -> Result<ExploreResult> {
        let allow_growth = verifier.flags.validation.allow_size_tolerance;
        let trial = self.current_trial();
        // A materialized search probe can be reused. Its sampled scores cannot
        // fill a missing independent final measurement.
        trial.clear_scores();
        trial.reason("verification_failed");
        let mut result = self.build_result(crf, payload, source, self.output, allow_growth)?;
        if !verifier.verify(&mut result, self.encoder, trial)?
            || self.input_is_animated_image_like
            || !self.candidate_fits(payload)
            || result.enhanced_verify_fail_reason.is_some()
        {
            return Ok(result);
        }

        let small = verifier.probe_result.is_some_and(|p| {
            super::ssim_calculator::small_movie_guard_supported(p.width, p.height)
        });
        let (dense, extra) = quality_retry_offsets(
            self.encoder,
            small,
            self.duration,
            verifier.flags.features.ultimate_mode,
        );
        let origin = CrfCache::<u64>::key(crf).context("Invalid rejected CRF")?;
        let mut lower = crf;
        let backup = crate::path_safety::isolated_temp_path_for_search(self.output)?;
        let mut attempts = 0;
        for offset in (1..=dense).chain(extra.iter().copied()) {
            let next = crf_value(origin + offset * crf_stride(self.encoder));
            if next > self.max_crf {
                break;
            }
            attempts += 1;
            if let Some(mut winner) =
                self.try_quality_alternative(next, &backup, source, verifier, None)?
            {
                if offset > dense {
                    refine_crf(self.encoder, lower, next, |test| {
                        if test > lower
                            && let Some(better) =
                                self.try_quality_alternative(test, &backup, source, verifier, None)?
                        {
                            winner = better;
                            return Ok(true);
                        }
                        Ok(false)
                    })?;
                }
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_5,
                    &format!(
                        "Visual quality rejected CRF {crf:.2}. Verified replacement CRF {:.2}, {} media bytes",
                        winner.optimal_crf, winner.output_pure_media_size
                    )
                );
                winner.iterations = self.iterations;
                return Ok(winner);
            }
            lower = next;
        }
        let reason = result
            .quality_passed
            .failure_reason()
            .unwrap_or("Visual quality check failed");
        result.quality_passed = CheckResult::Failed(format!(
            "{reason}. No smaller verified replacement in {attempts} additional CRF probes"
        ));
        result.iterations = self.iterations;
        Ok(result)
    }

    // The first veto can hide later contours. Use the full scan only after
    // both finalists and the ordinary CRF retries have failed.
    fn retry_spatial(
        &mut self,
        result: &ExploreResult,
        source: &Path,
        verifier: &ExploreQualityVerifier<'_>,
    ) -> Result<Option<ExploreResult>> {
        let Some(local) = result.local_frames else {
            return Ok(None);
        };
        let measured_defect = match result.quality_rejection_code {
            Some("ramp_steps") => local.steps > 0,
            Some("detail_loss") => local.detail > 0,
            Some("added_banding" | "banding" | "contour") => local.detail > 0 || local.steps > 0,
            _ => false,
        };
        if !self.ultimate_mode
            || self.encoder != VideoEncoder::Hevc
            || self.input_is_animated_image_like
            || !measured_defect
            || !result.measured_quality_rejection()
            || !self.candidate_fits(result.output_pure_media_size)
            || crate::float_compare::approx_eq_crf(result.optimal_crf, 0.0)
            || verifier
                .probe_result
                .is_none_or(|p| p.is_hdr() || pick_pix_fmt(p) != "yuv420p")
        {
            return Ok(None);
        }
        let params = self
            .fine_tune_encoder
            .hdr_x265_params
            .as_deref()
            .unwrap_or_default();
        if ["aq-mode", "aq-strength", "qg-size", "no-aq"]
            .iter()
            .any(|key| crate::x265_params::contains_param_key(params, key))
        {
            return Ok(None);
        }
        let fallback = if local.detail > 0 {
            (
                ![
                    "sao",
                    "no-sao",
                    "selective-sao",
                    "limit-sao",
                    "no-limit-sao",
                ]
                .iter()
                .any(|key| crate::x265_params::contains_param_key(params, key)),
                "texture_aq",
                "aq-mode=3:qg-size=8:aq-strength=1.0:no-sao=1",
            )
        } else {
            (
                !["psy-rd", "no-psy-rd"]
                    .iter()
                    .any(|key| crate::x265_params::contains_param_key(params, key)),
                "ramp_aq",
                "aq-mode=1:qg-size=8:aq-strength=1.0:psy-rd=1.2",
            )
        };
        let backup = crate::path_safety::isolated_temp_path_for_search(self.output)?;
        for (enabled, phase, options) in [
            (
                local.steps > 0,
                "gradient_aq",
                "aq-mode=3:qg-size=8:aq-strength=1.2",
            ),
            fallback,
        ] {
            if enabled
                && let Some(winner) = self.try_quality_alternative(
                    result.optimal_crf,
                    &backup,
                    source,
                    verifier,
                    Some((phase, options)),
                )?
            {
                return Ok(Some(winner));
            }
        }
        Ok(None)
    }

    fn try_quality_alternative(
        &mut self,
        crf: f32,
        backup: &Path,
        source: &Path,
        verifier: &ExploreQualityVerifier<'_>,
        spatial: Option<(&'static str, &'static str)>,
    ) -> Result<Option<ExploreResult>> {
        crate::batch_control::checkpoint()?;
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PHASE_5,
            &format!("Visual quality retry at CRF {crf:.2} with unchanged quality gates")
        );
        if spatial.is_none()
            && let Some(candidate) = self.finalist.take_if(|f| {
                f.product.matches(
                    crf,
                    AnimatedExplorationEncodeMode::FullTimeline,
                    self.final_output_preset,
                )
            })
        {
            let (result, _) = self.verify_finalist(&candidate, source, verifier)?;
            if !verified_finalist(&result) {
                anyhow::ensure!(
                    result.measured_quality_rejection() || result.measured_size_rejection(),
                    "Stored candidate at CRF {crf:.2} lacks complete verification"
                );
                return Ok(None);
            }
            fs::rename(&candidate.path, self.output)?;
            self.rendered_candidate = Some(candidate.product);
            return Ok(Some(result));
        }
        let saved = self.rendered_candidate;
        fs::rename(self.output, backup)?;
        let _guard = crate::conversion::TempOutputGuard::new(backup.to_owned());
        let trial = if let Some((phase, options)) = spatial {
            let mut encoder = self.fine_tune_encoder.clone();
            crate::x265_params::push_param(
                encoder.hdr_x265_params.get_or_insert_with(String::new),
                options,
            );
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_5,
                &format!("Spatial retry {phase} at CRF {crf:.2} with {options}")
            );
            let trial = encoder.render(
                crf,
                AnimatedExplorationEncodeMode::FullTimeline,
                self.final_output_preset,
                phase,
            )?;
            self.iterations = self.iterations.saturating_add(1);
            trial
        } else {
            self.render_final_domain(crf, "retry")?
        };
        // A new contour alone disqualifies this retry. Never use this shortcut
        // as acceptance evidence or as a size estimate for a future probe.
        if let Some(probe) = verifier.probe_result
            && let Some(frame) =
                super::ssim_calculator::retry_contour(self.input, self.output, probe)?
        {
            // Keep the container size distinct from a measured packet payload.
            let bytes = fs::metadata(self.output)
                .ok()
                .map(|metadata| metadata.len());
            let _ = trial.finish(bytes, "file", "contour");
            crate::log_detail!(&format!(
                "Rejected CRF {crf:.2}: new contour at frame {frame}. Packet scan unnecessary"
            ));
        } else {
            let size = self.measure_final_domain(trial, crf)?;
            if self.candidate_fits(size) {
                let id = self.current_trial();
                id.reason("verification_failed");
                let mut result = self.build_result(crf, size, source, self.output, false)?;
                if let QualityCheck::Complete { .. } =
                    verifier.check(&mut result, self.encoder, id, CandidateRole::Retry)?
                {
                    let result = seal_finalist(result, id);
                    if verified_finalist(&result) {
                        return Ok(Some(result));
                    }
                    anyhow::ensure!(
                        result.measured_quality_rejection() || result.measured_size_rejection(),
                        "CRF {crf:.2} verification stopped: {}",
                        result
                            .quality_passed
                            .failure_reason()
                            .unwrap_or("incomplete evidence")
                    );
                }
            }
        }
        fs::remove_file(self.output)?;
        fs::rename(backup, self.output)?;
        self.rendered_candidate = saved;
        Ok(None)
    }

    /// Run quality verification, package the explore result, and emit the closing logs.
    fn build_result(
        &self,
        final_crf: f32,
        final_pure_media_size: u64,
        payload_source: &Path,
        output: &Path,
        allow_size_tolerance: bool,
    ) -> anyhow::Result<ExploreResult> {
        let input = self.input;
        let input_pure_media_size = self.input_pure_media_size;
        let input_is_animated_image_like = self.input_is_animated_image_like;
        let ultimate_mode = self.ultimate_mode;
        let duration = self.duration;
        let min_ssim = self.min_ssim;
        let iterations = self.iterations;
        let early_insight_triggered = self.early_insight_triggered;

        let size_policy = SizePolicy::strict_or_allow_growth(
            allow_size_tolerance,
            crate::exploration_policy::configured_size_tolerance_bytes(),
        );

        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_DETECTION,
            &format!(
                "Final: CRF {final_crf:.2} | Pure media: {final_pure_media_size} bytes ({mb:.2} MB)",
                mb = crate::numeric_cast::u64_to_f64(final_pure_media_size)
                    / 1_024.0_f64
                    / 1_024.0_f64
            )
        );

        let (ssim, lossless_integrity_ok) = Self::evaluate_metrics_and_integrity(
            input,
            output,
            final_pure_media_size,
            ultimate_mode,
            input_is_animated_image_like && self.encoder == VideoEncoder::Hevc,
            final_crf,
        )?;

        let size_change_pct =
            super::calc_change_pct_for_input_size(input_pure_media_size, final_pure_media_size);

        let pure_media_compressed = size_policy.fits(final_pure_media_size, input_pure_media_size);
        let ssim_ok = ssim.is_some_and(|s| s >= min_ssim);
        let integrity_gate_ok = lossless_integrity_ok == Some(true);
        let mut quality_passed = if ultimate_mode {
            pure_media_compressed
        } else if lossless_integrity_ok.is_some() {
            pure_media_compressed && integrity_gate_ok
        } else {
            pure_media_compressed && ssim_ok
        };

        let (confidence, confidence_detail) = Self::calculate_exploration_confidence(
            ultimate_mode,
            duration,
            iterations,
            ssim,
            min_ssim,
            input_pure_media_size,
            final_pure_media_size,
            self.tracking,
            &mut quality_passed,
            lossless_integrity_ok,
        );

        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_DETECTION,
            &format!(
                "Search candidate: CRF {final_crf:.2} | payload {size_change_pct:+.2}% | {iterations} iterations. Final verification pending"
            )
        );
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_DETECTION,
            &format!(
                "Final payload meets delivery policy {size_policy:?}: {}",
                if pure_media_compressed { "YES" } else { "NO" }
            )
        );

        // An APNG intermediate can be much larger than the original animation.
        // Re-read the same original used for the search, never the temporary.
        let input_measurement = crate::stream_size::measure_strict_pure_media(payload_source)
            .with_context(|| {
                format!(
                    "Strict pure-media verification failed for {}",
                    payload_source.display()
                )
            })?;
        let output_measurement = crate::stream_size::measure_strict_pure_media(output)
            .with_context(|| {
                format!(
                    "Strict pure-media verification failed for {}",
                    output.display()
                )
            })?;
        if input_measurement.pure_media_size() != input_pure_media_size
            || output_measurement.pure_media_size() != final_pure_media_size
        {
            anyhow::bail!(
                "Pure-media size changed during exploration settlement: input {} -> {}, output {} -> {}",
                input_pure_media_size,
                input_measurement.pure_media_size(),
                final_pure_media_size,
                output_measurement.pure_media_size()
            );
        }
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_DETECTION,
            &format!(
                "Pure media: {in_b} → {out_b} ({size_change_pct:+.1}%)",
                in_b = crate::format_bytes(input_pure_media_size),
                out_b = crate::format_bytes(final_pure_media_size)
            )
        );
        let output_container_overhead = output_measurement
            .total_file_size
            .saturating_sub(final_pure_media_size);

        let is_animated_image = input_is_animated_image_like;

        let verify_options = if is_animated_image {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_DETECTION,
                &format!(
                    "{} Animated image detected, using relaxed duration tolerance",
                    crate::media_conversion_gate::ui_icon_pick("🎞️", "[ANIM]")
                )
            );
            crate::quality_verifier_enhanced::VerifyOptions::relaxed_animated_image()
        } else {
            crate::quality_verifier_enhanced::VerifyOptions::strict_video()
        };

        let enhanced =
            crate::quality_verifier_enhanced::verify_after_encode(input, output, &verify_options);
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_DETECTION,
            &format!("Enhanced Verification Summary: {}", enhanced.summary())
        );
        for d in &enhanced.details {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_DETECTION,
                &format!("   Detail: {d}")
            );
        }
        let enhanced_ok = enhanced.passed();
        let enhanced_verify_fail_reason = (!enhanced_ok).then_some(enhanced.message);
        let quality_passed = quality_passed && enhanced_ok;
        let quality_passed_check = if let Some(reason) = &enhanced_verify_fail_reason {
            CheckResult::Failed(reason.clone())
        } else if !pure_media_compressed {
            CheckResult::Failed("Pure media exceeds the delivery size policy".into())
        } else if ultimate_mode {
            // Phase 3 measures the final product after all search stages.
            CheckResult::NotChecked
        } else if quality_passed {
            CheckResult::Passed
        } else if lossless_integrity_ok == Some(false) {
            CheckResult::Failed("Lossless integrity check failed".into())
        } else if lossless_integrity_ok == Some(true) {
            CheckResult::Passed
        } else if !ssim_ok {
            CheckResult::Failed("SSIM below target".into())
        } else {
            CheckResult::Failed("Quality gate failed".into())
        };

        let total_file_pct = super::calc_change_pct_for_input_size(
            input_measurement.total_file_size,
            output_measurement.total_file_size,
        );
        let output_overhead_pct = if output_measurement.total_file_size == 0 {
            0.0
        } else {
            crate::numeric_cast::u64_to_f64(output_container_overhead)
                / crate::numeric_cast::u64_to_f64(output_measurement.total_file_size)
                * 100.0
        };
        if size_change_pct < 0.0_f64 && total_file_pct > 0.0_f64 {
            crate::log_detail!(&format!(
                "Pure media compressed ({size_change_pct:+.3}%) while total file grew ({total_file_pct:+.1}%)"
            ));
        }
        if output_overhead_pct > 10.0 || (size_change_pct < 0.0 && total_file_pct > 0.0) {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_DETECTION,
                &format!(
                    "Container/metadata overhead: {overhead} ({output_overhead_pct:.1}% of output)",
                    overhead = crate::format_bytes(output_container_overhead)
                )
            );
        }

        confidence_detail.print_report();

        Ok(ExploreResult {
            optimal_crf: final_crf,
            output_size: output_measurement.total_file_size,
            size_change_pct,
            ssim,
            psnr: None,
            ms_ssim: None,
            ssim_all: None,
            ms_ssim_passed: match lossless_integrity_ok {
                Some(true) => CheckResult::Passed,
                Some(false) => CheckResult::Failed("Lossless integrity check failed".into()),
                None => CheckResult::NotChecked,
            },
            ultimate_quality_passed: CheckResult::NotChecked,
            quality_rejection_code: None,
            local_frames: None,
            ms_ssim_score: None,
            used_fallback: false,
            iterations,
            size_target_met: if pure_media_compressed {
                CheckResult::Passed
            } else {
                CheckResult::Failed("Pure media exceeds the delivery size policy".into())
            },
            quality_passed: quality_passed_check,
            enhanced_verify_fail_reason,
            log: Vec::new(),
            confidence,
            confidence_detail,
            actual_min_ssim: min_ssim,
            input_pure_media_size,
            output_pure_media_size: final_pure_media_size,
            container_overhead: output_container_overhead,
            // Search metrics belong to locator candidates.  The verifier fills
            // these fields from the materialized final product.
            vmaf_y_score: None,
            vmaf_mean: None,
            cambi_score: None,
            cambi_source: None,
            cambi_added: None,
            exact_samples: None,
            psnr_uv_score: None,
            early_insight_triggered,
            ultimate_mode,
        })
    }

    fn evaluate_metrics_and_integrity(
        input: &std::path::Path,
        output: &std::path::Path,
        final_pure_media_size: u64,
        ultimate_mode: bool,
        input_is_animated_image_like: bool,
        final_crf: f32,
    ) -> anyhow::Result<(Option<f64>, Option<bool>)> {
        let (ssim, lossless_integrity_ok) = if ultimate_mode {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_DETECTION,
                "Ultimate mode: skipping SSIM in settle phase; final 3D gate owns quality \
                 validation"
            );
            (None, None)
        } else if input_is_animated_image_like
            && crate::float_compare::approx_eq_crf(final_crf, 0.0)
        {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_DETECTION,
                "GIF CRF=0 (lossless): skipping SSIM/VMAF — running integrity check instead"
            );
            let integrity_ok = match super::stream_analysis::check_lossless_integrity(
                input,
                output,
                final_pure_media_size,
                true,
            ) {
                Ok(v) => v,
                Err(e) => {
                    crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                        "explore_gpu_integrity",
                        format!("Lossless integrity check failed to execute: {e}"),
                    );
                    false
                }
            };
            if integrity_ok {
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_PHASE_3,
                    "INTEGRITY CHECK: PASSED"
                );
                crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                    "lossless_integrity_quality_gate",
                    "GIF CRF=0: quality gate uses integrity check, not measured SSIM",
                );
            } else {
                crate::media_conversion_gate::explore_gpu_coarse_explore_audit(
                    "explore_gpu_integrity",
                    "INTEGRITY CHECK: FAILED (possible encode error)",
                );
            }
            (None, Some(integrity_ok))
        } else {
            (calculate_ssim_enhanced(input, output)?, None)
        };

        if let Some(s) = ssim {
            let ok = crate::media_conversion_gate::ui_icon_pick(
                crate::modern_ui::symbols::SUCCESS,
                crate::modern_ui::symbols::plain::SUCCESS,
            );
            let quality_hint = if s >= crate::constants::SSIM_GRADE_EXCELLENT {
                format!(
                    "{ok} {}",
                    crate::infra::static_logs::messages::VAL_EXCELLENT
                )
            } else if s >= crate::constants::SSIM_GRADE_GOOD {
                format!(
                    "{ok} {}",
                    crate::infra::static_logs::messages::VAL_VERY_GOOD
                )
            } else if s >= crate::constants::SSIM_GRADE_ACCEPTABLE {
                crate::infra::static_logs::messages::VAL_GOOD.to_string()
            } else {
                "Below threshold".to_string()
            };
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_3,
                &format!("SSIM: {s:.6} {quality_hint}")
            );
        } else if let Some(integrity_ok) = lossless_integrity_ok {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_3,
                &format!(
                    "SSIM not measured (lossless integrity gate: {})",
                    if integrity_ok { "passed" } else { "failed" }
                )
            );
        } else {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_PHASE_3,
                "SSIM calculation skipped or unavailable"
            );
        }

        Ok((ssim, lossless_integrity_ok))
    }

    fn calculate_exploration_confidence(
        ultimate_mode: bool,
        duration: f32,
        iterations: u32,
        ssim: Option<f64>,
        min_ssim: f64,
        input_size: u64,
        final_pure_media_size: u64,
        tracking: &TrackingState,
        quality_passed: &mut bool,
        lossless_integrity_ok: Option<bool>,
    ) -> (Option<f64>, super::ConfidenceBreakdown) {
        if ultimate_mode {
            let max_iter = calculate_max_iterations_for_duration(duration, true);
            let (conf, detail) = super::measured_exploration_confidence_ultimate(
                tracking.best_vmaf,
                tracking.best_psnr_uv,
                iterations,
                max_iter.max(1),
            );
            let confidence_detail = detail;
            let overall_confidence = conf;
            let confidence = if overall_confidence.is_none() {
                tracing::warn!(
                    target: "mfb.algorithm",
                    pipeline = "video_exploration",
                    branch = "overall_confidence_rejected",
                    "GPU coarse search overall confidence rejected (non-finite aggregate)"
                );
                if lossless_integrity_ok != Some(true) {
                    *quality_passed = false;
                }
                None
            } else {
                overall_confidence
            };

            (confidence, confidence_detail)
        } else {
            let max_iter = calculate_max_iterations_for_duration(duration, false).max(1);
            let (mut overall_confidence, mut confidence_detail) =
                super::measured_exploration_confidence(ssim, min_ssim, iterations, max_iter);
            if let Some(size_margin) =
                super::exploration_size_margin_from_output(input_size, final_pure_media_size)
            {
                confidence_detail.margin_safety = Some(
                    confidence_detail
                        .margin_safety
                        .map_or(size_margin, |existing| existing.max(size_margin)),
                );
                overall_confidence = confidence_detail.overall();
            }
            let confidence = if overall_confidence.is_none() {
                tracing::warn!(
                    target: "mfb.algorithm",
                    pipeline = "video_exploration",
                    branch = "overall_confidence_rejected",
                    "GPU coarse search overall confidence rejected (non-finite aggregate)"
                );
                if lossless_integrity_ok != Some(true) {
                    *quality_passed = false;
                }
                None
            } else {
                overall_confidence
            };

            (confidence, confidence_detail)
        }
    }
}

fn search_anchor_crf(baseline_crf: f32, warm_start_crf: Option<f32>, max_crf: f32) -> f32 {
    crate::media_conversion_gate::explore_search_anchor_crf_or_baseline(
        warm_start_crf,
        baseline_crf,
    )
    .clamp(ABSOLUTE_MIN_CRF, max_crf)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HevcPresetPlan {
    search_preset: EncoderPreset,
    final_output_preset: EncoderPreset,
}

fn hevc_preset_plan(
    requested_preset: EncoderPreset,
    ultimate_mode: bool,
    archive_mode: bool,
) -> HevcPresetPlan {
    let final_output_preset = if archive_mode {
        EncoderPreset::Veryslow
    } else {
        requested_preset.sanitize_hevc()
    };
    let search_preset = if ultimate_mode && final_output_preset == EncoderPreset::Slower {
        EncoderPreset::Slow
    } else {
        final_output_preset
    };

    HevcPresetPlan {
        search_preset,
        final_output_preset,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Av1PresetPlan {
    search_preset: EncoderPreset,
    final_output_preset: EncoderPreset,
}

fn av1_preset_plan(
    requested_preset: EncoderPreset,
    ultimate_mode: bool,
    archive_mode: bool,
) -> Av1PresetPlan {
    let final_output_preset = if archive_mode {
        EncoderPreset::Veryslow
    } else {
        requested_preset.sanitize_av1()
    };
    let search_preset = if ultimate_mode && final_output_preset == EncoderPreset::Slower {
        EncoderPreset::Slow
    } else {
        final_output_preset
    };

    Av1PresetPlan {
        search_preset,
        final_output_preset,
    }
}

fn run_hevc_gpu_search(
    req: &GpuSearchRequest,
    search_preset: EncoderPreset,
    final_output_preset: EncoderPreset,
    initial_crf: f32,
) -> Result<ExploreResult> {
    run_hevc_gpu_search_to_output(
        req,
        search_preset,
        final_output_preset,
        initial_crf,
        &req.output,
    )
}

fn run_hevc_gpu_search_to_output(
    req: &GpuSearchRequest,
    search_preset: EncoderPreset,
    final_output_preset: EncoderPreset,
    initial_crf: f32,
    output_path: &Path,
) -> Result<ExploreResult> {
    let (max_crf, min_ssim) = req.thresholds(VideoEncoder::Hevc)?;
    explore(GpuSearchArgs {
        input: req.prepared_input.as_deref().unwrap_or(&req.input),
        payload_source: &req.input,
        source: req.source,
        output: output_path,
        encoder: VideoEncoder::Hevc,
        vf_args: req.vf_args.clone(),
        initial_crf: initial_crf.clamp(ABSOLUTE_MIN_CRF, max_crf),
        max_crf,
        min_ssim,
        flags: req.flags.clone(),
        max_threads: req.max_threads,
        hdr_x265_params: req.hdr_x265_params.clone(),
        preset: search_preset,
        final_output_preset,
    })
}

/// Unified HEVC quality exploration with GPU acceleration.
///
/// # Errors
/// Returns an error if exploration fails.
pub fn explore_hevc_with_gpu(req: &GpuSearchRequest) -> Result<ExploreResult> {
    let (max_crf, _) = calculate_smart_thresholds(req.baseline_crf, VideoEncoder::Hevc);
    let screening_anchor = search_anchor_crf(req.baseline_crf, req.warm_start_crf, max_crf);
    let plan = hevc_preset_plan(
        req.preset,
        req.flags.features.ultimate_mode,
        req.flags.features.archive_mode,
    );

    if plan.search_preset != plan.final_output_preset {
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_STRATEGY,
            &format!(
                "HEVC Ultimate pipeline: search preset {s} → final preset {f} at settled CRF",
                s = plan
                    .search_preset
                    .hevc_name_for_archive(req.flags.features.archive_mode),
                f = plan
                    .final_output_preset
                    .hevc_name_for_archive(req.flags.features.archive_mode)
            )
        );
    }

    run_hevc_gpu_search(
        req,
        plan.search_preset,
        plan.final_output_preset,
        screening_anchor,
    )
}

/// Unified AV1 quality exploration with GPU acceleration.
///
/// # Errors
/// Returns an error if exploration fails.
pub fn explore_av1_with_gpu(req: &GpuSearchRequest) -> Result<ExploreResult> {
    let (max_crf, min_ssim) = req.thresholds(VideoEncoder::Av1)?;
    let search_anchor_crf = search_anchor_crf(req.baseline_crf, req.warm_start_crf, max_crf);
    let plan = av1_preset_plan(
        req.preset,
        req.flags.features.ultimate_mode,
        req.flags.features.archive_mode,
    );

    if plan.search_preset != plan.final_output_preset {
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_STRATEGY,
            &format!(
                "AV1 Ultimate pipeline: search preset {s} → final preset {f} at settled CRF",
                s = plan.search_preset.x26x_name(),
                f = plan.final_output_preset.x26x_name()
            )
        );
    }

    explore(GpuSearchArgs {
        input: req.prepared_input.as_deref().unwrap_or(&req.input),
        payload_source: &req.input,
        source: req.source,
        output: &req.output,
        encoder: VideoEncoder::Av1,
        vf_args: req.vf_args.clone(),
        initial_crf: search_anchor_crf.clamp(ABSOLUTE_MIN_CRF, max_crf),
        max_crf,
        min_ssim,
        flags: req.flags.clone(),
        max_threads: req.max_threads,
        hdr_x265_params: None, // AV1 doesn't use x265 params
        preset: plan.search_preset,
        final_output_preset: plan.final_output_preset,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        ExplorationSamplingProfile, FineTuneEncoder, FineTuneQualityMode, GifSourceProfile,
        StreamMappingMode, UltimateQualityBaselines, UltimateQualityMetrics, av1_preset_plan,
        build_color_args_from_probe, evaluate_ultimate_quality_gate, format_quality_check_line,
        hevc_preset_plan, pick_pix_fmt, search_anchor_crf, should_probe_crf_zero_from_phase4,
    };
    use crate::ffprobe::{FFprobeAudioInfo, FFprobeHdrInfo, FFprobeResult, FFprobeSubtitleInfo};
    use crate::types::CheckResult;
    use crate::types::EncoderPreset;
    use crate::video_explorer::ExploreResult;
    use crate::video_explorer::VideoEncoder;
    const ABSOLUTE_MIN_CRF: f32 = super::ABSOLUTE_MIN_CRF;

    fn metrics_below_ultimate_sanity_floor(vmaf_y: f64, psnr_uv: (f64, f64)) -> bool {
        vmaf_y < crate::constants::EXPLORATION_VMAF_Y_SANITY_FLOOR
            || psnr_uv.0.min(psnr_uv.1) < crate::constants::EXPLORATION_PSNR_UV_SANITY_FLOOR
    }

    fn both_metrics_below_ultimate_sanity_floor(vmaf_y: f64, psnr_uv: (f64, f64)) -> bool {
        vmaf_y < crate::constants::EXPLORATION_VMAF_Y_SANITY_FLOOR
            && psnr_uv.0.min(psnr_uv.1) < crate::constants::EXPLORATION_PSNR_UV_SANITY_FLOOR
    }

    fn mock_probe() -> FFprobeResult {
        FFprobeResult {
            format_name: "mov".to_string(),
            duration: Some(1.0),
            size: 1,
            bit_rate: None,
            video_codec: "hevc".to_string(),
            video_codec_long: "H.265 / HEVC".to_string(),
            width: 3840,
            height: 2160,
            frame_rate: Some(24.0),
            avg_frame_rate: Some(24.0),
            frame_count: Some(24),
            pix_fmt: "yuv420p".to_string(),
            color_space: Some("bt709".to_string()),
            color_transfer: None,
            color_primaries: Some("bt709".to_string()),
            bit_depth: None,
            bit_depth_inferred_from_pix_fmt: false,
            audio: FFprobeAudioInfo::default(),
            profile: None,
            level: None,
            max_b_frames: Some(0),
            encoder_settings: None,
            video_bit_rate: None,
            refs: None,
            hdr: FFprobeHdrInfo::default(),
            subtitles: FFprobeSubtitleInfo::default(),
            is_variable_frame_rate: false,
            stream_index: 0,
            tags: std::collections::HashMap::new(),
            loop_count: None,
            frame_types: Vec::new(),
            pts_deltas: Vec::new(),
            mv_magnitudes: Vec::new(),
            pkt_sizes: Vec::new(),
        }
    }

    #[test]
    fn descent_tests_the_floor_once_and_respects_encoder_precision() {
        use super::lower_crf;
        for (encoder, first) in [(VideoEncoder::Hevc, 23.0_f32), (VideoEncoder::Av1, 30.0)] {
            let step = first / 1.5;
            let next = lower_crf(encoder, first, step, 0.0).unwrap();
            assert!(next > 0.0 && next < step);
            assert_eq!(lower_crf(encoder, next, step, 0.0), Some(0.0));
            assert_eq!(lower_crf(encoder, 0.0, step, 0.0), None);
            assert!(super::encoder_crf(encoder, 0.0).is_finite());
        }
        assert_eq!(lower_crf(VideoEncoder::Av1, 2.0, 0.01, 0.0), Some(1.75));
        assert_eq!(lower_crf(VideoEncoder::Av1, 2.0, 8.0, 1.1), Some(1.25));
        assert_eq!(lower_crf(VideoEncoder::Av1, 1.25, 8.0, 1.1), None);
    }

    #[test]
    fn rehearsal_retry_requires_complete_rejection_and_uses_a_distinct_lossy_tick() {
        use super::rehearsal_retry;
        let mut measured = ExploreResult {
            optimal_crf: 22.0,
            input_pure_media_size: 1000,
            output_pure_media_size: 500,
            size_target_met: CheckResult::Passed,
            ultimate_mode: true,
            ultimate_quality_passed: CheckResult::Failed("detail".into()),
            quality_rejection_code: Some("detail_loss"),
            vmaf_y_score: Some(99.0),
            vmaf_mean: Some(99.4),
            psnr_uv_score: Some((51.0, 50.0)),
            cambi_source: Some(0.7),
            cambi_added: Some(0.3),
            cambi_score: Some(1.0),
            ..Default::default()
        };
        let retry = |r: &ExploreResult| rehearsal_retry(VideoEncoder::Hevc, r);
        assert_eq!(retry(&measured), Some(("detail_loss", 22.0, 19.0)));
        let mut second = measured.clone();
        second.optimal_crf = 19.0;
        second.output_pure_media_size = 600;
        let next = |r: &ExploreResult, audio| {
            super::measured_retry(VideoEncoder::Hevc, &measured, r, audio)
        };
        // With 400 bytes reserved for audio, the video doubled from 100 to 200
        // bytes. The next step uses the remaining 600 byte video budget.
        let target = next(&second, 400).expect("room for another comparison");
        assert_eq!(target.reason, "detail_loss");
        assert_eq!(target.crf.to_bits(), 15.43_f32.to_bits());
        assert!(next(&second, 500).is_none());
        assert!(next(&second, 499).is_none());
        for payload in [499, 500, 990, 1_000] {
            second.output_pure_media_size = payload;
            assert!(next(&second, 0).is_none());
        }
        second.output_pure_media_size = 600;
        second.ultimate_quality_passed = CheckResult::Passed;
        assert!(next(&second, 400).is_none());
        second.ultimate_quality_passed = CheckResult::Failed("detail".into());
        second.cambi_source = None;
        assert!(next(&second, 400).is_none());
        measured.output_pure_media_size = 999;
        assert_eq!(retry(&measured), Some(("detail_loss", 22.0, 21.99)));
        assert_eq!(
            rehearsal_retry(VideoEncoder::Av1, &measured),
            Some(("detail_loss", 22.0, 21.75))
        );
        for (encoder, floor) in [(VideoEncoder::Hevc, 0.02), (VideoEncoder::Av1, 0.25)] {
            measured.optimal_crf = floor;
            assert!(rehearsal_retry(encoder, &measured).is_none());
        }
        measured.optimal_crf = 22.0;
        measured.output_pure_media_size = 1000;
        assert!(retry(&measured).is_none());
        measured.output_pure_media_size = 500;
        measured.ultimate_quality_passed = CheckResult::Passed;
        assert!(retry(&measured).is_none());
        measured.ultimate_quality_passed = CheckResult::Failed("detail".into());
        measured.cambi_source = None;
        assert!(retry(&measured).is_none());
    }

    #[test]
    fn an_erased_texture_does_not_set_the_rate_of_a_detailed_video() {
        let mut first = ExploreResult {
            optimal_crf: 23.0,
            input_pure_media_size: 525_000,
            output_pure_media_size: 1_500,
            size_target_met: CheckResult::Passed,
            ultimate_mode: true,
            ultimate_quality_passed: CheckResult::Failed("vmaf".into()),
            quality_rejection_code: Some("vmaf_low"),
            vmaf_y_score: Some(69.0),
            vmaf_mean: Some(69.5),
            psnr_uv_score: Some((51.0, 50.0)),
            cambi_source: Some(0.0),
            cambi_added: Some(0.0),
            cambi_score: Some(0.0),
            local_frames: Some(super::super::LocalFrameCounts {
                detail: 24,
                steps: 0,
                both: 0,
            }),
            ..Default::default()
        };
        let mut next = first.clone();
        next.optimal_crf = 17.02;
        next.output_pure_media_size = 60_000;
        next.vmaf_y_score = Some(76.0);
        next.vmaf_mean = Some(76.5);
        let predict = |a: &ExploreResult, b: &ExploreResult| {
            super::measured_retry(VideoEncoder::Hevc, a, b, 0)
        };
        let probe = predict(&first, &next).unwrap();
        assert_eq!(probe.crf.to_bits(), 11.04_f32.to_bits());
        assert!(super::measured_retry(VideoEncoder::Av1, &first, &next, 0).is_none());
        next.output_pure_media_size = 205_000;
        assert!(predict(&first, &next).is_none());
        next.output_pure_media_size = 60_000;
        first.local_frames = None;
        assert!(predict(&first, &next).is_none());
        first.local_frames = next.local_frames;
        next.vmaf_y_score = first.vmaf_y_score;
        assert!(predict(&first, &next).is_none());
    }

    #[test]
    fn advanced_quality_retries_cover_isolated_passing_ticks() {
        for (encoder, small, last) in [
            (VideoEncoder::Hevc, true, 400),
            (VideoEncoder::Hevc, false, 25),
            (VideoEncoder::Av1, true, 8),
            (VideoEncoder::Av1, false, 3),
        ] {
            for duration in [1.0, 12.0] {
                let (dense, extra) = super::quality_retry_offsets(encoder, small, duration, true);
                assert_eq!(extra, &[0_u32; 0]);
                let stride = super::crf_stride(encoder);
                let trials = (1..=dense).map(|offset| super::crf_value(1000 + offset * stride));
                for island in 1..=last {
                    let wanted = 1000 + stride * island;
                    assert_eq!(
                        trials
                            .clone()
                            .position(|v| super::CrfCache::<u64>::key(v) == Some(wanted)),
                        usize::try_from(island - 1).ok()
                    );
                }
                assert_eq!(dense, last);
            }
        }
    }

    #[test]
    fn gpu_estimates_cannot_prune_ultimate_cpu_candidates() {
        for hint in [0.25, 20.0, 48.0] {
            for score in [None, Some(0.5), Some(0.995)] {
                for tuned in [false, true] {
                    let (lo, hi) =
                        super::ExploreSession::derive_cpu_range(true, 32.0, score, tuned, hint);
                    assert_eq!(lo.to_bits(), super::ABSOLUTE_MIN_CRF.to_bits());
                    assert_eq!(hi.to_bits(), 32.0_f32.to_bits());
                    let (lo, hi) =
                        super::ExploreSession::derive_cpu_range(false, 32.0, score, tuned, hint);
                    assert!(lo <= hi && hi <= 32.0);
                }
            }
        }
    }

    #[test]
    fn a_long_anchor_walk_does_not_consume_final_grid_precision() -> anyhow::Result<()> {
        for encoder in [VideoEncoder::Hevc, VideoEncoder::Av1] {
            let stride = super::crf_stride(encoder);
            let mut best = 400;
            let mut probes = 0;
            super::refine_crf(encoder, 0.0, 4.0, |crf| {
                let key = super::CrfCache::<u64>::key(crf).unwrap();
                probes += 1;
                if key > 200 {
                    best = key;
                    return Ok(true);
                }
                Ok(false)
            })?;
            assert_eq!(best, 200 + stride);
            assert!(probes <= 13);
        }
        Ok(())
    }

    #[test]
    fn final_search_matches_local_exhaustive_crf_grid() -> anyhow::Result<()> {
        for encoder in [VideoEncoder::Hevc, VideoEncoder::Av1] {
            let stride = super::crf_stride(encoder);
            for boundary in 1..=64 {
                let mut tried = std::collections::BTreeSet::new();
                let mut winner = 64;
                let fits = |key| key >= boundary || (boundary > 4 && key + 3 == boundary);
                super::refine_crf(encoder, 0.0, super::crf_value(64 * stride), |crf| {
                    let key = super::CrfCache::<u64>::key(crf).unwrap();
                    assert_eq!(key % stride, 0);
                    assert!(tried.insert(key));
                    if fits(key / stride) {
                        assert!(key / stride < winner);
                        winner = key / stride;
                        return Ok(true);
                    }
                    Ok(false)
                })?;
                assert_eq!(Some(winner), (1..=64).find(|&key| fits(key)));
            }
        }
        Ok(())
    }

    #[test]
    fn svt_requires_the_requested_quarter_step_including_zero() {
        for (request, actual) in [(7.24_f32, 7.25_f32), (7.51, 7.50), (0.0, 0.0)] {
            let crf = super::encoder_crf(VideoEncoder::Av1, request);
            assert_eq!(crf.to_bits(), actual.to_bits());
            let config =
                format!("Svt[info]: SVT [config]: BRC mode / rate factor : CRF / {actual:.2}");
            assert!(super::verify_svt_crf(&config, crf).is_ok());
            assert!(super::verify_svt_crf(&config, 35.0).is_err());
            assert!(super::verify_svt_crf("comment: CRF / 7.25", crf).is_err());
        }
    }

    #[test]
    fn requested_ssim_floor_survives_adaptive_search_and_delivery() -> anyhow::Result<()> {
        for (encoder, baseline_crf) in [
            (VideoEncoder::Hevc, crate::constants::CRF_HEVC_DEFAULT),
            (VideoEncoder::Av1, crate::constants::CRF_AV1_DEFAULT),
        ] {
            let mut req = super::GpuSearchRequest {
                input: "input.mp4".into(),
                source: crate::StrictPureMediaMeasurement {
                    video_packet_bytes: 100,
                    audio_packet_bytes: 0,
                    total_file_size: 120,
                },
                prepared_input: None,
                output: "output.mp4".into(),
                vf_args: Vec::new(),
                baseline_crf,
                warm_start_crf: None,
                flags: super::GpuSearchFlags::default(),
                min_ssim: crate::constants::MIN_SSIM_DEFAULT,
                max_threads: 1,
                hdr_x265_params: None,
                preset: EncoderPreset::Medium,
            };
            let adaptive = super::calculate_smart_thresholds(baseline_crf, encoder);
            let (max_crf, actual_min_ssim) = req.thresholds(encoder)?;
            assert_eq!(max_crf.to_bits(), adaptive.0.to_bits());
            let accepted = |ssim| {
                ExploreResult {
                    optimal_crf: baseline_crf,
                    quality_passed: CheckResult::Passed,
                    size_target_met: CheckResult::Passed,
                    ms_ssim_passed: CheckResult::Passed,
                    confidence: Some(0.99),
                    ssim: Some(ssim),
                    actual_min_ssim,
                    ..Default::default()
                }
                .sealed()
                .pipeline_acceptable(true, true)
            };
            assert!(!accepted(0.945));
            assert!(accepted(req.min_ssim));

            req.min_ssim = 0.0;
            assert_eq!(req.thresholds(encoder)?, adaptive);
            req.min_ssim = f64::NAN;
            assert!(req.thresholds(encoder).is_err());
            req.flags.features.ultimate_mode = true;
            assert_eq!(req.thresholds(encoder)?, adaptive);
        }
        Ok(())
    }

    #[test]
    fn test_search_anchor_crf_uses_warm_start_backoff_and_clamp() {
        let result1 = search_anchor_crf(24.0, Some(20.0), 30.0);
        assert!((result1 - 18.0).abs() < f32::EPSILON);

        let result2 = search_anchor_crf(4.0, Some(1.0), 30.0);
        assert!((result2 - ABSOLUTE_MIN_CRF).abs() < f32::EPSILON);

        let result3 = search_anchor_crf(12.0, None, 10.0);
        assert!((result3 - 10.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_phase4_crf0_probe_requires_near_floor() {
        assert!(should_probe_crf_zero_from_phase4(0.25));
        assert!(should_probe_crf_zero_from_phase4(1.0));
        assert!(!should_probe_crf_zero_from_phase4(0.0));
        assert!(!should_probe_crf_zero_from_phase4(1.01));
        assert!(!should_probe_crf_zero_from_phase4(26.75));
    }

    #[test]
    fn test_pick_pix_fmt_uses_10_bit_for_hdr_transfer_without_explicit_depth() {
        let mut probe = mock_probe();
        probe.color_transfer = Some(crate::constants::HDR_TRANSFER_PQ.to_string());
        probe.color_space = Some("bt2020nc".to_string());
        probe.color_primaries = Some("bt2020".to_string());

        assert_eq!(pick_pix_fmt(&probe), "yuv420p10le");
    }

    #[test]
    fn test_pick_pix_fmt_preserves_inferred_10_bit_precision() {
        let mut probe = mock_probe();
        probe.bit_depth = Some(10);
        probe.bit_depth_inferred_from_pix_fmt = true;
        probe.pix_fmt = "yuv420p10le".to_string();

        assert_eq!(pick_pix_fmt(&probe), "yuv420p10le");
    }

    #[test]
    fn test_build_color_args_from_probe_normalizes_yuv_colorspace() {
        let mut probe = mock_probe();
        probe.color_space = Some("bt2020_ncl".to_string());
        probe.color_transfer = Some(crate::constants::HDR_TRANSFER_PQ.to_string());
        probe.color_primaries = Some("bt2020".to_string());

        assert_eq!(
            build_color_args_from_probe(&probe),
            vec![
                "-colorspace",
                "bt2020nc",
                "-color_trc",
                crate::constants::HDR_TRANSFER_PQ,
                "-color_primaries",
                "bt2020"
            ]
        );
    }

    #[test]
    fn test_build_color_args_from_probe_skips_rgb_matrix_for_yuv_output() {
        let mut probe = mock_probe();
        probe.color_space = Some("rgb".to_string());
        probe.color_transfer = Some("bt709".to_string());
        probe.color_primaries = Some("bt709".to_string());

        assert_eq!(
            build_color_args_from_probe(&probe),
            vec!["-color_trc", "bt709", "-color_primaries", "bt709"]
        );
    }

    #[test]
    fn test_inject_hdr_metadata_skips_hlg_static_metadata() {
        let mut probe = mock_probe();
        probe.pix_fmt = "yuv420p10le".to_string();
        probe.color_space = Some("bt2020nc".to_string());
        probe.color_transfer = Some(crate::constants::HDR_TRANSFER_HLG.to_string());
        probe.color_primaries = Some("bt2020".to_string());
        probe.hdr = FFprobeHdrInfo {
            mastering_display: Some(
                "G(8500,39850)B(6550,2300)R(35400,14600)WP(15635,16450)L(10000000,1)".to_string(),
            ),
            max_cll: Some("1000,400".to_string()),
            ..Default::default()
        };

        let encoder = FineTuneEncoder {
            mux_metadata: Vec::new(),
            input: std::path::Path::new("/tmp/input.mp4"),
            output: std::path::Path::new("/tmp/output.mp4"),
            encoder: VideoEncoder::Hevc,
            vf_args: Vec::new(),
            max_threads: 1,
            hdr_x265_params: None,
            probe_info: Some(&probe),
            apple_compat: false,
            archive_mode: false,
            input_size: 1,
            duration: 1.0,
            quality_mode: FineTuneQualityMode::Standard,
            stream_mapping: StreamMappingMode::AllStreams,
            media_profile: super::super::EncodeMediaProfile {
                is_animated: false,
                pts_integrity: crate::ffprobe_json::PtsIntegrity::Healthy,
                movie_clock: None,
            },
            gif_source: GifSourceProfile::Other,
            sampling_profile: ExplorationSamplingProfile::FullTimeline,
            audio_strategy: super::AudioTranscodeStrategy::Copy,
            progress_host: None,
        };

        assert_eq!(encoder.inject_hdr_metadata(None), None);
        assert_eq!(
            encoder.inject_hdr_metadata(Some("bframes=0".to_string())),
            Some("bframes=0".to_string())
        );
    }

    #[test]
    fn test_inject_hdr_metadata_backfills_hdr10_flags_for_hdr10plus_json() {
        let mut probe = mock_probe();
        probe.pix_fmt = "yuv420p10le".to_string();
        probe.color_space = Some("bt2020nc".to_string());
        probe.color_transfer = Some(crate::constants::HDR_TRANSFER_PQ.to_string());
        probe.color_primaries = Some("bt2020".to_string());

        let encoder = FineTuneEncoder {
            mux_metadata: Vec::new(),
            input: std::path::Path::new("/tmp/input.mp4"),
            output: std::path::Path::new("/tmp/output.mp4"),
            encoder: VideoEncoder::Hevc,
            vf_args: Vec::new(),
            max_threads: 1,
            hdr_x265_params: Some("dhdr10-info=/tmp/hdr10plus.json".to_string()),
            probe_info: Some(&probe),
            apple_compat: false,
            archive_mode: false,
            input_size: 1,
            duration: 1.0,
            quality_mode: FineTuneQualityMode::Standard,
            stream_mapping: StreamMappingMode::AllStreams,
            media_profile: super::super::EncodeMediaProfile {
                is_animated: false,
                pts_integrity: crate::ffprobe_json::PtsIntegrity::Healthy,
                movie_clock: None,
            },
            gif_source: GifSourceProfile::Other,
            sampling_profile: ExplorationSamplingProfile::FullTimeline,
            audio_strategy: super::AudioTranscodeStrategy::Copy,
            progress_host: None,
        };

        assert_eq!(
            encoder.inject_hdr_metadata(Some("dhdr10-info=/tmp/hdr10plus.json".to_string())),
            Some("dhdr10-info=/tmp/hdr10plus.json:hdr10=1:hdr-opt=1:repeat-headers=1".to_string())
        );
    }

    #[test]
    fn test_inject_hdr_metadata_backfills_hdr10_flags_for_pq_probe_without_existing_params() {
        let mut probe = mock_probe();
        probe.pix_fmt = "yuv420p10le".to_string();
        probe.color_space = Some("bt2020nc".to_string());
        probe.color_transfer = Some(crate::constants::HDR_TRANSFER_PQ.to_string());
        probe.color_primaries = Some("bt2020".to_string());

        let encoder = FineTuneEncoder {
            mux_metadata: Vec::new(),
            input: std::path::Path::new("/tmp/input.mp4"),
            output: std::path::Path::new("/tmp/output.mp4"),
            encoder: VideoEncoder::Hevc,
            vf_args: Vec::new(),
            max_threads: 1,
            hdr_x265_params: None,
            probe_info: Some(&probe),
            apple_compat: false,
            archive_mode: false,
            input_size: 1,
            duration: 1.0,
            quality_mode: FineTuneQualityMode::Standard,
            stream_mapping: StreamMappingMode::AllStreams,
            media_profile: super::super::EncodeMediaProfile {
                is_animated: false,
                pts_integrity: crate::ffprobe_json::PtsIntegrity::Healthy,
                movie_clock: None,
            },
            gif_source: GifSourceProfile::Other,
            sampling_profile: ExplorationSamplingProfile::FullTimeline,
            audio_strategy: super::AudioTranscodeStrategy::Copy,
            progress_host: None,
        };

        assert_eq!(
            encoder.inject_hdr_metadata(None),
            Some("hdr10=1:hdr-opt=1:repeat-headers=1".to_string())
        );
    }

    #[test]
    fn test_hevc_preset_plan_uses_single_pipeline_for_ultimate_slower() {
        let plan = hevc_preset_plan(EncoderPreset::Slower, true, false);

        assert_eq!(plan.search_preset, EncoderPreset::Slow);
        assert_eq!(plan.final_output_preset, EncoderPreset::Slower);
    }

    #[test]
    fn test_hevc_preset_plan_keeps_same_preset_outside_ultimate_slower() {
        let normal = hevc_preset_plan(EncoderPreset::Slow, false, false);
        let ultimate_slow = hevc_preset_plan(EncoderPreset::Slow, true, false);

        assert_eq!(normal.search_preset, EncoderPreset::Slow);
        assert_eq!(normal.final_output_preset, EncoderPreset::Slow);
        assert_eq!(ultimate_slow.search_preset, EncoderPreset::Slow);
        assert_eq!(ultimate_slow.final_output_preset, EncoderPreset::Slow);
    }

    #[test]
    fn test_av1_preset_plan_parity_with_hevc_ultimate_slower() {
        let plan = av1_preset_plan(EncoderPreset::Slower, true, false);
        assert_eq!(plan.search_preset, EncoderPreset::Slow);
        assert_eq!(plan.final_output_preset, EncoderPreset::Slower);
    }

    #[test]
    fn test_av1_preset_plan_clamps_fast_presets_to_medium() {
        let plan = av1_preset_plan(EncoderPreset::Ultrafast, false, false);
        assert_eq!(plan.search_preset, EncoderPreset::Medium);
        assert_eq!(plan.final_output_preset, EncoderPreset::Medium);
    }

    #[test]
    fn test_archive_preset_plans_preserve_slowest_available() {
        let hevc = hevc_preset_plan(EncoderPreset::Medium, false, true);
        let av1 = av1_preset_plan(EncoderPreset::Medium, false, true);

        assert_eq!(hevc.search_preset, EncoderPreset::Veryslow);
        assert_eq!(hevc.final_output_preset, EncoderPreset::Veryslow);
        assert_eq!(av1.search_preset, EncoderPreset::Veryslow);
        assert_eq!(av1.final_output_preset, EncoderPreset::Veryslow);
    }

    #[test]
    fn adaptive_cambi_never_relaxes_for_a_banded_input_without_exact_samples() {
        let limits = crate::video_explorer::VideoQualityLimits::DEFAULT;
        for (base, max) in [(0.0, 1.0), (2.5, 3.5), (5.5, 6.0), (6.0, 6.0), (40.0, 6.0)] {
            assert!((limits.ceiling(base, false) - max).abs() < f64::EPSILON);
        }
        let accept = |base, out, exact| {
            limits.accepts(Some(99.0), Some((60.0, 60.0)), Some(out), base, exact)
        };
        assert!(accept(Some(10.0), 10.0, true));
        assert!(!accept(Some(10.0), 10.0, false));
        assert!(!accept(Some(10.0), 7.0, true));
        assert!(!accept(Some(10.0), 10.1, true));
        assert!(!accept(Some(0.2), 2.0, false));
        assert!(!accept(Some(0.2), -1.0, false));
        assert!(!accept(None, 10.0, true));
    }

    #[test]
    fn trace_identifies_missing_evidence_and_the_failed_video_gate() {
        let reason = |luma, chroma_v, cambi, contour| {
            let metrics = UltimateQualityMetrics {
                vmaf_y: Some(luma),
                psnr_uv: Some((40.0, chroma_v)),
                cambi,
            };
            let source = UltimateQualityBaselines {
                source_cambi: Some(1.0),
            };
            evaluate_ultimate_quality_gate(metrics, source).trace_reason(metrics, contour)
        };
        assert_eq!(reason(95.0, 40.0, Some(0.3), true), "contour");
        assert_eq!(reason(95.0, 40.0, None, false), "metrics_missing");
        assert_eq!(reason(95.0, 40.0, Some(20.0), false), "banding");
        assert_eq!(reason(60.0, 40.0, Some(0.3), false), "vmaf_low");
        assert_eq!(reason(95.0, 20.0, Some(0.3), false), "chroma_low");
    }

    #[test]
    fn quality_rejections_audit_only_missing_or_invalid_metrics() -> anyhow::Result<()> {
        let source = UltimateQualityBaselines {
            source_cambi: Some(1.0),
        };
        for cambi in [Some(8.0), None, Some(-1.0)] {
            let metrics = UltimateQualityMetrics {
                vmaf_y: Some(60.0),
                psnr_uv: Some((15.0, 16.0)),
                cambi,
            };
            let evaluation = evaluate_ultimate_quality_gate(metrics, source);
            let mut result = ExploreResult::default();
            let log = tempfile::NamedTempFile::new()?;
            let subscriber = tracing_subscriber::fmt()
                .with_max_level(tracing::Level::DEBUG)
                .with_ansi(false)
                .with_writer(std::sync::Mutex::new(log.reopen()?))
                .finish();
            tracing::subscriber::with_default(subscriber, || {
                super::ExploreQualityVerifier::log_ultimate_quality_metrics(
                    metrics.vmaf_y,
                    metrics.psnr_uv,
                    cambi,
                    source,
                    evaluation,
                );
                super::ExploreQualityVerifier::apply_ultimate_quality_gate(
                    &mut result,
                    metrics.vmaf_y,
                    metrics.psnr_uv,
                    cambi,
                    evaluation,
                );
            });
            assert!(result.ultimate_quality_passed.is_failed());
            assert_eq!(
                result.quality_passed.failure_reason(),
                Some("3D quality gate failed")
            );
            assert_eq!(result.vmaf_y_score, metrics.vmaf_y);
            assert_eq!(result.psnr_uv_score, metrics.psnr_uv);
            assert_eq!(result.cambi_score, cambi);
            let output = std::fs::read_to_string(log.path())?;
            assert!(output.contains("Candidate rejected by the 3D quality gate"));
            if cambi == Some(8.0) {
                assert!(output.contains("8.00 > 2.0"));
                assert!(!output.contains("WARN") && !output.contains("mfb.audit"));
            } else {
                assert!(output.contains("explore_gpu_crf"));
                if crate::algorithm_runtime::strict_media_conversion_delivery_enabled() {
                    assert!(output.contains("WARN"));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn source_banding_does_not_excuse_a_worse_candidate() {
        let evaluation = evaluate_ultimate_quality_gate(
            UltimateQualityMetrics {
                vmaf_y: Some(92.4_f64),
                psnr_uv: Some((33.8_f64, 33.6_f64)),
                cambi: Some(10.2_f64),
            },
            UltimateQualityBaselines {
                source_cambi: Some(9.0_f64),
            },
        );

        assert!(evaluation.vmaf_ok);
        assert!(evaluation.chroma_ok);
        assert!(!evaluation.cambi_ok);
        assert!(!evaluation.all_passed());
    }

    #[test]
    fn test_baseline_aware_gate_rejects_outputs_far_below_baseline() {
        let evaluation = evaluate_ultimate_quality_gate(
            UltimateQualityMetrics {
                vmaf_y: Some(84.0_f64),
                psnr_uv: Some((28.5_f64, 29.0_f64)),
                cambi: Some(9.5_f64),
            },
            UltimateQualityBaselines {
                source_cambi: Some(5.0_f64),
            },
        );

        assert!(!evaluation.vmaf_ok);
        assert!(!evaluation.chroma_ok);
        assert!(!evaluation.cambi_ok);
        assert!(!evaluation.all_passed());
    }

    // ── CRITICAL: None-metrics gate (the exact production failure) ─────────

    #[test]
    fn test_gate_rejects_when_psnr_uv_is_none() {
        // This is the EXACT scenario that caused production failures:
        // VMAF and CAMBI pass, but PSNR-UV returns None (calculation failed).
        let evaluation = evaluate_ultimate_quality_gate(
            UltimateQualityMetrics {
                vmaf_y: Some(99.96_f64),
                psnr_uv: None, // ← calculation failed
                cambi: Some(0.01_f64),
            },
            UltimateQualityBaselines {
                source_cambi: Some(0.01_f64),
            },
        );

        assert!(
            evaluation.vmaf_ok,
            "fresh VMAF uses the invariant final floor"
        );
        assert!(evaluation.cambi_ok);
        assert!(!evaluation.chroma_ok, "None PSNR-UV must fail chroma gate");
        assert!(
            !evaluation.all_passed(),
            "Gate must fail when any metric is None or baseline absent for VMAF/PSNR"
        );
    }

    #[test]
    fn test_gate_rejects_when_vmaf_is_none() {
        let evaluation = evaluate_ultimate_quality_gate(
            UltimateQualityMetrics {
                vmaf_y: None,
                psnr_uv: Some((50.0_f64, 48.0_f64)),
                cambi: Some(1.0_f64),
            },
            UltimateQualityBaselines {
                source_cambi: Some(1.0_f64),
            },
        );

        assert!(!evaluation.vmaf_ok, "None VMAF must fail");
        assert!(!evaluation.all_passed());
    }

    #[test]
    fn test_gate_rejects_when_cambi_is_none() {
        let evaluation = evaluate_ultimate_quality_gate(
            UltimateQualityMetrics {
                vmaf_y: Some(98.0_f64),
                psnr_uv: Some((50.0_f64, 48.0_f64)),
                cambi: None,
            },
            UltimateQualityBaselines {
                source_cambi: Some(1.0_f64),
            },
        );

        assert!(!evaluation.cambi_ok, "None CAMBI must fail");
        assert!(!evaluation.all_passed());
    }

    #[test]
    fn test_gate_all_none_metrics_fails() {
        let evaluation = evaluate_ultimate_quality_gate(
            UltimateQualityMetrics {
                vmaf_y: None,
                psnr_uv: None,
                cambi: None,
            },
            UltimateQualityBaselines::default(),
        );
        assert!(!evaluation.vmaf_ok);
        assert!(!evaluation.chroma_ok);
        assert!(!evaluation.cambi_ok);
        assert!(!evaluation.all_passed());
    }

    // ── metrics_below_ultimate_sanity_floor ────────────────────────────────

    #[test]
    fn test_metrics_below_floor_both_below() {
        assert!(metrics_below_ultimate_sanity_floor(
            80.0,
            (25.0_f64, 25.0_f64)
        ));
    }

    #[test]
    fn test_metrics_below_floor_vmaf_only_below() {
        assert!(metrics_below_ultimate_sanity_floor(
            80.0,
            (40.0_f64, 40.0_f64)
        ));
    }

    #[test]
    fn test_metrics_below_floor_psnr_only_below() {
        assert!(metrics_below_ultimate_sanity_floor(
            95.0,
            (25.0_f64, 25.0_f64)
        ));
    }

    #[test]
    fn test_metrics_below_floor_neither_below() {
        assert!(!metrics_below_ultimate_sanity_floor(
            95.0,
            (40.0_f64, 40.0_f64)
        ));
    }

    #[test]
    fn test_both_metrics_below_floor_true() {
        assert!(both_metrics_below_ultimate_sanity_floor(
            80.0,
            (25.0_f64, 25.0_f64)
        ));
    }

    #[test]
    fn test_both_metrics_below_floor_only_one() {
        assert!(!both_metrics_below_ultimate_sanity_floor(
            80.0,
            (40.0_f64, 40.0_f64)
        ));
        assert!(!both_metrics_below_ultimate_sanity_floor(
            95.0,
            (25.0_f64, 25.0_f64)
        ));
    }

    // ── build_normal_quality_evaluation ────────────────────────────────────

    #[test]
    fn test_normal_eval_passes_with_good_scores() {
        let eval = super::build_normal_quality_evaluation(
            super::NormalQualityBaseline {
                explore_ssim: Some(0.98_f64),
                min_ssim_config: 0.90,
            },
            super::NormalQualityMeasurement {
                ms_ssim_avg: Some(0.97_f64),
                ssim_all: Some(0.96_f64),
            },
        );
        assert!(eval.passed);
        assert!(eval.fusion_score.is_some());
    }

    #[test]
    fn test_normal_eval_fails_with_low_scores() {
        let eval = super::build_normal_quality_evaluation(
            super::NormalQualityBaseline {
                explore_ssim: Some(0.98_f64),
                min_ssim_config: 0.90,
            },
            super::NormalQualityMeasurement {
                ms_ssim_avg: Some(0.80_f64),
                ssim_all: Some(0.82_f64),
            },
        );
        assert!(!eval.passed);
    }

    #[test]
    fn test_normal_eval_none_measurements_fails() {
        let eval = super::build_normal_quality_evaluation(
            super::NormalQualityBaseline {
                explore_ssim: Some(0.98_f64),
                min_ssim_config: 0.90,
            },
            super::NormalQualityMeasurement {
                ms_ssim_avg: None,
                ssim_all: None,
            },
        );
        assert!(!eval.passed);
        assert!(eval.fusion_score.is_none());
    }

    #[test]
    fn test_normal_eval_ms_ssim_only() {
        let eval = super::build_normal_quality_evaluation(
            super::NormalQualityBaseline {
                explore_ssim: Some(0.96_f64),
                min_ssim_config: 0.90,
            },
            super::NormalQualityMeasurement {
                ms_ssim_avg: Some(0.95_f64),
                ssim_all: None,
            },
        );
        let score = eval
            .fusion_score
            .expect("ms_ssim_avg path must set fusion_score");
        assert!((score - 0.95).abs() < 1e-6_f64);
    }

    #[test]
    fn test_normal_eval_ssim_all_only() {
        let eval = super::build_normal_quality_evaluation(
            super::NormalQualityBaseline {
                explore_ssim: Some(0.96_f64),
                min_ssim_config: 0.90,
            },
            super::NormalQualityMeasurement {
                ms_ssim_avg: None,
                ssim_all: Some(0.95_f64),
            },
        );
        let score = eval
            .fusion_score
            .expect("ssim_all path must set fusion_score");
        assert!((score - 0.95).abs() < 1e-6_f64);
    }

    #[test]
    fn test_normal_eval_no_baseline_uses_config_floor() {
        let eval = super::build_normal_quality_evaluation(
            super::NormalQualityBaseline {
                explore_ssim: None,
                min_ssim_config: 0.92,
            },
            super::NormalQualityMeasurement {
                ms_ssim_avg: Some(0.93_f64),
                ssim_all: Some(0.93_f64),
            },
        );
        assert!(eval.passed);
        // Floor should be max(0.92, 0.88) = 0.92
        assert!((eval.fusion_floor - 0.92).abs() < 1e-6_f64);
    }

    // ── adaptive floor / ceiling boundary tests ───────────────────────────

    #[test]
    fn test_adaptive_vmaf_floor_clamps_to_sanity() {
        // baseline 88.0 - 2.0 = 86.0, matching the sanity floor
        assert!(
            (crate::media_conversion_gate::explore_adaptive_vmaf_y_floor(Some(88.0_f64))
                - crate::constants::EXPLORATION_VMAF_Y_SANITY_FLOOR)
                .abs()
                < f64::EPSILON
        );
    }

    #[test]
    fn test_adaptive_psnr_floor_clamps_to_sanity() {
        // baseline 31.0/31.2 - 1.5 would fall below 30.0, so both clamp to the sanity
        // floor
        let psnr = crate::media_conversion_gate::explore_adaptive_psnr_uv_floor_optional(Some((
            31.0_f64, 31.2_f64,
        )))
        .expect("psnr floor");
        assert!((psnr.0 - crate::constants::EXPLORATION_PSNR_UV_SANITY_FLOOR).abs() < f64::EPSILON);
        assert!((psnr.1 - crate::constants::EXPLORATION_PSNR_UV_SANITY_FLOOR).abs() < f64::EPSILON);
    }

    #[test]
    fn passing_metrics_cannot_erase_a_failed_delivery_check() {
        let mut result = ExploreResult {
            quality_passed: CheckResult::Failed("frame count changed".into()),
            ..Default::default()
        };
        let evaluation = super::evaluate_ultimate_quality_gate(
            super::UltimateQualityMetrics {
                vmaf_y: Some(99.9),
                psnr_uv: Some((50.0, 50.0)),
                cambi: Some(0.0),
            },
            super::UltimateQualityBaselines {
                source_cambi: Some(0.0),
            },
        );
        super::ExploreQualityVerifier::apply_ultimate_quality_gate(
            &mut result,
            Some(99.9),
            Some((50.0, 50.0)),
            Some(0.0),
            evaluation,
        );
        assert!(result.ultimate_quality_passed.is_passed());
        assert_eq!(
            result.quality_passed.failure_reason(),
            Some("frame count changed")
        );
    }

    #[test]
    #[ignore = "requires FFmpeg with libx264, libx265 and libvmaf CAMBI"]
    fn high_source_cambi_requires_independent_sample_proof() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("bands.mp4");
        let output = dir.path().join("exact.mov");
        let create = std::process::Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "nullsrc=s=640x360:r=10:d=1,geq=lum=16+floor(X/12):cb=128:cr=128,format=yuv420p",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "1",
                "-g",
                "1",
            ])
            .arg(&input)
            .status()?;
        anyhow::ensure!(create.success());
        let encode = std::process::Command::new("ffmpeg")
            .args(["-nostdin", "-loglevel", "error", "-i"])
            .arg(&input)
            .args([
                "-c:v",
                "libx265",
                "-x265-params",
                "lossless=1:log-level=error:pools=2",
                "-tag:v",
                "hvc1",
            ])
            .arg(&output)
            .status()?;
        anyhow::ensure!(encode.success());
        let verifier = super::ExploreQualityVerifier {
            input: &input,
            output: &output,
            probe_result: None,
            flags: super::GpuSearchFlags::default(),
        };
        let mut result = ExploreResult::default();
        verifier.run_ultimate_quality_gate(
            &mut result,
            Some(1.0),
            super::trace::Id::default(),
            super::CandidateRole::Finalist,
        )?;
        assert!(result.cambi_source.is_some_and(|v| v > 6.0));
        assert!(result.exact_samples.is_some(), "{result:?}");
        assert!(result.passes_ultimate_limits(), "{result:?}");
        assert!(result.ultimate_quality_passed.is_passed());
        result.exact_samples = None;
        assert!(!result.passes_ultimate_limits());
        Ok(())
    }

    #[test]
    fn missing_quality_evidence_stops_even_a_smaller_candidate() -> anyhow::Result<()> {
        let scratch = tempfile::tempdir()?;
        let input = scratch.path().join("missing.mp4");
        let verifier = super::ExploreQualityVerifier {
            input: &input,
            output: &input,
            probe_result: None,
            flags: super::GpuSearchFlags::default(),
        };
        let mut result = ExploreResult {
            size_target_met: CheckResult::Passed,
            quality_passed: CheckResult::Passed,
            ..Default::default()
        };
        for duration in [Some(1.0), Some(7200.0), None] {
            assert!(
                verifier
                    .verify_standard_video(&mut result, duration, super::trace::Id::default())
                    .is_err()
            );
        }
        assert!(verifier.verify_animated_ssim_all(&mut result).is_err());
        Ok(())
    }

    #[test]
    fn similarity_does_not_claim_percent_quality_or_pixel_equality() {
        let measured = super::similarity_summary(0.999_999_9, false);
        assert!(measured.contains("0.9999999") && !measured.contains('%'));
        assert!(super::similarity_summary(1.0, false).contains("pixel equality unverified"));
        assert!(super::similarity_summary(0.97, true).contains("predicted SSIM"));
    }

    #[test]
    fn format_quality_check_line_size_only_pass() {
        let result = ExploreResult {
            size_target_met: CheckResult::Passed,
            quality_passed: CheckResult::NotChecked,
            ..Default::default()
        };
        let line = format_quality_check_line(&result);
        assert!(line.contains("PASSED"));
        assert!(line.contains("size target"));
    }

    #[test]
    fn calc_change_pct_zero_input_is_nan_not_fabricated_zero() {
        let pct = super::super::calc_change_pct_for_input_size(0, 500);
        assert!(
            pct.is_nan(),
            "zero input_size must return NaN, not fabricated 0.0: {pct}"
        );
    }

    #[test]
    fn spatial_retry_requires_complete_evidence_and_cannot_be_selected() {
        use super::{CandidateRole, ExploreQualityVerifier};
        use crate::video_explorer::{VideoQualityLimits, ssim_calculator::VideoMeasurements};
        let mut candidate = ExploreResult {
            input_pure_media_size: 1000,
            output_pure_media_size: 900,
            size_target_met: CheckResult::Passed,
            ultimate_mode: true,
            ..Default::default()
        };
        let mut proof = VideoMeasurements {
            checked_frames: Some(8.0),
            defect: Some(("detail_loss", 6)),
            defect_frames: 1,
            mean: Some(98.0),
            harmonic: Some(97.0),
            chroma: Some((45.0, 45.0)),
            ..Default::default()
        };
        let discard = |role, result: &mut ExploreResult, measured: &VideoMeasurements| {
            ExploreQualityVerifier::discard_spatial_retry(
                role,
                result,
                measured,
                VideoQualityLimits::DEFAULT,
                super::trace::Id::default(),
            )
        };
        assert!(!discard(CandidateRole::Finalist, &mut candidate, &proof));
        let retry = CandidateRole::Retry;
        candidate.enhanced_verify_fail_reason = Some("frame count changed".into());
        assert!(!discard(retry, &mut candidate, &proof));
        candidate.enhanced_verify_fail_reason = None;
        proof.harmonic = None;
        assert!(!discard(retry, &mut candidate, &proof));
        proof.harmonic = Some(97.0);
        proof.chroma = Some((45.0, f64::NAN));
        assert!(!discard(retry, &mut candidate, &proof));
        proof.chroma = Some((45.0, 45.0));
        proof.checked_frames = Some(5.0);
        assert!(!discard(retry, &mut candidate, &proof));
        proof.checked_frames = Some(8.0);
        proof.defect = None;
        assert!(!discard(retry, &mut candidate, &proof));
        for reason in [
            "detail_loss",
            "color_shift",
            "ramp_steps",
            "temporal_change",
        ] {
            proof.defect = Some((reason, 6));
            let mut rejected = candidate.clone();
            assert!(discard(retry, &mut rejected, &proof));
            assert!(rejected.ultimate_quality_passed.is_failed());
            assert!(!super::verified_finalist(&rejected));
            assert!(!rejected.measured_quality_rejection());
            assert!(rejected.cambi_score.is_none());
        }
    }

    #[test]
    #[ignore = "requires FFmpeg with libvmaf CAMBI"]
    fn spatial_retry_skips_cambi_only_for_a_proven_visual_rejection() -> anyhow::Result<()> {
        use super::{CandidateRole, ExploreQualityVerifier, QualityCheck};
        let dir = tempfile::tempdir()?;
        let make = |name: &str, luma: &str| -> anyhow::Result<_> {
            let path = dir.path().join(name);
            let filter =
                format!("nullsrc=s=256x224:r=2:d=1,format=yuv420p,geq=lum='{luma}':cb=128:cr=128");
            let status = std::process::Command::new("ffmpeg")
                .args([
                    "-nostdin", "-v", "error", "-f", "lavfi", "-i", &filter, "-c:v", "ffv1",
                    "-threads", "1",
                ])
                .arg(&path)
                .status()?;
            anyhow::ensure!(status.success());
            Ok(path)
        };
        let input = make("texture.mkv", "if(lt(X,16)*lt(Y,16),39+2*mod(X+Y,2),40)")?;
        let flat = make("flat.mkv", "40")?;
        for (role, output, expected_discard) in [
            (CandidateRole::Retry, &flat, true),
            (CandidateRole::Finalist, &flat, false),
            (CandidateRole::Retry, &input, false),
        ] {
            let verifier = ExploreQualityVerifier {
                input: &input,
                output,
                probe_result: None,
                flags: super::GpuSearchFlags::default(),
            };
            let mut result = ExploreResult {
                input_pure_media_size: 1000,
                output_pure_media_size: 900,
                size_target_met: CheckResult::Passed,
                ..Default::default()
            };
            let check = verifier.run_ultimate_quality_gate(
                &mut result,
                Some(1.0),
                super::trace::Id::default(),
                role,
            )?;
            assert_eq!(
                matches!(check, QualityCheck::DiscardRetry),
                expected_discard
            );
            assert_eq!(result.cambi_score.is_none(), expected_discard);
            assert_eq!(result.ultimate_quality_passed.is_failed(), output == &flat);
        }
        Ok(())
    }

    #[test]
    fn measured_finalists_require_a_complete_non_regression() {
        let primary = ExploreResult {
            optimal_crf: 1.83,
            input_pure_media_size: 1000,
            output_pure_media_size: 990,
            size_target_met: CheckResult::Passed,
            quality_passed: CheckResult::Passed,
            ultimate_mode: true,
            ultimate_quality_passed: CheckResult::Passed,
            vmaf_y_score: Some(99.0),
            vmaf_mean: Some(99.4),
            psnr_uv_score: Some((51.0, 50.0)),
            cambi_source: Some(0.7),
            cambi_added: Some(0.3),
            cambi_score: Some(1.0),
            ..Default::default()
        };
        let mut other = ExploreResult {
            optimal_crf: 1.85,
            output_pure_media_size: 980,
            ..primary.clone()
        };
        let peer_check = |a: &mut ExploreResult, b: &mut ExploreResult| {
            super::compare_finalist_limits(
                a,
                super::trace::Id::default(),
                b,
                super::trace::Id::default(),
                super::super::VideoQualityLimits::DEFAULT,
            )
        };
        // Measured, non-monotonic rate points may be far apart. The smaller
        // payload wins only with complete evidence and no weaker quality axis.
        let mut start = ExploreResult {
            optimal_crf: 9.5,
            input_pure_media_size: 1200,
            output_pure_media_size: 1045,
            vmaf_y_score: Some(98.4251),
            ..primary.clone()
        };
        let mut distant = ExploreResult {
            optimal_crf: 2.5,
            output_pure_media_size: 1011,
            vmaf_y_score: Some(98.5091),
            ..start.clone()
        };
        assert_eq!(
            peer_check(&mut start, &mut distant),
            Some((true, "measured_better"))
        );
        distant.cambi_added = Some(0.4);
        assert_eq!(
            peer_check(&mut start, &mut distant),
            Some((false, "tradeoff"))
        );
        let mut shifted = primary.clone();
        let proof = super::super::ssim_calculator::VideoMeasurements {
            defect: Some(("color_shift", 1)),
            ..Default::default()
        };
        assert!(super::ExploreQualityVerifier::apply_spatial_veto(
            &mut shifted,
            &proof,
            super::trace::Id::default(),
        ));
        assert!(shifted.measured_quality_rejection());
        assert!(!super::verified_finalist(&shifted));
        assert_eq!(
            super::finalist_preference(&shifted, &other),
            Some((true, "measured_fallback"))
        );

        let mut lower = primary.clone();
        lower.vmaf_y_score = Some(96.99);
        assert_eq!(
            peer_check(&mut lower, &mut other),
            Some((true, "peer_pass"))
        );
        assert!(lower.quality_passed.is_failed());
        let mut chroma = primary.clone();
        chroma.psnr_uv_score = Some((49.49, 50.0));
        let mut luma = other.clone();
        luma.vmaf_y_score = Some(96.9);
        assert_eq!(
            peer_check(&mut chroma, &mut luma),
            Some((false, "peer_low"))
        );
        assert!(chroma.quality_passed.is_failed() && luma.quality_passed.is_failed());
        assert_eq!(peer_check(&mut lower, &mut other), None);
        let mut at_limit = primary.clone();
        at_limit.vmaf_y_score = Some(97.0);
        at_limit.psnr_uv_score = Some((49.5, 48.5));
        assert_eq!(
            peer_check(&mut at_limit, &mut other),
            Some((true, "measured_better"))
        );
        assert!(at_limit.quality_passed.is_passed());
        let compare = super::finalist_preference;
        assert_eq!(compare(&primary, &other), Some((true, "measured_tie")));
        other.vmaf_y_score = Some(99.2);
        other.vmaf_mean = Some(99.3);
        assert_eq!(compare(&primary, &other), None);
        other.vmaf_mean = primary.vmaf_mean;
        assert_eq!(compare(&primary, &other), Some((true, "measured_better")));
        assert_eq!(compare(&other, &primary), Some((false, "measured_better")));
        other.cambi_added = Some(0.5);
        assert_eq!(compare(&primary, &other), None);
        other.cambi_added = Some(0.3);
        other.cambi_source = None;
        assert_eq!(compare(&primary, &other), None);
        other.cambi_source = primary.cambi_source;
        other.cambi_score = Some(1.1);
        assert_eq!(compare(&primary, &other), None);
        other.cambi_score = None;
        assert_eq!(compare(&primary, &other), None);
        other.cambi_score = Some(7.0);
        other.ultimate_quality_passed = CheckResult::Failed("banding".to_owned());
        assert_eq!(compare(&primary, &other), None);
        assert_eq!(compare(&other, &primary), Some((true, "measured_fallback")));
        other.enhanced_verify_fail_reason = Some("timeline".to_owned());
        assert_eq!(compare(&other, &primary), None);
    }

    #[test]
    fn measured_finalists_require_matching_ssim_evidence() {
        let primary = ExploreResult {
            input_pure_media_size: 1000,
            output_pure_media_size: 990,
            size_target_met: CheckResult::Passed,
            quality_passed: CheckResult::Passed,
            ultimate_mode: false,
            ms_ssim_passed: CheckResult::Passed,
            ms_ssim_score: Some(0.97),
            ms_ssim: Some(0.97),
            ssim_all: Some(0.97),
            ssim: Some(0.97),
            ..Default::default()
        };
        let mut other = ExploreResult {
            output_pure_media_size: 980,
            ms_ssim_score: Some(0.98),
            ms_ssim: None,
            ..primary.clone()
        };
        assert_eq!(super::finalist_preference(&primary, &other), None);
        other.ms_ssim = Some(0.99);
        assert_eq!(
            super::finalist_preference(&primary, &other),
            Some((true, "measured_better"))
        );
        other.ssim = Some(0.96);
        assert_eq!(super::finalist_preference(&primary, &other), None);
        other.output_pure_media_size = 1001;
        other.ssim = Some(0.99);
        assert_eq!(super::finalist_preference(&primary, &other), None);
    }

    #[test]
    #[ignore = "requires FFmpeg with libx264 and libx265"]
    fn oversize_probe_does_not_force_a_third_encode_at_settlement() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("source.mp4");
        let output = dir.path().join("probe.mp4");
        let create = std::process::Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=320x180:r=8:d=1",
                "-c:v",
                "libx264",
                "-crf",
                "18",
            ])
            .arg(&input)
            .status()?;
        anyhow::ensure!(create.success());
        let probe = crate::ffprobe::probe_video(&input)?;
        let args = hevc_test_args(&input, &output, &probe)?;
        let mut tracking = super::TrackingState::default();
        let mut session = super::CpuFineTuneSession::new(args, &mut tracking)?;
        let fit = session.encode_cached(32.0)?;
        assert!(session.candidate_fits(fit));
        let original = std::fs::read(&output)?;
        session.best_crf = Some(32.0);
        session.best_size = Some(fit);
        let oversize = session.encode_cached(0.0)?;
        assert!(!session.candidate_fits(oversize));
        assert_eq!(session.prepare_final_settlement()?, (32.0, fit, true));
        assert_eq!(session.iterations, 2);
        assert!(session.saved_locator.is_none() && session.finalist.is_none());
        assert_eq!(std::fs::read(&output)?, original);

        // A further successful full-timeline probe must not throw away an
        // independently verifiable product just because it ran in ultimate mode.
        let next = session.encode_cached(31.0)?;
        assert!(session.candidate_fits(next));
        let saved = session.finalist.as_ref().expect("previous fitting product");
        assert_eq!(std::fs::read(&saved.path)?, original);
        assert_eq!(saved.product.payload, fit);
        assert_eq!(saved.product.crf, 32.0);
        session.best_crf = Some(32.0);
        session.best_size = Some(fit);
        assert_eq!(session.prepare_final_settlement()?, (32.0, fit, true));
        assert_eq!(session.iterations, 3);
        assert_eq!(std::fs::read(&output)?, original);
        let neighbor = session.finalist.as_ref().expect("displaced alternate");
        assert_eq!(neighbor.product.crf, 31.0);
        assert_eq!(neighbor.product.payload, next);
        assert!(neighbor.path.is_file());
        Ok(())
    }

    fn hevc_test_args<'a>(
        input: &'a std::path::Path,
        output: &'a std::path::Path,
        probe: &'a FFprobeResult,
    ) -> anyhow::Result<super::FineTuneArgs<'a>> {
        let source = crate::stream_size::measure_strict_pure_media(input)?;
        let mut flags = super::FineTuneFlags::default();
        flags.features.ultimate_mode = true;
        Ok(super::FineTuneArgs {
            input,
            input_size: source.total_file_size,
            input_pure_media_size: source.pure_media_size(),
            output,
            encoder: VideoEncoder::Hevc,
            vf_args: Vec::new(),
            gpu_boundary_crf: 32.0,
            min_crf: 0.0,
            max_crf: 40.0,
            min_ssim: crate::constants::MIN_SSIM_DEFAULT,
            flags,
            archive_mode: false,
            max_threads: 2,
            duration: 1.0,
            probe_info: Some(probe),
            hdr_x265_params: None,
            preset: EncoderPreset::Medium,
            final_output_preset: EncoderPreset::Medium,
        })
    }

    #[test]
    fn hevc_slow_presets_protect_source_frames_once() {
        for (preset, archive) in [
            (EncoderPreset::Medium, true),
            (EncoderPreset::Slow, false),
            (EncoderPreset::Slower, false),
        ] {
            for params in [None, Some(crate::x265_params::LOSSLESS)] {
                let args = VideoEncoder::Hevc.extra_args_with_preset(
                    2,
                    preset,
                    params,
                    true,
                    archive,
                    crate::x265_params::X265MemoryProfile::Default,
                );
                let set = &args
                    .windows(2)
                    .find(|pair| pair[0] == "-x265-params")
                    .unwrap()[1];
                for setting in ["mcstf=0", "selective-mcstf=0"] {
                    assert_eq!(set.split(':').filter(|&v| v == setting).count(), 1);
                }
                assert_eq!(set.contains("lossless=1"), params.is_some());
            }
        }
    }

    fn hevc_ramp_source(
        input: &std::path::Path,
        size: &str,
        filter: &str,
        gop: &str,
        quality: &str,
        frames: &str,
    ) -> anyhow::Result<()> {
        let create = std::process::Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                &format!("nullsrc=s={size}:r=24:d=1"),
                "-vf",
                filter,
                "-frames:v",
                frames,
                "-c:v",
                "libx264",
                "-g",
                gop,
                "-threads",
                "1",
                "-crf",
                quality,
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
            ])
            .arg(input)
            .status()?;
        anyhow::ensure!(create.success());
        Ok(())
    }

    // A natural CRF encode is not a deterministic source of banding. Check
    // the actual samples independently before accepting a no-retry gradient.
    fn assert_smooth_hevc_ramp(output: &std::path::Path, size: &str) -> anyhow::Result<()> {
        let (w, h) = size.split_once('x').unwrap();
        let (w, h) = (w.parse::<usize>()?, h.parse::<usize>()?);
        let decoded = std::process::Command::new("ffmpeg")
            .args(["-nostdin", "-loglevel", "error", "-i"])
            .arg(output)
            .args([
                "-map",
                "0:v:0",
                "-vf",
                "extractplanes=y",
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-",
            ])
            .output()?;
        anyhow::ensure!(decoded.status.success(), "could not decode the HEVC ramp");
        assert_eq!(decoded.stdout.len(), 12 * w * h);
        for (n, y) in decoded.stdout.chunks_exact(w * h).enumerate() {
            // Check the intended ramp and its time shifts as well as both axes.
            for (i, &sample) in y.iter().enumerate() {
                let expected = 32 + i / w / 2 + 2 * (n / 4);
                assert!(usize::from(sample).abs_diff(expected) <= 2);
                if i % w != 0 {
                    assert!(sample.abs_diff(y[i - 1]) <= 1);
                }
                if i >= w {
                    assert!(sample.abs_diff(y[i - w]) <= 1);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires FFmpeg with libx264, x265 4.4 and libvmaf"]
    fn slow_hevc_preserves_dither_and_rechecks_spatial_retries() -> anyhow::Result<()> {
        for (size, filter, gop, quality, crf, retry, encodes) in [
            (
                "320x240",
                r"geq=lum=56+floor((X+Y+N)/4)+mod(X+Y\,2)*2:cb=128:cr=128",
                "1",
                "5",
                5.0,
                None,
                1,
            ),
            (
                "320x240",
                "geq=lum=32+floor(Y/2)+2*floor(N/4):cb=128:cr=128",
                "12",
                "24",
                23.0,
                Some("ramp_steps"),
                2,
            ),
            (
                "352x272",
                "geq=lum=32+floor(Y/2)+2*floor(N/4):cb=128:cr=128",
                "12",
                "24",
                23.0,
                Some("ramp_steps"),
                3,
            ),
            (
                "320x240",
                r"geq=lum=40+floor((X+Y)/4)+mod(Y+X\,2)*2:cb=128:cr=128",
                "12",
                "24",
                23.0,
                Some("added_banding"),
                2,
            ),
        ] {
            let dir = tempfile::tempdir()?;
            let input = dir.path().join("source.mp4");
            let output = dir.path().join("candidate.mov");
            hevc_ramp_source(
                &input,
                size,
                filter,
                gop,
                quality,
                if retry.is_some() { "12" } else { "24" },
            )?;
            let probe = crate::ffprobe::probe_video(&input)?;
            let mut args = hevc_test_args(&input, &output, &probe)?;
            args.final_output_preset = EncoderPreset::Slower;
            args.max_crf = crf;
            let mut flags = super::GpuSearchFlags::default();
            flags.features.ultimate_mode = true;
            let verifier = super::ExploreQualityVerifier {
                input: &input,
                output: &output,
                probe_result: Some(&probe),
                flags,
            };
            let mut tracking = super::TrackingState::default();
            let mut session = super::CpuFineTuneSession::new(args, &mut tracking)?;
            let bytes = session.encode_final_domain(crf)?;
            let (first, _) = session.verify_selection(crf, bytes, &input, &verifier)?;
            let no_local_defect =
                first.local_frames == Some(super::super::LocalFrameCounts::default());
            let banding_only = retry == Some("added_banding") && no_local_defect;
            let (outcome, attempts) = if retry == Some("ramp_steps") && no_local_defect {
                assert_eq!(first.quality_rejection_code, None, "{first:?}");
                assert_smooth_hevc_ramp(&output, size)?;
                (first, 1)
            } else if banding_only {
                // A CAMBI veto alone must stay rejected, without a texture retry.
                assert_eq!(first.quality_rejection_code, retry, "{first:?}");
                assert!(first.measured_quality_rejection(), "{first:?}");
                (first, 1)
            } else if let Some(reason) = retry {
                assert_eq!(first.quality_rejection_code, Some(reason), "{first:?}");
                if reason == "added_banding" {
                    assert_eq!(first.local_frames.unwrap().detail, 12);
                    session.fine_tune_encoder.hdr_x265_params = Some("sao=1".into());
                    assert!(session.retry_spatial(&first, &input, &verifier)?.is_none());
                }
                session.fine_tune_encoder.hdr_x265_params = Some("aq-mode=1".into());
                assert!(session.retry_spatial(&first, &input, &verifier)?.is_none());
                session.fine_tune_encoder.hdr_x265_params = None;
                let winner = session
                    .retry_spatial(&first, &input, &verifier)?
                    .expect("independent spatial trial");
                (winner, encodes)
            } else {
                (first, encodes)
            };
            assert_eq!(
                super::verified_finalist(&outcome),
                !banding_only,
                "{outcome:?}"
            );
            assert_eq!(outcome.optimal_crf.to_bits(), crf.to_bits());
            assert_eq!(
                outcome.output_pure_media_size,
                crate::stream_size::measure_strict_pure_media(&output)?.pure_media_size()
            );
            assert!(
                session
                    .retry_spatial(&outcome, &input, &verifier)?
                    .is_none()
            );
            assert_eq!(session.iterations, attempts);
        }
        Ok(())
    }

    // Some x265 builds preserve the natural gradient exactly enough that the
    // codec-specific example above never reaches either spatial retry.
    #[test]
    #[ignore = "requires FFmpeg with libx264, x265 4.4 and libvmaf"]
    fn measured_staircase_retries_require_fresh_frame_evidence() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("smooth.mp4");
        let output = dir.path().join("candidate.mov");
        hevc_ramp_source(
            &input,
            "320x240",
            "geq=lum=32+floor(Y/2)+2*floor(N/4):cb=128:cr=128",
            "12",
            "24",
            "12",
        )?;
        let before = crate::common_utils::calculate_blake3_hash(&input)?;
        let probe = crate::ffprobe::probe_video(&input)?;
        let mut args = hevc_test_args(&input, &output, &probe)?;
        args.final_output_preset = EncoderPreset::Slower;
        args.max_crf = 23.0;
        // Only the controlled candidate has regular two-level steps.
        args.vf_args = vec![
            "-vf".into(),
            "geq=lum=32+2*floor(Y/4)+2*floor(N/4):cb=128:cr=128".into(),
        ];
        let mut flags = super::GpuSearchFlags::default();
        flags.features.ultimate_mode = true;
        let verifier = super::ExploreQualityVerifier {
            input: &input,
            output: &output,
            probe_result: Some(&probe),
            flags,
        };
        let mut tracking = super::TrackingState::default();
        let mut session = super::CpuFineTuneSession::new(args, &mut tracking)?;
        let bytes = session.encode_final_domain(23.0)?;
        let (first, _) = session.verify_selection(23.0, bytes, &input, &verifier)?;
        assert!(first.measured_quality_rejection(), "{first:?}");
        assert_eq!(first.local_frames.unwrap().steps, 12, "{first:?}");
        let rejected = crate::common_utils::calculate_blake3_hash(&output)?;
        // Re-encoding the same defect must not turn it into a qualified result.
        assert!(session.retry_spatial(&first, &input, &verifier)?.is_none());
        assert_eq!(session.iterations, 3);
        assert_eq!(
            crate::common_utils::calculate_blake3_hash(&output)?,
            rejected
        );
        session.fine_tune_encoder.vf_args.clear();
        let recovered = session
            .retry_spatial(&first, &input, &verifier)?
            .expect("fresh spatial retry without the staircase");
        assert!(super::verified_finalist(&recovered), "{recovered:?}");
        assert!(
            recovered
                .local_frames
                .is_some_and(|counts| counts.steps == 0)
        );
        assert_eq!(recovered.optimal_crf.to_bits(), 23.0_f32.to_bits());
        assert_eq!(
            recovered.output_pure_media_size,
            crate::stream_size::measure_strict_pure_media(&output)?.pure_media_size()
        );
        assert_ne!(
            crate::common_utils::calculate_blake3_hash(&output)?,
            rejected
        );
        assert_eq!(crate::common_utils::calculate_blake3_hash(&input)?, before);
        Ok(())
    }

    #[test]
    fn displaced_locator_restores_only_the_matching_product() -> anyhow::Result<()> {
        use super::AnimatedExplorationEncodeMode::{ExplorationSample, FullTimeline};
        use std::fs;

        let dir = tempfile::tempdir()?;
        let output = dir.path().join("locator.mp4");
        let product = super::RenderedCandidate {
            crf: 20.8,
            payload: 100,
            audio_bytes: 0,
            mode: FullTimeline,
            preset: EncoderPreset::Slow,
            trial: super::trace::Id::default(),
        };
        for (crf, size, mode, preset, matches) in [
            (20.79, 100, FullTimeline, EncoderPreset::Slow, false),
            (20.8, 101, FullTimeline, EncoderPreset::Slow, false),
            (20.8, 100, ExplorationSample, EncoderPreset::Slow, false),
            (20.8, 100, FullTimeline, EncoderPreset::Slower, false),
            (20.8, 100, FullTimeline, EncoderPreset::Slow, true),
        ] {
            fs::write(&output, b"fit")?;
            let saved = super::Finalist::retain(&output, product)
                .ok_or_else(|| anyhow::anyhow!("Could not retain test locator"))?;
            let scratch = saved.path.clone();
            fs::write(&output, b"oversize")?;
            let restored = saved.restore_locator(&output, crf, size, mode, preset);
            assert_eq!(restored.is_some(), matches);
            let expected: &[u8] = if matches { b"fit" } else { b"oversize" };
            assert_eq!(fs::read(&output)?, expected);
            assert!(!scratch.try_exists()?);
        }
        Ok(())
    }

    #[test]
    fn cached_candidate_reuse_requires_materialized_identity() {
        let rendered = super::RenderedCandidate {
            crf: 20.8,
            payload: 100,
            audio_bytes: 0,
            mode: super::AnimatedExplorationEncodeMode::FullTimeline,
            preset: EncoderPreset::Slow,
            trial: super::trace::Id::default(),
        };

        assert!(super::candidate_is_materialized(
            Some(rendered),
            20.8,
            super::AnimatedExplorationEncodeMode::FullTimeline,
            EncoderPreset::Slow
        ));
        assert!(!super::candidate_is_materialized(
            None,
            20.8,
            super::AnimatedExplorationEncodeMode::FullTimeline,
            EncoderPreset::Slow
        ));
        assert!(!super::candidate_is_materialized(
            Some(rendered),
            20.794,
            super::AnimatedExplorationEncodeMode::FullTimeline,
            EncoderPreset::Slow
        ));
        assert!(!super::candidate_is_materialized(
            Some(rendered),
            20.7,
            super::AnimatedExplorationEncodeMode::FullTimeline,
            EncoderPreset::Slow
        ));
        assert!(!super::candidate_is_materialized(
            Some(rendered),
            20.8,
            super::AnimatedExplorationEncodeMode::ExplorationSample,
            EncoderPreset::Slow
        ));
        assert!(!super::candidate_is_materialized(
            Some(rendered),
            20.8,
            super::AnimatedExplorationEncodeMode::FullTimeline,
            EncoderPreset::Slower
        ));
    }

    #[test]
    fn final_domain_calibration_is_required_for_preset_or_timeline_changes() {
        assert!(!super::requires_final_domain_calibration(
            VideoEncoder::Hevc,
            EncoderPreset::Slow,
            super::AnimatedExplorationEncodeMode::FullTimeline,
            EncoderPreset::Slow,
            super::AnimatedExplorationEncodeMode::FullTimeline,
        ));
        assert!(super::requires_final_domain_calibration(
            VideoEncoder::Hevc,
            EncoderPreset::Slow,
            super::AnimatedExplorationEncodeMode::FullTimeline,
            EncoderPreset::Slower,
            super::AnimatedExplorationEncodeMode::FullTimeline,
        ));
        assert!(super::requires_final_domain_calibration(
            VideoEncoder::Hevc,
            EncoderPreset::Slow,
            super::AnimatedExplorationEncodeMode::ExplorationSample,
            EncoderPreset::Slow,
            super::AnimatedExplorationEncodeMode::FullTimeline,
        ));
    }

    #[test]
    fn final_domain_quality_improvement_may_be_larger_than_current_output() {
        assert!(super::final_domain_candidate_improves_quality(
            1_000, 20.0, 19.5, 900,
        ));
        assert!(!super::final_domain_candidate_improves_quality(
            1_000, 20.0, 19.5, 1_000,
        ));
        assert!(!super::final_domain_candidate_improves_quality(
            1_000, 20.0, 20.5, 600,
        ));
        let delivery = super::SizePolicy::AllowGrowth {
            max_extra_bytes: 4096,
        };
        assert!(delivery.fits(1_100, 1_000));
        assert!(!super::final_domain_candidate_improves_quality(
            1_000, 20.0, 19.5, 1_100
        ));
    }
}
