//! `FFprobe` wrapper module
//!
//! Shared `FFprobe` functionality for video analysis.
//! Used by the `vid` pipeline.

mod aac;
mod movie;
mod timeline;

pub use aac::{repair_aac_config_copy, verify_aac_config_copy, verify_aac_delivery};

use crate::builder_base::ToolBuilder;
use crate::media_precision::{BitDepthMetadata, MediaPrecision};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

#[derive(Debug)]
pub enum FFprobeError {
    ToolNotFound(String),
    ExecutionFailed(String),
    AudioDecode(&'static str),
    VideoDecode(&'static str),
    MovieContainer(&'static str),
    ParseError(String),
    IoError(io::Error),
}

impl std::fmt::Display for FFprobeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ToolNotFound(s) => write!(f, "Tool not found: {s}"),
            Self::ExecutionFailed(s) => write!(f, "FFprobe failed: {s}"),
            Self::AudioDecode(reason) => write!(f, "Audio decode failed: {reason}"),
            Self::VideoDecode(reason) => write!(f, "Video decode failed: {reason}"),
            Self::MovieContainer(reason) => write!(f, "Movie container probe failed: {reason}"),
            Self::ParseError(s) => write!(f, "Parse error: {s}"),
            Self::IoError(e) => write!(f, "IO error: {e}"),
        }
    }
}

impl std::error::Error for FFprobeError {}

impl From<io::Error> for FFprobeError {
    fn from(e: io::Error) -> Self {
        Self::IoError(e)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FFprobeAudioInfo {
    pub present: bool,
    pub codec: Option<String>,
    pub bit_rate: Option<u64>,
    pub sample_rate: Option<u32>,
    pub channels: Option<u32>,
    pub duration: Option<f64>,
    #[serde(skip)]
    pub movie_timescale: Option<u32>,
    #[serde(skip)]
    pub he_preroll: bool,
    #[serde(skip)]
    pub lc_without_edits: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FFprobeSubtitleInfo {
    pub present: bool,
    pub codec: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct DolbyVisionMetadata {
    pub profile: Option<u8>,
    pub bl_signal_compatibility_id: Option<u8>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FFprobeHdrInfo {
    /// HDR10 mastering display metadata (e.g.
    /// "G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,500)"
    /// )
    pub mastering_display: Option<String>,
    /// HDR10 content light level metadata (e.g. "MaxCLL=1000,MaxFALL=400")
    pub max_cll: Option<String>,
    /// Dolby Vision metadata when detected in side data
    pub dolby_vision: Option<DolbyVisionMetadata>,
    /// True when content uses HDR10+ dynamic metadata (SMPTE ST 2094-40)
    pub hdr10_plus: bool,
}

impl FFprobeHdrInfo {
    #[must_use]
    pub const fn has_explicit_hdr_metadata(&self) -> bool {
        self.mastering_display.is_some()
            || self.max_cll.is_some()
            || self.hdr10_plus
            || self.is_dolby_vision()
    }

    #[must_use]
    pub const fn is_dolby_vision(&self) -> bool {
        self.dolby_vision.is_some()
    }

    #[must_use]
    pub fn dv_profile(&self) -> Option<u8> {
        self.dolby_vision
            .and_then(|dolby_vision| dolby_vision.profile)
    }

    #[must_use]
    pub fn dv_bl_signal_compatibility_id(&self) -> Option<u8> {
        self.dolby_vision
            .and_then(|dolby_vision| dolby_vision.bl_signal_compatibility_id)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FFprobeResult {
    pub format_name: String,
    pub duration: Option<f64>,
    pub size: u64,
    /// Container-level bit rate from ffprobe format section.
    /// `None` when ffprobe does not report it (common for image containers,
    /// e.g. WebP).
    pub bit_rate: Option<u64>,
    pub video_codec: String,
    pub video_codec_long: String,
    pub width: u32,
    pub height: u32,
    pub frame_rate: Option<f64>,
    pub avg_frame_rate: Option<f64>,
    pub frame_count: Option<u64>,
    pub pix_fmt: String,
    pub color_space: Option<String>,
    pub color_transfer: Option<String>,
    pub color_primaries: Option<String>,
    pub bit_depth: Option<u8>,
    /// True when `bit_depth` was inferred from `pix_fmt` because ffprobe did
    /// not expose explicit sample-depth fields.
    pub bit_depth_inferred_from_pix_fmt: bool,
    pub audio: FFprobeAudioInfo,
    pub profile: Option<String>,
    pub level: Option<String>,
    /// Actual B-frame count (`max_b_frames`) from ffprobe.
    pub max_b_frames: Option<u8>,
    /// Raw encoder settings string (e.g. from x264-params or x265-params tags).
    pub encoder_settings: Option<String>,
    pub video_bit_rate: Option<u64>,
    pub refs: Option<u32>,
    pub hdr: FFprobeHdrInfo,
    pub subtitles: FFprobeSubtitleInfo,
    /// Variable frame rate detected (`r_frame_rate` != `avg_frame_rate`)
    pub is_variable_frame_rate: bool,
    /// Stream index of the selected video stream (for multi-stream files like
    /// animated AVIF)
    pub stream_index: usize,
    /// Format tags (e.g. encoder, `creation_time`) from the format section
    pub tags: HashMap<String, String>,
    /// Optional: Loop count from metadata (0 = infinite)
    pub loop_count: Option<u16>,
    /// Frame types (I, P, B) for the initial sample.
    pub frame_types: Vec<char>,
    /// PTS deltas (frame intervals) for the initial sample.
    pub pts_deltas: Vec<f64>,
    /// Motion vector magnitudes (if available).
    pub mv_magnitudes: Vec<f64>,
    /// Captured packet sizes for bitrate inequality analysis.
    pub pkt_sizes: Vec<u64>,
}

/// Result of the strict IMG admission probe for a video container that carries
/// exactly one still frame and no other media streams.
#[derive(Debug)]
pub enum SingleFrameVideoStillProbe {
    Eligible(Box<FFprobeResult>),
    Ineligible(String),
}

impl FFprobeResult {
    #[must_use]
    pub const fn has_b_frames(&self) -> bool {
        matches!(self.max_b_frames, Some(b) if b > 0)
    }

    #[must_use]
    pub fn color_assessment(&self) -> crate::ffprobe_json::ColorInfoAssessment {
        crate::ffprobe_json::ColorInfoAssessment::from_probe_fields(
            self.color_space.as_deref(),
            self.color_transfer.as_deref(),
            self.color_primaries.as_deref(),
            BitDepthMetadata::new(self.bit_depth, self.bit_depth_inferred_from_pix_fmt),
            crate::ffprobe_json::ColorProbeFlags {
                has_mastering_display: self.hdr.mastering_display.is_some(),
                has_max_cll: self.hdr.max_cll.is_some(),
                is_dolby_vision: self.hdr.is_dolby_vision(),
                is_hdr10_plus: self.hdr.hdr10_plus,
                is_float: crate::ffprobe_json::pix_fmt_indicates_float(Some(&self.pix_fmt)),
            },
        )
    }

    #[must_use]
    pub fn is_hdr(&self) -> bool {
        self.color_assessment().has_hdr_signaling()
    }
}

impl MediaPrecision for FFprobeResult {
    fn bit_depth_metadata(&self) -> BitDepthMetadata {
        BitDepthMetadata::new(self.bit_depth, self.bit_depth_inferred_from_pix_fmt)
    }

    fn has_hdr_signaling(&self) -> bool {
        self.color_assessment().has_hdr_signaling()
    }
}

#[must_use]
pub fn is_ffprobe_available() -> bool {
    crate::ffmpeg_builder::FfprobeBuilder::check_available()
}

#[must_use]
pub fn ffprobe_timeout() -> Duration {
    let default_secs = crate::constants::FFPROBE_TIMEOUT_SECS;
    match std::env::var(crate::constants::ENV_MFB_FFPROBE_TIMEOUT_SECS) {
        Ok(raw) => {
            let trimmed = raw.trim();
            match trimmed.parse::<u64>() {
                Ok(secs) if (5..=600).contains(&secs) => return Duration::from_secs(secs),
                Ok(_) | Err(_) => {}
            }
            crate::log_warn!(
                crate::infra::static_logs::messages::LABEL_PROBE,
                &format!(
                    "invalid ffprobe timeout in {}; using {}s",
                    crate::constants::ENV_MFB_FFPROBE_TIMEOUT_SECS,
                    default_secs
                )
            );
            Duration::from_secs(default_secs)
        }
        Err(_) => Duration::from_secs(default_secs),
    }
}

fn run_ffprobe_command(
    command: &mut Command,
    path: &Path,
    query: &'static str,
) -> Result<crate::process_runner::ProcessOutput, FFprobeError> {
    let context = format!("ffprobe {query} for {}", path.display());
    crate::process_runner::ManagedProcess::spawn(command)
        .map_err(|e| {
            FFprobeError::ExecutionFailed(contextual_ffprobe_error(path, query, &e.to_string()))
        })?
        .wait_liveness_timeout(
            ffprobe_timeout(),
            crate::process_runner::video_process_hard_timeout(),
            &context,
        )
        .map_err(|e| {
            FFprobeError::ExecutionFailed(contextual_ffprobe_error(path, query, &e.to_string()))
        })
}

fn contextual_ffprobe_error(path: &Path, query: &'static str, detail: &str) -> String {
    format!("{query} query for {}: {detail}", path.display())
}

/// Enhanced VFR detection with slow-motion video handling
fn detect_vfr_enhanced(
    video_stream: &serde_json::Value,
    r_frame_rate: Option<f64>,
    avg_frame_rate: Option<f64>,
    format_name: &str,
) -> bool {
    let (Some(r_fr), Some(avg_fr)) = (r_frame_rate, avg_frame_rate) else {
        return false;
    };

    if r_fr <= 0.0_f64 || avg_fr <= 0.0_f64 {
        return false;
    }

    // Slow-motion detection (separate logic for reliability)
    if (format_name.contains("mov") || format_name.contains("mp4"))
        && avg_fr >= crate::constants::VFR_SLOWMO_FPS_THRESHOLD
    {
        // Check for Apple's slow-mo tag (most reliable indicator)
        if video_stream
            .get("tags")
            .and_then(|t| t.get("com.apple.quicktime.fullframerate"))
            .is_some_and(serde_json::Value::is_string)
        {
            return true;
        }

        // Check for significant frame rate ratio (recording vs playback)
        if r_fr / avg_fr > crate::constants::VFR_SLOWMO_RATIO_THRESHOLD {
            return true;
        }
    }

    // Standard VFR detection with threshold
    let diff_ratio = (r_fr - avg_fr).abs() / r_fr;
    diff_ratio > crate::constants::VFR_STANDARD_DIFF_THRESHOLD
}

#[derive(Debug)]
struct ProbeFormatInfo {
    format_name: String,
    size: u64,
    /// `None` when ffprobe format section omits `bit_rate` (e.g. image
    /// containers).
    bit_rate: Option<u64>,
    duration: Option<f64>,
    tags: HashMap<String, String>,
}

#[derive(Debug)]
struct VideoStreamFields {
    video_codec: String,
    video_codec_long: String,
    width: u32,
    height: u32,
    frame_rate: Option<f64>,
    avg_frame_rate: Option<f64>,
    frame_count: Option<u64>,
    pix_fmt: String,
    color_space: Option<String>,
    color_transfer: Option<String>,
    color_primaries: Option<String>,
    bit_depth: Option<u8>,
    bit_depth_inferred_from_pix_fmt: bool,
    profile: Option<String>,
    level: Option<String>,
    max_b_frames: Option<u8>,
    encoder_settings: Option<String>,
    video_bit_rate: Option<u64>,
    refs: Option<u32>,
    is_variable_frame_rate: bool,
}

fn parse_stream_bit_depth(video_stream: &serde_json::Value, pix_fmt: &str) -> (Option<u8>, bool) {
    let explicit =
        crate::media_conversion_gate::probe_ffprobe_bit_depth_string_fields(video_stream)
            .and_then(|value| crate::numeric_cast::parse_strict::<u8>(value, "stream_bit_depth"));

    if explicit.is_some() {
        return (explicit, false);
    }

    if let Some(inferred) = detect_bit_depth(pix_fmt) {
        return (Some(inferred), true);
    }

    (None, false)
}

/// Validates that a path is suitable for `FFprobe` analysis.
///
/// Checks that the path exists and is a file, not a directory.
/// Returns appropriate errors for invalid targets.
///
/// # Arguments
/// * `path` - The path to validate
///
/// # Returns
/// Ok(()) if valid, or `FFprobeError` with details
fn validate_probe_target(path: &Path) -> Result<(), FFprobeError> {
    if !path.exists() {
        return Err(FFprobeError::ExecutionFailed(
            crate::infra::static_logs::messages::MSG_PROBE_FILE_NOT_FOUND
                .replace("{}", &path.display().to_string()),
        ));
    }

    if !path.is_file() {
        return Err(FFprobeError::ExecutionFailed(
            crate::infra::static_logs::messages::MSG_PROBE_NOT_A_FILE
                .replace("{}", &path.display().to_string()),
        ));
    }

    Ok(())
}

#[cfg(unix)]
pub(crate) fn align_staged_presentation(source: &Path, candidate: &Path) -> io::Result<()> {
    if candidate
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mov"))
    {
        movie::align_staged_presentation(source, candidate)?;
    }
    Ok(())
}

fn probe_executable() -> Result<std::path::PathBuf, FFprobeError> {
    crate::common_utils::checked_tool_path(crate::constants::TOOL_FFPROBE).ok_or_else(|| {
        FFprobeError::ToolNotFound(
            crate::infra::static_logs::messages::MSG_PROBE_TOOL_MISSING.to_string(),
        )
    })
}

/// Probe stream declarations and a bounded sample of frames from the selected tool.
fn run_ffprobe_json(path: &Path) -> Result<serde_json::Value, FFprobeError> {
    let run = |groups, query| {
        run_ffprobe_command(
            &mut presentation_command(path, groups, &probe_executable()?),
            path,
            query,
        )
    };
    let mut output = run(true, "json")?;
    // Older ffprobe releases lack group inventory. Only retry that exact option error.
    if !output.status.success()
        && output.stderr.contains("show_stream_groups")
        && (output.stderr.contains("Option not found")
            || output.stderr.contains("Unrecognized option"))
    {
        output = run(false, "json without stream groups")?;
    }

    if !output.status.success() {
        let stderr = output.stderr.trim();
        let error_msg = if stderr.is_empty() {
            format!(
                "Probe Audit: ffprobe analysis cycle failed for {}: exit {:?}",
                path.display(),
                output.status.code()
            )
        } else {
            format!(
                "Probe Audit: ffprobe execution failed for {}: {}",
                path.display(),
                stderr
            )
        };
        return Err(FFprobeError::ExecutionFailed(error_msg));
    }

    let mut inventory: serde_json::Value = serde_json::from_str(&output.stdout)
        .map_err(|e| FFprobeError::ParseError(e.to_string()))?;
    // A decoder can return partial frames and exit successfully. This probe uses -v error.
    if output.stderr.trim().is_empty() {
        complete_vp8_inventory(&mut inventory);
    } else if inventory["format"]["format_name"]
        .as_str()
        .is_some_and(|names| {
            names
                .split(',')
                .any(|name| matches!(name, "mov" | "mp4" | "matroska" | "webm" | "avi"))
        })
    {
        return Err(
            match movie_probe_error(path, "frame inventory", &output.stderr) {
                FFprobeError::ExecutionFailed(_) => FFprobeError::MovieContainer(
                    "Decoder reported errors while reading movie frames",
                ),
                err => err,
            },
        );
    }
    Ok(inventory)
}

// A full packet budget may be just a prefix. Never extrapolate its color or count.
pub(super) const PRESENTATION_PACKETS: usize = 300;

fn complete_vp8_inventory(json: &mut serde_json::Value) {
    if let Ok((count, corrected_end)) = vp8_frame_evidence(json) {
        if let Some(duration) = corrected_end {
            tracing::info!(
                frames = count,
                duration,
                "VP8 container ends one frame early. Using the track duration confirmed by every decoded frame. Original retained"
            );
            json["format"]["duration"] = duration.into();
        }
        let video = &mut json["streams"][0];
        video["nb_frames"] = count.to_string().into();
        video["color_range"] = "tv".into();
        video["color_space"] = "bt470bg".into();
    }
}

const AUDIO_OFFSET: &str =
    "Nonzero audio track offset prevents A/V sync verification. Original retained";
const VIDEO_OFFSET: &str =
    "Nonzero video track offset prevents A/V sync verification. Original retained";
const INVALID_STEPS: &str = "Frame timestamps or durations cannot be verified. Original retained";
const TRACK_END: &str =
    "The last decoded frame disagrees with the declared track end. Original retained";
const HIDDEN_FRAMES: &str = "The movie edit list hides stored video frames. Original retained";
const FRAME_LAYOUT: &str =
    "Dimensions, pixel aspect or sample format changed during playback. Original retained";
const FRAME_COLOR: &str =
    "Inconsistent frame color declarations prevent reliable comparison. Original retained";
const FRAME_TRANSFER: &str =
    "Frame transfer function differs from track metadata. Original retained";
const FRAME_RANGE: &str = "Frame color range differs from track metadata. Original retained";
const FRAME_PRIMARIES: &str = "Frame color primaries differ from track metadata. Original retained";
const FRAME_MATRIX: &str = "Frame color matrix differs from track metadata. Original retained";
const FRAME_CHROMA: &str = "Frame chroma location differs from track metadata. Original retained";
const FRAME_SAMPLING: &str = "Frame pixel format differs from track metadata. Original retained";
const HE_PRIMING: &str = "Unverified HE-AAC priming layout. Original retained";
const LIVE_PAIR: &str = "Video contains Live Photo pairing metadata. Original retained";
const PIXEL_ASPECT: &str =
    "Non-square pixels prevent display ratio verification. Original retained";
const COLOR_PRECISION: &str =
    "High bit depth, color range or chroma sampling cannot be guaranteed. Original retained";
const VP8_SHORT: &str =
    "VP8 container ends one frame early. Missing color declaration. Original retained";
const VP8_SHORT_ODD: &str = "VP8 container ends one frame early and dimensions are odd. Missing color declaration. Original retained";
/// Only classify the exact, static presentation decisions, never tool diagnostics.
#[must_use]
pub fn presentation_code(reason: &str) -> &'static str {
    match reason {
        AUDIO_OFFSET => "audio_offset",
        VIDEO_OFFSET => "video_offset",
        INVALID_STEPS => "frame_timing",
        TRACK_END => "track_end",
        HIDDEN_FRAMES => "hidden_frames",
        FRAME_LAYOUT | FRAME_SAMPLING => "frame_layout",
        FRAME_COLOR | FRAME_TRANSFER | FRAME_RANGE | FRAME_PRIMARIES | FRAME_MATRIX
        | FRAME_CHROMA => "frame_color",
        COLOR_PRECISION => "color_precision",
        PIXEL_ASPECT => "pixel_aspect",
        LIVE_PAIR => "live_pair",
        movie::EDIT => "movie_edit",
        movie::AAC_TAIL => "aac_tail",
        timeline::AUDIO_PREROLL | HE_PRIMING => "audio_preroll",
        timeline::AUDIO_DURATION => "audio_duration",
        timeline::AUDIO_END => "audio_end",
        timeline::AUDIO_DRIFT => "audio_drift",
        timeline::AUDIO_SAMPLES => "audio_samples",
        VP8_UNPROVEN | VP8_SHORT | VP8_SHORT_ODD => "vp_evidence",
        _ => "presentation",
    }
}

const VP8_UNPROVEN: &str =
    "Missing VP8 color declaration without a complete compatible frame timeline. Original retained";

fn vp8_frame_evidence(json: &serde_json::Value) -> Result<(u64, Option<String>), &'static str> {
    let (Some([video]), Some(frames)) = (
        json["streams"].as_array().map(Vec::as_slice),
        json["frames"].as_array(),
    ) else {
        return Err(VP8_UNPROVEN);
    };
    let count = crate::numeric_cast::usize_to_u64(frames.len());
    if video["codec_name"] != "vp8"
        || !video["index"].is_u64()
        || video["codec_type"] != "video"
        || json["format"]["format_name"] != "matroska,webm"
        || video["pix_fmt"] != "yuv420p"
        || video["time_base"] != "1/1000"
        || video["start_pts"] != 0
        || !video["nb_frames"].is_null()
        || !(2..PRESENTATION_PACKETS).contains(&frames.len())
        || parse_u64_string_field(&video["nb_read_packets"]) != Some(count)
        || video["tags"]
            .as_object()
            .is_some_and(|tags| tags.keys().any(|k| k.eq_ignore_ascii_case("alpha_mode")))
        || (!video["color_range"].is_null() && video["color_range"] != "tv")
        || (!video["color_space"].is_null() && video["color_space"] != "bt470bg")
    {
        return Err(VP8_UNPROVEN);
    }
    let [Some(width), Some(height)] =
        ["width", "height"].map(|k| video[k].as_u64().filter(|n| *n > 0))
    else {
        return Err(VP8_UNPROVEN);
    };
    let odd = !width.is_multiple_of(2) || !height.is_multiple_of(2);
    let mut end = 0;
    for frame in frames {
        let Some(next) = frame["duration"]
            .as_i64()
            .filter(|n| *n > 0)
            .and_then(|n| n.checked_add(end))
        else {
            return Err(VP8_UNPROVEN);
        };
        if frame["stream_index"] != video["index"]
            || frame["pts"] != end
            || frame["pix_fmt"] != "yuv420p"
        {
            return Err(VP8_UNPROVEN);
        }
        if frame["color_range"] != "tv" || frame["color_space"] != "bt470bg" {
            return Err("VP8 frames lack consistent color evidence. Original retained");
        }
        end = next;
    }
    let time = |ms: i64| format!("{}.{:03}000", ms / 1000, ms % 1000);
    let duration = &json["format"]["duration"];
    let corrected_end = if *duration == time(end) {
        None
    } else {
        if frames
            .last()
            .and_then(|f| f["pts"].as_i64())
            .is_none_or(|pts| *duration != time(pts))
        {
            return Err(
                "VP8 container duration cannot confirm the decoded frame end. Original retained",
            );
        }
        // A WebM muxer can store the last PTS as the segment duration. Require
        // independent track evidence for the final frame's entire display time.
        let track_end = format!(
            "{:02}:{:02}:{:02}.{:03}000000",
            end / 3_600_000,
            end / 60_000 % 60,
            end / 1000 % 60,
            end % 1000
        );
        if odd
            || !crate::delivery_codec_strategy::advanced_allows_lossy()
            || crate::runtime_config::regular_vid_only()
            || video["tags"]["DURATION"] != track_end
            || (!video["duration"].is_null() && video["duration"] != time(end))
            || !frames
                .iter()
                .all(|f| f["duration"] == frames[0]["duration"])
        {
            return Err(if odd { VP8_SHORT_ODD } else { VP8_SHORT });
        }
        Some(time(end))
    };
    if !video["duration_ts"].is_null() && video["duration_ts"] != end {
        return Err("VP8 track duration differs from the decoded frame end. Original retained");
    }
    if odd {
        return Err(
            "VP8 dimensions are odd and the color declaration is missing. Original retained",
        );
    }
    Ok((count, corrected_end))
}

fn presentation_command(path: &Path, groups: bool, tool: &Path) -> Command {
    let mut command = crate::ffmpeg_builder::FfprobeBuilder::new();
    command
        .input(path)
        .loglevel("error")
        .print_format("json")
        .arg("-threads")
        .arg("1")
        .show_format()
        .show_streams()
        .arg("-count_packets")
        .show_frames()
        // CONTRACT: `FFPROBE_FRAME_SHOW_ENTRIES` must include `side_data_list` (HDR10+).
        .show_entries(crate::constants::FFPROBE_FRAME_SHOW_ENTRIES)
        .read_intervals(format!("%+#{PRESENTATION_PACKETS}"));
    command.arg("-show_chapters");
    if groups {
        command.arg("-show_stream_groups");
    }
    command.build_command(Command::new(tool))
}

fn exact_single_frame_video_duration(json: &serde_json::Value) -> Result<f64, String> {
    let streams = json
        .get("streams")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| "ffprobe did not return a stream inventory".to_string())?;
    if streams.len() != 1 {
        return Err(format!(
            "container has {} streams; IMG requires exactly one video stream and no audio, subtitle, data, or attachment streams",
            streams.len()
        ));
    }

    let stream = &streams[0];
    if stream.get("codec_type").and_then(serde_json::Value::as_str) != Some("video") {
        return Err("the only stream is not a video stream".to_string());
    }
    let width = stream
        .get("width")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| "video stream width is unavailable; refusing to guess".to_string())?;
    let height = stream
        .get("height")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| "video stream height is unavailable; refusing to guess".to_string())?;
    if width == 0 || height == 0 {
        return Err("video stream has no valid image canvas".to_string());
    }

    let decoded_frames = parse_u64_string_field(&stream["nb_read_frames"])
        .ok_or_else(|| "decoded frame count is unavailable; refusing to guess".to_string())?;
    if decoded_frames != 1 {
        return Err(format!(
            "decoded frame count is {decoded_frames}; IMG requires exactly one frame"
        ));
    }
    if let Some(declared_frames) = parse_u64_string_field(&stream["nb_frames"])
        && declared_frames != 1
    {
        return Err(format!(
            "declared frame count is {declared_frames}; IMG requires exactly one frame"
        ));
    }

    for section in ["chapters", "programs"] {
        if json
            .get(section)
            .and_then(serde_json::Value::as_array)
            .is_some_and(|entries| !entries.is_empty())
        {
            return Err(format!(
                "container has {section}; JXL cannot preserve that timeline structure"
            ));
        }
    }

    let format_duration = json
        .get("format")
        .and_then(|format| parse_f64_string_field(&format["duration"]));
    let duration = match format_duration {
        Some(duration) => Some(duration),
        None => parse_f64_string_field(&stream["duration"]),
    }
    .ok_or_else(|| "duration is unavailable; refusing to infer a still image".to_string())?;
    if !duration.is_finite() || duration < 0.0 {
        return Err(format!("duration {duration} is invalid"));
    }
    if duration > crate::constants::MICRO_CLIP_CEILING_SECS {
        return Err(format!(
            "duration {duration:.3}s exceeds the IMG still-container ceiling of {:.3}s",
            crate::constants::MICRO_CLIP_CEILING_SECS
        ));
    }
    Ok(duration)
}

/// Prove that a video container is semantically a still image before IMG is
/// allowed to decode it. Unknown frame counts or extra streams fail closed.
///
/// # Errors
/// Returns `FFprobeError` when the exact inventory cannot be obtained.
pub fn probe_single_frame_video_still(
    path: &Path,
) -> Result<SingleFrameVideoStillProbe, FFprobeError> {
    if !is_ffprobe_available() {
        return Err(FFprobeError::ToolNotFound(
            crate::infra::static_logs::messages::MSG_PROBE_TOOL_MISSING.to_string(),
        ));
    }
    validate_probe_target(path)?;

    let mut command = crate::ffmpeg_builder::FfprobeBuilder::new();
    command
        .input(path)
        .loglevel("error")
        .print_format("json")
        .show_format()
        .show_streams()
        .count_frames()
        .arg("-show_chapters")
        .arg("-show_programs");
    let mut process = command.build();
    let output = run_ffprobe_command(&mut process, path, "exact single-frame inventory")?;
    if !output.status.success() {
        return Err(FFprobeError::ExecutionFailed(contextual_ffprobe_error(
            path,
            "exact single-frame inventory",
            output.stderr.trim(),
        )));
    }
    let json: serde_json::Value = serde_json::from_str(&output.stdout)
        .map_err(|error| FFprobeError::ParseError(error.to_string()))?;
    let duration = match exact_single_frame_video_duration(&json) {
        Ok(duration) => duration,
        Err(reason) => return Ok(SingleFrameVideoStillProbe::Ineligible(reason)),
    };

    // A single output picture can still be one selected view. Keep the
    // inventory decision instead of discarding it in the frame-count probe.
    let (mut probe, reason) = probe_presentation(path)?;
    if let Some(reason) = reason
        && stream_codec_is(&json["streams"][0], |label| {
            super::codecs::is_vvc(label) || super::codecs::is_av2(label)
        })
    {
        return Ok(SingleFrameVideoStillProbe::Ineligible(reason.to_string()));
    }
    probe.duration = Some(duration);
    probe.frame_count = Some(1);
    Ok(SingleFrameVideoStillProbe::Eligible(Box::new(probe)))
}

/// Identify a QuickTime-branded MOV whose non-cover video streams are all HEVC.
/// Audio and other non-video streams are allowed; filenames are not consulted.
///
/// # Errors
/// Returns an error when a claimed `QuickTime` file cannot be read or probed reliably.
pub fn is_hevc_quicktime_mov(path: &Path) -> Result<bool, FFprobeError> {
    validate_probe_target(path)?;
    let mut file = std::fs::File::open(path)?;
    match crate::format_detect::quicktime_brand(&mut file)? {
        None => return Ok(false),
        Some(false) => {
            return Err(FFprobeError::ParseError(
                "invalid QuickTime ftyp box".into(),
            ));
        }
        Some(true) => {}
    }
    hevc_inventory(path, false)
}

/// Regular VID preserves only hvc1 movies. The wider conversion policy also
/// protects legacy HEVC MOV originals from accidental re-encoding.
///
/// # Errors
/// Reports unreadable movie headers and probe failures.
pub fn hvc1_container(
    path: &Path,
) -> Result<Option<crate::format_detect::FormatKind>, FFprobeError> {
    use crate::format_detect::FormatKind;
    validate_probe_target(path)?;
    let mut file = crate::io_utils::open_regular_nofollow(path)?;
    match crate::format_detect::movie_brand(&mut file)? {
        Some(kind @ (FormatKind::Mov | FormatKind::Mp4)) if hevc_inventory(path, true)? => {
            Ok(Some(kind))
        }
        Some(FormatKind::Unknown) => Err(FFprobeError::MovieContainer("invalid movie ftyp box")),
        _ => Ok(None),
    }
}

const AAC_PACKET_END: &str = "AAC packet ended before its END element";
const AAC_EXHAUSTED: &str = "Input buffer exhausted before END element found";
const AAC_CONFIG_SAMPLE: &str = "First AAC sample repeats the track configuration instead of audio";
const HEVC_QP_RANGE: &str = "HEVC cu_qp_delta is outside the valid range";

/// Classify only typed probe evidence. Paths and outer error messages are untrusted.
#[must_use]
pub fn movie_failure_code(error: &anyhow::Error) -> Option<&'static str> {
    match error.downcast_ref::<FFprobeError>()? {
        FFprobeError::AudioDecode(AAC_CONFIG_SAMPLE) => Some("movie_aac_config_sample"),
        FFprobeError::AudioDecode(AAC_PACKET_END) => Some("movie_aac_packet"),
        FFprobeError::VideoDecode(HEVC_QP_RANGE) => Some("movie_hevc_qp"),
        FFprobeError::AudioDecode(_) => Some("movie_audio_decode"),
        FFprobeError::VideoDecode(_) => Some("movie_video_decode"),
        FFprobeError::MovieContainer(_) => Some("movie_container"),
        _ => None,
    }
}

fn is_aac_config_sample(json: &serde_json::Value) -> bool {
    let (Some([track]), Some([sample])) = (
        json["streams"].as_array().map(Vec::as_slice),
        json["packets"].as_array().map(Vec::as_slice),
    ) else {
        return false;
    };
    let Some(rate) = parse_u64_string_field(&track["sample_rate"]).filter(|&rate| rate > 0) else {
        return false;
    };
    track["codec_name"] == "aac"
        && track["profile"] == "LC"
        && track["time_base"] == format!("1/{rate}")
        && track["index"].is_u64()
        && sample["stream_index"] == track["index"]
        && track["extradata_size"] == 2
        && sample["size"] == "2"
        && sample["pts"] == 0
        && sample["dts"] == 0
        && sample["duration"] == 1024
        && sample["flags"]
            .as_str()
            .is_some_and(|s| s.trim_end_matches('_') == "K")
        && track["extradata_hash"] == sample["data_hash"]
        && track["extradata_hash"]
            .as_str()
            .and_then(|s| s.strip_prefix("SHA256:"))
            .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// Identify a duplicated configuration packet. This alone cannot authorize repair.
#[must_use]
pub fn first_aac_is_config(path: &Path) -> bool {
    first_aac_config_sample(path, true).is_some()
}

fn first_aac_config_sample(path: &Path, stored: bool) -> Option<serde_json::Value> {
    let mut file = crate::io_utils::open_regular_nofollow(path).ok()?;
    if !matches!(
        crate::format_detect::movie_brand(&mut file).ok()?,
        Some(crate::format_detect::FormatKind::Mp4 | crate::format_detect::FormatKind::Mov)
    ) {
        return None;
    }
    let mut command = crate::ffmpeg_builder::FfprobeBuilder::new();
    command
        .input(path)
        .loglevel("error")
        .print_format("json")
        .select_streams_custom("a")
        .read_intervals("%+#1")
        .arg("-ignore_editlist")
        .arg(if stored { "1" } else { "0" })
        .arg("-show_data_hash")
        .arg("sha256")
        .show_entries(
            "stream=index,codec_name,profile,sample_rate,time_base,channels,nb_frames,\
             extradata_size,extradata_hash:packet=stream_index,pts,dts,duration,pos,size,flags,data_hash",
        );
    let output = crate::process_runner::ManagedProcess::spawn_captured(&mut command.build())
        .ok()?
        .wait_timeout(ffprobe_timeout(), "first AAC sample")
        .ok()?;
    let error = output.stderr.trim();
    if !output.status.success()
        || error.lines().count() != 1
        || !error.starts_with("[aac @ ")
        || !error.ends_with(AAC_EXHAUSTED)
    {
        return None;
    }
    serde_json::from_str(&output.stdout)
        .ok()
        .filter(is_aac_config_sample)
}

fn movie_probe_error(path: &Path, query: &'static str, stderr: &str) -> FFprobeError {
    // Classify decoder diagnostics before adding a possibly user-controlled path.
    let mut fallback = None;
    for line in stderr.lines().map(str::trim) {
        if line.starts_with("[aac @ ") {
            if line.contains(AAC_EXHAUSTED) {
                if stderr.trim() == line && first_aac_is_config(path) {
                    return FFprobeError::AudioDecode(AAC_CONFIG_SAMPLE);
                }
                return FFprobeError::AudioDecode(AAC_PACKET_END);
            }
            fallback.get_or_insert(FFprobeError::AudioDecode("AAC decoder reported an error"));
        } else if line.starts_with("[hevc @ ") {
            if line.contains("cu_qp_delta") && line.contains("outside the valid range") {
                return FFprobeError::VideoDecode(HEVC_QP_RANGE);
            }
            fallback.get_or_insert(FFprobeError::VideoDecode("HEVC decoder reported an error"));
        } else if line.starts_with("[mov,mp4,")
            && (line.ends_with("moov atom not found") || line.ends_with("error reading header"))
        {
            fallback.get_or_insert(FFprobeError::MovieContainer("unreadable movie header"));
        }
    }
    fallback.unwrap_or_else(|| {
        FFprobeError::ExecutionFailed(contextual_ffprobe_error(path, query, stderr.trim()))
    })
}

fn hevc_inventory(path: &Path, hvc1_only: bool) -> Result<bool, FFprobeError> {
    if !is_ffprobe_available() {
        return Err(FFprobeError::ToolNotFound(
            crate::infra::static_logs::messages::MSG_PROBE_TOOL_MISSING.to_string(),
        ));
    }

    let mut command = crate::ffmpeg_builder::FfprobeBuilder::new();
    command
        .input(path)
        .loglevel("error")
        .print_format("json")
        .show_streams()
        .show_format();
    let output = run_ffprobe_command(&mut command.build(), path, "QuickTime stream inventory")?;
    if !output.status.success() || !output.stderr.trim().is_empty() {
        return Err(movie_probe_error(
            path,
            "QuickTime stream inventory",
            &output.stderr,
        ));
    }
    let json: serde_json::Value = serde_json::from_str(&output.stdout)
        .map_err(|error| FFprobeError::ParseError(error.to_string()))?;
    let format = json["format"]["format_name"]
        .as_str()
        .ok_or_else(|| FFprobeError::ParseError("missing container format".into()))?;
    if !format.split(',').any(|name| name == "mov") {
        return Ok(false);
    }
    let streams = json
        .get("streams")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| FFprobeError::ParseError("missing stream inventory".into()))?;
    // A renamed Live Photo movie can be the only member in this folder.
    // Never offer it for standalone import or authorize cleanup from an old receipt.
    Ok(has_only_hevc_video(streams, hvc1_only) && !has_motion_identifier(&json))
}

fn has_motion_identifier(json: &serde_json::Value) -> bool {
    std::iter::once(&json["format"])
        .chain(json["streams"].as_array().into_iter().flatten())
        .filter_map(|item| item["tags"].as_object())
        .any(|fields| {
            fields.iter().any(|(key, val)| {
                (key.eq_ignore_ascii_case("com.apple.quicktime.content.identifier")
                    || key.eq_ignore_ascii_case("com.apple.quicktime.still-image-time"))
                    && !val.is_null()
                    && val.as_str().is_none_or(|value| !value.trim().is_empty())
            })
        })
}

fn has_only_hevc_video(streams: &[serde_json::Value], hvc1_only: bool) -> bool {
    if streams
        .iter()
        .any(|stream| stream["codec_type"].as_str().is_none())
    {
        return false;
    }
    let videos: Vec<_> = streams
        .iter()
        .filter(|stream| stream["codec_type"].as_str() == Some("video"))
        .collect();
    if videos
        .iter()
        .any(|stream| !matches!(stream["disposition"]["attached_pic"].as_u64(), Some(0 | 1)))
    {
        return false;
    }
    let videos: Vec<_> = videos
        .into_iter()
        .filter(|stream| stream["disposition"]["attached_pic"].as_u64() == Some(0))
        .collect();
    !videos.is_empty()
        && videos.iter().all(|video| {
            video["codec_name"].as_str() == Some("hevc")
                && (!hvc1_only
                    || (video["codec_tag_string"].as_str() == Some("hvc1")
                        && video["extradata_size"]
                            .as_u64()
                            .is_some_and(|size| size >= 23)))
                && video["width"].as_u64().is_some_and(|n| n > 0)
                && video["height"].as_u64().is_some_and(|n| n > 0)
        })
}

/// Fully decode the video and verify its declared sample count before destructive use.
///
/// # Errors
/// Returns an error if decoding fails or completeness cannot be established.
pub fn validate_hevc_quicktime_mov(path: &Path) -> Result<bool, FFprobeError> {
    Ok(is_hevc_quicktime_mov(path)? && decode_movie_frames(path, MoviePass::Video)?)
}

/// Return the real container only for a complete, multi-frame hvc1 movie.
///
/// # Errors
/// Reports invalid containers, decoder errors and incomplete frame counts.
pub fn validate_hvc1_video(
    path: &Path,
) -> Result<Option<crate::format_detect::FormatKind>, FFprobeError> {
    let Some(kind) = hvc1_container(path)? else {
        return Ok(None);
    };
    Ok(decode_movie_frames(path, MoviePass::Audiovisual)?.then_some(kind))
}

#[derive(Clone, Copy)]
enum MoviePass {
    Video,
    Audiovisual,
    StoredVideo,
}

pub(crate) fn lossless_movie_motion(path: &Path) -> Result<bool, FFprobeError> {
    let inventory = movie_frame_inventory(path, MoviePass::Audiovisual)?;
    let video = inventory["streams"]
        .as_array()
        .and_then(|streams| streams.iter().find(|s| s["codec_type"] == "video"))
        .ok_or_else(|| FFprobeError::ParseError("Missing lossless video stream".into()))?;
    let count = parse_u64_string_field(&video["nb_read_frames"])
        .ok_or_else(|| FFprobeError::ParseError("Cannot count decoded video frames".into()))?;
    if parse_u64_string_field(&video["nb_frames"]).is_some_and(|total| total != count) {
        return Err(FFprobeError::ParseError(
            "Lossless video has hidden or incomplete frames".into(),
        ));
    }
    Ok(count > 1)
}

fn movie_frame_inventory(path: &Path, pass: MoviePass) -> Result<serde_json::Value, FFprobeError> {
    let mut command = crate::ffmpeg_builder::FfprobeBuilder::new();
    command
        .input(path)
        .loglevel("error")
        .print_format("json")
        .show_streams()
        .count_frames()
        .arg("-err_detect")
        .arg("explode");
    // The initial stream probe only samples audio. Decode it during the same
    // sequential read as video so a damaged late packet cannot pass admission.
    if !matches!(pass, MoviePass::Audiovisual) {
        command.select_streams_custom("V");
    }
    if matches!(pass, MoviePass::StoredVideo) {
        command
            .arg("-ignore_editlist")
            .arg("1")
            .arg("-count_packets");
    }
    let context = format!("full QuickTime video decode for {}", path.display());
    let output = crate::process_runner::ManagedProcess::spawn(&mut command.build())
        .and_then(|process| process.wait_timeout(Duration::from_secs(3600), &context))
        .map_err(|error| FFprobeError::ExecutionFailed(format!("{context}: {error}")))?;
    if !output.status.success() || !output.stderr.trim().is_empty() {
        return Err(movie_probe_error(
            path,
            "full QuickTime video decode",
            &output.stderr,
        ));
    }
    serde_json::from_str(&output.stdout)
        .map_err(|error| FFprobeError::ParseError(error.to_string()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VideoEdit {
    Discarded,
    Omitted,
}

// Edits can flag preroll or skip whole packets. Both require a second
// error-free decode accounting for every stored packet and frame.
fn video_edit_evidence(
    path: &Path,
    declared: u64,
    visible: u64,
    index: u64,
) -> Result<Option<VideoEdit>, FFprobeError> {
    if visible == 0 || visible >= declared {
        return Ok(None);
    }
    let mut command = crate::ffmpeg_builder::FfprobeBuilder::new();
    command
        .input(path)
        .loglevel("error")
        .select_streams_custom("V")
        .show_entries("packet=flags")
        .print_format("csv=p=0");
    let flags = run_ffprobe_command(&mut command.build(), path, "QuickTime edit list packets")?;
    if !flags.status.success() || !flags.stderr.trim().is_empty() {
        return Err(FFprobeError::ExecutionFailed(contextual_ffprobe_error(
            path,
            "QuickTime edit list packets",
            flags.stderr.trim(),
        )));
    }
    let mut packets = 0u64;
    let mut discarded = 0u64;
    for flag in flags.stdout.lines() {
        if flag.is_empty() || !flag.bytes().all(|b| matches!(b, b'_' | b'K' | b'D')) {
            return Ok(None);
        }
        packets += 1;
        discarded += u64::from(flag.contains('D'));
    }
    let edit = if packets == declared && packets - discarded == visible {
        VideoEdit::Discarded
    } else if packets == visible && discarded == 0 {
        VideoEdit::Omitted
    } else {
        return Ok(None);
    };
    let raw = movie_frame_inventory(path, MoviePass::StoredVideo)?;
    let Some([track]) = raw["streams"].as_array().map(Vec::as_slice) else {
        return Ok(None);
    };
    let verified = track["index"].as_u64() == Some(index)
        && parse_u64_string_field(&track["nb_frames"]) == Some(declared)
        && parse_u64_string_field(&track["nb_read_packets"]) == Some(declared)
        && parse_u64_string_field(&track["nb_read_frames"]) == Some(declared);
    Ok(verified.then_some(edit))
}

fn decode_movie_frames(path: &Path, pass: MoviePass) -> Result<bool, FFprobeError> {
    let json = movie_frame_inventory(path, pass)?;
    decoded_movie_frames(path, &json)
}

fn decoded_movie_frames(path: &Path, json: &serde_json::Value) -> Result<bool, FFprobeError> {
    let streams = json["streams"]
        .as_array()
        .ok_or_else(|| FFprobeError::ParseError("missing decoded stream inventory".into()))?;
    let mut video = Vec::new();
    for stream in streams {
        match stream["codec_type"].as_str() {
            Some("video") if stream["disposition"]["attached_pic"].as_u64() == Some(0) => {
                video.push(stream);
            }
            Some("audio")
                if parse_u64_string_field(&stream["nb_read_frames"]).unwrap_or(0) == 0 =>
            {
                return Err(FFprobeError::AudioDecode("no decodable audio frames"));
            }
            None => {
                return Err(FFprobeError::ParseError(
                    "missing decoded stream type".into(),
                ));
            }
            _ => {}
        }
    }
    let streams = video.as_slice();
    if streams.is_empty() {
        return Err(FFprobeError::ParseError(
            "expected decoded video streams".into(),
        ));
    }
    let mut dynamic = false;
    for stream in streams {
        let declared = parse_u64_string_field(&stream["nb_frames"]);
        let decoded = parse_u64_string_field(&stream["nb_read_frames"]);
        if let (Some(total), Some(visible), Some(index)) =
            (declared, decoded, stream["index"].as_u64())
            && streams.len() == 1
            // Omitted packets only explain retention. They cannot authorize import.
            && video_edit_evidence(path, total, visible, index)? == Some(VideoEdit::Discarded)
        {
            tracing::info!(
                total,
                visible,
                "VID edit list verified against all stored video samples"
            );
            return Ok(visible >= 2);
        }
        if !matches!((declared, decoded), (Some(a), Some(b)) if a > 0 && a == b) {
            return Err(FFprobeError::ParseError(format!(
                "video completeness could not be verified: declared {declared:?}, decoded {decoded:?}"
            )));
        }
        dynamic |= decoded.is_some_and(|count| count >= 2);
    }
    Ok(dynamic)
}

/// Parses a string field from JSON as u64.
///
/// # Arguments
/// * `value` - The JSON value to parse
///
/// # Returns
/// Parsed u64 value, or None if parsing fails
fn parse_u64_string_field(value: &serde_json::Value) -> Option<u64> {
    crate::numeric_cast::parse_option_strict(value.as_str(), "u64_field")
}

/// `nb_frames` for each video stream (empty when ffprobe is unavailable or
/// probe fails).
#[must_use]
pub fn video_stream_frame_counts(path: &Path) -> Vec<u64> {
    let Ok(json) = run_ffprobe_json(path) else {
        return Vec::new();
    };
    let Some(streams) = json.get("streams").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    streams
        .iter()
        .filter(|stream| stream["codec_type"].as_str() == Some("video"))
        .filter_map(|stream| parse_u64_string_field(&stream["nb_frames"]))
        .collect()
}

/// Returns true when `counts` look like a cover stream (≤1 frame) plus a longer
/// stream.
#[must_use]
pub(crate) fn isobmff_cover_stream_ambiguous_from_counts(counts: &[u64]) -> bool {
    if counts.len() <= 1 {
        return false;
    }
    let has_multi = counts.iter().any(|&c| c > 1);
    let has_single = counts.iter().any(|&c| c <= 1);
    has_multi && has_single
}

/// Multiple video streams where one looks like a single-frame cover/thumbnail
/// and another is longer.
#[must_use]
pub fn isobmff_cover_stream_ambiguous(path: &Path) -> bool {
    isobmff_cover_stream_ambiguous_from_counts(&video_stream_frame_counts(path))
}

/// Parses a string field from JSON as f64.
///
/// # Arguments
/// * `value` - The JSON value to parse
///
/// # Returns
/// Parsed f64 value, or None if parsing fails
fn parse_f64_string_field(value: &serde_json::Value) -> Option<f64> {
    crate::numeric_cast::parse_option_strict(value.as_str(), "f64_field")
}

/// Parses a string field from JSON, filtering out empty and "unknown" values.
///
/// # Arguments
/// * `value` - The JSON value to parse
///
/// # Returns
/// Filtered string value, or None if empty/unknown
fn parse_optional_known_string(value: &serde_json::Value) -> Option<String> {
    value
        .as_str()
        .filter(|s| !s.is_empty() && *s != "unknown")
        .map(str::to_string)
}

/// Collects string tags from a JSON tags object.
///
/// Extracts all key-value pairs from a JSON object representing tags,
/// filtering for string values only.
///
/// # Arguments
/// * `tags_value` - The JSON value containing tags
///
/// # Returns
/// `HashMap` of tag key-value pairs
fn collect_string_tags(tags_value: &serde_json::Value) -> HashMap<String, String> {
    let mut tags = HashMap::new();
    if let Some(tags_obj) = tags_value.as_object() {
        for (key, value) in tags_obj {
            if let Some(string_value) = value.as_str() {
                tags.insert(key.clone(), string_value.to_string());
            }
        }
    }
    tags
}

/// Still-image and pipe muxers often omit `format.duration`; absence is not a
/// probe defect.
fn format_duration_absent_is_expected(format_name: &str, path: &Path) -> bool {
    let name = format_name.to_ascii_lowercase();
    if name.contains("heif")
        || name.contains("heic")
        || name.contains("avif")
        || name.contains("webp")
        || name.contains("image2")
        || name.contains("png_pipe")
        || name.contains("gif")
        || name.contains("bmp")
        || name.contains("tiff")
        || name.contains("jpeg_pipe")
        || name.contains("mjpeg")
        || name.contains("jxl")
        || name.contains("jpegxl")
        || name.contains("jpeg_xl")
    {
        return true;
    }
    let ext = crate::media_conversion_gate::path_extension_lowercase_or_empty_unchecked(path);
    crate::constants::IMAGE_EXTENSIONS.contains(&ext.as_str())
}

/// Parses the format information from `FFprobe` `JSON` output.
///
/// Extracts format-level metadata including format name, duration,
/// bit rate, and other format-specific information.
///
/// # Arguments
/// * `format` - The format `JSON` object from `FFprobe`
/// * `path` - Source path (extension used when muxer name is generic)
///
/// # Returns
/// Parsed format information, or `FFprobeError` if parsing fails
fn parse_probe_format(
    format: &serde_json::Value,
    path: &Path,
) -> Result<ProbeFormatInfo, FFprobeError> {
    let format_name = format["format_name"]
        .as_str()
        .ok_or_else(|| FFprobeError::ParseError("Missing format_name".to_string()))?
        .to_string();
    let size = parse_u64_string_field(&format["size"])
        .ok_or_else(|| FFprobeError::ParseError("Missing or invalid file size".to_string()))?;

    // `bit_rate` is absent for many image containers (WebP, AVIF) — treat as
    // optional.
    let bit_rate = parse_u64_string_field(&format["bit_rate"]);
    if bit_rate.is_none() {
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_PROBE,
            crate::infra::static_logs::messages::MSG_PROBE_BITRATE_MISSING
        );
    }

    // `duration` is optional in the format section for still-image and pipe muxers.
    let duration = parse_f64_string_field(&format["duration"]);
    if duration.is_none() && !format_duration_absent_is_expected(&format_name, path) {
        crate::media_conversion_gate::probe_format_duration_missing_audit();
    }

    Ok(ProbeFormatInfo {
        format_name,
        size,
        bit_rate,
        duration,
        tags: collect_string_tags(&format["tags"]),
    })
}

/// Selects the primary video stream from available streams.
///
/// Filters streams to find video streams and selects the most appropriate one.
/// Returns an error if no video stream is found.
///
/// # Arguments
/// * `streams` - Array of stream `JSON` objects from `FFprobe`
///
/// # Returns
/// Tuple of (`stream_index`, `stream_json`) for the selected video stream
fn select_video_stream<'a>(
    streams: &'a [serde_json::Value],
    path: Option<&Path>,
) -> Result<(usize, &'a serde_json::Value), FFprobeError> {
    let video_streams: Vec<(usize, &'a serde_json::Value)> = streams
        .iter()
        .enumerate()
        .filter(|(_, stream)| stream["codec_type"].as_str() == Some("video"))
        .collect();

    if video_streams.is_empty() {
        return Err(FFprobeError::ParseError(
            "No video stream found".to_string(),
        ));
    }

    // A stream with zero or absent dimensions is not selectable as the primary
    // stream.
    let has_valid_dimensions = |stream: &serde_json::Value| -> bool {
        stream["width"].as_u64().is_some_and(|w| w > 0)
            && stream["height"].as_u64().is_some_and(|h| h > 0)
    };

    let (fallback_index, stream) = if video_streams.len() > 1 {
        video_streams
            .into_iter()
            .max_by_key(|(_, stream)| {
                // `nb_frames` absent → treat as 0 (lowest sort priority); this is
                // intentional: a stream with unknown frame count loses to one with known count.
                let nb = crate::media_conversion_gate::probe_ffprobe_stream_nb_frames_sort_or_zero(
                    parse_u64_string_field(&stream["nb_frames"]),
                );
                (u8::from(has_valid_dimensions(stream)), nb)
            })
            .ok_or_else(|| FFprobeError::ParseError("No video stream found".to_string()))?
    } else {
        video_streams
            .into_iter()
            .next()
            .ok_or_else(|| FFprobeError::ParseError("No video stream found".to_string()))?
    };

    let actual_index = crate::media_conversion_gate::probe_stream_index_or_fallback(
        stream["index"]
            .as_u64()
            .and_then(|index| crate::numeric_cast::u64_to_usize_strict(index, "stream_index")),
        fallback_index,
        path,
    );

    Ok((actual_index, stream))
}

/// Resolves the accurate duration from format and stream information.
///
/// Uses format duration as primary source, falls back to stream duration.
/// Applies format-specific corrections and fallbacks for different container
/// types.
///
/// # Arguments
/// * `format_duration` - Duration from format information
/// * `video_stream` - The video stream JSON object
/// * `format_name` - The container format name
/// * `path` - The file path for debugging
///
/// # Returns
/// Resolved duration in seconds
fn resolve_probe_duration(
    format_duration: Option<f64>,
    video_stream: &serde_json::Value,
    format_name: &str,
    path: &Path,
) -> Result<Option<f64>, FFprobeError> {
    // `format_duration` was already validated as present in `parse_probe_format`;
    // the stream-level fallback is a secondary source for edge cases.
    let mut duration = format_duration.filter(|&d| d > 0.0_f64);

    if duration.is_none() {
        duration = parse_f64_string_field(&video_stream["duration"]);
    }

    // Root fix: ffprobe often reports 0/N/A duration for animated WebP
    // (`webp_pipe`). Loop-intent logic requires a real duration; derive it from
    // ANMF frame durations.
    if duration.is_none() && format_name.contains("webp") {
        let data = read_native_probe_bytes(path, "webp duration fallback")?;
        if let Some(native_dur) = crate::image_formats::webp::duration_secs_from_bytes(&data)
            .map_err(|error| FFprobeError::ParseError(error.to_string()))?
        {
            let native_dur = f64::from(native_dur);
            if native_dur > 0.0_f64 {
                duration = Some(native_dur);
            }
        }
    }

    if duration.is_none() && format_name.contains("gif") {
        let data = read_native_probe_bytes(path, "gif duration fallback")?;
        if let Some(stats) = crate::image_formats::gif::timing_stats_from_bytes(&data)
            .map_err(|err| FFprobeError::ParseError(err.to_string()))?
            && stats.duration_secs > 0.0_f64
        {
            duration = Some(stats.duration_secs);
        }
    }

    if duration.is_none() && format_name.contains("png") {
        let data = read_native_probe_bytes(path, "apng duration fallback")?;
        if let Some(stats) = crate::image_detection::apng_timing_stats_from_bytes(&data)
            && stats.duration_secs > 0.0_f64
        {
            duration = Some(stats.duration_secs);
        }
    }

    if duration.is_none() {
        duration = probe_duration_from_frame_count_and_fps(
            parse_u64_string_field(&video_stream["nb_frames"]),
            parse_optional_frame_rate_field(video_stream, "avg_frame_rate", path),
            parse_optional_frame_rate_field(video_stream, "r_frame_rate", path),
        );
    }

    // Allow 0.0 duration for formats like headless GIFs where duration is not
    // globally specified
    Ok(duration)
}

fn parse_optional_frame_rate_field(
    video_stream: &serde_json::Value,
    field_name: &str,
    path: &Path,
) -> Option<f64> {
    let Some(raw) = video_stream[field_name].as_str() else {
        return None;
    };
    match parse_frame_rate(raw) {
        Ok(value) => Some(value),
        Err(err) => {
            crate::media_conversion_gate::probe_layer_audit(
                "ffprobe_frame_rate_parse_failed",
                path,
                format!("{field_name}={raw:?} could not be parsed as frame rate: {err}"),
            );
            None
        }
    }
}

fn read_native_probe_bytes(path: &Path, context: &str) -> Result<Vec<u8>, FFprobeError> {
    std::fs::read(path).map_err(|err| {
        FFprobeError::IoError(io::Error::new(
            err.kind(),
            format!("{context} read failed for {}: {err}", path.display()),
        ))
    })
}

#[must_use]
fn probe_duration_from_frame_count_and_fps(
    nb_frames: Option<u64>,
    avg_frame_rate: Option<f64>,
    r_frame_rate: Option<f64>,
) -> Option<f64> {
    let frames = nb_frames.filter(|count| *count > 0)?;
    let fps = crate::media_conversion_gate::probe_ffprobe_fps_avg_or_r_frame_rate(
        avg_frame_rate,
        r_frame_rate,
    )?;
    let secs = crate::numeric_cast::u64_to_f64(frames) / fps;
    (secs.is_finite() && secs > 0.0_f64).then_some(secs)
}

/// Parses a required u32 field from video stream JSON.
///
/// Attempts to parse the specified field as `u32`, with fallback to
/// `coded_width`/`coded_height` for width/height fields. Returns an error if
/// the field is missing or invalid.
///
/// # Arguments
/// * `video_stream` - The video stream JSON object
/// * `field_name` - The field name to parse
///
/// # Returns
/// Parsed `u32` value, or `FFprobeError` if parsing fails
fn parse_required_u32_field(
    video_stream: &serde_json::Value,
    field_name: &str,
) -> Result<u32, FFprobeError> {
    let raw_value =
        crate::media_conversion_gate::probe_ffprobe_stream_u64_field(video_stream, field_name)
            .ok_or_else(|| FFprobeError::ParseError(format!("Missing {field_name}")))?;

    u32::try_from(raw_value)
        .map_err(|e| FFprobeError::ParseError(format!("Invalid {field_name}: {raw_value} - {e}")))
}

// Metric sizing needs the same track selection as admission, without decoding
// the first 300 packets again for each metric. Never use this as playback proof.
pub(crate) fn probe_dimensions(path: &Path) -> Result<(u32, u32), FFprobeError> {
    validate_probe_target(path)?;
    let mut command = crate::ffmpeg_builder::FfprobeBuilder::new();
    command
        .input(path)
        .loglevel("error")
        .show_entries("format=format_name:stream=index,codec_type,nb_frames,width,height")
        .print_format("json");
    let out = run_ffprobe_command(&mut command.build(), path, "dimensions")?;
    if !out.status.success() {
        return Err(FFprobeError::ExecutionFailed(format!(
            "Dimension probe failed ({})",
            out.status
        )));
    }
    // Some image containers need the full probe's format-specific recovery.
    if !out.stderr.trim().is_empty() {
        return probe_stream_properties(path).map(|p| (p.width, p.height));
    }
    let json: serde_json::Value =
        serde_json::from_str(&out.stdout).map_err(|e| FFprobeError::ParseError(e.to_string()))?;
    let streams = json["streams"].as_array().ok_or_else(|| {
        FFprobeError::ParseError("Missing stream inventory for dimensions".into())
    })?;
    let (_, stream) = select_video_stream(streams, Some(path))?;
    parse_dimensions(
        stream,
        json["format"]["format_name"].as_str().unwrap_or_default(),
        path,
    )
}

fn parse_dimensions(
    stream: &serde_json::Value,
    format_name: &str,
    path: &Path,
) -> Result<(u32, u32), FFprobeError> {
    let width = parse_required_u32_field(stream, "width")?;
    let height = parse_required_u32_field(stream, "height")?;
    if width > 0 && height > 0 {
        return Ok((width, height));
    }
    if let Some((w, h)) =
        crate::media_conversion_gate::probe_ffprobe_zero_dimension_recovery(path, format_name)
        && w > 0
        && h > 0
    {
        crate::media_conversion_gate::probe_bitstream_dimension_recovery_audit(
            path, width, height, w, h,
        );
        return Ok((w, h));
    }
    Err(FFprobeError::ParseError(format!(
        "Invalid dimensions: {width}x{height}"
    )))
}

/// Parses all video stream fields into a structured `VideoStreamFields`.
///
/// Extracts codec information, dimensions, frame rates, bit rates,
/// and other video-specific metadata from the video stream JSON.
///
/// # Arguments
/// * `video_stream` - The video stream JSON object
/// * `format_name` - The container format name
/// * `duration` - The resolved video duration
/// * `path` - The file path for debugging
///
/// # Returns
/// Parsed video stream fields, or `FFprobeError` if parsing fails
fn parse_video_stream_fields(
    video_stream: &serde_json::Value,
    format_name: &str,
    duration: Option<f64>,
    path: &Path,
) -> Result<VideoStreamFields, FFprobeError> {
    // FFprobe omits codec_name for unimplemented sample entries. Preserve only
    // the AV2 identifier needed by the retention gate, never infer a decoder.
    let video_codec = video_stream["codec_name"]
        .as_str()
        .or_else(|| {
            video_stream["codec_tag_string"]
                .as_str()
                .filter(|tag| super::codecs::is_av2(tag))
                .map(|_| "av2")
        })
        .ok_or_else(|| FFprobeError::ParseError("Missing video codec name".to_string()))?
        .to_string();
    let video_codec_long = crate::media_conversion_gate::probe_ffprobe_optional_string(
        video_stream["codec_long_name"].as_str(),
        "codec_long_name",
        &format!("ffprobe video stream for {}", path.display()),
    );
    let (width, height) = parse_dimensions(video_stream, format_name, path)?;

    let frame_rate = parse_optional_frame_rate_field(video_stream, "r_frame_rate", path);

    let mut avg_frame_rate = parse_optional_frame_rate_field(video_stream, "avg_frame_rate", path);
    let is_variable_frame_rate =
        detect_vfr_enhanced(video_stream, frame_rate, avg_frame_rate, format_name);
    let mut frame_count = parse_u64_string_field(&video_stream["nb_frames"]);

    // Root fix for Safari-style animated WebP: ffprobe often reports invalid frame
    // metadata (e.g. nb_frames missing/absurd, image data not found) even when
    // ANMF frames exist. If the container is animated per native markers, trust
    // native frame counting.
    if format_name.contains("webp") {
        let data = read_native_probe_bytes(path, "webp native frame fallback")?;
        if crate::image_formats::webp::is_animated_from_bytes(&data) {
            let native_frames = u64::from(
                crate::image_formats::webp::count_frames_from_bytes(&data)
                    .map_err(|e| FFprobeError::ParseError(e.to_string()))?,
            );
            if native_frames > 1 {
                frame_count = Some(native_frames);
            }
            if duration.is_none()
                && let Some(duration_secs) =
                    crate::image_formats::webp::duration_secs_from_bytes(&data)
                        .map_err(|error| FFprobeError::ParseError(error.to_string()))?
            {
                let duration_secs = f64::from(duration_secs);
                if duration_secs > 0.0_f64 {
                    avg_frame_rate =
                        frame_count.map(|fc| crate::numeric_cast::u64_to_f64(fc) / duration_secs);
                }
            }
        }
    }

    // Root fix: ffprobe often under-reports `nb_frames` for animated GIF (M126).
    if format_name.contains("gif") || video_codec.eq_ignore_ascii_case("gif") {
        let data = read_native_probe_bytes(path, "gif native frame fallback")?;
        let count = crate::image_formats::gif::count_frames_from_bytes(&data)
            .map_err(|err| FFprobeError::ParseError(err.to_string()))?;
        let native_frames = u64::from(count);
        if native_frames > 1 {
            frame_count = Some(native_frames);
            if duration.is_none() {
                let stats = crate::image_formats::gif::timing_stats_from_bytes(&data)
                    .map_err(|err| FFprobeError::ParseError(err.to_string()))?;
                if let Some(stats) = stats
                    && stats.duration_secs > 0.0_f64
                {
                    avg_frame_rate =
                        Some(crate::numeric_cast::u64_to_f64(native_frames) / stats.duration_secs);
                }
            }
        }
    }

    // Root fix: APNG via `png_pipe` — use validated APNG structure when ffprobe
    // omits frames (M126).
    if format_name.contains("png")
        || format_name.contains("apng")
        || video_codec.eq_ignore_ascii_case("apng")
    {
        let data = read_native_probe_bytes(path, "apng native frame fallback")?;
        let info = crate::image::png_validation::parse_apng_animation(&data)
            .map_err(|error| FFprobeError::ParseError(error.to_string()))?;
        if let Some(info) = info.filter(|info| info.frame_count > 1) {
            let native_frames = u64::from(info.frame_count);
            frame_count = Some(native_frames);
            if duration.is_none() && info.duration_secs > 0.0_f64 {
                avg_frame_rate =
                    Some(crate::numeric_cast::u64_to_f64(native_frames) / info.duration_secs);
            }
        }
    }

    let pix_fmt = crate::media_conversion_gate::probe_pix_fmt_label(
        video_stream["pix_fmt"].as_str(),
        path,
        "extract_video_stream_fields",
    );
    // `has_b_frames` is an optional stream field; absent means the codec/container
    // did not advertise B-frame usage — treat as None to avoid forgery.
    let max_b_frames = video_stream["has_b_frames"]
        .as_i64()
        .map(|v| crate::media_conversion_gate::probe_b_frames_u8_or_max(v, path));

    let (stream_bit_depth, bit_depth_inferred_from_pix_fmt) =
        parse_stream_bit_depth(video_stream, &pix_fmt);

    Ok(VideoStreamFields {
        video_codec,
        video_codec_long,
        width,
        height,
        frame_rate,
        avg_frame_rate,
        frame_count,
        pix_fmt,
        color_space: parse_optional_known_string(&video_stream["color_space"]),
        color_transfer: parse_optional_known_string(&video_stream["color_transfer"]),
        color_primaries: parse_optional_known_string(&video_stream["color_primaries"]),
        bit_depth: stream_bit_depth,
        bit_depth_inferred_from_pix_fmt,
        profile: video_stream["profile"].as_str().map(str::to_string),
        level: video_stream["level"]
            .as_u64()
            .map(|level| format!("{:.1}", crate::numeric_cast::u64_to_f64(level) / 10.0_f64)),
        max_b_frames,
        encoder_settings: video_stream
            .get("tags")
            .and_then(crate::media_conversion_gate::probe_ffprobe_encoder_settings_from_tags),
        video_bit_rate: parse_u64_string_field(&video_stream["bit_rate"]),
        refs: video_stream["refs"]
            .as_u64()
            .and_then(|refs| crate::numeric_cast::u64_to_u32_strict(refs, "refs")),
        is_variable_frame_rate,
    })
}

/// Extracts audio stream information from available streams.
///
/// Searches for the first audio stream and extracts codec, bit rate,
/// sample rate, channel layout, and other audio-specific metadata.
///
/// # Arguments
/// * `streams` - Array of stream `JSON` objects from `FFprobe`
///
/// # Returns
/// Audio information struct with extracted fields
fn extract_audio_stream_fields(streams: &[serde_json::Value]) -> FFprobeAudioInfo {
    let Some(audio_stream) = streams
        .iter()
        .find(|stream| stream["codec_type"].as_str() == Some("audio"))
    else {
        return FFprobeAudioInfo::default();
    };

    FFprobeAudioInfo {
        present: true,
        codec: audio_stream["codec_name"].as_str().map(str::to_string),
        bit_rate: parse_u64_string_field(&audio_stream["bit_rate"]),
        sample_rate: parse_u64_string_field(&audio_stream["sample_rate"]).and_then(|sample_rate| {
            crate::numeric_cast::u64_to_u32_strict(sample_rate, "sample_rate")
        }),
        channels: audio_stream["channels"]
            .as_u64()
            .and_then(|channels| crate::numeric_cast::u64_to_u32_strict(channels, "channels")),
        duration: parse_f64_string_field(&audio_stream["duration"]),
        movie_timescale: None,
        he_preroll: false,
        lc_without_edits: false,
    }
}

/// Extracts subtitle stream information from available streams.
///
/// Searches for the first subtitle stream and extracts codec information.
/// Returns default info if no subtitle stream is found.
///
/// # Arguments
/// * `streams` - Array of stream `JSON` objects from `FFprobe`
///
/// # Returns
/// Subtitle information struct with extracted fields
fn extract_subtitle_stream_fields(streams: &[serde_json::Value]) -> FFprobeSubtitleInfo {
    let Some(subtitle_stream) = streams
        .iter()
        .find(|stream| stream["codec_type"].as_str() == Some("subtitle"))
    else {
        return FFprobeSubtitleInfo::default();
    };

    FFprobeSubtitleInfo {
        present: true,
        codec: subtitle_stream["codec_name"].as_str().map(str::to_string),
    }
}

/// Probe video file using ffprobe.
///
/// # Errors
/// Returns `FFprobeError` if `ffprobe` is not found, execution fails, or
/// parsing results fails.
///
/// # Panics
/// Panics if no video streams are found.
pub fn probe_video(path: &Path) -> Result<FFprobeResult, FFprobeError> {
    let mut result = probe_stream_properties(path)?;
    if let Some(fc_val) = result.frame_count
        && (fc_val <= crate::constants::FRAME_COUNT_TRUST_LOWER_LIMIT
            || fc_val > crate::constants::FRAME_COUNT_TRUST_UPPER_LIMIT)
        && let crate::media_penetration::PenetrationResult::Verified(real_count) =
            crate::media_penetration::detect_real_frame_count(path, Some(fc_val))
        && real_count > 0
    {
        result.frame_count = Some(fc_val.max(real_count));
    }

    Ok(result)
}

/// For dimensions, codec and duration only. Counting a long movie here would
/// repeat a full decode for every caller and every candidate.
pub(crate) fn probe_stream_properties(path: &Path) -> Result<FFprobeResult, FFprobeError> {
    probe_presentation(path).map(|(probe, _)| probe)
}

// Read stream and frame declarations without extra silence or frame-count decoding.
pub(crate) fn probe_presentation(
    path: &Path,
) -> Result<(FFprobeResult, Option<&'static str>), FFprobeError> {
    let (probe, reason, _) = probe_inventory(path)?;
    Ok((probe, reason))
}

// A full-range 4:2:0 stream can be reported as either yuv420p or yuvj420p.
pub(crate) fn probe_clip(
    path: &Path,
) -> Result<(FFprobeResult, Option<&'static str>, bool), FFprobeError> {
    let (probe, reason, inventory) = probe_inventory(path)?;
    let full = inventory["streams"].as_array().is_some_and(|streams| {
        streams
            .iter()
            .any(|s| s["index"] == probe.stream_index && s["color_range"] == "pc")
    });
    Ok((probe, reason, full))
}

/// Only the encoding route needs a full preflight. Ordinary probes stay bounded.
pub(crate) fn probe_for_encode(
    path: &Path,
) -> anyhow::Result<(FFprobeResult, Option<&'static str>)> {
    let (probe, mut reason, inventory) = probe_inventory(path)?;
    if reason.is_none() {
        reason = timeline::source_retention(path, &inventory)?;
    }
    Ok((probe, reason))
}

fn probe_inventory(
    path: &Path,
) -> Result<(FFprobeResult, Option<&'static str>, serde_json::Value), FFprobeError> {
    validate_probe_target(path)?;
    let json = run_ffprobe_json(path)?;
    let ProbeFormatInfo {
        format_name,
        size,
        bit_rate,
        duration: format_duration,
        tags,
    } = parse_probe_format(
        json.get("format").ok_or_else(|| {
            FFprobeError::ParseError("ffprobe JSON missing 'format' object".to_string())
        })?,
        path,
    )?;
    let streams = json
        .get("streams")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| FFprobeError::ParseError("No streams found".to_string()))?;
    let (stream_index, video_stream) = select_video_stream(streams, Some(path))?;
    let duration = resolve_probe_duration(format_duration, video_stream, &format_name, path)?;
    let video = parse_video_stream_fields(video_stream, &format_name, duration, path)?;
    let hdr = extract_hdr_side_data(&json);
    let audio = extract_audio_stream_fields(streams);
    let subtitles = extract_subtitle_stream_fields(streams);
    let (frame_types, pts_deltas, pkt_sizes) = video_sample(&json, video_stream);

    let mut result = FFprobeResult {
        format_name,
        duration,
        size,
        bit_rate,
        video_codec: video.video_codec,
        video_codec_long: video.video_codec_long,
        width: video.width,
        height: video.height,
        frame_rate: video.frame_rate,
        avg_frame_rate: video.avg_frame_rate,
        frame_count: video.frame_count,
        pix_fmt: video.pix_fmt,
        color_space: video.color_space,
        color_transfer: video.color_transfer,
        color_primaries: video.color_primaries,
        bit_depth: video.bit_depth,
        bit_depth_inferred_from_pix_fmt: video.bit_depth_inferred_from_pix_fmt,
        audio,
        profile: video.profile,
        level: video.level,
        max_b_frames: video.max_b_frames,
        encoder_settings: video.encoder_settings,
        video_bit_rate: video.video_bit_rate,
        refs: video.refs,
        hdr,
        subtitles,
        is_variable_frame_rate: video.is_variable_frame_rate,
        stream_index,
        tags,
        loop_count: json
            .get("format")
            .and_then(|format| extract_loop_count(path, format)),
        frame_types,
        pts_deltas,
        pkt_sizes,
        mv_magnitudes: Vec::new(),
    };

    let confirmed_display = non_square(video_stream) && movie::display_matches(path, video_stream)?;
    let mut reason = presentation_reason_with_display(&json, confirmed_display).or_else(|| {
        let hdr = &result.hdr;
        if let Some(reason) = video_precision_retention(
            &result.pix_fmt,
            result.bit_depth,
            result.is_hdr(),
            video_stream["color_range"].as_str(),
        ) {
            return Some(reason);
        }
        (hdr.is_dolby_vision()
            && crate::hdr::dv_x265_profile_string(
                hdr.dv_profile(),
                hdr.dv_bl_signal_compatibility_id(),
            )
            .is_none())
        .then_some("Incomplete Dolby Vision configuration or conversion would require a downgrade. Original retained")
    });
    if reason.is_none()
        && !confirmed_display
        && result
            .format_name
            .split(',')
            .any(|fmt| matches!(fmt, "mov" | "mp4" | "3gp" | "mj2"))
    {
        let lc = timeline::extended_lc_divisor(&json);
        let (issue, scale, chunk) = movie::presentation(path, lc)?;
        reason = issue;
        if result.audio.codec.as_deref() == Some("aac") {
            result.audio.movie_timescale = scale;
            result.audio.lc_without_edits = lc.is_some() && chunk.is_some() && scale.is_some();
            if timeline::he_preroll_track(&json).is_some() {
                if chunk != Some(2) || scale.is_none() {
                    reason.get_or_insert(HE_PRIMING);
                } else {
                    result.audio.he_preroll = true;
                }
            }
        }
    } else if reason.is_none() && timeline::he_preroll_track(&json).is_some() {
        reason = Some(
            "Combined non-square display and HE-AAC priming require original playback. Original retained",
        );
    }
    // Independent re-verification (including an older delivery receipt)
    // must prove layer visibility with the decoder selected *now*.
    if reason.is_none()
        && stream_codec_is(video_stream, super::codecs::is_vvc)
        && (sampled_video_count(&json, video_stream) == 0 || !vvc_layers_available(path)?)
    {
        reason = Some("VVC layer inventory is unverified. Original retained");
    }
    Ok((result, reason, json))
}

// Only simple dual/multi AAC and timecode are eligible for auxiliary-stream
// remuxing. Stream order, language and role are independent of the coded bytes.
fn track_layout(inventory: &serde_json::Value) -> Vec<serde_json::Value> {
    inventory["streams"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|stream| matches!(stream["codec_type"].as_str(), Some("audio" | "data")))
        .map(|stream| {
            let tags = &stream["tags"];
            serde_json::json!([
                stream["codec_type"],
                stream["codec_name"],
                stream["profile"],
                stream["channels"],
                stream["channel_layout"],
                stream["sample_rate"],
                stream["disposition"],
                tags["language"].as_str().unwrap_or("und"),
                tags["title"],
                tags["timecode"],
                (stream["codec_type"] == "data")
                    .then(|| (&stream["time_base"], &stream["avg_frame_rate"])),
                stream["start_time"],
                stream["duration"]
            ])
        })
        .collect()
}

fn track_hashes(path: &Path, count: usize, aac_playback: bool) -> anyhow::Result<String> {
    let tool = crate::common_utils::resolve_tool_path("ffmpeg")
        .ok_or_else(|| anyhow::anyhow!("FFmpeg required to verify audio and timecode"))?;
    let mut command = Command::new(tool);
    command
        .args(["-nostdin", "-v", "error", "-xerror", "-i"])
        .arg(path);
    if aac_playback {
        // Hash the original AAC packets and the decoded samples independently.
        command.args([
            "-map",
            "0:a:0",
            "-map",
            "0:a:0",
            "-c",
            "copy",
            "-c:a:1",
            "pcm_f32le",
        ]);
    } else {
        command.args(["-map", "0:a?", "-map", "0:d?", "-c", "copy"]);
    }
    command.args(["-f", "streamhash", "-hash", "sha256", "-"]);
    let output = crate::process_runner::run_command_with_liveness_timeout(
        &mut command,
        Duration::from_secs(120),
        crate::process_runner::video_process_hard_timeout(),
        "verify auxiliary stream hashes",
    )?;
    anyhow::ensure!(
        output.status.success() && output.stderr.is_empty(),
        "Incomplete audio or timecode extraction. Original retained"
    );
    let report = String::from_utf8(output.stdout)?;
    // FFmpeg emits either index,type,SHA256=... or index,byte_count,....
    let rows = report
        .lines()
        .filter(|s| !s.starts_with('#') && !s.is_empty());
    anyhow::ensure!(
        rows.clone().count() == count
            && rows.enumerate().all(|(i, line)| {
                let mut parts = line.split(',').map(str::trim);
                let (Some(id), Some(kind), Some(digest)) =
                    (parts.next(), parts.next(), parts.next())
                else {
                    return false;
                };
                let digest = digest.strip_prefix("SHA256=").unwrap_or(digest);
                id.parse::<usize>() == Ok(i)
                    && (matches!(kind, "a" | "d") || kind.parse::<u64>().is_ok_and(|n| n > 0))
                    && digest.len() == 64
                    && digest.bytes().all(|b| b.is_ascii_hexdigit())
                    && digest != "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
                    && parts.next().is_none()
            }),
        "Incomplete audio or timecode verification. Original retained"
    );
    // The AAC packet checker compares each timestamp in decoded sample units.
    // streamhash also prints a mux clock header that changes for implicit SBR.
    if aac_playback {
        Ok(report
            .lines()
            .filter(|line| !line.starts_with("#tb 0:"))
            .collect::<Vec<_>>()
            .join("\n"))
    } else {
        Ok(report)
    }
}

// An unspecified source field can acquire a default during muxing. Explicit
// declarations, including 8-bit SDR wide gamut and full range, must survive.
fn verify_declared_video_color(
    source: &serde_json::Value,
    output: &serde_json::Value,
) -> anyhow::Result<()> {
    fn picture(json: &serde_json::Value) -> anyhow::Result<&serde_json::Value> {
        json["streams"]
            .as_array()
            .and_then(|streams| streams.iter().find(|s| s["codec_type"] == "video"))
            .ok_or_else(|| {
                anyhow::anyhow!("Missing video track for color verification. Original retained")
            })
    }
    let before = picture(source)?;
    let after = picture(output)?;
    anyhow::ensure!(
        before["width"] == after["width"] && before["height"] == after["height"],
        "Video dimensions changed. Original retained"
    );
    anyhow::ensure!(
        before["tags"]["timecode"] == after["tags"]["timecode"],
        "Video timecode declaration changed. Original retained"
    );
    for (key, label) in [
        ("color_primaries", "primaries"),
        ("color_transfer", "transfer function"),
        ("color_space", "matrix"),
        ("color_range", "range"),
        ("chroma_location", "sample location"),
    ] {
        if let Some(value) = before[key].as_str()
            && !matches!(value, "" | "unknown" | "unspecified")
        {
            anyhow::ensure!(
                after[key].as_str() == Some(value),
                "Video color {label} changed or missing. Original retained"
            );
        }
    }
    Ok(())
}

pub(crate) fn movie_presentation_reason(
    path: &Path,
    inventory: &serde_json::Value,
) -> anyhow::Result<Option<&'static str>> {
    let video = inventory["streams"]
        .as_array()
        .and_then(|streams| streams.iter().find(|s| s["codec_type"] == "video"))
        .ok_or_else(|| anyhow::anyhow!("Missing video stream for timeline verification"))?;
    let confirmed = non_square(video) && movie::display_matches(path, video)?;
    Ok(presentation_reason_with_display(inventory, confirmed))
}

// Audio counts include all channels. A muxer may split a decoded block
// differently, so its row count need not match the original block count.
#[derive(Debug)]
pub(crate) struct SampleCounts {
    pub(crate) pictures: u64,
    pub(crate) continuous_video: bool,
    pub(crate) audio: Vec<u64>,
}

pub(crate) fn movie_sample_counts(
    path: &Path,
    inventory: &serde_json::Value,
) -> anyhow::Result<SampleCounts> {
    if let Some(reason) = movie_presentation_reason(path, inventory)? {
        anyhow::bail!("{reason}");
    }
    timeline::movie_sample_counts(path, inventory)
}

// The sample-preserving AV1 path already captured both stream inventories.
// Use them directly and forbid any dynamic HDR downgrade on that route.
pub(crate) fn verify_movie_timeline(
    source: &Path,
    candidate: &Path,
    original: &serde_json::Value,
    delivered: &serde_json::Value,
) -> anyhow::Result<SampleCounts> {
    for (path, inventory) in [(source, original), (candidate, delivered)] {
        if let Some(reason) = movie_presentation_reason(path, inventory)? {
            anyhow::bail!("{reason}");
        }
    }
    timeline::verify(source, candidate, original, delivered, false)
}

// Share fresh probes between the stream and HDR checks. In particular the
// detector's optional silence classification cannot prove a track was absent.
pub(crate) fn verified_video_pair(
    source: &Path,
    candidate: &Path,
    static_fallback: bool,
) -> anyhow::Result<(FFprobeResult, FFprobeResult)> {
    let (src_inventory, dst_inventory) = std::thread::scope(|scope| {
        let other = scope.spawn(|| probe_inventory(candidate));
        (probe_inventory(source), other.join())
    });
    let (before, reason, original) = src_inventory?;
    if let Some(reason) = reason {
        anyhow::bail!("{reason}");
    }
    let (after, reason, delivered) =
        dst_inventory.map_err(|_| anyhow::anyhow!("Output stream probe failed"))??;
    if let Some(reason) = reason {
        return Err(crate::UnifiedError::analysis_error(format!(
            "Invalid output presentation or track structure: {reason}"
        ))
        .into());
    }
    verify_declared_video_color(&original, &delivered)
        .map_err(|error| crate::UnifiedError::analysis_error(error.to_string()))?;
    let src = track_layout(&original);
    let dst = track_layout(&delivered);
    anyhow::ensure!(
        src.len() == dst.len()
            && before.audio.channels == after.audio.channels
            && before.audio.sample_rate == after.audio.sample_rate,
        "Output rejected because audio tracks, channel count, sample rate or timecode track count changed. Original retained"
    );
    if src.len() > 1 || src.first().is_some_and(|track| track[0] == "data") {
        anyhow::ensure!(
            src == dst && track_groups(&original).len() == track_groups(&delivered).len(),
            "Audio or timecode track mapping, order, language, role or duration changed. Original retained"
        );
        anyhow::ensure!(
            track_hashes(source, src.len(), false)? == track_hashes(candidate, dst.len(), false)?,
            "Audio or timecode content changed. Original retained"
        );
    }
    timeline::verify(source, candidate, &original, &delivered, static_fallback)?;
    Ok((before, after))
}

/// Attempt to extract loop count from format tags (e.g. NETSCAPE2.0 or
/// `LoopCount`)
fn extract_loop_count(path: &Path, format: &serde_json::Value) -> Option<u16> {
    if let Some(tags) = format["tags"].as_object()
        && let Some(val) = crate::media_conversion_gate::probe_ffprobe_format_loop_count_tag(tags)
        && let Some(s) = val.as_str()
    {
        return match s.parse::<u16>() {
            Ok(loop_count) => Some(loop_count),
            Err(err) => {
                crate::media_conversion_gate::probe_layer_audit(
                    "ffprobe_loop_count_tag_parse_failed",
                    path,
                    format!("invalid LoopCount/NETSCAPE2.0 tag value {s:?}: {err}"),
                );
                None
            }
        };
    }
    None
}

// Older probes may supply only decimal timestamps.
fn frame_pts_seconds(frame: &serde_json::Value) -> Option<f64> {
    for key in [
        "pkt_pts_time",
        "best_effort_timestamp_time",
        "pkt_dts_time",
        "pts_time",
    ] {
        let Some(raw) = frame.get(key) else {
            continue;
        };
        let parsed = crate::media_conversion_gate::probe_ffprobe_json_value_as_f64(raw);
        if let Some(pts) = parsed.filter(|v| v.is_finite()) {
            return Some(pts);
        }
    }
    None
}

// Only the selected picture track shares this clock. Subtract integer ticks
// before converting to seconds, even for very large presentation timestamps.
fn video_sample(
    json: &serde_json::Value,
    video: &serde_json::Value,
) -> (Vec<char>, Vec<f64>, Vec<u64>) {
    let tick = video["time_base"]
        .as_str()
        .and_then(|v| parse_frame_rate(v).ok())
        .filter(|v| *v > 0.0);
    let mut types = Vec::new();
    let mut deltas = Vec::new();
    let mut sizes = Vec::new();
    let mut previous: Option<&serde_json::Value> = None;
    if let Some(frames) = json["frames"].as_array() {
        for frame in frames
            .iter()
            .filter(|f| f["stream_index"] == video["index"])
        {
            if let Some(kind) = frame["pict_type"].as_str().and_then(|s| s.chars().next()) {
                types.push(kind);
            }
            if let Some(last) = previous.replace(frame) {
                let delta = match (last["pts"].as_i64(), frame["pts"].as_i64(), tick) {
                    (Some(a), Some(b), Some(scale)) => b
                        .checked_sub(a)
                        .map(|d| crate::numeric_cast::i64_to_f64(d) * scale),
                    _ => frame_pts_seconds(last)
                        .zip(frame_pts_seconds(frame))
                        .map(|(a, b)| b - a),
                };
                if let Some(d) = delta.filter(|d| d.is_finite() && *d > 0.0) {
                    deltas.push(d);
                }
            }
            if let Some(size_str) = frame["pkt_size"].as_str() {
                match size_str.parse::<u64>() {
                    Ok(size) => sizes.push(size),
                    Err(err) => {
                        crate::media_conversion_gate::probe_image_format_batch_audit(
                            "ffprobe_pkt_size_parse_failed",
                            format!("failed to parse ffprobe pkt_size {size_str:?}: {err}"),
                        );
                    }
                }
            }
        }
    }
    (types, deltas, sizes)
}

pub(crate) fn dolby_vision_tag(tag: Option<&str>) -> bool {
    tag.is_some_and(|tag| {
        ["dvhe", "dvh1", "dvav", "dva1", "dav1"]
            .iter()
            .any(|known| tag.eq_ignore_ascii_case(known))
    })
}

pub(crate) fn dolby_vision_side_data(label: &str) -> bool {
    label.contains("dolby vision") || label.contains("dovi")
}

pub(crate) fn hdr10plus_side_data(label: &str) -> bool {
    label.contains("hdr10+") || label.contains("2094-40") || label.contains("2094:40")
}

// The current encoder paths can carry at most 10-bit 4:2:0. Check the
// decoded layout independently of the container's declared sample size.
fn video_precision_retention(
    fmt: &str,
    depth: Option<u8>,
    hdr: bool,
    range: Option<&str>,
) -> Option<&'static str> {
    if crate::ffprobe_json::pix_fmt_indicates_float(Some(fmt)) {
        return Some(
            "Floating-point video cannot map losslessly to integer encoding. Original retained",
        );
    }
    let layout = detect_bit_depth(fmt);
    let bits = layout.max(depth);
    if bits.is_some_and(|n| n > 10) {
        return Some(
            "Video exceeds 10 bits per channel and encoding would reduce precision. Original retained",
        );
    }
    if (hdr || bits.is_some_and(|n| n > 8))
        && (!matches!(fmt, "yuv420p10le" | "yuv420p10be")
            || depth != Some(10)
            || matches!(range, Some("pc" | "full" | "jpeg")))
    {
        return Some(COLOR_PRECISION);
    }
    None
}

fn has_multiple_views(value: &serde_json::Value) -> bool {
    value.as_array().is_some_and(|views| views.len() > 1)
        || value.as_str().is_some_and(|views| {
            views
                .split(|c: char| c == ',' || c.is_ascii_whitespace())
                .filter(|s| !s.is_empty())
                .nth(1)
                .is_some()
        })
}

fn non_square(video: &serde_json::Value) -> bool {
    !matches!(
        video["sample_aspect_ratio"].as_str(),
        None | Some("1:1" | "0:1" | "N/A")
    )
}

// The normal encoder produces one progressive 4:2:0 view. No filename,
// title or nominal frame rate is sufficient evidence for these exclusions.
pub(crate) const EXPERIMENTAL_VIDEO: &str = "AV2 source lacks verified independent decoding, color and timeline evidence. Original retained";

const VVC_LAYERS: &str =
    "Multilayer VVC cannot be reduced to a single output layer. Original retained";

fn stream_codec_is(video: &serde_json::Value, matches: fn(&str) -> bool) -> bool {
    ["codec_name", "codec_tag_string"]
        .iter()
        .filter_map(|key| video[key].as_str())
        .any(matches)
}

fn reports_vvc_layers(help: &str) -> bool {
    // FFmpeg 5fda96aae7 added these decoder options with the frame tag.
    // An unknown decoder can print a message and exit successfully.
    ["-target_ols", "-output_layer"].into_iter().all(|option| {
        help.lines()
            .any(|line| line.split_whitespace().next() == Some(option))
    })
}

fn vvc_layers_available(path: &Path) -> Result<bool, FFprobeError> {
    let result = run_ffprobe_command(
        Command::new(probe_executable()?).args(["-hide_banner", "-h", "decoder=vvc"]),
        path,
        "VVC layer support",
    )?;
    Ok(result.status.success() && reports_vvc_layers(&result.stdout))
}

fn protected_video_layout(
    video: &serde_json::Value,
    confirmed_display: bool,
) -> Option<&'static str> {
    if stream_codec_is(video, super::codecs::is_av2) {
        return Some(EXPERIMENTAL_VIDEO);
    }
    if let Some(fmt) = video["pix_fmt"].as_str() {
        if fmt.strip_prefix("yuv").is_some_and(|suffix| {
            let layout = suffix.strip_prefix('j').unwrap_or(suffix);
            ["410", "411", "422", "440", "444"]
                .iter()
                .any(|prefix| layout.starts_with(prefix))
        }) || matches!(
            fmt,
            "uyvy422" | "yuyv422" | "yvyu422" | "nv16" | "nv24" | "nv42"
        ) {
            return Some(
                "Video is not 4:2:0 and conversion would alter color detail. Original retained",
            );
        }
        if fmt.starts_with("rgb")
            || fmt.starts_with("bgr")
            || fmt.starts_with("gbr")
            || matches!(fmt, "0rgb" | "0bgr" | "xyz12le" | "xyz12be")
        {
            return Some("Equivalent RGB or XYZ sampling cannot be guaranteed. Original retained");
        }
    }
    if matches!(
        video["field_order"].as_str(),
        Some("tt" | "bb" | "tb" | "bt")
    ) {
        return Some("Interlaced video or field ordering metadata. Original retained");
    }
    if non_square(video) && !confirmed_display {
        return Some(PIXEL_ASPECT);
    }
    if matches!(
        video["color_transfer"].as_str(),
        Some("log100" | "log316" | "linear")
    ) || matches!(
        video["codec_name"].as_str(),
        Some("rawvideo" | "v210" | "cfhd" | "r210" | "bayer")
    ) || matches!(video["codec_tag_string"].as_str(), Some("aprn" | "aprh"))
    {
        return Some("Video contains log, linear or professional raw samples. Original retained");
    }
    if video["closed_captions"] == 1 || video["film_grain"] == 1 {
        return Some(
            "Video contains closed captions or film grain synthesis data. Original retained",
        );
    }
    None
}

fn spatial_audio_metadata(label: &str) -> bool {
    label.contains("iamf")
        || label.contains("atmos")
        || label.contains("dts:x")
        || label.contains("joint object coding")
        || label.contains("ambisonic")
        || label.contains("audio service type")
        || label.contains("audio object")
}

fn protected_audio(stream: &serde_json::Value) -> Option<&'static str> {
    let codec = stream["codec_name"].as_str().unwrap_or("");
    let profile = stream["profile"]
        .as_str()
        .unwrap_or("")
        .to_ascii_lowercase();
    let layout = stream["channel_layout"]
        .as_str()
        .unwrap_or("")
        .to_ascii_lowercase();
    if matches!(
        codec,
        "truehd" | "eac3" | "dts" | "apac" | "iamf" | "mpegh_3d_audio" | "ac4"
    ) || matches!(
        stream["codec_tag_string"].as_str(),
        Some(
            "apac"
                | "iamf"
                | "mha1"
                | "mhm1"
                | "mha2"
                | "mhm2"
                | "ac-4"
                | "ec-3"
                | "dtsx"
                | "dtsh"
                | "dtsl"
                | "mlpa"
        )
    ) || profile.contains("atmos")
        || profile.contains("dts:x")
        || profile.contains("joc")
        || profile.contains("iamf")
        || layout.contains("ambisonic")
        || stream["channels"].as_u64().is_some_and(|n| n > 2)
        || stream["side_data_list"].as_array().is_some_and(|entries| {
            entries.iter().any(|item| {
                let label = item["side_data_type"]
                    .as_str()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                spatial_audio_metadata(&label)
            })
        })
    {
        return Some("Multichannel, spatial or special audio track. Original retained");
    }
    // Decoder sample_fmt=fltp on ordinary AAC does not imply floating-point source PCM.
    if codec.starts_with("dsd_")
        || codec.starts_with("pcm_f")
        || ["bits_per_raw_sample", "bits_per_sample"]
            .iter()
            .any(|key| {
                stream[key]
                    .as_u64()
                    .or_else(|| parse_u64_string_field(&stream[key]))
                    .is_some_and(|bits| bits > 16)
            })
        || stream["sample_rate"]
            .as_u64()
            .or_else(|| parse_u64_string_field(&stream["sample_rate"]))
            .is_some_and(|hz| hz > 48000)
    {
        return Some("High precision or high sample rate audio. Original retained");
    }
    None
}

fn track_groups(json: &serde_json::Value) -> &[serde_json::Value] {
    json["stream_groups"].as_array().map_or(&[], Vec::as_slice)
}

// Some ffprobe versions expose the ordinary QuickTime video-to-tmcd link
// as a group. Accept only that exact pair, matched to the main inventory.
fn simple_timecode_reference(group: &serde_json::Value, streams: &[serde_json::Value]) -> bool {
    if group["type"] != "Track Reference"
        || group["nb_streams"] != 2
        || group["stream_groups"]
            .as_array()
            .is_some_and(|nested| !nested.is_empty())
        || group["components"]
            .as_array()
            .is_some_and(|parts| !parts.is_empty())
    {
        return false;
    }
    let Some([picture, clock]) = group["streams"].as_array().map(Vec::as_slice) else {
        return false;
    };
    let mut data = streams.iter().filter(|s| s["codec_type"] == "data");
    let (Some(video), Some(tmcd), None) = (
        streams.iter().find(|s| s["codec_type"] == "video"),
        data.next(),
        data.next(),
    ) else {
        return false;
    };
    video["index"].is_u64()
        && tmcd["index"].is_u64()
        && video["index"] != tmcd["index"]
        && picture["index"] == video["index"]
        && clock["index"] == tmcd["index"]
        && tmcd["codec_tag_string"] == "tmcd"
        && video["tags"]["timecode"] == tmcd["tags"]["timecode"]
}

fn protected_tracks(
    json: &serde_json::Value,
    streams: &[serde_json::Value],
) -> Option<&'static str> {
    match track_groups(json) {
        [] => {}
        [group] if simple_timecode_reference(group, streams) => {}
        _ => {
            return Some(
                "Linked track groups cannot be preserved by ordinary transcoding. Original retained",
            );
        }
    }
    if json["chapters"].as_array().is_some_and(|c| !c.is_empty()) {
        return Some("Video contains chapters or playback ranges. Original retained");
    }
    let mut audio = 0;
    let mut aac_only = true;
    for stream in streams {
        if stream["start_pts"].as_i64().is_some_and(|start| start != 0) {
            return Some(match stream["codec_type"].as_str() {
                Some("audio") => AUDIO_OFFSET,
                Some("video") => VIDEO_OFFSET,
                _ => "Nonzero track offset prevents A/V sync verification. Original retained",
            });
        }
        match stream["codec_type"].as_str() {
            Some("video") if stream["disposition"]["attached_pic"] == 1 => {
                return Some("Video includes separate cover artwork. Original retained");
            }
            Some("video") => {}
            Some("audio") => {
                if let Some(reason) = protected_audio(stream) {
                    return Some(reason);
                }
                audio += 1;
                aac_only &= stream["codec_name"] == "aac";
            }
            Some("data")
                if stream["codec_tag_string"] == "tmcd"
                    && stream["tags"]["timecode"]
                        .as_str()
                        .is_some_and(|s| !s.is_empty()) => {}
            Some("subtitle") => {
                return Some(
                    "Subtitle content, styling or timing cannot be verified. Original retained",
                );
            }
            Some("attachment") => {
                return Some(
                    "Video contains fonts or other embedded attachments. Original retained",
                );
            }
            _ => {
                return Some(
                    "Video contains timed metadata or auxiliary tracks. Original retained",
                );
            }
        }
    }
    if audio > 1 && !aac_only {
        return Some(
            "Multiple audio tracks cannot be verified with one encoding policy. Original retained",
        );
    }
    None
}

fn unsupported_side_data(label: &str, enhancement: bool) -> Option<&'static str> {
    if label.contains("icc profile") || label.contains("icc_profile") {
        return Some(
            "Embedded video ICC profile requires profile-preserving delivery. Original retained",
        );
    }
    if label.contains("a53 closed captions")
        || label.contains("film grain")
        || label.contains("lcevc")
    {
        return Some(
            "Frame contains captions, film grain or an enhancement layer. Original retained",
        );
    }
    if label.contains("spherical")
        || label.contains("stereo 3d")
        || label.contains("multiview")
        || label.contains("multi-view")
        || label.contains("viewing environment")
        || label.contains("ambient viewing")
    {
        return Some(
            "Video contains panorama, stereo or viewing environment data. Original retained",
        );
    }
    if label.contains("hdr vivid")
        || ((label.contains("hdr dynamic") || label.contains("2094"))
            && !hdr10plus_side_data(label))
    {
        return Some("Video contains unsupported dynamic HDR metadata. Original retained");
    }
    if enhancement {
        return Some("Dolby Vision enhancement layer cannot be fully converted. Original retained");
    }
    if label.contains("display matrix")
        || label.contains("frame packing")
        || label.contains("unregistered region")
        || label.contains("pan scan")
        || label.contains("smpte 12")
    {
        return Some(
            "Video has display transforms, frame layouts or frame timecode. Original retained",
        );
    }
    None
}

pub(crate) fn presentation_reason(json: &serde_json::Value) -> Option<&'static str> {
    presentation_reason_with_display(json, false)
}

fn sampled_video_count(json: &serde_json::Value, video: &serde_json::Value) -> usize {
    json["frames"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|f| f["stream_index"] == video["index"])
        .count()
}

fn presentation_reason_with_display(
    json: &serde_json::Value,
    confirmed_display: bool,
) -> Option<&'static str> {
    let streams = json["streams"].as_array()?;
    if has_motion_identifier(json) {
        return Some(LIVE_PAIR);
    }
    if let Some(reason) = protected_tracks(json, streams) {
        return Some(reason);
    }
    let mut videos = streams.iter().filter(|s| s["codec_type"] == "video");
    let video = videos.next()?;
    if let Some(reason) = protected_video_layout(video, confirmed_display) {
        return Some(reason);
    }
    if video["pix_fmt"] == "unknown" {
        return Some("Decoded pixel depth unconfirmed. Original retained");
    }
    if videos.next().is_some()
        || video["nb_layers"]
            .as_u64()
            .or_else(|| parse_u64_string_field(&video["nb_layers"]))
            .is_some_and(|n| n > 1)
        || has_multiple_views(&video["view_ids_available"])
        || has_multiple_views(&video["view_pos_available"])
        || video["profile"].as_str().is_some_and(|p| {
            matches!(
                p.to_ascii_lowercase().as_str(),
                "multiview main" | "multiview high" | "stereo high"
            )
        })
    {
        return Some(
            "Multiple video tracks or layers cannot map to a single stream. Original retained",
        );
    }
    if video["tags"].as_object().is_some_and(|tags| {
        tags.iter().any(|(key, value)| {
            key.eq_ignore_ascii_case("alpha_mode") && (value == "1" || value == 1)
        })
    }) || crate::ffprobe_json::pix_fmt_has_alpha(video["pix_fmt"].as_str())
    {
        return Some(
            "Ordinary video transcoding cannot preserve declared transparency. Original retained",
        );
    }
    for tags in [&video["tags"], &json["format"]["tags"]] {
        if let Some(fields) = tags.as_object() {
            for (key, value) in fields {
                let tag = key.to_ascii_lowercase();
                // A binary Photos signature can appear as an empty string in FFprobe.
                if tag.strip_prefix("com.apple.photos.").is_some_and(|name| {
                    matches!(
                        name.replace(['.', '-', '_'], "").as_str(),
                        "originatingsignature" | "renderoriginatingsignature"
                    )
                }) {
                    return Some(
                        "Apple Photos origin signature cannot be verified after conversion. Original retained",
                    );
                }
                if value.as_str().is_none_or(|s| s.trim().is_empty()) {
                    continue;
                }
                match tag.as_str() {
                    tag if tag.starts_with("com.apple.quicktime.cinematic")
                        || tag.starts_with("com.apple.quicktime.portrait")
                        || tag.starts_with("com.apple.quicktime.disparity")
                        || tag.starts_with("com.apple.quicktime.depth")
                        || tag.starts_with("com.apple.quicktime.spatial")
                        || tag.starts_with("com.apple.quicktime.camera-calibration") =>
                    {
                        return Some(
                            "Video contains cinematic, depth or spatial capture data. Original retained",
                        );
                    }
                    "com.apple.quicktime.log-transfer-function" => {
                        return Some("Video contains camera log grading data. Original retained");
                    }
                    _ => {}
                }
            }
        }
        if tags.as_object().is_some_and(|tags| {
            tags.iter().any(|(key, value)| {
                let value = value
                    .as_str()
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase();
                match key.to_ascii_lowercase().as_str() {
                    "stereo_mode" | "stereomode" => {
                        !matches!(value.as_str(), "" | "mono" | "2d" | "0")
                    }
                    "spherical" | "gspherical:spherical" => matches!(value.as_str(), "true" | "1"),
                    "projectiontype" | "projection_type" | "gspherical:projectiontype" => {
                        matches!(value.as_str(), "equirectangular" | "cubemap" | "mesh")
                    }
                    _ => false,
                }
            })
        }) {
            return Some(
                "Panoramic or stereo projection and view mapping cannot be guaranteed. Original retained",
            );
        }
    }
    // Flushing a packet-limited decode can emit future reference frames
    // without intervening B frames. The full verifier checks all of them.
    let is_vvc = stream_codec_is(video, super::codecs::is_vvc);
    let mut remaining = sampled_video_count(json, video);
    let complete = parse_u64_string_field(&video["nb_frames"])
        == Some(crate::numeric_cast::usize_to_u64(remaining));
    let reorder = video["has_b_frames"].as_u64().unwrap_or_default();
    let mut previous_pts: Option<i64> = None;
    let mut previous_end: Option<i64> = None;
    let mut first_frame: Option<&serde_json::Value> = None;
    let mut shortest = i64::MAX;
    let mut longest = 0;
    for item in std::iter::once(video).chain(json["frames"].as_array().into_iter().flatten()) {
        if item["stream_index"]
            .as_u64()
            .zip(video["index"].as_u64())
            .is_some_and(|(a, b)| a != b)
        {
            continue;
        }
        // PTS is measured in integer ticks. A fixed rate can alternate
        // between adjacent tick counts as a result of rational rounding.
        if !std::ptr::eq(item, video) {
            // The decoder emits this only for a multilayer VPS. The default
            // output layer set may expose nothing except layer zero.
            if is_vvc && item["tags"].get("vvc_layer_id").is_some() {
                return Some(VVC_LAYERS);
            }
            remaining = remaining.saturating_sub(1);
            let first = *first_frame.get_or_insert(item);
            if ["width", "height", "sample_aspect_ratio", "pix_fmt"]
                .iter()
                .any(|key| item[*key] != first[*key])
            {
                return Some(FRAME_LAYOUT);
            }
            // JSON omits unknown declarations. Losing a known tag mid-stream also matters.
            if timeline::COLOR_FIELDS
                .iter()
                .any(|key| item[*key] != first[*key])
            {
                return Some(FRAME_COLOR);
            }
        }
        let sampled_pts = item["pts"]
            .as_i64()
            .filter(|_| complete || crate::numeric_cast::usize_to_u64(remaining) >= reorder);
        if let Some(pts) = sampled_pts {
            // Mirror Track::observe even when the stream header reports zero.
            if previous_pts.is_none() && pts != 0 {
                return Some(VIDEO_OFFSET);
            }
            if previous_end.is_some_and(|end| pts.abs_diff(end) > 1) {
                return Some(INVALID_STEPS);
            }
            let duration = item["duration"].as_i64();
            if complete && let Some(ticks) = duration {
                if ticks <= 0 {
                    return Some(INVALID_STEPS);
                }
                // Include the tail even when every adjacent PTS delta agrees.
                shortest = shortest.min(ticks);
                longest = longest.max(ticks);
            }
            previous_end = duration.and_then(|d| pts.checked_add(d));
        }
        if let Some(pts) = sampled_pts
            && let Some(previous) = previous_pts.replace(pts)
        {
            let delta = pts.saturating_sub(previous);
            shortest = shortest.min(delta);
            longest = longest.max(delta);
            if delta <= 0
                || (longest - shortest > 1
                    && !timeline::comparable_movie_steps(json, video, shortest, longest))
            {
                return Some(INVALID_STEPS);
            }
            // Uneven playback requires a complete clock in timeline::compare.
            if complete
                && remaining == 0
                && longest - shortest > 1
                && let (Some(duration), Some(end)) =
                    (item["duration"].as_i64(), video["duration_ts"].as_i64())
                && pts.checked_add(duration) != Some(end)
            {
                return Some(TRACK_END);
            }
        }
        if item["interlaced_frame"] == 1 || item["repeat_pict"].as_i64().is_some_and(|n| n > 0) {
            return Some("Video frame contains interlaced or repeated fields. Original retained");
        }
        for key in [
            "pix_fmt",
            "color_transfer",
            "color_range",
            "color_primaries",
            "color_space",
            "chroma_location",
        ] {
            if let Some(frame) = item[key].as_str()
                && frame != "unknown"
                && video[key].as_str() != Some(frame)
            {
                return Some(match key {
                    "color_range" | "color_space"
                        if video["codec_name"] == "vp8" && video[key].is_null() =>
                    {
                        vp8_frame_evidence(json).err().unwrap_or(VP8_UNPROVEN)
                    }
                    "color_transfer" => FRAME_TRANSFER,
                    "color_range" => FRAME_RANGE,
                    "color_primaries" => FRAME_PRIMARIES,
                    "color_space" => FRAME_MATRIX,
                    "chroma_location" => FRAME_CHROMA,
                    _ => FRAME_SAMPLING,
                });
            }
        }
        for sd in item["side_data_list"].as_array().into_iter().flatten() {
            let Some(name) = sd["side_data_type"].as_str() else {
                continue;
            };
            let label = name.to_ascii_lowercase();
            if let Some(reason) = unsupported_side_data(
                &label,
                sd["el_present_flag"] == 1 || sd["el_present_flag"] == true,
            ) {
                return Some(reason);
            }
        }
    }
    timeline::sampled_audio_retention(json)
}

/// Recursively scan all `side_data` arrays in a ffprobe JSON value to detect:
/// - Dolby Vision RPU (`side_data_type` contains "Dolby Vision")
/// - HDR10+ dynamic metadata (SMPTE ST 2094-40)
/// - Mastering display colour volume (HDR10 static metadata)
/// - Content light level (`MaxCLL` / `MaxFALL`)
///
/// Returns parsed HDR side data including DV profile information.
pub(crate) fn extract_hdr_side_data(json: &serde_json::Value) -> FFprobeHdrInfo {
    let mut result = FFprobeHdrInfo::default();

    // Collect all side_data arrays from streams and frames
    let mut side_data_entries: Vec<&serde_json::Value> = Vec::new();

    // Accept either a full ffprobe document or a single stream/frame object.
    if let Some(sda) = json["side_data_list"].as_array() {
        side_data_entries.extend(sda.iter());
    }

    // Some demuxers expose only the sample entry, without a DOVI side-data record.
    let mut dv_tag = dolby_vision_tag(json["codec_tag_string"].as_str());
    if let Some(streams) = json["streams"].as_array() {
        for stream in streams {
            dv_tag |= dolby_vision_tag(stream["codec_tag_string"].as_str());
            if let Some(sda) = stream["side_data_list"].as_array() {
                side_data_entries.extend(sda.iter());
            }
        }
    }

    if dv_tag {
        result.dolby_vision.get_or_insert_default();
    }
    // Frame side data also carries RPU signals on ordinary hvc1 streams.
    if let Some(frames) = json["frames"].as_array() {
        for frame in frames {
            if let Some(sda) = frame["side_data_list"].as_array() {
                side_data_entries.extend(sda.iter());
            }
        }
    }

    // All side data arrays from streams and frames are scanned.
    // If not found, they remain false (Default).

    for sd in &side_data_entries {
        let sd_type =
            crate::media_conversion_gate::probe_side_data_type_label(sd["side_data_type"].as_str());

        if dolby_vision_side_data(&sd_type) {
            let dolby_vision = result.dolby_vision.get_or_insert_default();

            // Parse DOVI configuration record fields.
            // DV profile is u8 (0–9); values >255 are malformed side-data — warn and skip.
            if let Some(profile) = sd["dv_profile"].as_u64() {
                match u8::try_from(profile) {
                    Ok(v) => dolby_vision.profile = Some(v),
                    Err(_) => {
                        crate::media_conversion_gate::probe_hdr_metadata_u8_or_skip(
                            profile,
                            "ffprobe_dv_profile_out_of_range",
                            format!("DV profile {profile} out of u8 range; ignoring"),
                        );
                    }
                }
            }
            if let Some(compat_id) = sd["dv_bl_signal_compatibility_id"].as_u64() {
                match u8::try_from(compat_id) {
                    Ok(v) => dolby_vision.bl_signal_compatibility_id = Some(v),
                    Err(_) => {
                        crate::media_conversion_gate::probe_hdr_metadata_u8_or_skip(
                            compat_id,
                            "ffprobe_dv_compat_id_out_of_range",
                            format!(
                                "DV bl_signal_compatibility_id {compat_id} out of u8 range; \
                                 ignoring"
                            ),
                        );
                    }
                }
            }
        }

        if hdr10plus_side_data(&sd_type) {
            result.hdr10_plus = true;
        }

        // Mastering display: parse colour primaries + luminance into ffmpeg format
        if sd_type.contains("mastering display")
            && let Some(md_str) = build_mastering_display_string(sd)
        {
            result.mastering_display = Some(md_str);
        }

        // Content light level
        if sd_type.contains("content light level")
            && let Some(cll_str) = build_max_cll_string(sd)
        {
            result.max_cll = Some(cll_str);
        }
    }

    result
}

/// Build the ffmpeg `-master_display` string from a `mastering_display`
/// `side_data` object. Format: "G(gx,gy)B(bx,by)R(rx,ry)WP(wx,wy)L(lmax,lmin)"
fn build_mastering_display_string(sd: &serde_json::Value) -> Option<String> {
    let gx =
        crate::media_conversion_gate::probe_ffprobe_hdr_side_data_chromaticity_u64(sd, "green_x")?;
    let gy =
        crate::media_conversion_gate::probe_ffprobe_hdr_side_data_chromaticity_u64(sd, "green_y")?;
    let bx =
        crate::media_conversion_gate::probe_ffprobe_hdr_side_data_chromaticity_u64(sd, "blue_x")?;
    let by_ =
        crate::media_conversion_gate::probe_ffprobe_hdr_side_data_chromaticity_u64(sd, "blue_y")?;
    let rx =
        crate::media_conversion_gate::probe_ffprobe_hdr_side_data_chromaticity_u64(sd, "red_x")?;
    let ry =
        crate::media_conversion_gate::probe_ffprobe_hdr_side_data_chromaticity_u64(sd, "red_y")?;
    let wx = crate::media_conversion_gate::probe_ffprobe_hdr_side_data_chromaticity_u64(
        sd,
        "white_point_x",
    )?;
    let wy = crate::media_conversion_gate::probe_ffprobe_hdr_side_data_chromaticity_u64(
        sd,
        "white_point_y",
    )?;
    let lmax = crate::media_conversion_gate::probe_ffprobe_hdr_side_data_luminance_u64(
        sd,
        "max_luminance",
    )?;
    let lmin = crate::media_conversion_gate::probe_ffprobe_hdr_side_data_luminance_u64(
        sd,
        "min_luminance",
    )?;

    Some(format!(
        "G({gx},{gy})B({bx},{by_})R({rx},{ry})WP({wx},{wy})L({lmax},{lmin})"
    ))
}

/// Build the ffmpeg `-cll` string: "MaxCLL,MaxFALL"
fn build_max_cll_string(sd: &serde_json::Value) -> Option<String> {
    let max_content = crate::media_conversion_gate::probe_ffprobe_cll_max_content_u64(sd)?;
    let max_average = crate::media_conversion_gate::probe_ffprobe_cll_max_average_u64(sd)?;
    Some(format!("{max_content},{max_average}"))
}

#[must_use]
pub fn get_duration(path: &Path) -> Option<f64> {
    let mut command = crate::ffmpeg_builder::FfprobeBuilder::new();
    command
        .input(path)
        .loglevel("error")
        .show_entries("format=duration")
        .print_format("default=noprint_wrappers=1:nokey=1");
    let mut process = command.build();
    let output = match run_ffprobe_command(&mut process, path, "duration") {
        Ok(output) => output,
        Err(err) => {
            crate::media_conversion_gate::probe_ffprobe_path_audit(
                "ffprobe_duration_query_failed",
                path,
                err.to_string(),
            );
            return None;
        }
    };

    if !output.status.success() {
        crate::media_conversion_gate::probe_ffprobe_path_audit(
            "ffprobe_duration_query_failed",
            path,
            format!(
                "{} | stderr={}",
                crate::infra::static_logs::messages::MSG_PROBE_DURATION_FAIL
                    .replace("{}", &path.display().to_string()),
                output.stderr.trim()
            ),
        );
        return None;
    }

    let trimmed = output.stdout.trim();
    if trimmed == "N/A" || trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<f64>() {
        Ok(duration) => Some(duration),
        Err(err) => {
            crate::media_conversion_gate::probe_ffprobe_path_audit(
                "ffprobe_duration_parse_failed",
                path,
                format!("failed to parse ffprobe duration output ({trimmed}): {err}"),
            );
            None
        }
    }
}

#[must_use]
pub fn get_frame_count(path: &Path) -> Option<u64> {
    let mut command = crate::ffmpeg_builder::FfprobeBuilder::new();
    command
        .input(path)
        .loglevel("error")
        .count_frames()
        .select_stream(crate::ffmpeg_builder::StreamType::Video, 0)
        .show_entries("stream=nb_read_frames")
        .print_format("default=noprint_wrappers=1:nokey=1");
    let mut process = command.build();
    let output = match run_ffprobe_command(&mut process, path, "frame_count") {
        Ok(output) => output,
        Err(err) => {
            crate::media_conversion_gate::probe_ffprobe_path_audit(
                "ffprobe_frame_count_query_failed",
                path,
                err.to_string(),
            );
            return None;
        }
    };

    if !output.status.success() {
        crate::media_conversion_gate::probe_ffprobe_path_audit(
            "ffprobe_frame_count_query_failed",
            path,
            format!(
                "ffprobe frame-count query failed (stderr: {})",
                output.stderr.trim()
            ),
        );
        return None;
    }

    // Multi-stream ISOBMFF (AVIF/HEIC cover + image) can emit one count per stream
    // line ("1\n1").
    let mut parsed: Vec<u64> = Vec::new();
    // Track whether any non-empty, non-N/A content appeared.
    let mut has_unexpected_content = false;
    for line in output.stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed == "N/A" {
            continue;
        }
        has_unexpected_content = true;
        match trimmed.parse::<u64>() {
            Ok(value) => parsed.push(value),
            Err(err) => {
                crate::media_conversion_gate::probe_ffprobe_path_audit(
                    "ffprobe_frame_count_line_parse_failed",
                    path,
                    format!("failed to parse ffprobe frame-count line {trimmed:?}: {err}"),
                );
            }
        }
    }
    if let Some(frame_count) = parsed.into_iter().max() {
        Some(frame_count)
    } else if has_unexpected_content {
        // Non-N/A content appeared but nothing parsed to a u64 — line-level
        // audit already fired above for each offending token. Log this fallback
        // path explicitly so it is never silent.
        tracing::debug!(
            target: "mfb.ffprobe",
            path = %path.display(),
            "ffprobe_frame_count_parse_failed: all non-N/A lines failed u64 parse; returning None"
        );
        None
    } else {
        // All non-empty lines were "N/A": ffprobe found the file but reports no
        // countable frames for the selected video stream. This is the expected
        // outcome for still images (JXL, AVIF, etc.) that carry no video
        // stream. Not an error — log explicitly at debug so the path is
        // visible, then return None.
        let trimmed = output.stdout.trim();
        if trimmed.is_empty() {
            // Truly empty stdout is unexpected even for still images — keep the
            // probe audit so it surfaces in strict-delivery logs.
            crate::media_conversion_gate::probe_ffprobe_path_audit(
                "ffprobe_frame_count_empty_output",
                path,
                "ffprobe frame-count returned empty stdout",
            );
        } else {
            // Pure N/A output — known still-image case. Explicit debug log;
            // never a probe_ffprobe_path_audit (which escalates to RARE ERROR).
            tracing::debug!(
                target: "mfb.ffprobe",
                path = %path.display(),
                "ffprobe_frame_count_no_video_stream: stdout={trimmed:?}; \
                 still image with no video stream — returning None"
            );
        }
        None
    }
}

/// Parse frame rate string (e.g. "30/1" or "29.97").
///
/// # Errors
/// Returns `FFprobeError` if parsing fails.
pub fn parse_frame_rate(s: &str) -> Result<f64, FFprobeError> {
    if s.contains('/') {
        let parts: Vec<&str> = s.split('/').collect();
        if parts.len() == 2 {
            let num = parts
                .first()
                .ok_or_else(|| FFprobeError::ParseError("Missing numerator".to_string()))?
                .parse::<f64>()
                .map_err(|e| FFprobeError::ParseError(format!("Invalid numerator: {e}")))?;
            let den = parts
                .get(1)
                .ok_or_else(|| FFprobeError::ParseError("Missing denominator".to_string()))?
                .parse::<f64>()
                .map_err(|e| FFprobeError::ParseError(format!("Invalid denominator: {e}")))?;

            if !num.is_finite() || !den.is_finite() {
                return Err(FFprobeError::ParseError(format!(
                    "Frame rate operands must be finite: '{s}'"
                )));
            }
            if crate::numeric_cast::is_effectively_zero(
                den,
                crate::numeric_cast::FloatContext::FfmpegMeasurement,
            ) {
                return Err(FFprobeError::ParseError(
                    "Frame rate denominator cannot be zero".to_string(),
                ));
            }

            let rate = num / den;
            if rate.is_finite() && rate >= 0.0_f64 {
                return Ok(rate);
            }
        }
    }
    match s.parse::<f64>() {
        Ok(v) if v.is_finite() && v > 0.0 => Ok(v),
        _ => Err(FFprobeError::ParseError(format!(
            "Could not parse frame rate: '{s}'"
        ))),
    }
}

#[must_use]
pub fn detect_bit_depth(pix_fmt: &str) -> Option<u8> {
    if pix_fmt.is_empty() {
        return None;
    }
    let pix_fmt = pix_fmt.to_lowercase();
    if pix_fmt == "unknown" {
        return None;
    }
    // FFmpeg names mix per-channel depths and packed pixel sizes. Keep
    // subsampling digits (nv12, yuv420p) out of depth inference.
    let base = pix_fmt
        .strip_suffix("le")
        .or_else(|| pix_fmt.strip_suffix("be"))
        .unwrap_or(&pix_fmt);
    match base {
        "rgb96" | "rgba128" => return Some(32),
        "rgba64" | "bgra64" | "argb64" | "abgr64" | "rgb48" | "bgr48" | "ayuv64" | "p016"
        | "p216" | "p416" | "y216" | "xv48" => return Some(16),
        "p012" | "p212" | "p412" | "y212" | "xyz12" | "xv36" => return Some(12),
        "p010" | "p210" | "p410" | "y210" | "nv20" | "x2rgb10" | "x2bgr10" | "xv30" | "v30x" => {
            return Some(10);
        }
        _ => {}
    }
    let prefix = base.trim_end_matches(|c: char| c.is_ascii_digit());
    if (prefix.ends_with('p') || prefix.ends_with('f') || matches!(prefix, "gray" | "ya"))
        && let Ok(depth @ (64 | 32 | 16 | 14 | 12 | 10 | 9)) = base[prefix.len()..].parse::<u8>()
    {
        return Some(depth);
    }

    if matches!(
        pix_fmt.as_str(),
        "nv12"
            | "nv21"
            | "yuv420p"
            | "yuv422p"
            | "yuv444p"
            | "yuv440p"
            | "yuv411p"
            | "yuv410p"
            | "yuva420p"
            | "yuva422p"
            | "yuva444p"
            | "gbrp"
            | "gbrap"
            | "gray"
            | "gray8"
            | "pal8"
            | "rgb24"
            | "bgr24"
            | "rgb0"
            | "bgr0"
            | "0rgb"
            | "0bgr"
            | "rgba"
            | "bgra"
            | "argb"
            | "abgr"
    ) {
        return Some(8);
    }

    None
}

#[cfg(test)]
mod cover_stream_tests {
    use super::isobmff_cover_stream_ambiguous_from_counts;

    #[test]
    fn isobmff_cover_stream_ambiguous_detects_mixed_frame_streams() {
        assert!(isobmff_cover_stream_ambiguous_from_counts(&[1, 24]));
        assert!(isobmff_cover_stream_ambiguous_from_counts(&[0, 10]));
        assert!(!isobmff_cover_stream_ambiguous_from_counts(&[1]));
        assert!(!isobmff_cover_stream_ambiguous_from_counts(&[12, 24]));
    }
}

#[cfg(test)]
mod single_frame_video_still_tests {
    use super::exact_single_frame_video_duration;
    use serde_json::json;

    #[test]
    fn img_admission_requires_one_decoded_frame_and_no_extra_streams() {
        let eligible = json!({
            "format": { "duration": "0.040" },
            "streams": [{
                "codec_type": "video",
                "width": 640,
                "height": 480,
                "nb_frames": "1",
                "nb_read_frames": "1"
            }],
            "chapters": [],
            "programs": []
        });
        assert_eq!(exact_single_frame_video_duration(&eligible), Ok(0.04));

        let mut with_audio = eligible.clone();
        with_audio["streams"]
            .as_array_mut()
            .expect("stream array")
            .push(json!({ "codec_type": "audio" }));
        assert!(
            exact_single_frame_video_duration(&with_audio)
                .expect_err("audio stream must stay in VID")
                .contains("exactly one video stream")
        );

        let mut two_frames = eligible.clone();
        two_frames["streams"][0]["nb_read_frames"] = json!("2");
        assert!(
            exact_single_frame_video_duration(&two_frames)
                .expect_err("two frames must stay in VID")
                .contains("exactly one frame")
        );

        let mut unknown_frames = eligible;
        unknown_frames["streams"][0]["nb_read_frames"] = json!("N/A");
        assert!(
            exact_single_frame_video_duration(&unknown_frames)
                .expect_err("unknown frame count must fail closed")
                .contains("refusing to guess")
        );

        let stream_duration_only = json!({
            "format": {},
            "streams": [{
                "codec_type": "video",
                "width": 640,
                "height": 480,
                "duration": "0.040",
                "nb_frames": "1",
                "nb_read_frames": "1"
            }],
            "chapters": [],
            "programs": []
        });
        assert_eq!(
            exact_single_frame_video_duration(&stream_duration_only),
            Ok(0.04)
        );

        for missing_dimension in ["width", "height"] {
            let mut incomplete = stream_duration_only.clone();
            incomplete["streams"][0]
                .as_object_mut()
                .expect("video stream object")
                .remove(missing_dimension);
            assert!(
                exact_single_frame_video_duration(&incomplete)
                    .expect_err("missing canvas dimension must fail closed")
                    .contains("refusing to guess")
            );
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn aac_config_sample_requires_one_matching_track_and_packet() {
        let hash = format!("SHA256:{}", "ab".repeat(32));
        let input = serde_json::json!({
            "streams": [{"index":1, "codec_name":"aac", "profile":"LC",
                         "sample_rate":"44100", "time_base":"1/44100",
                         "extradata_size":2, "extradata_hash":hash}],
            "packets": [{"stream_index":1, "pts":0, "dts":0, "duration":1024,
                         "flags":"K__", "size":"2", "data_hash":hash}]
        });
        assert!(super::is_aac_config_sample(&input));
        for (rate, time_base) in [("48000", "1/44100"), ("44100", "1/1000"), ("0", "1/0")] {
            let mut changed = input.clone();
            changed["streams"][0]["sample_rate"] = rate.into();
            changed["streams"][0]["time_base"] = time_base.into();
            assert!(!super::is_aac_config_sample(&changed));
        }
        for (field, bad) in [
            ("data_hash", format!("SHA256:{}", "cd".repeat(32)).into()),
            ("stream_index", 2.into()),
            ("pts", 1024.into()),
            ("dts", (-1024).into()),
            ("duration", 960.into()),
            ("flags", "KD_".into()),
            ("size", "3".into()),
        ] {
            let mut changed = input.clone();
            changed["packets"][0][field] = bad;
            assert!(!super::is_aac_config_sample(&changed));
        }
        let mut ambiguous = input.clone();
        ambiguous["streams"] = serde_json::json!([input["streams"][0], input["streams"][0]]);
        assert!(!super::is_aac_config_sample(&ambiguous));
        for bad in [serde_json::Value::Null, "SHA256:ab".into()] {
            let mut changed = input.clone();
            changed["streams"][0]["extradata_hash"] = bad.clone();
            changed["packets"][0]["data_hash"] = bad;
            assert!(!super::is_aac_config_sample(&changed));
        }
    }

    #[test]
    fn movie_probe_reasons_distinguish_track_and_container_without_matching_paths() {
        let path =
            std::path::Path::new("[aac @ 0x1] Input buffer exhausted before END element found.mp4");
        for (diagnosis, expected) in [
            (
                "[aac @ 0x1] decode error\n[aac @ 0x1] Input buffer exhausted before END element found",
                Some("movie_aac_packet"),
            ),
            (
                "[hevc @ 0x2] cu_qp_delta 117 is outside the valid range",
                Some("movie_hevc_qp"),
            ),
            ("[aac @ 0x1] no samples", Some("movie_audio_decode")),
            ("[hevc @ 0x2] no frames", Some("movie_video_decode")),
            (
                "[mov,mp4,m4a,3gp,3g2,mj2 @ 0x3] moov atom not found",
                Some("movie_container"),
            ),
            ("Permission denied", None),
        ] {
            let error = anyhow::Error::from(super::movie_probe_error(path, "inventory", diagnosis))
                .context("untrusted [hevc @ 0x2] cu_qp_delta outside the valid range");
            assert_eq!(super::movie_failure_code(&error), expected);
        }
    }

    #[test]
    fn quicktime_stream_inventory_distinguishes_cover_and_mixed_video() {
        let video = serde_json::json!({"codec_type":"video", "codec_name":"hevc", "width":32, "height":32, "disposition":{"attached_pic":0}});
        let cover = serde_json::json!({"codec_type":"video", "codec_name":"mjpeg", "disposition":{"attached_pic":1}});
        let other = serde_json::json!({"codec_type":"video", "codec_name":"h264", "disposition":{"attached_pic":0}});
        assert!(super::has_only_hevc_video(
            &[cover.clone(), video.clone()],
            false
        ));
        assert!(!super::has_only_hevc_video(
            std::slice::from_ref(&cover),
            true
        ));
        assert!(!super::has_only_hevc_video(&[video.clone(), other], false));
        let mut tagged = video.clone();
        tagged["codec_tag_string"] = "hvc1".into();
        assert!(!super::has_only_hevc_video(&[tagged.clone()], true));
        tagged["extradata_size"] = 128.into();
        assert!(super::has_only_hevc_video(&[tagged.clone(), cover], true));
        assert!(!super::has_only_hevc_video(&[tagged.clone(), video], true));
        let mut mixed = tagged.clone();
        mixed["codec_tag_string"] = "hev1".into();
        assert!(!super::has_only_hevc_video(&[tagged, mixed], true));
    }
    #[test]
    fn quicktime_hevc_admission_uses_content_and_reports_corruption() {
        use super::{is_hevc_quicktime_mov, validate_hevc_quicktime_mov};
        use std::process::Command;

        if !super::is_ffprobe_available()
            || Command::new("ffmpeg").arg("-version").output().is_err()
        {
            eprintln!("ffmpeg/ffprobe unavailable; synthetic media test skipped");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let make = |name: &str, codec: &str, format: &str| {
            let path = dir.path().join(name);
            let output = Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=size=32x32:rate=2",
                    "-t",
                    "1",
                    "-c:v",
                    codec,
                    "-threads",
                    "1",
                    "-f",
                    format,
                    "-y",
                ])
                .arg(&path)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            path
        };
        let mov = make("video.data", "libx265", "mov");
        assert!(is_hevc_quicktime_mov(&mov).unwrap());
        assert!(validate_hevc_quicktime_mov(&mov).unwrap());
        let mut padded = std::fs::read(&mov).unwrap();
        let stco = padded
            .windows(4)
            .position(|bytes| bytes == b"stco")
            .unwrap();
        let entries = u32::from_be_bytes(padded[stco + 8..stco + 12].try_into().unwrap()) as usize;
        for entry in padded[stco + 12..stco + 12 + entries * 4]
            .as_chunks_mut::<4>()
            .0
        {
            let offset = u32::from_be_bytes(*entry);
            entry.copy_from_slice(&(offset + 8).to_be_bytes());
        }
        let padded_mov = dir.path().join("padded.mov");
        let mut data = b"\0\0\0\x08wide".to_vec();
        data.extend_from_slice(&padded);
        std::fs::write(&padded_mov, data).unwrap();
        assert_eq!(
            crate::format_detect::detect_true_format(&padded_mov).unwrap(),
            crate::format_detect::FormatKind::Mov
        );
        assert!(validate_hevc_quicktime_mov(&padded_mov).unwrap());
        let single = dir.path().join("single.mov");
        let output = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&mov)
            .args(["-frames:v", "1", "-c:v", "libx265", "-threads", "1", "-y"])
            .arg(&single)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!validate_hevc_quicktime_mov(&single).unwrap());
        let empty = dir.path().join("empty.mov");
        std::fs::write(&empty, []).unwrap();
        assert!(!validate_hevc_quicktime_mov(&empty).unwrap());
        let h264 = make("h264.mov", "libx264", "mov");
        assert!(!is_hevc_quicktime_mov(&h264).unwrap());
        let mp4 = make("misnamed.mov", "libx265", "mp4");
        assert!(!is_hevc_quicktime_mov(&mp4).unwrap());
        for (container, format) in [
            ("mp4", crate::format_detect::FormatKind::Mp4),
            ("mov", crate::format_detect::FormatKind::Mov),
        ] {
            for tag in ["hvc1", "hev1"] {
                let file = dir.path().join("renamed.bin");
                assert!(
                    Command::new("ffmpeg")
                        .args(["-v", "error", "-i"])
                        .arg(&mov)
                        .args(["-c", "copy", "-tag:v", tag, "-f", container, "-y"])
                        .arg(&file)
                        .status()
                        .unwrap()
                        .success()
                );
                assert_eq!(
                    super::validate_hvc1_video(&file).unwrap(),
                    (tag == "hvc1").then_some(format)
                );
            }
        }
        let edited = dir.path().join("edited.mp4");
        assert!(
            Command::new("ffmpeg")
                .args([
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=96x64:r=10",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:sample_rate=48000",
                    "-c:a",
                    "aac",
                    "-t",
                    "2",
                    "-c:v",
                    "libx265",
                    "-threads",
                    "1",
                    "-tag:v",
                    "hvc1",
                    "-x265-params",
                    "pools=1:log-level=error:keyint=30"
                ])
                .arg(&edited)
                .status()
                .unwrap()
                .success()
        );
        assert!(super::validate_hvc1_video(&edited).unwrap().is_some());
        let packets = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_packets",
                "-show_entries",
                "packet=pos,size",
                "-of",
                "json",
            ])
            .arg(&edited)
            .output()
            .unwrap();
        assert!(packets.status.success());
        let json: serde_json::Value = serde_json::from_slice(&packets.stdout).unwrap();
        let audio = json["packets"].as_array().unwrap();
        let late = &audio[audio.len() * 3 / 4];
        let pos = late["pos"].as_str().unwrap().parse::<usize>().unwrap();
        let size = late["size"].as_str().unwrap().parse::<usize>().unwrap();
        let mut data = std::fs::read(&edited).unwrap();
        data[pos..pos + size].fill(0);
        let damaged = dir.path().join("late-audio.mp4");
        std::fs::write(&damaged, data).unwrap();
        assert!(super::hvc1_container(&damaged).unwrap().is_some());
        assert!(matches!(
            super::validate_hvc1_video(&damaged),
            Err(super::FFprobeError::AudioDecode(_))
        ));
        let trimmed = dir.path().join("trim.mp4");
        assert!(
            Command::new("ffmpeg")
                .args(["-v", "error", "-ss", "0.1", "-i"])
                .arg(&edited)
                .args(["-c", "copy"])
                .arg(&trimmed)
                .status()
                .unwrap()
                .success()
        );
        assert_eq!(
            super::video_edit_evidence(&trimmed, 20, 19, 0).unwrap(),
            Some(super::VideoEdit::Discarded)
        );
        assert_eq!(
            super::video_edit_evidence(&trimmed, 20, 18, 0).unwrap(),
            None
        );
        assert_eq!(
            super::video_edit_evidence(&edited, 20, 19, 0).unwrap(),
            None
        );
        assert_eq!(
            super::validate_hvc1_video(&trimmed).unwrap(),
            Some(crate::format_detect::FormatKind::Mp4)
        );
        let mixed = dir.path().join("mixed.mov");
        let multi = dir.path().join("multi.mov");
        let output = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&mov)
            .args(["-map", "0:v", "-map", "0:v", "-c", "copy", "-y"])
            .arg(&multi)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(validate_hevc_quicktime_mov(&multi).unwrap());
        let output = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&mov)
            .arg("-i")
            .arg(&h264)
            .args(["-map", "0:v", "-map", "1:v", "-c", "copy", "-y"])
            .arg(&mixed)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!is_hevc_quicktime_mov(&mixed).unwrap());
        let with_audio = dir.path().join("audio.mov");
        let output = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&mov)
            .args([
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=8000:cl=mono",
                "-t",
                "1",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-y",
            ])
            .arg(&with_audio)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(is_hevc_quicktime_mov(&with_audio).unwrap());
        let faststart = dir.path().join("faststart.mov");
        let output = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&mov)
            .args(["-c", "copy", "-movflags", "+faststart", "-y"])
            .arg(&faststart)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut bytes = std::fs::read(&faststart).unwrap();
        bytes.truncate(bytes.len() - 64);
        std::fs::write(&faststart, bytes).unwrap();
        assert!(validate_hevc_quicktime_mov(&faststart).is_err());
        let broken = dir.path().join("broken.mov");
        std::fs::write(&broken, b"\0\0\0\x14ftypqt  \0\0\0\0").unwrap();
        assert!(is_hevc_quicktime_mov(&broken).is_err());
    }
    use super::*;

    #[test]
    fn test_parse_frame_rate() {
        let cases: &[(&str, f64, f64)] = &[
            ("0/1", 0.0, f64::EPSILON),
            ("30/1", 30.0, 0.001),
            ("24/1", 24.0, 0.001),
            ("60/1", 60.0, 0.001),
            ("25/1", 25.0, 0.001),
            ("30000/1001", 30000.0 / 1001.0, 0.0001),
            ("24000/1001", 24000.0 / 1001.0, 0.0001),
            ("60000/1001", 60000.0 / 1001.0, 0.0001),
            ("24", 24.0, 0.001),
            ("29.97", 29.97, 0.01),
            ("59.94", 59.94, 0.01),
            ("120/1", 120.0, 0.001),
            ("240/1", 240.0, 0.001),
            ("144/1", 144.0, 0.001),
        ];

        for (input, expected, tolerance) in cases {
            let result = parse_frame_rate(input).unwrap_or_else(|e| panic!("error: {e:?}"));
            assert!(
                (result - expected).abs() < *tolerance,
                "parse_frame_rate({input:?}): expected {expected}, got {result}"
            );
        }
    }

    #[test]
    fn test_parse_frame_rate_edge_cases() {
        assert!(parse_frame_rate("30/0").is_err());
        assert!(parse_frame_rate("invalid").is_err());
        assert!(parse_frame_rate("").is_err());
        assert!(parse_frame_rate("30/1/extra").is_err());
        for invalid in ["inf", "30/inf", "inf/1", "1e308/0.1"] {
            assert!(parse_frame_rate(invalid).is_err(), "accepted {invalid:?}");
        }
    }

    #[test]
    fn probe_duration_from_frame_count_and_fps_derives_seconds() {
        let secs =
            probe_duration_from_frame_count_and_fps(Some(48), Some(24.0), None).expect("duration");
        assert!((secs - 2.0).abs() < f64::EPSILON);
        assert!(probe_duration_from_frame_count_and_fps(None, Some(24.0), None).is_none());
        assert!(probe_duration_from_frame_count_and_fps(Some(10), None, None).is_none());
    }

    #[test]
    fn duration_probe_scopes_apng_fallback_to_png() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing_heic = dir.path().join("missing.heic");
        let stream = serde_json::json!({});

        let duration = resolve_probe_duration(None, &stream, "heic", &missing_heic)
            .expect("HEIC without duration must not enter APNG parsing");

        assert_eq!(duration, None);

        let apng = dir.path().join("timed.png");
        std::fs::write(
            &apng,
            crate::image_detection::synthetic_two_frame_apng_for_test(),
        )
        .expect("write synthetic APNG");
        let duration = resolve_probe_duration(None, &stream, "apng", &apng)
            .expect("APNG must retain native timing fallback")
            .expect("synthetic APNG duration");
        assert!((duration - 0.03).abs() < f64::EPSILON);
    }

    #[test]
    fn test_detect_bit_depth() {
        let cases: &[(&str, Option<u8>)] = &[
            ("yuv420p", Some(8)),
            ("yuv422p", Some(8)),
            ("yuv444p", Some(8)),
            ("rgb24", Some(8)),
            ("bgr24", Some(8)),
            ("nv12", Some(8)),
            ("yuv420p10le", Some(10)),
            ("gbrp12le", Some(12)),
            ("yuv420p9le", Some(9)),
            ("gbrpf32le", Some(32)),
            ("rgba64be", Some(16)),
            ("rgba128le", Some(32)),
            ("rgb48le", Some(16)),
            ("gray32le", Some(32)),
            ("grayf64le", Some(64)),
            ("gbrapf16le", Some(16)),
            ("xyz12le", Some(12)),
            ("p012be", Some(12)),
            ("yuv420p16le", Some(16)),
            ("p010le", Some(10)),
            ("p410be", Some(10)),
            ("nv21", Some(8)),
            ("monow", None),
            ("unknown", None),
        ];

        for (input, expected) in cases {
            assert_eq!(
                detect_bit_depth(input),
                *expected,
                "detect_bit_depth({input:?})"
            );
        }
    }

    #[test]
    fn parse_video_stream_fields_prefers_explicit_stream_bit_depth() {
        let stream = serde_json::json!({
            "codec_name": "prores",
            "codec_long_name": "Apple ProRes",
            "r_frame_rate": "24/1",
            "avg_frame_rate": "24/1",
            "width": 1920,
            "height": 1080,
            "pix_fmt": "yuv420p",
            "bits_per_raw_sample": "12",
            "has_b_frames": 0
        });

        let fields = parse_video_stream_fields(
            &stream,
            "mov,mp4,m4a,3gp,3g2,mj2",
            Some(1.0),
            std::path::Path::new("test.mov"),
        )
        .expect("stream fields should parse");

        assert_eq!(fields.bit_depth, Some(12));
        assert!(!fields.bit_depth_inferred_from_pix_fmt);
    }

    #[test]
    fn parse_video_stream_fields_marks_pix_fmt_inferred_bit_depth() {
        let stream = serde_json::json!({
            "codec_name": "hevc",
            "codec_long_name": "H.265 / HEVC",
            "r_frame_rate": "24/1",
            "avg_frame_rate": "24/1",
            "width": 3840,
            "height": 2160,
            "pix_fmt": "yuv420p10le",
            "has_b_frames": 0
        });

        let fields = parse_video_stream_fields(
            &stream,
            "mov,mp4,m4a,3gp,3g2,mj2",
            Some(1.0),
            std::path::Path::new("test.hevc"),
        )
        .expect("stream fields should parse");

        assert_eq!(fields.bit_depth, Some(10));
        assert!(fields.bit_depth_inferred_from_pix_fmt);
    }

    #[test]
    fn ffprobe_result_tracks_confirmed_vs_effective_bit_depth() {
        let inferred = FFprobeResult {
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
            pix_fmt: "yuv420p10le".to_string(),
            color_space: Some("bt709".to_string()),
            color_transfer: None,
            color_primaries: Some("bt709".to_string()),
            bit_depth: Some(10),
            bit_depth_inferred_from_pix_fmt: true,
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
        };

        assert_eq!(inferred.effective_bit_depth(), Some(10));
        assert_eq!(inferred.confirmed_bit_depth(), None);
        assert!(inferred.should_preserve_high_bit_depth());
        assert!(!inferred.is_hdr());
    }

    #[test]
    fn ffprobe_result_treats_pq_transfer_as_hdr_for_preservation() {
        let hdr_probe = FFprobeResult {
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
            color_space: Some("bt2020nc".to_string()),
            color_transfer: Some(crate::constants::HDR_TRANSFER_PQ.to_string()),
            color_primaries: Some("bt2020".to_string()),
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
        };

        assert!(hdr_probe.is_hdr());
        assert!(hdr_probe.should_preserve_high_bit_depth());
    }

    #[test]
    fn ffprobe_result_color_assessment_reuses_shared_signal_and_float_logic() {
        let probe = FFprobeResult {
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
            pix_fmt: "gbrpf32le".to_string(),
            color_space: Some("bt2020nc".to_string()),
            color_transfer: Some(crate::constants::HDR_TRANSFER_HLG.to_string()),
            color_primaries: Some("bt2020".to_string()),
            bit_depth: Some(10),
            bit_depth_inferred_from_pix_fmt: false,
            audio: FFprobeAudioInfo::default(),
            profile: None,
            level: None,
            max_b_frames: Some(0),
            encoder_settings: None,
            video_bit_rate: None,
            refs: None,
            hdr: FFprobeHdrInfo {
                hdr10_plus: true,
                ..Default::default()
            },
            subtitles: FFprobeSubtitleInfo::default(),
            is_variable_frame_rate: false,
            stream_index: 0,
            tags: std::collections::HashMap::new(),
            loop_count: None,
            frame_types: Vec::new(),
            pts_deltas: Vec::new(),
            mv_magnitudes: Vec::new(),
            pkt_sizes: Vec::new(),
        };

        let assessment = probe.color_assessment();
        assert_eq!(
            assessment.hdr_signal(),
            Some(crate::ffprobe_json::HdrSignalKind::Hdr10Plus)
        );
        assert!(assessment.is_float());
        assert!(assessment.has_wide_gamut_signal());
    }

    #[test]
    fn test_extract_frame_types() {
        let json = serde_json::json!({
            "frames": [
                {"pict_type": "I"},
                {"pict_type": "P"},
                {"pict_type": "B"},
                {"pict_type": "I"}
            ]
        });
        let (types, _, _) = video_sample(&json, &serde_json::Value::Null);
        assert_eq!(types, vec!['I', 'P', 'B', 'I']);
    }

    #[test]
    fn test_extract_pts_deltas() {
        let json = serde_json::json!({
            "frames": [
                {"pkt_pts_time": "0.0"},
                {"pkt_pts_time": "0.04"},
                {"pkt_pts_time": "0.08"},
                {"pkt_pts_time": "0.12"}
            ]
        });
        let (_, deltas, _) = video_sample(&json, &serde_json::Value::Null);
        assert_eq!(deltas.len(), 3);
        for delta in &deltas {
            assert!((delta - 0.04).abs() < 0.001_f64);
        }
    }

    #[test]
    fn video_sample_uses_selected_stream_ticks_without_bridging_missing_pts() {
        use serde_json::json;
        let video = json!({"index":1,"time_base":"1/30000"});
        let start = 1_i64 << 60;
        let sample = json!({"frames":[
            {"stream_index":1,"pts":start,"pkt_size":"9","pict_type":"I"},
            {"stream_index":0,"pts":1024,"pkt_size":"123"},
            {"stream_index":1,"pts":start+1001,"pkt_size":"2","pict_type":"P"},
            {"stream_index":2,"pts":0,"pkt_size":"999","pict_type":"I"},
            {"stream_index":1,"pts":start+2002,"pkt_size":"3"},
            {"stream_index":1,"pts":start+3003,"pkt_size":"4"},
            {"stream_index":1},{"stream_index":1,"pts":start+5005},
            {"stream_index":1,"pts":start+4004}
        ]});
        let (types, deltas, sizes) = video_sample(&sample, &video);
        assert_eq!(types, ['I', 'P']);
        assert_eq!(sizes, [9, 2, 3, 4]);
        assert_eq!(deltas.len(), 3);
        assert!(deltas.iter().all(|d| (d - 1001.0 / 30000.0).abs() < 1e-12));
    }

    #[test]
    fn test_extract_pkt_sizes() {
        let json = serde_json::json!({
            "frames": [
                {"pkt_size": "1024"},
                {"pkt_size": "2048"},
                {"pkt_size": "512"}
            ]
        });
        let (_, _, sizes) = video_sample(&json, &serde_json::Value::Null);
        assert_eq!(sizes, vec![1024, 2048, 512]);
    }

    #[test]
    fn test_extract_loop_count() {
        let json_with_loop = serde_json::json!({
            "format": {
                "tags": {
                    "loop_count": "5"
                }
            }
        });
        let loop_count = extract_loop_count(
            std::path::Path::new("loop-count-fixture.mov"),
            json_with_loop
                .get("format")
                .expect("Required JSON field missing or malformed"),
        );
        assert_eq!(loop_count, Some(5));

        let json_no_loop = serde_json::json!({
            "format": {
                "tags": {}
            }
        });
        let loop_count = extract_loop_count(
            std::path::Path::new("loop-count-fixture.mov"),
            json_no_loop
                .get("format")
                .expect("test: format key must exist"),
        );
        assert_eq!(loop_count, None);
    }

    // ──────────────────────────────────────────────────────────────────────────
    // Tests guarding previously-panicking paths (image container probing)
    // These tests catch the class of bugs that required a full production run to
    // discover. Each test mirrors a real-world failure mode (WebP, AVIF, APNG).
    // ──────────────────────────────────────────────────────────────────────────

    /// `bit_rate` absent from format section (WebP, AVIF) must NOT panic.
    #[test]
    fn parse_probe_format_absent_bit_rate_returns_ok() {
        let format = serde_json::json!({
            "format_name": "webp_pipe",
            "size": "204800",
            "duration": "0.04",
            "tags": {}
            // bit_rate intentionally absent — mirrors WebP ffprobe output
        });
        let path = Path::new("/tmp/sample.webp");
        let result = parse_probe_format(&format, path);
        assert!(
            result.is_ok(),
            "parse_probe_format must not panic when bit_rate is absent: {result:?}"
        );
        let info = result.expect("parse_probe_format should succeed in test");
        assert!(
            info.bit_rate.is_none(),
            "bit_rate should be None when absent from format section"
        );
        assert!(info.duration.is_some_and(|d| (d - 0.04).abs() < 1e-9_f64));
    }

    /// `bit_rate` is null JSON (another form of absent) — must not panic.
    #[test]
    fn parse_probe_format_null_bit_rate_returns_none() {
        let format = serde_json::json!({
            "format_name": "avif",
            "size": "512000",
            "duration": "1.0",
            "bit_rate": null
        });
        let path = Path::new("/tmp/sample.avif");
        let result = parse_probe_format(&format, path);
        assert!(result.is_ok());
        assert!(
            result
                .expect("parse_probe_format should succeed in test")
                .bit_rate
                .is_none()
        );
    }

    /// Missing `duration` must return `Err`, not panic or use a bogus default.
    #[test]
    fn parse_probe_format_absent_duration_returns_none() {
        let format = serde_json::json!({
            "format_name": "webp_pipe",
            "size": "204800"
        });
        let path = Path::new("/tmp/sample.webp");
        let result = parse_probe_format(&format, path);
        assert!(result.is_ok());
        assert!(result.unwrap().duration.is_none());
    }

    /// Generic muxer name + still-image extension must not require
    /// format.duration.
    #[test]
    fn parse_probe_format_still_image_extension_without_duration_is_ok() {
        let format = serde_json::json!({
            "format_name": "mov",
            "size": "204800"
        });
        let path = Path::new("/tmp/photo.jxl");
        let result = parse_probe_format(&format, path);
        assert!(result.is_ok());
        assert!(result.unwrap().duration.is_none());
    }

    /// `has_valid_dimensions` must not panic when width/height are 0.
    #[test]
    fn select_video_stream_zero_dimensions_does_not_panic() {
        // A stream where width/height are 0 (animated WebP via webp_pipe)
        let streams = vec![serde_json::json!({
            "codec_type": "video",
            "codec_name": "webp",
            "width": 0,
            "height": 0,
            "r_frame_rate": "25/1",
            "avg_frame_rate": "25/1",
            "nb_frames": "1"
        })];
        let result = select_video_stream(&streams, None);
        assert!(
            result.is_ok(),
            "select_video_stream must not panic with 0x0 stream: {result:?}"
        );
    }

    /// `nb_frames` absent from stream — must not panic in
    /// `select_video_stream`.
    #[test]
    fn select_video_stream_absent_nb_frames_does_not_panic() {
        let streams = vec![serde_json::json!({
            "codec_type": "video",
            "codec_name": "h264",
            "width": 1920,
            "height": 1080,
            "r_frame_rate": "30/1",
            "avg_frame_rate": "30/1"
            // nb_frames absent — common for some containers
        })];
        let result = select_video_stream(&streams, None);
        assert!(
            result.is_ok(),
            "absent nb_frames must not panic: {result:?}"
        );
    }

    /// `has_b_frames` absent — `parse_video_stream_fields` must not panic.
    #[test]
    fn parse_video_stream_fields_absent_has_b_frames_does_not_panic() {
        // Test the lower-level parse_video_stream_fields directly.
        let stream = serde_json::json!({
            "codec_name": "webp",
            "codec_long_name": "WebP image",
            "r_frame_rate": "25/1",
            "avg_frame_rate": "25/1",
            "width": 640,
            "height": 480,
            "pix_fmt": "yuva420p",
            "color_space": "bt709",
            "color_transfer": "srgb",
            "bits_per_raw_sample": "8"
            // has_b_frames intentionally absent — mirrors WebP probe output
        });
        let file = tempfile::NamedTempFile::new().expect("temp webp");
        std::fs::write(file.path(), b"RIFF\x00\x00\x00\x00WEBPVP8 ")
            .expect("write static webp-like header");
        let result = parse_video_stream_fields(&stream, "webp_pipe", Some(0.04_f64), file.path());
        assert!(
            result.is_ok(),
            "absent has_b_frames must not cause panic or Err: {result:?}"
        );
        let fields = result.expect("parse_video_stream_fields should succeed in test");
        // has_b_frames absent → treated as 0
        assert!(
            fields.max_b_frames.is_none(),
            "absent has_b_frames should be None"
        );
    }

    /// DV profile > 255 must not panic — should warn and skip.
    #[test]
    fn dolby_vision_profile_overflow_does_not_panic() {
        // Test parse_probe_format separately from stream fields:
        // the DV side-data is parsed in the extract_side_data path.
        // We verify that a side_data_list with dv_profile=9999 does not panic
        // by exercising the stream extraction path with a synthetic JSON.
        let stream_json = serde_json::json!({
            "codec_name": "hevc",
            "codec_long_name": "HEVC (High Efficiency Video Coding)",
            "r_frame_rate": "24/1",
            "avg_frame_rate": "24/1",
            "width": 3840,
            "height": 2160,
            "pix_fmt": "yuv420p10le",
            "color_space": "bt2020nc",
            "color_transfer": "smpte2084",
            "bits_per_raw_sample": "10",
            "has_b_frames": 0,
            "side_data_list": [{
                "side_data_type": "DOVI configuration record",
                "dv_profile": 9999,
                "dv_bl_signal_compatibility_id": 0
            }]
        });

        // The DV extraction is called inside `extract_side_data_info`.
        // Call parse_video_stream_fields which exercises that path.
        let path = std::path::Path::new("test_dv.mkv");
        let result =
            parse_video_stream_fields(&stream_json, "matroska,webm", Some(3600.0_f64), path);
        // Must not panic regardless of DV profile value
        assert!(
            result.is_ok(),
            "out-of-range DV profile must not panic: {result:?}"
        );
    }

    #[test]
    fn extract_hdr_side_data_accepts_direct_stream_objects() {
        let stream_json = serde_json::json!({
            "side_data_list": [{
                "side_data_type": "HDR Dynamic Metadata SMPTE2094-40 (HDR10+)"
            }]
        });

        let hdr = extract_hdr_side_data(&stream_json);
        assert!(hdr.hdr10_plus);
        assert!(hdr.has_explicit_hdr_metadata());
    }

    /// CONTRACT: frame `side_data_list` must be present in ffprobe JSON (see
    /// `run_ffprobe_json`). Generic unregistered SEI alone is not treated
    /// as HDR10+.
    #[test]
    fn contract_ffprobe_frame_show_entries_includes_side_data_list() {
        assert!(
            crate::constants::FFPROBE_FRAME_SHOW_ENTRIES.contains("side_data_list"),
            "CONTRACT: FFPROBE_FRAME_SHOW_ENTRIES must include side_data_list for HDR10+"
        );
    }

    #[test]
    fn special_media_dolby_entry_frame_and_enhancement_layer_are_independent() {
        use serde_json::json;
        for tag in ["DVHE", "dvh1", "dvav", "dva1", "dav1"] {
            let data = json!({"streams":[{"codec_type":"video", "codec_tag_string":tag}]});
            assert!(extract_hdr_side_data(&data).is_dolby_vision());
        }
        let mut data = json!({"streams":[{"codec_type":"video","codec_tag_string":"hvc1"}]});
        assert!(!extract_hdr_side_data(&data).is_dolby_vision());
        data["frames"] =
            json!([{},{"side_data_list":[{"side_data_type":"Dolby Vision RPU Data"}]}]);
        assert!(extract_hdr_side_data(&data).is_dolby_vision());
        assert_eq!(extract_hdr_side_data(&data).dv_profile(), None);
        data["streams"][0]["side_data_list"] = json!([{"side_data_type":"DOVI configuration record","dv_profile":7,"el_present_flag":1}]);
        assert!(presentation_reason(&data).is_some());
    }

    #[test]
    fn experimental_video_tag_reaches_retention_without_a_decoder_name() -> anyhow::Result<()> {
        let parse = |tag: &str| {
            let stream = serde_json::json!({"codec_type":"video","codec_tag_string":tag,
                "width":192,"height":128,"r_frame_rate":"24/1"});
            parse_video_stream_fields(&stream, "mp4", None, Path::new("header.mp4"))
        };
        for tag in ["av02", "au02", "AV02"] {
            assert_eq!(parse(tag)?.video_codec, "av2");
        }
        for tag in ["av01", "hvc1", "vvc1", "av02extra", ""] {
            assert!(
                matches!(parse(tag), Err(FFprobeError::ParseError(s)) if s == "Missing video codec name")
            );
        }
        Ok(())
    }

    #[test]
    fn multilayer_vvc_requires_a_layer_aware_probe() {
        assert!(!reports_vvc_layers("Codec 'vvc' is not recognized"));
        assert!(!reports_vvc_layers("  -output_layer <int>"));
        assert!(reports_vvc_layers(
            "  -target_ols <int>\n  -output_layer <int>"
        ));
    }

    #[test]
    fn multilayer_vvc_may_only_reveal_the_selected_layer_zero() {
        use serde_json::json;
        let mut info = json!({
            "streams":[{"index":0,"codec_type":"video","codec_name":"vvc",
                "codec_tag_string":"vvc1","pix_fmt":"yuv420p10le"}],
            "frames":[{"stream_index":0,"pts":0,"duration":512}]
        });
        let reason =
            |data: &serde_json::Value| presentation_reason(data).is_some_and(|r| r.contains("VVC"));
        assert!(presentation_reason(&info).is_none());
        for id in [json!("0"), json!(0), json!("1")] {
            info["frames"][0]["tags"] = json!({"vvc_layer_id":id});
            assert!(reason(&info));
        }
        info["streams"][0]["codec_name"] = json!("unknown");
        assert!(reason(&info));
        info["frames"][0]["stream_index"] = json!(1);
        assert!(!reason(&info));
        info["frames"][0]["stream_index"] = json!(0);
        info["streams"][0]["codec_tag_string"] = json!("av01");
        assert!(!reason(&info));
    }

    #[test]
    fn experimental_video_uses_stream_fields_even_if_the_decoder_name_is_missing() {
        for key in ["codec_name", "codec_tag_string"] {
            for value in ["av2", "av02", "au02", "AV02"] {
                let mut stream = serde_json::json!({"codec_type":"video", "pix_fmt":"yuv420p"});
                stream[key] = value.into();
                assert_eq!(
                    protected_video_layout(&stream, false),
                    Some(EXPERIMENTAL_VIDEO)
                );
            }
        }
        let normal = serde_json::json!({"codec_name":"av1", "codec_tag_string":"av01",
            "pix_fmt":"yuv420p", "tags":{"title":"av02 vvc1"}});
        assert!(protected_video_layout(&normal, false).is_none());
        let vvc =
            serde_json::json!({"codec_name":"vvc", "codec_tag_string":"vvc1", "pix_fmt":"yuv420p"});
        assert!(protected_video_layout(&vvc, false).is_none());
    }

    #[test]
    fn special_media_high_precision_cannot_be_lowered_by_stream_or_plan() {
        for (fmt, depth) in [
            ("yuv420p12le", Some(8)),
            ("yuv444p16le", None),
            ("yuv420p", Some(12)),
            ("rgbaf16le", Some(16)),
            ("grayf64be", None),
            ("yuv422p10le", Some(10)),
            ("yuv420p10le", Some(8)),
        ] {
            assert!(
                video_precision_retention(fmt, depth, false, None).is_some(),
                "{fmt}"
            );
        }
        for hdr in [true, false] {
            assert!(video_precision_retention("yuv420p10le", Some(10), hdr, Some("pc")).is_some());
            assert_eq!(
                video_precision_retention("yuv420p10le", Some(10), hdr, Some("tv")),
                None
            );
        }
        assert_eq!(
            video_precision_retention("yuv420p", Some(8), false, None),
            None
        );
    }

    #[test]
    fn special_media_inventory_options_precede_filename_boundary() {
        for groups in [true, false] {
            let tool = std::path::Path::new("selected-ffprobe");
            let command =
                super::presentation_command(std::path::Path::new("test.mov"), groups, tool);
            assert_eq!(command.get_program(), tool);
            let args = command.get_args().collect::<Vec<_>>();
            let split = args
                .iter()
                .position(|s| *s == "--")
                .expect("filename boundary");
            assert_eq!(args.len(), split + 2);
            assert!(args[..split].iter().any(|s| *s == "-show_chapters"));
            assert_eq!(
                args[..split].iter().any(|s| *s == "-show_stream_groups"),
                groups
            );
        }
    }

    #[test]
    fn special_media_track_admission_uses_stream_roles_and_actual_source_precision() {
        use serde_json::json;
        let video = json!({"codec_type":"video","index":0, "pix_fmt":"yuv420p","field_order":"progressive","sample_aspect_ratio":"1:1"});
        let audio = json!({"codec_type":"audio","codec_name":"aac","sample_fmt":"fltp","sample_rate":"48000","channels":2});
        let mut data = json!({"streams":[video,audio,audio],"stream_groups":[],"chapters":[]});
        assert_eq!(presentation_reason(&data), None);
        assert_eq!(track_layout(&data).len(), 2);
        data["chapters"] = json!([{"start":0,"end":500}]);
        assert!(presentation_reason(&data).unwrap().contains("chapters"));
        data["chapters"] = json!([]);
        data["stream_groups"] = json!([{"type":"IAMF Audio Element"}]);
        assert!(presentation_reason(&data).unwrap().contains("track groups"));
        for item in [
            json!({"codec_type":"attachment"}),
            json!({"codec_type":"data","codec_tag_string":"gpmd"}),
            json!({"codec_type":"data","codec_tag_string":"tmcd"}),
            json!({"codec_type":"subtitle","codec_name":"ass"}),
            json!({"codec_type":"audio","codec_name":"truehd"}),
            json!({"codec_type":"audio","codec_name":"eac3","profile":"Dolby Digital Plus + Dolby Atmos"}),
            json!({"codec_type":"audio","codec_name":"pcm_f32le"}),
            json!({"codec_type":"audio","codec_name":"flac","bits_per_raw_sample":"24"}),
            json!({"codec_type":"audio","codec_name":"aac","channels":6}),
            json!({"codec_type":"audio","codec_name":"alac","sample_rate":"192000"}),
            json!({"codec_type":"audio","codec_name":"opus","channel_layout":"ambisonic 1"}),
            json!({"codec_type":"audio","codec_tag_string":"apac"}),
        ] {
            assert!(
                presentation_reason(&json!({"streams":[video,item]})).is_some(),
                "{item}"
            );
        }
        let mut timecode = json!({"streams":[video,{"codec_type":"data","codec_tag_string":"tmcd","tags":{"timecode":"01:00:00:01"}}]});
        assert_eq!(presentation_reason(&timecode), None);
        let expected = track_layout(&timecode);
        timecode["streams"][1]["tags"]["timecode"] = json!("01:00:00:02");
        assert_ne!(expected, track_layout(&timecode));
        timecode["streams"][0]["tags"] = timecode["streams"][1]["tags"].clone();
        timecode["streams"][1]["index"] = json!(1);
        timecode["stream_groups"] = json!([{"type":"Track Reference","nb_streams":2,
            "streams":[{"index":0},{"index":1}]}]);
        assert_eq!(presentation_reason(&timecode), None);
        timecode["stream_groups"][0]["streams"][1]["index"] = json!(2);
        assert!(
            presentation_reason(&timecode)
                .unwrap()
                .contains("track groups")
        );
        timecode["stream_groups"][0]["streams"][1]["index"] = json!(1);
        timecode["streams"][0]["tags"]["timecode"] = json!("01:00:00:03");
        assert!(
            presentation_reason(&timecode)
                .unwrap()
                .contains("track groups")
        );
    }

    #[test]
    fn special_media_sdr_color_requires_all_explicit_declarations() {
        use serde_json::json;
        let base =
            json!({"streams":[{"codec_type":"audio"},{"codec_type":"video","pix_fmt":"yuv420p"}]});
        for (field, value, changed) in [
            ("color_primaries", "smpte432", "bt709"),
            ("color_transfer", "iec61966-2-1", "bt709"),
            ("color_space", "bt709", "bt470bg"),
            ("color_range", "pc", "tv"),
            ("chroma_location", "left", "center"),
        ] {
            let mut source = base.clone();
            source["streams"][1][field] = json!(value);
            assert!(verify_declared_video_color(&source, &source).is_ok());
            assert!(verify_declared_video_color(&base, &source).is_ok());
            assert!(verify_declared_video_color(&source, &base).is_err());
            let mut altered = source.clone();
            altered["streams"][1][field] = json!(changed);
            assert!(verify_declared_video_color(&source, &altered).is_err());
        }
    }

    #[test]
    #[cfg(unix)]
    fn vp8_decoded_color_survives_movie_delivery() -> anyhow::Result<()> {
        use crate::common_utils::EnvGuard;
        if crate::common_utils::isolated_test_process() {
            return Ok(());
        }
        let Some(ffmpeg) = crate::common_utils::resolve_tool_path("ffmpeg") else {
            return Ok(());
        };
        let codecs = Command::new(&ffmpeg)
            .args(["-hide_banner", "-encoders"])
            .output()?;
        let encoders = String::from_utf8_lossy(&codecs.stdout);
        if !is_ffprobe_available() || !encoders.contains("libvpx ") || !encoders.contains("libx265")
        {
            return Ok(());
        }
        let tmp = tempfile::tempdir()?;
        let source = tmp.path().join("clip.webm");
        let candidate = tmp.path().join("clip.mov");
        assert!(
            Command::new(&ffmpeg)
                .args([
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=160x120:r=10:d=0.5",
                    "-c:v",
                    "libvpx",
                    "-threads",
                    "1",
                    "-auto-alt-ref",
                    "0"
                ])
                .arg(&source)
                .status()?
                .success()
        );
        let (probe, reason) = probe_presentation(&source)?;
        assert_eq!(reason, None);
        assert_eq!(probe.frame_count, Some(5));
        assert_eq!(probe.color_space.as_deref(), Some("bt470bg"));
        assert!(
            Command::new(ffmpeg)
                .args(["-v", "error", "-i"])
                .arg(&source)
                .args([
                    "-c:v",
                    "libx265",
                    "-x265-params",
                    "pools=none:frame-threads=1:log-level=error",
                    "-colorspace",
                    "bt470bg",
                    "-tag:v",
                    "hvc1"
                ])
                .arg(&candidate)
                .status()?
                .success()
        );
        align_staged_presentation(&source, &candidate)?;
        verified_video_pair(&source, &candidate, false)?;

        // Damage only the segment duration. The independent track tag still ends at 500 ms.
        let short = tmp.path().join("short.webm");
        let mut bytes = std::fs::read(&source)?;
        let element = [0x44, 0x89, 0x88];
        let offset = bytes
            .windows(11)
            .position(|w| w[..3] == element && w[3..] == 500_f64.to_be_bytes())
            .ok_or_else(|| anyhow::anyhow!("Missing WebM duration element"))?;
        bytes[offset + 3..offset + 11].copy_from_slice(&400_f64.to_be_bytes());
        std::fs::write(&short, &bytes)?;
        let _regular = EnvGuard::set("PEMIA_REGULAR_VID_ONLY", "0");
        let _strict = EnvGuard::set("PEMIA_ADVANCED_ALLOW_LOSSY", "0");
        assert!(probe_presentation(&short)?.1.is_some());
        let _lossy = EnvGuard::set("PEMIA_ADVANCED_ALLOW_LOSSY", "1");
        for block in [
            "PEMIA_ADVANCED_DELETE_SOURCE",
            "PEMIA_VERIFY_IN_PLACE_REMOVAL",
            "PEMIA_REGULAR_VID_ONLY",
        ] {
            let _guard = EnvGuard::set(block, "1");
            assert!(probe_presentation(&short)?.1.is_some());
        }
        let (recovered, reason) = probe_presentation(&short)?;
        assert_eq!(reason, None);
        assert_eq!(
            (recovered.frame_count, recovered.duration),
            (Some(5), Some(0.5))
        );
        crate::image::special_media::verify_delivery(&short, &candidate, false)?;
        assert_eq!(std::fs::read(&short)?, bytes);
        let tag = b"00:00:00.500000000";
        let index = bytes
            .windows(tag.len())
            .position(|w| w == tag)
            .ok_or_else(|| anyhow::anyhow!("Missing track duration tag"))?;
        bytes[index + 9] = b'4';
        let conflict = tmp.path().join("conflict.webm");
        std::fs::write(&conflict, bytes)?;
        assert!(probe_presentation(&conflict)?.1.is_some());
        assert!(
            crate::image::special_media::verify_delivery(&conflict, &candidate, false).is_err()
        );
        Ok(())
    }

    #[test]
    fn vp8_needs_the_entire_track_and_unanimous_color() {
        use serde_json::json;
        let mut file = json!({
            "format":{"format_name":"matroska,webm","duration":"0.200000"},
            "streams":[{"index":0,"codec_type":"video","codec_name":"vp8","width":48,"height":32,
                        "time_base":"1/1000","start_pts":0,"pix_fmt":"yuv420p","nb_read_packets":"2"}],
            "frames":[]
        });
        let sample = |pts| json!({"stream_index":0,"pts":pts,"duration":100,"pix_fmt":"yuv420p","color_range":"tv","color_space":"bt470bg"});
        file["frames"] = json!([sample(0), sample(100)]);
        for (width, duration, reason) in [
            (
                47,
                "0.100000",
                "ends one frame early and dimensions are odd",
            ),
            (48, "0.100000", "ends one frame early. Missing"),
            (47, "0.200000", "dimensions are odd and the color"),
            (48, "0.199000", "cannot confirm the decoded frame end"),
        ] {
            let mut bad = file.clone();
            bad["streams"][0]["width"] = width.into();
            bad["format"]["duration"] = duration.into();
            let before = bad.clone();
            complete_vp8_inventory(&mut bad);
            assert_eq!(bad, before);
            assert!(
                presentation_reason(&bad).is_some_and(|s| s.contains(reason)),
                "{reason}"
            );
        }
        for (pointer, value) in [
            ("/frames/1/color_space", json!("bt709")),
            ("/frames/1/color_range", json!("pc")),
            ("/frames/1/pts", json!(101)),
            ("/streams/0/nb_read_packets", json!("3")),
            ("/format/duration", json!("0.100000")),
        ] {
            let mut bad = file.clone();
            *bad.pointer_mut(pointer).unwrap() = value;
            complete_vp8_inventory(&mut bad);
            assert!(bad["streams"][0]["nb_frames"].is_null(), "{pointer}");
        }
        for patch in [
            json!({"color_space":"bt709"}),
            json!({"tags":{"ALPHA_MODE":"1"}}),
        ] {
            let mut bad = file.clone();
            bad["streams"][0]
                .as_object_mut()
                .unwrap()
                .extend(patch.as_object().unwrap().clone());
            complete_vp8_inventory(&mut bad);
            assert!(bad["streams"][0]["nb_frames"].is_null());
        }
        let mut prefix = file.clone();
        prefix["streams"][0]["nb_read_packets"] = PRESENTATION_PACKETS.to_string().into();
        prefix["frames"] = (0..PRESENTATION_PACKETS).map(|i| sample(i * 100)).collect();
        prefix["format"]["duration"] = "30.000000".into();
        complete_vp8_inventory(&mut prefix);
        assert!(prefix["streams"][0]["nb_frames"].is_null());
        assert_eq!(presentation_reason(&prefix), Some(VP8_UNPROVEN));
        complete_vp8_inventory(&mut file);
        assert_eq!(file["streams"][0]["nb_frames"], "2");
        assert_eq!(file["streams"][0]["color_space"], "bt470bg");
        assert_eq!(file["streams"][0]["color_range"], "tv");
        assert_eq!(presentation_reason(&file), None);
    }

    #[test]
    fn special_media_video_timing_and_sampling_are_not_proven_by_dimensions() {
        use serde_json::json;
        let video = json!({"codec_type":"video","index":0,"pix_fmt":"yuv420p"});
        let mut file = json!({"streams":[video],"frames":[{"stream_index":0,"pts":0},{"stream_index":1,"pts":3000},{"stream_index":0,"pts":41},{"stream_index":0,"pts":83}]});
        assert_eq!(presentation_reason(&file), None);
        file["frames"][3]["pts"] = json!(124);
        assert!(presentation_reason(&file).unwrap().contains("durations"));
        file["frames"] = json!([{"stream_index":0,"interlaced_frame":1}]);
        assert!(presentation_reason(&file).is_some());
        for patch in [
            json!({"pix_fmt":"yuv444p"}),
            json!({"pix_fmt":"yuv422p"}),
            json!({"pix_fmt":"yuv410p"}),
            json!({"pix_fmt":"yuvj440p"}),
            json!({"pix_fmt":"rgb24"}),
            json!({"field_order":"tb"}),
            json!({"sample_aspect_ratio":"8:9"}),
            json!({"color_transfer":"log316"}),
            json!({"tags":{"com.apple.quicktime.content.identifier":"synthetic"}}),
            json!({"side_data_list":[{"side_data_type":"A53 Closed Captions"}]}),
        ] {
            let mut stream = patch;
            stream["codec_type"] = json!("video");
            assert!(presentation_reason(&json!({"streams":[stream]})).is_some());
        }
    }

    #[test]
    fn photos_origin_signature_blocks_conversion_even_if_binary() {
        use serde_json::json;
        let mut data = json!({"streams":[{"codec_type":"video"}],
            "format":{"tags":{"title":"com.apple.photos.originating.signature"}}});
        assert_eq!(presentation_reason(&data), None);
        data["format"]["tags"]["com.apple.photos.originating.signature"] = json!("");
        assert!(presentation_reason(&data).unwrap().contains("signature"));
        data["format"] = json!({});
        data["streams"][0]["tags"] = json!({"com.apple.photos.originatingSignature":"test"});
        assert!(presentation_reason(&data).unwrap().contains("signature"));
    }

    #[test]
    fn special_media_multiview_and_vr_metadata_are_not_flat_video() {
        use serde_json::json;
        for field in [
            json!({"view_ids_available":"0,1"}),
            json!({"view_pos_available":["left","right"]}),
            json!({"profile":"Multiview Main"}),
            json!({"nb_layers":"2"}),
            json!({"nb_layers":2}),
            json!({"tags":{"ProjectionType":"equirectangular"}}),
            json!({"side_data_list":[{"side_data_type":"Spherical Mapping"}]}),
        ] {
            let mut data = json!({"streams":[field]});
            data["streams"][0]["codec_type"] = json!("video");
            assert!(presentation_reason(&data).is_some(), "{data}");
        }
        let mut data = json!({"streams":[{"codec_type":"video","view_ids_available":"0","tags":{"stereo_mode":"mono"}}],
            "format":{"tags":{"title":"VR 360", "Spherical":"false"}}});
        assert_eq!(presentation_reason(&data), None);
        data["frames"] = json!([{}, {"pix_fmt":"yuv420p12le"}]);
        assert!(presentation_reason(&data).is_some());
        data["frames"] = json!([]);
        data["format"]["tags"]["GSpherical:Spherical"] = json!("true");
        assert!(presentation_reason(&data).is_some());
    }

    #[test]
    fn special_media_flat_video_excludes_layers_transparency_and_unknown_dynamic_hdr() {
        use serde_json::json;
        let mut data = json!({"streams":[{"codec_type":"video","pix_fmt":"yuv420p"},
            {"codec_type":"video","disposition":{"attached_pic":1}}]});
        assert!(presentation_reason(&data).is_some_and(|r| r.contains("cover artwork")));
        data["streams"].as_array_mut().unwrap().pop();
        assert_eq!(presentation_reason(&data), None);
        for video in [
            json!({"pix_fmt":"yuva420p10le"}),
            json!({"tags":{"ALPHA_MODE":"1"}}),
            json!({"nb_layers":2}),
            json!({"tags":{"stereo_mode":"left_right"}}),
        ] {
            data["streams"][0] = video;
            data["streams"][0]["codec_type"] = json!("video");
            assert!(presentation_reason(&data).is_some());
        }
        data["streams"][0] = json!({"codec_type":"video"});
        for label in [
            "Spherical Mapping",
            "Stereo 3D",
            "Ambient viewing environment",
            "HDR Dynamic Metadata CUVA 005.1 2021 (HDR Vivid)",
            "SMPTE2094-10",
        ] {
            data["frames"] = json!([{"side_data_list":[{"side_data_type":label}]}]);
            assert!(!extract_hdr_side_data(&data).hdr10_plus);
            assert!(presentation_reason(&data).is_some());
        }
        data["frames"] = json!([]);
        data["streams"]
            .as_array_mut()
            .unwrap()
            .push(json!({"codec_type":"video","disposition":{"attached_pic":0}}));
        assert!(presentation_reason(&data).is_some());
    }

    #[test]
    fn contract_hdr10_plus_requires_typed_frame_side_data_not_generic_sei_only() {
        let generic_sei_only = serde_json::json!({
            "streams": [{
                "side_data_list": [{
                    "side_data_type": "Mastering display metadata"
                }]
            }],
            "frames": [{
                "side_data_list": [{
                    "side_data_type": "H.26[45] User Data Unregistered SEI message"
                }]
            }]
        });
        assert!(!extract_hdr_side_data(&generic_sei_only).hdr10_plus);

        let typed_hdr10_plus = serde_json::json!({
            "frames": [{
                "side_data_list": [{
                    "side_data_type": "HDR Dynamic Metadata SMPTE2094-40 (HDR10+)"
                }]
            }]
        });
        assert!(extract_hdr_side_data(&typed_hdr10_plus).hdr10_plus);
    }

    #[test]
    fn parse_video_stream_fields_gif_native_frame_override_m126() {
        use std::io::Write;
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("anim.gif");
        let mut gif_data = Vec::new();
        {
            let mut encoder = ::gif::Encoder::new(&mut gif_data, 10, 8, &[0, 0, 0, 255, 255, 255])
                .expect("gif encoder");
            let f0 = [0u8];
            let f1 = [1u8];
            encoder
                .write_frame(&::gif::Frame {
                    delay: 10,
                    width: 1,
                    height: 1,
                    buffer: std::borrow::Cow::Borrowed(&f0),
                    ..Default::default()
                })
                .expect("frame 0");
            encoder
                .write_frame(&::gif::Frame {
                    delay: 20,
                    width: 1,
                    height: 1,
                    buffer: std::borrow::Cow::Borrowed(&f1),
                    ..Default::default()
                })
                .expect("frame 1");
        }
        std::fs::File::create(&path)
            .expect("create gif")
            .write_all(&gif_data)
            .expect("write gif");

        let stream = serde_json::json!({
            "codec_name": "gif",
            "width": 10,
            "height": 8,
            "nb_frames": "1"
        });
        let fields = super::parse_video_stream_fields(&stream, "gif", None, &path)
            .expect("parse gif stream");
        assert_eq!(fields.frame_count, Some(2));
    }

    #[test]
    fn parse_video_stream_fields_gif_native_read_errors_are_errors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("missing.gif");
        let stream = serde_json::json!({
            "codec_name": "gif",
            "width": 10,
            "height": 8,
            "nb_frames": "1"
        });

        let err = super::parse_video_stream_fields(&stream, "gif", None, &path)
            .expect_err("missing GIF native recovery path must be an error");

        assert!(err.to_string().contains("missing.gif"));
    }

    #[test]
    fn parse_video_stream_fields_apng_native_frame_override_m126() {
        use std::io::Write;
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("anim.png");
        let data = crate::image_detection::synthetic_two_frame_apng_for_test();
        std::fs::File::create(&path)
            .expect("create png")
            .write_all(&data)
            .expect("write png");

        let stream = serde_json::json!({
            "codec_name": "png",
            "width": 1,
            "height": 1,
            "nb_frames": "1"
        });
        let fields = super::parse_video_stream_fields(&stream, "png", None, &path)
            .expect("parse apng stream");
        assert_eq!(fields.frame_count, Some(2));
    }

    #[test]
    fn test_webp_missing_metadata_flow() {
        // Mirrored from real-world failure: 0x0 dimensions and missing nb_frames
        let streams = vec![serde_json::json!({
            "codec_type": "video",
            "codec_name": "webp",
            "width": 0,
            "height": 0,
            "r_frame_rate": "25/1",
            "avg_frame_rate": "0/0"
        })];
        let result = select_video_stream(&streams, None);
        // Should succeed by picking the only available video stream, even if 0x0
        assert!(
            result.is_ok(),
            "select_video_stream must fallback to picking the stream even if dimensions are 0"
        );
        let (idx, stream) = result.expect("select_video_stream should succeed in test");
        assert_eq!(idx, 0);
        assert_eq!(stream["codec_name"], "webp");
    }

    #[test]
    fn parse_video_stream_fields_webp_zero_dims_recovers_from_bitstream() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("safari_anim.webp");
        let data = crate::image_formats::webp::synthetic_two_frame_animated_webp_for_test();
        std::fs::write(&path, &data).expect("write webp");

        let stream = serde_json::json!({
            "codec_name": "webp",
            "width": 0,
            "height": 0,
            "r_frame_rate": "25/1",
            "avg_frame_rate": "0/0"
        });
        let fields = super::parse_video_stream_fields(&stream, "webp_pipe", None, &path)
            .expect("animated WebP must recover canvas from RIFF when ffprobe reports 0x0");
        assert!(fields.width > 0 && fields.height > 0);
        assert_eq!(fields.frame_count, Some(2));
    }
}

#[cfg(test)]
mod special_media_scope {
    use super::*;
    use serde_json::json;

    #[test]
    fn live_metadata_outside_video_stream_and_cinematic_tags_are_not_standalone() {
        let mut inventory = json!({"streams":[{"codec_type":"video"},{"codec_type":"audio","codec_name":"aac","tags":{"com.apple.quicktime.still-image-time":0}}]});
        assert!(has_motion_identifier(&inventory));
        assert!(
            presentation_reason(&inventory)
                .unwrap()
                .contains("Live Photo")
        );
        inventory["streams"][1]["tags"] = json!({});
        inventory["format"] = json!({"tags":{"com.apple.quicktime.cinematic-video":"1"}});
        assert!(
            presentation_reason(&inventory)
                .unwrap()
                .contains("cinematic")
        );
        inventory["format"] =
            json!({"tags":{"title":"camera, portrait, content.identifier, Dolby Atmos"}});
        assert_eq!(presentation_reason(&inventory), None);
        inventory["streams"][1]["profile"] = json!("E-AC-3 JOC");
        assert!(presentation_reason(&inventory).is_some());
        inventory["streams"][1]["profile"] = json!("LC");
        inventory["streams"][1]["start_pts"] = json!(4800);
        assert!(presentation_reason(&inventory).unwrap().contains("offset"));
    }

    #[test]
    fn sampled_decoded_origins_and_video_gaps_must_match_the_final_clock() {
        let mut probe = json!({"streams":[
            {"codec_type":"video","index":0,"start_pts":0},
            {"codec_type":"audio","index":1,"start_pts":0,"codec_name":"aac"}
        ],"frames":[
            {"stream_index":0,"pts":0,"duration":40},
            {"stream_index":1,"pts":0},
            {"stream_index":0,"pts":41,"duration":40}
        ]});
        assert_eq!(presentation_reason(&probe), None);
        probe["frames"][1]["pts"] = json!(1);
        assert_eq!(presentation_reason(&probe), Some(AUDIO_OFFSET));
        probe["frames"][1]["pts"] = json!(0);
        probe["frames"][0]["pts"] = json!(1);
        assert_eq!(presentation_reason(&probe), Some(VIDEO_OFFSET));
        probe["frames"][0]["pts"] = json!(0);
        for pts in [38, 42] {
            probe["frames"][2]["pts"] = json!(pts);
            assert_eq!(presentation_reason(&probe), Some(INVALID_STEPS));
        }
    }

    #[test]
    fn sampled_layout_includes_color_declarations_that_disappear() {
        let track = json!({"codec_type":"video","index":0,"color_space":"bt709"});
        let frame = json!({"stream_index":0,"color_space":"bt709","width":128});
        let mut probe = json!({"streams":[track],"frames":[frame,frame]});
        assert_eq!(presentation_reason(&probe), None);
        probe["frames"][1]
            .as_object_mut()
            .unwrap()
            .remove("color_space");
        assert_eq!(presentation_reason(&probe), Some(FRAME_COLOR));
        probe["frames"][1]["color_space"] = json!("bt709");
        probe["frames"][1]["width"] = json!(192);
        assert_eq!(presentation_reason(&probe), Some(FRAME_LAYOUT));
    }

    #[test]
    fn partial_decode_flush_does_not_disqualify_a_reordered_reference_frame() {
        let mut probe = json!({"streams":[{"index":0,"codec_type":"video","has_b_frames":2}],"frames":[{"stream_index":0,"pts":0},{"stream_index":0,"pts":1024},{"stream_index":0,"pts":2048},{"stream_index":0,"pts":6144}]});
        assert_eq!(presentation_reason(&probe), None);
        probe["streams"][0]["has_b_frames"] = json!(0);
        assert!(presentation_reason(&probe).is_some());
    }
}
