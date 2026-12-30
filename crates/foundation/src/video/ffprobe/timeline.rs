//! Final proof for a video replacement. The admission probe stops after a packet
//! budget. Here we drain both decoders to EOF in presentation order, including
//! audio after the last picture. Storage is bounded by one record per reader
//! and one clock per stream, independent of the length of the movie.
use super::SampleCounts;
use crate::builder_base::ToolBuilder;
use crate::process_runner::{ManagedProcess, video_process_hard_timeout};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

const FIELDS: &str = concat!(
    "frame=stream_index,pts,duration,width,height,pix_fmt,sample_aspect_ratio,",
    "color_space,color_range,color_transfer,color_primaries,chroma_location,",
    "interlaced_frame,repeat_pict,nb_samples,sample_fmt,channels,channel_layout",
    ":frame_tags=vvc_layer_id",
    ":frame_side_data=side_data_type,el_present_flag,red_x,red_y,green_x,green_y,",
    "blue_x,blue_y,white_point_x,white_point_y,min_luminance,max_luminance,max_content,max_average"
);

#[derive(Clone, Copy, PartialEq, Eq)]
struct Clock {
    num: i128,
    den: i128,
}

// Only positive evidence of a source conflict may become a policy retention.
// A missing field, broken decoder or interrupted probe remains an error.
#[derive(Debug)]
struct FrameConflict(&'static str);

#[derive(Debug)]
struct FrameCount {
    declared: u64,
    decoded: u64,
}

impl std::fmt::Display for FrameCount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Declared {} frames but decoded {}",
            self.declared, self.decoded
        )
    }
}

impl std::fmt::Display for FrameConflict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

pub(super) const COLOR_FIELDS: [&str; 5] = [
    "color_space",
    "color_range",
    "color_transfer",
    "color_primaries",
    "chroma_location",
];

fn movie_container(json: &Value) -> bool {
    json["format"]["format_name"]
        .as_str()
        .is_some_and(|formats| {
            formats
                .split(',')
                .any(|format| matches!(format, "mov" | "mp4"))
        })
}

pub(super) fn comparable_movie_steps(json: &Value, video: &Value, min: i64, max: i64) -> bool {
    let (Some(frames), Some(duration), Ok(clock)) = (
        super::parse_u64_string_field(&video["nb_frames"]),
        video["duration_ts"].as_i64(),
        Clock::parse(&video["time_base"]),
    ) else {
        return false;
    };
    // Beyond small rounding variations, require either silence or a single
    // AAC-LC track whose exact presentation can also be checked by Apple.
    movie_container(json)
        && frames > 0
        && duration > 0
        && min > 0
        && max >= min
        && (clock.small_span(min, max)
            || ((json["streams"].as_array().is_some_and(|s| s.len() == 1)
                || (video["start_pts"] == 0 && lc_movie_divisor(json).is_some()))
                && i128::from(max) * (i128::from(frames) + 1) < i128::from(duration) * 2))
}

const AAC_JITTER_TICKS: u64 = 1;

// An AAC sample can occupy multiple integer MOV ticks. Never round the
// conversion: sub-sample boundaries must not disappear from the proof.
fn lc_divisor(audio: &Value) -> Option<i64> {
    if !cfg!(target_os = "macos")
        || audio["codec_name"] != "aac"
        || audio["profile"] != "LC"
        || audio["start_pts"] != 0
        || !matches!(audio["channels"].as_u64(), Some(1 | 2))
        || super::parse_u64_string_field(&audio["nb_frames"])? == 0
        || audio["duration_ts"].as_i64()? <= 0
    {
        return None;
    }
    let rate = super::parse_u64_string_field(&audio["sample_rate"])?;
    let clock = Clock::parse(&audio["time_base"]).ok()?;
    if !matches!(rate, 44100 | 48000) || clock.num != 1 || clock.den % i128::from(rate) != 0 {
        return None;
    }
    i64::try_from(clock.den / i128::from(rate)).ok()
}

fn lc_movie_divisor(json: &Value) -> Option<i64> {
    let streams = json["streams"].as_array()?;
    if !movie_container(json)
        || streams.len() != 2
        || !streams.iter().any(|s| s["codec_type"] == "video")
    {
        return None;
    }
    lc_divisor(streams.iter().find(|s| s["codec_type"] == "audio")?)
}

// This bounded probe selects the muxer settings. Only compare(), followed by
// packet, PCM and native playback proofs, can accept the finished movie.
pub(super) fn extended_lc_divisor(json: &Value) -> Option<u32> {
    let divisor = lc_movie_divisor(json)?;
    let interval = divisor.checked_mul(1024)?;
    let streams = json["streams"].as_array()?;
    let video = streams.iter().find(|s| s["codec_type"] == "video")?;
    let audio = streams.iter().find(|s| s["codec_type"] == "audio")?;
    let clock = Clock::parse(&video["time_base"]).ok()?;
    let (mut min, mut max) = (i64::MAX, 0);
    for frame in json["frames"].as_array()? {
        if frame["stream_index"] == video["index"] {
            // A truncated prefix can flush a B-frame reference early.
            // The frame's own duration does not include that artificial gap.
            if let Some(duration) = frame["duration"].as_i64() {
                min = min.min(duration);
                max = max.max(duration);
            }
        } else if frame["stream_index"] == audio["index"]
            && let (Some(pts), Some(ticks)) = (frame["pts"].as_i64(), frame["duration"].as_i64())
            && frame["nb_samples"] == 1024
            && ticks.abs_diff(interval) > AAC_JITTER_TICKS
            && audio["duration_ts"]
                .as_i64()?
                .abs_diff(pts.checked_add(ticks)?)
                > 1
        {
            return u32::try_from(divisor).ok();
        }
    }
    if max.saturating_sub(min) > 1 && !clock.small_span(min, max) {
        return u32::try_from(divisor).ok();
    }
    None
}

fn sample_ticks(ticks: i64, scale: i64, divisor: i64) -> Result<i64> {
    ensure!(
        divisor > 0 && ticks % divisor == 0,
        "AAC boundary falls between samples"
    );
    (ticks / divisor)
        .checked_mul(scale)
        .context("AAC timestamp overflow")
}

// Implicit SBR can store time in core AAC ticks while decoding at twice that rate.
pub(super) fn he_scale(audio: &Value) -> Option<i64> {
    if audio["codec_name"] != "aac"
        || audio["profile"] != "HE-AAC"
        || audio["start_pts"] != 0
        || audio["extradata_size"] != 2
    {
        return None;
    }
    let rate = super::parse_u64_string_field(&audio["sample_rate"])?;
    let clock = Clock::parse(&audio["time_base"]).ok()?;
    if !matches!(rate, 44100 | 48000) || clock.num != 1 {
        return None;
    }
    [1, 2]
        .into_iter()
        .find(|&scale| clock.den * i128::from(scale) == i128::from(rate))
}

pub(super) fn he_preroll_track(json: &Value) -> Option<&Value> {
    let streams = json["streams"].as_array()?;
    if !cfg!(target_os = "macos")
        || !movie_container(json)
        || streams.len() != 2
        || !streams.iter().any(|s| s["codec_type"] == "video")
    {
        return None;
    }
    let audio = streams.iter().find(|s| s["codec_type"] == "audio")?;
    let scale = he_scale(audio)?;
    let index = audio["index"].as_u64()?;
    let mut frames = json["frames"]
        .as_array()?
        .iter()
        .filter(|f| f["stream_index"].as_u64() == Some(index));
    let first = frames.next()?;
    let ticks = first["duration"].as_i64()?;
    let samples = ticks.checked_mul(scale)?;
    ((1..2048).contains(&samples)
        && first["pts"].as_i64()? == -ticks
        && first["nb_samples"].as_i64()? == samples
        && frames.next()?["pts"] == 0)
        .then_some(audio)
}

pub(super) const AUDIO_PREROLL: &str =
    "Decoded audio preroll starts before zero. Exact timing cannot be verified. Original retained";
pub(super) const AUDIO_DURATION: &str =
    "An interior audio frame lasts longer than its decoded samples. Original retained";
pub(super) const AUDIO_END: &str =
    "The last decoded audio frame disagrees with the declared track end. Original retained";
pub(super) const AUDIO_DRIFT: &str =
    "AAC playback clock diverges from PCM by at least a full frame. Original retained";
pub(super) const AUDIO_SAMPLES: &str =
    "Audio frame timing cannot be reconciled with its decoded samples. Original retained";

pub(super) fn sampled_audio_retention(json: &Value) -> Option<&'static str> {
    let frames = json["frames"].as_array()?;
    for audio in json["streams"]
        .as_array()?
        .iter()
        .filter(|s| s["codec_type"] == "audio")
    {
        let Some(index) = audio["index"].as_u64() else {
            continue;
        };
        let mut track = frames
            .iter()
            .filter(|f| f["stream_index"].as_u64() == Some(index));
        // The decoded origin can differ from start_pts in either direction.
        if let Some(pts) = track.next().and_then(|f| f["pts"].as_i64()) {
            if pts > 0 {
                return Some(super::AUDIO_OFFSET);
            }
            if pts < 0 && he_preroll_track(json).is_none() {
                return Some(AUDIO_PREROLL);
            }
        }
        let (Some(rate), Ok(clock)) = (
            super::parse_u64_string_field(&audio["sample_rate"]),
            Clock::parse(&audio["time_base"]),
        ) else {
            continue;
        };
        if clock.num != 1 || clock.den != i128::from(rate) {
            continue;
        }
        // Leave priming, final padding and a truncated probe tail to the full decoder.
        track.next_back();
        let lc = lc_movie_divisor(json) == Some(1);
        if track.any(|frame| {
            matches!(
                (frame["duration"].as_i64(), frame["nb_samples"].as_i64()),
                (Some(duration), Some(samples)) if samples > 0 && duration > samples
                    && duration.abs_diff(samples) > AAC_JITTER_TICKS
                    && !(lc && samples == 1024 && duration < 2 * samples)
            )
        }) {
            return Some(AUDIO_DURATION);
        }
    }
    None
}

impl Clock {
    fn small_span(self, min: i64, max: i64) -> bool {
        let span = i128::from(max) - i128::from(min);
        span >= 0 && span * 2 < i128::from(min) && span * self.num * 1000 < self.den
    }

    fn parse(value: &Value) -> Result<Self> {
        let (a, b) = value
            .as_str()
            .and_then(|s| s.split_once('/'))
            .context("Missing track time base")?;
        // With positive i32 rationals and nonnegative i64 timestamps all
        // cross products (including the factor of two) fit in signed i128.
        let num = i128::from(a.parse::<i32>()?);
        let den = i128::from(b.parse::<i32>()?);
        ensure!(num > 0 && den > 0, "Invalid track time base");
        Ok(Self { num, den })
    }

    fn matches(self, a: i64, other: Self, b: i64) -> bool {
        let left = self.num * other.den;
        let right = other.num * self.den;
        // Same clock requires an exact match. Rescaling permits at most
        // half a destination tick, never cumulative drift. A finer output
        // clock must not hide changes within one original tick.
        (i128::from(a) * left - i128::from(b) * right).abs() * 2 <= right
    }
}

#[derive(Clone, Copy)]
struct Picture {
    pts: i64,
    end: i64,
    dynamic: u8,
    light: Option<blake3::Hash>,
}

struct Track<'a> {
    info: &'a Value,
    vvc: bool,
    clock: Clock,
    count: u64,
    audio_samples: u64,
    end: i64,
    last_pts: i64,
    continuous: bool,
    min_step: i64,
    max_step: i64,
    layout: Option<String>,
    aac_clock: Option<Box<blake3::Hasher>>,
    aac_clock_proof: AacProof,
    lc_divisor: Option<i64>,
    lc_pcm_span: i64,
    padded_tail: bool,
    preroll_scale: Option<i64>,
}

impl<'a> Track<'a> {
    fn new(info: &'a Value) -> Result<Self> {
        Ok(Self {
            info,
            vvc: info["codec_type"] == "video"
                && super::stream_codec_is(info, crate::codecs::is_vvc),
            clock: Clock::parse(&info["time_base"])?,
            count: 0,
            audio_samples: 0,
            end: 0,
            last_pts: 0,
            continuous: true,
            min_step: i64::MAX,
            max_step: 0,
            layout: None,
            aac_clock: (info["codec_name"] == "aac").then(Box::default),
            aac_clock_proof: AacProof::None,
            lc_divisor: lc_divisor(info),
            lc_pcm_span: 0,
            padded_tail: false,
            preroll_scale: None,
        })
    }

    fn complete_clock(&self) -> bool {
        self.continuous
            && self.info["duration_ts"].as_i64() == Some(self.end)
            && super::parse_u64_string_field(&self.info["nb_frames"]) == Some(self.count)
    }

    fn uneven_clock_issue(&self, inventory: &Value) -> Option<&'static str> {
        if self.info["duration_ts"]
            .as_i64()
            .is_some_and(|end| end != self.end)
        {
            return Some(super::TRACK_END);
        }
        (!self.complete_clock()
            || !comparable_movie_steps(inventory, self.info, self.min_step, self.max_step))
        .then_some(super::INVALID_STEPS)
    }

    fn observe(&mut self, frame: &str) -> Result<Option<Picture>> {
        ensure!(
            !self.padded_tail,
            "AAC padding before the final decoded frame"
        );
        let video = self.info["codec_type"] == "video";
        if self.vvc && field(frame, "TAG:vvc_layer_id").is_some() {
            anyhow::bail!(FrameConflict(super::VVC_LAYERS));
        }
        let pts = number(frame, "pts")?;
        let duration = number(frame, "duration")?;
        if self.count == 0 && pts < 0 && !video {
            ensure!(
                duration > 0 && number(frame, "nb_samples")? > 0,
                "Invalid decoded audio preroll record"
            );
            self.preroll_scale = he_scale(self.info);
            ensure!(
                self.preroll_scale.is_some() && pts.checked_neg() == Some(duration),
                FrameConflict(AUDIO_PREROLL)
            );
        } else {
            self.continuous &= pts == self.end;
        }
        ensure!(
            (pts >= 0 || (self.count == 0 && self.preroll_scale.is_some())) && duration > 0,
            "Invalid decoded timestamp or duration"
        );
        let end = pts
            .checked_add(duration)
            .context("Frame end timestamp overflow")?;
        if self.count == 0 {
            ensure!(
                pts == 0 || self.preroll_scale.is_some(),
                FrameConflict(if video {
                    super::VIDEO_OFFSET
                } else {
                    super::AUDIO_OFFSET
                })
            );
        } else if pts <= self.last_pts || pts.abs_diff(self.end) > 1 || end <= self.end {
            if video {
                anyhow::bail!(FrameConflict(super::INVALID_STEPS));
            }
            anyhow::bail!("Audio timeline has gaps, overlaps or reversed timestamps");
        }
        if video {
            ensure!(
                number(frame, "interlaced_frame")? == 0 && number(frame, "repeat_pict")? == 0,
                "Interlaced or repeated fields during playback"
            );
            if self.count > 0 {
                self.min_step = self.min_step.min(pts - self.last_pts);
                self.max_step = self.max_step.max(pts - self.last_pts);
            }
            self.min_step = self.min_step.min(duration);
            self.max_step = self.max_step.max(duration);
            for key in ["width", "height"] {
                ensure!(
                    self.info[key].as_i64().context("Missing track dimension")?
                        == number(frame, key)?,
                    FrameConflict(super::FRAME_LAYOUT)
                );
            }
            ensure!(
                field(frame, "pix_fmt").context("Missing frame pixel format")?
                    == self.info["pix_fmt"]
                        .as_str()
                        .context("Missing track pixel format")?,
                FrameConflict(super::FRAME_LAYOUT)
            );
            let aspect =
                field(frame, "sample_aspect_ratio").context("Missing frame aspect ratio")?;
            ensure!(
                if super::non_square(self.info) {
                    Some(aspect) == self.info["sample_aspect_ratio"].as_str()
                } else {
                    matches!(aspect, "1:1" | "N/A" | "0:1")
                },
                FrameConflict(super::FRAME_LAYOUT)
            );
            for key in COLOR_FIELDS {
                let v = field(frame, key).context("Missing video frame color field")?;
                if let Some(declared) = self.info[key].as_str() {
                    ensure!(v == declared, FrameConflict(super::FRAME_COLOR));
                }
            }
        } else {
            let samples = number(frame, "nb_samples")?;
            let hz = super::parse_u64_string_field(&self.info["sample_rate"])
                .context("Missing audio sample rate")?;
            ensure!(samples > 0 && hz > 0, "Invalid audio sample count or rate");
            let sample_clock = Clock {
                num: 1,
                den: i128::from(i32::try_from(hz)?),
            };
            if self.aac_clock.is_some() && (self.clock == sample_clock || self.lc_divisor.is_some())
            {
                ensure!(self.continuous, "Gap or overlap on the AAC sample clock");
            }
            let scale = self.preroll_scale.unwrap_or(1);
            let divisor = self.lc_divisor.unwrap_or(1);
            let span = sample_ticks(duration, scale, divisor)?;
            if self.lc_divisor.is_some() {
                self.lc_pcm_span = self
                    .lc_pcm_span
                    .checked_add(samples)
                    .context("AAC sample count overflow")?;
                // A cumulative gap of a whole AAC frame is not clock jitter,
                // even when a muxer can reproduce that gap byte-for-byte.
                ensure!(
                    sample_ticks(end, 1, divisor)?.abs_diff(self.lc_pcm_span) < 1024,
                    FrameConflict(AUDIO_DRIFT)
                );
            }
            if self.preroll_scale.is_some() {
                ensure!(
                    self.continuous
                        && if self.count == 0 {
                            samples < 2048 && samples == span
                        } else {
                            samples == 2048 && (2046..=2048).contains(&span)
                        },
                    FrameConflict(AUDIO_SAMPLES)
                );
            } else if !self.clock.matches(duration, sample_clock, samples) {
                // A short tail in the last LC packet can contain fewer samples than
                // its declared span. It needs an exact packet, edit and PCM comparison.
                self.padded_tail = self.info["profile"] == "LC"
                    && self.clock == sample_clock
                    && samples == 1024
                    && duration > samples + 1
                    && i128::from(duration - samples) * 1000 < sample_clock.den
                    && self.info["duration_ts"]
                        .as_i64()
                        .is_some_and(|limit| limit.abs_diff(end) <= 1);
                let jitter =
                    self.clock == sample_clock && duration.abs_diff(samples) == AAC_JITTER_TICKS;
                let extended = self.lc_divisor.is_some() && span > 0 && span < 2048;
                ensure!(
                    self.aac_clock.is_some()
                        && samples == 1024
                        && (jitter || self.padded_tail || extended),
                    FrameConflict(AUDIO_SAMPLES)
                );
                if !jitter && !self.padded_tail {
                    self.aac_clock_proof = AacProof::Native;
                } else if self.aac_clock_proof == AacProof::None {
                    self.aac_clock_proof = AacProof::Packets;
                }
            }
            if let Some(digest) = &mut self.aac_clock {
                for tick in [sample_ticks(pts, scale, divisor)?, span, samples] {
                    digest.update(&tick.to_be_bytes());
                }
            }
            let channels = number(frame, "channels")?;
            ensure!(
                channels > 0 && self.info["channels"].as_i64() == Some(channels),
                "Audio channel count changed"
            );
            self.audio_samples = u64::try_from(samples)?
                .checked_mul(u64::try_from(channels)?)
                .and_then(|n| self.audio_samples.checked_add(n))
                .context("Audio sample count overflow")?;
        }
        // Compare the decoded fields too, including a transition to/from
        // unknown. A stream header by itself cannot prove a stable layout.
        let attrs = if video { "width=" } else { "sample_fmt=" };
        let layout = frame
            .split_once(attrs)
            .context("Incomplete decoded properties")?
            .1;
        let layout = layout
            .split("\n[")
            .next()
            .context("Missing decoded properties")?;
        if let Some(previous) = &self.layout {
            if video {
                if previous != layout {
                    let changed_color = COLOR_FIELDS
                        .iter()
                        .any(|key| field(previous, key) != field(layout, key));
                    anyhow::bail!(FrameConflict(if changed_color {
                        super::FRAME_COLOR
                    } else {
                        super::FRAME_LAYOUT
                    }));
                }
            } else {
                ensure!(
                    previous
                        .lines()
                        .filter(|s| !s.starts_with("nb_samples="))
                        .eq(layout.lines().filter(|s| !s.starts_with("nb_samples="))),
                    "Audio sample format or channel layout changed during playback"
                );
            }
        } else {
            self.layout = Some(layout.to_owned());
        }
        let (dynamic, light) = side_data(frame)?;
        self.last_pts = pts;
        self.count += 1;
        self.end = end;
        Ok(video.then_some(Picture {
            pts,
            end,
            dynamic,
            light,
        }))
    }

    fn finish(&self, mov_container: bool) -> Result<()> {
        ensure!(self.count > 0, "No decoded frames");
        let frame_count = super::parse_u64_string_field(&self.info["nb_frames"]);
        if self.info["codec_type"] == "video"
            && let Some(count) = frame_count
        {
            ensure!(
                count == self.count,
                FrameCount {
                    declared: count,
                    decoded: self.count
                }
            );
        }
        if let Some(duration) = self.info["duration_ts"].as_i64()
            && self.end.abs_diff(duration) > 1
        {
            // MOV edits can round to milliseconds before conversion back to track ticks.
            // Only accept that exact round trip. Frame times still match pairwise.
            let scale = self.clock.num * 1000;
            let ms = (i128::from(self.end) * scale + self.clock.den / 2) / self.clock.den;
            let rounded = (ms * self.clock.den + scale / 2) / scale;
            let video = self.info["codec_type"] == "video";
            let edit_rounding = mov_container
                && video
                && frame_count == Some(self.count)
                && duration > 0
                && rounded == i128::from(duration)
                && (i128::from(self.end) - rounded).abs() * 2 < i128::from(self.min_step);
            if !edit_rounding {
                ensure!(duration > 0, "Invalid declared track duration");
                let reason = if video { super::TRACK_END } else { AUDIO_END };
                return Err(anyhow::anyhow!(FrameConflict(reason))).with_context(|| {
                    format!(
                        "Decoded end time {} differs from declared track end {duration} ticks",
                        self.end
                    )
                });
            }
        }
        Ok(())
    }
}

fn field<'a>(frame: &'a str, key: &str) -> Option<&'a str> {
    frame
        .lines()
        .find_map(|line| line.strip_prefix(key)?.strip_prefix('='))
}

fn number(frame: &str, key: &str) -> Result<i64> {
    field(frame, key)
        .and_then(|v| v.parse().ok())
        .with_context(|| format!("Missing or invalid decoded field {key}"))
}

const DV: u8 = 1;
const PLUS: u8 = 2;
fn side_data(frame: &str) -> Result<(u8, Option<blake3::Hash>)> {
    let mut dynamic = 0;
    let mut light = None;
    for sd in frame.split("[SIDE_DATA]").skip(1) {
        let (body, _) = sd
            .split_once("[/SIDE_DATA]")
            .context("Truncated frame side data")?;
        let name = field(body, "side_data_type")
            .context("Missing frame side data type")?
            .to_ascii_lowercase();
        if let Some(reason) = super::unsupported_side_data(
            &name,
            matches!(field(body, "el_present_flag"), Some("1" | "true")),
        ) {
            anyhow::bail!(FrameConflict(reason));
        }
        ensure!(
            !super::spatial_audio_metadata(&name),
            "Frame contains spatial audio metadata. Original retained"
        );
        if super::dolby_vision_side_data(&name) {
            dynamic |= DV;
        }
        if super::hdr10plus_side_data(&name) {
            dynamic |= PLUS;
        }
        if name.contains("mastering display") || name.contains("content light") {
            let hash = light.get_or_insert_with(blake3::Hasher::new);
            hash.update(body.as_bytes());
        }
    }
    Ok((dynamic, light.map(|h| h.finalize())))
}

struct Movie<'a> {
    tracks: Vec<Track<'a>>,
    mov_container: bool,
    inventory: &'a Value,
    video: usize,
    input: BufReader<&'a mut dyn Read>,
    buffer: Vec<u8>,
    dynamic: u8,
}

impl<'a> Movie<'a> {
    fn new(input: &'a mut dyn Read, json: &'a Value) -> Result<Self> {
        let tracks = json["streams"]
            .as_array()
            .context("Missing track inventory")?
            .iter()
            .filter(|s| matches!(s["codec_type"].as_str(), Some("video" | "audio")))
            .map(Track::new)
            .collect::<Result<Vec<_>>>()?;
        let video = tracks
            .iter()
            .position(|t| t.info["codec_type"] == "video")
            .context("Missing video track")?;
        let hdr = super::extract_hdr_side_data(json);
        Ok(Self {
            tracks,
            mov_container: movie_container(json),
            inventory: json,
            video,
            input: BufReader::with_capacity(65536, input),
            buffer: Vec::new(),
            dynamic: (u8::from(hdr.is_dolby_vision()) * DV) | (u8::from(hdr.hdr10_plus) * PLUS),
        })
    }

    fn next_picture(&mut self, progress: &AtomicU64) -> Result<Option<Picture>> {
        loop {
            self.buffer.clear();
            let mut record = (&mut self.input).take(65536);
            loop {
                let start = self.buffer.len();
                if record.read_until(b'\n', &mut self.buffer)? == 0 {
                    ensure!(
                        self.buffer.is_empty(),
                        "Oversized or truncated frame record"
                    );
                    for t in &self.tracks {
                        t.finish(self.mov_container)?;
                    }
                    return Ok(None);
                }
                // FFprobe's default writer uses CRLF on Windows. Keep the 64 KiB
                // cap on raw bytes and normalize only a complete line terminator.
                if self.buffer.ends_with(b"\r\n") {
                    self.buffer.truncate(self.buffer.len() - 2);
                    self.buffer.push(b'\n');
                }
                if &self.buffer[start..] == b"[/FRAME]\n" {
                    break;
                }
            }
            let frame = std::str::from_utf8(&self.buffer)?;
            ensure!(
                frame.starts_with("[FRAME]\n") && !frame.contains("\n[FRAME]\n"),
                "Invalid decoded record boundary"
            );
            let index = number(frame, "stream_index")?;
            let track = self
                .tracks
                .iter_mut()
                .find(|t| t.info["index"].as_i64() == Some(index))
                .context("Undeclared track")?;
            progress.fetch_add(1, Ordering::Relaxed);
            let n = track.count + 1;
            if let Some(pic) = track
                .observe(frame)
                .with_context(|| format!("Track {index}, frame {n}"))?
            {
                ensure!(
                    pic.dynamic & !self.dynamic == 0,
                    "Frame {n} contains dynamic HDR not seen during preflight"
                );
                return Ok(Some(pic));
            }
        }
    }

    fn sample_counts(&self) -> SampleCounts {
        SampleCounts {
            pictures: self.picture_track().count,
            continuous_video: self.picture_track().continuous,
            audio: self
                .tracks
                .iter()
                .filter(|track| track.info["codec_type"] == "audio")
                .map(|track| track.audio_samples)
                .collect(),
        }
    }

    fn picture_track(&self) -> &Track<'_> {
        &self.tracks[self.video]
    }

    fn check_source(&mut self, progress: &AtomicU64) -> Result<Option<&'static str>> {
        while self.next_picture(progress)?.is_some() {}
        let track = self.picture_track();
        Ok(if track.max_step - track.min_step > 1 {
            track.uneven_clock_issue(self.inventory)
        } else {
            None
        })
    }
}

pub(super) fn movie_sample_counts(path: &Path, inventory: &Value) -> Result<SampleCounts> {
    let progress = AtomicU64::new(0);
    decoded(path, &progress, |input| {
        let mut movie = Movie::new(input, inventory)?;
        while movie.next_picture(&progress)?.is_some() {}
        Ok(movie.sample_counts())
    })
}

#[derive(Debug, PartialEq, Eq)]
enum AacProof {
    None,
    Packets,
    Native,
}

fn compare(
    src: &mut Movie<'_>,
    mut dst: Movie<'_>,
    static_fallback: bool,
    progress: &AtomicU64,
) -> Result<(u64, AacProof)> {
    let src_time = src.picture_track().clock;
    let dst_time = dst.picture_track().clock;
    let before = src.picture_track().info;
    let after = dst.picture_track().info;
    if super::non_square(before) || super::non_square(after) {
        ensure!(
            [
                "sample_aspect_ratio",
                "display_aspect_ratio",
                "width",
                "height"
            ]
            .iter()
            .all(|key| before[*key] == after[*key]),
            "Movie pixel or display aspect ratio changed"
        );
    }
    let mut n = 0;
    loop {
        let left = src.next_picture(progress).context("Full source decode")?;
        let right = dst.next_picture(progress).context("Full output decode")?;
        match (left, right) {
            (Some(x), Some(y)) => {
                n += 1;
                ensure!(
                    src_time.matches(x.pts, dst_time, y.pts)
                        && src_time.matches(x.end, dst_time, y.end),
                    "Timing mismatch at frame {n}"
                );
                let expected = if static_fallback {
                    x.dynamic & !PLUS
                } else {
                    x.dynamic
                };
                ensure!(
                    expected == y.dynamic && x.light == y.light,
                    "HDR metadata timing or luminance changed at frame {n}"
                );
            }
            (None, None) => break,
            _ => anyhow::bail!("Frame counts differ after {n} frames"),
        }
    }
    let left = src.picture_track();
    let right = dst.picture_track();
    let uneven_video = left.max_step - left.min_step > 1 || right.max_step - right.min_step > 1;
    if uneven_video {
        ensure!(
            src_time == dst_time
                && left.uneven_clock_issue(src.inventory).is_none()
                && right.uneven_clock_issue(dst.inventory).is_none(),
            "Uneven video timing requires identical clocks and complete continuous frame records"
        );
    }
    let audio = |t: &&Track<'_>| t.info["codec_type"] == "audio";
    let mut delivered = dst.tracks.iter().filter(audio);
    let mut prove_aac = AacProof::None;
    for track in src.tracks.iter().filter(audio) {
        let other = delivered
            .next()
            .context("Missing corresponding audio track")?;
        ensure!(
            track.clock.matches(track.end, other.clock, other.end),
            "Audio track end time changed"
        );
        let preroll = track.preroll_scale.is_some() || other.preroll_scale.is_some();
        let padded = track.padded_tail || other.padded_tail;
        let extended_lc = track.aac_clock_proof == AacProof::Native
            || other.aac_clock_proof == AacProof::Native
            || track.lc_divisor.is_some_and(|d| d > 1)
            || other.lc_divisor.is_some_and(|d| d > 1)
            || extended_lc_divisor(src.inventory).is_some()
            || (uneven_video && !src_time.small_span(left.min_step, left.max_step));
        if uneven_video
            || preroll
            || extended_lc
            || track.aac_clock_proof != AacProof::None
            || other.aac_clock_proof != AacProof::None
        {
            // With encoder priming, packet count includes packets that don't
            // produce PCM. Check both counts separately and hash every packet below.
            let clocks_match = if extended_lc {
                // Priming may consume encoded packets before the first PCM frame.
                // Match both counts independently, plus the entire decoded span.
                [track, other].iter().all(|t| {
                    t.lc_divisor.is_some()
                        && t.continuous
                        && t.info["duration_ts"].as_i64() == Some(t.end)
                        && super::parse_u64_string_field(&t.info["nb_frames"])
                            .is_some_and(|n| n >= t.count)
                }) && track.count == other.count
                    && track.info["sample_rate"] == other.info["sample_rate"]
                    && track.info["nb_frames"] == other.info["nb_frames"]
            } else if preroll {
                [track, other].iter().all(|t| {
                    t.preroll_scale.is_some()
                        && t.continuous
                        && t.count > 1
                        && t.info["duration_ts"].as_i64() == Some(t.end)
                        && super::parse_u64_string_field(&t.info["nb_frames"]) == Some(t.count - 1)
                }) && track.info["sample_rate"] == other.info["sample_rate"]
            } else if padded {
                track.padded_tail
                    && other.padded_tail
                    && track.continuous
                    && other.continuous
                    && track.count == other.count
                    && track.info["duration_ts"] == other.info["duration_ts"]
                    && track.info["profile"] == other.info["profile"]
                    && track.info["nb_frames"] == other.info["nb_frames"]
            } else {
                track.complete_clock() && other.complete_clock()
            };
            ensure!(
                src.mov_container
                    && dst.mov_container
                    && src.tracks.iter().filter(audio).count() == 1
                    && track.aac_clock.is_some()
                    && other.aac_clock.is_some()
                    && clocks_match
                    && (preroll || extended_lc || track.clock == other.clock)
                    && track.layout == other.layout
                    && track.aac_clock.as_ref().map(|h| h.finalize())
                        == other.aac_clock.as_ref().map(|h| h.finalize()),
                "Uneven timing requires an exact copy of a complete single AAC track"
            );
            prove_aac = if preroll || padded || extended_lc {
                AacProof::Native
            } else {
                AacProof::Packets
            };
        }
    }
    ensure!(delivered.next().is_none(), "Unexpected output audio track");
    Ok((n, prove_aac))
}

// A blocked decoder cannot block the other forever. Reset the idle deadline as
// frames arrive; keep the ordinary video hard limit and GUI cancellation.
fn decoded<T>(
    path: &Path,
    progress: &AtomicU64,
    read: impl FnOnce(&mut dyn Read) -> Result<T>,
) -> Result<T> {
    let mut builder = crate::ffmpeg_builder::FfprobeBuilder::new();
    builder
        .input(path)
        .loglevel("error")
        .arg("-threads")
        .arg("1")
        .arg("-err_detect")
        .arg("explode")
        .show_frames()
        .show_entries(FIELDS)
        .print_format("default");
    read_probe(&builder, progress, read)
}

/// Check the source half of the delivery contract before spending time on
/// candidates. A mid-stream format switch can reset `FFmpeg`'s metric graph.
pub(super) fn source_retention(path: &Path, inventory: &Value) -> Result<Option<&'static str>> {
    let video = inventory["streams"]
        .as_array()
        .and_then(|streams| streams.iter().find(|t| t["codec_type"] == "video"))
        .context("Missing video track")?;
    let sampled = super::sampled_video_count(inventory, video);
    // The packet budget can exhaust after the last picture but before the
    // last audio frame. Sampled audio also cannot prove cumulative AAC drift.
    if sampled > 0
        && inventory["streams"]
            .as_array()
            .is_some_and(|streams| streams.len() == 1)
        && super::parse_u64_string_field(&video["nb_frames"])
            == Some(crate::numeric_cast::usize_to_u64(sampled))
    {
        return Ok(None);
    }
    let progress = AtomicU64::new(0);
    let result = decoded(path, &progress, |input| {
        let mut movie = Movie::new(input, inventory)?;
        let result = movie.check_source(&progress);
        if result.is_err() {
            // Drain before interpreting a conflict so an actual decoder failure wins.
            loop {
                let n = movie.input.fill_buf()?.len();
                if n == 0 {
                    break;
                }
                movie.input.consume(n);
                progress.fetch_add(1, Ordering::Relaxed);
            }
        }
        Ok(result)
    })?;
    // A movie edit can hide intact samples. Never infer that from a short decode alone.
    if let Err(error) = &result
        && let Some(count) = error.downcast_ref::<FrameCount>()
        && count.decoded < count.declared
        && movie_container(inventory)
        && let Some(index) = video["index"].as_u64()
        && super::video_edit_evidence(path, count.declared, count.decoded, index)?.is_some()
    {
        return Ok(Some(super::HIDDEN_FRAMES));
    }
    result.or_else(|error| error.downcast::<FrameConflict>().map(|issue| Some(issue.0)))
}

fn read_probe<T>(
    builder: &crate::ffmpeg_builder::FfprobeBuilder,
    progress: &AtomicU64,
    read: impl FnOnce(&mut dyn Read) -> Result<T>,
) -> Result<T> {
    let (process, mut pipe) = ManagedProcess::spawn_captured_binary_stdout(&mut builder.build())?;
    let stop = AtomicBool::new(false);
    let idle = super::ffprobe_timeout();
    std::thread::scope(|scope| {
        let watcher = scope.spawn(|| {
            let mut last = Instant::now();
            let mut seen = 0;
            let mut interruption = None;
            let status = process.wait_liveness_timeout_cancellable(
                Duration::from_secs(120),
                video_process_hard_timeout(),
                "video timeline",
                || {
                    let current = progress.load(Ordering::Relaxed);
                    if current != seen {
                        last = Instant::now();
                        seen = current;
                    }
                    if stop.load(Ordering::Relaxed) {
                        return Ok(true);
                    }
                    if last.elapsed() > idle {
                        interruption = Some(anyhow::anyhow!(
                            "No decoded frame for {} seconds during full verification",
                            idle.as_secs()
                        ));
                        return Ok(true);
                    }
                    match crate::batch_control::is_cancelled() {
                        Ok(false) => Ok(false),
                        Ok(true) => {
                            interruption = Some(
                                std::io::Error::new(
                                    std::io::ErrorKind::Interrupted,
                                    "Full timeline verification cancelled",
                                )
                                .into(),
                            );
                            Ok(true)
                        }
                        Err(error) => {
                            interruption = Some(error.into());
                            Ok(true)
                        }
                    }
                },
            );
            (status, interruption)
        });
        let result = read(&mut pipe);
        drop(pipe);
        stop.store(result.is_err(), Ordering::Relaxed);
        let (status, interruption) = watcher
            .join()
            .map_err(|_| anyhow::anyhow!("Decoder monitor failure"))?;
        if let Some(error) = interruption {
            return Err(error);
        }
        let value = result?;
        let status = status?;
        if !status.status.success() {
            return Err(anyhow::Error::msg(status.status).context("Full decode exited abnormally"));
        }
        ensure!(
            status.stderr.trim().is_empty(),
            "Full decode reported errors"
        );
        Ok(value)
    })
}

// Stream one bounded header at a time. streamhash alone would miss changes to
// packet boundaries, skip samples, decoder configuration and packet clocks.
fn digest_field(value: &str) -> bool {
    value
        .strip_prefix("SHA256:")
        .is_some_and(|v| v.len() == 64 && v.bytes().all(|b| b.is_ascii_hexdigit()))
}

fn hash_packet(hash: &mut blake3::Hasher, row: &str, scale: i64, divisor: i64) -> Result<()> {
    let mut evidence = 0_u8;
    for entry in row
        .strip_prefix("packet|")
        .context("Expected AAC packet")?
        .split('|')
    {
        let (key, value) = entry.split_once('=').context("Invalid AAC packet field")?;
        let bit = match key {
            "pts" => 1,
            "dts" => 2,
            "duration" => 4,
            "size" => 8,
            "flags" => 16,
            "data_hash" => 32,
            _ => 0,
        };
        ensure!(
            evidence & bit == 0 && !value.is_empty() && value != "N/A",
            "Missing or duplicate AAC packet field"
        );
        evidence |= bit;
        hash.update(key.as_bytes()).update(b"=");
        if matches!(key, "pts" | "dts" | "duration") {
            let ticks = sample_ticks(value.parse::<i64>()?, scale, divisor)?;
            ensure!(
                key != "duration" || ticks > 0,
                "Invalid AAC packet duration"
            );
            hash.update(&ticks.to_be_bytes());
        } else {
            ensure!(
                key != "size" || value.parse::<u64>()? > 0,
                "Invalid AAC packet size"
            );
            ensure!(
                key != "data_hash" || digest_field(value),
                "Missing AAC packet digest"
            );
            hash.update(value.as_bytes());
        }
        hash.update(b"|");
    }
    ensure!(evidence == 63, "Incomplete AAC packet fields");
    Ok(())
}

fn aac_packets(path: &Path, inventory: &Value) -> Result<blake3::Hash> {
    let audio = inventory["streams"]
        .as_array()
        .and_then(|v| v.iter().find(|t| t["codec_type"] == "audio"))
        .context("Missing AAC track")?;
    let scale = he_scale(audio).unwrap_or(1);
    let divisor = lc_divisor(audio).unwrap_or(1);
    let count =
        super::parse_u64_string_field(&audio["nb_frames"]).context("Missing AAC packet count")?;
    let mut builder = crate::ffmpeg_builder::FfprobeBuilder::new();
    builder
        .input(path)
        .loglevel("error")
        .select_streams_custom("a:0")
        // -show_entries selects packets itself. A later -show_packets would
        // re-enable file offsets and stream indices, which change on remux.
        .arg("-show_data_hash")
        .arg("sha256")
        .show_entries(
            "packet=pts,dts,duration,size,flags,data_hash:packet_side_data:stream=extradata_hash",
        )
        .print_format("compact");
    let progress = AtomicU64::new(0);
    read_probe(&builder, &progress, |pipe| {
        let mut input = BufReader::new(pipe);
        let mut row = String::new();
        let mut hash = blake3::Hasher::new();
        let mut header = false;
        loop {
            row.clear();
            if (&mut input).take(8192).read_line(&mut row)? == 0 {
                break;
            }
            ensure!(
                !header && row.ends_with('\n'),
                "Incomplete AAC packet proof"
            );
            let row = row.trim_end();
            if let Some(value) = row.strip_prefix("stream|extradata_hash=") {
                ensure!(digest_field(value), "Missing AAC configuration digest");
                hash.update(row.as_bytes());
                header = true;
            } else {
                hash_packet(&mut hash, row, scale, divisor)?;
                progress.fetch_add(1, Ordering::Relaxed);
            }
        }
        ensure!(
            header && count > 0 && progress.load(Ordering::Relaxed) == count,
            "Incomplete AAC packet inventory"
        );
        Ok(hash.finalize())
    })
}

#[cfg(target_os = "macos")]
fn native_playback(source: &Path, candidate: &Path) -> Result<()> {
    use std::io::{Seek, Write};
    let binary = std::env::current_exe()?;
    let helper = binary
        .parent()
        .and_then(Path::parent)
        .context("Missing application bundle")?
        .join("Helpers/MFB Photos Import.app/Contents/MacOS/mfb-photos-import");
    let mut request = tempfile::tempfile()?;
    serde_json::to_writer(
        &mut request,
        &[source.canonicalize()?, candidate.canonicalize()?],
    )?;
    request.write_all(b"\n")?;
    request.rewind()?;
    let output = ManagedProcess::spawn_captured(
        std::process::Command::new(helper)
            .arg("--verify-aac-playback")
            .stdin(request),
    )?
    .wait_timeout(video_process_hard_timeout(), "Apple AAC playback")?;
    if output.status.code() == Some(2) {
        return Err(crate::UnifiedError::analysis_error(
            "Apple AAC playback range or decoded samples differ. Original retained",
        )
        .into());
    }
    if output.status.code() == Some(1) {
        return Err(crate::UnifiedError::analysis_error(
            "Apple AAC playback could not be verified. Original retained",
        )
        .into());
    }
    ensure!(
        output.status.success() && output.stdout.trim() == "aac-playback-ok",
        "Apple AAC playback verifier did not complete. Original retained"
    );
    Ok(())
}

pub(super) fn verify(
    source: &Path,
    candidate: &Path,
    original: &Value,
    delivered: &Value,
    static_fallback: bool,
) -> Result<SampleCounts> {
    let start = Instant::now();
    let progress = AtomicU64::new(0);
    let (counts, prove_aac) = decoded(source, &progress, |left| {
        decoded(candidate, &progress, |right| {
            let mut input = Movie::new(left, original)?;
            compare(
                &mut input,
                Movie::new(right, delivered)?,
                static_fallback,
                &progress,
            )
            .map(|(_, proof)| (input.sample_counts(), proof))
            .map_err(|error| {
                if error.is::<std::io::Error>() {
                    error
                } else {
                    crate::UnifiedError::analysis_error(format!(
                        "Full timeline verification failed. Original retained: {error:#}"
                    ))
                    .into()
                }
            })
        })
    })
    .map_err(|error| {
        if error.is::<crate::UnifiedError>() {
            error
        } else {
            anyhow::anyhow!("Full timeline verification failed. Original retained: {error:#}")
        }
    })?;
    if prove_aac != AacProof::None {
        if aac_packets(source, original)? != aac_packets(candidate, delivered)? {
            return Err(crate::UnifiedError::analysis_error(
                "AAC packets, timing or configuration changed. Original retained",
            )
            .into());
        }
        if super::track_hashes(source, 2, true)? != super::track_hashes(candidate, 2, true)? {
            return Err(crate::UnifiedError::analysis_error(
                "AAC payload or decoded samples changed. Original retained",
            )
            .into());
        }
        if prove_aac == AacProof::Native {
            #[cfg(target_os = "macos")]
            native_playback(source, candidate)?;
            #[cfg(not(target_os = "macos"))]
            anyhow::bail!("Apple AAC playback verification unavailable. Original retained");
        }
        tracing::info!(proof=?prove_aac,"Verified unchanged AAC timeline, compressed data and decoded samples");
    }
    tracing::info!(
        frames = counts.pictures,
        elapsed_ms = start.elapsed().as_millis(),
        "Full timeline and per-frame presentation verified"
    );
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn he_aac_preroll_and_lc_tail_require_exact_samples_and_native_proof() -> Result<()> {
        use std::fmt::Write;
        let make = |he: bool, scale: i64| {
            let mut movie = inventory("1/24");
            movie["format"] = json!({"format_name":"mov,mp4"});
            let mut records = frames(2, 1, |_, s| s);
            let mut pts = if he { -962 } else { 0 };
            let (profile, packets, steps) = if he {
                ("HE-AAC", 2, [(962, 962), (2046, 2048), (2048, 2048)])
            } else {
                ("LC", 5, [(960, 960), (1024, 1024), (1037, 1024)])
            };
            for (ticks, samples) in steps {
                writeln!(records,"[FRAME]\nstream_index=1\npts={}\nduration={}\nsample_fmt=fltp\nnb_samples={samples}\nchannels=2\nchannel_layout=stereo\n[/FRAME]",pts/scale,ticks/scale).unwrap();
                pts += ticks;
            }
            movie["streams"].as_array_mut().unwrap().push(json!({
                "index":1,"codec_type":"audio","profile":profile,"codec_name":"aac",
                "start_pts":0,"extradata_size":2,"sample_rate":"44100","channels":2,"nb_frames":packets.to_string(),
                "time_base":format!("1/{}",44100/scale),"duration_ts":pts/scale
            }));
            (movie, records)
        };
        for he in [true, false] {
            let (src, a) = make(he, if he { 2 } else { 1 });
            let (dst, b) = make(he, 1);
            let check = |output: &str| {
                compare(
                    &mut Movie::new(&mut a.as_bytes(), &src)?,
                    Movie::new(&mut output.as_bytes(), &dst)?,
                    false,
                    &AtomicU64::new(0),
                )
            };
            assert_eq!(check(&b)?, (2, AacProof::Native));
            assert!(
                check(&b.replace(if he { "pts=2046" } else { "pts=1984" }, "pts=2047")).is_err()
            );
            assert!(
                check(
                    &b.replace("nb_samples=960", "nb_samples=959")
                        .replace("nb_samples=962", "nb_samples=961")
                )
                .is_err()
            );
        }
        Ok(())
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn variable_movie_with_lc_requires_native_playback_and_exact_sample_boundaries() -> Result<()> {
        use std::fmt::Write;

        let render = |divisor: i64, steps: [i64; 3]| {
            let mut movie = inventory("1/600");
            movie["format"] = json!({"format_name":"mov,mp4"});
            movie["streams"][0]["start_pts"] = json!(0);
            movie["streams"][0]["nb_frames"] = json!("4");
            movie["streams"][0]["duration_ts"] = json!(120);
            let mut records = frames(4, 20, |i, row| {
                let pts = [0, 20, 60, 80][i];
                let duration = [20, 40, 20, 40][i];
                row.replace(&format!("pts={}", i * 20), &format!("pts={pts}"))
                    .replace("duration=20", &format!("duration={duration}"))
            });
            let mut pts = 0;
            let mut sampled = Vec::new();
            for ticks in steps {
                let duration = ticks * divisor;
                sampled.push(
                    json!({"stream_index":1,"pts":pts,"duration":duration,"nb_samples":1024}),
                );
                writeln!(records, "[FRAME]\nstream_index=1\npts={pts}\nduration={duration}\nsample_fmt=fltp\nnb_samples=1024\nchannels=2\nchannel_layout=stereo\n[/FRAME]").unwrap();
                pts += duration;
            }
            movie["frames"] = json!(sampled);
            movie["streams"].as_array_mut().unwrap().push(json!({
                "codec_type":"audio","codec_name":"aac","index":1,"channels":2,
                "start_pts":0,"profile":"LC","sample_rate":"44100","nb_frames":"5",
                "time_base":format!("1/{}",44100 * divisor),"duration_ts":pts
            }));
            (movie, records)
        };
        let steps = [960, 1029, 1024];
        let (src, a) = render(10, steps);
        let (dst, b) = render(1, steps);
        assert_eq!(extended_lc_divisor(&src), Some(10));
        assert_eq!(sampled_audio_retention(&dst), None);
        let check = |s: &Value, left: &str, right: &str| {
            compare(
                &mut Movie::new(&mut left.as_bytes(), s)?,
                Movie::new(&mut right.as_bytes(), &dst)?,
                false,
                &AtomicU64::new(0),
            )
        };
        assert_eq!(check(&src, &a, &b)?, (4, AacProof::Native));
        assert!(check(&src, &a, &render(1, [961, 1028, 1024]).1).is_err());
        assert!(check(&src, &a.replace("pts=9600", "pts=9601"), &b).is_err());
        let mut offset = src;
        offset["streams"][1]["start_pts"] = json!(1);
        assert!(check(&offset, &a, &b).is_err());
        let (drift, rows) = render(1, [1600, 1600, 1024]);
        let error = verify_records(rows.as_bytes(), rows.as_bytes(), &drift, &drift).unwrap_err();
        assert_eq!(error.downcast::<FrameConflict>()?.0, AUDIO_DRIFT);
        Ok(())
    }

    #[test]
    fn copied_aac_rescales_only_timestamps_and_requires_packet_evidence() -> Result<()> {
        assert_eq!(sample_ticks(-10240, 1, 10)?, -1024);
        assert!(sample_ticks(-10239, 1, 10).is_err());
        assert!(sample_ticks(1, 1, 0).is_err());
        let hash = |pts: i64, scale, extra: &str| -> Result<_> {
            let mut h = blake3::Hasher::new();
            hash_packet(
                &mut h,
                &format!(
                    "packet|pts={pts}|dts={pts}|duration={}|size=8|flags=K__|data_hash=SHA256:{}{extra}",
                    2046 / scale,
                    "a".repeat(64)
                ),
                scale,
                1,
            )?;
            Ok(h.finalize())
        };
        let expected = hash(1023, 2, "")?;
        assert_eq!(hash(2046, 1, "")?, expected);
        assert_ne!(hash(2047, 1, "")?, expected);
        assert_ne!(hash(2046, 1, "|skip_samples=1")?, expected);
        assert!(hash(2046, 1, "|pts=2046").is_err());
        assert!(hash(i64::MAX, 2, "").is_err());
        Ok(())
    }

    fn frames(count: usize, step: i64, change: impl Fn(usize, String) -> String) -> String {
        (0..count).map(|i|{
            let pts=i64::try_from(i).unwrap()*step;
            let frame=format!("[FRAME]\nstream_index=0\npts={pts}\nduration={step}\nwidth=32\nheight=24\npix_fmt=yuv420p\nsample_aspect_ratio=1:1\ninterlaced_frame=0\nrepeat_pict=0\ncolor_range=tv\ncolor_space=bt709\ncolor_primaries=bt709\ncolor_transfer=bt709\nchroma_location=left\n[/FRAME]\n");
            change(i,frame)
        }).collect()
    }
    fn inventory(base: &str) -> Value {
        json!({"streams":[{"index":0,"codec_type":"video","time_base":base,"width":32,"height":24,"pix_fmt":"yuv420p"}]})
    }
    fn verify_records(mut a: &[u8], mut b: &[u8], src: &Value, dst: &Value) -> Result<u64> {
        compare(
            &mut Movie::new(&mut a, src)?,
            Movie::new(&mut b, dst)?,
            false,
            &AtomicU64::new(0),
        )
        .map(|(count, _)| count)
    }
    #[test]
    fn ffprobe_accepts_lf_and_crlf_without_weakening_frame_boundaries() -> Result<()> {
        let meta = inventory("1/1000");
        let lf = frames(4, 40, |_, row| row);
        let crlf = lf.replace('\n', "\r\n");
        let check = |other: &str| verify_records(lf.as_bytes(), other.as_bytes(), &meta, &meta);
        assert_eq!(check(&lf)?, 4);
        assert_eq!(check(&crlf)?, 4);
        assert_eq!(check(&lf.replacen("[/FRAME]\n", "[/FRAME]\r\n", 1))?, 4);
        for invalid in [
            crlf.trim_end().to_owned(),
            crlf.replacen("[FRAME]", "[FRAME]\r\n[FRAME]", 1),
            crlf.replacen("[/FRAME]", "payload=[/FRAME]", 1),
            crlf.replacen("pts=40", "pts=41", 1),
            crlf.replacen("stream_index=0", "stream_index=1", 1),
            crlf.replacen("duration=40", "duration=40\rjunk", 1),
        ] {
            assert!(check(&invalid).is_err());
        }
        // Count bytes on the wire, before removing the CR of a valid CRLF.
        let inflated = crlf.replacen("pts=0", &format!("{}pts=0", "x\r\n".repeat(22_000)), 1);
        assert!(check(&inflated).is_err());
        Ok(())
    }

    #[test]
    fn late_presentation_conflicts_are_retention_not_decoder_errors() -> Result<()> {
        let meta = inventory("1/1000");
        let records = frames(380, 40, |i, row| {
            if i == 379 {
                row.replace(
                    "[/FRAME]",
                    "[SIDE_DATA]\nside_data_type=Display Matrix\n[/SIDE_DATA]\n[/FRAME]",
                )
            } else {
                row
            }
        });
        let classify = |text: &str| -> Result<_> {
            let mut input = text.as_bytes();
            let mut movie = Movie::new(&mut input, &meta)?;
            let error = movie.check_source(&AtomicU64::new(0)).unwrap_err();
            Ok(error.downcast_ref::<FrameConflict>().map(|issue| issue.0))
        };
        assert_eq!(
            classify(&records)?,
            super::super::unsupported_side_data("display matrix", false)
        );
        assert_eq!(
            classify(&records.replace("pts=0\n", "pts=1\n"))?,
            Some(super::super::VIDEO_OFFSET)
        );
        assert_eq!(classify(&records.replace("[/SIDE_DATA]", ""))?, None);
        assert_eq!(classify(&records.replace("pts=0\n", "pts=bad\n"))?, None);
        Ok(())
    }

    #[test]
    fn matroska_frame_ends_distinguish_rounding_from_contiguous_vfr() -> Result<()> {
        let check = |durations: [i64; 8]| -> Result<bool> {
            let pts = [0, 42, 83, 125, 167, 208, 250, 292];
            let records = frames(8, 42, |i, frame| {
                frame
                    .replace(&format!("pts={}", i * 42), &format!("pts={}", pts[i]))
                    .replace("duration=42", &format!("duration={}", durations[i]))
            });
            let info = inventory("1/1000");
            let mut input = records.as_bytes();
            let mut movie = Movie::new(&mut input, &info)?;
            let progress = AtomicU64::new(0);
            while movie.next_picture(&progress)?.is_some() {}
            let counts = movie.sample_counts();
            assert_eq!(counts.pictures, 8);
            Ok(counts.continuous_video)
        };
        assert!(check([42, 41, 42, 42, 41, 42, 42, 42])?);
        assert!(!check([42; 8])?);
        assert!(!check([42, 41, 42, 42, 41, 42, 41, 42])?);
        assert!(check([42, 42, 42, 42, 42, 42, 42, 0]).is_err());
        assert!(check([42, 39, 42, 42, 41, 42, 42, 42]).is_err());
        Ok(())
    }

    #[test]
    fn non_square_display_must_match_the_track_and_every_frame() -> Result<()> {
        let mut meta = inventory("1/24");
        meta["streams"][0]["sample_aspect_ratio"] = json!("8:9");
        meta["streams"][0]["display_aspect_ratio"] = json!("32:27");
        let original = frames(4, 1, |_, s| s.replace("1:1", "8:9"));
        let check = |other: &str, stream: &Value| {
            verify_records(original.as_bytes(), other.as_bytes(), &meta, stream)
        };
        assert_eq!(check(&original, &meta)?, 4);
        let changed = frames(
            4,
            1,
            |i, s| if i == 3 { s } else { s.replace("1:1", "8:9") },
        );
        assert!(check(&changed, &meta).is_err());
        let mut altered = meta.clone();
        altered["streams"][0]["display_aspect_ratio"] = json!("4:3");
        assert!(check(&original, &altered).is_err());
        Ok(())
    }

    #[test]
    fn mov_edit_rounding_requires_exact_frames_and_millisecond_round_trip() -> Result<()> {
        let bytes = frames(4, 1024, |_, s| s);
        let exact = inventory("1/12288");
        let mut edited = exact.clone();
        let check = |meta: &Value| verify_records(bytes.as_bytes(), bytes.as_bytes(), meta, &exact);
        edited["streams"][0]["duration_ts"] = json!(4092);
        edited["streams"][0]["nb_frames"] = json!("4");
        assert!(check(&edited).is_err());
        edited["format"]["format_name"] = json!("mov,mp4,m4a,3gp,3g2,mj2");
        assert_eq!(check(&edited)?, 4);
        for duration in [4091, 4093, 3072] {
            edited["streams"][0]["duration_ts"] = json!(duration);
            assert!(check(&edited).is_err());
        }
        edited["streams"][0]["duration_ts"] = json!(4092);
        edited["streams"][0]["nb_frames"] = Value::Null;
        assert!(check(&edited).is_err());
        Ok(())
    }

    #[test]
    fn mov_clock_jitter_requires_exact_continuous_frames() -> Result<()> {
        let mut meta = inventory("1/90000");
        meta["format"] = json!({"format_name":"mov,mp4"});
        let v = &mut meta["streams"][0];
        v["nb_frames"] = json!("4");
        v["duration_ts"] = json!(36011);
        let render = |at, scale: usize| {
            frames(4, 9000 * i64::try_from(scale).unwrap(), |i, mut row| {
                if i == at {
                    row = row.replace(
                        &format!("duration={}", 9000 * scale),
                        &format!("duration={}", 9011 * scale),
                    );
                } else if i > at {
                    row = row.replace(
                        &format!("pts={}", i * 9000 * scale),
                        &format!("pts={}", (i * 9000 + 11) * scale),
                    );
                }
                row
            })
        };
        let original = render(1, 1);
        let check = |a: &str, b: &str| verify_records(a.as_bytes(), b.as_bytes(), &meta, &meta);
        assert_eq!(check(&original, &original)?, 4);
        assert!(check(&original, &render(2, 1)).is_err());
        let gap = original.replace("pts=18011", "pts=18012");
        assert!(check(&gap, &gap).is_err());
        let reversed = original.replace("pts=18011", "pts=8999");
        assert!(check(&reversed, &reversed).is_err());
        let mut doubled = meta.clone();
        doubled["streams"][0]["time_base"] = json!("1/180000");
        doubled["streams"][0]["duration_ts"] = json!(72022);
        let rescaled = render(1, 2);
        assert_eq!(
            verify_records(rescaled.as_bytes(), rescaled.as_bytes(), &doubled, &doubled)?,
            4
        );
        assert!(verify_records(original.as_bytes(), rescaled.as_bytes(), &meta, &doubled).is_err());
        let mut audio = meta.clone();
        audio["streams"].as_array_mut().unwrap().push(json!({
            "codec_type":"audio","codec_name":"aac","index":1,"channels":2,
            "time_base":"1/44100","sample_rate":"44100","nb_frames":"1","duration_ts":1024
        }));
        let records = format!(
            "{original}[FRAME]\nstream_index=1\npts=0\nduration=1024\nsample_fmt=fltp\nnb_samples=1024\nchannels=2\nchannel_layout=stereo\n[/FRAME]\n"
        );
        assert_eq!(
            compare(
                &mut Movie::new(&mut records.as_bytes(), &audio)?,
                Movie::new(&mut records.as_bytes(), &audio)?,
                false,
                &AtomicU64::new(0)
            )?,
            (4, AacProof::Packets)
        );
        let mut short = meta.clone();
        short["streams"][0]["duration_ts"] = json!(36010);
        let mut bytes = original.as_bytes();
        let mut movie = Movie::new(&mut bytes, &short)?;
        assert_eq!(
            movie.check_source(&AtomicU64::new(0))?,
            Some(super::super::TRACK_END)
        );
        assert!(verify_records(original.as_bytes(), original.as_bytes(), &short, &short).is_err());
        short["streams"][0]["duration_ts"] = json!(36041);
        let error =
            verify_records(original.as_bytes(), original.as_bytes(), &short, &short).unwrap_err();
        assert_eq!(
            error.downcast::<FrameConflict>()?.0,
            super::super::TRACK_END
        );
        meta["streams"][0]["nb_frames"] = Value::Null;
        assert!(verify_records(original.as_bytes(), original.as_bytes(), &meta, &meta).is_err());
        Ok(())
    }

    #[test]
    fn variable_silent_movie_requires_every_boundary_and_the_complete_clock() -> Result<()> {
        let render = |delay: i64| {
            frames(320, 60, |i, row| {
                if i < 317 {
                    return row;
                }
                let (pts, duration) = match i {
                    317 => (19020, delay),
                    318 => (19020 + delay, 59 - delay),
                    _ => (19079, 29),
                };
                row.replace(&format!("pts={}", i * 60), &format!("pts={pts}"))
                    .replace("duration=60", &format!("duration={duration}"))
            })
        };
        let mut meta = inventory("1/1000");
        meta["format"] = json!({"format_name":"mov,mp4"});
        meta["streams"][0]["nb_frames"] = json!("320");
        meta["streams"][0]["duration_ts"] = json!(19108);
        let original = render(30);
        let check = |data: &str, other: &Value| {
            verify_records(original.as_bytes(), data.as_bytes(), &meta, other)
        };
        assert_eq!(check(&original, &meta)?, 320);
        assert!(check(&render(31), &meta).is_err());
        for field in ["nb_frames", "duration_ts"] {
            let mut incomplete = meta.clone();
            incomplete["streams"][0][field] = Value::Null;
            assert!(check(&original, &incomplete).is_err());
        }
        meta["frames"] = json!([{"stream_index":0,"pts":0},{"stream_index":0,"pts":60},{"stream_index":0,"pts":90}]);
        assert_eq!(super::super::presentation_reason(&meta), None);
        let mut duplicate = meta.clone();
        duplicate["frames"][2]["pts"] = json!(60);
        assert!(super::super::presentation_reason(&duplicate).is_some());
        meta["streams"].as_array_mut().unwrap().push(json!({"codec_type":"audio","index":1,"codec_name":"aac","time_base":"1/44100","sample_rate":"44100","channels":2}));
        assert!(super::super::presentation_reason(&meta).is_some());
        Ok(())
    }

    #[test]
    fn multilayer_vvc_after_the_probe_budget_blocks_delivery() -> Result<()> {
        let mut src = inventory("1/24000");
        src["streams"][0]["codec_name"] = json!("vvc");
        let dst = inventory("1/24000");
        let clean = frames(380, 1000, |_, s| s);
        assert_eq!(
            verify_records(clean.as_bytes(), clean.as_bytes(), &src, &dst)?,
            380
        );
        let late = frames(380, 1000, |i, s| {
            if i == 379 {
                s.replace("[/FRAME]", "TAG:vvc_layer_id=0\n[/FRAME]")
            } else {
                s
            }
        });
        let err = verify_records(late.as_bytes(), clean.as_bytes(), &src, &dst).unwrap_err();
        assert!(
            err.downcast_ref::<FrameConflict>()
                .is_some_and(|c| c.0.contains("VVC"))
        );
        Ok(())
    }

    #[test]
    fn full_timeline_checks_late_frames_beyond_packet_budget_and_end_of_stream() -> Result<()> {
        let source = inventory("1/24000");
        let target = inventory("1/90000");
        let clean = frames(380, 1000, |_, s| s);
        let out = frames(380, 3750, |_, s| s);
        let check = |bytes: &[u8]| verify_records(clean.as_bytes(), bytes, &source, &target);
        assert_eq!(check(out.as_bytes())?, 380);
        let tail = out.rfind("[FRAME]").unwrap();
        for offset in [0, tail, tail + 8, out.len() - 4] {
            assert!(check(&out.as_bytes()[..offset]).is_err());
        }
        for (old, new) in [
            ("pts=1421250", "pts=1421251"),
            ("duration=3750", "duration=3749"),
            ("width=32", "width=64"),
            ("color_transfer=bt709", "color_transfer=smpte2084"),
            ("color_range=tv", "color_range=unknown"),
            ("chroma_location=left", "chroma_location=center"),
            (
                "[/FRAME]",
                "[SIDE_DATA]\nside_data_type=ICC profile\n[/SIDE_DATA]\n[/FRAME]",
            ),
            ("pix_fmt=yuv420p", "pix_fmt=yuv420p10le"),
            ("sample_aspect_ratio=1:1", "sample_aspect_ratio=4:3"),
            ("repeat_pict=0", "repeat_pict=1"),
            ("interlaced_frame=0", "interlaced_frame=1"),
            (
                "[/FRAME]",
                "[SIDE_DATA]\nside_data_type=HDR Dynamic Metadata SMPTE2094-40 (HDR10+)\n[/SIDE_DATA]\n[/FRAME]",
            ),
            (
                "[/FRAME]",
                "[SIDE_DATA]\nside_data_type=A53 Closed Captions\n[/SIDE_DATA]\n[/FRAME]",
            ),
            (
                "[/FRAME]",
                "[SIDE_DATA]\nside_data_type=Dolby Vision RPU Data\n[/SIDE_DATA]\n[/FRAME]",
            ),
        ] {
            let changed = out[..tail].to_owned() + &out[tail..].replace(old, new);
            assert_ne!(out, changed);
            assert!(check(changed.as_bytes()).is_err(), "accepted {new}");
        }
        let mut wrong = source.clone();
        wrong["streams"][0]["nb_frames"] = json!("381");
        assert!(verify_records(clean.as_bytes(), clean.as_bytes(), &wrong, &wrong).is_err());
        Ok(())
    }

    #[test]
    fn synthetic_movie_preserves_rescaled_clocks_and_blocks_a_late_gap() -> Result<()> {
        use std::process::Command;
        if !super::super::is_ffprobe_available()
            || Command::new("ffmpeg").arg("-version").output().is_err()
        {
            eprintln!("ffmpeg/ffprobe unavailable; synthetic timeline test skipped");
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let render = |name: &str, options: &[&str]| -> Result<std::path::PathBuf> {
            let path = dir.path().join(name);
            let output = Command::new("ffmpeg")
                .args([
                    "-nostdin",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=48x32:rate=24:duration=16",
                    "-c:v",
                    "mpeg4",
                    "-threads",
                    "1",
                    "-fps_mode",
                    "passthrough",
                ])
                .args(options)
                .arg(&path)
                .output()?;
            ensure!(
                output.status.success(),
                "fixture generation failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            Ok(path)
        };
        let reordered = render("b-frames.mp4", &["-bf", "2"])?;
        assert_eq!(
            crate::ffprobe_json::check_pts_integrity(&reordered)?,
            crate::ffprobe_json::PtsIntegrity::Healthy
        );
        let source = render("original.mp4", &[])?;
        let jitter = render(
            "jitter.mp4",
            &[
                "-vf",
                r"settb=1/16000,setpts=round(N*1000/24)*16+400*eq(N\,178)",
                "-enc_time_base:v",
                "1/16000",
                "-video_track_timescale",
                "16000",
            ],
        )?;
        assert_eq!(
            crate::media_penetration::detect_real_frame_count(&jitter, None),
            crate::media_penetration::PenetrationResult::Verified(384)
        );
        let rescaled = render("rescaled.mp4", &["-video_track_timescale", "90000"])?;
        // A 1/24 clock would round both pictures 178 and 179 to tick 179.
        crate::image::vid_delivery::advanced::verify_candidate_samples(&jitter, &jitter)?;
        crate::image::vid_delivery::advanced::verify_candidate_samples(&source, &rescaled)?;
        let gap = render("gap.mp4", &["-vf", r"setpts=PTS+3*gte(N\,375)"])?;
        assert_eq!(super::super::probe_dimensions(&source)?, (48, 32));
        assert_eq!(super::super::probe_for_encode(&source)?.1, None);
        let edited = dir.path().join("edited.mp4");
        let trimmed = Command::new("ffmpeg")
            .args(["-nostdin", "-v", "error", "-ss", "0.125", "-i"])
            .arg(&source)
            .args(["-map", "0:v:0", "-c", "copy"])
            .arg(&edited)
            .status()?;
        assert!(trimmed.success());
        let (_, _, mut info) = super::super::probe_inventory(&edited)?;
        assert_eq!(
            source_retention(&edited, &info)?,
            Some(super::super::HIDDEN_FRAMES)
        );
        // The edit hides three of 384 stored frames. A fourth missing frame is unproven.
        info["streams"][0]["nb_frames"] = json!("385");
        assert!(source_retention(&edited, &info).is_err());
        // An edit starting on a keyframe can omit a whole GOP without discard flags.
        let cut = render(
            "keyframe-edit.mp4",
            &["-g", "12", "-output_ts_offset", "-0.5"],
        )?;
        let (_, _, mut cut_info) = super::super::probe_inventory(&cut)?;
        assert_eq!(
            super::super::video_edit_evidence(&cut, 384, 372, 0)?,
            Some(super::super::VideoEdit::Omitted)
        );
        assert_eq!(
            source_retention(&cut, &cut_info)?,
            Some(super::super::HIDDEN_FRAMES)
        );
        cut_info["streams"][0]["nb_frames"] = json!("385");
        assert!(source_retention(&cut, &cut_info).is_err());
        let reason = super::super::probe_for_encode(&gap)?.1;
        assert_eq!(reason, Some(super::super::INVALID_STEPS));
        let verify = |a: &Path, b: &Path| crate::image::special_media::verify_delivery(a, b, false);
        verify(&source, &rescaled)?;
        let error = verify(&source, &gap).unwrap_err();
        assert!(error.to_string().contains("Full timeline"), "{error:#}");
        assert!(verify(&gap, &gap).is_err());
        assert!(verify(&cut, &cut).is_err());
        Ok(())
    }

    #[test]
    fn uneven_aac_requires_unchanged_audio_not_only_matching_timestamps() -> Result<()> {
        if !super::super::is_ffprobe_available()
            || std::process::Command::new("ffmpeg")
                .arg("-version")
                .output()
                .is_err()
        {
            eprintln!("ffmpeg/ffprobe unavailable; synthetic AAC test skipped");
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let render = |hz: u32| -> Result<_> {
            let path = dir.path().join(format!("{hz}.mov"));
            let status = std::process::Command::new("ffmpeg")
                .args([
                    "-nostdin",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=64x48:rate=24:duration=1",
                    "-f",
                    "lavfi",
                    "-i",
                    &format!("sine=frequency={hz}:sample_rate=44100:duration=1"),
                    "-c:v",
                    "mpeg4",
                    "-c:a",
                    "aac",
                    "-bsf:a",
                    r"setts=ts=TS+1024+mod(N\,2)",
                    "-use_editlist",
                    "0",
                ])
                .arg(&path)
                .status()?;
            ensure!(status.success(), "Synthetic AAC fixture generation failed");
            let (probe, _, info) = super::super::probe_inventory(&path)?;
            assert_eq!(probe.pkt_sizes.len(), 24);
            assert_eq!(probe.pts_deltas.len(), 23);
            assert!(
                probe
                    .pts_deltas
                    .iter()
                    .all(|d| (d - 1.0 / 24.0).abs() < 1e-9)
            );
            Ok((path, info))
        };
        let (source, original) = render(440)?;
        let (other, changed) = render(660)?;
        verify(&source, &source, &original, &original, false)?;
        let error = verify(&source, &other, &original, &changed, false).unwrap_err();
        assert!(error.to_string().contains("AAC packets"), "{error:#}");
        Ok(())
    }

    #[test]
    fn first_decoded_audio_outside_the_probe_has_the_same_preroll_reason() -> Result<()> {
        let codec = json!({"codec_type":"audio","codec_name":"aac","index":1,
            "time_base":"1/48000","sample_rate":"48000","start_pts":0});
        let mut track = Track::new(&codec)?;
        let observe = |track: &mut Track<'_>, row: &str| {
            let error = track.observe(row).err().expect("negative audio origin");
            error
                .downcast::<FrameConflict>()
                .ok()
                .map(|conflict| conflict.0)
        };
        assert_eq!(
            observe(&mut track, "pts=-1024\nduration=1024\nnb_samples=1024\n"),
            Some(AUDIO_PREROLL)
        );
        assert_eq!(
            observe(&mut track, "pts=-1024\nduration=0\nnb_samples=1024\n"),
            None
        );
        assert_eq!(observe(&mut track, "pts=-1024\nduration=1024\n"), None);
        Ok(())
    }

    #[test]
    fn preflight_rejects_decoded_preroll_even_on_a_different_audio_clock() {
        let mut movie = inventory("1/90000");
        movie["streams"].as_array_mut().unwrap().push(json!({
            "codec_type":"audio","codec_name":"aac","index":1,
            "time_base":"1/24000","sample_rate":"48000","start_pts":0
        }));
        movie["frames"] = json!([
            {"stream_index":0,"pts":0},
            {"stream_index":1,"pts":-512,"duration":512,"nb_samples":1024},
            {"stream_index":1,"pts":0,"duration":1024,"nb_samples":2048}
        ]);
        let reason = super::super::presentation_reason;
        assert!(reason(&movie).is_some_and(|s| s.contains("audio preroll")));
        movie["frames"].as_array_mut().unwrap().remove(1);
        assert_eq!(reason(&movie), None);
    }

    #[test]
    fn complete_duration_sample_includes_the_last_frame() {
        let mut movie = inventory("1/1000");
        movie["format"] = json!({"format_name":"mov,mp4"});
        movie["streams"][0]["nb_frames"] = json!("4");
        movie["streams"][0]["duration_ts"] = json!(420);
        movie["frames"] = json!([
            {"stream_index":0,"pts":0,"duration":40},
            {"stream_index":0,"pts":40,"duration":40},
            {"stream_index":0,"pts":80,"duration":40},
            {"stream_index":0,"pts":120,"duration":300}
        ]);
        assert_eq!(
            super::super::presentation_reason(&movie),
            Some(super::super::INVALID_STEPS)
        );
        movie["frames"][3]["duration"] = json!(40);
        movie["streams"][0]["duration_ts"] = json!(160);
        assert_eq!(super::super::presentation_reason(&movie), None);
    }

    #[test]
    fn preflight_only_compares_variable_track_end_when_all_pictures_are_present() {
        let mut movie = inventory("1/1000");
        movie["format"] = json!({"format_name":"mov,mp4"});
        movie["streams"][0]["nb_frames"] = json!("4");
        movie["streams"][0]["duration_ts"] = json!(120);
        movie["streams"][0]["has_b_frames"] = json!(2);
        movie["frames"] = json!([
            {"stream_index":0,"pts":0,"duration":40},
            {"stream_index":0,"pts":40,"duration":36},
            {"stream_index":0,"pts":76,"duration":44},
            {"stream_index":0,"pts":120,"duration":20}
        ]);
        let reason = super::super::presentation_reason;
        assert!(reason(&movie).is_some_and(|s| s.contains("track end")));
        movie["streams"][0]["duration_ts"] = json!(140);
        assert_eq!(reason(&movie), None);
        movie["frames"].as_array_mut().unwrap().pop();
        assert_eq!(reason(&movie), None);
    }

    #[test]
    fn sampled_audio_retention_checks_interior_decoded_frames_on_the_sample_clock() {
        let mut movie = json!({
            "streams": [
                {"codec_type":"video","index":0,"pix_fmt":"yuv420p"},
                {"codec_type":"audio","codec_name":"aac","index":1,
                 "time_base":"1/44100","sample_rate":"44100"}
            ],
            "frames": [
                {"stream_index":0,"pts":0},
                {"stream_index":1,"pts":0,"duration":1092,"nb_samples":1024},
                {"stream_index":1,"pts":1092,"duration":1029,"nb_samples":1024},
                {"stream_index":1,"pts":2121,"duration":1024,"nb_samples":512},
                {"stream_index":0,"pts":1}
            ]
        });
        let reason = super::super::presentation_reason;
        assert!(reason(&movie).is_some_and(|s| s.contains("interior audio frame")));
        for duration in [1024, 1025] {
            movie["frames"][2]["duration"] = json!(duration);
            movie["frames"][3]["pts"] = json!(1092 + duration);
            assert_eq!(reason(&movie), None);
        }
        movie["frames"][2]["duration"] = json!(1029);
        movie["streams"][1]["time_base"] = json!("1/90000");
        assert_eq!(reason(&movie), None);
        movie["streams"][1]["time_base"] = json!("1/44100");
        movie["frames"][2]["nb_samples"] = Value::Null;
        assert_eq!(reason(&movie), None);
    }

    #[test]
    fn aac_sample_clock_requires_the_exact_original_variations() -> Result<()> {
        use std::fmt::Write;
        let mut json = inventory("1/24");
        json["format"] = json!({"format_name":"mov,mp4"});
        json["streams"].as_array_mut().unwrap().push(json!({
            "codec_type":"audio","codec_name":"aac","index":1,"channels":2,
            "time_base":"1/44100","sample_rate":"44100","nb_frames":"3","duration_ts":3072
        }));
        let render = |step: i64| {
            let mut records = frames(2, 1, |_, s| s);
            for (pts, duration) in [(0, step), (step, 2048 - step), (2048, 1024)] {
                writeln!(records, "[FRAME]\nstream_index=1\npts={pts}\nduration={duration}\nsample_fmt=fltp\nnb_samples=1024\nchannels=2\nchannel_layout=stereo\n[/FRAME]").unwrap();
            }
            records
        };
        let a = render(1025);
        let check = |left: &str, right: &str| {
            compare(
                &mut Movie::new(&mut left.as_bytes(), &json)?,
                Movie::new(&mut right.as_bytes(), &json)?,
                false,
                &AtomicU64::new(0),
            )
        };
        assert_eq!(check(&a, &a)?, (2, AacProof::Packets));
        assert!(check(&a, &render(1023)).is_err());
        assert!(check(&a, &render(1024)).is_err());
        let error = check(&render(1026), &render(1026)).unwrap_err();
        assert_eq!(error.downcast::<FrameConflict>()?.0, AUDIO_SAMPLES);
        let gap = a.replace("pts=2048", "pts=2049");
        assert!(check(&a, &gap).is_err());
        assert!(check(&gap, &gap).is_err());
        let even = render(1024);
        assert!(check(&even, &even.replace("pts=1024", "pts=1025")).is_err());
        Ok(())
    }

    #[test]
    fn timeline_validates_last_audio_frame_and_rejects_drift() -> Result<()> {
        let mut json = inventory("1/24");
        json["streams"].as_array_mut().unwrap().push(json!({"codec_type":"audio","index":1,"channels":2,"time_base":"1/48000","sample_rate":"48000"}));
        let first = frames(2, 1, |_, s| s);
        let audio = |pts: i64| {
            format!(
                "[FRAME]\nstream_index=1\npts={pts}\nduration=1000\nsample_fmt=fltp\nnb_samples=1000\nchannels=2\nchannel_layout=stereo\n[/FRAME]\n"
            )
        };
        let clean = first.clone() + &audio(0) + &audio(1000);
        let check = |out: &str| verify_records(clean.as_bytes(), out.as_bytes(), &json, &json);
        assert_eq!(check(&clean)?, 2);
        assert!(check(&first).is_err());
        assert!(check(&(first.clone() + &audio(0))).is_err());
        assert!(check(&(first.clone() + &audio(0) + &audio(1050))).is_err());
        assert!(check(&(first + &audio(0) + &audio(1000).replace("stereo", "mono"))).is_err());
        json["streams"][1]["duration_ts"] = json!(2012);
        let error = verify_records(clean.as_bytes(), clean.as_bytes(), &json, &json).unwrap_err();
        assert_eq!(error.downcast::<FrameConflict>()?.0, AUDIO_END);
        Ok(())
    }
}
