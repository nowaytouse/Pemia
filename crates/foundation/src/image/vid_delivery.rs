//! Content-based local VID delivery. Candidates are published only after an exact playback proof.
use super::format_detect::{FormatKind, detect_regular_file_format};
use anyhow::{Context, Result, ensure};
use image::{ImageFormat, ImageReaderOptions, metadata::LoopCount};
use std::fs;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

pub mod advanced;
mod apng;
pub mod lossless_mov;
pub(super) mod repack;
mod webp;

/// A single eligible animation or movie. An existing target format is retained in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Gif,
    Avif,
    Av1,
    ExistingAvif,
}

impl Target {
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Gif => "gif",
            Self::Avif | Self::ExistingAvif => "avif",
            Self::Av1 => "mp4",
        }
    }
}

pub(crate) fn is_animation(path: &Path, kind: FormatKind) -> Result<bool> {
    match kind {
        FormatKind::Png => Ok(super::png_validation::is_apng_file(path)?),
        FormatKind::WebP => Ok(crate::image_formats::webp::is_animated(path)?),
        _ => Ok(false),
    }
}

/// Determine eligibility from the container and decoded media evidence.
pub fn target(path: &Path, distribution: bool) -> Result<Option<Target>> {
    let kind = detect_regular_file_format(path)?;
    let animate = match kind {
        FormatKind::Gif if distribution => {
            crate::media_meta_utils::scan_gif_headers(path)?
                .flat_limit
                .is_none()
                && crate::media_meta_utils::gif_has_displayed_motion(path)?
        }
        FormatKind::Png => {
            super::png_validation::is_apng_file(path)?
                && super::png_validation::apng_presentation(path)?
                    .is_some_and(|p| p.flat_limit.is_none())
        }
        FormatKind::WebP => {
            crate::image_formats::webp::is_animated(path)?
                && (!distribution || crate::image_formats::webp::is_lossless(path)?)
        }
        FormatKind::Avif => {
            let (animated, _, _) = crate::image_detection::detect_animation(
                path,
                &crate::image_detection::DetectedFormat::AVIF,
            )?;
            if animated && distribution {
                return Ok(Some(Target::ExistingAvif));
            }
            animated && super::special_media::original_only(path)?.is_none()
        }
        FormatKind::Mov | FormatKind::Mp4
            if distribution && crate::ffprobe::validate_hvc1_video(path)?.is_some() =>
        {
            return Ok(Some(Target::Av1));
        }
        _ => false,
    };
    Ok(animate.then_some(if distribution {
        Target::Avif
    } else {
        Target::Gif
    }))
}

fn tool(name: &str) -> Result<Command> {
    Ok(Command::new(
        crate::common_utils::resolve_tool_path(name)
            .with_context(|| format!("required VID tool {name} unavailable"))?,
    ))
}

fn run(command: &mut Command, action: &str) -> Result<String> {
    Ok(String::from_utf8(run_tool(command, action)?.stdout)?)
}

fn run_tool(command: &mut Command, action: &str) -> Result<std::process::Output> {
    let out = crate::process_runner::run_command_with_liveness_timeout(
        command,
        Duration::from_secs(120),
        Duration::from_secs(7200),
        action,
    )?;
    ensure!(out.status.success(), "{action} failed ({})", out.status);
    Ok(out)
}

// Keep times as reduced fractions of a second through both decode passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FrameTime {
    ticks: u64,
    scale: u64,
}

const fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

impl FrameTime {
    fn new(ticks: u64, scale: u64) -> Result<Self> {
        if ticks == 0 || scale == 0 {
            return Err(
                KeepSource("Animation contains a zero frame duration. Original retained").into(),
            );
        }
        let factor = gcd(ticks, scale);
        Ok(Self {
            ticks: ticks / factor,
            scale: scale / factor,
        })
    }

    fn at(self, scale: u64) -> Option<u32> {
        if !scale.is_multiple_of(self.scale) {
            return None;
        }
        u32::try_from(self.ticks.checked_mul(scale / self.scale)?).ok()
    }
}

#[derive(PartialEq, Eq)]
struct DisplayFrame {
    digest: blake3::Hash,
    width: u32,
    height: u32,
    delay: FrameTime,
}

struct Timeline {
    repeats: Option<u32>,
    frames: Vec<DisplayFrame>,
}

fn display_frame(pixels: &image::RgbaImage, delay: FrameTime) -> DisplayFrame {
    DisplayFrame {
        digest: blake3::hash(pixels.as_raw()),
        width: pixels.width(),
        height: pixels.height(),
        delay,
    }
}

fn animation(
    path: &Path,
    format: ImageFormat,
    mut visit: impl FnMut(usize, image::Frame) -> Result<()>,
) -> Result<Timeline> {
    if format == ImageFormat::Png
        && let Some(reason) = super::png_validation::apng_presentation(path)?
            .context("invalid APNG")?
            .flat_limit
    {
        return Err(KeepSource(reason).into());
    }
    let stream = BufReader::new(crate::io_utils::open_regular_nofollow(path)?);
    let mut reader = if format == ImageFormat::Png {
        let animation = image::codecs::png::PngDecoder::new(stream).apng()?;
        image::ImageReader::from_decoder(Box::new(animation))
    } else {
        ImageReaderOptions::with_format(stream, format).into_reader()?
    };
    if crate::metadata::has_embedded_icc_profile(path)? {
        return Err(KeepSource("Animation has an embedded color profile that cannot be verified after conversion. Original retained").into());
    }
    let repeats = if format == ImageFormat::Gif {
        let control = crate::media_meta_utils::scan_gif_headers(path)?;
        if let Some(reason) = control.flat_limit {
            return Err(KeepSource(reason).into());
        }
        match control.loop_count {
            Some(0) => None,
            Some(n) => Some(u32::from(n)),
            None => Some(0),
        }
    } else {
        match reader
            .animation_attributes()
            .context("missing animation playback metadata")?
            .loop_count
        {
            LoopCount::Infinite => None,
            LoopCount::Finite(n) => Some(n.get() - 1),
        }
    };
    let mut frames = Vec::new();
    let mut decoded_bytes = 0usize;
    for frame in reader.into_frames() {
        crate::batch_control::checkpoint()?;
        let frame = frame?;
        decoded_bytes = decoded_bytes
            .checked_add(frame.buffer().as_raw().len())
            .context("animation size overflow")?;
        ensure!(
            frames.len() < 1024 && decoded_bytes <= 512 * 1024 * 1024,
            "animation exceeds bounded verification workspace"
        );
        let (n, d) = frame.delay().numer_denom_ms();
        let delay = FrameTime::new(u64::from(n), u64::from(d) * 1000)?;
        frames.push(display_frame(frame.buffer(), delay));
        visit(frames.len() - 1, frame)?;
    }
    ensure!(
        frames.windows(2).any(|p| p[0].digest != p[1].digest),
        "no displayed motion"
    );
    Ok(Timeline { repeats, frames })
}

/// Native playback evidence for the advanced encoder. An absent loop tag in a
/// video probe is never treated as permission to add infinite playback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlatAnimation {
    Other,
    Retain(&'static str),
    Infinite {
        frames: usize,
        frame_ticks: u64,
        timescale: u64,
    },
}

impl FlatAnimation {
    #[must_use]
    pub const fn retention(self) -> Option<&'static str> {
        match self {
            Self::Retain(reason) => Some(reason),
            Self::Other | Self::Infinite { .. } => None,
        }
    }

    /// GIF delays are whole centiseconds. Keep fractional source ticks for
    /// video delivery and never round them to qualify a GIF.
    #[must_use]
    pub fn gif_delay_ms(self) -> Option<u32> {
        let Self::Infinite {
            frame_ticks,
            timescale,
            ..
        } = self
        else {
            return None;
        };
        let ticks = frame_ticks.checked_mul(100)?;
        if ticks == 0 || timescale == 0 || !ticks.is_multiple_of(timescale) {
            return None;
        }
        Some(u32::from(u16::try_from(ticks / timescale).ok()?) * 10)
    }

    fn verify_gif(self, path: &Path, source: &Timeline) -> Result<()> {
        let Self::Infinite { frames, .. } = self else {
            anyhow::bail!("Source has no verified infinite animation timeline");
        };
        let milliseconds = self.gif_delay_ms().context("Unrepresentable GIF delay")?;
        let actual = animation(path, ImageFormat::Gif, |_, frame| {
            // Transparent delta pixels are legal. Check the displayed canvas.
            ensure!(
                frame.buffer().pixels().iter().all(|p| p.0[3] == 255),
                "GIF introduced transparency on an opaque canvas"
            );
            Ok(())
        })?;
        ensure!(
            source.frames.len() == frames
                && actual.repeats.is_none()
                && actual.frames.len() == frames
                && actual
                    .frames
                    .iter()
                    .all(|f| f.delay.at(1000) == Some(milliseconds)),
            "GIF frame count, timing or repetitions differ from source"
        );
        // Palette quantization can change pixels. An exact copy of a different
        // source frame is positive evidence of a displaced or lost image.
        let originals: std::collections::HashSet<_> =
            source.frames.iter().map(|f| f.digest).collect();
        for (before, after) in source.frames.iter().zip(&actual.frames) {
            ensure!(
                (before.width, before.height) == (after.width, after.height),
                "GIF canvas dimensions changed"
            );
            ensure!(
                before.digest == after.digest || !originals.contains(&after.digest),
                "GIF substituted another source frame"
            );
        }
        Ok(())
    }
}

/// # Errors
/// Returns an error on unreadable media or an incomplete frame sequence.
pub fn flat_animation_retention(path: &Path) -> Result<Option<&'static str>> {
    Ok(flat_animation_playback(path)?.retention())
}

/// Generic video cannot prove finite repeats, varying delays or alpha. The
/// exact GIF/AVIF route can still represent these when the final timeline matches.
///
/// # Errors
/// Returns an error on unreadable media or an incomplete frame sequence.
pub fn flat_animation_playback(path: &Path) -> Result<FlatAnimation> {
    checked_flat_animation(path, None)
}

pub(super) fn checked_flat_animation(path: &Path, gif: Option<&Path>) -> Result<FlatAnimation> {
    let format = match detect_regular_file_format(path)? {
        FormatKind::Png if super::png_validation::is_apng_file(path)? => ImageFormat::Png,
        FormatKind::WebP if crate::image_formats::webp::is_animated(path)? => ImageFormat::WebP,
        FormatKind::Avif
            if crate::image_detection::detect_animation(
                path,
                &crate::image_detection::DetectedFormat::AVIF,
            )?
            .0 =>
        {
            if let Some(reason) = super::special_media::original_only(path)? {
                return Ok(FlatAnimation::Retain(reason));
            }
            let playback = flat_avif_playback(&avif_info(path)?)?;
            if let Some(output) = gif
                && matches!(playback, FlatAnimation::Infinite { .. })
            {
                let work = tempfile::tempdir()?;
                playback.verify_gif(output, &avif_timeline(path, work.path(), false)?)?;
            }
            return Ok(playback);
        }
        _ => return Ok(FlatAnimation::Other),
    };
    let mut alpha = false;
    let result = animation(path, format, |_, frame| {
        alpha |= frame.buffer().pixels().iter().any(|p| p.0[3] != 255);
        Ok(())
    });
    let timeline = match result {
        Err(error) if error.is::<KeepSource>() => {
            return Ok(FlatAnimation::Retain(error.downcast::<KeepSource>()?.0));
        }
        other => other?,
    };
    if alpha {
        return Ok(FlatAnimation::Retain(
            "Flat video cannot preserve animation transparency. Original retained",
        ));
    }
    if timeline.repeats.is_some() {
        return Ok(FlatAnimation::Retain(
            "Ordinary video cannot preserve a finite loop count. Original retained",
        ));
    }
    let delay = timeline.frames.first().context("empty animation")?.delay;
    if delay.at(1000).is_none() {
        return Ok(FlatAnimation::Retain(
            "Animation frame durations cannot be expressed as whole milliseconds. Original retained",
        ));
    }
    if timeline.frames.iter().any(|f| f.delay != delay) {
        return Ok(FlatAnimation::Retain(
            "Animation has variable frame durations. Original retained",
        ));
    }
    let playback = FlatAnimation::Infinite {
        frames: timeline.frames.len(),
        frame_ticks: delay.ticks,
        timescale: delay.scale,
    };
    if let Some(output) = gif {
        playback.verify_gif(output, &timeline)?;
    }
    Ok(playback)
}

fn png_frame(root: &Path, index: usize) -> PathBuf {
    root.join(format!("{index}.png"))
}

fn encode_animation(source: &Path, output: &Path, target: Target, work: &Path) -> Result<Timeline> {
    let kind = detect_regular_file_format(source)?;
    let expected = if kind == FormatKind::Avif {
        avif_timeline(source, work, true)?
    } else {
        let format = match kind {
            FormatKind::Gif => ImageFormat::Gif,
            FormatKind::WebP => ImageFormat::WebP,
            FormatKind::Png => ImageFormat::Png,
            _ => anyhow::bail!("unsupported animation source"),
        };
        animation(source, format, |i, frame| {
            frame.buffer().save(png_frame(work, i))?;
            Ok(())
        })?
    };
    if target == Target::Gif {
        use image::codecs::gif::{GifEncoder, Repeat};
        let mut writer = GifEncoder::new(fs::File::create(output)?);
        match expected.repeats {
            None => writer.set_repeat(Repeat::Infinite)?,
            Some(0) => (),
            Some(n) => writer.set_repeat(Repeat::Finite(u16::try_from(n)?))?,
        }
        for (i, f) in expected.frames.iter().enumerate() {
            let Some(ticks) = f.delay.at(100).and_then(|v| u16::try_from(v).ok()) else {
                return Err(KeepSource("GIF cannot represent this frame delay").into());
            };
            let pixels = image::open(png_frame(work, i))?.to_rgba8();
            let mut palette = std::collections::BTreeSet::new();
            if pixels.pixels().iter().any(|pixel| {
                palette.insert(pixel.0);
                !matches!(pixel.0[3], 0 | 255) || palette.len() > 256
            }) {
                return Err(KeepSource(
                    "GIF cannot represent the source colors or partial transparency",
                )
                .into());
            }
            writer.encode_frame(image::Frame::from_parts(
                pixels,
                0,
                0,
                image::Delay::from_millis(u32::from(ticks) * 10),
            ))?;
        }
    } else {
        // Both inter-frame prediction and independently coded frames can win losslessly.
        let scale = expected.frames.iter().try_fold(1_u64, |scale, f| {
            let d = f.delay.scale;
            (scale / gcd(scale, d))
                .checked_mul(d)
                .filter(|v| i32::try_from(*v).is_ok())
                .ok_or(KeepSource(
                    "AVIF cannot represent the complete animation time base",
                ))
        })?;
        let independent = work.join("all-keyframes.avif");
        for (interval, path) in [("0", output), ("1", independent.as_path())] {
            let mut cmd = tool("avifenc")?;
            cmd.args(["--keyframe", interval]);
            cmd.args([
                "-j",
                "2",
                "--lossless",
                "--timescale",
                &scale.to_string(),
                "--cicp",
                "1/13/0",
                "--repetition-count",
            ])
            .arg(
                expected
                    .repeats
                    .map_or_else(|| "infinite".to_owned(), |n| n.to_string()),
            );
            for (i, f) in expected.frames.iter().enumerate() {
                cmd.arg("--duration")
                    .arg(
                        f.delay
                            .at(scale)
                            .filter(|v| i32::try_from(*v).is_ok())
                            .ok_or(KeepSource("AVIF cannot represent this frame duration"))?
                            .to_string(),
                    )
                    .arg(png_frame(work, i));
            }
            run(cmd.arg("-o").arg(path), "lossless AVIF sequence encoding")?;
        }
        if fs::metadata(&independent)?.len() < fs::metadata(output)?.len() {
            fs::rename(independent, output)?;
        }
    }
    Ok(expected)
}

fn verify_animation(expected: &Timeline, output: &Path, target: Target, work: &Path) -> Result<()> {
    if target == Target::Gif {
        let actual = animation(output, ImageFormat::Gif, |_, _| Ok(()))?;
        ensure!(
            actual.frames == expected.frames && actual.repeats == expected.repeats,
            "GIF playback differs from source"
        );
        return Ok(());
    }
    if let Some(reason) = super::special_media::original_only(output)? {
        return Err(KeepSource(reason).into());
    }
    let actual = avif_timeline(output, work, false)?;
    ensure!(
        actual.frames == expected.frames && actual.repeats == expected.repeats,
        "AVIF displayed samples, timing or repetitions differ"
    );
    Ok(())
}

fn avif_info(path: &Path) -> Result<String> {
    run(
        tool("avifdec")?.args(["-j", "2", "--info"]).arg(path),
        "AVIF sequence inventory",
    )
}

fn avif_field<'a>(info: &'a str, key: &str) -> Option<&'a str> {
    info.lines()
        .filter_map(|line| line.trim().strip_prefix("* ")?.split_once(':'))
        .find_map(|(k, v)| (k.trim() == key).then_some(v.trim()))
}

fn simple_avif_color(info: &str) -> bool {
    avif_field(info, "Bit Depth") == Some("8")
        && avif_field(info, "ICC Profile") == Some("Absent")
        && avif_field(info, "Transformations") == Some("None")
        && avif_field(info, "Gain map") == Some("Absent")
        && matches!(avif_field(info, "Color Primaries"), Some("1" | "2"))
        && matches!(avif_field(info, "Transfer Char."), Some("13" | "2"))
}

fn avif_timescale(info: &str) -> Result<u64> {
    let timescale = info
        .lines()
        .filter_map(|line| {
            line.trim()
                .strip_prefix("* ")?
                .split_once(" timescales per second,")
        })
        .find_map(|(number, _)| number.parse::<u64>().ok())
        .context("missing AVIF timescale")?;
    ensure!(timescale > 0, "invalid AVIF timescale");
    Ok(timescale)
}

fn flat_avif_playback(info: &str) -> Result<FlatAnimation> {
    if !simple_avif_color(info) || avif_field(info, "Alpha") != Some("Absent") {
        return Ok(FlatAnimation::Retain(
            "Animated AVIF transparency, color or display transforms cannot be verified. Original retained",
        ));
    }
    if !avif_field(info, "Repeat Count").is_some_and(|v| v.eq_ignore_ascii_case("infinite")) {
        return Ok(FlatAnimation::Retain(
            "Animated AVIF loop count cannot be guaranteed. Original retained",
        ));
    }
    let timescale = avif_timescale(info)?;
    let mut frames = 0;
    let mut frame_ticks = 0;
    let mut next_pts = 0_u64;
    for record in info
        .lines()
        .filter(|line| line.contains("* Decoded frame ["))
    {
        let duration = avif_ticks(record, "[duration ")?;
        if !record.contains(&format!("Decoded frame [{frames}]"))
            || avif_ticks(record, "[pts ")? != next_pts
            || duration == 0
            || (frames != 0 && frame_ticks != duration)
        {
            return Ok(FlatAnimation::Retain(
                "Animated AVIF frame timing cannot be guaranteed. Original retained",
            ));
        }
        next_pts = next_pts
            .checked_add(duration)
            .context("AVIF timestamp overflow")?;
        frame_ticks = duration;
        frames += 1;
    }
    ensure!(frames >= 2, "Animated AVIF frame sequence is incomplete");
    Ok(FlatAnimation::Infinite {
        frames,
        frame_ticks,
        timescale,
    })
}

fn avif_ticks(record: &str, prefix: &str) -> Result<u64> {
    let value = record
        .split_once(prefix)
        .and_then(|(_, v)| v.split_once('('))
        .and_then(|(_, v)| v.split_once(" timescales)]"))
        .context("invalid AVIF frame timestamp")?
        .0;
    Ok(value.parse()?)
}

fn avif_timeline(path: &Path, work: &Path, source: bool) -> Result<Timeline> {
    let info = avif_info(path)?;
    if !simple_avif_color(&info) {
        return Err(KeepSource("AVIF bit depth, color, gain map or display transforms cannot be verified. Original retained").into());
    }
    let field = |key: &str| avif_field(&info, key);
    let (w, h) = field("Resolution")
        .and_then(|v| v.split_once('x'))
        .context("missing AVIF resolution")?;
    let area = w
        .parse::<u64>()?
        .checked_mul(h.parse()?)
        .context("AVIF area overflow")?;
    let repeats = match field("Repeat Count").context("missing AVIF repeat count")? {
        value if value.eq_ignore_ascii_case("infinite") => None,
        value => Some(value.parse()?),
    };
    let timescale = avif_timescale(&info)?;
    let records = info
        .lines()
        .filter(|line| line.contains("* Decoded frame ["))
        .collect::<Vec<_>>();
    ensure!(
        records.len() >= 2
            && records.len() <= 1024
            && (records.len() as u64)
                .checked_mul(area)
                .is_some_and(|samples| samples <= 128 * 1024 * 1024),
        "AVIF sequence is static or exceeds bounded verification workspace"
    );
    let prefix = work.join("decoded.png");
    run(
        tool("avifdec")?
            .args(["-j", "2", "--index", "all"])
            .arg(path)
            .arg(&prefix),
        "AVIF pixel verification",
    )?;
    let mut frames = Vec::with_capacity(records.len());
    let mut next_pts = 0u64;
    for (i, record) in records.iter().enumerate() {
        let pts = avif_ticks(record, "[pts ")?;
        let duration = avif_ticks(record, "[duration ")?;
        ensure!(
            record.contains(&format!("Decoded frame [{i}]")) && pts == next_pts && duration > 0,
            "AVIF frame timeline is not continuous"
        );
        next_pts = pts
            .checked_add(duration)
            .context("AVIF timestamp overflow")?;
        let decoded = work.join(format!("decoded-{i:010}.png"));
        let pixels = image::open(&decoded)?.into_rgba8();
        frames.push(display_frame(&pixels, FrameTime::new(duration, timescale)?));
        if source {
            fs::rename(decoded, png_frame(work, i))?;
        }
    }
    ensure!(
        frames.windows(2).any(|p| p[0].digest != p[1].digest),
        "AVIF has no displayed motion"
    );
    Ok(Timeline { repeats, frames })
}

/// Prefer `QuickTime` only when every original track, packet and display property
/// can be verified. The caller owns the private staging directory.
///
/// # Errors
/// Refuses a source that changed since admission, including during a failed attempt.
pub fn prepare_hvc1_mov(
    source: &Path,
    expected: &str,
    staged: &Path,
    sidecar: Option<&Path>,
) -> Result<Option<String>> {
    use crate::common_utils::{UncachedVerificationScope, calculate_blake3_hash};
    let _fresh = UncachedVerificationScope::new()?;
    crate::batch_control::checkpoint()?;
    let result = remux_hvc1(source, staged, sidecar);
    crate::batch_control::checkpoint()?;
    ensure!(
        calculate_blake3_hash(source)? == expected,
        "MP4 changed during MOV preparation"
    );
    match result {
        Ok(hash) => {
            tracing::info!(source_blake3 = expected, mov_blake3 = %hash, "VID hvc1 MP4 → MOV verified, all streams copied");
            Ok(Some(hash))
        }
        Err(error) if error.is::<KeepSource>() => {
            tracing::info!(reason = %error, "VID kept original MP4 because MOV equivalence was not established");
            Ok(None)
        }
        Err(error) => {
            tracing::warn!(%error, "VID MOV preference unavailable, keeping the original MP4 container");
            Ok(None)
        }
    }
}

fn mov_hdr(source: &Path) -> Result<bool> {
    let (probe, reason) = crate::ffprobe::probe_presentation(source)?;
    if let Some(reason) = reason {
        return Err(KeepSource(reason).into());
    }
    if !probe.is_hdr() {
        return Ok(false);
    }
    if crate::runtime_config::active().is_some_and(|config| !config.execution.special_media)
        || probe.hdr.is_dolby_vision()
        || probe.hdr.hdr10_plus
        || probe.bit_depth != Some(10)
        || probe.color_primaries.as_deref() != Some("bt2020")
        || probe.color_space.as_deref() != Some("bt2020nc")
        || !matches!(
            probe.color_transfer.as_deref(),
            Some(crate::constants::HDR_TRANSFER_PQ | crate::constants::HDR_TRANSFER_HLG)
        )
    {
        return Err(KeepSource(super::special_media::HDR).into());
    }
    Ok(true)
}

fn remux_hvc1(source: &Path, staged: &Path, sidecar: Option<&Path>) -> Result<String> {
    use crate::metadata::MetadataLayerOutcome;
    let hdr = mov_hdr(source)?;
    if hdr && sidecar.is_some() {
        return Err(
            KeepSource("HDR stream copy with an XMP sidecar requires original custody").into(),
        );
    }
    if let Some(xmp) = sidecar
        && let Some(reason) = super::special_media::sidecar_reason(xmp)?
    {
        return Err(KeepSource(reason).into());
    }
    crate::xmp_merger::check_mov_xmp_append(source)?;
    ensure!(
        crate::ffprobe::hvc1_container(source)? == Some(FormatKind::Mp4),
        "expected hvc1 MP4"
    );
    let before = simple_movie(source)?;
    let streams = before["streams"].as_array().context("MP4 missing tracks")?;
    ensure!(
        streams.iter().all(|s| s["codec_type"] == "audio"
            || (s["codec_type"] == "video"
                && s["codec_tag_string"] == "hvc1"
                && s["disposition"]["attached_pic"] == 0))
            && before["chapters"].as_array().is_some_and(Vec::is_empty),
        "MP4 contains extra resources, cover art or chapters"
    );
    // The MOV muxer otherwise rescales low-frequency video clocks (e.g. 600 to 19200).
    let timescale = streams
        .iter()
        .find(|track| track["codec_type"] == "video")
        .and_then(|track| track["time_base"].as_str())
        .and_then(crate::ffprobe_json::track_timescale)
        .context("Invalid MP4 video time base")?;
    run(
        tool("ffmpeg")?
            .args(["-nostdin", "-v", "error", "-xerror", "-n", "-i"])
            .arg(source)
            .args(crate::metadata::movie_restore_mux_args(source))
            .args([
                "-map",
                "0",
                "-video_track_timescale",
                &timescale.to_string(),
                "-map_chapters",
                "0",
                "-c",
                "copy",
                "-fflags",
                "+bitexact",
                "-f",
                "mov",
            ])
            .arg(staged),
        "hvc1 packet copy into QuickTime MOV",
    )?;
    // MOV muxing normally relocates ItemList values into UserData and
    // overwrites the encoder attribution. Restore the original tag groups once.
    restore_mov_metadata(source, staged)?;
    ensure!(
        crate::ffprobe::hvc1_container(staged)? == Some(FormatKind::Mov),
        "missing hvc1 QuickTime output"
    );
    verify_stream_copy(source, staged, &before, hdr)?;
    let report = crate::metadata::preserve_filesystem_for_delivery(source, staged)?;
    ensure!(
        !matches!(report.timestamps, MetadataLayerOutcome::PartialAudit)
            && !matches!(report.xattr, MetadataLayerOutcome::PartialAudit),
        "MOV filesystem metadata incomplete"
    );
    crate::io_utils::sync_committed_file_and_parent(staged)?;
    crate::common_utils::calculate_blake3_hash(staged)
}

fn restore_mov_metadata(source: &Path, staged: &Path) -> Result<()> {
    let copyright = crate::metadata::MovieCopyright::prepare(source)?;
    let config = copyright
        .schema
        .as_ref()
        .map_or_else(|| Path::new(""), tempfile::NamedTempFile::path);
    let mut command = tool("exiftool")?;
    command
        .arg("-config")
        .arg(config)
        .arg("-overwrite_original");
    let mut copy = crate::ExiftoolBuilder::new();
    copy.args(copyright.clear_mirror())
        .tags_from_file(source)
        .args(["-ItemList:all", "-Keys:all", "-UserData:all"])
        .args(crate::metadata::QUICKTIME_TEXT_COPY)
        .args(&copyright.args)
        .args([
            "-QuickTime:CreateDate",
            "-QuickTime:ModifyDate",
            "-TrackCreateDate",
            "-TrackModifyDate",
            "-MediaCreateDate",
            "-MediaModifyDate",
        ]);
    let dest = crate::path_safety::exiftool_path_arg(staged);
    run(
        &mut copy.paths_command_with_prefix(command, std::iter::once(Path::new(&dest)))?,
        "MOV archival metadata transfer",
    )?;
    Ok(())
}

/// Check an existing MOV against its original without changing either file.
///
/// # Errors
/// Rejects unsupported inputs and unverifiable stream or timeline changes.
pub fn reverify_mov(source: &Path, output: &Path) -> Result<()> {
    if lossless_mov::source_format(source)?.is_some() {
        return lossless_mov::verify(source, output);
    }
    ensure!(
        crate::ffprobe::hvc1_container(source)? == Some(FormatKind::Mp4)
            && crate::ffprobe::hvc1_container(output)? == Some(FormatKind::Mov),
        "MOV custody requires an hvc1 MP4 source and hvc1 MOV delivery"
    );
    verify_stream_copy(source, output, &simple_movie(source)?, mov_hdr(source)?)
}

fn movie_packet_counts(path: &Path) -> Result<Vec<u64>> {
    let probe = run_tool(
        tool("ffprobe")?
            .args([
                "-v",
                "error",
                "-count_packets",
                "-show_entries",
                "stream=nb_read_packets",
                "-print_format",
                "json",
                "-i",
            ])
            .arg(path),
        "compressed movie packet count",
    )?;
    ensure!(
        probe.stderr.trim_ascii().is_empty(),
        "Movie packet count reported errors"
    );
    let data: serde_json::Value = serde_json::from_slice(&probe.stdout)?;
    data["streams"]
        .as_array()
        .context("Missing movie packet inventory")?
        .iter()
        .map(|track| {
            track["nb_read_packets"]
                .as_str()
                .and_then(|s| s.parse().ok())
                .filter(|&n| n > 0)
                .context("Missing movie packet count")
        })
        .collect()
}

fn verify_stream_copy(
    source: &Path,
    output: &Path,
    before: &serde_json::Value,
    hdr: bool,
) -> Result<()> {
    let after = simple_movie(output)?;
    verify_mov_tracks(before, &after)?;
    let hashes = tempfile::tempdir()?;
    let packets = movie_packet_counts(source)?;
    let mode = MovieHash::CopyPackets(&packets);
    if movie_frame_hash(source, hashes.path(), "source.hash", mode)?
        != movie_frame_hash(output, hashes.path(), "mov.hash", mode)?
    {
        return Err(mov_packet_difference(hashes.path())?.into());
    }
    if hdr {
        super::special_media::verify_delivery(source, output, false)?;
    } else {
        crate::ffprobe::verify_movie_timeline(source, output, before, &after)?;
    }
    crate::metadata::verify_remux_metadata(source, output)?;
    Ok(())
}

// Diagnostic only. Even a side-data-only difference can trim decoded audio.
fn mov_packet_difference(work: &Path) -> Result<KeepSource> {
    use std::io::BufRead;
    let mut a = BufReader::new(fs::File::open(work.join("source.hash"))?);
    let mut b = BufReader::new(fs::File::open(work.join("mov.hash"))?);
    let (mut left, mut right) = (String::new(), String::new());
    loop {
        left.clear();
        right.clear();
        let n = a.read_line(&mut left)?;
        let m = b.read_line(&mut right)?;
        if n == 0 || m == 0 {
            return Ok(KeepSource("MOV packet count or manifest differs"));
        }
        if left != right {
            if left.starts_with('#') || right.starts_with('#') {
                return Ok(KeepSource(
                    "MOV codec configuration or stream header differs",
                ));
            }
            let mut fields = right.trim_end().splitn(7, ',');
            let field = left
                .trim_end()
                .splitn(7, ',')
                .position(|s| Some(s) != fields.next());
            return Ok(KeepSource(match field {
                Some(0) => "MOV packet stream order differs",
                Some(1..=3) => "MOV packet timestamps or duration differ",
                Some(4..=5) => "MOV compressed packet bytes differ",
                _ => "MOV packet side data differs",
            }));
        }
    }
}

fn verify_mov_tracks(before: &serde_json::Value, after: &serde_json::Value) -> Result<()> {
    let source = before["streams"].as_array().context("MP4 missing tracks")?;
    let output = after["streams"].as_array().context("MOV missing tracks")?;
    ensure!(
        !source.is_empty() && source.len() == output.len(),
        KeepSource("MOV track count changed")
    );
    for (a, b) in source
        .iter()
        .zip(output)
        .chain(std::iter::once((&before["format"], &after["format"])))
    {
        for (key, value) in a.as_object().context("missing movie inventory")? {
            if matches!(
                key.as_str(),
                "tags" | "filename" | "size" | "bit_rate" | "max_bit_rate" | "probe_score"
            ) {
                continue;
            }
            if b.get(key) != Some(value) {
                return Err(anyhow::Error::new(KeepSource("MOV track property changed"))
                    .context(format!("MOV track property changed: {key}")));
            }
        }
        if let Some(tags) = a["tags"].as_object() {
            for (key, value) in tags {
                if !matches!(
                    key.as_str(),
                    "major_brand" | "compatible_brands" | "minor_version" | "vendor_id"
                ) {
                    ensure!(
                        b["tags"].get(key) == Some(value),
                        KeepSource("MOV metadata changed")
                    );
                }
            }
        }
    }
    Ok(())
}

fn simple_movie(source: &Path) -> Result<serde_json::Value> {
    let data = run(
        tool("ffprobe")?
            .args([
                "-v",
                "error",
                "-show_streams",
                "-show_chapters",
                "-show_format",
                "-print_format",
                "json",
                "-i",
            ])
            .arg(source),
        "movie stream inventory",
    )?;
    Ok(serde_json::from_str(&data)?)
}

#[derive(Clone, Copy)]
enum MovieHash<'a> {
    CopyPackets(&'a [u64]),
    VerifySamples(&'a crate::ffprobe::SampleCounts),
}

// Both tools may return success with identical truncated manifests. Validate
// every decoded stream against the independent timeline before comparing hashes.
fn movie_digest(mut manifest: impl std::io::BufRead, mode: MovieHash<'_>) -> Result<blake3::Hash> {
    use std::io::{BufRead, Read};

    let mut hash = blake3::Hasher::new();
    let mut pictures = 0_u64;
    let mut last_pts = None;
    let mut totals = match mode {
        MovieHash::VerifySamples(counts) => vec![0_u64; counts.audio.len()],
        MovieHash::CopyPackets(packets) => vec![0_u64; packets.len()],
    };
    let mut line = String::new();
    let mut has_data = false;
    loop {
        line.clear();
        if manifest.by_ref().take(8193).read_line(&mut line)? == 0 {
            break;
        }
        ensure!(
            line.len() <= 8192 && line.ends_with('\n'),
            "Incomplete movie hash record"
        );
        hash.update(line.as_bytes());
        if line.starts_with('#') {
            continue;
        }
        let mut fields = line.splitn(7, ',').map(str::trim);
        let stream = fields
            .next()
            .context("Missing stream index")?
            .parse::<usize>()?;
        let pts = fields.nth(1).context("Missing movie timestamp")?;
        let size = fields
            .nth(1)
            .context("Missing movie sample size")?
            .parse::<u64>()?;
        let digest = fields.next().unwrap_or_default();
        ensure!(
            digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
            "Invalid movie sample hash"
        );
        has_data |= size > 0;
        if matches!(mode, MovieHash::CopyPackets(_)) {
            // Compressed packets can contain multiple frames, or none.
            *totals
                .get_mut(stream)
                .context("Unexpected movie packet stream")? += 1;
            continue;
        }
        ensure!(size > 0, "Empty decoded movie sample");
        if stream == 0 {
            let timestamp = pts.parse::<i64>()?;
            ensure!(
                last_pts.is_none_or(|last| last < timestamp),
                "Repeated or reversed movie timestamp"
            );
            last_pts = Some(timestamp);
            pictures += 1;
        } else {
            // The decoder is mapped to interleaved pcm_s32le below.
            ensure!(size.is_multiple_of(4), "Incomplete PCM sample");
            let samples = totals
                .get_mut(stream - 1)
                .context("Unexpected movie sample stream")?;
            *samples = samples
                .checked_add(size / 4)
                .context("Movie sample count overflow")?;
        }
    }
    ensure!(has_data, "Empty movie hash manifest");
    match mode {
        MovieHash::VerifySamples(counts) => {
            ensure!(
                pictures > 0 && pictures == counts.pictures,
                "Incomplete movie samples: expected {} pictures, got {pictures}",
                counts.pictures
            );
            ensure!(totals == counts.audio, "Incomplete decoded audio samples");
        }
        MovieHash::CopyPackets(packets) => ensure!(totals == packets, "Incomplete movie packets"),
    }
    Ok(hash.finalize())
}

fn verify_decoded_movie(
    source: &Path,
    output: &Path,
    before: &serde_json::Value,
    after: &serde_json::Value,
) -> Result<()> {
    let counts = crate::ffprobe::verify_movie_timeline(source, output, before, after)?;
    let mode = MovieHash::VerifySamples(&counts);
    let work = tempfile::tempdir()?;
    ensure!(
        movie_frame_hash(source, work.path(), "input.hash", mode)?
            == movie_frame_hash(output, work.path(), "encoded.hash", mode)?,
        crate::UnifiedError::analysis_error(
            "Decoded samples or frame timing changed. Original retained"
        )
    );
    Ok(())
}

fn movie_frame_hash(
    path: &Path,
    work: &Path,
    name: &str,
    mode: MovieHash<'_>,
) -> Result<blake3::Hash> {
    let packet_copy = matches!(mode, MovieHash::CopyPackets(_));
    let hashes = work.join(name);
    let proof = run_tool(
        tool("ffmpeg")?
            .args(["-nostdin", "-v", "error", "-xerror", "-copyts", "-i"])
            .arg(path)
            .args(if packet_copy {
                &["-map", "0", "-c", "copy"][..]
            } else {
                &[
                    "-map",
                    "0:v",
                    "-map",
                    "0:a?",
                    "-c:v",
                    "rawvideo",
                    "-c:a",
                    "pcm_s32le",
                    // The default constant-rate clock can round adjacent VFR pictures
                    // to one timestamp. The probe verifies exact rational times.
                    "-enc_time_base:v",
                    "1/1000000",
                    "-fps_mode",
                    "passthrough",
                ][..]
            })
            .args([
                "-abort_on",
                "empty_output_stream",
                "-f",
                "framehash",
                "-hash",
                "sha256",
            ])
            .arg(&hashes),
        if packet_copy {
            "compressed movie packets and timing"
        } else {
            "decoded movie samples and timing"
        },
    )?;
    ensure!(
        proof.stderr.trim_ascii().is_empty(),
        "Movie hash tool reported decoding or muxing errors"
    );
    movie_digest(BufReader::new(fs::File::open(hashes)?), mode)
}

#[derive(Debug)]
struct KeepSource(&'static str);

impl std::fmt::Display for KeepSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for KeepSource {}

/// Publish a sibling or designated local copy only if it is strictly smaller and verified.
/// The source is always retained. Returns false for an occupied name or non-smaller result.
pub fn deliver_local(source: &Path, output: &Path, target: Target) -> Result<bool> {
    match deliver_verified(source, output, target) {
        Err(error) if error.is::<KeepSource>() => {
            tracing::info!(%error, "VID format cannot preserve this input; original retained");
            Ok(false)
        }
        result => result,
    }
}

fn deliver_verified(source: &Path, output: &Path, target: Target) -> Result<bool> {
    if let Some(reason) = super::special_media::original_only(source)? {
        return Err(KeepSource(reason).into());
    }
    if target == Target::ExistingAvif {
        let work = tempfile::tempdir()?;
        avif_timeline(source, work.path(), false)?;
        return Ok(false);
    }
    if output.try_exists()? {
        return Ok(false);
    }
    ensure!(
        crate::metadata::find_aae_sidecar(source)?.is_none()
            && crate::metadata::find_xmp_sidecar(source)?.is_none(),
        "standalone VID conversion cannot prove companion metadata"
    );
    ensure!(
        !crate::live_photo::LivePhotoScan::default().is_live(source)?,
        "paired Live Photo requires both resources"
    );
    let _uncached = crate::common_utils::UncachedVerificationScope::new()?;
    let source_hash = crate::common_utils::calculate_blake3_hash(source)?;
    let work = tempfile::tempdir()?;
    let candidate = work
        .path()
        .join(format!("candidate.{}", target.extension()));
    let timeline = if target == Target::Av1 {
        let inventory = simple_movie(source)?;
        let streams = inventory["streams"]
            .as_array()
            .context("missing MOV streams")?;
        ensure!(
            streams
                .iter()
                .filter(|s| s["codec_type"] == "video")
                .count()
                == 1
                && streams.iter().all(|s| {
                    s["codec_type"] == "audio"
                        || (s["codec_type"] == "video"
                            && s["codec_name"] == "hevc"
                            && s["pix_fmt"] == "yuv420p"
                            && s.get("side_data_list").is_none())
                })
                && inventory["chapters"].as_array().is_some_and(Vec::is_empty),
            "movie contains tracks or display metadata requiring additional preservation"
        );
        run(
            tool("ffmpeg")?
                .args(["-nostdin", "-v", "error", "-xerror", "-i"])
                .arg(source)
                .args([
                    "-map",
                    "0",
                    "-map_metadata",
                    "0",
                    "-c",
                    "copy",
                    "-c:v",
                    "libaom-av1",
                    "-cpu-used",
                    "6",
                    "-threads",
                    "2",
                    "-crf",
                    "0",
                    "-b:v",
                    "0",
                    "-fps_mode",
                    "passthrough",
                    "-movflags",
                    "+faststart",
                ])
                .args(crate::metadata::quicktime_mux_args(source, &candidate))
                .arg(&candidate),
            "lossless AV1 video encoding",
        )?;
        None
    } else {
        Some(encode_animation(source, &candidate, target, work.path())?)
    };
    let report = crate::metadata::preserve_for_delivery(source, &candidate)?;
    ensure!(
        ![report.exif, report.timestamps, report.xattr]
            .iter()
            .any(|layer| matches!(
                layer,
                crate::metadata::MetadataLayerOutcome::PartialAudit
                    | crate::metadata::MetadataLayerOutcome::SkippedNoTool
            )),
        "VID metadata copy was incomplete"
    );
    if fs::metadata(&candidate)?.len() >= fs::metadata(source)?.len() {
        return Ok(false);
    }
    crate::metadata::verify_output_embedded_metadata(
        source,
        &candidate,
        crate::metadata::MetadataOutputPolicy::PreserveSource,
    )?;
    if let Some(timeline) = timeline {
        verify_animation(&timeline, &candidate, target, work.path())?;
    } else {
        let a = simple_movie(source)?;
        let b = simple_movie(&candidate)?;
        let streams = b["streams"]
            .as_array()
            .context("missing AV1 output streams")?;
        ensure!(
            a["streams"]
                .as_array()
                .is_some_and(|s| s.len() == streams.len()),
            "AV1 stream count changed"
        );
        for (before, after) in a["streams"]
            .as_array()
            .context("missing MOV streams")?
            .iter()
            .zip(streams)
        {
            let video = before["codec_type"] == "video";
            ensure!(
                if video {
                    after["codec_name"] == "av1"
                } else {
                    after["codec_name"] == before["codec_name"]
                },
                "output codec mismatch"
            );
            for k in [
                "codec_type",
                "pix_fmt",
                "width",
                "height",
                "sample_aspect_ratio",
                "color_range",
                "color_space",
                "color_transfer",
                "color_primaries",
                "channels",
                "channel_layout",
                "sample_rate",
                "disposition",
                "side_data_list",
            ] {
                ensure!(
                    before.get(k) == after.get(k),
                    "movie display or audio attribute {k} changed"
                );
            }
        }
        // Framehash protects decoded samples, but carries no per-frame
        // color, field-order or dynamic metadata evidence.
        verify_decoded_movie(source, &candidate, &a, &b)?;
    }
    ensure!(
        crate::common_utils::calculate_blake3_hash(source)? == source_hash,
        "VID source changed during verification"
    );
    let parent = output.parent().context("missing output parent")?;
    let root = output.ancestors().last().context("missing output root")?;
    crate::pipeline::verification::validate_no_symlink_components(root, output.strip_prefix(root)?)
        .map_err(anyhow::Error::msg)?;
    fs::create_dir_all(parent)?;
    let mut staged = tempfile::NamedTempFile::new_in(parent)?;
    let mut input = fs::File::open(&candidate)?;
    std::io::copy(&mut input, staged.as_file_mut())?;
    staged.as_file().sync_all()?;
    let report = crate::metadata::preserve_filesystem_for_delivery(source, staged.path())?;
    ensure!(
        ![report.exif, report.timestamps, report.xattr]
            .iter()
            .any(|layer| matches!(
                layer,
                crate::metadata::MetadataLayerOutcome::PartialAudit
                    | crate::metadata::MetadataLayerOutcome::SkippedNoTool
            )),
        "VID publication metadata incomplete"
    );
    ensure!(
        crate::common_utils::calculate_blake3_hash(staged.path())?
            == crate::common_utils::calculate_blake3_hash(&candidate)?,
        "VID final output changed during copy"
    );
    match staged.persist_noclobber(output) {
        Ok(_) => Ok(true),
        Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
        Err(e) => Err(e.into()),
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use image::codecs::gif::{GifEncoder, Repeat};

    #[test]
    fn sample_manifest_requires_the_whole_display_timeline() -> Result<()> {
        let header = "#format: frame checksums\n";
        let first = format!("0, 0, 0, 1, 64, {}\n", "a".repeat(64));
        let second = format!("0, 1, 1, 1, 64, {}\n", "b".repeat(64));
        let audio = format!("1, 0, 0, 24, 96, {}\n", "c".repeat(64));
        let complete = format!("{header}{first}{audio}{second}");
        let check = |s: &str, pictures: u64, samples: &[u64]| {
            movie_digest(
                s.as_bytes(),
                MovieHash::VerifySamples(&crate::ffprobe::SampleCounts {
                    pictures,
                    continuous_video: true,
                    audio: samples.to_vec(),
                }),
            )
        };
        assert_eq!(
            check(&complete, 2, &[24])?,
            blake3::hash(complete.as_bytes())
        );
        assert!(check(&complete, 2, &[]).is_err());
        assert!(check(&complete, 3, &[24]).is_err());
        assert!(check(&complete, 2, &[24, 24]).is_err());
        assert!(check(&complete, 2, &[48]).is_err());
        let pair = format!("{complete}{}", audio.replacen("1,", "2,", 1));
        assert!(check(&pair, 2, &[24, 24]).is_ok());
        assert!(check(&pair, 2, &[24, 25]).is_err());
        assert!(check(header, 1, &[]).is_err());
        assert!(check(&first, 1, &[24]).is_err());
        assert!(check(&first, 2, &[]).is_err());
        assert!(check(&first.repeat(2), 2, &[]).is_err());
        assert!(check(first.trim_end(), 1, &[]).is_err());
        assert!(check("0, 0, 0, 1, 64, ab\n", 1, &[]).is_err());
        assert!(movie_digest(header.as_bytes(), MovieHash::CopyPackets(&[1])).is_err());
        assert!(movie_digest(first.repeat(2).as_bytes(), MovieHash::CopyPackets(&[2])).is_ok());
        assert!(movie_digest(first.as_bytes(), MovieHash::CopyPackets(&[2])).is_err());
        assert!(movie_digest(first.as_bytes(), MovieHash::CopyPackets(&[1, 1])).is_err());
        Ok(())
    }

    #[test]
    fn mov_packet_diagnostics_distinguish_side_data_from_sample_loss() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let packet = "1, 60544, 60544, 736, 216, synthetic";
        fs::write(dir.path().join("source.hash"), format!("{packet}\n"))?;
        let output = dir.path().join("mov.hash");
        for (line, reason) in [
            (format!("{packet}, S=1, 10, padding"), "side data"),
            (packet.replace("736", "1024"), "duration"),
            (packet.replace("synthetic", "other"), "compressed"),
        ] {
            fs::write(&output, format!("{line}\n"))?;
            let diagnostic = mov_packet_difference(dir.path())?;
            assert!(diagnostic.0.contains(reason));
            assert!(!diagnostic.0.contains("synthetic"));
        }
        Ok(())
    }

    #[test]
    fn quicktime_mux_preserves_one_copy_per_source_tag_group() -> Result<()> {
        if !crate::ExiftoolBuilder::check_available() || tool("ffmpeg").is_err() {
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("movie.bin");
        run(
            tool("ffmpeg")?
                .args([
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=64x64:r=2:d=1",
                ])
                .args(["-c:v", "mpeg4", "-metadata", "comment=original"])
                .args(["-metadata", "date=2000", "-metadata", "description=summary"])
                .args(["-metadata", "title=title", "-f", "mp4"])
                .arg(&source),
            "synthetic movie tags",
        )?;
        for copies in [1, 3] {
            if copies == 3 {
                run(
                    tool("exiftool")?
                        .args(["-config", "", "-overwrite_original"])
                        .args(["-UserData:Comment=other", "-Keys:Comment=original"])
                        .arg(&source),
                    "multiple original comment groups",
                )?;
            }
            let output = dir.path().join(format!("result{copies}.MOV"));
            run(
                tool("ffmpeg")?
                    .args(["-v", "error", "-i"])
                    .arg(&source)
                    .args(["-map", "0", "-c", "copy"])
                    .args(crate::metadata::quicktime_mux_args(&source, &output))
                    .arg(&output),
                "QuickTime mux",
            )?;
            crate::metadata::preserve_internal(&source, &output)?;
            crate::metadata::verify_output_embedded_metadata(
                &source,
                &output,
                crate::metadata::MetadataOutputPolicy::Preserve,
            )?;
            let tags = simple_movie(&output)?;
            assert_eq!(tags["format"]["tags"]["description"], "summary");
            assert_eq!(tags["format"]["tags"]["date"], "2000");
            let text = run(
                tool("exiftool")?
                    .args([
                        "-config",
                        "",
                        "-s3",
                        "-a",
                        "-Comment",
                        "-UserData:UserData_des",
                    ])
                    .args([
                        "-Keys:MajorBrand",
                        "-Keys:MinorVersion",
                        "-Keys:CompatibleBrands",
                    ])
                    .arg(&output),
                "count physical metadata tags",
            )?;
            assert_eq!(text.lines().count(), copies);
        }
        Ok(())
    }

    #[test]
    fn quicktime_mux_keeps_custom_mdta_names_and_values() -> Result<()> {
        if !crate::ExiftoolBuilder::check_available() || tool("ffmpeg").is_err() {
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("disguised.bin");
        run(
            tool("ffmpeg")?
                .args([
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=64x64:r=2:d=1",
                ])
                .args(["-c:v", "mpeg4", "-movflags", "+use_metadata_tags"])
                .args(["-metadata", r#"aigc_info={"source":"synthetic"}"#])
                .args([
                    "-metadata",
                    "vid_md5=000123abc",
                    "-metadata",
                    "comment=unique",
                ])
                .args(["-f", "mp4"])
                .arg(&source),
            "synthetic custom movie keys",
        )?;
        let output = dir.path().join("result.mov");
        let args = crate::metadata::quicktime_mux_args(&source, &output);
        assert_eq!(args, crate::metadata::movie_restore_mux_args(&source));
        assert!(
            !args
                .iter()
                .any(|a| a.contains("synthetic") || a.contains("000123abc"))
        );
        run(
            tool("ffmpeg")?
                .args(["-v", "error", "-i"])
                .arg(&source)
                .args(["-map", "0", "-c", "copy"])
                .args(args)
                .arg(&output),
            "custom QuickTime key transfer",
        )?;
        crate::metadata::preserve_internal(&source, &output)?;
        crate::metadata::verify_output_embedded_metadata(
            &source,
            &output,
            crate::metadata::MetadataOutputPolicy::Preserve,
        )?;
        let tags = &simple_movie(&output)?["format"]["tags"];
        assert_eq!(tags["aigc_info"], r#"{"source":"synthetic"}"#);
        assert_eq!(tags["vid_md5"], "000123abc");
        let mut changed = fs::read(&output)?;
        let pos = changed
            .windows(9)
            .position(|w| w == b"000123abc")
            .context("missing synthetic value")?;
        changed[pos] = b'1';
        fs::write(&output, changed)?;
        assert!(crate::metadata::verify_remux_metadata(&source, &output).is_err());
        Ok(())
    }

    #[test]
    fn hvc1_mov_preference_copies_all_packets_and_preserves_metadata() -> Result<()> {
        use crate::conversion_types::{
            ConfigFlags, ConversionConfig, SelectedCodec, TargetVideoFormat,
        };
        if !crate::ExiftoolBuilder::check_available() || tool("ffmpeg").is_err() {
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("disguised.bin");
        let mov = dir.path().join("result.mov");
        run(
            tool("ffmpeg")?
                .args([
                    "-nostdin",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=160x96:rate=25:duration=1",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=1220:duration=1:sample_rate=48000",
                    "-threads",
                    "1",
                    "-c:v",
                    "libx265",
                    "-x265-params",
                    "pools=1:frame-threads=1",
                    "-tag:v",
                    "hvc1",
                    "-c:a",
                    "aac",
                    "-metadata",
                    "title=synthetic",
                    "-metadata",
                    "description=synthetic description",
                    "-video_track_timescale",
                    "600",
                    "-metadata",
                    "creation_time=2021-11-09T06:00:00Z",
                    "-f",
                    "mp4",
                ])
                .arg(&input),
            "synthetic hvc1 MP4",
        )?;
        let source = crate::common_utils::calculate_blake3_hash(&input)?;
        let hash = remux_hvc1(&input, &mov, None)?;
        reverify_mov(&input, &mov)?;
        assert!(reverify_mov(&mov, &input).is_err());
        assert_ne!(source, hash);
        assert_eq!(crate::common_utils::calculate_blake3_hash(&input)?, source);
        assert_eq!(
            crate::ffprobe::validate_hvc1_video(&mov)?,
            Some(FormatKind::Mov)
        );
        let delivered = simple_movie(&mov)?;
        let original = simple_movie(&input)?;
        assert_eq!(original["streams"][0]["time_base"], "1/600");
        assert_eq!(delivered["streams"][0]["time_base"], "1/600");
        assert_eq!(
            original["format"]["tags"]["description"],
            "synthetic description"
        );
        assert_eq!(
            delivered["format"]["tags"]["description"],
            "synthetic description"
        );
        let mut changed = delivered.clone();
        changed["streams"][1]["sample_rate"] = "44100".into();
        assert!(verify_mov_tracks(&original, &changed).is_err_and(|e| e.is::<KeepSource>()));
        for key in ["title", "description"] {
            let mut drift = delivered.clone();
            drift["format"]["tags"][key] = "changed".into();
            assert!(verify_mov_tracks(&original, &drift).is_err());
        }
        for (codec, flags, target, reason) in [
            (
                SelectedCodec::Hevc,
                ConfigFlags::APPLE_COMPAT,
                TargetVideoFormat::HevcMov,
                advanced::REMUX,
            ),
            (
                SelectedCodec::Av1,
                ConfigFlags::empty(),
                TargetVideoFormat::HevcMp4,
                advanced::ORIGINAL,
            ),
        ] {
            let config = ConversionConfig {
                output_dir: Some(dir.path().join(codec.as_str())),
                codec,
                flags,
                ..Default::default()
            };
            let result = advanced::deliver(&input, &config, FormatKind::Mp4, false)?
                .context("Missing advanced hvc1 delivery")?;
            assert_eq!(result.strategy.target, target);
            assert_eq!(result.strategy.reason, reason);
            if target == TargetVideoFormat::HevcMov {
                reverify_mov(&input, Path::new(&result.output_path))?;
            } else {
                assert_eq!(result.blake3.as_deref(), Some(source.as_str()));
            }
        }
        let held = dir.path().join("held.mov");
        assert!(prepare_hvc1_mov(&mov, &hash, &held, None)?.is_none());
        assert!(!held.exists());
        Ok(())
    }

    fn synthetic_apng(alpha: u8) -> Result<Vec<u8>> {
        apng_at_depth(alpha, 8)
    }

    pub(super) fn apng_at_depth(alpha: u8, depth: u8) -> Result<Vec<u8>> {
        apng_with_default(alpha, depth, None, 3)
    }

    pub(in crate::image) fn apng_with_default(
        alpha: u8,
        depth: u8,
        poster: Option<[u8; 4]>,
        plays: u8,
    ) -> Result<Vec<u8>> {
        use flate2::write::ZlibEncoder;
        use std::io::Write as _;
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut chunk = |kind: &[u8; 4], data: &[u8]| -> Result<()> {
            let mut crc = crc32fast::Hasher::new();
            crc.update(kind);
            crc.update(data);
            bytes.extend_from_slice(&u32::try_from(data.len())?.to_be_bytes());
            bytes.extend_from_slice(kind);
            bytes.extend_from_slice(data);
            bytes.extend_from_slice(&crc.finalize().to_be_bytes());
            Ok(())
        };
        let mut header = [0_u8; 13];
        header[..4].copy_from_slice(&64_u32.to_be_bytes());
        header[4..8].copy_from_slice(&64_u32.to_be_bytes());
        header[8..10].copy_from_slice(&[depth, 6]);
        chunk(b"IHDR", &header)?;
        let mut control = [0_u8; 8];
        control[3] = 2;
        control[7] = plays;
        chunk(b"acTL", &control)?;
        let pixels = |color: [u8; 4]| -> Result<Vec<u8>> {
            let mut encoder = ZlibEncoder::new(Vec::new(), flate2::Compression::none());
            let row = if depth == 16 {
                color
                    .into_iter()
                    .flat_map(|c| [c, c])
                    .collect::<Vec<_>>()
                    .repeat(64)
            } else {
                color.repeat(64)
            };
            for _ in 0..64 {
                encoder.write_all(&[0])?;
                encoder.write_all(&row)?;
            }
            Ok(encoder.finish()?)
        };
        if let Some(default) = poster {
            chunk(b"IDAT", &pixels(default)?)?;
        }
        let mut seq = 0_u32;
        for color in [[255, 0, 0, 255], [0, 64, 200, alpha]] {
            let mut control = [0_u8; 26];
            control[..4].copy_from_slice(&seq.to_be_bytes());
            control[4..8].copy_from_slice(&64_u32.to_be_bytes());
            control[8..12].copy_from_slice(&64_u32.to_be_bytes());
            control[20..24].copy_from_slice(&[0, 7, 0, 100]);
            chunk(b"fcTL", &control)?;
            seq += 1;
            if seq == 1 && poster.is_none() {
                chunk(b"IDAT", &pixels(color)?)?;
            } else {
                let mut data = seq.to_be_bytes().to_vec();
                data.extend(pixels(color)?);
                chunk(b"fdAT", &data)?;
                seq += 1;
            }
        }
        chunk(b"IEND", &[])?;
        Ok(bytes)
    }

    #[test]
    fn apng_repack_preserves_display_declarations_that_flat_frames_omit() -> Result<()> {
        use crate::image::special_media;
        let work = tempfile::tempdir()?;
        let source = work.path().join("sample.png");
        let plain = apng_with_default(255, 8, None, 0)?;
        fs::write(&source, &plain)?;
        let gif = work.path().join("playback.gif");
        assert!(deliver_local(&source, &gif, Target::Gif)?);
        special_media::verify_delivery(&source, &gif, false)?;
        assert_eq!(fs::read(&gif)?[12], 0); // GIF has no declared pixel aspect ratio.

        for (kind, value) in [
            (b"pHYs", &[0, 0, 0, 2, 0, 0, 0, 1, 0][..]),
            (b"pHYs", &[0, 0, 14, 196, 0, 0, 14, 196, 1]),
            (b"sRGB", &[2]),
            (b"sBIT", &[7, 7, 7, 8]),
            (b"bKGD", &[0, 1, 0, 2, 0, 3]),
        ] {
            let mut bytes = plain[..33].to_vec();
            bytes.extend_from_slice(&u32::try_from(value.len())?.to_be_bytes());
            bytes.extend_from_slice(kind);
            bytes.extend_from_slice(value);
            bytes.extend_from_slice(&crc32fast::hash(&bytes[37..]).to_be_bytes());
            bytes.extend_from_slice(&plain[33..]);
            fs::write(&source, &bytes)?;
            assert!(special_media::verify_delivery(&source, &gif, false).is_err());
            assert!(special_media::require_verified_replacement(&source, &gif).is_err());
            assert!(flat_animation_retention(&source)?.is_some());
            assert!(special_media::original_only(&source)?.is_none());
            let dir = tempfile::tempdir_in(work.path())?;
            for format in [Target::Gif, Target::Avif] {
                assert_eq!(target(&source, format == Target::Avif)?, None);
                let file = dir.path().join(format!("out.{}", format.extension()));
                assert!(!deliver_local(&source, &file, format)?);
                assert!(!file.exists());
            }
            let packed = dir.path().join("packed.png");
            assert!(apng::optimize(&source, &packed)?);
            special_media::verify_delivery(&source, &packed, false)?;
            fs::write(&source, &plain)?;
            assert!(special_media::verify_delivery(&source, &packed, false).is_err());
        }
        Ok(())
    }

    #[test]
    fn apng_repack_separate_default_is_not_a_playback_sample() -> Result<()> {
        use crate::image::special_media;
        let dir = tempfile::tempdir_in(std::env::temp_dir().canonicalize()?)?;
        let input = dir.path().join("source.bin");
        let common = dir.path().join("common.gif");
        // The default image participates here, so this conversion remains valid.
        fs::write(&input, apng_with_default(255, 8, None, 0)?)?;
        let expected = encode_animation(&input, &common, Target::Gif, dir.path())?;
        verify_animation(&expected, &common, Target::Gif, dir.path())?;
        special_media::verify_delivery(&input, &common, false)?;
        assert_eq!(flat_animation_playback(&input)?.gif_delay_ms(), Some(70));

        let participating = dir.path().join("participating.png");
        assert!(apng::optimize(&input, &participating)?);
        let blue = dir.path().join("blue.png");
        // Same playback, different posters. The last one is pixel-identical
        // to frame zero but has a distinct role in the source container.
        for poster in [[0, 0, 255, 255], [0, 0, 0, 0], [255, 0, 0, 255]] {
            let source = apng_with_default(255, 8, Some(poster), 0)?;
            fs::write(&input, &source)?;
            assert!(special_media::original_only(&input)?.is_none());
            assert!(special_media::verify_delivery(&input, &participating, false).is_err());
            if poster == [0, 0, 255, 255] {
                assert!(apng::optimize(&input, &blue)?);
                special_media::verify_delivery(&input, &blue, false)?;
            } else {
                assert!(special_media::verify_delivery(&input, &blue, false).is_err());
            }
            assert!(special_media::verify_delivery(&input, &common, false).is_err());
            assert!(special_media::require_verified_replacement(&input, &common).is_err());
            assert!(crate::image_formats::original_archive_reason(&input)?.is_some());
            assert!(special_media::jxl_retention(&input)?.is_some());
            assert!(flat_animation_retention(&input)?.is_some_and(|s| s.contains("default image")));
            for target_kind in [Target::Gif, Target::Avif] {
                assert_eq!(target(&input, target_kind == Target::Avif)?, None);
                let work = tempfile::tempdir_in(dir.path())?;
                let file = work.path().join(format!("out.{}", target_kind.extension()));
                let err = encode_animation(&input, &file, target_kind, work.path())
                    .err()
                    .context("unexpected flat candidate")?;
                assert!(err.is::<KeepSource>());
                assert!(fs::read_dir(work.path())?.next().is_none());
                assert!(!deliver_local(&input, &file, target_kind)?);
                assert!(!file.exists());
            }
            assert_eq!(fs::read(&input)?, source);
        }
        Ok(())
    }

    #[test]
    fn apng_repack_checks_the_default_canvas_only_if_it_participates() -> Result<()> {
        use crate::image::png_validation::parse_apng_animation;
        for poster in [None, Some([0, 0, 255, 255])] {
            let data = apng_with_default(255, 8, poster, 0)?;
            for (start, value) in [(4, 63_u32), (8, 63)] {
                let mut bytes = data.clone();
                let tag = bytes
                    .windows(4)
                    .position(|tag| tag == b"fcTL")
                    .context("no fcTL")?;
                bytes[tag + 4 + start..tag + 8 + start].copy_from_slice(&value.to_be_bytes());
                let crc = crc32fast::hash(&bytes[tag..tag + 30]);
                bytes[tag + 30..tag + 34].copy_from_slice(&crc.to_be_bytes());
                // This tests only structural validation, before decompressing scanlines.
                assert_eq!(parse_apng_animation(&bytes).is_ok(), poster.is_some());
            }
        }
        Ok(())
    }

    #[test]
    fn special_media_16bit_apng_preservation_never_rewrites_frames_for_sidecar() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let input = temp.path().join("still.png");
        let output = temp.path().join("out");
        let data = apng_at_depth(255, 16)?;
        fs::write(&input, &data)?;
        let xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Label="Synthetic"/></rdf:RDF></x:xmpmeta>"#;
        fs::write(input.with_extension("xmp"), xmp)?;
        assert!(flat_animation_retention(&input)?.is_some_and(|s| s.contains("bit depth")));
        let dst = crate::smart_copy_with_structure(&input, &output, Some(temp.path()), false)?;
        assert_eq!(fs::read(dst)?, data);
        assert_eq!(fs::read(output.join("still.xmp"))?, xmp);
        Ok(())
    }

    #[test]
    fn flat_gif_delivery_rechecks_composited_canvas_and_frame_order() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("source.png");
        let output = dir.path().join("delivery.gif");
        fs::write(&input, apng_with_default(255, 8, None, 0)?)?;
        let red = [255, 0, 0, 255];
        let blue = [0, 64, 200, 255];
        for (width, colors, accept) in [
            (64, [red, blue], true),
            (64, [[254, 1, 1, 255], [0, 65, 200, 255]], true),
            (32, [red, blue], false),
            (64, [blue, red], false),
            (64, [[0; 4], blue], false),
        ] {
            let mut gif = GifEncoder::new(fs::File::create(&output)?);
            gif.set_repeat(Repeat::Infinite)?;
            for color in colors {
                gif.encode_frame(image::Frame::from_parts(
                    image::RgbaImage::from_pixel(width, 64, image::Rgba(color)),
                    0,
                    0,
                    image::Delay::from_millis(70),
                ))?;
            }
            drop(gif);
            assert_eq!(
                super::super::special_media::verify_delivery(&input, &output, false).is_ok(),
                accept,
                "{width} x 64, {colors:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn gif_display_controls_are_not_timed_rasters() -> Result<()> {
        use super::super::special_media;
        let work = tempfile::tempdir()?;
        let png = work.path().join("source.png");
        fs::write(&png, apng_with_default(255, 8, None, 0)?)?;
        let plain = work.path().join("timed.gif");
        let mut bytes = Vec::new();
        {
            let mut gif = GifEncoder::new(&mut bytes);
            gif.set_repeat(Repeat::Infinite)?;
            for color in [[255, 0, 0, 255], [0, 64, 200, 255]] {
                gif.encode_frame(image::Frame::from_parts(
                    image::RgbaImage::from_pixel(64, 64, image::Rgba(color)),
                    0,
                    0,
                    image::Delay::from_millis(70),
                ))?;
            }
        }
        fs::write(&plain, &bytes)?;
        assert_eq!(target(&plain, true)?, Some(Target::Avif));
        special_media::verify_delivery(&png, &plain, false)?;
        let interactive = work.path().join("control.gif");
        for par in [0, 49, 17, 113] {
            let mut altered = bytes.clone();
            altered[12] = par;
            fs::write(&interactive, &altered)?;
            let ordinary = matches!(par, 0 | 49);
            assert_eq!(target(&interactive, true)?.is_some(), ordinary);
            assert_eq!(
                special_media::verify_delivery(&png, &interactive, false).is_ok(),
                ordinary
            );
            assert_eq!(
                special_media::require_verified_replacement(&interactive, &png).is_ok(),
                ordinary
            );
        }
        for block in [
            &b"\x21\x01\x0c\0\0\0\0\x20\0\x10\0\x08\x08\x01\0\x04Test\0"[..],
            b"\x21\xff\x0bABCDEFGHIJK\x05Hello\0",
        ] {
            let mut altered = bytes.clone();
            let offset = altered
                .windows(3)
                .position(|b| b == b"\x21\xf9\x04")
                .context("no control")?;
            altered.splice(offset..offset, block.iter().copied());
            fs::write(&interactive, &altered)?;
            assert!(target(&interactive, true)?.is_none());
            assert!(special_media::require_verified_replacement(&interactive, &png).is_err());
            assert!(!deliver_local(
                &interactive,
                &work.path().join("flat.avif"),
                Target::Avif
            )?);
        }
        let controls: Vec<_> = bytes
            .windows(3)
            .enumerate()
            .filter_map(|(index, w)| (w == b"\x21\xf9\x04").then_some(index))
            .collect();
        assert_eq!(controls.len(), 2);
        for index in controls {
            let mut altered = bytes.clone();
            altered[index + 3] |= 2;
            fs::write(&interactive, &altered)?;
            assert!(
                crate::media_meta_utils::scan_gif_headers(&interactive)?.needs_original_container
            );
            assert!(special_media::verify_delivery(&png, &interactive, false).is_err());
            assert!(target(&interactive, true)?.is_none());
            let output = work.path().join("result.avif");
            assert!(!deliver_local(&interactive, &output, Target::Avif)?);
            assert!(!output.exists());
            assert!(special_media::require_verified_replacement(&interactive, &png).is_err());
            assert_eq!(fs::read(&interactive)?, altered);
        }
        Ok(())
    }

    #[test]
    fn flat_animation_preserves_alpha_finite_loops_and_variable_delays() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("input");
        fs::write(&input, synthetic_apng(128)?)?;
        assert!(flat_animation_retention(&input)?.is_some_and(|s| s.contains("transparency")));
        let mut bytes = synthetic_apng(255)?;
        fs::write(&input, &bytes)?;
        assert!(flat_animation_retention(&input)?.is_some_and(|s| s.contains("loop count")));
        // Infinite repeats and constant delays are eligible for the flat encoder.
        bytes[45..49].fill(0);
        let crc = crc32fast::hash(&bytes[37..49]);
        bytes[49..53].copy_from_slice(&crc.to_be_bytes());
        fs::write(&input, &bytes)?;
        let playback = flat_animation_playback(&input)?;
        assert_eq!(playback.gif_delay_ms(), Some(70));
        let output = dir.path().join("delivery.gif");
        for (repeat, delays, expected) in [
            (Repeat::Infinite, vec![70, 70], true),
            (Repeat::Finite(1), vec![70, 70], false),
            (Repeat::Infinite, vec![80, 60], false),
            (Repeat::Infinite, vec![70, 70, 70], false),
        ] {
            let mut gif = GifEncoder::new(fs::File::create(&output)?);
            gif.set_repeat(repeat)?;
            for (color, delay) in (1_u8..).zip(delays) {
                gif.encode_frame(image::Frame::from_parts(
                    image::RgbaImage::from_pixel(64, 64, image::Rgba([color * 60, 0, 0, 255])),
                    0,
                    0,
                    image::Delay::from_millis(delay),
                ))?;
            }
            drop(gif);
            assert_eq!(
                checked_flat_animation(&input, Some(&output)).is_ok(),
                expected
            );
        }
        let fractional = FlatAnimation::Infinite {
            frames: 2,
            frame_ticks: 1,
            timescale: 24,
        };
        assert_eq!(fractional.gif_delay_ms(), None);
        bytes[82] = 9; // Low byte of the first fcTL delay numerator.
        let crc = crc32fast::hash(&bytes[57..87]);
        bytes[87..91].copy_from_slice(&crc.to_be_bytes());
        fs::write(&input, bytes)?;
        assert!(flat_animation_retention(&input)?.is_some_and(|s| s.contains("duration")));
        Ok(())
    }

    #[test]
    fn fractional_animation_preserves_transparency_timing_and_sidecar() -> Result<()> {
        use crate::conversion_types::{ConversionConfig, TargetVideoFormat};
        let dir = tempfile::tempdir_in(std::env::temp_dir().canonicalize()?)?;
        let input = dir.path().join("input.png");
        let mut bytes = synthetic_apng(128)?;
        bytes[81..85].copy_from_slice(&[0, 1, 0, 24]);
        let crc = crc32fast::hash(&bytes[57..87]);
        bytes[87..91].copy_from_slice(&crc.to_be_bytes());
        fs::write(&input, &bytes)?;
        let expected = animation(&input, ImageFormat::Png, |_, _| Ok(()))?;
        assert_eq!(expected.frames[0].delay, FrameTime::new(1, 24)?);
        assert_eq!(expected.frames[0].delay.at(1000), None);
        assert_eq!(expected.frames[1].delay.at(1000), Some(70));
        if ["avifenc", "avifdec"]
            .iter()
            .all(|name| crate::common_utils::resolve_tool_path(name).is_some())
        {
            let work = tempfile::tempdir_in(dir.path())?;
            let avif = work.path().join("animated.avif");
            encode_animation(&input, &avif, Target::Avif, work.path())?;
            verify_animation(&expected, &avif, Target::Avif, work.path())?;
        }
        if crate::common_utils::resolve_tool_path("exiftool").is_none() {
            return Ok(());
        }
        let packet = input.with_extension("xmp");
        let xml = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Label="Synthetic"/></rdf:RDF></x:xmpmeta>"#;
        fs::write(&packet, xml)?;
        let config = ConversionConfig {
            output_dir: Some(dir.path().join("delivered")),
            ..Default::default()
        };
        let result =
            advanced::repack_animation(&input, &config)?.context("Missing APNG delivery")?;
        assert_eq!(result.strategy.target, TargetVideoFormat::Apng);
        let output = Path::new(&result.output_path);
        super::super::special_media::verify_delivery(&input, output, false)?;
        let actual = animation(output, ImageFormat::Png, |_, _| Ok(()))?;
        assert!(expected.frames == actual.frames && expected.repeats == actual.repeats);
        fs::write(&packet, [xml.as_slice(), b" "].concat())?;
        assert!(super::super::special_media::verify_delivery(&input, output, false).is_err());
        assert_eq!(fs::read(input)?, bytes);
        Ok(())
    }

    #[test]
    fn archive_verifies_finite_apng_loops_and_refuses_unrepresentable_alpha() -> Result<()> {
        if crate::common_utils::resolve_tool_path("exiftool").is_none() {
            return Ok(());
        }
        let dir = tempfile::tempdir_in(std::env::temp_dir().canonicalize()?)?;
        let input = dir.path().join("input");
        let output = dir.path().join("archive.gif");
        fs::write(&input, synthetic_apng(255)?)?;
        assert_eq!(target(&input, false)?, Some(Target::Gif));
        assert!(deliver_local(&input, &output, Target::Gif)?);
        let actual = animation(&output, ImageFormat::Gif, |_, _| Ok(()))?;
        assert_eq!(actual.repeats, Some(2));
        assert_eq!(actual.frames.len(), 2);
        assert_eq!(actual.frames[1].delay.at(1000), Some(70));
        fs::write(&input, synthetic_apng(128)?)?;
        let rejected = dir.path().join("invalid.gif");
        assert!(!deliver_local(&input, &rejected, Target::Gif)?);
        assert!(!rejected.exists());
        assert_eq!(fs::read(input)?, synthetic_apng(128)?);
        Ok(())
    }

    #[test]
    fn local_distribution_preserves_motion_timing_and_size_or_keeps_the_source() -> Result<()> {
        let work = tempfile::tempdir_in(std::env::temp_dir().canonicalize()?)?;
        let input = work.path().join("original.bin");
        let output = work.path().join("smaller.avif");
        let mut encoder = GifEncoder::new(fs::File::create(&input)?);
        encoder.set_repeat(Repeat::Finite(3))?;
        for (color, delay) in [(20, 70), (210, 130), (80, 90)] {
            let pixels = image::RgbaImage::from_pixel(768, 512, image::Rgba([color, 4, 20, 255]));
            encoder.encode_frame(image::Frame::from_parts(
                pixels,
                0,
                0,
                image::Delay::from_millis(delay),
            ))?;
        }
        drop(encoder);
        let hash = crate::common_utils::calculate_blake3_hash(&input)?;
        assert_eq!(target(&input, true)?, Some(Target::Avif));
        assert_eq!(target(&input, false)?, None);
        if crate::common_utils::resolve_tool_path("avifenc").is_some()
            && crate::common_utils::resolve_tool_path("avifdec").is_some()
            && crate::common_utils::resolve_tool_path("exiftool").is_some()
        {
            assert!(deliver_local(&input, &output, Target::Avif)?);
            assert!(fs::metadata(&output)?.len() < fs::metadata(&input)?.len());
            assert_eq!(target(&output, true)?, Some(Target::ExistingAvif));
            assert_eq!(target(&output, false)?, Some(Target::Gif));
            assert!(!deliver_local(&output, &output, Target::ExistingAvif)?);
            assert!(!deliver_local(&input, &output, Target::Avif)?);
        }
        assert_eq!(crate::common_utils::calculate_blake3_hash(&input)?, hash);
        Ok(())
    }
}
