//! Inspect `QuickTime` structures not represented by a flattened decoder timeline.
//! Seek over media and sample tables. Read only headers and short fixed fields.
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

pub(super) const EDIT: &str =
    "Movie edits, offsets or rate changes cannot be verified. Original retained";
pub(super) const AAC_TAIL: &str = "Variable timing and a shortened or padded AAC tail lack a verifiable presentation end. Original retained";
const FRAGMENT: &str = "Fragmented movie or segment index cannot be verified. Original retained";
const VIEWS: &str = "Movie contains stereo views, projections or linked layers. Original retained";
const CREDENTIALS: &str = "Movie carries content credentials or JUMBF data. Original retained";
const INVALID: &str =
    "Movie container is incomplete or exceeds verification limits. Original retained";

#[derive(Default)]
struct TrackAtoms {
    color: Option<(u64, u64)>,
    movie_scale: Option<u32>,
    movie_end: Option<u64>,
    track_end: Option<u64>,
    sound: bool,
    edited: bool,
    first_chunk: Option<u32>,
    audio_end: Option<u64>,
    audio_chunk: Option<u32>,
    timing: SoundTiming,
    movie_matrix: Option<u64>,
    header: Option<u64>,
    aperture: Option<u64>,
    raster: Option<u64>,
    aspect: Option<u64>,
    ambiguous: bool,
}

#[derive(Default)]
struct SoundTiming {
    // The table followed by each enclosing box, inside out.
    boxes: Vec<(u64, u32)>,
    tail: Option<(u32, u32)>,
    media: Option<(u64, u32, u32)>,
    edit: Option<(u32, u32)>,
}

impl SoundTiming {
    fn short_tail(&self) -> Option<u32> {
        let (1, tail @ 1..=1023) = self.tail? else {
            return None;
        };
        let (_, 44100 | 48000, _) = self.media? else {
            return None;
        };
        let (_, 2048) = self.edit? else { return None };
        (self.boxes.len() == 6).then_some(tail)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Geometry {
    width: u16,
    height: u16,
    x: u32,
    y: u32,
}

impl Geometry {
    fn display_width(self) -> Option<u32> {
        let scaled = (u64::from(self.width) << 16) * u64::from(self.x);
        u32::try_from((scaled + u64::from(self.y / 2)) / u64::from(self.y)).ok()
    }

    fn matches(self, video: &serde_json::Value) -> bool {
        let Some((a, b)) = video["display_aspect_ratio"]
            .as_str()
            .and_then(|s| s.split_once(':'))
        else {
            return false;
        };
        let (Ok(a), Ok(b)) = (a.parse::<u32>(), b.parse::<u32>()) else {
            return false;
        };
        video["width"] == self.width
            && video["height"] == self.height
            && video["sample_aspect_ratio"] == format!("{}:{}", self.x, self.y)
            && a > 0
            && b > 0
            && u128::from(a) * u128::from(self.height) * u128::from(self.y)
                == u128::from(b) * u128::from(self.width) * u128::from(self.x)
    }
}

fn read_at<const N: usize>(file: &mut std::fs::File, offset: u64) -> io::Result<[u8; N]> {
    file.seek(SeekFrom::Start(offset))?;
    let mut data = [0; N];
    file.read_exact(&mut data)?;
    Ok(data)
}

impl TrackAtoms {
    fn geometry(&self, file: &mut std::fs::File, staged: bool) -> io::Result<Option<Geometry>> {
        let (Some(matrix), Some(header), Some(raster), Some(aspect)) =
            (self.movie_matrix, self.header, self.raster, self.aspect)
        else {
            return Ok(None);
        };
        let x = u32::from_be_bytes(read_at(file, aspect)?);
        let y = u32::from_be_bytes(read_at(file, aspect + 4)?);
        if self.ambiguous || x == 0 || y == 0 || x == y {
            return Ok(None);
        }
        // pasp stores two positive integers. FFprobe and muxers may reduce the same
        // rational by different factors. Never compare those factors as geometry.
        let (mut divisor, mut remainder) = (x, y);
        while remainder != 0 {
            (divisor, remainder) = (remainder, divisor % remainder);
        }
        let (x, y) = (x / divisor, y / divisor);
        let width = u16::from_be_bytes(read_at(file, raster)?);
        let height = u16::from_be_bytes(read_at(file, raster + 2)?);
        let shape = Geometry {
            width,
            height,
            x,
            y,
        };
        let Some(display) = shape.display_width() else {
            return Ok(None);
        };
        // Both movie and track transforms must be identity in QuickTime fixed point.
        let mut identity = [0; 36];
        identity[1] = 1;
        identity[17] = 1;
        identity[32] = 64;
        let raw = u32::from(width) << 16;
        let h = u32::from(height) << 16;
        if width == 0
            || height == 0
            || display == 0
            || read_at::<36>(file, matrix)? != identity
            || read_at::<36>(file, header - 36)? != identity
            || u32::from_be_bytes(read_at(file, header)?) != if staged { raw } else { display }
            || u32::from_be_bytes(read_at(file, header + 4)?) != h
        {
            return Ok(None);
        }
        // QuickTime readers may take the clean aperture instead of the track header.
        if let Some(start) = self.aperture {
            let rounded = ((u64::from(display) + 32768) >> 16) << 16;
            for (offset, name) in [(0, b"clef"), (20, b"prof"), (40, b"enof")] {
                let atom = read_at::<20>(file, start + offset)?;
                let expected = if name == b"enof" {
                    raw
                } else if staged {
                    let Ok(value) = u32::try_from(rounded) else {
                        return Ok(None);
                    };
                    value
                } else {
                    display
                };
                if atom[..4] != 20u32.to_be_bytes()
                    || &atom[4..8] != name
                    || atom[8..12] != [0; 4]
                    || atom[12..16] != expected.to_be_bytes()
                    || atom[16..] != h.to_be_bytes()
                {
                    return Ok(None);
                }
            }
        } else if staged {
            return Ok(None);
        }
        Ok(Some(shape))
    }
}

fn original_geometry(path: &Path) -> io::Result<Option<Geometry>> {
    let mut file = crate::io_utils::open_regular_nofollow(path)?;
    let mut track = TrackAtoms::default();
    let len = file.metadata()?.len();
    if !matches!(
        crate::format_detect::movie_brand(&mut file)?,
        Some(crate::format_detect::FormatKind::Mov | crate::format_detect::FormatKind::Mp4)
    ) || walk(&mut file, 0, len, *b"root", &mut 32768, None, &mut track)?.is_some()
    {
        return Ok(None);
    }
    track.geometry(&mut file, false)
}

pub(super) fn display_matches(path: &Path, video: &serde_json::Value) -> io::Result<bool> {
    Ok(original_geometry(path)?.is_some_and(|shape| shape.matches(video)))
}

// Rounding an edit to a different movie clock can trim or extend AAC playback.
fn movie_atoms(path: &Path) -> io::Result<(Option<&'static str>, TrackAtoms)> {
    let mut file = crate::io_utils::open_regular_nofollow(path)?;
    let len = file.metadata()?.len();
    let mut track = TrackAtoms::default();
    let issue = walk(&mut file, 0, len, *b"root", &mut 32768, None, &mut track)?;
    Ok((issue, track))
}

pub(super) fn presentation(
    path: &Path,
    lc_divisor: Option<u32>,
) -> io::Result<(Option<&'static str>, Option<u32>, Option<u32>)> {
    let (issue, movie) = movie_atoms(path)?;
    let recoverable = if lc_divisor == Some(1)
        && movie.timing.short_tail().is_some()
        && let (Some(header), Some(audio)) = (movie.movie_end, movie.audio_end)
    {
        let mut file = crate::io_utils::open_regular_nofollow(path)?;
        read_at::<4>(&mut file, header)? == read_at::<4>(&mut file, audio)?
    } else {
        false
    };
    let issue = issue.or_else(|| {
        let divisor = lc_divisor?;
        if movie.ambiguous || movie.movie_scale.is_none() || movie.timing.tail.is_none() {
            return Some("Variable AAC timing lacks an unambiguous movie clock or sample table. Original retained");
        }
        (movie.timing.tail.map(|(_, step)| step) != divisor.checked_mul(1024) && !recoverable)
            .then_some(AAC_TAIL)
    });
    Ok((
        issue,
        movie.movie_scale,
        movie
            .audio_chunk
            .filter(|_| !movie.edited && movie.audio_end.is_some() && movie.movie_end.is_some()),
    ))
}

// The MOV muxer can extend the last AAC packet to one full frame, merging
// it into the preceding run. Recreate only the proven missing final run.
#[cfg(target_os = "macos")]
struct TailPatch {
    words: Vec<(u64, u32)>,
    insert_at: u64,
    suffix: Vec<u8>,
}

#[cfg(target_os = "macos")]
impl TailPatch {
    fn write(self, file: &std::fs::File) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        for (offset, value) in self.words {
            file.write_all_at(&value.to_be_bytes(), offset)?;
        }
        file.write_all_at(&self.suffix, self.insert_at)
    }
}

#[cfg(target_os = "macos")]
fn short_lc_tail(
    source: &Path,
    file: &mut std::fs::File,
    staged: &TrackAtoms,
) -> io::Result<Option<TailPatch>> {
    let timing = &staged.timing;
    let (
        Some((count, 1024)),
        Some((media, rate, duration)),
        Some((edit, 2048)),
        Some(movie),
        Some(audio),
        Some(scale),
    ) = (
        timing.tail,
        timing.media,
        timing.edit,
        staged.movie_end,
        staged.audio_end,
        staged.movie_scale,
    )
    else {
        return Ok(None);
    };
    let [(table, len), _, _, _, _, (outer, size)] = timing.boxes.as_slice() else {
        return Ok(None);
    };
    let end = table + u64::from(*len);
    let eof = file.metadata()?.len();
    // A terminal, bounded moov is essential: mdat, chunk offsets and every
    // header we update have to precede the insertion.
    if staged.ambiguous
        || count < 2
        || *size > 8 * 1024 * 1024
        || outer + u64::from(*size) != eof
        || ![movie, audio, media]
            .iter()
            .all(|v| (*outer..*table).contains(v))
        || !(24..=512 * 1024).contains(len)
        || !matches!(rate, 44100 | 48000)
        || duration <= 2048
    {
        return Ok(None);
    }
    let (None, before) = movie_atoms(source)? else {
        return Ok(None);
    };
    let (
        Some(last),
        Some((_, old_rate, old_duration)),
        Some(old_movie),
        Some(old_audio),
        Some(&(old_table, old_len)),
    ) = (
        before.timing.short_tail(),
        before.timing.media,
        before.movie_end,
        before.audio_end,
        before.timing.boxes.first(),
    )
    else {
        return Ok(None);
    };
    if before.ambiguous
        || before.movie_scale != Some(scale)
        || rate != old_rate
        || before.timing.edit != timing.edit
        || old_len != len + 8
        || duration.checked_sub(1024 - last) != Some(old_duration)
    {
        return Ok(None);
    }
    let mut original = crate::io_utils::open_regular_nofollow(source)?;
    let target = u32::from_be_bytes(read_at(&mut original, old_audio)?);
    let rounded = u32::from_be_bytes(read_at(file, audio)?);
    let ticks = |n: u32| u64::from(n) * u64::from(scale);
    if old_duration <= 2048
        || ticks(old_duration).div_ceil(u64::from(rate)) != u64::from(target)
        || ticks(duration - 2048).div_ceil(u64::from(rate)) != u64::from(rounded)
        || ticks(old_duration - 2048) / u64::from(rate) != u64::from(edit)
        || read_at::<4>(&mut original, old_movie)? != target.to_be_bytes()
        || read_at::<4>(file, movie)? != rounded.to_be_bytes()
    {
        return Ok(None);
    }
    let mut prefix = vec![0; usize::try_from(*len - 24).map_err(io::Error::other)?];
    let mut expected = prefix.clone();
    original.seek(SeekFrom::Start(old_table + 16))?;
    original.read_exact(&mut expected)?;
    file.seek(SeekFrom::Start(table + 16))?;
    file.read_exact(&mut prefix)?;
    if prefix != expected
        || read_at::<4>(&mut original, old_table + u64::from(old_len) - 16)?
            != (count - 1).to_be_bytes()
        || read_at::<4>(&mut original, old_table + u64::from(old_len) - 12)?
            != 1024u32.to_be_bytes()
    {
        return Ok(None);
    }
    let mut words = vec![
        (movie, target),
        (audio, target),
        (media, old_duration),
        (table + 12, (old_len - 16) / 8),
        (end - 8, count - 1),
    ];
    words.extend(timing.boxes.iter().map(|&(offset, n)| (offset, n + 8)));
    let mut suffix = vec![0; 8 + usize::try_from(eof - end).map_err(io::Error::other)?];
    suffix[..4].copy_from_slice(&1u32.to_be_bytes());
    suffix[4..8].copy_from_slice(&last.to_be_bytes());
    file.seek(SeekFrom::Start(end))?;
    file.read_exact(&mut suffix[8..])?;
    Ok(Some(TailPatch {
        words,
        insert_at: end,
        suffix,
    }))
}

#[cfg(target_os = "macos")]
fn align_audio_end(
    source: &Path,
    file: &mut std::fs::File,
    staged: &TrackAtoms,
) -> io::Result<Option<(u64, u64, u32)>> {
    let (Some(movie), Some(audio), Some(scale)) =
        (staged.movie_end, staged.audio_end, staged.movie_scale)
    else {
        return Ok(None);
    };
    if staged.edited || staged.audio_chunk != Some(2) {
        return Ok(None);
    }
    let (None, before) = movie_atoms(source)? else {
        return Ok(None);
    };
    let (Some(old_movie), Some(old_audio)) = (before.movie_end, before.audio_end) else {
        return Ok(None);
    };
    if before.edited || before.audio_chunk != Some(2) || before.movie_scale != Some(scale) {
        return Ok(None);
    }
    let mut original = crate::io_utils::open_regular_nofollow(source)?;
    let end = u32::from_be_bytes(read_at(&mut original, old_audio)?);
    let rounded = u32::from_be_bytes(read_at(file, audio)?);
    // Only undo a single upward rounding at the end of a no-edit HE-AAC movie.
    // Neither media timestamps nor sample durations are changed.
    if end == 0
        || end.checked_add(1) != Some(rounded)
        || read_at::<4>(&mut original, old_movie)? != end.to_be_bytes()
        || read_at::<4>(file, movie)? != rounded.to_be_bytes()
    {
        return Ok(None);
    }
    let info = super::run_ffprobe_json(source).ok();
    let Some(track) = info.as_ref().and_then(super::timeline::he_preroll_track) else {
        return Ok(None);
    };
    let Some(ts) = track["duration_ts"].as_u64() else {
        return Ok(None);
    };
    let Some(rate) = super::parse_u64_string_field(&track["sample_rate"]) else {
        return Ok(None);
    };
    let Some(factor) = super::timeline::he_scale(track).and_then(|s| u128::try_from(s).ok()) else {
        return Ok(None);
    };
    if u128::from(ts) * factor * u128::from(scale) / u128::from(rate) != u128::from(end) {
        return Ok(None);
    }
    Ok(Some((movie, audio, end)))
}

#[cfg(target_os = "macos")]
fn align_video_end(
    source: &Path,
    file: &mut std::fs::File,
    staged: &TrackAtoms,
) -> io::Result<Option<(u64, u32)>> {
    let (Some(movie), Some(video), Some(audio), Some(scale)) = (
        staged.movie_end,
        staged.track_end,
        staged.audio_end,
        staged.movie_scale,
    ) else {
        return Ok(None);
    };
    if staged.edited || staged.ambiguous {
        return Ok(None);
    }
    // A no-edit mux can round the video tkhd up one movie tick. Only copy
    // the original floor if audio already determines the unchanged movie end.
    let limit = u32::from_be_bytes(read_at(file, movie)?);
    let rounded = u32::from_be_bytes(read_at(file, video)?);
    if rounded >= limit || read_at::<4>(file, audio)? != limit.to_be_bytes() {
        return Ok(None);
    }
    let (None, before) = movie_atoms(source)? else {
        return Ok(None);
    };
    let (Some(old_movie), Some(old_video), Some(old_audio)) =
        (before.movie_end, before.track_end, before.audio_end)
    else {
        return Ok(None);
    };
    let mut original = crate::io_utils::open_regular_nofollow(source)?;
    let end = u32::from_be_bytes(read_at(&mut original, old_video)?);
    if before.edited
        || before.ambiguous
        || before.movie_scale != Some(scale)
        || end == 0
        || end.checked_add(1) != Some(rounded)
        || read_at::<4>(&mut original, old_movie)? != limit.to_be_bytes()
        || read_at::<4>(&mut original, old_audio)? != limit.to_be_bytes()
    {
        return Ok(None);
    }
    let Ok(info) = super::run_ffprobe_json(source) else {
        return Ok(None);
    };
    let Some(track) = info["streams"]
        .as_array()
        .and_then(|s| s.iter().find(|t| t["codec_type"] == "video"))
    else {
        return Ok(None);
    };
    let Some(rate) = track["time_base"]
        .as_str()
        .and_then(crate::ffprobe_json::track_timescale)
    else {
        return Ok(None);
    };
    let Some(ticks) = track["duration_ts"].as_u64() else {
        return Ok(None);
    };
    let duration = i128::from(ticks) * i128::from(scale);
    Ok((super::timeline::extended_lc_divisor(&info).is_some()
        && i128::from(end) * i128::from(rate) < duration
        && duration < i128::from(rounded) * i128::from(rate))
    .then_some((video, end)))
}

pub(super) fn inspect(
    path: &Path,
    sample: Option<std::ops::Range<u64>>,
) -> io::Result<Option<&'static str>> {
    let mut file = crate::io_utils::open_regular_nofollow(path)?;
    let len = file.metadata()?.len();
    walk(
        &mut file,
        0,
        len,
        *b"root",
        &mut 32768,
        sample,
        &mut TrackAtoms::default(),
    )
}

// MOV muxers can relabel color or round a fractional aperture to whole pixels.
// Only touch a private encode. The normal full timeline check still runs afterwards.
#[cfg(unix)]
pub(super) fn align_staged_presentation(source: &Path, candidate: &Path) -> io::Result<()> {
    use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
    let mut file = crate::io_utils::open_regular_nofollow(candidate)?;
    let meta = file.metadata()?;
    if meta.nlink() != 1
        || crate::format_detect::movie_brand(&mut file)?
            != Some(crate::format_detect::FormatKind::Mov)
    {
        return Ok(());
    }
    let mut track = TrackAtoms::default();
    if walk(
        &mut file,
        0,
        meta.len(),
        *b"root",
        &mut 32768,
        None,
        &mut track,
    )?
    .is_some()
    {
        return Ok(());
    }
    let color = if let Some((offset, 10)) = track.color {
        let atom = read_at::<10>(&mut file, offset)?;
        corrected_color(source, candidate, atom).map(|values| (offset + 6, values))
    } else {
        None
    };
    let display = if let (Some(header), Some(aperture), Some(shape)) = (
        track.header,
        track.aperture,
        track.geometry(&mut file, true)?,
    ) && original_geometry(source)? == Some(shape)
        && let Some(width) = shape.display_width()
    {
        Some((header, aperture, width))
    } else {
        None
    };
    #[cfg(target_os = "macos")]
    let audio_end = align_audio_end(source, &mut file, &track)?;
    #[cfg(not(target_os = "macos"))]
    let audio_end: Option<(u64, u64, u32)> = None;
    #[cfg(target_os = "macos")]
    let video_end = align_video_end(source, &mut file, &track)?;
    #[cfg(not(target_os = "macos"))]
    let video_end: Option<(u64, u32)> = None;
    #[cfg(target_os = "macos")]
    let tail = short_lc_tail(source, &mut file, &track)?.filter(|patch| {
        display.is_none()
            && color.is_none_or(|(offset, _)| offset < patch.insert_at)
            && super::run_ffprobe_json(source)
                .is_ok_and(|j| super::timeline::extended_lc_divisor(&j) == Some(1))
    });
    #[cfg(target_os = "macos")]
    let restore_tail = tail.is_some();
    #[cfg(not(target_os = "macos"))]
    let restore_tail = false;
    if color.is_none()
        && display.is_none()
        && audio_end.is_none()
        && video_end.is_none()
        && !restore_tail
    {
        return Ok(());
    }
    let writer = std::fs::OpenOptions::new()
        .write(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(candidate)?;
    let current = writer.metadata()?;
    crate::io_utils::check_open_file_identity(&meta, &current)?;
    if current.nlink() != 1 || current.len() != meta.len() {
        return Err(io::Error::other(
            "Staged movie changed during presentation verification",
        ));
    }
    if let Some((offset, values)) = color {
        writer.write_all_at(&values, offset)?;
        tracing::info!(
            transfer = values[1],
            matrix = values[3],
            "Aligned MOV color with the source and encoded frames"
        );
    }
    if let Some((movie, audio, end)) = audio_end {
        writer.write_all_at(&end.to_be_bytes(), movie)?;
        writer.write_all_at(&end.to_be_bytes(), audio)?;
        tracing::info!("Restored HE-AAC presentation duration on the original movie clock");
    }
    if let Some((video, end)) = video_end {
        writer.write_all_at(&end.to_be_bytes(), video)?;
        tracing::info!("Restored video track end on the original no-edit movie clock");
    }
    if let Some((header, aperture, width)) = display {
        for offset in [header, aperture + 12, aperture + 32] {
            writer.write_all_at(&width.to_be_bytes(), offset)?;
        }
        tracing::info!(
            "Preserved original MOV display width and clean aperture for non-square pixels"
        );
    }
    #[cfg(target_os = "macos")]
    if let Some(tail) = tail {
        tail.write(&writer)?;
        tracing::info!("Restored the original short final AAC packet and presentation end");
    }
    Ok(())
}

#[cfg(unix)]
fn corrected_color(source: &Path, candidate: &Path, atom: [u8; 10]) -> Option<[u8; 4]> {
    if &atom[..4] != b"nclc" || (atom[6..8] != [0, 1] && atom[8..] != [0, 6]) {
        return None;
    }
    let after = super::run_ffprobe_json(candidate).ok()?;
    let transfer =
        atom[6..8] == [0, 1] && color_evidence(&after, "color_transfer", "bt709", "smpte170m");
    let matrix =
        atom[8..] == [0, 6] && color_evidence(&after, "color_space", "smpte170m", "bt470bg");
    if !transfer && !matrix {
        return None;
    }
    let before = super::run_ffprobe_json(source).ok()?;
    let mut fields: [u8; 4] = atom[6..].try_into().ok()?;
    if transfer && color_evidence(&before, "color_transfer", "smpte170m", "smpte170m") {
        fields[1] = 6;
    }
    if matrix && color_evidence(&before, "color_space", "bt470bg", "bt470bg") {
        fields[3] = 5;
    }
    (fields != atom[6..]).then_some(fields)
}

#[cfg(unix)]
fn color_evidence(
    json: &serde_json::Value,
    key: &str,
    expected_track: &str,
    expected_frame: &str,
) -> bool {
    let (Some(streams), Some(frames)) = (json["streams"].as_array(), json["frames"].as_array())
    else {
        return false;
    };
    let mut video = streams.iter().filter(|s| s["codec_type"] == "video");
    let (Some(track), None) = (video.next(), video.next()) else {
        return false;
    };
    if track[key] != expected_track || !track["index"].is_u64() {
        return false;
    }
    let mut pictures = frames
        .iter()
        .filter(|f| f["stream_index"] == track["index"])
        .peekable();
    pictures.peek().is_some() && pictures.all(|f| f[key] == expected_frame)
}

fn simple_edit(payload: &[u8]) -> bool {
    if payload.get(1..8) != Some(&[0, 0, 0, 0, 0, 0, 1]) {
        return false;
    }
    // One unit-rate media edit is normal for B-frame delay and AAC priming.
    // A negative media time inserts an empty edit. Reject dwell, reverse,
    // repeated or multiple edits, including a second list in the same track.
    let (time, rate) = match (payload.first(), payload.len()) {
        (Some(0), 20) => (12, 16),
        (Some(1), 28) => (16, 24),
        _ => return false,
    };
    payload[8..time].iter().any(|&v| v != 0)
        && payload[time] < 128
        && payload[rate..] == [0, 1, 0, 0]
}

fn walk<R: Read + Seek>(
    file: &mut R,
    mut pos: u64,
    end: u64,
    parent: [u8; 4],
    budget: &mut u32,
    mut sample: Option<std::ops::Range<u64>>,
    track: &mut TrackAtoms,
) -> io::Result<Option<&'static str>> {
    let mut edit = false;
    let mut decoder_config = false;
    while pos < end {
        // A QuickTime sample description may end in a single zero longword.
        if decoder_config && end - pos == 4 {
            file.seek(SeekFrom::Start(pos))?;
            let mut padding = [0; 4];
            file.read_exact(&mut padding)?;
            return Ok((padding != [0; 4]).then_some(INVALID));
        }
        if end - pos < 8 || *budget == 0 {
            return Ok(Some(INVALID));
        }
        *budget -= 1;
        file.seek(SeekFrom::Start(pos))?;
        let mut word = [0; 4];
        let mut tag = [0; 4];
        file.read_exact(&mut word)?;
        file.read_exact(&mut tag)?;
        let (size, header) = match u32::from_be_bytes(word) {
            0 => (end - pos, 8),
            1 if end - pos >= 16 => {
                let mut wide = [0; 8];
                file.read_exact(&mut wide)?;
                (u64::from_be_bytes(wide), 16)
            }
            n => (u64::from(n), 8),
        };
        if size < header || size > end - pos {
            return Ok(Some(INVALID));
        }
        let explicit = header == 8 && word != [0; 4];
        let body = pos + header;
        let offset = pos;
        pos += size;
        // Explicit parent-child pairs also bound recursion depth.
        let skip = match (&parent, &tag) {
            (b"root", b"jumb") => return Ok(Some(CREDENTIALS)),
            (b"root", b"uuid") => {
                if pos - body < 16 {
                    return Ok(Some(INVALID));
                }
                let mut uuid = [0; 16];
                file.read_exact(&mut uuid)?;
                if uuid == crate::xmp_merger::C2PA_BMFF_UUID {
                    return Ok(Some(CREDENTIALS));
                }
                continue;
            }
            (b"stsd", b"av02" | b"au02") => {
                return Ok(Some(super::EXPERIMENTAL_VIDEO));
            }
            (b"root", b"mdat") => {
                if sample
                    .as_ref()
                    .is_some_and(|s| body <= s.start && s.end <= pos)
                {
                    sample = None;
                }
                continue;
            }
            (b"root", b"moof" | b"sidx" | b"styp") | (b"moov", b"mvex") => {
                return Ok(Some(FRAGMENT));
            }
            (b"root", b"moov")
            | (b"moov", b"trak")
            | (b"trak", b"mdia" | b"tref")
            | (b"mdia", b"minf")
            | (b"minf", b"stbl") => 0,
            (b"trak", b"edts") => {
                track.edited = true;
                if edit {
                    return Ok(Some(EDIT));
                }
                edit = true;
                0
            }
            (b"edts", b"elst") => {
                let mut bytes = [0; 28];
                let len = if pos - body == 20 {
                    20
                } else if pos - body == 28 {
                    28
                } else {
                    return Ok(Some(EDIT));
                };
                file.read_exact(&mut bytes[..len])?;
                if edit || !simple_edit(&bytes[..len]) {
                    return Ok(Some(EDIT));
                }
                if len == 20 {
                    track.timing.edit = Some((
                        u32::from_be_bytes(bytes[8..12].try_into().map_err(io::Error::other)?),
                        u32::from_be_bytes(bytes[12..16].try_into().map_err(io::Error::other)?),
                    ));
                }
                edit = true;
                continue;
            }
            (b"tref", b"auxl" | b"vdep" | b"dpnd" | b"cdsc" | b"scal") => return Ok(Some(VIEWS)),
            (b"moov", b"mvhd") => {
                if matches!(pos - body, 100 | 112) && track.movie_matrix.is_none() {
                    let mut version = [0];
                    file.read_exact(&mut version)?;
                    if matches!((pos - body, version), (100, [0]) | (112, [1])) {
                        file.seek(SeekFrom::Current(if version == [0] { 11 } else { 19 }))?;
                        file.read_exact(&mut word)?;
                        track.movie_end = (version == [0]).then_some(body + 16);
                        track.movie_scale = Some(u32::from_be_bytes(word))
                            .filter(|&n| n > 0 && i32::try_from(n).is_ok());
                    }
                } else {
                    track.movie_scale = None;
                }
                track.ambiguous |= !matches!(pos - body, 100 | 112)
                    || track.movie_matrix.replace(pos - 64).is_some();
                continue;
            }
            (b"trak", b"tkhd") => {
                let mut version = [0];
                if pos > body {
                    file.read_exact(&mut version)?;
                }
                track.ambiguous |= !matches!((pos - body, version), (84, [0]) | (96, [1]))
                    || track.header.replace(pos - 8).is_some();
                track.track_end =
                    (pos - body == 84 && version == [0] && !track.ambiguous).then_some(body + 20);
                continue;
            }
            (b"mdia", b"mdhd") if pos - body == 24 => {
                file.read_exact(&mut word)?;
                if word == [0; 4] {
                    file.seek(SeekFrom::Start(body + 12))?;
                    file.read_exact(&mut word)?;
                    let rate = u32::from_be_bytes(word);
                    file.read_exact(&mut word)?;
                    track.ambiguous |= track
                        .timing
                        .media
                        .replace((body + 16, rate, u32::from_be_bytes(word)))
                        .is_some();
                }
                continue;
            }
            (b"mdia", b"hdlr") if pos - body >= 12 => {
                file.seek(SeekFrom::Start(body + 8))?;
                file.read_exact(&mut word)?;
                track.sound = word == *b"soun";
                continue;
            }
            (b"stbl", b"stsc") if pos - body >= 20 && track.sound => {
                file.seek(SeekFrom::Start(body + 8))?;
                file.read_exact(&mut word)?;
                if u32::from_be_bytes(word) == 1 {
                    file.read_exact(&mut word)?;
                    track.first_chunk = Some(u32::from_be_bytes(word));
                }
                continue;
            }
            (b"stbl", b"stts") if pos - body >= 16 && track.sound => {
                file.read_exact(&mut word)?;
                if word != [0; 4] {
                    continue;
                }
                file.read_exact(&mut word)?;
                let runs = u64::from(u32::from_be_bytes(word));
                if pos - body == 8 + 8 * runs
                    && let Ok(len) = u32::try_from(size)
                {
                    file.seek(SeekFrom::Start(pos - 8))?;
                    file.read_exact(&mut word)?;
                    let count = u32::from_be_bytes(word);
                    file.read_exact(&mut word)?;
                    track.ambiguous |= track
                        .timing
                        .tail
                        .replace((count, u32::from_be_bytes(word)))
                        .is_some();
                    if explicit {
                        track.timing.boxes.push((offset, len));
                    }
                }
                continue;
            }
            (b"trak", b"tapt") => {
                track.ambiguous |= pos - body != 60 || track.aperture.replace(body).is_some();
                continue;
            }
            (_, b"clap") => {
                track.ambiguous = true;
                continue;
            }
            (b"avc1" | b"hvc1", b"pasp") => {
                track.ambiguous |= pos - body != 8 || track.aspect.replace(body).is_some();
                continue;
            }
            (b"stbl", b"stsd") => {
                if pos - body >= 8 {
                    let mut count = [0; 8];
                    file.read_exact(&mut count)?;
                    track.ambiguous |= count != 1u64.to_be_bytes();
                }
                8
            }
            (b"avc1", b"avcC") | (b"hvc1", b"hvcC") if pos > body => {
                decoder_config = true;
                continue;
            }
            (b"hvc1" | b"hev1", b"colr") => {
                // Multiple descriptions are ambiguous. Never edit any of them.
                track.color = Some((body, if track.color.is_none() { pos - body } else { 0 }));
                continue;
            }
            (
                b"stsd",
                b"avc1" | b"avc3" | b"hvc1" | b"hev1" | b"dvh1" | b"dvhe" | b"av01" | b"vp09"
                | b"mp4v",
            ) => {
                track.ambiguous |= pos - body < 78 || track.raster.replace(body + 24).is_some();
                78
            }
            (_, b"vexu" | b"sv3d" | b"st3d" | b"povd" | b"proj" | b"lhvC" | b"mvcC" | b"auxi") => {
                return Ok(Some(VIEWS));
            }
            _ => continue,
        };
        if pos - body < skip {
            return Ok(Some(INVALID));
        }
        let mut child = TrackAtoms::default();
        let fields = if tag == *b"trak" {
            &mut child
        } else {
            &mut *track
        };
        if let Some(reason) = walk(file, body + skip, pos, tag, budget, None, fields)? {
            return Ok(Some(reason));
        }
        track.edited |= child.edited;
        if child.sound {
            track.audio_end = child.track_end;
            track.audio_chunk = child.first_chunk;
            track.timing = std::mem::take(&mut child.timing);
            track.ambiguous |= child.ambiguous;
        }
        if child.raster.is_some() {
            if track.raster.is_some() {
                track.ambiguous = true;
                track.color = None;
            } else {
                child.movie_matrix = track.movie_matrix;
                child.movie_scale = track.movie_scale;
                child.movie_end = track.movie_end;
                child.edited |= track.edited;
                child.audio_end = track.audio_end;
                child.audio_chunk = track.audio_chunk;
                child.timing = std::mem::take(&mut track.timing);
                child.ambiguous |= track.ambiguous;
                *track = child;
            }
        }
        if explicit
            && let Ok(len) = u32::try_from(size)
            && track
                .timing
                .boxes
                .first()
                .is_some_and(|(table, _)| (body..pos).contains(table))
        {
            track.timing.boxes.push((offset, len));
        }
    }
    if sample.is_some() {
        return Ok(Some(INVALID));
    }
    Ok((parent == *b"edts" && !edit).then_some(EDIT))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atom(tag: &[u8], data: &[u8]) -> Vec<u8> {
        assert_eq!(tag.len(), 4);
        [
            &u32::try_from(data.len() + 8).unwrap().to_be_bytes()[..],
            tag,
            data,
        ]
        .concat()
    }

    fn check(bytes: &[u8]) -> Option<&'static str> {
        walk(
            &mut io::Cursor::new(bytes),
            0,
            u64::try_from(bytes.len()).unwrap(),
            *b"root",
            &mut 128,
            None,
            &mut TrackAtoms::default(),
        )
        .unwrap()
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn restore_only_the_last_aac_run_with_a_terminal_movie_header() -> anyhow::Result<()> {
        let build = |original: bool, prefix: u32| {
            let mut mvhd = [0; 100];
            let mut tkhd = [0; 84];
            let mut media_header = [0; 24];
            let mut hdlr = [0; 12];
            let mut runs = vec![0_u32, 2, 1, prefix, 4, 1024];
            let (end, duration) = if original {
                runs[1] = 3;
                runs[4] = 3;
                runs.extend([1, 1018]);
                (116_u32, 5114_u32)
            } else {
                (70, 5120)
            };
            mvhd[12..16].copy_from_slice(&1000_u32.to_be_bytes());
            mvhd[16..20].copy_from_slice(&end.to_be_bytes());
            tkhd[20..24].copy_from_slice(&end.to_be_bytes());
            media_header[12..16].copy_from_slice(&44100_u32.to_be_bytes());
            media_header[16..20].copy_from_slice(&duration.to_be_bytes());
            hdlr[8..].copy_from_slice(b"soun");
            let words = |n: &[u32]| {
                n.iter()
                    .flat_map(|word| word.to_be_bytes())
                    .collect::<Vec<_>>()
            };
            let edit = atom(b"edts", &atom(b"elst", &words(&[0, 1, 69, 2048, 65536])));
            let table = atom(
                b"stbl",
                &[atom(b"stts", &words(&runs)), atom(b"free", b"preserve")].concat(),
            );
            let mdia = atom(
                b"mdia",
                &[
                    atom(b"mdhd", &media_header),
                    atom(b"hdlr", &hdlr),
                    atom(b"minf", &table),
                ]
                .concat(),
            );
            let track = atom(b"trak", &[atom(b"tkhd", &tkhd), edit, mdia].concat());
            let movie = atom(b"moov", &[atom(b"mvhd", &mvhd), track].concat());
            [atom(b"mdat", b"unchanged"), movie].concat()
        };
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("source.mp4");
        let candidate = dir.path().join("candidate.mov");
        let original = build(true, 1024);
        std::fs::write(&source, &original)?;
        let plan = |input: Vec<u8>| {
            std::fs::write(&candidate, input)?;
            let (_, staged) = movie_atoms(&candidate)?;
            short_lc_tail(&source, &mut std::fs::File::open(&candidate)?, &staged)
        };
        assert!(plan(build(false, 1023))?.is_none());
        assert!(plan([build(false, 1024), atom(b"mdat", b"late")].concat())?.is_none());
        let patch = plan(build(false, 1024))?.unwrap();
        patch.write(&std::fs::File::options().write(true).open(&candidate)?)?;
        assert_eq!(std::fs::read(&candidate)?, original);
        Ok(())
    }

    #[cfg(unix)]
    fn synthetic_movies(source: &Path, staged: &Path, options: &[&str]) -> anyhow::Result<bool> {
        let Some(ffmpeg) = crate::common_utils::resolve_tool_path("ffmpeg") else {
            return Ok(false);
        };
        if !super::super::is_ffprobe_available()
            || !String::from_utf8_lossy(
                &std::process::Command::new(&ffmpeg)
                    .args(["-hide_banner", "-encoders"])
                    .output()?
                    .stdout,
            )
            .contains("libx265")
        {
            return Ok(false);
        }
        for path in [source, staged] {
            let out = std::process::Command::new(&ffmpeg)
                .args([
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=160x96:rate=12:d=1",
                ])
                .args([
                    "-an",
                    "-c:v",
                    "libx265",
                    "-tag:v",
                    "hvc1",
                    "-color_range",
                    "tv",
                ])
                .args(["-x265-params", "pools=none:frame-threads=1:log-level=error"])
                .args(options)
                .arg(path)
                .output()?;
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        Ok(true)
    }

    #[test]
    #[cfg(unix)]
    fn staged_mov_preserves_non_square_track_and_apertures() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("original.mp4");
        let staged = dir.path().join("candidate.mov");
        for ratio in ["490/489", "444/445"] {
            if !synthetic_movies(
                &source,
                &staged,
                &["-vf", &format!("setsar={ratio}:max=65535")],
            )? {
                return Ok(());
            }
            // FFprobe reduces the ratio even when the file stores larger equivalent integers.
            let original = original_geometry(&source)?;
            assert!(original.is_some());
            let mut bytes = std::fs::read(&source)?;
            let start = bytes.windows(4).position(|b| b == b"pasp").unwrap() + 4;
            for offset in [start, start + 4] {
                let value = u32::from_be_bytes(bytes[offset..offset + 4].try_into()?);
                bytes[offset..offset + 4].copy_from_slice(&(2 * value).to_be_bytes());
            }
            std::fs::write(&source, &bytes)?;
            assert!(original_geometry(&source)? == original);
            align_staged_presentation(&source, &staged)?;
            assert!(original_geometry(&staged)? == original);
            assert_eq!(std::fs::read(&source)?, bytes);
            super::super::verified_video_pair(&source, &staged, false)?;
            let encoded = std::fs::read(&staged)?;
            for (name, offset) in [(b"clef", 11), (b"pasp", 7), (b"mvhd", 40)] {
                let mut edited = encoded.clone();
                let at = edited.windows(4).position(|b| b == name).unwrap() + offset;
                edited[at] ^= 1;
                std::fs::write(&staged, &edited)?;
                assert!(original_geometry(&staged)?.is_none());
                align_staged_presentation(&source, &staged)?;
                assert_eq!(std::fs::read(&staged)?, edited);
            }
            assert!(super::super::verified_video_pair(&source, &staged, false).is_err());
        }
        Ok(())
    }

    #[test]
    #[cfg(unix)]
    fn staged_mov_matrix_requires_matching_frame_and_source_evidence() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("reference.mp4");
        let staged = dir.path().join("candidate.mov");
        if !synthetic_movies(
            &source,
            &staged,
            &[
                "-color_primaries",
                "smpte170m",
                "-color_trc",
                "bt709",
                "-colorspace",
                "bt470bg",
            ],
        )? {
            return Ok(());
        }
        let mut bytes = std::fs::read(&staged)?;
        let matrix = bytes.windows(8).position(|b| b == b"colrnclc").unwrap() + 13;
        bytes[matrix] = 6;
        std::fs::write(&staged, &bytes)?;
        assert!(super::super::verified_video_pair(&source, &staged, false).is_err());
        align_staged_presentation(&staged, &staged)?;
        assert_eq!(std::fs::read(&staged)?, bytes);
        align_staged_presentation(&source, &staged)?;
        bytes[matrix] = 5;
        assert_eq!(std::fs::read(&staged)?, bytes);
        super::super::verified_video_pair(&source, &staged, false)?;
        Ok(())
    }

    #[test]
    #[cfg(unix)]
    fn staged_mov_corrects_transfer_only_with_matching_source_and_frames() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        for (matrix, code) in [("bt470bg", 5), ("bt709", 1)] {
            let source = dir.path().join(format!("{matrix}.mp4"));
            let staged = dir.path().join(format!("{matrix}.mov"));
            if !synthetic_movies(
                &source,
                &staged,
                &[
                    "-color_primaries",
                    "bt470bg",
                    "-color_trc",
                    "smpte170m",
                    "-colorspace",
                    matrix,
                ],
            )? {
                return Ok(());
            }
            let mut bytes = std::fs::read(&staged)?;
            let offset = bytes.windows(8).position(|b| b == b"colrnclc").unwrap() + 11;
            bytes[offset] = 1;
            bytes[offset + 2] = if code == 5 { 6 } else { code };
            std::fs::write(&staged, &bytes)?;
            assert!(super::super::verified_video_pair(&source, &staged, false).is_err());
            align_staged_presentation(&staged, &staged)?;
            assert_eq!(std::fs::read(&staged)?, bytes);
            align_staged_presentation(&source, &staged)?;
            bytes[offset] = 6;
            bytes[offset + 2] = code;
            assert_eq!(std::fs::read(&staged)?, bytes);
            super::super::verified_video_pair(&source, &staged, false)?;
        }
        Ok(())
    }

    #[test]
    fn aac_correction_must_be_entirely_inside_media_data() -> io::Result<()> {
        let mut file = tempfile::NamedTempFile::new()?;
        io::Write::write_all(&mut file, &atom(b"mdat", &[0x12, 0x10]))?;
        assert_eq!(inspect(file.path(), Some(8..10))?, None);
        assert_eq!(inspect(file.path(), Some(7..9))?, Some(INVALID));
        assert_eq!(inspect(file.path(), Some(9..11))?, Some(INVALID));
        Ok(())
    }

    #[test]
    fn accepts_priming_but_retains_empty_dwell_repeated_and_fragmented_edits() {
        for (version, len, time) in [(0, 20, 12), (1, 28, 16)] {
            let mut list = vec![0; len];
            list[0] = version;
            list[7] = 1;
            list[time - 1] = 24;
            list[len - 6] = 4;
            list[len - 3] = 1;
            let edits = |bytes: &[u8]| atom(b"moov", &atom(b"trak", &atom(b"edts", bytes)));
            let entry = atom(b"elst", &list);
            assert_eq!(check(&edits(&entry)), None);
            assert_eq!(check(&edits(&entry.repeat(2))), Some(EDIT));
            for (key, val) in [(7, 2), (time, 255), (len - 3, 0), (len - 3, 2)] {
                let mut changed = list.clone();
                changed[key] = val;
                assert_eq!(check(&edits(&atom(b"elst", &changed))), Some(EDIT));
            }
        }
        assert_eq!(check(&atom(b"moof", &[])), Some(FRAGMENT));
        assert_eq!(check(&atom(b"mdat", &atom(b"moof", &[]))), None);
        assert_eq!(check(&[0, 0, 0, 1, 1, 1, 1, 1]), Some(INVALID));
    }

    #[test]
    fn sample_description_only_accepts_one_zero_word_after_decoder_config() {
        for (tag, config) in [(b"avc1", b"avcC"), (b"hvc1", b"hvcC")] {
            let mut entry = vec![0; 78];
            entry.extend(atom(config, &[1; 24]));
            let inspect = |payload: &[u8]| {
                walk(
                    &mut io::Cursor::new(payload),
                    0,
                    payload.len() as u64,
                    *b"stsd",
                    &mut 16,
                    None,
                    &mut TrackAtoms::default(),
                )
                .unwrap()
            };
            let padded = |suffix: &[u8]| atom(tag, &[entry.as_slice(), suffix].concat());
            assert_eq!(inspect(&padded(&[0; 4])), None);
            assert_eq!(inspect(&padded(&[0; 3])), Some(INVALID));
            assert_eq!(inspect(&padded(&[0, 0, 0, 1])), Some(INVALID));
            assert_eq!(inspect(&atom(tag, &[0; 82])), Some(INVALID));
            assert_eq!(check(&[0; 4]), Some(INVALID));
            assert_eq!(inspect(&padded(&atom(b"vexu", &[]))), Some(VIEWS));
        }
    }

    #[test]
    fn credential_and_experimental_markers_require_the_right_container_level() {
        let uuid = crate::xmp_merger::C2PA_BMFF_UUID;
        assert_eq!(check(&atom(b"uuid", &uuid)), Some(CREDENTIALS));
        assert_eq!(check(&atom(b"jumb", b"")), Some(CREDENTIALS));
        assert_eq!(check(&atom(b"uuid", &[0; 16])), None);
        assert_eq!(check(&atom(b"uuid", &[0; 15])), Some(INVALID));
        assert_eq!(check(&atom(b"mdat", &atom(b"uuid", &uuid))), None);
        for tag in [b"av02", b"au02", b"vvc1", b"vvi1", b"vvs1", b"av01"] {
            let mut data = atom(tag, &[0; 78]);
            assert_eq!(check(&atom(b"free", &data)), None);
            data = atom(b"stsd", &[1_u64.to_be_bytes().to_vec(), data].concat());
            for parent in [b"stbl", b"minf", b"mdia", b"trak", b"moov"] {
                data = atom(parent, &data);
            }
            let expected =
                matches!(tag, b"av02" | b"au02").then_some(super::super::EXPERIMENTAL_VIDEO);
            assert_eq!(check(&data), expected);
        }
    }

    #[test]
    fn spatial_extensions_only_in_sample_description() {
        let mut bytes = atom(b"vexu", &atom(b"eyes", &[]));
        assert_eq!(check(&atom(b"mdat", &bytes)), None);
        for (tag, skip) in [
            (b"hvc1", 78),
            (b"stsd", 8),
            (b"stbl", 0),
            (b"minf", 0),
            (b"mdia", 0),
            (b"trak", 0),
            (b"moov", 0),
        ] {
            bytes = atom(tag, &[vec![0; skip], bytes].concat());
        }
        assert_eq!(check(&bytes), Some(VIEWS));
    }
}
