//! Media Metadata Utilities
//!
//! Consolidated utility functions for low-level media header parsing and
//! metadata extraction.

use std::path::Path;

mod repair;
pub use repair::repair_gif;

/// Identify standalone GIF originals by signature and decode every frame before admission.
///
/// # Errors
/// Returns an error for unreadable files and for incomplete or undecodable GIF data.
pub fn is_verified_gif(path: &Path) -> std::io::Result<bool> {
    verify_gif_reader(crate::io_utils::open_regular_nofollow(path)?)
}

pub(crate) fn verify_gif_reader(file: impl std::io::Read + std::io::Seek) -> std::io::Result<bool> {
    Ok(verified_gif_layout(file, false)?.frames > 0)
}

/// Displayed motion of a fully decoded standalone GIF.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum GifMotion {
    NotGif,
    Still,
    Animated,
}

/// Classify GIF content independently of its filename for IMG and VID routing.
///
/// # Errors
/// Returns an error if the source cannot be opened or a GIF cannot be verified.
pub fn gif_motion(path: &Path) -> std::io::Result<GifMotion> {
    gif_motion_reader(crate::io_utils::open_regular_nofollow(path)?)
}

/// Decide whether an input already identified as GIF has visible frame changes.
///
/// # Errors
/// Returns an error if the content is no longer a GIF or cannot be verified.
pub fn gif_has_displayed_motion(path: &Path) -> std::io::Result<bool> {
    match gif_motion(path)? {
        GifMotion::Animated => Ok(true),
        GifMotion::Still => Ok(false),
        GifMotion::NotGif => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "expected GIF content during motion verification",
        )),
    }
}

/// Only intrinsic GIF defects are safe to isolate. Keep read and resource errors fatal.
#[must_use]
pub fn gif_content_failure(error: &std::io::Error) -> Option<&'static str> {
    use gif::DecodingError;
    use std::io::ErrorKind;
    match error.kind() {
        ErrorKind::InvalidData if error.to_string() == GIF_TRAILING_DATA => {
            Some("gif_trailing_data")
        }
        ErrorKind::InvalidData if error.to_string() == "GIF palette index out of bounds" => {
            Some("gif_palette_index")
        }
        ErrorKind::UnexpectedEof => Some("gif_incomplete"),
        ErrorKind::InvalidData => Some("gif_invalid"),
        _ => match error.get_ref()?.downcast_ref::<DecodingError>()? {
            DecodingError::Format(_) if error.to_string() == "unknown block type encountered" => {
                Some("gif_unknown_block")
            }
            DecodingError::Format(_) | DecodingError::LzwError(_) => Some("gif_invalid"),
            DecodingError::EndCodeNotFound => Some("gif_missing_end_code"),
            DecodingError::UnexpectedEof => Some("gif_incomplete"),
            DecodingError::Io(inner) if inner.kind() == ErrorKind::UnexpectedEof => {
                Some("gif_incomplete")
            }
            _ => None,
        },
    }
}

const GIF_TRAILING_DATA: &str = "additional non-padding data follows the GIF trailer";

/// Verify the full stream before comparing composited frames on the same file handle.
///
/// # Errors
/// Returns an error for incomplete or undecodable GIF content.
pub(crate) fn gif_motion_reader(
    mut file: impl std::io::Read + std::io::Seek,
) -> std::io::Result<GifMotion> {
    let frame_count = verified_gif_layout(&mut file, true)?.frames;
    displayed_motion(file, frame_count)
}

/// Only for excluding damaged animations from a still-image scan. Never admits a GIF.
///
/// Compare complete, palette-checked rasters before a structural fault, including
/// legacy frames that delivered every pixel but lack an LZW end code.
#[must_use]
pub fn gif_prefix_shows_motion(path: &Path) -> bool {
    let Ok(mut file) = crate::io_utils::open_regular_nofollow(path) else {
        return false;
    };
    let mut complete = 0;
    if let Err(error) = inspect_gif_layout(&mut file, true, Some(&mut complete))
        && gif_content_failure(&error).is_none()
    {
        return false;
    }
    matches!(displayed_motion(file, complete), Ok(GifMotion::Animated))
}

fn displayed_motion(
    mut file: impl std::io::Read + std::io::Seek,
    frame_count: u64,
) -> std::io::Result<GifMotion> {
    use std::io::{self, BufReader};

    match frame_count {
        0 => return Ok(GifMotion::NotGif),
        1 => return Ok(GifMotion::Still),
        _ => {}
    }
    file.rewind()?;
    let reader =
        image::ImageReaderOptions::with_format(BufReader::new(file), image::ImageFormat::Gif);
    let mut frames = reader
        .into_reader()
        .map_err(io::Error::other)?
        .into_frames();
    let mut next_frame = || {
        frames
            .next()
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::UnexpectedEof, "missing verified GIF frame")
            })?
            .map_err(io::Error::other)
    };
    // Compare the displayed canvas. Palette indices, transparency, offsets and disposal
    // can all differ between frames without changing a single displayed pixel.
    let first = next_frame()?.into_buffer();
    for _ in 1..frame_count {
        if next_frame()?.buffer() != &first {
            return Ok(GifMotion::Animated);
        }
    }
    Ok(GifMotion::Still)
}

#[derive(Default)]
pub(crate) struct GifLayout {
    pub(crate) frames: u64,
    pub(crate) suffix_len: usize,
    pub(crate) checksums: usize,
}

pub(crate) fn verified_gif_layout(
    file: impl std::io::Read + std::io::Seek,
    strict: bool,
) -> std::io::Result<GifLayout> {
    inspect_gif_layout(file, strict, None)
}

fn inspect_gif_layout(
    mut file: impl std::io::Read + std::io::Seek,
    strict: bool,
    mut prefix_frames: Option<&mut u64>,
) -> std::io::Result<GifLayout> {
    use std::io::{self, BufRead};
    let mut signature = [0; 6];
    if let Err(error) = file.read_exact(&mut signature) {
        return if error.kind() == io::ErrorKind::UnexpectedEof {
            Ok(GifLayout::default())
        } else {
            Err(error)
        };
    }
    if !matches!(&signature, b"GIF87a" | b"GIF89a") {
        return Ok(GifLayout::default());
    }
    let mut options = gif::DecodeOptions::new();
    options.check_frame_consistency(true);
    // Generic byte-preservation checks also support complete legacy rasters lacking an
    // LZW end code. New motion-based admissions require the frame terminator.
    options.check_lzw_end_code(strict && prefix_frames.is_none());
    file.rewind()?;
    let mut decoder = options.read_info(file).map_err(io::Error::other)?;
    let global_colors = decoder.global_palette().map(|palette| palette.len() / 3);
    let (width, height) = (decoder.width(), decoder.height());
    let mut full_canvas = true;
    let mut frame_count = 0u64;
    while let Some(frame) = decoder.read_next_frame().map_err(io::Error::other)? {
        full_canvas &= (frame.left, frame.top, frame.width, frame.height) == (0, 0, width, height);
        if frame.width == 0 || frame.height == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "empty GIF frame",
            ));
        }
        if strict {
            let colors = frame
                .palette
                .as_ref()
                .map(|p| p.len() / 3)
                .or(global_colors)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "GIF frame has no color table")
                })?;
            // An unused transparent sentinel never selects a color. Every decoded
            // index, including one equal to the sentinel, must still exist.
            if colors < 256 && frame.buffer.iter().any(|&i| usize::from(i) >= colors) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "GIF palette index out of bounds",
                ));
            }
        }
        if decoder
            .fill_buffer(&mut [0u8; 1])
            .map_err(io::Error::other)?
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "GIF frame contains more pixels than its declared dimensions",
            ));
        }
        frame_count += 1;
        if let Some(complete) = prefix_frames.as_deref_mut() {
            *complete = frame_count;
        }
    }
    if frame_count == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "GIF contains no image frames",
        ));
    }
    let mut tail = decoder.into_inner();
    let mut suffix = [0u8; 4096];
    let mut len = 0usize;
    let mut padding = true;
    loop {
        let chunk = tail.fill_buf()?;
        if chunk.is_empty() {
            break;
        }
        padding &= chunk
            .iter()
            .all(|&byte| byte == 0 || byte.is_ascii_whitespace());
        let end = len.saturating_add(chunk.len());
        if end <= suffix.len() {
            suffix[len..end].copy_from_slice(chunk);
        }
        len = end;
        if !padding && len > suffix.len() {
            break;
        }
        let used = chunk.len();
        tail.consume(used);
    }
    let data = suffix.get(..len).unwrap_or_default();
    let checksums = if is_checksum_length(len) && gif_md5_matches(tail, data)? {
        len / 16
    } else {
        0
    };
    if checksums == 0
        && !padding
        && !gif_capture_trailer(data, frame_count, width, height, full_canvas)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            GIF_TRAILING_DATA,
        ));
    }
    Ok(GifLayout {
        frames: frame_count,
        suffix_len: len,
        checksums,
    })
}

// Each capture record is relative to the SEF directory. Never relocate image offsets.
fn gif_capture_trailer(
    data: &[u8],
    frames: u64,
    width: u16,
    height: u16,
    full_canvas: bool,
) -> bool {
    use crate::image::png_validation::visit_samsung_records;
    use base64::Engine;
    use std::collections::BTreeMap;
    if frames < 2 || !data.ends_with(b"SEFT") {
        return false;
    }
    let mut capture = false;
    let mut app = false;
    let mut rects = false;
    visit_samsung_records(data, |tag, name, value| {
        match (tag, name) {
            (b"\0\0\x51\x0c", b"Samsung_Capture_Info")
                if !capture
                    && !rects
                    && (1..=64).contains(&value.len())
                    && value.iter().all(|b| matches!(b, 32..=126)) =>
            {
                capture = true;
            }
            (b"\0\0\xa1\x0d", b"Captured_App_Info") if !app && !rects => {
                let json = base64::engine::general_purpose::STANDARD
                    .decode(value)
                    .ok()?;
                crate::common_utils::validate_unique_json_members(&json).ok()?;
                let fields: BTreeMap<String, String> = serde_json::from_slice(&json).ok()?;
                app = fields.len() == 1
                    && fields.get("comp").is_some_and(|v| {
                        v.contains('.')
                            && v.bytes().any(|b| b.is_ascii_alphabetic())
                            && v.bytes()
                                .all(|b| b.is_ascii_alphanumeric() || b"_:.-/".contains(&b))
                    });
                app.then_some(())?;
            }
            (b"\0\0\xd2\x04", b"Original_Thumb_Rect")
                if !capture && !app && !rects && full_canvas =>
            {
                crate::common_utils::validate_unique_json_members(value).ok()?;
                let mut list: Vec<BTreeMap<String, usize>> = serde_json::from_slice(value).ok()?;
                list.sort_unstable_by_key(|r| r.get("index").copied());
                rects = usize::try_from(frames) == Ok(list.len())
                    && list.iter().enumerate().all(|(i, r)| {
                        r.len() == 5
                            && r.get("index") == Some(&i)
                            && r.get("top") == Some(&0)
                            && r.get("left") == Some(&0)
                            && r.get("width") == Some(&usize::from(width))
                            && r.get("height") == Some(&usize::from(height))
                    });
                rects.then_some(())?;
            }
            _ => return None,
        }
        Some(())
    })
    .is_some()
        && (capture || rects)
}

const fn is_checksum_length(len: usize) -> bool {
    matches!(len, 16 | 32 | 48)
}

// Legacy writers append a digest of the entire previous stream at each save.
// This identifies the container suffix only. BLAKE3 still binds the delivered file.
pub(crate) fn gif_checksums(mut hash: md5::Md5, count: usize) -> impl Iterator<Item = [u8; 16]> {
    use md5::Digest;
    (0..count).map(move |_| {
        let record = hash.clone().finalize();
        hash.update(record);
        record.into()
    })
}

fn gif_md5_matches(
    mut file: impl std::io::BufRead + std::io::Seek,
    suffix: &[u8],
) -> std::io::Result<bool> {
    use md5::{Digest, Md5};
    use std::io::BufRead;
    let length = file
        .stream_position()?
        .checked_sub(u64::try_from(suffix.len()).map_err(std::io::Error::other)?)
        .ok_or(std::io::ErrorKind::UnexpectedEof)?;
    file.rewind()?;
    let mut body = file.take(length);
    let mut md5 = Md5::new();
    loop {
        let buf = body.fill_buf()?;
        if buf.is_empty() {
            return Ok(body.limit() == 0
                && gif_checksums(md5, suffix.len() / 16)
                    .flatten()
                    .eq(suffix.iter().copied()));
        }
        md5.update(buf);
        let used = buf.len();
        body.consume(used);
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct GifHeaderScan {
    /// A single raster cannot carry plain text, application data or interactive controls.
    pub needs_original_container: bool,
    /// A graphic may advance on user input, independently of its delay.
    pub waits_for_input: bool,
    /// Presentation semantics unavailable to a timed raster sequence.
    pub flat_limit: Option<&'static str>,
    pub palette_size: Option<u32>,
    pub app_extensions: Option<Vec<String>>,
    pub has_transparency: bool,
    pub frame_payload_variation: Option<f64>,
    pub frame_delay_variation: Option<f64>,
    pub loop_count: Option<u16>,
    pub duration_secs: Option<f64>,
    pub frame_count: u32,
}

/// Scans a GIF file's bytes to extract metadata not easily provided by ffprobe,
/// such as application extensions (GIPHY/TENOR markers), loop counts, and
/// detailed frame delay variation.
///
/// # Errors
/// Returns an error if the file cannot be read or if the `GIF` header is
/// malformed.
pub fn scan_gif_headers(path: &Path) -> std::io::Result<GifHeaderScan> {
    scan_gif_headers_from_bytes(&std::fs::read(path)?, |_| {})
}

pub(crate) fn scan_gif_headers_from_bytes(
    buf: &[u8],
    mut on_xmp: impl FnMut(std::ops::Range<usize>),
) -> std::io::Result<GifHeaderScan> {
    scan_gif_applications(buf, |vendor, span| {
        if vendor == b"XMP DataXMP" {
            on_xmp(span);
        }
    })
}

#[allow(clippy::too_many_lines, reason = "Sequential GIF block reader")]
pub(crate) fn scan_gif_applications(
    buf: &[u8],
    mut on_application: impl FnMut(&[u8], std::ops::Range<usize>),
) -> std::io::Result<GifHeaderScan> {
    let n = buf.len();

    if n < 13 {
        crate::media_conversion_gate::delivery_runtime_batch_audit(
            "delivery_meta_gif",
            crate::infra::static_logs::messages::MSG_GIF_TOO_SMALL.replace("{}", &n.to_string()),
        );
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "File too small to be a valid GIF (minimum 13 bytes required)",
        ));
    }

    // GIF87a / GIF89a magic check — `n >= 13` guard above ensures bytes 0..6 exist.
    let magic = &buf[0..6];
    if magic != b"GIF87a" && magic != b"GIF89a" {
        crate::media_conversion_gate::delivery_runtime_batch_audit(
            "delivery_meta_gif",
            crate::infra::static_logs::messages::MSG_GIF_INVALID_MAGIC
                .replace("{}", &String::from_utf8_lossy(magic)),
        );
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "Invalid GIF magic: expected 'GIF87a' or 'GIF89a', found '{}'",
                String::from_utf8_lossy(magic)
            ),
        ));
    }

    // Logical Screen Descriptor: byte 10 = packed field. Bounds ensured by n >= 13.
    let packed = buf[10];
    let has_gct = (packed & 0x80) != 0;
    let palette_size: Option<u32> = if has_gct {
        let n = u32::from(packed & 0x07);
        Some(2u32.pow(n + 1))
    } else {
        None
    };

    let mut display_extension = false;
    let mut needs_original_container = false;
    let mut waits_for_input = false;
    let mut app_extensions: Vec<String> = Vec::new();
    let mut has_transparency = false;
    let mut loop_count: Option<u16> = None;
    let mut frame_payload_sizes: Vec<usize> = Vec::new();
    let mut frame_delays_cs: Vec<u16> = Vec::new();
    let mut pos = 13usize;

    if has_gct {
        let Some(gct_size) = crate::media_conversion_gate::gif_palette_byte_size_optional(
            palette_size,
            "media_meta_utils gif global color table",
        ) else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "GIF global color table size unavailable; refusing fabricated 0-byte skip",
            ));
        };
        pos = pos.saturating_add(gct_size);
    }

    loop {
        let &block_id = buf.get(pos).ok_or(std::io::ErrorKind::UnexpectedEof)?;
        match block_id {
            crate::constants::GIF_BLOCK_EXTENSION_INTRODUCER => {
                let &ext_type = buf.get(pos + 1).ok_or(std::io::ErrorKind::UnexpectedEof)?;
                let &size = buf.get(pos + 2).ok_or(std::io::ErrorKind::UnexpectedEof)?;
                match ext_type {
                    crate::constants::GIF_BLOCK_APPLICATION_EXTENSION => {
                        let start = pos;
                        let block_size = usize::from(size);
                        let payload = pos + 3 + block_size;
                        pos = skip_sub_blocks(buf, payload)?;
                        let vendor_bytes = &buf[start + 3..payload];
                        let loop_control = matches!(vendor_bytes, b"NETSCAPE2.0" | b"ANIMEXTS1.0");
                        if loop_control && let [3, 1, lo, hi, 0] = buf[payload..pos] {
                            let repeats = u16::from_le_bytes([lo, hi]);
                            if loop_count
                                .replace(repeats)
                                .is_some_and(|old| old != repeats)
                            {
                                return Err(std::io::Error::new(
                                    std::io::ErrorKind::InvalidData,
                                    "conflicting GIF loop counts",
                                ));
                            }
                        } else {
                            needs_original_container = true;
                            // These known metadata carriers have separate verification.
                            display_extension |= !matches!(
                                vendor_bytes,
                                b"XMP DataXMP" | b"PEMIAXMP001" | b"ICCRGBG1012"
                            );
                        }
                        if block_size == 11 {
                            match std::str::from_utf8(vendor_bytes) {
                                Ok(vendor) => app_extensions.push(vendor.to_owned()),
                                Err(e) => {
                                    crate::media_conversion_gate::probe_layer_batch_audit(
                                        "gif_application_extension",
                                        format!(
                                            "failed to parse GIF application vendor as UTF-8: {e}"
                                        ),
                                    );
                                }
                            }
                        }
                        on_application(vendor_bytes, start..pos);
                    }
                    crate::constants::GIF_BLOCK_GRAPHICS_CONTROL_EXTENSION => {
                        if size != 4 || buf.get(pos + 7) != Some(&0) {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "invalid GIF graphic control extension",
                            ));
                        }
                        let flags = buf[pos + 3];
                        waits_for_input |= flags & 2 != 0;
                        has_transparency |= flags & 1 != 0;
                        frame_delays_cs.push(u16::from_le_bytes([buf[pos + 4], buf[pos + 5]]));
                        pos += 8;
                    }
                    _ => {
                        needs_original_container = true;
                        display_extension |= ext_type != 0xfe; // comments are not rendered
                        pos = skip_sub_blocks(buf, pos + 2)?;
                    }
                }
            }
            crate::constants::GIF_BLOCK_IMAGE_DESCRIPTOR => {
                if pos + 10 >= buf.len() {
                    return Err(std::io::ErrorKind::UnexpectedEof.into());
                }
                let packed = buf[pos + 9]; // bounds: pos+10 < buf.len() checked above
                pos += 10;
                if (packed & 0x80) != 0 {
                    let lct_size_pow = usize::from(packed & 0x07);
                    let lct_size = 3usize.saturating_mul(1usize << lct_size_pow.saturating_add(1));
                    pos += lct_size;
                }
                pos += 1;
                let payload_start = pos;
                pos = skip_sub_blocks(buf, pos)?;
                frame_payload_sizes.push(pos - payload_start);
            }
            crate::constants::GIF_BLOCK_TRAILER => {
                needs_original_container |= buf[pos + 1..]
                    .iter()
                    .any(|b| *b != 0 && !b.is_ascii_whitespace());
                break;
            }
            _ => {
                pos += 1;
            }
        }
    }

    let app_extensions = if app_extensions.is_empty() {
        None
    } else {
        Some(app_extensions)
    };

    let frame_payload_variation = if frame_payload_sizes.len() >= 2 {
        let mean = crate::numeric_cast::usize_to_f64(frame_payload_sizes.iter().sum::<usize>())
            / crate::numeric_cast::usize_to_f64(frame_payload_sizes.len());
        if mean > 0.0_f64 {
            let variance = frame_payload_sizes
                .iter()
                .map(|&size| {
                    let diff = crate::numeric_cast::usize_to_f64(size) - mean;
                    diff * diff
                })
                .sum::<f64>()
                / crate::numeric_cast::usize_to_f64(frame_payload_sizes.len());
            Some((variance.sqrt() / mean).clamp(0.0, 2.0))
        } else {
            None
        }
    } else {
        None
    };

    let frame_delay_variation = if frame_delays_cs.len() >= 2 {
        let mean = frame_delays_cs.iter().map(|&d| f64::from(d)).sum::<f64>()
            / crate::numeric_cast::usize_to_f64(frame_delays_cs.len());
        if mean > 0.0_f64 {
            let variance = frame_delays_cs
                .iter()
                .map(|&delay| {
                    let diff = f64::from(delay) - mean;
                    diff * diff
                })
                .sum::<f64>()
                / crate::numeric_cast::usize_to_f64(frame_delays_cs.len());
            Some((variance.sqrt() / mean).clamp(0.0, 2.0))
        } else {
            None
        }
    } else {
        None
    };

    let total_duration_secs = {
        let secs = frame_delays_cs.iter().map(|&d| f64::from(d)).sum::<f64>()
            / crate::constants::GIF_CENTISECONDS_PER_SECOND;
        // Only report a duration when the GIF actually encodes positive delay.
        // All-zero delays (secs == 0.0) are not a valid duration; returning
        // Some(0.0) would overwrite any ffprobe-derived duration and then fail
        // the `duration_secs > 0` invariant in validate_loop_training_sample.
        if frame_delays_cs.is_empty() || !secs.is_finite() || secs <= 0.0 {
            None
        } else {
            Some(secs)
        }
    };

    // A GIF with >4 billion frames would require ~4TB of data; `u32::try_from` here
    // would only fail if the Vec grew beyond u32::MAX entries, which is impossible
    // in practice. If it somehow did, that is anomalous data — return Err
    // rather than silently wrapping or using a sentinel.
    let frame_count = u32::try_from(frame_payload_sizes.len()).map_err(|_| {
        crate::media_conversion_gate::delivery_runtime_batch_audit(
            "delivery_meta_gif",
            crate::infra::static_logs::messages::MSG_GIF_OVERFLOW_FRAME
                .replace("{}", &frame_payload_sizes.len().to_string()),
        );
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "GIF frame payload count {} exceeds u32::MAX — file is anomalous",
                frame_payload_sizes.len()
            ),
        )
    })?;
    let _delay_count = u32::try_from(frame_delays_cs.len()).map_err(|_| {
        crate::media_conversion_gate::delivery_runtime_batch_audit(
            "delivery_meta_gif",
            crate::infra::static_logs::messages::MSG_GIF_OVERFLOW_DELAY
                .replace("{}", &frame_delays_cs.len().to_string()),
        );
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "GIF frame delay count {} exceeds u32::MAX — file is anomalous",
                frame_delays_cs.len()
            ),
        )
    })?;
    let flat_limit = if waits_for_input {
        Some("GIF user input cannot be verified by a timed animation. Original retained")
    } else if !matches!(buf[12], 0 | 49) {
        // GIF89a stores (aspect * 64) - 15, with zero meaning unspecified.
        Some("GIF non-square pixel aspect requires the original container. Original retained")
    } else if display_extension {
        Some("GIF text or display extension requires the original container. Original retained")
    } else {
        None
    };
    Ok(GifHeaderScan {
        needs_original_container: needs_original_container || flat_limit.is_some(),
        waits_for_input,
        flat_limit,
        palette_size,
        app_extensions,
        has_transparency,
        frame_payload_variation,
        frame_delay_variation,
        loop_count,
        duration_secs: total_duration_secs,
        frame_count,
    })
}

fn skip_sub_blocks(buf: &[u8], mut pos: usize) -> std::io::Result<usize> {
    loop {
        let &sub_size = buf.get(pos).ok_or(std::io::ErrorKind::UnexpectedEof)?;
        pos += 1;
        if sub_size == 0 {
            return Ok(pos);
        }
        pos += usize::from(sub_size);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn verified_gif_checks_pixels_and_trailer_independently_of_suffix() -> anyhow::Result<()> {
        let dir = TempDir::new()?;
        let path = dir.path().join("no-extension");
        let mut data = Vec::new();
        {
            let mut encoder = gif::Encoder::new(&mut data, 1, 1, &[0, 0, 0, 255, 255, 255])?;
            for index in [0, 1] {
                encoder.write_frame(&gif::Frame {
                    width: 1,
                    height: 1,
                    delay: 5,
                    buffer: std::borrow::Cow::Owned(vec![index]),
                    ..Default::default()
                })?;
            }
        }
        fs::write(&path, &data)?;
        assert!(is_verified_gif(&path)?);
        fs::write(&path, &data[..data.len() - 1])?;
        assert!(is_verified_gif(&path).is_err());
        data.extend_from_slice(b"extra stream");
        fs::write(&path, data)?;
        assert!(is_verified_gif(&path).is_err());
        let fake = dir.path().join("video.gif");
        fs::write(&fake, b"\0\0\0\x18ftypisom")?;
        assert!(!is_verified_gif(&fake)?);
        Ok(())
    }

    #[test]
    fn gif_motion_compares_displayed_pixels_and_checks_the_entire_stream() -> anyhow::Result<()> {
        use gif::DisposalMethod::{Background, Keep, Previous};
        use std::io::Cursor;
        let encode = |disposal, index, palette, transparent| -> anyhow::Result<Vec<u8>> {
            let mut data = Vec::new();
            {
                let mut encoder = gif::Encoder::new(&mut data, 2, 1, &[0, 0, 0, 255, 255, 255])?;
                encoder.write_frame(&gif::Frame {
                    width: 2,
                    height: 1,
                    dispose: disposal,
                    buffer: (&[0, 1][..]).into(),
                    ..Default::default()
                })?;
                encoder.write_frame(&gif::Frame {
                    left: 1,
                    width: 1,
                    height: 1,
                    delay: 7,
                    palette,
                    transparent,
                    buffer: vec![index].into(),
                    ..Default::default()
                })?;
            }
            Ok(data)
        };
        // Different local index and frame rectangle, same displayed white pixel.
        let same = encode(Keep, 0, Some(vec![255; 6]), None)?;
        assert_eq!(gif_motion_reader(Cursor::new(same))?, GifMotion::Still);
        let transparent = encode(Keep, 0, None, Some(0))?;
        assert_eq!(
            gif_motion_reader(Cursor::new(transparent))?,
            GifMotion::Still
        );
        for animated in [
            encode(Keep, 1, Some(vec![0; 6]), None)?,
            encode(Previous, 0, None, Some(0))?,
            encode(Background, 1, None, None)?,
        ] {
            assert_eq!(
                gif_motion_reader(Cursor::new(&animated))?,
                GifMotion::Animated
            );
            assert!(gif_motion_reader(Cursor::new(&animated[..animated.len() - 1])).is_err());
        }
        let bad_index = encode(Keep, 2, None, None)?;
        assert!(gif_motion_reader(Cursor::new(bad_index)).is_err());
        let referenced = encode(Keep, 2, None, Some(2))?;
        assert!(gif_motion_reader(Cursor::new(referenced)).is_err());
        for (dispose, index, expected) in [
            (Keep, 0, GifMotion::Animated),
            (Keep, 1, GifMotion::Still),
            (Background, 1, GifMotion::Animated),
            (Previous, 1, GifMotion::Animated),
        ] {
            let data = encode(
                dispose,
                index,
                Some(vec![0, 0, 0, 255, 255, 255]),
                Some(255),
            )?;
            assert_eq!(gif_motion_reader(Cursor::new(data))?, expected);
        }
        Ok(())
    }

    #[test]
    fn gif_scan_requires_complete_subblocks_and_unambiguous_loop_control() -> anyhow::Result<()> {
        let header = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff";
        let frame = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x44\x01\x00";
        let control = b"\x21\xff\x0bANIMEXTS1.0\x03\x01\x05\x00\x00";
        let other = b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00";
        let valid = [header.as_slice(), control, frame, b";"].concat();
        let scan = |bytes: &[u8]| scan_gif_headers_from_bytes(bytes, |_| {});
        assert_eq!(scan(&valid)?.loop_count, Some(5));
        assert!(scan(&[header.as_slice(), control, other, frame, b";"].concat()).is_err());
        assert!(scan(&valid[..valid.len() - 2]).is_err());
        let incomplete = [
            header.as_slice(),
            frame,
            b"\x21\xff\x0bXMP DataXMP\x07<r/>;",
        ]
        .concat();
        let mut spans = Vec::new();
        assert!(scan_gif_headers_from_bytes(&incomplete, |span| spans.push(span)).is_err());
        assert_eq!(spans.len(), 0);
        Ok(())
    }

    #[test]
    fn gif_checksum_requires_exact_payload_and_complete_frames() -> anyhow::Result<()> {
        use md5::{Digest, Md5};
        use std::io::Cursor;
        let header = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff";
        let frame = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x44\x01\x00";
        let white = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x4c\x01\x00";
        let checksummed = |bytes: &[u8]| [bytes, &Md5::digest(bytes)].concat();
        let gif = [header.as_slice(), frame, white, b";"].concat();
        let mut checked = checksummed(&gif);
        assert_eq!(
            gif_motion_reader(Cursor::new(&checked))?,
            GifMotion::Animated
        );
        assert!(verify_gif_reader(Cursor::new(&checked))?);
        let still = checksummed(&[header.as_slice(), frame, b";"].concat());
        assert_eq!(gif_motion_reader(Cursor::new(&still))?, GifMotion::Still);
        assert!(scan_gif_headers_from_bytes(&still, |_| {})?.needs_original_container);
        assert!(gif_motion_reader(Cursor::new(checksummed(&gif[..gif.len() - 1]))).is_err());
        assert!(gif_motion_reader(Cursor::new(&checked[..checked.len() - 1])).is_err());
        checked.push(0);
        assert!(gif_motion_reader(Cursor::new(&checked)).is_err());
        checked.pop();
        checked[13] ^= 1;
        assert!(gif_motion_reader(Cursor::new(&checked)).is_err());
        Ok(())
    }

    #[test]
    fn verified_gif_accepts_only_padding_after_a_decoded_image() -> anyhow::Result<()> {
        let image = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x44\x01\x00;";
        let mut padded = image.to_vec();
        padded.extend_from_slice(b"\r\n\t ");
        padded.extend(std::iter::repeat_n(0, 24 * 1024));
        assert!(verify_gif_reader(std::io::Cursor::new(&padded))?);
        for payload in [image.as_slice(), b"data".as_slice(), b"\xff".as_slice()] {
            let stream = [padded.as_slice(), payload].concat();
            let error = verify_gif_reader(std::io::Cursor::new(stream))
                .expect_err("unverified trailing data");
            assert!(error.to_string().contains("non-padding data follows"));
        }
        let missing_trailer = [&image[..image.len() - 1], b"\0\n "].concat();
        assert!(verify_gif_reader(std::io::Cursor::new(missing_trailer)).is_err());
        let empty = [&image[..19], b";\0"].concat();
        let error = verify_gif_reader(std::io::Cursor::new(empty))
            .expect_err("a palette alone is not an image");
        assert!(error.to_string().contains("no image frames"));
        Ok(())
    }

    #[test]
    fn verified_gif_accepts_legacy_lzw_termination_only_for_complete_frames() -> anyhow::Result<()>
    {
        let dir = TempDir::new()?;
        let path = dir.path().join("animation.gif");
        let screen = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff";
        let frame = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02";
        let without_end_code = b"\x01\x04\x00"; // clear + one pixel + sub-block terminator
        let with_end_code = b"\x01\x44\x01\x01\x00"; // end code split across sub-blocks
        let animation = [
            screen.as_slice(),
            frame,
            without_end_code,
            frame,
            with_end_code,
            b";",
        ]
        .concat();
        fs::write(&path, &animation)?;
        assert!(is_verified_gif(&path)?);
        let error =
            gif_motion(&path).expect_err("new GIF admissions require a complete LZW stream");
        assert_eq!(gif_content_failure(&error), Some("gif_missing_end_code"));
        for invalid in [
            [
                screen.as_slice(),
                frame,
                without_end_code,
                frame,
                b"\x01\x2c\x00;",
            ]
            .concat(), // no pixels in last frame
            [screen.as_slice(), frame, b"\x02\x04\x01\x00;"].concat(), // extra decoded pixel
            [screen.as_slice(), frame, b"\x01\x04;"].concat(), // missing sub-block terminator
            animation[..animation.len() - 1].to_vec(),         // missing GIF trailer
        ] {
            fs::write(&path, invalid)?;
            assert!(is_verified_gif(&path).is_err());
        }
        Ok(())
    }

    #[test]
    fn test_scan_gif_headers_invalid_too_small() {
        let temp = TempDir::new().unwrap();
        let path = temp.path().join("small.gif");
        fs::write(&path, b"GIF89a").unwrap();

        let result = scan_gif_headers(&path);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("too small"));
    }

    #[test]
    fn test_scan_gif_headers_invalid_magic() {
        let temp = TempDir::new().unwrap();
        let path = temp.path().join("bad_magic.gif");
        let mut data = vec![0u8; 20];
        data[0..6].copy_from_slice(b"NOTGIF");
        fs::write(&path, &data).unwrap();

        let result = scan_gif_headers(&path);
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("Invalid GIF magic")
        );
    }

    #[test]
    fn test_scan_gif_headers_valid_static() {
        let temp = TempDir::new().unwrap();
        let path = temp.path().join("static.gif");

        // A minimal valid static 1x1 GIF
        let gif_data: [u8; 35] = [
            0x47, 0x49, 0x46, 0x38, 0x39, 0x61, // GIF89a
            0x01, 0x00, 0x01, 0x00, // Width 1, Height 1
            0x80, 0x00, 0x00, // GCT flags (1 color, 2 bytes)
            0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, // Colors
            0x2C, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, // Image Descriptor
            0x02, 0x02, 0x44, 0x01, 0x00, // Image Data
            0x3B, // Trailer
        ];

        fs::write(&path, gif_data).unwrap();

        let scan = scan_gif_headers(&path).unwrap();
        assert_eq!(scan.frame_count, 1);
        assert!(!scan.has_transparency);
        assert_eq!(scan.palette_size, Some(2));
        // Static GIF with no GCE: no delays → duration must be None, not Some(0.0)
        assert_eq!(
            scan.duration_secs, None,
            "static GIF with no frame delays must not emit Some(0.0)"
        );
    }

    #[test]
    fn test_scan_gif_zero_delay_frames_returns_none_duration() {
        // Regression: GIF with all-zero frame delays must return duration_secs=None.
        // Previously returned Some(0.0), which overwrote ffprobe duration and then
        // failed validate_loop_training_sample's `duration_secs > 0` invariant.
        let temp = TempDir::new().unwrap();
        let path = temp.path().join("zero_delay.gif");

        // Minimal GIF89a with one GCE (delay=0x0000) followed by one frame.
        // GIF89a header + LSD (no GCT) = 13 bytes
        // GCE block: 0x21 0xF9 0x04 <packed=0> <delay_lo=0> <delay_hi=0> <trans=0> 0x00
        // Image descriptor: 0x2C + 9 bytes + no LCT
        // Minimal image data: LZW min=2, block=2, data, block-term
        let gif_data: Vec<u8> = vec![
            // Header
            0x47, 0x49, 0x46, 0x38, 0x39, 0x61,
            // Logical Screen Descriptor (6 bytes): 1x1, no GCT
            0x01, 0x00, 0x01, 0x00, 0x00, // packed: no GCT
            0x00, // background
            0x00, // aspect
            // Graphic Control Extension (8 bytes): delay = 0
            0x21, 0xF9, 0x04, 0x00, // packed
            0x00, 0x00, // delay = 0 centiseconds
            0x00, // transparent index
            0x00, // block terminator
            // Image Descriptor (10 bytes)
            0x2C, 0x00, 0x00, 0x00, 0x00, // left, top
            0x01, 0x00, 0x01, 0x00, // width, height
            0x00, // packed: no LCT
            // Image Data
            0x02, // LZW minimum code size
            0x02, // sub-block size
            0x4C, 0x01, // compressed data
            0x00, // sub-block terminator
            // Trailer
            0x3B,
        ];

        fs::write(&path, &gif_data).unwrap();
        let scan = scan_gif_headers(&path).unwrap();
        assert_eq!(scan.frame_count, 1);
        assert_eq!(
            scan.duration_secs, None,
            "GIF with all-zero frame delays must return duration_secs=None, not Some(0.0)"
        );
    }
}
