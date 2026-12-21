//! Structural GIF recovery. Never synthesize raster codes or discard opaque data.

use std::io::Cursor;

type Recovery<T> = Result<T, &'static str>;
const INVALID: &str = "gif_invalid";
const SHORT: &str = "gif_incomplete";
const LIMIT: &str = "gif_repair_limit";
const AMBIGUOUS: &str = "gif_ambiguous_lzw";
const MAX_BYTES: usize = 64 << 20;

const fn palette_len(packed: u8) -> usize {
    if packed & 0x80 == 0 {
        0
    } else {
        6 << (packed & 7)
    }
}

fn area(size: &[u8]) -> Recovery<usize> {
    let &[a, b, c, d] = size else {
        return Err(SHORT);
    };
    let pixels = usize::from(u16::from_le_bytes([a, b])) * usize::from(u16::from_le_bytes([c, d]));
    match pixels {
        0 => Err(INVALID),
        1..=8_388_608 => Ok(pixels),
        _ => Err(LIMIT),
    }
}

// Track the length of each LZW string. Only literals can introduce new colors.
fn complete_raster(
    blocks: &mut Vec<u8>,
    min: u8,
    pixels: usize,
    colors: usize,
    transparent: Option<u8>,
) -> Recovery<bool> {
    if !(2..=8).contains(&min) || colors == 0 {
        return Err(INVALID);
    }
    let clear = 1usize << min;
    let end = clear + 1;
    let mut width = min + 1;
    let mut next = end + 1;
    let mut lengths = [0u16; 4096];
    let (mut previous, mut count) = (0u16, 0usize);
    let (mut bits, mut available) = (0usize, 0u8);
    let mut pos = 0;
    let mut last = 0;
    let mut expand = false;
    let mut possible_padding = false;
    while blocks[pos] != 0 {
        last = pos;
        let limit = pos + 1 + usize::from(blocks[pos]);
        pos += 1;
        while pos < limit {
            bits |= usize::from(blocks[pos]) << available;
            available += 8;
            pos += 1;
            while available >= width {
                let code = bits & ((1 << width) - 1);
                let was_padding = available < 8 && code == 0;
                bits >>= width;
                available -= width;
                if code == end {
                    if count < pixels {
                        return Err(SHORT);
                    }
                    if count != pixels || pos != blocks.len() - 1 {
                        return Err(INVALID);
                    }
                    return Ok(expand);
                }
                if code == clear {
                    width = min + 1;
                    next = end + 1;
                    previous = 0;
                    continue;
                }
                if code > next || (code == next && previous == 0) {
                    return Err(INVALID);
                }
                let len = if code < clear {
                    if code >= colors {
                        if transparent.map(usize::from) != Some(code) {
                            return Err("gif_palette_index");
                        }
                        expand = true;
                    }
                    1
                } else if code == next {
                    previous + 1
                } else {
                    lengths[code]
                };
                count += usize::from(len);
                if count > pixels {
                    return Err(INVALID);
                }
                possible_padding = was_padding;
                if previous != 0 && next < 4096 {
                    lengths[next] = previous + 1;
                    next += 1;
                    if next == 1 << width && width < 12 {
                        width += 1;
                    }
                }
                previous = len;
            }
        }
    }
    if count < pixels {
        return Err(SHORT);
    }
    // Some 8-bit writers flush a zero byte on an exact byte boundary. After
    // all pixels, that byte alone cannot encode a 9–12 bit literal.
    let zero_fill =
        bits == 0 && !possible_padding && (available < 8 || (min == 8 && available == 8));
    let partial_end = bits != 0 && bits == end & ((1 << available) - 1);
    if previous == 0 || !(zero_fill || partial_end) {
        return Err(AMBIGUOUS);
    }
    blocks.pop();
    let suffix = (end >> available).to_le_bytes();
    if zero_fill && available != 0 {
        *blocks.last_mut().ok_or(SHORT)? |= (end << (8 - available)).to_le_bytes()[0];
    }
    for &byte in &suffix[..usize::from((width - available).div_ceil(8))] {
        if blocks[last] == 255 {
            last = blocks.len();
            blocks.push(0);
        }
        blocks[last] += 1;
        blocks.push(byte);
    }
    blocks.push(0);
    Ok(expand)
}

fn append_frame(
    bytes: &[u8],
    start: usize,
    global: &[u8],
    transparent: Option<u8>,
    out: &mut Vec<u8>,
) -> Recovery<usize> {
    let descriptor = bytes.get(start..start + 10).ok_or(SHORT)?;
    let pixels = area(&descriptor[5..9])?;
    let local = palette_len(descriptor[9]);
    let code_pos = start + 10 + local;
    let min = *bytes.get(code_pos).ok_or(SHORT)?;
    let palette = if local == 0 {
        global
    } else {
        &bytes[start + 10..code_pos]
    };
    let finish = super::skip_sub_blocks(bytes, code_pos + 1).map_err(|_| SHORT)?;
    let mut blocks = bytes[code_pos + 1..finish].to_vec();
    if complete_raster(&mut blocks, min, pixels, palette.len() / 3, transparent)? {
        // Only the out-of-table transparent index was selected. Pad a local
        // palette without changing any visible color or the global table.
        let size = (usize::from(transparent.ok_or(INVALID)?) + 1).next_power_of_two();
        out.extend_from_slice(&descriptor[..9]);
        out.push(
            (descriptor[9] & 0xf8) | 0x80 | u8::try_from(size.ilog2() - 1).map_err(|_| INVALID)?,
        );
        out.extend_from_slice(palette);
        out.resize(out.len() + 3 * size - palette.len(), 0);
        out.push(min);
    } else {
        out.extend_from_slice(&bytes[start..=code_pos]);
    }
    out.extend_from_slice(&blocks);
    Ok(finish)
}

fn verify_animation(before: &[u8], after: &[u8], count: usize) -> Recovery<()> {
    let layout = super::verified_gif_layout(Cursor::new(after), true).map_err(|_| INVALID)?;
    if usize::try_from(layout.frames) != Ok(count) {
        return Err(INVALID);
    }
    let decode = |data| {
        image::ImageReaderOptions::with_format(Cursor::new(data), image::ImageFormat::Gif)
            .into_reader()
            .map(image::ImageReader::into_frames)
            .map_err(|_| INVALID)
    };
    let mut old = decode(before)?;
    let mut new = decode(after)?;
    let mut first = None;
    let mut animated = false;
    for _ in 0..count {
        let original = old.next().ok_or(SHORT)?.map_err(|_| INVALID)?;
        let repaired = new.next().ok_or(SHORT)?.map_err(|_| INVALID)?;
        if original.delay() != repaired.delay() || original.buffer() != repaired.buffer() {
            return Err(INVALID);
        }
        if let Some(ref frame) = first {
            animated |= original.buffer() != frame;
        } else {
            first = Some(original.into_buffer());
        }
    }
    if !animated {
        return Err("gif_not_animated");
    }
    Ok(())
}

// Some writers put a zero length before a final URI comment. Restore only its length.
fn comment_length(data: &[u8]) -> Option<u8> {
    let text = data.strip_prefix(b"!\xfe\0")?.strip_suffix(b"\0;")?;
    let length = u8::try_from(text.len()).ok()?;
    let (scheme, body) = std::str::from_utf8(text).ok()?.split_once("://")?;
    (scheme.starts_with(|c: char| c.is_ascii_alphabetic())
        && scheme
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"+.-".contains(&b))
        && !body.is_empty()
        && body
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"./%_~-".contains(&b)))
    .then_some(length)
}

/// Recover a separate animated GIF copy. Cleanup requires independent delivery proof.
///
/// # Errors
/// Returns a privacy-safe reason when structural recovery cannot be verified.
pub fn repair_gif(bytes: &[u8]) -> Recovery<Vec<u8>> {
    use md5::{Digest, Md5};
    if bytes.len() > MAX_BYTES {
        return Err(LIMIT);
    }
    if crate::image_formats::gif::has_c2pa_application_extension(bytes).map_err(|_| INVALID)? {
        return Err("gif_signed");
    }
    let header = bytes.get(..13).ok_or(SHORT)?;
    let canvas = area(&header[6..10])?;
    let mut pos = 13 + palette_len(header[10]);
    let mut out = Vec::with_capacity(bytes.len() + 8192);
    out.extend_from_slice(bytes.get(..pos).ok_or(SHORT)?);
    let global = &bytes[13..pos];
    let mut frames = 0usize;
    let mut control = None;
    let mut blocks = 0;
    while let Some(&id) = bytes.get(pos) {
        blocks += 1;
        if blocks > 32768 || out.len() > MAX_BYTES + (8 << 20) {
            return Err(LIMIT);
        }
        match id {
            b'!' => {
                let label = *bytes.get(pos + 1).ok_or(SHORT)?;
                if label == 0xfe
                    && frames >= 2
                    && control.is_none()
                    && let Some(length) = comment_length(&bytes[pos..])
                {
                    out.extend_from_slice(&[b'!', label, length]);
                    out.extend_from_slice(&bytes[pos + 3..bytes.len() - 1]);
                    pos = bytes.len() - 1;
                    break;
                }
                let finish = super::skip_sub_blocks(bytes, pos + 2).map_err(|_| SHORT)?;
                if label == 0xf9 {
                    if control.is_some() || finish != pos + 8 || bytes[pos + 2] != 4 {
                        return Err(INVALID);
                    }
                    control = Some((bytes[pos + 3] & 1 != 0).then_some(bytes[pos + 6]));
                } else {
                    match label {
                        1 if bytes[pos + 2] == 12 => control = None,
                        0xfe => {}
                        0xff if bytes[pos + 2] == 11 => {}
                        _ => return Err("gif_unknown_block"),
                    }
                }
                out.extend_from_slice(&bytes[pos..finish]);
                pos = finish;
            }
            b',' => {
                frames += 1;
                if frames > 8192 || frames.saturating_mul(canvas) > 256_000_000 {
                    return Err(LIMIT);
                }
                pos = append_frame(bytes, pos, global, control.take().flatten(), &mut out)?;
            }
            b';' => break,
            _ => return Err("gif_unknown_block"),
        }
    }
    if control.is_some() {
        return Err(SHORT);
    }
    if frames < 2 {
        return Err("gif_not_animated");
    }
    out.push(b';');
    if pos < bytes.len() {
        let tail = &bytes[pos + 1..];
        if super::is_checksum_length(tail.len())
            && super::gif_checksums(Md5::new_with_prefix(&bytes[..=pos]), tail.len() / 16)
                .flatten()
                .eq(tail.iter().copied())
        {
            out.extend(super::gif_checksums(Md5::new_with_prefix(&out), tail.len() / 16).flatten());
        } else if tail.iter().all(|&b| b == 0 || b.is_ascii_whitespace()) {
            out.extend_from_slice(tail);
        } else {
            let payload = tail.trim_ascii_start();
            return Err(
                if payload.starts_with(b"GIF87a") || payload.starts_with(b"GIF89a") {
                    "gif_appended_stream"
                } else if payload.trim_ascii_end() == b";" {
                    "gif_repeat_trailer"
                } else {
                    "gif_trailing_data"
                },
            );
        }
    }
    if out == bytes {
        return Err("gif_unchanged");
    }
    super::scan_gif_headers_from_bytes(&out, |_| {}).map_err(|_| INVALID)?;
    verify_animation(bytes, &out, frames)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &[u8] = b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xff\xff\xff";
    const FRAME: &[u8] = b",\0\0\0\0\x01\0\x01\0\0\x02";
    const BLACK: &[u8] = b"\x02\x44\x01\0";
    const WHITE: &[u8] = b"\x02\x4c\x01\0";
    const LEGACY: &[u8] = b"\x01\x0c\0";

    fn sample(data: &[u8], tail: &[u8]) -> Vec<u8> {
        [
            HEADER,
            b"!\xff\x0bNETSCAPE2.0\x03\x01\x02\0\0!\xfe\x03tag\0",
            FRAME,
            BLACK,
            b"!\xf9\x04\x08\x0c\0\0\0",
            FRAME,
            data,
            tail,
        ]
        .concat()
    }

    #[test]
    fn gif_repair_restores_only_the_missing_structural_bytes() {
        let good = sample(WHITE, b";");
        assert_eq!(repair_gif(&sample(&[1, 0x4c, 0], b";")).unwrap(), good);
        for damaged in [
            sample(LEGACY, b";"),
            sample(WHITE, b""),
            sample(LEGACY, b""),
        ] {
            assert_eq!(repair_gif(&damaged).unwrap(), good);
        }
        assert_eq!(repair_gif(&good), Err("gif_unchanged"));
        assert_eq!(
            repair_gif(&sample(LEGACY, b";\n")).unwrap(),
            sample(WHITE, b";\n")
        );
        assert_eq!(repair_gif(&sample(BLACK, b"")), Err("gif_not_animated"));
    }

    #[test]
    fn gif_repair_restores_only_a_complete_terminal_uri_comment() {
        let damaged = sample(WHITE, b"!\xfe\0x://a.b\0;");
        let good = sample(WHITE, b"!\xfe\x07x://a.b\0;");
        assert_eq!(repair_gif(&damaged), Ok(good));
        for tail in [
            b"!\xfe\0x://a.b;".as_slice(),
            b"!\xfe\0x://a.b\0;extra",
            b"!\xfe\0x://a.b\0,;",
            b"!\xfe\0x://\0;",
            b"!\xfe\0payload\0;",
        ] {
            assert!(repair_gif(&sample(WHITE, tail)).is_err());
        }
    }

    #[test]
    fn gif_repair_tracks_width_changes_across_subblocks() {
        // CLEAR, 1, 0, 1 (3 bits), code 6 => 1,0 (4 bits), then EOI.
        let mut split = vec![1, 0x0c, 1, 0x62, 0];
        assert!(!complete_raster(&mut split, 2, 5, 2, None).unwrap());
        assert_eq!(split, [1, 0x0c, 2, 0x62, 5, 0]);
        let mut header = HEADER.to_vec();
        header[6] = 5;
        let mut descriptor = FRAME.to_vec();
        descriptor[5] = 5;
        let make =
            |data: &[u8]| [header.as_slice(), FRAME, BLACK, &descriptor, data, b";"].concat();
        assert_eq!(
            repair_gif(&make(&[1, 0x0c, 1, 0x62, 0])).unwrap(),
            make(&split)
        );
    }

    #[test]
    fn gif_repair_accepts_a_zero_pad_byte_only_after_a_complete_wide_raster() {
        // Seven indices after CLEAR occupy exactly nine bytes at nine bits per code.
        let mut header = HEADER.to_vec();
        header[6] = 7;
        let mut descriptor = FRAME.to_vec();
        descriptor[5] = 7;
        descriptor[10] = 8;
        let codes: [u8; 9] = [0, 3, 4, 8, 16, 32, 64, 128, 0];
        let make = |last: &[u8]| {
            [
                header.as_slice(),
                FRAME,
                BLACK,
                &descriptor,
                &[9],
                &codes,
                last,
                b";",
            ]
            .concat()
        };
        let good = make(&[2, 1, 1, 0]);
        assert_eq!(repair_gif(&make(&[1, 0, 0])), Ok(good));
        assert!(repair_gif(&make(&[1, 2, 0])).is_err());
        assert!(repair_gif(&make(&[2, 0, 0, 0])).is_err());
        let mut short = vec![10];
        short.extend(codes);
        short.extend([0, 0]);
        assert_eq!(complete_raster(&mut short, 8, 8, 2, None), Err(SHORT));
    }

    #[test]
    fn gif_repair_rejects_ambiguous_pixels_truncation_and_opaque_content() {
        for data in [
            &[1, 0x04, 0][..],
            &[1, 0x8c, 0],
            &[2, 0x0c, 0, 0],
            &[1, 0x2c, 0],
            &[1, 0x0c],
        ] {
            assert!(repair_gif(&sample(data, b";")).is_err());
        }
        assert_eq!(
            repair_gif(&sample(LEGACY, b";payload")),
            Err("gif_trailing_data")
        );
        assert_eq!(repair_gif(&sample(LEGACY, b"?;")), Err("gif_unknown_block"));
        assert_eq!(
            repair_gif(&sample(LEGACY, b";;")),
            Err("gif_repeat_trailer")
        );
        assert_eq!(
            repair_gif(&sample(LEGACY, b";GIF89a")),
            Err("gif_appended_stream")
        );
        assert_eq!(repair_gif(&sample(&[1, 0x2c, 0], b";")), Err(SHORT));
        assert_eq!(
            repair_gif(&sample(WHITE, b"!\xf9\x04\x08\x0c\0\0\0;")),
            Err(SHORT)
        );
        let issue = super::super::gif_motion_reader(Cursor::new(sample(WHITE, b"?;"))).unwrap_err();
        assert_eq!(
            super::super::gif_content_failure(&issue),
            Some("gif_unknown_block")
        );
        assert_eq!(
            repair_gif(&sample(LEGACY, b"!\xff\x0bC2PA_GIF\x01\0\0\0;")),
            Err("gif_signed")
        );
        let mut huge = sample(LEGACY, b";");
        huge[6..10].fill(255);
        assert_eq!(repair_gif(&huge), Err(LIMIT));
        let small = sample(LEGACY, b";");
        for end in 0..small.len() - 1 {
            assert!(repair_gif(&small[..end]).is_err());
        }
    }

    #[test]
    fn gif_repair_never_guesses_a_missing_color() {
        let bad = &[2, 0x54, 1, 0];
        assert_eq!(repair_gif(&sample(bad, b";")), Err("gif_palette_index"));
        let transparent = [
            HEADER,
            b"!\xf9\x04\x01\x01\0\x02\0",
            FRAME,
            bad,
            FRAME,
            WHITE,
            b";",
        ]
        .concat();
        let fixed = repair_gif(&transparent).unwrap();
        assert_eq!(&fixed[..HEADER.len()], HEADER);
        assert_eq!(fixed.len(), transparent.len() + 12);
    }
}
