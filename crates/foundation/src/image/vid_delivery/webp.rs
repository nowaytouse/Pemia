//! Optimize lossless frame data without flattening the animation or recoding VP8.
use crate::image_formats::webp::{self as riff, RiffChunk, parse_chunk};
use ::webp::{Decoder, Encoder, WebPConfig, WebPImage};
use anyhow::{Context, Result, ensure};
use std::io::{Cursor, Read, Write};
use std::path::Path;

fn read(path: &Path) -> Result<Vec<u8>> {
    let file = crate::io_utils::open_regular_nofollow(path)?;
    let size = file.metadata()?.len();
    if size > super::repack::FILE_LIMIT {
        return Err(super::KeepSource("WebP outside verification budget").into());
    }
    ensure!(size >= 12, "Truncated WebP header");
    let mut bytes = Vec::with_capacity(usize::try_from(size)?);
    file.take(size + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() == usize::try_from(size)?
            && bytes[4..8] == u32::try_from(size - 8)?.to_le_bytes(),
        "WebP has trailing data or changed during read"
    );
    Ok(bytes)
}

fn chunks(bytes: &[u8]) -> Result<Vec<RiffChunk<'_>>> {
    // Also validates mixed VP8 / VP8L frame geometry against the canvas.
    riff::detect_webp_animation_is_lossless(bytes)?;
    let (w, h) = riff::dimensions_from_bytes(bytes).context("Missing WebP canvas")?;
    let pixels = u64::from(w) * u64::from(h);
    let mut chunks = Vec::new();
    let mut pos = 12;
    let mut frames = 0_u64;
    while pos < bytes.len() {
        let (chunk, next) = parse_chunk(bytes, pos, bytes.len(), "animation")?;
        let body = chunk.payload;
        match &chunk.id {
            b"VP8X"
                if pos == 12 && body.len() == 10 && body[0] & 0xc3 == 2 && body[1..4] == [0; 3] => {
            }
            b"ANIM" if body.len() == 6 => (),
            b"ANMF" if body.len() >= 24 && body[15] & !3 == 0 => {
                frames += 1;
                frame_part(body)?;
            }
            b"ICCP" | b"EXIF" | b"XMP " => (),
            _ => return Err(super::KeepSource("Unrecognized or protected WebP chunks").into()),
        }
        if chunks.len() >= 2048 {
            return Err(super::KeepSource("WebP chunk budget exceeded").into());
        }
        chunks.push(chunk);
        pos = next;
    }
    if !(2..=1024).contains(&frames)
        || pixels > 16 * 1024 * 1024
        || pixels * frames > 128 * 1024 * 1024
        || riff::xmp_reason(bytes)?.is_some()
    {
        return Err(super::KeepSource("Unsupported or oversized WebP animation").into());
    }
    Ok(chunks)
}

// The second slice is the entire immutable VP8 color chunk, including padding.
fn frame_part(frame: &[u8]) -> Result<(&[u8], &[u8])> {
    let (first, next) = parse_chunk(frame, 16, frame.len(), "frame")?;
    match &first.id {
        b"VP8L" if first.payload.len() > 5 && next == frame.len() => Ok((&frame[16..], &[])),
        b"VP8 " if next == frame.len() => Ok((&[], &frame[16..])),
        b"ALPH" if first.payload.first().is_some_and(|flags| flags & 0xf2 == 0) => {
            let (color, end) = parse_chunk(frame, next, frame.len(), "alpha frame")?;
            ensure!(
                color.id == *b"VP8 " && end == frame.len(),
                "Invalid WebP alpha frame"
            );
            if first.payload[0] & 1 == 0 {
                let image = ::webp::BitstreamFeatures::new(color.payload)
                    .context("Missing WebP alpha frame geometry")?;
                ensure!(
                    first.payload.len() == usize::try_from(image.width() * image.height())? + 1,
                    "Invalid raw WebP alpha length"
                );
            }
            Ok((&frame[16..next], &frame[next..]))
        }
        _ => Err(super::KeepSource("Unsupported WebP frame layout").into()),
    }
}

fn fragment(frame: &[u8]) -> Result<WebPImage> {
    // Decode the uncomposited rectangle. The alpha hint must not hide RGB at alpha zero.
    let mut still = b"RIFF\0\0\0\0WEBPVP8X\x0a\0\0\0\x10\0\0\0".to_vec();
    still.extend_from_slice(&frame[6..12]);
    let start = still.len();
    still.extend_from_slice(&frame[16..]);
    if &frame[16..20] == b"VP8L" {
        *still
            .get_mut(start + 12)
            .context("Missing VP8L alpha hint")? |= 0x10;
    }
    let size = u32::try_from(still.len() - 8)?;
    still[4..8].copy_from_slice(&size.to_le_bytes());
    let decoded = Decoder::new(&still)
        .decode()
        .context("Cannot decode WebP frame")?;
    ensure!(decoded.is_alpha(), "Cannot recover raw RGBA samples");
    Ok(decoded)
}

fn recompress(frame: &[u8]) -> Result<Option<Vec<u8>>> {
    let (part, color) = frame_part(frame)?;
    if part.is_empty() {
        return Ok(None);
    }
    let pixels = fragment(frame)?;
    let mut config =
        WebPConfig::new().map_err(|()| anyhow::anyhow!("WebP configuration failed"))?;
    config.exact = 1;
    config.method = 6;
    config.quality = 100.0;
    config.lossless = i32::from(color.is_empty());
    let mut mask = Vec::new();
    let input = if color.is_empty() {
        &pixels[..]
    } else {
        // Request libwebp's lossless ALPH plane on blank RGB. Discard its dummy VP8.
        config.alpha_quality = 100;
        config.alpha_filtering = 2;
        config.quality = 0.0;
        mask.resize(pixels.len(), 0);
        for (dst, src) in mask
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(pixels.as_chunks::<4>().0)
        {
            dst[3] = src[3];
        }
        &mask
    };
    let encoded = Encoder::from_rgba(input, pixels.width(), pixels.height())
        .encode_advanced(&config)
        .map_err(|error| anyhow::anyhow!("WebP frame compression failed: {error:?}"))?;
    let mut pos = 12;
    while pos < encoded.len() {
        let (chunk, next) = parse_chunk(&encoded, pos, encoded.len(), "encoded frame")?;
        if chunk.id == part[..4]
            && next - pos < part.len()
            && (!color.is_empty() || chunk.payload.get(..5) == part.get(8..13))
        {
            let mut updated = frame[..16].to_vec();
            updated.extend_from_slice(&encoded[pos..next]);
            updated.extend_from_slice(color);
            return Ok(Some(updated));
        }
        pos = next;
    }
    Ok(None)
}

fn append(bytes: &mut Vec<u8>, id: [u8; 4], payload: &[u8]) -> Result<()> {
    bytes.extend_from_slice(&id);
    bytes.extend_from_slice(&u32::try_from(payload.len())?.to_le_bytes());
    bytes.extend_from_slice(payload);
    if !payload.len().is_multiple_of(2) {
        bytes.push(0);
    }
    Ok(())
}

pub(super) fn optimize(source: &Path, candidate: &Path) -> Result<bool> {
    match stage(source, candidate) {
        Err(error) if error.is::<super::KeepSource>() => Ok(false),
        result => result,
    }
}

fn stage(source: &Path, candidate: &Path) -> Result<bool> {
    let original = read(source)?;
    let mut output = Vec::with_capacity(original.len());
    output.extend_from_slice(&original[..12]);
    for chunk in chunks(&original)? {
        crate::batch_control::checkpoint()?;
        if chunk.id == *b"ANMF"
            && let Some(smaller) = recompress(chunk.payload)?
        {
            append(&mut output, chunk.id, &smaller)?;
        } else {
            append(&mut output, chunk.id, chunk.payload)?;
        }
    }
    if output.len() >= original.len() {
        return Ok(false);
    }
    let size = u32::try_from(output.len() - 8)?;
    output[4..8].copy_from_slice(&size.to_le_bytes());
    drop(original);
    let mut file = tempfile::NamedTempFile::new_in(
        candidate
            .parent()
            .context("Missing WebP staging directory")?,
    )?;
    file.write_all(&output)?;
    drop(output);
    verify(source, file.path())?;
    file.persist_noclobber(candidate)?;
    Ok(true)
}

fn playback(bytes: &[u8], count: usize) -> Result<Vec<blake3::Hash>> {
    let reader =
        image::ImageReaderOptions::with_format(Cursor::new(bytes), image::ImageFormat::WebP)
            .into_reader()?;
    let mut frames = Vec::new();
    for frame in reader.into_frames() {
        crate::batch_control::checkpoint()?;
        frames.push(blake3::hash(frame?.buffer().as_raw()));
    }
    ensure!(
        frames.len() == count && frames.windows(2).any(|pair| pair[0] != pair[1]),
        "Incomplete or static WebP animation"
    );
    Ok(frames)
}

pub(super) fn verify(source: &Path, candidate: &Path) -> Result<()> {
    let before = read(source)?;
    let after = read(candidate)?;
    let original = chunks(&before)?;
    let output = chunks(&after)?;
    ensure!(
        after.len() < before.len() && original.len() == output.len(),
        "WebP size or chunk count mismatch"
    );
    let mut frames = 0;
    for (left, right) in original.into_iter().zip(output) {
        ensure!(left.id == right.id, "WebP chunk order changed");
        if left.id != *b"ANMF" {
            ensure!(
                left.payload == right.payload,
                "WebP metadata, canvas or loop changed"
            );
            continue;
        }
        frames += 1;
        if left.payload != right.payload {
            crate::batch_control::checkpoint()?;
            let (a, old_color) = frame_part(left.payload)?;
            let (b, new_color) = frame_part(right.payload)?;
            ensure!(
                left.payload[..16] == right.payload[..16]
                    && old_color == new_color
                    && b.len() < a.len()
                    && a.get(..4) == b.get(..4)
                    && (!old_color.is_empty() || a.get(8..13) == b.get(8..13))
                    && fragment(left.payload)?[..] == fragment(right.payload)?[..],
                "WebP frame {frames} timing, controls or raw samples changed"
            );
        }
    }
    ensure!(
        playback(&before, frames)? == playback(&after, frames)?,
        "WebP playback changed"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn fixture(hidden: u8) -> Result<Vec<u8>> {
        let mut file = b"RIFF\0\0\0\0WEBP".to_vec();
        append(&mut file, *b"VP8X", &[0x16, 0, 0, 0, 47, 0, 0, 47, 0, 0])?;
        append(&mut file, *b"ANIM", &[0, 0, 0, 0, 3, 0])?;
        let mut control = [0, 0, 0, 0, 0, 0, 47, 0, 0, 47, 0, 0, 33, 0, 0, 2];
        let mut frame = control.to_vec();
        let mut rgba = [25, 31, 12, 131].repeat(48 * 48);
        rgba[..4].copy_from_slice(&[hidden, 4, 19, 0]);
        let mut config = WebPConfig::new().unwrap();
        config.lossless = 1;
        config.exact = 1;
        config.quality = 0.0;
        config.method = 0;
        let lossless = Encoder::from_rgba(&rgba, 48, 48)
            .encode_advanced(&config)
            .unwrap();
        frame.extend_from_slice(&lossless[12..]);
        append(&mut file, *b"ANMF", &frame)?;
        control[12] = 67;
        control[15] = 1;
        let mut frame = control.to_vec();
        let mut alpha = vec![128; 1 + 48 * 48];
        alpha[0] = 0;
        append(&mut frame, *b"ALPH", &alpha)?;
        let color = Encoder::from_rgb(&[200, 24, 12].repeat(48 * 48), 48, 48).encode(80.0);
        frame.extend_from_slice(&color[12..]);
        append(&mut file, *b"ANMF", &frame)?;
        append(&mut file, *b"XMP ", b"<x/>")?;
        let size = u32::try_from(file.len() - 8)?;
        file[4..8].copy_from_slice(&size.to_le_bytes());
        Ok(file)
    }

    #[test]
    fn fully_transparent_fragment_keeps_all_four_channels() -> Result<()> {
        let mut frame = [0, 0, 0, 0, 0, 0, 47, 0, 0, 47, 0, 0, 50, 0, 0, 2].to_vec();
        let encoded = Encoder::from_rgba(&[0; 48 * 48 * 4], 48, 48).encode_lossless();
        frame.extend_from_slice(&encoded[12..]);
        assert_eq!(&fragment(&frame)?[..], &[0; 48 * 48 * 4]);
        Ok(())
    }

    #[test]
    fn protected_or_trailing_data_never_publishes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("source.webp");
        let candidate = dir.path().join("candidate.webp");
        let mut bytes = fixture(0)?;
        append(&mut bytes, *b"C2PA", b"manifest")?;
        fs::write(&source, &bytes)?;
        assert!(optimize(&source, &candidate).is_err());
        let size = u32::try_from(bytes.len() - 8)?;
        bytes[4..8].copy_from_slice(&size.to_le_bytes());
        fs::write(&source, bytes)?;
        assert!(!optimize(&source, &candidate)?);
        assert!(!candidate.try_exists()?);
        Ok(())
    }

    #[test]
    fn lossless_repack_checks_variable_delays_hidden_color_and_exact_vp8() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("in.webp");
        let candidate = dir.path().join("out.webp");
        let bytes = fixture(55)?;
        fs::write(&source, &bytes)?;
        assert!(optimize(&source, &candidate)?);
        let small = read(&candidate)?;
        assert!(small.len() + 2048 < bytes.len());
        verify(&source, &candidate)?;
        assert!(optimize(&source, &candidate).is_err());
        assert_eq!(small, fs::read(&candidate)?);
        fs::write(&source, fixture(56)?)?;
        assert!(verify(&source, &candidate).is_err());
        fs::write(&source, &bytes)?;
        for (tag, offset) in [
            (b"ANMF", 20),
            (b"ANMF", 23),
            (b"VP8L", 12),
            (b"VP8 ", 21),
            (b"ANIM", 12),
            (b"XMP ", 9),
        ] {
            let mut altered = small.clone();
            let pos = altered.windows(4).position(|part| part == tag).unwrap();
            altered[pos + offset] ^= if tag == b"VP8L" { 0x10 } else { 1 };
            fs::write(&candidate, altered)?;
            assert!(verify(&source, &candidate).is_err());
        }
        Ok(())
    }
}
