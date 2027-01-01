//! Repack APNG zlib streams without converting pixels or rounding frame delays.
use super::super::png_validation::parse_apng_animation;
use anyhow::{Context, Result, ensure};
use flate2::{Compression, Decompress, FlushDecompress, Status, write::ZlibEncoder};
use std::{
    io::{Read, Write},
    path::Path,
};

use super::repack::FILE_LIMIT;

const FRAME_LIMIT: usize = 32 * 1024 * 1024;

fn read(path: &Path) -> Result<Option<Vec<u8>>> {
    let file = crate::io_utils::open_regular_nofollow(path)?;
    let size = file.metadata()?.len();
    if size > FILE_LIMIT {
        return Ok(None);
    }
    let mut bytes = Vec::with_capacity(usize::try_from(size)?);
    file.take(size + 1).read_to_end(&mut bytes)?;
    ensure!(
        u64::try_from(bytes.len())? == size,
        "APNG changed during read"
    );
    Ok(Some(bytes))
}

enum Part<'a> {
    Keep(&'a [u8]),
    Repack(Frame<'a>),
}

struct Frame<'a> {
    chunks: Vec<&'a [u8]>,
    stride: usize,
    size: usize,
}

fn length(bytes: &[u8]) -> Result<usize> {
    Ok(usize::try_from(u32::from_be_bytes(bytes[..4].try_into()?))?)
}

fn parts(data: &[u8]) -> Result<Option<Vec<Part<'_>>>> {
    // The shared parser checks all chunk bounds, CRCs, sequences, frame rectangles and IEND.
    let Some(info) = parse_apng_animation(data)? else {
        return Ok(None);
    };
    if !(2..=1024).contains(&info.frame_count) || data[28] != 0 {
        return Ok(None);
    }
    let channels = match data[25] {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => return Ok(None),
    };
    let bits = usize::from(data[24]) * channels;
    let mut dimensions = &data[16..24];
    let mut rest = &data[8..];
    let mut output = Vec::new();
    let mut stream_count = 0_u32;
    let mut remaining = 512_usize * 1024 * 1024;
    let mut chunk_count = 0;
    while !rest.is_empty() {
        chunk_count += 1;
        if chunk_count > 65_536 {
            return Ok(None);
        }
        let (chunk, tail) = rest.split_at(length(rest)? + 12);
        rest = tail;
        let kind = &chunk[4..8];
        match kind {
            b"fcTL" => {
                dimensions = &chunk[12..20];
            }
            b"IDAT" | b"fdAT" => {
                if let Some(Part::Repack(last)) = output.last_mut() {
                    ensure!(&last.chunks[0][4..8] == kind, "Mixed APNG frame chunks");
                    last.chunks.push(chunk);
                    continue;
                }
                stream_count += 1;
                let Some(stride) = length(dimensions)?
                    .checked_mul(bits)
                    .map(|n| n.div_ceil(8) + 1)
                else {
                    return Ok(None);
                };
                let Some(size) = stride.checked_mul(length(&dimensions[4..])?) else {
                    return Ok(None);
                };
                if size > FRAME_LIMIT || size > remaining {
                    return Ok(None);
                }
                remaining -= size;
                output.push(Part::Repack(Frame {
                    chunks: vec![chunk],
                    stride,
                    size,
                }));
                continue;
            }
            b"IHDR" | b"acTL" | b"PLTE" | b"IEND" | b"tRNS" | b"gAMA" | b"cHRM" | b"sRGB"
            | b"iCCP" | b"cICP" | b"cLLI" | b"mDCV" | b"bKGD" | b"sBIT" | b"sPLT" | b"hIST"
            | b"tIME" | b"pHYs" | b"eXIf" | b"iTXt" | b"tEXt" | b"zTXt" => (),
            // Signatures, unrecognised private chunks and external offsets are not relocatable.
            _ => return Ok(None),
        }
        output.push(Part::Keep(chunk));
    }
    // A frame split by unrelated ancillary chunks has no contiguous stream to rewrite.
    Ok(
        (stream_count == info.frame_count + u32::from(!info.first_frame_uses_idat))
            .then_some(output),
    )
}

impl Frame<'_> {
    fn prefix(&self) -> usize {
        if &self.chunks[0][4..8] == b"fdAT" {
            12
        } else {
            8
        }
    }

    fn inflate(&self) -> Result<Vec<u8>> {
        crate::batch_control::checkpoint()?;
        let start = self.prefix();
        let mut compressed = Vec::new();
        for chunk in &self.chunks {
            compressed.extend_from_slice(&chunk[start..chunk.len() - 4]);
        }
        let mut raw = Vec::with_capacity(self.size + 1);
        let mut decoder = Decompress::new(true);
        ensure!(
            decoder.decompress_vec(&compressed, &mut raw, FlushDecompress::Finish)?
                == Status::StreamEnd
                && decoder.total_in() == u64::try_from(compressed.len())?
                && raw.len() == self.size
                && raw.chunks_exact(self.stride).all(|row| row[0] <= 4),
            "Incomplete APNG frame or extra compressed data"
        );
        Ok(raw)
    }

    fn write(&self, out: &mut impl Write) -> Result<()> {
        let start = self.prefix();
        let original = self
            .chunks
            .iter()
            .map(|c| c.len() - start - 4)
            .sum::<usize>();
        let raw = self.inflate()?;
        let mut best = None;
        for level in [Compression::default(), Compression::best()] {
            let mut encoder = ZlibEncoder::new(Vec::new(), level);
            encoder.write_all(&raw)?;
            let stream = encoder.finish()?;
            if stream.len() >= self.chunks.len()
                && stream.len() < best.as_ref().map_or(original, Vec::len)
            {
                best = Some(stream);
            }
        }
        let Some(best) = best else {
            for chunk in &self.chunks {
                out.write_all(chunk)?;
            }
            return Ok(());
        };
        // Keep the number of chunks and every sequence word, including later fcTLs.
        let mut compressed = best.as_slice();
        for (i, chunk) in self.chunks.iter().enumerate() {
            let (payload, rest) =
                compressed.split_at(compressed.len().div_ceil(self.chunks.len() - i));
            compressed = rest;
            let mut crc = crc32fast::Hasher::new();
            crc.update(&chunk[4..start]);
            crc.update(payload);
            out.write_all(&u32::try_from(payload.len() + start - 8)?.to_be_bytes())?;
            out.write_all(&chunk[4..start])?;
            out.write_all(payload)?;
            out.write_all(&crc.finalize().to_be_bytes())?;
        }
        Ok(())
    }
}

pub(super) fn optimize(source: &Path, candidate: &Path) -> Result<bool> {
    let Some(input) = read(source)? else {
        return Ok(false);
    };
    let Some(parts) = parts(&input)? else {
        return Ok(false);
    };
    let mut staged = tempfile::NamedTempFile::new_in(
        candidate
            .parent()
            .context("Missing APNG staging directory")?,
    )?;
    staged.write_all(&input[..8])?;
    for part in parts {
        match part {
            Part::Keep(chunk) => staged.write_all(chunk)?,
            Part::Repack(frame) => frame.write(&mut staged)?,
        }
    }
    if staged.as_file().metadata()?.len() >= u64::try_from(input.len())? {
        return Ok(false);
    }
    drop(input);
    verify(source, staged.path())?;
    staged.persist_noclobber(candidate)?;
    Ok(true)
}

pub(super) fn verify(source: &Path, candidate: &Path) -> Result<()> {
    let a = read(source)?.context("APNG source exceeds limit")?;
    let b = read(candidate)?.context("APNG candidate exceeds limit")?;
    let original = parts(&a)?.context("Unsupported APNG source")?;
    let result = parts(&b)?.context("Unsupported APNG candidate")?;
    ensure!(original.len() == result.len(), "APNG layout changed");
    for (before, after) in original.iter().zip(&result) {
        match (before, after) {
            (Part::Keep(x), Part::Keep(y)) => ensure!(x == y, "APNG metadata or control changed"),
            (Part::Repack(x), Part::Repack(y)) => {
                ensure!(
                    x.stride == y.stride
                        && x.size == y.size
                        && x.chunks.len() == y.chunks.len()
                        && x.chunks
                            .iter()
                            .zip(&y.chunks)
                            .all(|(l, r)| l[4..x.prefix()] == r[4..y.prefix()]),
                    "APNG frame layout or sequence changed"
                );
                // Both chunk lists borrow the already parsed, immutable snapshots.
                // Check even identical streams for invalid deflate data and filters.
                let raw = x.inflate()?;
                ensure!(
                    x.chunks == y.chunks || raw == y.inflate()?,
                    "APNG decoded scanlines changed"
                );
            }
            _ => anyhow::bail!("APNG chunk order changed"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::tests::apng_at_depth;
    use super::*;
    use std::fs;

    fn chunk(kind: [u8; 4], payload: &[u8]) -> Result<Vec<u8>> {
        let mut bytes = u32::try_from(payload.len())?.to_be_bytes().to_vec();
        bytes.extend_from_slice(&kind);
        bytes.extend_from_slice(payload);
        bytes.extend_from_slice(&crc32fast::hash(&bytes[4..]).to_be_bytes());
        Ok(bytes)
    }

    fn frame_delay(bytes: &mut [u8], numerator: u16, denominator: u16) -> Result<()> {
        let start = bytes
            .windows(4)
            .position(|tag| tag == b"fcTL")
            .context("Missing first frame")?;
        bytes[start + 24..start + 26].copy_from_slice(&numerator.to_be_bytes());
        bytes[start + 26..start + 28].copy_from_slice(&denominator.to_be_bytes());
        let crc = crc32fast::hash(&bytes[start..start + 30]);
        bytes[start + 30..start + 34].copy_from_slice(&crc.to_be_bytes());
        Ok(())
    }

    #[test]
    fn apng_repack_keeps_fractional_delays_transparency_and_16_bit_scanlines() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("source.png");
        let dst = dir.path().join("result.png");
        let mut original = apng_at_depth(93, 16)?;
        frame_delay(&mut original, 1, 120)?;
        original.splice(33..33, chunk(*b"gAMA", &45_455_u32.to_be_bytes())?);
        let at = original
            .windows(4)
            .position(|w| w == b"fdAT")
            .context("Missing fdAT")?;
        let end = at + 4 + length(&original[at - 4..])?;
        let mut split = chunk(*b"fdAT", &original[at + 4..at + 13])?;
        let mut rest = 3_u32.to_be_bytes().to_vec();
        rest.extend_from_slice(&original[at + 13..end]);
        split.extend(chunk(*b"fdAT", &rest)?);
        original.splice(at - 4..end + 4, split);
        fs::write(&src, &original)?;
        assert!(optimize(&src, &dst)?);
        let mut result = fs::read(&dst)?;
        assert!(result.len() < original.len());
        verify(&src, &dst)?;
        assert!(optimize(&src, &dst).is_err());
        assert_eq!(fs::read(&dst)?, result);
        frame_delay(&mut result, 1, 121)?;
        fs::write(&dst, result)?;
        assert!(verify(&src, &dst).is_err());
        assert_eq!(fs::read(src)?, original);
        Ok(())
    }

    #[test]
    fn apng_repack_rejects_different_delays_that_round_to_the_same_millisecond() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("source.png");
        let dst = dir.path().join("output.png");
        let mut bytes = apng_at_depth(255, 8)?;
        frame_delay(&mut bytes, 1, 60)?;
        fs::write(&src, &bytes)?;
        fs::write(&dst, &bytes)?;
        verify(&src, &dst)?;
        frame_delay(&mut bytes, 167, 10_000)?;
        fs::write(&dst, &bytes)?;
        assert!(verify(&src, &dst).is_err());
        Ok(())
    }

    #[test]
    fn apng_repack_refuses_signatures_trailers_and_extra_zlib_bytes() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("source.png");
        let dst = dir.path().join("output.png");
        let mut bytes = apng_at_depth(50, 8)?;
        let mut signed = bytes.clone();
        signed.splice(33..33, chunk(*b"dSIG", b"synthetic")?);
        fs::write(&src, signed)?;
        assert!(!optimize(&src, &dst)?);
        fs::write(&src, &bytes)?;
        fs::write(&dst, apng_at_depth(51, 8)?)?;
        assert!(verify(&src, &dst).is_err());
        fs::remove_file(&dst)?;
        let mut trailing = bytes.clone();
        trailing.push(0);
        fs::write(&src, trailing)?;
        assert!(optimize(&src, &dst).is_err());
        let at = bytes
            .windows(4)
            .position(|w| w == b"IDAT")
            .context("Missing IDAT")?;
        let end = at + 4 + length(&bytes[at - 4..])?;
        bytes.splice(end + 4..end + 4, chunk(*b"IDAT", b"extra")?);
        fs::write(&src, &bytes)?;
        assert!(optimize(&src, &dst).is_err());
        assert!(!dst.exists());
        fs::write(&dst, &bytes)?;
        // Equal invalid streams still need a complete inflation and filter check.
        assert!(verify(&src, &dst).is_err());
        Ok(())
    }
}
