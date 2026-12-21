//! Confirm one complete raster before a decoder can silently select its first image.

use super::format_detect::FormatKind;
use super::modern_lossy_static::PixelInput;
use crate::unified_error::{ImgQualityError, Result};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

pub(super) fn single_lossless_raster(
    path: &Path,
    format: FormatKind,
) -> Result<Option<PixelInput>> {
    if format == FormatKind::Tiff {
        return super::image_formats::tiff_family::plain_lossless_tiff(path)
            .map(|admitted| admitted.then_some(PixelInput::Original))
            .map_err(|error| ImgQualityError::AnalysisError(format!("TIFF raster: {error}")));
    }
    let mut file = crate::io_utils::open_regular_nofollow(path)?;
    let size = file.metadata()?.len();
    let mut prefix = Vec::new();
    (&mut file).take(4096).read_to_end(&mut prefix)?;
    match format {
        FormatKind::Bmp => match bitmap(&prefix, size) {
            Ok((input, _)) => {
                // BI_RGB's unused fourth byte is also interpreted as alpha by some readers.
                if prefix[28] == 32 && prefix[30] == 0 {
                    let offset =
                        u32::from_le_bytes([prefix[10], prefix[11], prefix[12], prefix[13]]);
                    // A 40-byte BITMAPINFOHEADER has no alpha mask. Only accept a
                    // uniform reserved byte, including across buffer boundaries.
                    let Some(&reserved) = prefix.get(offset as usize + 3) else {
                        return Ok(None);
                    };
                    if reserved != 255 && !(reserved == 0 && prefix[14] == 40) {
                        return Ok(None);
                    }
                    file.seek(SeekFrom::Start(u64::from(offset)))?;
                    let mut remaining = usize::try_from(size - u64::from(offset))
                        .map_err(|_| io::Error::other("BMP raster exceeds address space"))?;
                    while remaining != 0 {
                        let n = remaining.min(prefix.len());
                        file.read_exact(&mut prefix[..n])?;
                        if prefix[..n]
                            .iter()
                            .skip(3)
                            .step_by(4)
                            .any(|&a| a != reserved)
                        {
                            tracing::info!("BMP retained: ambiguous BI_RGB alpha bytes");
                            return Ok(None);
                        }
                        remaining -= n;
                    }
                    if reserved == 0 {
                        return Ok(Some(PixelInput::BmpBgrx));
                    }
                }
                Ok(Some(input))
            }
            Err(reason) => {
                tracing::info!(reason, "BMP retained: unsupported or incomplete raster");
                Ok(None)
            }
        },
        FormatKind::Pnm => Ok(netpbm(&prefix, size)?.map(|_| PixelInput::Original)),
        _ => Ok(None),
    }
}

pub(super) fn encoded_bytes(path: &Path, format: FormatKind) -> anyhow::Result<u64> {
    let file = crate::io_utils::open_regular_nofollow(path)?;
    let size = file.metadata()?.len();
    let mut prefix = Vec::new();
    file.take(4096).read_to_end(&mut prefix)?;
    match format {
        FormatKind::Bmp => bitmap(&prefix, size)
            .map(|(_, bytes)| bytes)
            .map_err(anyhow::Error::msg),
        FormatKind::Pnm => {
            netpbm(&prefix, size)?.ok_or_else(|| anyhow::anyhow!("unsupported Netpbm raster"))
        }
        _ => anyhow::bail!("unsupported raster format"),
    }
}

fn bitmap(header: &[u8], size: u64) -> std::result::Result<(PixelInput, u64), &'static str> {
    if header.len() < 54 || !header.starts_with(b"BM") {
        return Err("short or invalid BMP header");
    }
    let word =
        |i: usize| u32::from_le_bytes([header[i], header[i + 1], header[i + 2], header[i + 3]]);
    let bits = u16::from_le_bytes([header[28], header[29]]);
    let width = word(18);
    let height = word(22).cast_signed().unsigned_abs();
    if word(6) != 0
        || header[26..28] != [1, 0]
        || width.cast_signed() <= 0
        || height == 0
        || word(46) != 0 && !(bits <= 8 && word(46) == 1 << bits)
        || word(50) != 0 && !(bits <= 8 && word(50) == 1 << bits)
        || !(word(38) == 0 && word(42) == 0
            || word(38).cast_signed() > 0 && word(42).cast_signed() > 0)
    {
        return Err("unsupported BMP geometry, color table or resolution");
    }
    let (base, input) = match word(14) {
        40 => (54, PixelInput::Original),
        108 | 124 if header.len() >= 14 + word(14) as usize => {
            // Endpoints and gamma only apply to calibrated RGB, which is not admitted.
            if !matches!(word(70), 0x7352_4742 | 0x5769_6e20) {
                return Err("BMP requires calibrated color or a separate profile");
            }
            if word(14) == 108 {
                (122, PixelInput::Original)
            } else {
                if header[126..138] != [0; 12] || !matches!(word(122), 1 | 2 | 4 | 8) {
                    return Err("unsupported BMP V5 profile or rendering intent");
                }
                (138, PixelInput::BmpSrgb(word(122)))
            }
        }
        _ => return Err("unsupported or incomplete DIB header"),
    };
    let offset = match (bits, word(30)) {
        (1 | 4 | 8, 0) => {
            let end = base + (4 << bits);
            if header.len() < end
                || header[base..end]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|entry| entry[3] != 0)
            {
                return Err("incomplete palette or nonzero reserved palette bytes");
            }
            end
        }
        (24 | 32, 0) => base,
        (32, 3)
            if base >= 122
                && [word(54), word(58), word(62), word(66)]
                    == [0x00ff_0000, 0xff00, 0xff, 0xff00_0000] =>
        {
            base
        }
        _ => return Err("unsupported BMP depth, compression or bit masks"),
    };
    let stride = (u64::from(width) * u64::from(bits)).div_ceil(32) * 4;
    let bytes = stride * u64::from(height);
    if u64::from(word(2)) != size
        || usize::try_from(word(10)) != Ok(offset)
        || word(34) != 0 && u64::from(word(34)) != bytes
        || u64::from(word(10)) + bytes != size
    {
        return Err("BMP length or pixel offset mismatch, missing or trailing bytes");
    }
    // Exclude row padding, reserved palette bytes and the unused BI_RGB byte.
    let sample_bits = if bits == 32 && word(30) == 0 {
        24
    } else {
        bits
    };
    let row = (u64::from(width) * u64::from(sample_bits)).div_ceil(8);
    let palette_bytes = if bits <= 8 { 3u64 << bits } else { 0 };
    Ok((input, row * u64::from(height) + palette_bytes))
}

/// BMP stores physical resolution in pixels/metre. EXIF uses pixels/cm.
#[expect(
    clippy::redundant_pub_crate,
    reason = "shared with metadata without exporting the private raster module"
)]
pub(crate) fn bmp_resolution_cm(path: &Path) -> io::Result<Option<[String; 2]>> {
    let mut header = [0; 46];
    crate::io_utils::open_regular_nofollow(path)?.read_exact(&mut header)?;
    if !header.starts_with(b"BM") || !matches!(header[14..18], [40 | 108 | 124, 0, 0, 0]) {
        return Ok(None);
    }
    let density = [38, 42]
        .map(|i| i32::from_le_bytes([header[i], header[i + 1], header[i + 2], header[i + 3]]));
    Ok(density
        .iter()
        .all(|&n| n > 0)
        .then(|| density.map(|n| (f64::from(n) / 100.0).to_string())))
}

fn netpbm(prefix: &[u8], size: u64) -> Result<Option<u64>> {
    if !matches!(prefix, [b'P', b'4'..=b'6', ..]) {
        return Ok(None);
    }
    let decoder = image::codecs::pnm::PnmDecoder::new(prefix)?;
    let (remaining, header) = decoder.into_inner();
    let start = prefix.len() - remaining.len();
    if prefix[..start].contains(&b'#') || header.width() == 0 || header.height() == 0 {
        return Ok(None);
    }
    let width = u64::from(header.width());
    let row = match (prefix[1], header.maximal_sample()) {
        (b'4', 1) => width.div_ceil(8),
        (b'5' | b'6', max @ (255 | 65535)) => {
            width * if prefix[1] == b'5' { 1 } else { 3 } * if max == 255 { 1 } else { 2 }
        }
        _ => return Ok(None),
    };
    Ok(row
        .checked_mul(u64::from(header.height()))
        .filter(|n| n.checked_add(start as u64) == Some(size)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_raster_checks_bmp_alpha_intent_and_palette() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let bmp = dir.path().join("raster.bmp");
        let read = |bytes: &[u8]| {
            std::fs::write(&bmp, bytes)?;
            single_lossless_raster(&bmp, FormatKind::Bmp)
        };
        let mut data = vec![0; 54];
        data[..2].copy_from_slice(b"BM");
        data[10] = 54;
        data[14] = 40;
        data[18] = 64;
        data[22] = 64;
        data[26] = 1;
        data[28] = 32;
        data.resize(54 + 64 * 64 * 4, 255);
        let size = u32::try_from(data.len())?;
        data[2..6].copy_from_slice(&size.to_le_bytes());
        assert!(read(&data)?.is_some());
        data[54 + 64 * 64 * 4 - 1] = 254;
        assert!(read(&data)?.is_none());
        data.truncate(54);
        data[28] = 1;
        data[10] = 62;
        data[46] = 2;
        data[50] = 2;
        data.resize(62 + 64 * 8, 0);
        let size = u32::try_from(data.len())?;
        data[2..6].copy_from_slice(&size.to_le_bytes());
        assert!(read(&data)?.is_some());
        data[50] = 1;
        assert!(read(&data)?.is_none());
        data[50] = 2;
        data.splice(54..54, [0; 84]);
        data[2..6].copy_from_slice(&(size + 84).to_le_bytes());
        data[10] = 146;
        data[14] = 124;
        data[70..74].copy_from_slice(&0x7352_4742u32.to_le_bytes());
        data[122] = 4;
        assert!(matches!(read(&data)?, Some(PixelInput::BmpSrgb(4))));
        for index in [70, 122, 126, 130, 134] {
            let mut altered = data.clone();
            altered[index] ^= 1;
            assert!(read(&altered)?.is_none());
        }
        Ok(())
    }

    #[test]
    fn legacy_raster_rejects_derivative_containers_and_second_images() -> anyhow::Result<()> {
        let mut bmp = io::Cursor::new(Vec::new());
        image::RgbImage::new(3, 2).write_to(&mut bmp, image::ImageFormat::Bmp)?;
        let bytes = bmp.into_inner();
        let length = u64::try_from(bytes.len())?;
        assert_eq!(bitmap(&bytes, length).unwrap().1, 3 * 2 * 3);
        assert!(bitmap(&bytes, length + 1).is_err());
        for (offset, bad) in [(30, 4), (30, 5), (28, 16), (10, 55), (14, 124), (42, 1)] {
            let mut changed = bytes.clone();
            changed[offset] = bad;
            assert!(bitmap(&changed, length).is_err());
        }
        for (data, expected) in [
            (b"P4\n8 1\n\x00".as_slice(), 1),
            (b"P5\n1 1\n65535\n\x01\x02", 2),
            (b"P6\n1 1\n255\nRGB", 3),
        ] {
            let size = u64::try_from(data.len())?;
            assert_eq!(netpbm(data, size)?, Some(expected));
            assert!(netpbm(&data.repeat(2), 2 * size)?.is_none());
            assert!(netpbm(data, size - 1)?.is_none());
        }
        let comments = b"P6\n# copyright\n1 1\n255\nRGB";
        assert!(netpbm(comments, u64::try_from(comments.len())?)?.is_none());
        let dir = tempfile::tempdir()?;
        let tiff = dir.path().join("sample.tif");
        image::RgbImage::new(5, 8).save_with_format(&tiff, image::ImageFormat::Tiff)?;
        assert!(single_lossless_raster(&tiff, FormatKind::Tiff)?.is_some());
        let mut bytes = std::fs::read(&tiff)?;
        bytes.extend_from_slice(b"appended bytes");
        std::fs::write(&tiff, bytes)?;
        assert!(single_lossless_raster(&tiff, FormatKind::Tiff)?.is_none());
        Ok(())
    }
}
