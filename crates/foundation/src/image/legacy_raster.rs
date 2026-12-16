//! Confirm one complete raster before a decoder can silently select its first image.

use super::format_detect::FormatKind;
use crate::unified_error::{ImgQualityError, Result};
use std::io::{self, Read};
use std::path::Path;

pub(super) fn single_lossless_raster(path: &Path, format: FormatKind) -> Result<bool> {
    if format == FormatKind::Tiff {
        return super::image_formats::tiff_family::plain_lossless_tiff(path)
            .map_err(|error| ImgQualityError::AnalysisError(format!("TIFF raster: {error}")));
    }
    let file = crate::io_utils::open_regular_nofollow(path)?;
    let size = file.metadata()?.len();
    let mut prefix = Vec::new();
    file.take(4096).read_to_end(&mut prefix)?;
    match format {
        FormatKind::Bmp => Ok(bitmap(&prefix, size)),
        FormatKind::Pnm => netpbm(&prefix, size),
        _ => Ok(false),
    }
}

fn bitmap(header: &[u8], size: u64) -> bool {
    if header.len() < 54 || !header.starts_with(b"BM") {
        return false;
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
        || word(50) != 0
        || !(word(38) == 0 && word(42) == 0
            || word(38).cast_signed() > 0 && word(42).cast_signed() > 0)
    {
        return false;
    }
    let offset = match (word(14), bits, word(30)) {
        (40, 1 | 4 | 8, 0) => {
            let end = 54 + (4 << bits);
            if header.len() < end
                || header[54..end]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|entry| entry[3] != 0)
            {
                return false;
            }
            end
        }
        (40, 24, 0) => 54,
        // Explicit sRGB and BGRA masks only. BI_RGB's fourth byte is ambiguous.
        (108, 32, 3)
            if header.len() >= 122
                && [word(54), word(58), word(62), word(66)]
                    == [0x00ff_0000, 0xff00, 0xff, 0xff00_0000]
                && word(70) == 0x7352_4742
                && header[74..122] == [0; 48] =>
        {
            122
        }
        _ => return false,
    };
    let stride = (u64::from(width) * u64::from(bits)).div_ceil(32) * 4;
    let bytes = stride * u64::from(height);
    u64::from(word(2)) == size
        && usize::try_from(word(10)) == Ok(offset)
        && (word(34) == 0 || u64::from(word(34)) == bytes)
        && u64::from(word(10)) + bytes == size
}

/// BMP stores physical resolution in pixels/metre. EXIF uses pixels/cm.
#[expect(
    clippy::redundant_pub_crate,
    reason = "shared with metadata without exporting the private raster module"
)]
pub(crate) fn bmp_resolution_cm(path: &Path) -> io::Result<Option<[String; 2]>> {
    let mut header = [0; 46];
    crate::io_utils::open_regular_nofollow(path)?.read_exact(&mut header)?;
    if !header.starts_with(b"BM") || !matches!(header[14..18], [40 | 108, 0, 0, 0]) {
        return Ok(None);
    }
    let density = [38, 42]
        .map(|i| i32::from_le_bytes([header[i], header[i + 1], header[i + 2], header[i + 3]]));
    Ok(density
        .iter()
        .all(|&n| n > 0)
        .then(|| density.map(|n| (f64::from(n) / 100.0).to_string())))
}

fn netpbm(prefix: &[u8], size: u64) -> Result<bool> {
    if !matches!(prefix, [b'P', b'4'..=b'6', ..]) {
        return Ok(false);
    }
    let decoder = image::codecs::pnm::PnmDecoder::new(prefix)?;
    let (remaining, header) = decoder.into_inner();
    let start = prefix.len() - remaining.len();
    if prefix[..start].contains(&b'#') || header.width() == 0 || header.height() == 0 {
        return Ok(false);
    }
    let width = u64::from(header.width());
    let row = match (prefix[1], header.maximal_sample()) {
        (b'4', 1) => width.div_ceil(8),
        (b'5' | b'6', max @ (255 | 65535)) => {
            width * if prefix[1] == b'5' { 1 } else { 3 } * if max == 255 { 1 } else { 2 }
        }
        _ => return Ok(false),
    };
    Ok(row
        .checked_mul(u64::from(header.height()))
        .and_then(|n| n.checked_add(start as u64))
        == Some(size))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_raster_rejects_derivative_containers_and_second_images() -> anyhow::Result<()> {
        let mut bmp = io::Cursor::new(Vec::new());
        image::RgbImage::new(3, 2).write_to(&mut bmp, image::ImageFormat::Bmp)?;
        let bytes = bmp.into_inner();
        let length = u64::try_from(bytes.len())?;
        assert!(bitmap(&bytes, length));
        assert!(!bitmap(&bytes, length + 1));
        for (offset, bad) in [(30, 4), (30, 5), (28, 32), (10, 55), (14, 124), (42, 1)] {
            let mut changed = bytes.clone();
            changed[offset] = bad;
            assert!(!bitmap(&changed, length));
        }
        for data in [
            b"P4\n8 1\n\x00".as_slice(),
            b"P5\n1 1\n65535\n\x01\x02",
            b"P6\n1 1\n255\nRGB",
        ] {
            let size = u64::try_from(data.len())?;
            assert!(netpbm(data, size)?);
            assert!(!netpbm(&data.repeat(2), 2 * size)?);
            assert!(!netpbm(data, size - 1)?);
        }
        let comments = b"P6\n# copyright\n1 1\n255\nRGB";
        assert!(!netpbm(comments, u64::try_from(comments.len())?)?);
        let dir = tempfile::tempdir()?;
        let tiff = dir.path().join("sample.tif");
        image::RgbImage::new(5, 8).save_with_format(&tiff, image::ImageFormat::Tiff)?;
        assert!(single_lossless_raster(&tiff, FormatKind::Tiff)?);
        let mut bytes = std::fs::read(&tiff)?;
        bytes.extend_from_slice(b"appended bytes");
        std::fs::write(&tiff, bytes)?;
        assert!(!single_lossless_raster(&tiff, FormatKind::Tiff)?);
        Ok(())
    }
}
