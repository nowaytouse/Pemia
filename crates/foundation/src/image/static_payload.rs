//! Encoded static-image payload measurement.
//!
//! Size decisions use only encoded image payload bytes. Container metadata is
//! never used as a substitute when measurement fails.

use super::format_detect::{FormatKind, detect_true_format};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const JPEG_SOI: [u8; 2] = [0xFF, 0xD8];
const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
const JXL_CODESTREAM: [u8; 2] = [0xFF, 0x0A];
const JXL_CONTAINER: [u8; 12] = [
    0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
];

/// Measure encoded image bytes while excluding container metadata.
///
/// # Errors
/// Fails closed when the format is not static image media or cannot be
/// measured exactly; callers must preserve the source rather than compare
/// complete file sizes.
pub fn measure(path: &Path) -> anyhow::Result<u64> {
    let format = detect_true_format(path).map_err(|error| anyhow::anyhow!("{error}"))?;
    measure_as(path, format)
}

/// Measure an already detected static format.
///
/// # Errors
/// Returns an error for unsupported/non-static formats and malformed payloads.
pub fn measure_as(path: &Path, format: FormatKind) -> anyhow::Result<u64> {
    match format {
        FormatKind::Jpeg => jpeg(path),
        FormatKind::Tiff => super::image_formats::tiff_family::measure_encoded_bytes(path),
        FormatKind::Png => png(path),
        FormatKind::Avif | FormatKind::Heic | FormatKind::Heif => heif(path),
        FormatKind::Jxl => jxl(path),
        FormatKind::WebP => webp(path),
        FormatKind::Gif => crate::stream_size::gif_payload_bytes(path),
        FormatKind::Bmp | FormatKind::Pnm => super::legacy_raster::encoded_bytes(path, format),
        FormatKind::Qoi
        | FormatKind::Jp2
        | FormatKind::Ico
        | FormatKind::Exr
        | FormatKind::Flif
        | FormatKind::Psd
        | FormatKind::Dds => crate::metadata::stripped_embedded_metadata_size(path)
            .map_err(|error| anyhow::anyhow!("metadata-free image measurement failed: {error}")),
        FormatKind::Mp4
        | FormatKind::Mov
        | FormatKind::Mkv
        | FormatKind::Webm
        | FormatKind::Unknown => {
            anyhow::bail!("pure static-image payload measurement is unsupported for {format:?}")
        }
    }
}

/// JPEG bytes excluding `APPn`, verified application padding and COM metadata.
///
/// # Errors
/// Returns an error for malformed or truncated JPEG streams.
pub fn jpeg(path: &Path) -> anyhow::Result<u64> {
    let file = std::fs::File::open(path)?;
    let total_size = file.metadata()?.len();
    jpeg_stream(file, total_size, false)
}

/// A TIFF JPEG chunk must contain its own coding tables and a complete image.
pub(super) fn jpeg_stream(
    reader: impl Read,
    total_size: u64,
    standalone_chunk: bool,
) -> anyhow::Result<u64> {
    let mut file = BufReader::new(reader).take(total_size);
    let mut quantization = false;
    let mut huffman = false;
    let mut dct_frame = false;
    let mut padded_app = false;
    let mut scan = false;
    let mut signature = [0_u8; 2];
    file.read_exact(&mut signature)?;
    anyhow::ensure!(signature == JPEG_SOI, "invalid JPEG SOI marker");

    let mut metadata_size = 0_u64;
    let mut in_scan = false;
    loop {
        let mut byte = [0_u8; 1];
        let (marker, marker_size) = if in_scan {
            loop {
                let buffer = file.fill_buf()?;
                anyhow::ensure!(!buffer.is_empty(), "truncated JPEG scan");
                let length = buffer.len();
                let entropy = buffer
                    .iter()
                    .position(|&value| value == 0xFF)
                    .unwrap_or(length);
                file.consume(entropy);
                if entropy == length {
                    continue;
                }
                file.read_exact(&mut byte)?;
                let mut marker_size = 1_u64;
                let marker = loop {
                    file.read_exact(&mut byte)?;
                    marker_size += 1;
                    if byte[0] != 0xFF {
                        break byte[0];
                    }
                };
                if marker == 0x00 || (0xD0..=0xD7).contains(&marker) {
                    continue;
                }
                break (marker, marker_size);
            }
        } else {
            file.read_exact(&mut byte)?;
            anyhow::ensure!(byte[0] == 0xFF, "data outside JPEG scan");
            let mut marker_size = 1_u64;
            let marker = loop {
                file.read_exact(&mut byte)?;
                marker_size += 1;
                if byte[0] != 0xFF {
                    break byte[0];
                }
            };
            (marker, marker_size)
        };

        if marker == 0xD9 {
            anyhow::ensure!(!padded_app || scan, "JPEG alignment without a scan");
            anyhow::ensure!(
                !standalone_chunk
                    || (quantization && huffman && dct_frame && scan && file.limit() == 0),
                "TIFF JPEG chunk is not a complete standalone JPEG"
            );
            return (total_size - file.limit())
                .checked_sub(metadata_size)
                .ok_or_else(|| anyhow::anyhow!("JPEG metadata exceeds file size"));
        }
        anyhow::ensure!(marker != 0x00 && marker != 0xD8, "invalid JPEG marker");
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }

        match marker {
            0xDB => quantization = true,
            0xC4 => huffman = true,
            0xC0..=0xC2 => dct_frame = true,
            0xDA => scan = true,
            _ => {}
        }
        let mut length_bytes = [0_u8; 2];
        file.read_exact(&mut length_bytes)?;
        let segment_length = u16::from_be_bytes(length_bytes);
        anyhow::ensure!(segment_length >= 2, "invalid JPEG segment length");
        let payload_size = u64::from(segment_length - 2);
        anyhow::ensure!(file.limit() >= payload_size, "truncated JPEG segment");
        if (0xE0..=0xEF).contains(&marker) || marker == 0xFE {
            metadata_size = metadata_size
                .checked_add(marker_size + u64::from(segment_length))
                .ok_or_else(|| anyhow::anyhow!("JPEG metadata size overflow"))?;
        }
        let mut remaining = usize::from(segment_length - 2);
        let mut prefix = [0; super::image_jpeg_analysis::APP_HEADER_LEN];
        let can_align = if !standalone_chunk
            && !scan
            && !padded_app
            && matches!(marker, 0xE0 | 0xE1)
            && remaining >= prefix.len()
        {
            file.read_exact(&mut prefix)?;
            remaining -= prefix.len();
            super::image_jpeg_analysis::app_allows_zero_padding(marker, &prefix)
        } else {
            false
        };
        while remaining > 0 {
            let count = remaining.min(file.fill_buf()?.len());
            anyhow::ensure!(count > 0, "truncated JPEG segment payload");
            file.consume(count);
            remaining -= count;
        }
        // Alignment belongs to the metadata segment. The next iteration
        // still requires a marker prefix, including at read-buffer boundaries.
        if can_align && file.fill_buf()?.first() == Some(&0) {
            file.consume(1);
            padded_app = true;
            metadata_size = metadata_size
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("JPEG metadata size overflow"))?;
        }
        in_scan = marker == 0xDA;
    }
}

/// PNG structural and encoded pixel payload bytes.
///
/// # Errors
/// Returns an error for malformed or incomplete PNG streams.
pub fn png(path: &Path) -> anyhow::Result<u64> {
    let total_size = std::fs::metadata(path)?.len();
    let mut file = std::fs::File::open(path)?;
    let mut signature = [0_u8; 8];
    file.read_exact(&mut signature)?;
    anyhow::ensure!(signature == PNG_SIGNATURE, "invalid PNG signature");

    let mut pure_size = 0_u64;
    let mut saw_ihdr = false;
    let mut saw_idat = false;
    let mut saw_iend = false;
    while file.stream_position()? < total_size {
        let mut header = [0_u8; 8];
        file.read_exact(&mut header)?;
        let payload_size = u64::from(u32::from_be_bytes([
            header[0], header[1], header[2], header[3],
        ]));
        let chunk_type = &header[4..8];
        anyhow::ensure!(
            file.stream_position()?
                .checked_add(payload_size)
                .and_then(|end| end.checked_add(4))
                .is_some_and(|end| end <= total_size),
            "truncated PNG chunk"
        );
        let media_bytes = match chunk_type {
            b"IHDR" | b"PLTE" | b"tRNS" | b"IDAT" => payload_size,
            b"acTL" if payload_size == 8 => 8,
            b"fcTL" if payload_size == 26 => 26,
            b"fdAT" if payload_size >= 4 => payload_size - 4,
            b"acTL" | b"fcTL" | b"fdAT" => anyhow::bail!("invalid APNG chunk size"),
            _ => 0,
        };
        pure_size = pure_size
            .checked_add(media_bytes)
            .ok_or_else(|| anyhow::anyhow!("PNG payload size overflow"))?;
        saw_ihdr |= chunk_type == b"IHDR";
        saw_idat |= chunk_type == b"IDAT";
        saw_iend |= chunk_type == b"IEND";
        file.seek(SeekFrom::Current(i64::try_from(payload_size + 4)?))?;
        if saw_iend {
            break;
        }
    }
    anyhow::ensure!(saw_ihdr && saw_idat && saw_iend, "incomplete PNG image");
    Ok(pure_size)
}

// Count encoded color and alpha chunks only. Animation frames contain their
// own padded RIFF chunks after the frame header. Never descend a second time.
fn webp(path: &Path) -> anyhow::Result<u64> {
    use anyhow::ensure;
    fn chunks(file: &mut std::fs::File, end: u64, frame: bool) -> anyhow::Result<u64> {
        let mut bytes = 0;
        let mut images = 0;
        let mut frames = 0;
        while file.stream_position()? < end {
            let mut header = [0; 8];
            file.read_exact(&mut header)?;
            let len = u64::from(u32::from_le_bytes(header[4..].try_into()?));
            let start = file.stream_position()?;
            let padded = len + len % 2;
            ensure!(
                padded <= end.saturating_sub(start) && start <= end,
                "truncated WebP chunk"
            );
            match &header[..4] {
                b"VP8 " | b"VP8L" => {
                    ensure!(len != 0, "empty WebP frame");
                    images += 1;
                    bytes += len;
                }
                b"ALPH" => bytes += len,
                b"ANMF" => {
                    ensure!(!frame && len >= 16, "invalid WebP frame");
                    file.seek(SeekFrom::Start(start + 16))?;
                    bytes += chunks(file, start + len, true)?;
                    frames += 1;
                }
                _ => {}
            }
            file.seek(SeekFrom::Start(start + len))?;
            if padded != len {
                let mut padding = [0];
                file.read_exact(&mut padding)?;
                ensure!(padding == [0], "nonzero WebP padding");
            }
        }
        ensure!(
            matches!((images, frames), (1, 0) | (0, 1..)),
            "ambiguous WebP payload"
        );
        Ok(bytes)
    }
    let mut file = std::fs::File::open(path)?;
    let mut header = [0; 12];
    file.read_exact(&mut header)?;
    let end = u64::from(u32::from_le_bytes(header[4..8].try_into()?)) + 8;
    ensure!(
        &header[..4] == b"RIFF" && &header[8..] == b"WEBP" && end == file.metadata()?.len(),
        "invalid WebP container"
    );
    chunks(&mut file, end, false)
}

/// Sum `mdat` payload bytes in an AVIF/HEIF container.
///
/// # Errors
/// Returns an error for malformed boxes or a missing media payload.
pub fn isobmff_mdat(path: &Path) -> anyhow::Result<u64> {
    isobmff_bytes(path, false)
}

/// Sum only the coded primary picture and its auxiliary planes.
///
/// # Errors
/// Missing or conflicting HEIF item locations cannot prove a saving.
pub fn heif(path: &Path) -> anyhow::Result<u64> {
    isobmff_bytes(path, true)
}

fn isobmff_bytes(path: &Path, image_items: bool) -> anyhow::Result<u64> {
    let total_size = std::fs::metadata(path)?.len();
    let mut file = std::fs::File::open(path)?;
    let mut offset = 0_u64;
    let mut pure_size = 0_u64;
    let mut box_count = 0_u32;
    let mut meta = None;
    let mut media = Vec::new();

    while offset < total_size {
        box_count = box_count.saturating_add(1);
        anyhow::ensure!(
            box_count <= crate::infra::constants::MAX_AVIF_BOXES,
            "ISOBMFF payload probe exceeded box count limit"
        );
        anyhow::ensure!(total_size - offset >= 8, "truncated ISOBMFF box header");
        let mut header = [0_u8; 8];
        file.read_exact(&mut header)?;
        let size32 = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        let mut header_size = 8_u64;
        let box_size = match size32 {
            0 => total_size - offset,
            1 => {
                let mut extended = [0_u8; 8];
                file.read_exact(&mut extended)?;
                header_size = 16;
                u64::from_be_bytes(extended)
            }
            size => u64::from(size),
        };
        anyhow::ensure!(
            box_size >= header_size && box_size <= total_size - offset,
            "invalid ISOBMFF box size"
        );
        if &header[4..8] == b"mdat" {
            media.push(offset + header_size..offset + box_size);
            pure_size = pure_size
                .checked_add(box_size - header_size)
                .ok_or_else(|| anyhow::anyhow!("ISOBMFF payload size overflow"))?;
        } else if image_items && &header[4..8] == b"meta" {
            let len = usize::try_from(box_size - header_size)?;
            anyhow::ensure!(
                meta.is_none() && len <= 16 * 1024 * 1024,
                "duplicate or excessive HEIF meta box"
            );
            let mut data = vec![0; len];
            file.read_exact(&mut data)?;
            meta = Some(data);
        }
        offset += box_size;
        file.seek(SeekFrom::Start(offset))?;
    }
    if image_items {
        return meta
            .as_deref()
            .and_then(|data| data.strip_prefix(&[0; 4]))
            .and_then(|data| super::image_formats::heif_items::encoded_bytes(data, &media))
            .ok_or_else(|| anyhow::anyhow!("missing or ambiguous HEIF image item locations"));
    }
    anyhow::ensure!(pure_size > 0, "ISOBMFF container has no mdat payload");
    Ok(pure_size)
}

/// JXL codestream bytes excluding all container metadata boxes.
///
/// # Errors
/// Returns an error for malformed/truncated JXL streams.
pub fn jxl(path: &Path) -> anyhow::Result<u64> {
    inspect_jxl_boxes(path, |_, _, _| Ok(()))
}

/// Compare the ordered contents of boxes that are independent of the JPEG reconstruction.
///
/// # Errors
/// Rejects malformed containers and any added, removed, or changed ancillary box.
pub fn verify_jxl_recompression_boxes(source: &Path, candidate: &Path) -> anyhow::Result<()> {
    let boxes = |path: &Path| {
        let mut receipts = Vec::new();
        inspect_jxl_boxes(path, |kind, file, size| {
            if !matches!(&kind, b"JXL " | b"jxll" | b"jbrd" | b"jxlc" | b"jxlp") {
                anyhow::ensure!(
                    receipts.len() < 1024,
                    "too many JXL ancillary boxes to normalize"
                );
                let mut hasher = blake3::Hasher::new();
                let read = std::io::copy(&mut file.take(size), &mut hasher)?;
                anyhow::ensure!(read == size, "truncated JXL ancillary box");
                receipts.push((kind, size, hasher.finalize()));
            }
            Ok(())
        })?;
        Ok::<_, anyhow::Error>(receipts)
    };
    anyhow::ensure!(
        boxes(source)? == boxes(candidate)?,
        "JXL normalization would change independent container metadata or auxiliary data"
    );
    Ok(())
}

/// Read box headers, including compressed box types. Require valid boundaries through EOF.
/// Check for an actual box, including a compressed box of the requested kind.
/// # Errors
/// Returns an error for unreadable or incomplete container structure.
pub fn has_jxl_box(path: &Path, target: [u8; 4]) -> anyhow::Result<bool> {
    let mut found = false;
    inspect_jxl_boxes(path, |mut kind, file, size| {
        if kind == *b"brob" {
            anyhow::ensure!(size >= 4, "truncated JXL compressed box");
            file.read_exact(&mut kind)?;
        }
        found |= kind == target;
        Ok(())
    })?;
    Ok(found)
}

fn inspect_jxl_boxes(
    path: &Path,
    inspect: impl FnMut([u8; 4], &mut std::fs::File, u64) -> anyhow::Result<()>,
) -> anyhow::Result<u64> {
    inspect_open_jxl_boxes(&mut std::fs::File::open(path)?, inspect)
}

/// Some readers report a reconstructed JPEG in place of the native JXL tags.
/// Omit only the reconstruction box from a disposable metadata read.
pub(crate) fn native_jxl_view(path: &Path) -> anyhow::Result<Option<tempfile::NamedTempFile>> {
    use anyhow::ensure;
    let mut file = crate::io_utils::open_regular_input_leaf(path)?;
    let len = file.metadata()?.len();
    let mut start = 0;
    let mut reconstruction = None;
    inspect_open_jxl_boxes(&mut file, |kind, file, size| {
        let end = file.stream_position()? + size;
        if kind == *b"jbrd" {
            ensure!(
                reconstruction.replace(start..end).is_none(),
                "Duplicate JXL reconstruction box"
            );
        }
        start = end;
        Ok(())
    })?;
    let Some(omit) = reconstruction else {
        return Ok(None);
    };
    ensure!(
        start == len,
        "JXL changed during native metadata inspection"
    );
    let mut view = tempfile::Builder::new().suffix(".jxl").tempfile()?;
    for span in [0..omit.start, omit.end..len] {
        file.seek(SeekFrom::Start(span.start))?;
        let bytes = span.end - span.start;
        ensure!(
            std::io::copy(&mut (&mut file).take(bytes), &mut view)? == bytes,
            "Incomplete native JXL metadata view"
        );
    }
    #[cfg(windows)]
    let view = readonly_native_view(view)?;
    Ok(Some(view))
}

// Windows ExifTool can report "File not found" while the view still has a
// writer, even after a flush. Keep a no-delete handle across the transition,
// then expose only the same bytes under a read-only, write-denying handle.
#[cfg(windows)]
fn readonly_native_view(view: tempfile::NamedTempFile) -> anyhow::Result<tempfile::NamedTempFile> {
    use crate::io_utils::windows_file_identity;
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ, FILE_SHARE_WRITE,
    };

    let (mut writer, path) = view.into_parts();
    let id = windows_file_identity(&writer.metadata()?)?;
    let open = |share| -> anyhow::Result<std::fs::File> {
        let handle = std::fs::File::options()
            .read(true)
            .share_mode(share)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(&path)?;
        anyhow::ensure!(
            windows_file_identity(&handle.metadata()?)? == id,
            "Native JXL metadata view replaced"
        );
        Ok(handle)
    };
    let pin = open(FILE_SHARE_READ | FILE_SHARE_WRITE)?;
    writer.rewind()?;
    let expected = blake3::Hasher::new().update_reader(&writer)?.finalize();
    drop(writer);
    let mut reader = open(FILE_SHARE_READ)?;
    drop(pin);
    anyhow::ensure!(
        blake3::Hasher::new().update_reader(&reader)?.finalize() == expected,
        "Native JXL metadata view changed"
    );
    reader.rewind()?;
    Ok(tempfile::NamedTempFile::from_parts(reader, path))
}

/// Borrow only the first codestream fragment from an orientation reference.
/// Keep the original JPEG reconstruction and all original metadata boxes.
///
/// # Errors
/// Reject unexpected fragment layouts and any difference in encoded frame data.
pub fn apply_jpeg_orientation_header(
    candidate: &mut std::fs::File,
    reference: &mut std::fs::File,
) -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    fn fragments(file: &mut std::fs::File) -> anyhow::Result<(u64, u64, blake3::Hash)> {
        file.rewind()?;
        let mut header = None;
        let mut frame = None;
        let mut reconstruction = false;
        inspect_open_jxl_boxes(file, |kind, file, size| {
            match &kind {
                b"jbrd" if !reconstruction => reconstruction = true,
                b"jxlp" if size > 4 => {
                    let mut index = [0; 4];
                    file.read_exact(&mut index)?;
                    match u32::from_be_bytes(index) {
                        0 if header.is_none() && frame.is_none() => {
                            let start = file
                                .stream_position()?
                                .checked_sub(12)
                                .context("short jxlp header")?;
                            file.seek(SeekFrom::Start(start))?;
                            let mut len = [0; 4];
                            file.read_exact(&mut len)?;
                            ensure!(
                                u64::from(u32::from_be_bytes(len)) == size + 8,
                                "unsupported jxlp size"
                            );
                            header = Some((start, start + size + 8));
                        }
                        0x8000_0001 if header.is_some() && frame.is_none() => {
                            let mut hash = blake3::Hasher::new();
                            ensure!(
                                std::io::copy(&mut file.take(size - 4), &mut hash)? == size - 4,
                                "short JXL frame"
                            );
                            frame = Some(hash.finalize());
                        }
                        _ => anyhow::bail!("unexpected JXL fragment sequence"),
                    }
                }
                b"jxlp" | b"jxlc" | b"jbrd" => anyhow::bail!("ambiguous JPEG reconstruction"),
                _ => {}
            }
            Ok(())
        })?;
        ensure!(reconstruction, "missing JPEG reconstruction");
        let (start, end) = header.context("missing JXL header fragment")?;
        Ok((start, end, frame.context("missing JXL frame fragment")?))
    }

    let (start, end, frame) = fragments(candidate)?;
    let (from, until, other) = fragments(reference)?;
    ensure!(
        frame == other,
        "orientation reference changed encoded frame"
    );
    // Reuse the private reference as scratch, keeping the reserved candidate inode.
    candidate.seek(SeekFrom::Start(end))?;
    reference.seek(SeekFrom::Start(until))?;
    let tail = std::io::copy(candidate, reference)?;
    reference.seek(SeekFrom::Start(from))?;
    candidate.seek(SeekFrom::Start(start))?;
    let length = until - from + tail;
    ensure!(
        std::io::copy(&mut reference.take(length), candidate)? == length,
        "short JXL assembly"
    );
    candidate.set_len(start + length)?;
    Ok(())
}

fn inspect_open_jxl_boxes(
    file: &mut std::fs::File,
    mut inspect: impl FnMut([u8; 4], &mut std::fs::File, u64) -> anyhow::Result<()>,
) -> anyhow::Result<u64> {
    let total_size = file.metadata()?.len();
    let mut magic = [0_u8; 2];
    file.read_exact(&mut magic)?;
    if magic == JXL_CODESTREAM {
        return Ok(total_size);
    }

    file.seek(SeekFrom::Start(0))?;
    let mut container_magic = [0_u8; 12];
    file.read_exact(&mut container_magic)?;
    anyhow::ensure!(
        container_magic == JXL_CONTAINER,
        "unrecognized JXL container"
    );

    file.seek(SeekFrom::Start(0))?;
    let mut offset = 0_u64;
    let mut pure_size = 0_u64;
    while offset < total_size {
        anyhow::ensure!(total_size - offset >= 8, "truncated JXL box header");
        let mut header = [0_u8; 8];
        file.read_exact(&mut header)?;
        let size32 = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        let mut header_size = 8_u64;
        let box_size = match size32 {
            0 => total_size - offset,
            1 => {
                let mut extended = [0_u8; 8];
                file.read_exact(&mut extended)?;
                header_size = 16;
                u64::from_be_bytes(extended)
            }
            size => u64::from(size),
        };
        anyhow::ensure!(
            box_size >= header_size && box_size <= total_size - offset,
            "invalid JXL box size"
        );
        let payload = box_size - header_size;
        inspect([header[4], header[5], header[6], header[7]], file, payload)?;
        match &header[4..8] {
            b"jxlp" => {
                anyhow::ensure!(payload >= 4, "short JXL jxlp sequence header");
                pure_size = pure_size
                    .checked_add(payload - 4)
                    .ok_or_else(|| anyhow::anyhow!("JXL payload size overflow"))?;
            }
            b"jxlc" => {
                pure_size = pure_size
                    .checked_add(payload)
                    .ok_or_else(|| anyhow::anyhow!("JXL payload size overflow"))?;
            }
            _ => {}
        }
        offset += box_size;
        file.seek(SeekFrom::Start(offset))?;
    }
    anyhow::ensure!(pure_size > 0, "JXL container has no codestream payload");
    Ok(pure_size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn heif_ignores_thumbnail_metadata_and_padding_in_shared_mdat() -> anyhow::Result<()> {
        fn boxed(kind: [u8; 4], body: &[u8]) -> Vec<u8> {
            let mut data = u32::try_from(body.len() + 8)
                .unwrap()
                .to_be_bytes()
                .to_vec();
            data.extend(kind);
            data.extend(body);
            data
        }
        let fixture = |metadata_offset: u32| {
            let mut iinf = vec![0, 0, 0, 0, 0, 4];
            let mut iloc = vec![0, 0, 0, 0, 0x44, 0, 0, 4];
            for (id, kind, offset, len) in [
                (1, b"av01", 8u32, 6u32),
                (2, b"mime", metadata_offset, 17),
                (3, b"av01", 32, 3),
                (4, b"av01", 35, 2),
            ] {
                let mut info = vec![2, 0, 0, 0, 0, id, 0, 0];
                info.extend(kind);
                info.push(0);
                iinf.extend(boxed(*b"infe", &info));
                iloc.extend([0, id, 0, 0, 0, 1]);
                iloc.extend(offset.to_be_bytes());
                iloc.extend(len.to_be_bytes());
            }
            let mut refs = vec![0; 4];
            refs.extend(boxed(*b"thmb", &[0, 3, 0, 1, 0, 1]));
            refs.extend(boxed(*b"auxl", &[0, 4, 0, 1, 0, 1]));
            let mut meta = vec![0; 4];
            meta.extend(boxed(*b"pitm", &[0, 0, 0, 0, 0, 1]));
            meta.extend(boxed(*b"iinf", &iinf));
            meta.extend(boxed(*b"iref", &refs));
            meta.extend(boxed(*b"iloc", &iloc));
            [boxed(*b"mdat", &[0; 40]), boxed(*b"meta", &meta)].concat()
        };
        let f = tempfile::NamedTempFile::new()?;
        std::fs::write(f.path(), fixture(14))?;
        assert_eq!(measure_as(f.path(), FormatKind::Avif)?, 8);
        for invalid in [13, 34, u32::MAX] {
            std::fs::write(f.path(), fixture(invalid))?;
            assert!(heif(f.path()).is_err());
        }
        Ok(())
    }

    #[test]
    fn apng_counts_frame_payloads_without_sequence_numbers_or_text() -> anyhow::Result<()> {
        let mut bytes = PNG_SIGNATURE.to_vec();
        for (kind, length) in [
            (b"IHDR", 13u32),
            (b"acTL", 8),
            (b"fcTL", 26),
            (b"IDAT", 10),
            (b"tEXt", 512),
            (b"fcTL", 26),
            (b"fdAT", 17),
            (b"IEND", 0),
        ] {
            bytes.extend(length.to_be_bytes());
            bytes.extend(kind);
            bytes.resize(bytes.len() + usize::try_from(length)? + 4, 0);
        }
        let f = tempfile::NamedTempFile::new()?;
        std::fs::write(f.path(), bytes)?;
        assert_eq!(png(f.path())?, 13 + 8 + 26 * 2 + 10 + 17 - 4);
        Ok(())
    }

    #[test]
    fn webp_counts_alpha_and_animation_frames_without_riff_padding_or_xmp() -> anyhow::Result<()> {
        fn chunk(kind: [u8; 4], payload: &[u8]) -> Vec<u8> {
            let mut bytes = kind.to_vec();
            bytes.extend(u32::try_from(payload.len()).unwrap().to_le_bytes());
            bytes.extend(payload);
            bytes.resize(bytes.len().next_multiple_of(2), 0);
            bytes
        }
        let f = tempfile::NamedTempFile::new()?;
        let pixels = [chunk(*b"ALPH", &[1; 3]), chunk(*b"VP8 ", &[2; 5])].concat();
        let frame = chunk(*b"ANMF", &[&[0; 16][..], &pixels].concat());
        for (images, expected) in [(pixels, 8), (frame.repeat(2), 16)] {
            let mut webp = b"WEBP".to_vec();
            webp.extend(chunk(*b"XMP ", &[0; 999]));
            webp.extend(images);
            let mut data = chunk(*b"RIFF", &webp);
            std::fs::write(f.path(), &data)?;
            assert_eq!(measure_as(f.path(), FormatKind::WebP)?, expected);
            data.pop();
            std::fs::write(f.path(), data)?;
            assert!(measure_as(f.path(), FormatKind::WebP).is_err());
        }
        Ok(())
    }

    fn synthetic_tiff(tags: &[(u16, u32)], next: u32, chunks: &[u8]) -> Vec<u8> {
        let mut data = b"II\x2a\0\x08\0\0\0".to_vec();
        data.extend(u16::try_from(tags.len()).unwrap().to_le_bytes());
        for &(tag, value) in tags {
            data.extend(tag.to_le_bytes());
            let kind: u16 = if matches!(tag, 258 | 259 | 262 | 277 | 284) {
                3
            } else {
                4
            };
            data.extend(kind.to_le_bytes());
            data.extend(1u32.to_le_bytes());
            data.extend(value.to_le_bytes());
        }
        data.extend(next.to_le_bytes());
        data.extend(chunks);
        data
    }

    #[test]
    fn tiff_counts_disjoint_strips_and_padded_tiles() -> anyhow::Result<()> {
        let file = tempfile::NamedTempFile::new()?;
        let mut strips = synthetic_tiff(
            &[
                (256, 3),
                (257, 2),
                (258, 8),
                (259, 1),
                (262, 1),
                (273, 122),
                (277, 1),
                (278, 1),
                (279, 130),
            ],
            0,
            &[],
        );
        for index in [5, 8] {
            let count = 10 + index * 12 + 4;
            strips[count..count + 4].copy_from_slice(&2_u32.to_le_bytes());
        }
        for v in [138_u32, 143, 3, 3] {
            strips.extend(v.to_le_bytes());
        }
        strips.extend([1, 2, 3, 0, 0, 4, 5, 6]);
        std::fs::write(file.path(), &strips)?;
        assert_eq!(measure_as(file.path(), FormatKind::Tiff)?, 6);
        for (offset, value) in [(126, 140_u32), (126, 130), (130, 4)] {
            let mut bad = strips.clone();
            bad[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            std::fs::write(file.path(), bad)?;
            assert!(measure_as(file.path(), FormatKind::Tiff).is_err());
        }
        let tiled = synthetic_tiff(
            &[
                (256, 3),
                (257, 3),
                (258, 8),
                (259, 1),
                (262, 1),
                (277, 1),
                (322, 16),
                (323, 16),
                (324, 134),
                (325, 256),
            ],
            0,
            &[0; 256],
        );
        std::fs::write(file.path(), tiled)?;
        assert_eq!(measure_as(file.path(), FormatKind::Tiff)?, 256);
        Ok(())
    }

    #[test]
    fn tiff_chunks_exclude_headers_alignment_and_jpeg_metadata() -> anyhow::Result<()> {
        let img = image::GrayImage::from_pixel(3, 3, image::Luma([64]));
        let mut jpeg = Vec::new();
        image::DynamicImage::ImageLuma8(img).write_to(
            &mut std::io::Cursor::new(&mut jpeg),
            image::ImageFormat::Jpeg,
        )?;
        let file = tempfile::NamedTempFile::new()?;
        let tags = [
            (256, 3),
            (257, 3),
            (258, 8),
            (259, 7),
            (262, 1),
            (273, 122),
            (277, 1),
            (278, 3),
            (279, u32::try_from(jpeg.len())?),
        ];
        let pure = jpeg_stream(jpeg.as_slice(), u64::try_from(jpeg.len())?, false)?;
        assert!(pure < u64::try_from(jpeg.len())?);
        let mut data = synthetic_tiff(&tags, 0, &jpeg);
        data.extend([0; 5]);
        std::fs::write(file.path(), &data)?;
        assert_eq!(measure_as(file.path(), FormatKind::Tiff)?, pure);
        // Derive a metadata-free JPEG from this fixture's single leading JFIF segment.
        assert_eq!(&jpeg[2..4], &[0xff, 0xe0]);
        let jfif_end = 4 + usize::from(u16::from_be_bytes([jpeg[4], jpeg[5]]));
        let raster = [&jpeg[..2], &jpeg[jfif_end..]].concat();
        let mut clean_tags = tags;
        clean_tags[8].1 = u32::try_from(raster.len())?;
        std::fs::write(file.path(), synthetic_tiff(&clean_tags, 0, &raster))?;
        let digest = crate::image_formats::tiff_family::primary_jpeg_strip_digest;
        let length = u64::try_from(raster.len())?;
        assert_eq!(
            digest(file.path(), 122, length)?,
            Some(blake3::hash(&raster))
        );
        assert_eq!(digest(file.path(), 123, length)?, None);
        let comment = [&raster[..2], b"\xff\xfe\x00\x06note", &raster[2..]].concat();
        clean_tags[8].1 = u32::try_from(comment.len())?;
        std::fs::write(file.path(), synthetic_tiff(&clean_tags, 0, &comment))?;
        assert_eq!(
            digest(file.path(), 122, u64::try_from(comment.len())?)?,
            None
        );
        for (i, value) in [(5, 121), (5, u32::MAX), (7, 1), (8, 0)] {
            let mut modified = tags;
            modified[i].1 = value;
            std::fs::write(file.path(), synthetic_tiff(&modified, 0, &jpeg))?;
            assert!(measure_as(file.path(), FormatKind::Tiff).is_err());
        }
        std::fs::write(file.path(), synthetic_tiff(&tags, 8, &jpeg))?;
        assert!(measure_as(file.path(), FormatKind::Tiff).is_err());
        let mut shared = tags.to_vec();
        shared.push((347, 0));
        std::fs::write(file.path(), synthetic_tiff(&shared, 0, &jpeg))?;
        assert!(measure_as(file.path(), FormatKind::Tiff).is_err());
        let mut raw = tags;
        raw[3].1 = 1;
        raw[8].1 = 9;
        std::fs::write(file.path(), synthetic_tiff(&raw, 0, &[0; 9]))?;
        assert_eq!(measure_as(file.path(), FormatKind::Tiff)?, 9);
        Ok(())
    }

    #[test]
    fn jpeg_orientation_rejects_changed_frame_before_writing() -> anyhow::Result<()> {
        let mut bytes = JXL_CONTAINER.to_vec();
        bytes.extend(b"\0\0\0\x0ejxlp\0\0\0\0\xff\x0a\0\0\0\x09jbrdX\0\0\0\x0djxlp\x80\0\0\x01A");
        let candidate = tempfile::NamedTempFile::new()?;
        let donor = tempfile::NamedTempFile::new()?;
        std::fs::write(candidate.path(), &bytes)?;
        let mut changed = bytes.clone();
        *changed.last_mut().unwrap() = b'B';
        std::fs::write(donor.path(), &changed)?;
        assert!(
            apply_jpeg_orientation_header(&mut candidate.reopen()?, &mut donor.reopen()?).is_err()
        );
        assert_eq!(std::fs::read(candidate.path())?, bytes);
        Ok(())
    }

    #[test]
    fn native_view_omits_only_the_reconstruction_box() -> anyhow::Result<()> {
        let file = tempfile::NamedTempFile::new()?;
        let path = file.path();
        let mut original = JXL_CONTAINER.to_vec();
        let box_data = b"\0\0\0\x01jbrd\0\0\0\0\0\0\0\x11X";
        original.extend(box_data);
        let tail = b"\0\0\0\x0cxml jbrd\0\0\0\0jxlc\xff\x0a";
        original.extend(tail);
        std::fs::write(path, &original)?;
        let view = native_jxl_view(path)?.expect("JPEG reconstruction present");
        #[cfg(windows)]
        assert!(
            std::fs::File::options()
                .write(true)
                .open(view.path())
                .is_err()
        );
        assert_eq!(
            std::fs::read(view.path())?,
            [&JXL_CONTAINER[..], tail].concat()
        );
        assert_eq!(std::fs::read(path)?, original);
        assert!(native_jxl_view(view.path())?.is_none());
        original.splice(12..12, box_data.iter().copied());
        std::fs::write(path, original)?;
        assert!(native_jxl_view(path).is_err());
        Ok(())
    }

    #[test]
    fn jxl_reconstruction_probe_checks_box_types_and_rejects_incomplete_evidence()
    -> anyhow::Result<()> {
        let file = tempfile::NamedTempFile::new()?;
        let path = file.path();
        let probe = || has_jxl_box(path, *b"jbrd");
        std::fs::write(
            path,
            include_bytes!("../../tests/fixtures/synthetic_jpeg_lfs1.jxl.fixture"),
        )?;
        assert!(probe()?);
        std::fs::write(path, JXL_CODESTREAM)?;
        assert!(!probe()?);
        let mut boxes = JXL_CONTAINER.to_vec();
        boxes.extend(b"\0\0\0\x0ajxlc\xff\x0a\0\0\0\x0cxml jbrd");
        std::fs::write(path, &boxes)?;
        assert!(!probe()?);
        boxes.extend(b"\0\0\0\x0dbrobjbrd\x00");
        std::fs::write(path, &boxes)?;
        assert!(probe()?);
        boxes.extend(b"\0\0\0\x0bbrobjbr");
        std::fs::write(path, &boxes)?;
        assert!(probe().is_err());
        std::fs::write(path, b"not a JPEG XL file")?;
        assert!(probe().is_err());
        Ok(())
    }

    #[test]
    fn jpeg_payload_excludes_only_verified_app_alignment() -> anyhow::Result<()> {
        let mut jpeg = Vec::new();
        image::DynamicImage::new_rgb8(16, 16).write_to(
            &mut std::io::Cursor::new(&mut jpeg),
            image::ImageFormat::Jpeg,
        )?;
        let measure = |bytes: &[u8], chunk| jpeg_stream(bytes, u64::try_from(bytes.len())?, chunk);
        assert_eq!(&jpeg[2..4], &[0xff, 0xe0]);
        let jfif_end = 4 + usize::from(u16::from_be_bytes([jpeg[4], jpeg[5]]));
        let scan = &jpeg[jfif_end..];
        let expected = u64::try_from(scan.len() + JPEG_SOI.len())?;
        assert_eq!(measure(&jpeg, false)?, expected);
        let exif = b"\xff\xd8\xff\xe1\x00\x16Exif\0\0MM\0*\0\0\0\x08\0\0\0\0\0\0";
        for header in [&jpeg[..jfif_end], &exif[..]] {
            let padded = [header, &[0], scan].concat();
            assert_eq!(measure(&padded, false)?, expected);
            assert!(measure(&padded, true).is_err());
            assert!(measure(&padded[..padded.len() - 2], false).is_err());
            for gap in [&[1][..], &[0, 0]] {
                assert!(measure(&[header, gap, scan].concat(), false).is_err());
            }
        }
        let repeated = [&jpeg[..jfif_end], &[0], &exif[2..], &[0], scan].concat();
        assert!(measure(&repeated, false).is_err());
        Ok(())
    }

    #[test]
    fn metadata_never_counts_as_jpeg_payload() -> anyhow::Result<()> {
        let mut file = tempfile::Builder::new().suffix(".jpg").tempfile()?;
        let bytes = [
            &[0xFF, 0xD8][..],
            &[0xFF, 0xE1, 0x00, 0x06, 1, 2, 3, 4],
            &[0xFF, 0xDA, 0x00, 0x04, 5, 6, 7, 8],
            &[0xFF, 0xD9],
        ]
        .concat();
        file.write_all(&bytes)?;
        assert_eq!(jpeg(file.path())?, u64::try_from(bytes.len() - 8)?);
        Ok(())
    }

    #[test]
    fn malformed_payload_fails_instead_of_using_complete_file_size() -> anyhow::Result<()> {
        let mut file = tempfile::Builder::new().suffix(".png").tempfile()?;
        file.write_all(&PNG_SIGNATURE)?;
        file.write_all(&10_u32.to_be_bytes())?;
        file.write_all(b"IDAT")?;
        file.write_all(&[1, 2])?;
        assert!(png(file.path()).is_err());
        Ok(())
    }
}
