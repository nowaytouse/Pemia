//! Preserve the original animation container, including any companion packet.
use super::{FormatKind, apng, webp};
use crate::pipeline::verification::FinalInputObservation;
use anyhow::{Context, Result, ensure};
use std::io::{Read, Write};
use std::path::Path;

pub(super) const FILE_LIMIT: u64 = 64 * 1024 * 1024;

fn reference(
    kind: FormatKind,
    input: &Path,
    packet: Option<&FinalInputObservation>,
) -> Result<Option<tempfile::NamedTempFile>> {
    let Some(packet) = packet else {
        return Ok(None);
    };
    crate::metadata::validate_xmp_sidecar(packet.path())?;
    let mut xml = Vec::new();
    crate::io_utils::open_regular_nofollow(packet.path())?
        .take(crate::metadata::MAX_XMP_PREVIEW_BYTES + 1)
        .read_to_end(&mut xml)?;
    ensure!(
        u64::try_from(xml.len())? <= crate::metadata::MAX_XMP_PREVIEW_BYTES
            && blake3::hash(&xml).to_hex().as_str() == packet.blake3(),
        "Changed or oversized XMP packet"
    );
    let mut original = crate::io_utils::open_regular_nofollow(input)?;
    ensure!(
        original.metadata()?.len() <= FILE_LIMIT,
        "Animation exceeds verification budget"
    );
    let mut staged = tempfile::NamedTempFile::new()?;
    match kind {
        FormatKind::Png => {
            // Insert one uncompressed UTF-8 iTXt after IHDR. Never replace an existing packet.
            ensure!(
                std::str::from_utf8(&xml).is_ok() && !xml.contains(&0),
                "Invalid PNG XMP encoding"
            );
            let mut header = [0; 33];
            original.read_exact(&mut header)?;
            ensure!(&header[8..16] == b"\0\0\0\rIHDR", "Invalid APNG header");
            staged.write_all(&header)?;
            let prefix = b"iTXtXML:com.adobe.xmp\0\0\0\0\0";
            staged.write_all(&u32::try_from(prefix.len() - 4 + xml.len())?.to_be_bytes())?;
            staged.write_all(prefix)?;
            staged.write_all(&xml)?;
            let mut crc = crc32fast::Hasher::new();
            crc.update(prefix);
            crc.update(&xml);
            staged.write_all(&crc.finalize().to_be_bytes())?;
            std::io::copy(&mut original, &mut staged)?;
        }
        FormatKind::WebP => {
            let mut header = [0; 21];
            original.read_exact(&mut header)?;
            ensure!(
                &header[12..20] == b"VP8X\x0a\0\0\0" && header[20] & 4 == 0,
                "Invalid WebP feature flags"
            );
            let size = u32::from_le_bytes(header[4..8].try_into()?);
            ensure!(
                u64::from(size) + 8 == original.metadata()?.len(),
                "Invalid WebP container size"
            );
            let padded = xml.len().next_multiple_of(2);
            let updated = size
                .checked_add(u32::try_from(8 + padded)?)
                .context("WebP size overflow")?;
            header[4..8].copy_from_slice(&updated.to_le_bytes());
            header[20] |= 4;
            staged.write_all(&header)?;
            std::io::copy(&mut original, &mut staged)?;
            staged.write_all(b"XMP ")?;
            staged.write_all(&u32::try_from(xml.len())?.to_le_bytes())?;
            staged.write_all(&xml)?;
            if padded != xml.len() {
                staged.write_all(&[0])?;
            }
        }
        _ => anyhow::bail!("Unsupported animation container"),
    }
    Ok(Some(staged))
}

fn has_packet(input: &Path, kind: FormatKind) -> Result<bool> {
    if kind == FormatKind::Png {
        return Ok(crate::image::png_validation::inspect_chunks(
            input,
            |tag, len, file| {
                if matches!(tag, b"tEXt" | b"iTXt" | b"zTXt") && len >= 18 {
                    let mut keyword = [0; 18];
                    file.read_exact(&mut keyword)?;
                    file.seek_relative(-18)?;
                    return Ok(&keyword == b"XML:com.adobe.xmp\0");
                }
                Ok(false)
            },
        )?);
    }
    let data = crate::image::modern_lossy_static::read_static_probe_input(input)?;
    Ok(crate::image_formats::webp::contains_top_level_chunk(
        &data, *b"XMP ",
    )?)
}

fn check_packet(input: &Path, output: &Path, xmp: Option<&FinalInputObservation>) -> Result<()> {
    if let Some(packet) = xmp {
        ensure!(
            crate::metadata::has_exact_embedded_xmp(output, packet)?,
            "Animation XMP differs from its sidecar"
        );
        crate::metadata::verify_output_embedded_metadata_with_explicit_xmp(
            input,
            packet.path(),
            output,
        )?;
        packet.verify_unchanged()?;
    }
    Ok(())
}

pub(super) fn prepare(
    kind: FormatKind,
    input: &Path,
    output: &Path,
    xmp: Option<&FinalInputObservation>,
) -> Result<bool> {
    if input.metadata()?.len() > FILE_LIMIT || (xmp.is_some() && has_packet(input, kind)?) {
        return Ok(false);
    }
    let staged = reference(kind, input, xmp)?;
    let original = staged.as_ref().map_or(input, |file| file.path());
    let smaller = match kind {
        FormatKind::Png => apng::optimize(original, output)?,
        FormatKind::WebP => webp::optimize(original, output)?,
        _ => return Ok(false),
    };
    // Both candidates contain the very same XMP. Only frame bytes can win.
    if !smaller {
        return Ok(false);
    }
    check_packet(input, output, xmp)?;
    Ok(true)
}

pub(in crate::image) fn verify(
    kind: FormatKind,
    input: &Path,
    output: &Path,
    xmp: Option<&Path>,
) -> Result<()> {
    let _uncached = crate::common_utils::UncachedVerificationScope::new()?;
    let packet = xmp.map(FinalInputObservation::capture).transpose()?;
    ensure!(
        packet.is_none() || !has_packet(input, kind)?,
        "Conflicting animation XMP"
    );
    let staged = reference(kind, input, packet.as_ref())?;
    let original = staged.as_ref().map_or(input, |file| file.path());
    match kind {
        FormatKind::Png => apng::verify(original, output)?,
        FormatKind::WebP => webp::verify(original, output)?,
        _ => anyhow::bail!("Invalid animation delivery"),
    }
    check_packet(input, output, packet.as_ref())
}
