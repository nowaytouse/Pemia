//! Merge metadata into a private GIF without rewriting its frames or timing.
use super::OriginalXmpError::DamagedGif;
use md5::{Digest, Md5};
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

const XMP_HEADER: &[u8] = b"\x21\xff\x0bXMP DataXMP";
const TERMINATOR: &[u8] = b"<?xpacket end=\"w\"?>";

// GIF89a application extension. One copy before the trailer covers every identical
// primary XMP block. Other readers keep seeing only the standard visible packet.
const RECOVERY_HEADER: &[u8] = b"\x21\xff\x0bPEMIAXMP001";

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        crate::UnifiedError::analysis_error(
            "Invalid or conflicting GIF XMP recovery data. Original retained",
        ),
    )
}

fn validate_xml(mut bytes: &[u8], path: &Path) -> io::Result<()> {
    if bytes.is_empty() || bytes.len() as u64 > super::MAX_XMP_PREVIEW_BYTES || bytes.contains(&0) {
        return Err(invalid());
    }
    super::xmp_preview::validate(&mut bytes, path).map_err(|_| io::Error::other(DamagedGif))
}

fn visible_xml<'a>(block: &'a [u8], path: &Path) -> io::Result<&'a [u8]> {
    let mut zone = Vec::with_capacity(258);
    append_landing_zone(&mut zone);
    let bytes = block
        .strip_prefix(XMP_HEADER)
        .and_then(|payload| payload.strip_suffix(zone.as_slice()))
        .ok_or_else(|| io::Error::other(DamagedGif))?;
    validate_xml(bytes, path)?;
    Ok(bytes)
}

fn matching_xml<'a>(visible: &'a [u8], digest: &str, path: &Path) -> io::Result<Option<&'a [u8]>> {
    for bytes in [Some(visible), visible.strip_suffix(TERMINATOR)]
        .into_iter()
        .flatten()
    {
        if blake3::hash(bytes).to_hex().as_str() == digest {
            validate_xml(bytes, path)?;
            return Ok(Some(bytes));
        }
    }
    Ok(None)
}

// Each entry is a big-endian length and bytes. Zero references the visible XML,
// MAX references it without the writer's optional terminal instruction.
fn archive_payload(visible: &[u8], primary: &[u8], sidecar: &[u8]) -> io::Result<Vec<u8>> {
    let mut body = Vec::new();
    for xml in [primary, sidecar] {
        let len = if visible == xml {
            0
        } else if visible.strip_suffix(TERMINATOR) == Some(xml) {
            u32::MAX
        } else {
            u32::try_from(xml.len()).map_err(|_| invalid())?
        };
        body.extend(len.to_be_bytes());
        if !matches!(len, 0 | u32::MAX) {
            body.extend_from_slice(xml);
        }
    }
    Ok(body)
}

fn recovery_block(mut prefix: blake3::Hasher, body: &[u8]) -> io::Result<Vec<u8>> {
    let mut block = RECOVERY_HEADER.to_vec();
    block.push(32);
    block.extend_from_slice(prefix.update(body).finalize().as_bytes());
    for chunk in body.chunks(255) {
        block.push(u8::try_from(chunk.len()).map_err(|_| invalid())?);
        block.extend_from_slice(chunk);
    }
    block.push(0);
    Ok(block)
}

struct Archive {
    primary: Vec<u8>,
    sidecar: Vec<u8>,
}

fn read_recovery(
    media: &[u8],
    span: std::ops::Range<usize>,
    visible: &[u8],
    path: &Path,
) -> io::Result<Archive> {
    let mut input = media[span.clone()]
        .strip_prefix(RECOVERY_HEADER)
        .and_then(|data| data.strip_prefix(&[32]))
        .ok_or_else(invalid)?;
    let digest = input.split_off(..32).ok_or_else(invalid)?;
    let mut body = Vec::new();
    while let Some((&length, rest)) = input.split_first() {
        input = rest;
        if length == 0 {
            break;
        }
        if body.len() as u64 + u64::from(length) > super::MAX_XMP_PREVIEW_BYTES * 2 + 8 {
            return Err(invalid());
        }
        body.extend_from_slice(input.split_off(..usize::from(length)).ok_or_else(invalid)?);
        if length != 255 && input != [0] {
            return Err(invalid());
        }
    }
    let binding = blake3::Hasher::new()
        .update(&media[..span.start])
        .update(&body)
        .finalize();
    if !input.is_empty() || binding.as_bytes() != digest {
        return Err(invalid());
    }
    let mut bytes = body.as_slice();
    let mut unpack = || -> io::Result<Vec<u8>> {
        let len = u32::from_be_bytes(
            bytes
                .split_off(..4)
                .ok_or_else(invalid)?
                .try_into()
                .map_err(|_| invalid())?,
        );
        let xml = match len {
            0 => visible,
            u32::MAX => visible.strip_suffix(TERMINATOR).ok_or_else(invalid)?,
            _ => bytes
                .split_off(..usize::try_from(len).map_err(|_| invalid())?)
                .ok_or_else(invalid)?,
        };
        validate_xml(xml, path)?;
        Ok(xml.to_vec())
    };
    let primary = unpack()?;
    let sidecar = unpack()?;
    if !bytes.is_empty() || body != archive_payload(visible, &primary, &sidecar)? {
        return Err(invalid());
    }
    Ok(Archive { primary, sidecar })
}

struct Packets {
    spans: Vec<std::ops::Range<usize>>,
    archive: Option<Archive>,
}

fn packets(media: &[u8], path: &Path, trailer: usize) -> io::Result<Packets> {
    let mut spans = Vec::new();
    let mut recovery = None;
    let mut duplicate = false;
    let mut total = 0u64;
    crate::media_meta_utils::scan_gif_applications(media, |vendor, span| {
        if vendor != b"XMP DataXMP" && !vendor.starts_with(b"PEMIAXMP") {
            return;
        }
        total = total.saturating_add(span.len() as u64);
        if total > super::XMP_OVERLAY_MAX_BYTES {
            return;
        }
        if vendor == b"XMP DataXMP" {
            spans.push(span);
        } else {
            duplicate |= recovery.replace(span).is_some();
        }
    })?;
    if total > super::XMP_OVERLAY_MAX_BYTES {
        return Err(invalid());
    }
    let first = spans.first().map(|span| &media[span.clone()]);
    if spans
        .iter()
        .skip(1)
        .any(|span| Some(&media[span.clone()]) != first)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            crate::UnifiedError::analysis_error(
                "conflicting embedded GIF XMP packets; originals retained",
            ),
        ));
    }
    let visible = first.map(|block| visible_xml(block, path)).transpose()?;
    let archive = if let Some(span) = recovery {
        if duplicate || span.end != trailer {
            return Err(invalid());
        }
        Some(read_recovery(
            media,
            span,
            visible.ok_or_else(invalid)?,
            path,
        )?)
    } else {
        None
    };
    Ok(Packets { spans, archive })
}

fn read_packets(path: &Path) -> io::Result<(Vec<u8>, Packets)> {
    let mut media = Vec::new();
    crate::io_utils::open_regular_nofollow(path)?.read_to_end(&mut media)?;
    let layout = crate::media_meta_utils::verified_gif_layout(io::Cursor::new(&media), true)?;
    let trailer = media
        .len()
        .checked_sub(layout.suffix_len + 1)
        .filter(|&index| layout.frames > 0 && media[index] == b';')
        .ok_or_else(invalid)?;
    let parsed = packets(&media, path, trailer)?;
    Ok((media, parsed))
}

pub(super) fn has_exact_packet(
    path: &Path,
    packet: &crate::pipeline::verification::FinalInputObservation,
) -> io::Result<bool> {
    packet.verify_unchanged()?;
    has_packet_digest(path, packet.blake3())
}

pub(super) fn has_packet_digest(path: &Path, digest: &str) -> io::Result<bool> {
    Ok(crate::XmpMerger::recover_gif_sidecar(path, digest)?.is_some())
}

fn append_landing_zone(block: &mut Vec<u8>) {
    block.push(1);
    block.extend((0..=255_u8).rev());
    block.push(0);
}

// The GIF application extension embeds the UTF-8 XMP packet, followed by
// Adobe's landing zone for readers that consume the packet as GIF sub-blocks.
fn application_block(path: &Path, expected: Option<&str>) -> io::Result<Vec<u8>> {
    let mut file = crate::io_utils::open_regular_nofollow(path)?;
    let length = super::validate_xmp_preview_document(&mut file, path)?;
    let mut block = XMP_HEADER.to_vec();
    let start = block.len();
    file.take(length).read_to_end(&mut block)?;
    let packet = &block[start..];
    let xml = std::str::from_utf8(packet).map_err(io::Error::other)?;
    if xml.contains('\0')
        || expected.is_some_and(|hash| blake3::hash(packet).to_hex().as_str() != hash)
    {
        return Err(io::Error::other("invalid GIF XMP or changed sidecar"));
    }
    // Some standalone sidecars omit the instruction used by GIF metadata readers
    // to separate the XML from the binary landing zone.
    if !xml
        .trim_end()
        .rsplit_once("<?")
        .is_some_and(|(_, last)| last.starts_with("xpacket end=") && last.ends_with("?>"))
    {
        block.extend_from_slice(TERMINATOR);
    }
    if (block.len() - start) as u64 > super::MAX_XMP_PREVIEW_BYTES {
        return Err(invalid());
    }
    append_landing_zone(&mut block);
    Ok(block)
}

impl crate::XmpMerger {
    /// Read a GIF sidecar by independent digest. A merged primary packet alone
    /// cannot prove the presence of the submitted XML.
    /// # Errors
    /// Invalid or ambiguous framing, damaged packets and read failures are rejected.
    pub fn recover_gif_sidecar(path: &Path, expected_digest: &str) -> io::Result<Option<Vec<u8>>> {
        let (media, parsed) = read_packets(path)?;
        if let Some(archive) = parsed.archive {
            return Ok(
                (blake3::hash(&archive.sidecar).to_hex().as_str() == expected_digest)
                    .then_some(archive.sidecar),
            );
        }
        let Some(span) = parsed.spans.first() else {
            return Ok(None);
        };
        let visible = visible_xml(&media[span.clone()], path)?;
        Ok(matching_xml(visible, expected_digest, path)?.map(<[u8]>::to_vec))
    }

    /// Extract the recovery extension's sidecar, if any. Its internal checksum
    /// validates integrity only. Historical attribution needs an independent digest.
    /// # Errors
    /// Returns an error on invalid data or an incomplete read.
    pub fn embedded_gif_sidecar(path: &Path) -> io::Result<Option<Vec<u8>>> {
        Ok(read_packets(path)?.1.archive.map(|a| a.sidecar))
    }

    /// Recover the pre-merge primary XML, if recorded in the recovery extension.
    /// # Errors
    /// Returns an error on invalid data or an incomplete read.
    pub fn original_gif_xmp(path: &Path) -> io::Result<Option<Vec<u8>>> {
        Ok(read_packets(path)?.1.archive.map(|a| a.primary))
    }

    pub(crate) fn write_gif_delivery(
        source: &Path,
        xmp: &Path,
        staged: &Path,
        source_digest: &str,
        xmp_digest: &str,
    ) -> io::Result<()> {
        Self::write_gif_overlay(source, xmp, staged, source_digest, xmp_digest, || {
            File::create_new(staged)
        })
    }

    /// Reproduce a GIF overlay in scratch and compare the entire result. A merged
    /// packet still needs its own byte proof before a sidecar may be removed.
    /// # Errors
    /// Fails if the GIF, packet or their association cannot be verified.
    pub fn matches_gif_overlay(
        original: &crate::pipeline::verification::FinalInputObservation,
        packet: &crate::pipeline::verification::FinalInputObservation,
        output: &crate::pipeline::verification::FinalInputObservation,
    ) -> io::Result<bool> {
        let staged = tempfile::Builder::new().suffix(".gif").tempfile()?;
        Self::stage_gif_copy(original.path(), packet.path(), &staged, original.blake3())?;
        packet.verify_unchanged()?;
        let hash = blake3::Hasher::new()
            .update_reader(staged.reopen()?)?
            .finalize();
        if hash.to_hex().as_str() == output.blake3() {
            return Ok(true);
        }

        // Historical field-only overlays predate recovery data. Compare that exact
        // representation for the report only. It cannot prove sidecar custody.
        if output.metadata().len() >= staged.as_file().metadata()?.len() {
            return Ok(false);
        }
        let mut data = Vec::new();
        staged.reopen()?.read_to_end(&mut data)?;
        let mut extension = None;
        crate::media_meta_utils::scan_gif_applications(&data, |vendor, span| {
            if vendor == b"PEMIAXMP001" {
                extension = Some(span);
            }
        })?;
        let Some(span) = extension else {
            return Ok(false);
        };
        if Self::embedded_gif_sidecar(original.path())?.is_some() {
            return Ok(false);
        }
        let layout = crate::media_meta_utils::verified_gif_layout(io::Cursor::new(&data), true)?;
        data.drain(span);
        if layout.checksums != 0 {
            data.truncate(data.len() - layout.suffix_len);
            let mut md5 = Md5::new();
            md5.update(&data);
            for record in crate::media_meta_utils::gif_checksums(md5, layout.checksums) {
                data.extend(record);
            }
        }
        Ok(blake3::hash(&data).to_hex().as_str() == output.blake3())
    }

    pub(crate) fn stage_gif_copy(
        source: &Path,
        xmp: &Path,
        staged: &tempfile::NamedTempFile,
        source_digest: &str,
    ) -> io::Result<()> {
        let packet = crate::pipeline::verification::FinalInputObservation::capture(xmp)?;
        Self::write_gif_overlay(
            source,
            xmp,
            staged.path(),
            source_digest,
            packet.blake3(),
            || staged.reopen(),
        )?;
        if super::find_xmp_sidecar(source)?.as_deref() != Some(xmp) {
            return Err(io::Error::other("GIF companion changed during staging"));
        }
        packet.verify_unchanged()
    }

    pub(crate) fn write_gif_overlay(
        source: &Path,
        xmp: &Path,
        staged: &Path,
        source_digest: &str,
        xmp_digest: &str,
        open_stage: impl FnOnce() -> io::Result<File>,
    ) -> io::Result<()> {
        let mut media = Vec::new();
        crate::io_utils::open_regular_nofollow(source)?.read_to_end(&mut media)?;
        if blake3::hash(&media).to_hex().as_str() != source_digest {
            return Err(io::Error::other("GIF changed since admission"));
        }
        let layout = crate::media_meta_utils::verified_gif_layout(io::Cursor::new(&media), true)?;
        if layout.frames == 0 {
            return Err(io::Error::other("GIF changed since admission"));
        }
        let trailer = media
            .len()
            .checked_sub(layout.suffix_len + 1)
            .filter(|&i| media[i] == b';')
            .ok_or_else(|| io::Error::other("verified GIF trailer unavailable"))?;
        if layout.checksums != 0 {
            media.truncate(trailer + 1);
        }
        let Packets { mut spans, archive } = packets(&media, source, trailer)?;
        let mut block = application_block(xmp, Some(xmp_digest))?;
        if spans.is_empty() {
            spans.push(trailer..trailer);
        }
        let original = &media[spans[0].clone()];
        if let Some(existing) = archive {
            // Never overwrite an earlier recovery packet to accommodate a new sidecar.
            if blake3::hash(&existing.sidecar).to_hex().as_str() != xmp_digest {
                return Err(invalid());
            }
            block = original.to_vec();
        }
        let changes = original != block;
        if changes
            && !original.is_empty()
            && super::xmp_references_manifest(visible_xml(original, source)?)
        {
            return Err(io::Error::other(
                "GIF XMP refers to provenance. Original retained",
            ));
        }
        if changes
            && crate::image_formats::gif::has_c2pa_application_extension(&media)
                .map_err(io::Error::other)?
        {
            return Err(io::Error::other(
                "GIF has signed provenance; original and XMP retained",
            ));
        }
        let mut recovery = None;
        if changes && !original.is_empty() {
            let merged =
                Self::combined_xmp_packet(xmp, source, xmp_digest).map_err(io::Error::other)?;
            let visible = application_block(&merged, None)?;
            let sidecar =
                matching_xml(visible_xml(&block, xmp)?, xmp_digest, xmp)?.ok_or_else(invalid)?;
            recovery = Some(archive_payload(
                visible_xml(&visible, &merged)?,
                visible_xml(original, source)?,
                sidecar,
            )?);
            block = visible;
        }

        let extra = recovery.as_ref().map_or(0, |payload| {
            let len = payload.len() as u64;
            len + len.div_ceil(255) + RECOVERY_HEADER.len() as u64 + 34
        });
        if changes
            && (block.len() as u64)
                .saturating_mul(spans.len() as u64)
                .saturating_add(extra)
                > super::XMP_OVERLAY_MAX_BYTES
        {
            return Err(io::Error::other(
                "repeated GIF XMP exceeds the archive size limit",
            ));
        }

        let mut expected = blake3::Hasher::new();
        {
            let mut output = open_stage()?;
            let mut checksum = (layout.checksums > 0).then(Md5::new);
            let mut write = |expected: &mut blake3::Hasher, part: &[u8]| -> io::Result<()> {
                output.write_all(part)?;
                expected.update(part);
                if let Some(md5) = &mut checksum {
                    md5.update(part);
                }
                Ok(())
            };
            write(&mut expected, if changes { b"GIF89a" } else { &media[..6] })?;
            let mut cursor = 6;
            for span in spans {
                write(&mut expected, &media[cursor..span.start])?;
                write(&mut expected, &block)?;
                cursor = span.end;
            }
            if let Some(body) = &recovery {
                write(&mut expected, &media[cursor..trailer])?;
                let extension = recovery_block(expected.clone(), body)?;
                write(&mut expected, &extension)?;
                cursor = trailer;
            }
            write(&mut expected, &media[cursor..])?;
            if let Some(md5) = checksum {
                for suffix in crate::media_meta_utils::gif_checksums(md5, layout.checksums) {
                    output.write_all(&suffix)?;
                    expected.update(&suffix);
                }
            }
        }
        let actual = if recovery.is_some() {
            // Readback failures indicate a broken delivery, never a bad input to skip.
            let (delivered, parsed) = read_packets(staged).map_err(io::Error::other)?;
            let stored = parsed
                .archive
                .ok_or_else(|| io::Error::other("Missing staged GIF XMP recovery data"))?;
            if stored.primary != visible_xml(original, source)?
                || blake3::hash(&stored.sidecar).to_hex().as_str() != xmp_digest
            {
                return Err(io::Error::other(
                    "Staged GIF XMP recovery data differs from the input",
                ));
            }
            blake3::hash(&delivered)
        } else {
            if !crate::media_meta_utils::is_verified_gif(staged)? {
                return Err(io::Error::other("Unverified staged GIF"));
            }
            blake3::Hasher::new()
                .update_reader(File::open(staged)?)?
                .finalize()
        };
        if actual != expected.finalize() {
            return Err(io::Error::other(
                "staged GIF differs from the verified delivery",
            ));
        }
        super::verify_output_embedded_metadata_with_explicit_xmp(source, xmp, staged)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, process::Command};
    const HEADER: &[u8] = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff";
    const FRAME: &[u8] = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x44\x01\x00";
    const GCE: &[u8] = b"\x21\xf9\x04\x08\x07\x00\x00\x00";

    fn packet(fields: &str) -> String {
        format!(
            r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" {fields}/></rdf:RDF></x:xmpmeta>"#
        )
    }

    #[test]
    fn gif_xmp_recovery_binds_packets_and_refuses_tampering() -> io::Result<()> {
        use crate::XmpMerger;

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("still.gif");
        let xmp = dir.path().join("still.xmp");
        let xml = packet(r#"xmp:Rating="4""#);
        fs::write(&xmp, &xml)?;
        let block = application_block(&xmp, None)?;
        let visible = visible_xml(&block, &xmp)?;
        let prefix = [HEADER, FRAME, &block].concat();
        let mut binding = blake3::Hasher::new();
        binding.update(&prefix);
        // A reference to a complete or exactly unframed visible packet costs four bytes.
        assert_eq!(archive_payload(visible, visible, xml.as_bytes())?.len(), 8);
        let raw = packet(r#"xmp:Label="original""#);
        let digest = blake3::hash(raw.as_bytes()).to_hex();
        let body = archive_payload(visible, visible, raw.as_bytes())?;
        let extension = recovery_block(binding.clone(), &body)?;
        let gif = [&prefix[..], &extension, b";"].concat();
        fs::write(&path, &gif)?;
        assert_eq!(
            XmpMerger::recover_gif_sidecar(&path, &digest)?.as_deref(),
            Some(raw.as_bytes())
        );
        assert_eq!(
            XmpMerger::original_gif_xmp(&path)?.as_deref(),
            Some(visible)
        );
        assert!(!has_packet_digest(
            &path,
            &blake3::hash(xml.as_bytes()).to_hex()
        )?);
        assert!(super::super::archive_xmp_matches(
            &path,
            &blake3::hash(&gif).to_hex(),
            &digest
        )?);
        let check_rejected = |media: &[u8]| -> io::Result<()> {
            fs::write(&path, media)?;
            assert!(XmpMerger::recover_gif_sidecar(&path, &digest).is_err());
            Ok(())
        };
        for offset in [13, prefix.len() + RECOVERY_HEADER.len() + 1, gif.len() - 4] {
            let mut changed = gif.clone();
            changed[offset] ^= 1;
            check_rejected(&changed)?;
        }
        check_rejected(&[&prefix[..], &extension, &extension, b";"].concat())?;
        check_rejected(&[&prefix[..], &extension, FRAME, b";"].concat())?;
        check_rejected(&gif[..gif.len() - 2])?;
        let mut malformed = body;
        malformed[4..8].copy_from_slice(&u32::MAX.wrapping_sub(1).to_be_bytes());
        check_rejected(
            &[
                &prefix[..],
                &recovery_block(binding.clone(), &malformed)?,
                b";",
            ]
            .concat(),
        )?;
        let substituted =
            archive_payload(visible, visible, packet(r#"xmp:Rating="1""#).as_bytes())?;
        fs::write(
            &path,
            [&prefix[..], &recovery_block(binding, &substituted)?, b";"].concat(),
        )?;
        assert!(!has_packet_digest(&path, &digest)?);
        Ok(())
    }

    #[test]
    fn archive_xmp_recognizes_only_complete_gif_delivery_framing() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("sample.gif");
        let sidecar = dir.path().join("sample.xmp");
        let bare = packet(r#"xmp:Rating="3""#);
        let digest = blake3::hash(bare.as_bytes()).to_hex();
        fs::write(&sidecar, &bare)?;
        let block = application_block(&sidecar, None)?;
        fs::remove_file(sidecar)?;
        let bytes = [HEADER, FRAME, FRAME, &block, b";"].concat();
        fs::write(&path, &bytes)?;
        let media = blake3::hash(&bytes).to_hex();
        assert!(super::super::archive_xmp_matches(&path, &media, &digest)?);
        let framed = blake3::hash(&[bare.as_bytes(), TERMINATOR].concat()).to_hex();
        assert!(has_packet_digest(&path, &framed)?);
        assert!(!has_packet_digest(&path, &media)?);
        Ok(())
    }

    #[test]
    fn gif_xmp_apng_delivery_preserves_animation_and_rejects_conflicting_packets()
    -> anyhow::Result<()> {
        if !crate::ExiftoolBuilder::check_available() {
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("animation.png");
        let xmp = dir.path().join("animation.xmp");
        let dst = dir.path().join("candidate.gif");
        let apng = crate::image_detection::synthetic_two_frame_apng_for_test();
        let white = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x4c\x01\x00";
        let frames = [HEADER, GCE, FRAME, GCE, white].concat();
        fs::write(&src, &apng)?;
        fs::write(&xmp, packet(r#"xmp:Rating="2""#))?;
        let other = application_block(&xmp, None)?;
        let xml = packet(r#"xmp:Rating="4""#);
        fs::write(&xmp, &xml)?;
        let block = application_block(&xmp, None)?;
        fs::write(&dst, [&frames[..], b";"].concat())?;
        assert!(super::super::merge_xmp_sidecar_into_dest(&src, &dst)?);
        assert_eq!(fs::read(&dst)?, [&frames[..], &block, b";"].concat());
        assert!(crate::media_meta_utils::gif_has_displayed_motion(&dst)?);

        let conflict = [&frames[..], &other, &block, b";"].concat();
        fs::write(&dst, &conflict)?;
        let refusal = super::super::merge_xmp_sidecar_into_dest(&src, &dst)
            .expect_err("conflicting embedded packets must block publication");
        let error = anyhow::Error::new(crate::UnifiedError::from(refusal));
        assert!(!crate::BatchErrorMode::LogAndContinue.should_abort_error(&error));
        assert!(crate::BatchErrorMode::FailFast.should_abort_error(&error));
        assert_eq!(fs::read(dst)?, conflict);
        assert_eq!(fs::read(xmp)?, xml.as_bytes());
        assert_eq!(fs::read(src)?, apng);
        Ok(())
    }

    #[test]
    fn gif_xmp_merges_fields_and_preserves_both_frames_and_padding() -> anyhow::Result<()> {
        use crate::pipeline::verification::FinalInputObservation;

        if !crate::ExiftoolBuilder::check_available() {
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let base = temp.path();
        let source = base.join("animation.webp");
        let sidecar = base.join("animation.xmp");
        let first = base.join("first.gif");
        let merged = base.join("merged.gif");
        let white = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x4c\x01\x00";
        let raw = [HEADER, GCE, FRAME, GCE, white, b";\0\r\n"].concat();
        fs::write(&source, &raw)?;
        let embed = |src: &Path, dst: &Path, xml: &str| -> anyhow::Result<()> {
            fs::write(&sidecar, xml)?;
            crate::XmpMerger::write_gif_delivery(
                src,
                &sidecar,
                dst,
                &blake3::hash(&fs::read(src)?).to_hex(),
                &blake3::hash(xml.as_bytes()).to_hex(),
            )?;
            Ok(())
        };
        let original = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
          <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
            <rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"
              xmp:CreatorTool="synthetic" xmp:Rating="1"
              xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
              xmlns:stEvt="http://ns.adobe.com/xap/1.0/sType/ResourceEvent#">
              <xmpMM:Pantry><rdf:Bag><rdf:li rdf:parseType="Resource">
                <xmpMM:History><rdf:Seq><rdf:li stEvt:action="created" stEvt:softwareAgent="fixture"/></rdf:Seq></xmpMM:History>
              </rdf:li></rdf:Bag></xmpMM:Pantry>
            </rdf:Description>
          </rdf:RDF>
        </x:xmpmeta>"#;
        embed(&source, &first, original)?;
        assert!(has_exact_packet(
            &first,
            &FinalInputObservation::capture(&sidecar)?
        )?);
        let overlay = packet(r#"xmp:Rating="4" xmp:Label="overlay""#);
        embed(&first, &merged, &overlay)?;
        let input = FinalInputObservation::capture(&sidecar)?;
        assert!(has_exact_packet(&merged, &input)?);
        assert!(crate::XmpMerger::embedded_gif_sidecar(&first)?.is_none());
        assert_eq!(
            crate::XmpMerger::recover_gif_sidecar(&merged, input.blake3())?.as_deref(),
            Some(overlay.as_bytes())
        );
        assert_eq!(
            crate::XmpMerger::original_gif_xmp(&merged)?,
            Some([original.as_bytes(), TERMINATOR].concat())
        );
        assert_eq!(
            crate::XmpMerger::embedded_gif_sidecar(&merged)?.as_deref(),
            Some(overlay.as_bytes())
        );
        let copy = merged.with_extension("xmp");
        fs::copy(&sidecar, &copy)?;
        let adjacent = FinalInputObservation::capture(&copy)?;
        assert!(crate::checkpoint::verify_cleanup_xmp(
            &first,
            &merged,
            &input,
            Some(&adjacent),
            false
        )?);
        assert!(crate::checkpoint::verify_cleanup_xmp(
            &first,
            &merged,
            &input,
            Some(&adjacent),
            true
        )?);
        assert!(crate::media_meta_utils::gif_has_displayed_motion(&merged)?);
        let merged_bytes = fs::read(&merged)?;
        let mut spans = Vec::new();
        let scan =
            crate::media_meta_utils::scan_gif_headers_from_bytes(&merged_bytes, |s| spans.push(s))?;
        assert_eq!(scan.frame_count, 2);
        assert_eq!(spans.len(), 1);
        let xmp = &spans[0];
        assert!(merged_bytes[xmp.end..].starts_with(RECOVERY_HEADER));
        assert_eq!(
            [
                &merged_bytes[..xmp.start],
                &merged_bytes[merged_bytes.len() - 4..]
            ]
            .concat(),
            raw
        );
        let legacy = base.join("legacy.gif");
        fs::write(&legacy, [&merged_bytes[..xmp.end], b";\0\r\n"].concat())?;
        let paired = first.with_extension("xmp");
        fs::copy(&sidecar, &paired)?;
        let stored = FinalInputObservation::capture(&paired)?;
        assert!(crate::XmpMerger::matches_gif_overlay(
            &FinalInputObservation::capture(&first)?,
            &stored,
            &FinalInputObservation::capture(&legacy)?
        )?);
        assert!(!has_exact_packet(&legacy, &stored)?);
        let repeated = base.join("repeat.gif");
        embed(&merged, &repeated, &overlay)?;
        assert_eq!(fs::read(&repeated)?, merged_bytes);
        assert!(embed(&merged, &base.join("conflict.gif"), original).is_err());
        fs::write(&sidecar, &overlay)?;
        let readback = Command::new("exiftool")
            .args([
                "-s3",
                "-XMP-xmp:CreatorTool",
                "-XMP-xmp:Rating",
                "-XMP-xmp:Label",
                "-XMP-xmpMM:PantryHistoryAction",
                "-FrameCount",
            ])
            .arg(&merged)
            .output()?;
        assert!(readback.status.success());
        assert_eq!(
            String::from_utf8(readback.stdout)?
                .lines()
                .collect::<Vec<_>>(),
            ["synthetic", "4", "overlay", "created", "2"]
        );
        assert_eq!(fs::read(source)?, raw);
        assert_eq!(fs::read(sidecar)?, overlay.as_bytes());
        Ok(())
    }

    #[test]
    fn gif_xmp_merges_identical_copies_in_place_and_rejects_conflicts() -> anyhow::Result<()> {
        if !crate::ExiftoolBuilder::check_available() {
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("animation.gif");
        let sidecar = dir.path().join("animation.xmp");
        let staged = dir.path().join("delivery.gif");
        fs::write(
            &sidecar,
            packet(r#"xmp:CreatorTool="fixture" xmp:Rating="1""#),
        )?;
        let original = application_block(&sidecar, None)?;
        let overlay = packet(r#"xmp:Rating="4" xmp:Label="overlay""#);
        fs::write(&sidecar, &overlay)?;
        let other = application_block(&sidecar, None)?;
        let white = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x4c\x01\x00";
        let gif = |a: &[u8], b: &[u8]| [HEADER, a, GCE, FRAME, b, GCE, white, b";\0\r\n"].concat();
        let deliver = |input: &[u8]| -> io::Result<()> {
            fs::write(&source, input)?;
            crate::XmpMerger::write_gif_delivery(
                &source,
                &sidecar,
                &staged,
                &blake3::hash(input).to_hex(),
                &blake3::hash(overlay.as_bytes()).to_hex(),
            )
        };
        assert!(
            deliver(&gif(&original, &other))
                .unwrap_err()
                .to_string()
                .contains("conflicting")
        );
        assert!(!staged.exists());
        let raw = gif(&original, &original);
        deliver(&raw)?;
        let data = fs::read(&staged)?;
        let mut spans = Vec::new();
        crate::media_meta_utils::scan_gif_headers_from_bytes(&data, |span| spans.push(span))?;
        assert_eq!(spans.len(), 2);
        let merged = &data[spans[0].clone()];
        let mut recovery = Vec::new();
        crate::media_meta_utils::scan_gif_applications(&data, |vendor, span| {
            if vendor == b"PEMIAXMP001" {
                recovery.push(span);
            }
        })?;
        assert_eq!(recovery.len(), 1);
        let range = &recovery[0];
        assert_eq!(
            [&data[..range.start], &data[range.end..]].concat(),
            gif(merged, merged)
        );
        assert_ne!(merged, original);
        assert_ne!(merged, other);
        assert!(crate::media_meta_utils::gif_has_displayed_motion(&staged)?);
        assert_eq!(fs::read(source)?, raw);
        assert_eq!(fs::read(sidecar)?, overlay.as_bytes());
        Ok(())
    }

    #[test]
    fn gif_xmp_refuses_repacked_broken_xml_even_for_a_single_copy() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("animation.gif");
        let sidecar = dir.path().join("animation.xmp");
        let staged = dir.path().join("delivery.gif");
        let xml = packet(r#"xmp:CreatorTool="fixture" xmp:Rating="1""#);
        let overlay = packet(r#"xmp:Label="overlay""#);
        fs::write(&sidecar, &overlay)?;
        let mut block = XMP_HEADER.to_vec();
        block.extend_from_slice(
            format!(r#"<?xpacket begin=""?>{xml}<?xpacket end="w"?>"#).as_bytes(),
        );
        for length in block[XMP_HEADER.len()..].iter_mut().step_by(256) {
            *length = u8::MAX;
        }
        block.extend((0..=255_u8).rev());
        block.push(0);
        let white = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x4c\x01\x00";
        for (first, repeated) in [(255, true), (31, false), (b'<', false)] {
            block[XMP_HEADER.len()] = first;
            if first == b'<' {
                // A real opening and landing zone do not prove the closing tag.
                block = application_block(&sidecar, None)?;
                let end = block.windows(3).position(|s| s == b"</x").unwrap();
                block[end + 2] = b'z';
            }
            let second = if repeated { block.as_slice() } else { &[] };
            let raw = [HEADER, &block, GCE, FRAME, second, GCE, white, b";"].concat();
            fs::write(&source, &raw)?;
            let error = crate::XmpMerger::write_gif_delivery(
                &source,
                &sidecar,
                &staged,
                &blake3::hash(&raw).to_hex(),
                &blake3::hash(overlay.as_bytes()).to_hex(),
            )
            .unwrap_err();
            assert!(matches!(
                crate::metadata::OriginalXmpError::from_io(&error),
                Some(DamagedGif)
            ));
            assert!(!staged.exists());
            assert_eq!(fs::read(&source)?, raw);
            assert_eq!(fs::read(&sidecar)?, overlay.as_bytes());
        }
        Ok(())
    }

    #[test]
    fn gif_xmp_recomputes_only_a_verified_checksum() -> anyhow::Result<()> {
        let temp = tempfile::tempdir()?;
        let source = temp.path().join("source.gif");
        let sidecar = temp.path().join("source.xmp");
        let staged = temp.path().join("staged.gif");
        let white = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x4c\x01\x00";
        let raw = [HEADER, GCE, FRAME, GCE, white, b";"].concat();
        let mut input = [raw.as_slice(), &Md5::digest(&raw)].concat();
        let overlay = packet(r#"xmp:Rating="4""#);
        fs::write(&sidecar, &overlay)?;
        let deliver = |data: &[u8]| {
            fs::write(&source, data)?;
            crate::XmpMerger::write_gif_delivery(
                &source,
                &sidecar,
                &staged,
                &blake3::hash(data).to_hex(),
                &blake3::hash(overlay.as_bytes()).to_hex(),
            )
        };
        input[raw.len()] ^= 1;
        assert!(deliver(&input).is_err());
        assert!(!staged.exists());
        input[raw.len()] ^= 1;
        if crate::ExiftoolBuilder::check_available() {
            deliver(&input)?;
            let output = fs::read(&staged)?;
            let (body, checksum) = output.split_at(output.len() - 16);
            assert_eq!(checksum, &Md5::digest(body)[..]);
            assert_eq!(
                body,
                [
                    &raw[..raw.len() - 1],
                    &application_block(&sidecar, None)?,
                    b";"
                ]
                .concat()
            );
            assert!(crate::media_meta_utils::gif_has_displayed_motion(&staged)?);
            assert_eq!(fs::read(source)?, input);
            assert_eq!(fs::read(&sidecar)?, overlay.as_bytes());
            let merged = temp.path().join("merged.gif");
            let extra = packet(r#"xmp:Label="second""#);
            fs::write(&sidecar, &extra)?;
            crate::XmpMerger::write_gif_delivery(
                &staged,
                &sidecar,
                &merged,
                &blake3::hash(&output).to_hex(),
                &blake3::hash(extra.as_bytes()).to_hex(),
            )?;
            assert_eq!(
                crate::XmpMerger::embedded_gif_sidecar(&merged)?.as_deref(),
                Some(extra.as_bytes())
            );
            let second = fs::read(merged)?;
            let (updated, suffix) = second.split_at(second.len() - 16);
            assert_ne!(body, updated);
            assert_eq!(suffix, &Md5::digest(updated)[..]);
        }
        Ok(())
    }

    #[test]
    fn gif_xmp_preserves_verified_capture_records_and_checksum_depth() -> anyhow::Result<()> {
        use crate::image::png_validation::{SCREEN, sef};
        use base64::Engine;
        let white = b",\0\0\0\0\x01\0\x01\0\0\x02\x02\x4c\x01\0";
        let raw = [HEADER, GCE, FRAME, GCE, white, b";"].concat();
        let layout =
            |data: &[u8]| crate::media_meta_utils::verified_gif_layout(io::Cursor::new(data), true);
        let mut app = b"\0\0\xa1\x0d\x11\0\0\0Captured_App_Info".to_vec();
        app.extend(
            base64::engine::general_purpose::STANDARD
                .encode(br#"{"comp":"org.example.fixture"}"#)
                .as_bytes(),
        );
        let capture = sef(&[SCREEN, &app]);
        let rects = |second: u8, width: u8| {
            let mut record = b"\0\0\xd2\x04\x13\0\0\0Original_Thumb_Rect".to_vec();
            record.extend(format!(r#"[{{"index":0,"top":0,"left":0,"width":1,"height":1}},{{"index":{second},"top":0,"left":0,"width":{width},"height":1}}]"#).as_bytes());
            sef(&[&record])
        };
        let with_tail = |tail: &[u8]| [raw.as_slice(), tail].concat();
        let mut corrupt = capture.clone();
        let end = corrupt.len();
        corrupt[end - 16] ^= 1;
        let mut wrong_tag = rects(1, 1);
        let dir = wrong_tag.len() - 20;
        wrong_tag[2] ^= 1;
        wrong_tag[dir + 2] ^= 1;
        for tail in [
            wrong_tag,
            corrupt,
            rects(0, 1),
            rects(1, 2),
            sef(&[b"\0\0\xd2\x04\x13\0\0\0Original_Thumb_Rect[[0,0,0,1,1],[1,0,0,1,1]]"]),
            sef(&[&app]),
            sef(&[SCREEN, SCREEN]),
        ] {
            assert!(layout(&with_tail(&tail)).is_err());
        }
        let mut nested = raw.clone();
        for _ in 0..3 {
            nested.extend(Md5::digest(&nested));
        }
        let mut invalid = nested.clone();
        invalid[raw.len() + 16] ^= 1;
        invalid.truncate(raw.len() + 32);
        invalid.extend(Md5::digest(&invalid));
        assert!(layout(&invalid).is_err());
        let tmp = tempfile::tempdir()?;
        let source = tmp.path().join("sample.gif");
        let sidecar = tmp.path().join("sample.xmp");
        let xml = packet(r#"xmp:Rating="3""#);
        fs::write(&sidecar, &xml)?;
        for (data, count) in [
            (with_tail(&capture), 0),
            (with_tail(&rects(1, 1)), 0),
            (nested, 3),
        ] {
            assert_eq!(layout(&data)?.checksums, count);
            if !crate::ExiftoolBuilder::check_available() {
                continue;
            }
            let staged = tmp.path().join("staged.gif");
            fs::write(&source, &data)?;
            crate::XmpMerger::write_gif_delivery(
                &source,
                &sidecar,
                &staged,
                &blake3::hash(&data).to_hex(),
                &blake3::hash(xml.as_bytes()).to_hex(),
            )?;
            let output = fs::read(&staged)?;
            assert_eq!(layout(&output)?.checksums, count);
            let mut expected = [
                &raw[..raw.len() - 1],
                &application_block(&sidecar, None)?,
                b";",
            ]
            .concat();
            if count == 0 {
                expected.extend(&data[raw.len()..]);
            }
            for _ in 0..count {
                expected.extend(Md5::digest(&expected));
            }
            assert_eq!(output, expected);
            fs::remove_file(staged)?;
        }
        Ok(())
    }

    #[test]
    fn gif_xmp_refuses_signed_changes_and_drift_before_writing() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let source = root.path().join("image");
        let xmp = root.path().join("image.xmp");
        let staged = root.path().join("delivery.gif");
        let signed = [HEADER, b"\x21\xff\x0bC2PA_GIF\x01\x00\x00\x00", FRAME, b";"].concat();
        fs::write(&source, &signed)?;
        let xml = packet(r#"xmp:Label="tag""#);
        fs::write(&xmp, &xml)?;
        let hash = blake3::hash(&signed).to_hex();
        let sidecar = blake3::hash(xml.as_bytes()).to_hex();
        assert!(
            crate::XmpMerger::write_gif_delivery(&source, &xmp, &staged, &hash, &sidecar)
                .unwrap_err()
                .to_string()
                .contains("provenance")
        );
        assert!(
            crate::XmpMerger::write_gif_delivery(&source, &xmp, &staged, &hash, "stale").is_err()
        );
        assert!(!staged.exists());
        Ok(())
    }
}
