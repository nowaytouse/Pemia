//! Merge metadata into a private GIF without rewriting its frames or timing.
use super::OriginalXmpError::DamagedGif;
use md5::{Digest, Md5};
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

const XMP_HEADER: &[u8] = b"\x21\xff\x0bXMP DataXMP";
const TERMINATOR: &[u8] = b"<?xpacket end=\"w\"?>";

pub(super) fn has_exact_packet(
    path: &Path,
    packet: &crate::pipeline::verification::FinalInputObservation,
) -> io::Result<bool> {
    // Reproduce the writer's framing, including any required packet terminator.
    let block = application_block(packet.path(), Some(packet.blake3()))?;
    matches_block(path, |actual| actual == block)
}

fn matches_block(path: &Path, check: impl FnOnce(&[u8]) -> bool) -> io::Result<bool> {
    let mut media = Vec::new();
    crate::io_utils::open_regular_nofollow(path)?.read_to_end(&mut media)?;
    let mut first = None;
    let mut exact = true;
    crate::media_meta_utils::scan_gif_headers_from_bytes(&media, |span| {
        let current = &media[span];
        exact &= *first.get_or_insert(current) == current;
    })?;
    Ok(exact && first.is_some_and(check))
}

pub(super) fn has_packet_digest(path: &Path, digest: &str) -> io::Result<bool> {
    let mut zone = Vec::with_capacity(258);
    append_landing_zone(&mut zone);
    matches_block(path, |block| {
        let Some(packet) = block
            .strip_prefix(XMP_HEADER)
            .and_then(|bytes| bytes.strip_suffix(zone.as_slice()))
        else {
            return false;
        };
        let matches = |mut bytes: &[u8]| {
            crate::numeric_cast::usize_to_u64(bytes.len()) <= super::MAX_XMP_PREVIEW_BYTES
                && blake3::hash(bytes).to_hex().as_str() == digest
                && super::xmp_preview::validate(&mut bytes, path).is_ok()
        };
        // Only the writer's exact terminator may be absent from the source digest.
        matches(packet) || packet.strip_suffix(TERMINATOR).is_some_and(matches)
    })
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
    append_landing_zone(&mut block);
    Ok(block)
}

impl crate::XmpMerger {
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
        Ok(hash.to_hex().as_str() == output.blake3())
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
        let mut spans = Vec::new();
        crate::media_meta_utils::scan_gif_headers_from_bytes(&media, |span| spans.push(span))?;
        let mut block = application_block(xmp, Some(xmp_digest))?;
        if spans.is_empty() {
            spans.push(trailer..trailer);
        }
        let original = &media[spans[0].clone()];
        if spans
            .iter()
            .skip(1)
            .any(|span| &media[span.clone()] != original)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                crate::UnifiedError::analysis_error(
                    "conflicting embedded GIF XMP packets; originals retained",
                ),
            ));
        }
        // Repacked GIF sub-block lengths can overwrite XML anywhere in a packet.
        if !original.is_empty() {
            let landing_zone = &block[block.len() - 258..];
            let mut packet = original
                .strip_prefix(XMP_HEADER)
                .and_then(|payload| payload.strip_suffix(landing_zone))
                .ok_or_else(|| io::Error::other(DamagedGif))?;
            if packet.len() as u64 > super::MAX_XMP_PREVIEW_BYTES {
                return Err(io::Error::other("GIF XMP exceeds the XML size limit"));
            }
            super::xmp_preview::validate(&mut packet, source)
                .map_err(|_| io::Error::other(DamagedGif))?;
        }
        let changes = original != block;
        if changes
            && crate::image_formats::gif::has_c2pa_application_extension(&media)
                .map_err(io::Error::other)?
        {
            return Err(io::Error::other(
                "GIF has signed provenance; original and XMP retained",
            ));
        }
        if changes && !original.is_empty() {
            let merged =
                Self::combined_xmp_packet(xmp, source, xmp_digest).map_err(io::Error::other)?;
            block = application_block(&merged, None)?;
        }

        if changes
            && (block.len() as u64).saturating_mul(spans.len() as u64)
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
            let mut write = |part: &[u8]| -> io::Result<()> {
                output.write_all(part)?;
                expected.update(part);
                if let Some(md5) = &mut checksum {
                    md5.update(part);
                }
                Ok(())
            };
            write(if changes { b"GIF89a" } else { &media[..6] })?;
            let mut cursor = 6;
            for span in spans {
                write(&media[cursor..span.start])?;
                write(&block)?;
                cursor = span.end;
            }
            write(&media[cursor..])?;
            if let Some(md5) = checksum {
                for suffix in crate::media_meta_utils::gif_checksums(md5, layout.checksums) {
                    output.write_all(&suffix)?;
                    expected.update(&suffix);
                }
            }
        }
        let actual = blake3::Hasher::new()
            .update_reader(File::open(staged)?)?
            .finalize();
        if actual != expected.finalize() || !crate::media_meta_utils::is_verified_gif(staged)? {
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
        // The merged fields are present, but the submitted XML cannot be recovered.
        let input = FinalInputObservation::capture(&sidecar)?;
        assert!(!has_exact_packet(&merged, &input)?);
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
        assert!(!crate::checkpoint::verify_cleanup_xmp(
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
        assert_eq!(
            [&merged_bytes[..xmp.start], &merged_bytes[xmp.end..]].concat(),
            raw
        );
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
        assert_eq!(data, gif(merged, merged));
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
