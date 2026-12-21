//! Add one Adobe XMP UUID atom without remuxing the `QuickTime` movie.
//! The complete original, including every track, remains an exact prefix.
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

const XMP_UUID: [u8; 16] = 0xbe7a_cfcb_97a9_42e8_9c71_9994_91e3_afac_u128.to_be_bytes();

pub(super) fn has_exact_packet(
    path: &Path,
    digest: &str,
    expected_length: Option<u64>,
) -> io::Result<bool> {
    use io::{Seek, SeekFrom};
    // A matching suffix inside mdat or an open-ended box is not an XMP atom.
    let mut payload = None;
    let ambiguous =
        crate::xmp_merger::isobmff_has_top_level_marker(path, |kind, id, open, span| {
            open || kind == *b"XMP_" || (id == Some(XMP_UUID) && payload.replace(span).is_some())
        })
        .map_err(io::Error::other)?;
    let Some(span) = payload else {
        return Ok(false);
    };
    let len = span.end - span.start;
    if ambiguous || len == 0 || expected_length.is_some_and(|expected| expected != len) {
        return Ok(false);
    }
    let mut file = crate::io_utils::open_regular_nofollow(path)?;
    file.seek(SeekFrom::Start(span.start))?;
    let mut hash = blake3::Hasher::new();
    hash.update_reader(file.take(len))?;
    Ok(hash.count() == len && hash.finalize().to_hex().as_str() == digest)
}

impl crate::XmpMerger {
    pub(crate) fn write_mov_delivery(
        source: &Path,
        xmp: &Path,
        staged: &Path,
        source_digest: &str,
        xmp_digest: &str,
    ) -> io::Result<blake3::Hash> {
        let atom = Self::mov_xmp_atom(source, xmp, xmp_digest)?;
        let mut movie = crate::io_utils::open_regular_nofollow(source)?;
        let original_len = movie.metadata()?.len();
        let mut output = File::create_new(staged)?;
        if io::copy(&mut movie, &mut output)? != original_len {
            return Err(io::Error::other("MOV changed while staging"));
        }
        output.write_all(&atom)?;
        drop(output);

        let delivery = crate::io_utils::open_regular_nofollow(staged)?;
        let digest = Self::mov_delivery_digest(delivery.take(original_len), source_digest, &atom)?;
        super::output_audit::verify_new_mov_packet(source, staged)?;
        super::verify_output_embedded_metadata_with_explicit_xmp(source, xmp, staged)?;
        Ok(digest)
    }

    pub(crate) fn original_mov_xmp_digest(
        source: &Path,
        xmp: &Path,
        source_digest: &str,
        xmp_digest: &str,
    ) -> io::Result<blake3::Hash> {
        let atom = Self::mov_xmp_atom(source, xmp, xmp_digest)?;
        let movie = crate::io_utils::open_regular_nofollow(source)?;
        Self::mov_delivery_digest(movie, source_digest, &atom)
    }

    pub(crate) fn mov_xmp_atom(source: &Path, xmp: &Path, xmp_digest: &str) -> io::Result<Vec<u8>> {
        crate::xmp_merger::check_mov_xmp_append(source).map_err(io::Error::other)?;
        if let Some(reason) =
            crate::image::special_media::sidecar_reason(xmp).map_err(io::Error::other)?
        {
            return Err(io::Error::other(reason));
        }
        let mut sidecar = crate::io_utils::open_regular_nofollow(xmp)?;
        let length = super::validate_xmp_preview_document(&mut sidecar, xmp)?;
        let size = u32::try_from(24 + length).map_err(io::Error::other)?;
        let mut atom = size.to_be_bytes().to_vec();
        atom.extend_from_slice(b"uuid");
        atom.extend_from_slice(&XMP_UUID);
        sidecar.take(length).read_to_end(&mut atom)?;
        if blake3::hash(&atom[24..]).to_hex().as_str() != xmp_digest {
            return Err(io::Error::other("MOV sidecar changed since admission"));
        }
        Ok(atom)
    }

    fn mov_delivery_digest(
        movie: impl Read,
        source_digest: &str,
        atom: &[u8],
    ) -> io::Result<blake3::Hash> {
        let mut expected = blake3::Hasher::new();
        expected.update_reader(movie)?;
        if expected.finalize().to_hex().as_str() != source_digest {
            return Err(io::Error::other("MOV source changed since admission"));
        }
        expected.update(atom);
        Ok(expected.finalize())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn archive_xmp_requires_both_movie_and_packet_digests() -> io::Result<()> {
        use super::super::archive_xmp_matches;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("fixture.mov");
        let xml = b"<xmp/>";
        let bytes = [
            b"\0\0\0\x10ftypqt  \0\0\0\0\0\0\0\x1euuid".as_slice(),
            &XMP_UUID,
            xml,
        ]
        .concat();
        fs::write(&path, &bytes)?;
        let media = blake3::hash(&bytes).to_hex();
        let packet = blake3::hash(xml).to_hex();
        assert!(archive_xmp_matches(&path, &media, &packet)?);
        assert!(!archive_xmp_matches(&path, &packet, &packet)?);
        assert!(!archive_xmp_matches(&path, &media, &media)?);
        Ok(())
    }

    #[test]
    fn mov_xmp_cleanup_requires_one_complete_top_level_packet() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let xmp = dir.path().join("fixture.xmp");
        let movie = dir.path().join("fixture.mp4");
        let xml = b"<xmp>\r\n</xmp>";
        fs::write(&xmp, xml)?;
        let packet = crate::pipeline::verification::FinalInputObservation::capture(&xmp)?;
        let matches = || has_exact_packet(&movie, packet.blake3(), Some(packet.metadata().len()));
        let mut atom = u32::try_from(xml.len() + 24)
            .unwrap()
            .to_be_bytes()
            .to_vec();
        atom.extend_from_slice(b"uuid");
        atom.extend_from_slice(&XMP_UUID);
        atom.extend_from_slice(xml);
        let closed = b"\0\0\0\x08mdat";
        fs::write(&movie, [closed.as_slice(), &atom].concat())?;
        assert!(matches()?);
        fs::write(&movie, [b"\0\0\0\0mdat".as_slice(), &atom].concat())?;
        assert!(!matches()?);
        fs::write(&movie, [&atom[..], &atom].concat())?;
        assert!(!matches()?);
        atom[24 + 5] = b' ';
        fs::write(&movie, &atom)?;
        assert!(!matches()?);
        fs::write(&movie, &atom[..atom.len() - 1])?;
        assert!(matches().is_err());
        Ok(())
    }
}
