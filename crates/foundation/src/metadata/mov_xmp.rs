//! Add one Adobe XMP UUID atom without remuxing the `QuickTime` movie.
//! The complete original, including every track, remains an exact prefix.
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

const XMP_UUID: [u8; 16] = 0xbe7a_cfcb_97a9_42e8_9c71_9994_91e3_afac_u128.to_be_bytes();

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
