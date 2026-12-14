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

        let mut movie = crate::io_utils::open_regular_nofollow(source)?;
        let original_len = movie.metadata()?.len();
        let mut output = File::create_new(staged)?;
        if io::copy(&mut movie, &mut output)? != original_len {
            return Err(io::Error::other("MOV changed while staging"));
        }
        output.write_all(&atom)?;
        drop(output);

        // Bind the later, post-sync whole-file check to the exact original plus this atom.
        let delivery = crate::io_utils::open_regular_nofollow(staged)?;
        let mut expected = blake3::Hasher::new();
        expected.update_reader(delivery.take(original_len))?;
        if expected.finalize().to_hex().as_str() != source_digest {
            return Err(io::Error::other("MOV source changed during staging"));
        }
        expected.update(&atom);
        super::output_audit::verify_new_mov_packet(source, staged)?;
        super::verify_output_embedded_metadata_with_explicit_xmp(source, xmp, staged)?;
        Ok(expected.finalize())
    }
}
