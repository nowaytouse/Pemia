//! Preserve movie-level ISO copyright notices without merging equal languages.
use crate::format_detect::{FormatKind, movie_brand};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use tempfile::NamedTempFile;

#[derive(Default)]
#[expect(
    clippy::redundant_pub_crate,
    reason = "The crate-only re-export requires explicit visibility under unreachable_pub."
)]
pub(crate) struct MovieCopyright {
    pub(crate) schema: Option<NamedTempFile>,
    pub(crate) args: Vec<String>,
    inputs: Vec<NamedTempFile>,
}

impl MovieCopyright {
    pub(crate) fn prepare(src: &Path) -> io::Result<Self> {
        let mut copy = Self::default();
        let notices = read_notices(src)?;
        if notices.is_empty() {
            return Ok(copy);
        }

        // ExifTool collapses multiple writes to one tag/language. Give each binary
        // payload its own tag ID. The QuickTime writer strips the language suffix
        // from the ID and leaves the original full-box and language bytes intact.
        let mut schema = NamedTempFile::new()?;
        schema.write_all(
            br#"%Image::ExifTool::UserDefined = (
    'Image::ExifTool::QuickTime::UserData' => {
        map { sprintf('cprt-%04d', $_) => {
            Name => "PemiaCopyright$_", Writable => 'undef', Binary => 1, LangCode => 'und'
        } } 0..63
    }
);
1;
"#,
        )?;
        copy.schema = Some(schema);
        copy.args.push("--UserData:ID-cprt:Copyright*".into());
        copy.args.push("-UserData:ID-cprt:Copyright=".into());
        for (i, notice) in notices.iter().enumerate() {
            let mut file = NamedTempFile::new()?;
            file.write_all(notice)?;
            let path = file.path().to_str().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "non-UTF8 copyright staging path",
                )
            })?;
            copy.args
                .push(format!("-UserData:PemiaCopyright{i}<={path}"));
            copy.inputs.push(file);
        }
        Ok(copy)
    }

    // Remove FFmpeg's synthetic ©cpy before -tagsFromFile restores any real ©cpy.
    pub(crate) fn clear_mirror(&self) -> Option<&'static str> {
        (!self.inputs.is_empty()).then_some("-UserData:ID-a9cpy:Copyright=")
    }
}

pub(super) fn preserved(src: &Path, dst: &Path) -> io::Result<bool> {
    let expected = read_notices(src)?;
    Ok(expected.is_empty() || expected == read_notices(dst)?)
}

fn read_notices(path: &Path) -> io::Result<Vec<Vec<u8>>> {
    let mut file = crate::io_utils::open_regular_nofollow(path)?;
    let mut notices = Vec::new();
    if matches!(
        movie_brand(&mut file)?,
        Some(FormatKind::Mov | FormatKind::Mp4)
    ) {
        let len = file.metadata()?.len();
        collect(
            &mut file,
            0..len,
            &[*b"moov", *b"udta", *b"cprt"],
            &mut 32_768,
            &mut notices,
        )?;
    }
    Ok(notices)
}

// Seek past media and sample tables. Only descend through moov/udta, never
// promote a track or ItemList copyright to a movie copyright.
fn collect(
    file: &mut std::fs::File,
    span: std::ops::Range<u64>,
    path: &[[u8; 4]],
    budget: &mut u32,
    notices: &mut Vec<Vec<u8>>,
) -> io::Result<()> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid or oversized movie copyright structure",
        )
    };
    let mut pos = span.start;
    while pos < span.end {
        *budget = budget.checked_sub(1).ok_or_else(invalid)?;
        file.seek(SeekFrom::Start(pos))?;
        let remaining = span.end - pos;
        let mut word = [0; 4];
        if remaining == 4 && path.len() == 1 {
            file.read_exact(&mut word)?;
            if word == [0; 4] {
                break;
            }
        }
        if remaining < 8 {
            return Err(invalid());
        }
        file.read_exact(&mut word)?;
        let mut kind = [0; 4];
        file.read_exact(&mut kind)?;
        let (size, header) = match u32::from_be_bytes(word) {
            0 => (remaining, 8),
            1 if remaining >= 16 => {
                let mut wide = [0; 8];
                file.read_exact(&mut wide)?;
                (u64::from_be_bytes(wide), 16)
            }
            n => (u64::from(n), 8),
        };
        if size < header || size > remaining {
            return Err(invalid());
        }
        let body = pos + header;
        pos += size;
        if kind != path[0] {
            continue;
        }
        if path.len() > 1 {
            collect(file, body..pos, &path[1..], budget, notices)?;
        } else {
            let len = usize::try_from(pos - body).map_err(|_| invalid())?;
            if !(6..=65_536).contains(&len) || notices.len() == 64 {
                return Err(invalid());
            }
            let mut notice = vec![0; len];
            file.read_exact(&mut notice)?;
            notices.push(notice);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::{
        MetadataOutputPolicy, preserve_internal, verify_output_embedded_metadata,
    };
    use std::fs;

    fn atom(kind: [u8; 4], data: &[u8]) -> Vec<u8> {
        let mut bytes = u32::try_from(data.len() + 8)
            .unwrap()
            .to_be_bytes()
            .to_vec();
        bytes.extend_from_slice(&kind);
        bytes.extend_from_slice(data);
        bytes
    }

    fn movie(brand: [u8; 4], tags: &[u8]) -> Vec<u8> {
        let mut header = [0; 100];
        header[12..16].copy_from_slice(&1000u32.to_be_bytes());
        let moov = [atom(*b"mvhd", &header), atom(*b"udta", tags)].concat();
        [
            atom(*b"ftyp", &[brand.as_slice(), &[0; 4], &brand].concat()),
            atom(*b"mdat", b"opaque"),
            atom(*b"moov", &moov),
        ]
        .concat()
    }

    #[test]
    fn movie_copyright_preserves_distinct_and_equal_notices_with_language() -> io::Result<()> {
        if !crate::test_ci_contract::exiftool_available_or_ci_panic() {
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("source.mp4");
        let dst = dir.path().join("staged.mov");
        let first = b"\0\0\0\0\x55\xc4alpha\0";
        let second = b"\0\0\0\0\x55\xc4bravo\0";
        let original = [
            atom(*b"cprt", first),
            atom(*b"cprt", second),
            atom(*b"cprt", second),
        ]
        .concat();
        fs::write(&src, movie(*b"isom", &original))?;
        fs::write(
            &dst,
            movie(*b"qt  ", &atom(*b"\xa9cpy", b"\0\x05\0\0bravo")),
        )?;
        let audit =
            || verify_output_embedded_metadata(&src, &dst, MetadataOutputPolicy::PreserveSource);
        assert!(
            audit()
                .unwrap_err()
                .to_string()
                .contains("Copyright missing from output")
        );
        preserve_internal(&src, &dst)?;
        assert_eq!(read_notices(&dst)?, [*first, *second, *second]);
        verify_output_embedded_metadata(&src, &dst, MetadataOutputPolicy::Preserve)?;
        // ExifTool reports both eng and und as Copyright without a language suffix.
        let mut changed = original.clone();
        changed[12..14].copy_from_slice(&[0x15, 0xc7]);
        fs::write(&dst, movie(*b"qt  ", &changed))?;
        assert!(
            audit()
                .unwrap_err()
                .to_string()
                .contains("copyright atoms or languages differ")
        );
        let fewer = &original[..original.len() - atom(*b"cprt", second).len()];
        fs::write(&dst, movie(*b"qt  ", fewer))?;
        assert!(
            audit()
                .unwrap_err()
                .to_string()
                .contains("Copyright missing from output")
        );
        assert_eq!(fs::read(src)?, movie(*b"isom", &original));
        Ok(())
    }

    #[test]
    fn movie_copyright_ignores_nested_and_rejects_truncated_atoms() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("source.mp4");
        let mut notice = atom(*b"cprt", b"\0\0\0\0\x55\xc4alpha\0");
        fs::write(&src, movie(*b"isom", &atom(*b"meta", &notice)))?;
        assert_eq!(read_notices(&src)?, Vec::<Vec<u8>>::new());
        notice.pop();
        fs::write(&src, movie(*b"isom", &notice))?;
        assert!(read_notices(&src).is_err());
        Ok(())
    }
}
