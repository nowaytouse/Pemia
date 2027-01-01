use std::borrow::Cow;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

/// Compare a requested name with the entry resolved by the caller's output policy.
///
/// Resolve only parents so a linked final component cannot stand in for another entry.
/// The caller must still use the resolved path for I/O.
#[must_use]
pub fn same_output_location(requested: &Path, resolved: &Path) -> bool {
    if requested == resolved {
        return true;
    }
    let Some(name) = resolved.file_name() else {
        return false;
    };
    if requested.file_name() != Some(name) {
        return false;
    }
    let Some((requested_parent, resolved_parent)) = requested.parent().zip(resolved.parent())
    else {
        return false;
    };
    matches!(
        (requested_parent.canonicalize(), resolved_parent.canonicalize()),
        (Ok(requested_parent), Ok(resolved_parent)) if requested_parent == resolved_parent
    )
}

/// A command may take arbitrary native paths. Text manifests cannot:
/// never use a display string as a substitute for a file's identity.
pub(crate) fn text_path(path: &Path) -> std::io::Result<&str> {
    path.to_str().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "Path is not valid UTF-8. Rename the file or directory before retrying.",
        )
    })
}

fn prefixed(prefix: &str, name: &OsStr) -> OsString {
    let mut arg = OsString::with_capacity(prefix.len() + name.len());
    arg.push(prefix);
    arg.push(name);
    arg
}

/// Protect relative arguments without ever round-tripping through display text.
#[must_use]
pub fn safe_path_arg(path: &Path) -> Cow<'_, OsStr> {
    let name = path.as_os_str();
    let bytes = name.as_encoded_bytes();
    let meta = b";&|$\x60(){}[]*?<>\\\n\r'\"";
    if !path.has_root()
        && !bytes.starts_with(b"./")
        && ((bytes.starts_with(b"-") && bytes != b"-")
            || bytes.starts_with(b"@")
            || bytes.ends_with(b" ")
            || bytes.iter().any(|byte| meta.contains(byte)))
    {
        Cow::Owned(prefixed("./", name))
    } else {
        Cow::Borrowed(name)
    }
}

fn escape_percent<'a>(arg: Cow<'a, OsStr>, replacement: &str) -> Cow<'a, OsStr> {
    let bytes = arg.as_encoded_bytes();
    if !bytes.contains(&b'%') {
        return arg;
    }
    // Splitting only at ASCII '%' leaves complete native encoding units.
    let mut out = OsString::with_capacity(bytes.len());
    for (index, piece) in bytes.split(|&b| b == b'%').enumerate() {
        if index != 0 {
            out.push(replacement);
        }
        // SAFETY: pieces are borrowed directly from the same OsStr and
        // bounded by its ends or a single ASCII byte on this platform.
        out.push(unsafe { OsStr::from_encoded_bytes_unchecked(piece) });
    }
    Cow::Owned(out)
}

/// `ExifTool` expands filename tokens only for arguments such as -tagsFromFile.
/// A zero-width filename token after a literal '%' prevents another expansion.
#[must_use]
pub(crate) fn exiftool_source_path(path: &Path) -> Cow<'_, OsStr> {
    escape_percent(safe_path_arg(path), "%%0f")
}

#[must_use]
pub fn property_safe_path(path: &Path) -> Cow<'_, OsStr> {
    escape_percent(safe_path_arg(path), "%%")
}

/// Relativize before escaping to avoid `ImageMagick`'s path truncation bug.
#[must_use]
pub fn magick_safe_path(path: &Path) -> Cow<'_, OsStr> {
    let relative = crate::media_conversion_gate::path_magick_relativized(path);
    let name = escape_percent(Cow::Borrowed(relative.as_os_str()), "%%");
    let bytes = name.as_encoded_bytes();
    if bytes.starts_with(b"/") {
        Cow::Owned(prefixed("file://", &name))
    } else if bytes.starts_with(b"file:")
        || bytes.starts_with(b"mp4:")
        || bytes.starts_with(b"gif:")
        || bytes.starts_with(b"./")
        || relative.has_root()
    {
        name
    } else {
        Cow::Owned(prefixed("./", &name))
    }
}

/// `ExifTool`'s ordinary file arguments do not expand filename tokens.
#[must_use]
pub fn exiftool_path_arg(path: &Path) -> Cow<'_, OsStr> {
    let name = path.as_os_str();
    if !path.has_root() && !name.as_encoded_bytes().starts_with(b"./") {
        Cow::Owned(prefixed("./", name))
    } else {
        Cow::Borrowed(name)
    }
}

/// Compare the exact request argument to the returned `ExifTool` name.
pub(crate) fn matches_exiftool_report(requested: &Path, reported: &str) -> bool {
    // ExifTool renders backslashes as forward slashes even in verbatim
    // Windows paths. Keep case, the verbatim prefix and every component.
    #[cfg(windows)]
    {
        requested
            .to_str()
            .is_some_and(|expected| expected == reported || expected.replace('\\', "/") == reported)
    }
    #[cfg(not(windows))]
    {
        requested.to_str().is_some() && requested == Path::new(reported)
    }
}

/// Returns a unique temporary path for search iterations, fully isolated from
/// user folders.
///
/// Publication may still stage beside the final output for an atomic rename.
///
/// # Errors
/// Returns an error if the temporary file cannot be created.
pub fn isolated_temp_path_for_search(output_path: &Path) -> anyhow::Result<PathBuf> {
    let tmp_dir = crate::media_conversion_gate::delivery_scratch_temp_dir_or_system_temp(
        "path_safety isolated_temp_path_for_search",
    );
    let stem = crate::media_conversion_gate::path_search_temp_stem_or_output(output_path);
    let ext = crate::media_conversion_gate::path_search_temp_ext_or_tmp(output_path);

    let random_id = crate::conversion::next_temp_output_suffix();

    Ok(tmp_dir.join(format!("{stem}.search.{random_id}.{ext}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[cfg(unix)]
    #[test]
    fn native_bytes_survive_escaping_and_option_defense() {
        use std::os::unix::ffi::OsStrExt;
        let path = Path::new(OsStr::from_bytes(b"-a\xff%f%\xfe"));
        assert_eq!(safe_path_arg(path).as_bytes(), b"./-a\xff%f%\xfe");
        assert_eq!(property_safe_path(path).as_bytes(), b"./-a\xff%%f%%\xfe");
        assert_eq!(
            exiftool_source_path(path).as_bytes(),
            b"./-a\xff%%0ff%%0f\xfe"
        );
        assert_eq!(exiftool_path_arg(path).as_bytes(), b"./-a\xff%f%\xfe");
        assert_eq!(magick_safe_path(path).as_bytes(), b"./-a\xff%%f%%\xfe");
        assert!(text_path(path).is_err());
        assert_eq!(text_path(Path::new("�.png")).unwrap(), "�.png");
    }

    #[test]
    fn test_safe_path_arg() {
        assert_eq!(
            safe_path_arg(Path::new("normal.mp4")),
            OsStr::new("normal.mp4")
        );
        assert_eq!(
            safe_path_arg(Path::new("/abs/path.mp4")),
            OsStr::new("/abs/path.mp4")
        );
        assert_eq!(
            safe_path_arg(Path::new("-dash.mp4")),
            OsStr::new("./-dash.mp4")
        );
        assert_eq!(
            safe_path_arg(Path::new("-dir/file.mp4")),
            OsStr::new("./-dir/file.mp4")
        );
    }

    #[test]
    fn test_safe_path_arg_prefixes() {
        // Test '-' prefix
        assert_eq!(
            safe_path_arg(Path::new("-test.jpg")),
            OsStr::new("./-test.jpg")
        );
        // Test '@' prefix
        assert_eq!(
            safe_path_arg(Path::new("@test.jpg")),
            OsStr::new("./@test.jpg")
        );
        // Test normal path
        assert_eq!(
            safe_path_arg(Path::new("normal.jpg")),
            OsStr::new("normal.jpg")
        );
    }

    #[test]
    fn test_property_safe_path_doubling() {
        // Test single %
        assert_eq!(
            property_safe_path(Path::new("test%1.jpg")),
            OsStr::new("test%%1.jpg")
        );
        // Test URL encoded %3A
        assert_eq!(
            property_safe_path(Path::new("http%3A.jpg")),
            OsStr::new("http%%3A.jpg")
        );
    }

    #[test]
    fn test_magick_safe_path() {
        // Test relative
        assert_eq!(
            magick_safe_path(Path::new("img.jpg")),
            OsStr::new("./img.jpg")
        );
        // Test with %
        assert_eq!(
            magick_safe_path(Path::new("img%1.jpg")),
            OsStr::new("./img%%1.jpg")
        );
        // Test absolute
        assert_eq!(
            magick_safe_path(Path::new("/abs/img.jpg")),
            OsStr::new("file:///abs/img.jpg")
        );
        // Test already prepended (idempotency)
        assert_eq!(
            magick_safe_path(Path::new("file:./img.jpg")),
            OsStr::new("file:./img.jpg")
        );
    }

    #[test]
    fn test_exiftool_path_arg() {
        assert_eq!(
            exiftool_path_arg(Path::new("normal.png")),
            OsStr::new("./normal.png")
        );
        // ExifTool path arg for main file SHOULD NOT have doubling (now)
        assert_eq!(
            exiftool_path_arg(Path::new("file%2f.png")),
            OsStr::new("./file%2f.png")
        );
        // But it should have prefixing
        assert_eq!(
            exiftool_path_arg(Path::new("-dash%f.png")),
            OsStr::new("./-dash%f.png")
        );
    }

    #[test]
    fn test_isolated_temp_path_for_search() {
        let output_path = Path::new("my_image.png");
        let temp_path = isolated_temp_path_for_search(output_path).unwrap();
        let temp_parent = temp_path
            .parent()
            .expect("isolated search temp path should have parent");

        let file_name = temp_path.file_name().unwrap().to_str().unwrap();
        assert!(file_name.starts_with("my_image.search."));
        assert!(
            temp_path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
        );

        // Ensure it ends up in an isolated absolute temp parent, not the current dir.
        // Do not call the scratch-dir resolver a second time here: other tests may
        // mutate MFB_HOME_ROOT in parallel, so a second global-env read can produce
        // a different valid scratch root under llvm-cov.
        assert!(temp_parent.is_absolute());
        assert_ne!(temp_parent, Path::new("."));
    }
}
