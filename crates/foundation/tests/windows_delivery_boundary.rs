#![cfg(windows)]

// These public entry points may discard a disposable candidate before
// metadata propagation, e.g. when a previous delivery already exists.
use foundation::conversion::{
    commit_temp_to_output_preserving_exact_payload as exact,
    commit_temp_to_output_with_metadata as regular,
};
use std::fs;
use std::io;
use std::os::windows::fs::symlink_dir;
use std::path::{Path, PathBuf};

fn stream(base: &Path, key: &str) -> PathBuf {
    let mut path = base.as_os_str().to_owned();
    path.push(format!(":{key}:$DATA"));
    path.into()
}

fn fixture() -> io::Result<(tempfile::TempDir, PathBuf, PathBuf)> {
    let root = tempfile::tempdir()?;
    let source = root.path().join("source.jpg");
    let output = root.path().join("previous.jpg");
    fs::write(&source, b"original\x00\xff")?;
    fs::write(stream(&source, "clip"), [0, 1, 255, 0])?;
    fs::write(stream(&source, "空 白"), [])?;
    fs::write(&output, b"previous")?;
    fs::write(stream(&output, "earlier"), b"untouched")?;
    Ok((root, source, output))
}

fn unchanged(source: &Path, output: &Path) -> io::Result<()> {
    assert_eq!(fs::read(source)?, b"original\x00\xff");
    assert_eq!(fs::read(stream(source, "clip"))?, [0, 1, 255, 0]);
    assert_eq!(fs::read(stream(source, "空 白"))?, b"");
    assert_eq!(fs::read(output)?, b"previous");
    assert_eq!(fs::read(stream(output, "earlier"))?, b"untouched");
    Ok(())
}

#[test]
fn cleanup_must_not_consume_the_metadata_source() -> io::Result<()> {
    let (_root, source, output) = fixture()?;
    for commit in [exact, regular] {
        let result = commit(&source, &output, false, Some(&source));
        assert!(source.try_exists()?, "removed the original: {result:?}");
        unchanged(&source, &output)?;
        assert!(result.is_err());
    }
    Ok(())
}

#[test]
fn cleanup_must_not_consume_a_named_stream() -> io::Result<()> {
    let (_root, source, output) = fixture()?;
    let tag = stream(&source, "clip");
    for commit in [exact, regular] {
        let result = commit(&tag, &output, false, Some(&source));
        assert!(tag.try_exists()?, "removed a source stream: {result:?}");
        unchanged(&source, &output)?;
        assert!(result.is_err());
    }
    Ok(())
}

#[test]
fn cleanup_must_not_consume_an_alias_of_an_existing_output() -> io::Result<()> {
    let (root, source, output) = fixture()?;
    let alias = root.path().join("PREVIOUS.JPG");
    if !alias.try_exists()? {
        // The directory is case-sensitive.
        return Ok(());
    }
    for commit in [exact, regular] {
        let result = commit(&alias, &output, false, Some(&source));
        assert!(output.try_exists()?, "removed previous output: {result:?}");
        unchanged(&source, &output)?;
        assert!(result.is_err());
    }
    Ok(())
}

#[test]
fn cleanup_must_not_follow_a_linked_temporary_parent() -> io::Result<()> {
    let (root, source, output) = fixture()?;
    let owner = tempfile::tempdir()?;
    let link = owner.path().join("alias");
    if let Err(e) = symlink_dir(root.path(), &link) {
        if e.raw_os_error() == Some(1314) {
            eprintln!("symlink creation denied by Windows");
            return Ok(());
        }
        return Err(e);
    }
    for commit in [exact, regular] {
        let result = commit(&link.join("source.jpg"), &output, false, Some(&source));
        assert!(
            source.try_exists()?,
            "removed a file through a link: {result:?}"
        );
        unchanged(&source, &output)?;
        assert!(result.is_err());
    }
    Ok(())
}

#[test]
fn valid_disposable_input_and_in_place_output_still_work() -> io::Result<()> {
    let (root, source, output) = fixture()?;
    let temp = root.path().join("candidate.jpg");
    for commit in [exact, regular] {
        fs::write(&temp, b"owned candidate")?;
        assert!(!commit(&temp, &output, false, Some(&source))?);
        assert!(!temp.try_exists()?);
        unchanged(&source, &output)?;
    }
    assert!(exact(&output, &output, false, None)?);
    unchanged(&source, &output)
}
