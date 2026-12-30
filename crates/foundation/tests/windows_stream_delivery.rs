#![cfg(windows)]

// Public conversion delivery entry points, with deliberately different payloads.
use foundation::metadata::{
    MetadataLayerOutcome, preserve_filesystem_for_delivery, preserve_for_delivery, preserve_pro,
    verify_exact_metadata_copy,
};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

fn stream(base: &Path, key: &str) -> PathBuf {
    let mut name = base.as_os_str().to_owned();
    name.push(format!(":{key}:$DATA"));
    name.into()
}

#[test]
fn delivery_preserves_streams_and_verifies_their_bytes() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("源 '[2026]'.png");
    let dst = dir.path().join("交付.jxl");
    fs::write(&src, b"input\xff\0")?;
    fs::write(&dst, b"converted\x01")?;
    let fixture: &[(&str, &[u8])] = &[
        ("TextTag", b"rating=4"),
        ("BinaryTag", &[0, 1, 2, 255, 254, 9, 10, 0, 128, 17, 127, 0]),
        (" 空的 🚲 ", b""),
    ];
    for &(name, bytes) in fixture {
        fs::write(stream(&src, name), bytes)?;
    }
    let report = preserve_filesystem_for_delivery(&src, &dst)?;
    assert_eq!(report.xattr, MetadataLayerOutcome::Applied);
    assert_eq!(fs::read(&src)?, b"input\xff\0");
    assert_eq!(fs::read(&dst)?, b"converted\x01");
    for &(name, bytes) in fixture {
        assert_eq!(fs::read(stream(&src, name))?, bytes);
        assert_eq!(fs::read(stream(&dst, name))?, bytes);
    }
    assert!(verify_exact_metadata_copy(&src, &dst)?.passed);
    let mtime = fs::metadata(&dst)?.modified()?;
    fs::write(stream(&dst, "TextTag"), b"rating=9")?;
    fs::File::options()
        .write(true)
        .open(&dst)?
        .set_modified(mtime)?;
    assert!(matches!(verify_exact_metadata_copy(&src, &dst), Err(e)
        if e.kind() == io::ErrorKind::InvalidData && e.to_string().contains("TextTag")));
    Ok(())
}

#[test]
fn conflicting_stream_blocks_delivery_before_any_other_tool_can_write() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("source.png");
    let dst = dir.path().join("target.png");
    fs::write(&src, b"original")?;
    fs::write(&dst, b"output")?;
    fs::write(stream(&src, "extra"), b"new")?;
    fs::write(stream(&src, "label"), b"red")?;
    fs::write(stream(&dst, "label"), b"old")?;
    for result in [
        preserve_filesystem_for_delivery(&src, &dst).map(drop),
        preserve_for_delivery(&src, &dst).map(drop),
        preserve_pro(&src, &dst),
    ] {
        assert!(matches!(result, Err(e) if e.kind() == io::ErrorKind::AlreadyExists));
    }
    assert_eq!(fs::read(&src)?, b"original");
    assert_eq!(fs::read(&dst)?, b"output");
    assert_eq!(fs::read(stream(&src, "label"))?, b"red");
    assert_eq!(fs::read(stream(&dst, "label"))?, b"old");
    assert!(!stream(&dst, "extra").try_exists()?);
    Ok(())
}

#[test]
fn exact_delivery_publishes_only_the_candidate_with_verified_streams() -> io::Result<()> {
    use foundation::conversion::commit_temp_to_output_preserving_exact_payload as commit;

    let dir = tempfile::tempdir()?;
    let src = dir.path().join("reference.jpg");
    let payload = dir.path().join("payload.jpg");
    let output = dir.path().join("published.jpg");
    fs::write(&src, b"unchanged original")?;
    fs::write(stream(&src, "BinaryTag"), b"\0\xff\r\n")?;
    fs::write(stream(&src, "empty"), [])?;
    fs::write(&payload, b"new encoded bytes")?;
    assert!(commit(&payload, &output, false, Some(&src))?);
    assert_eq!(fs::read(&src)?, b"unchanged original");
    assert_eq!(fs::read(&output)?, b"new encoded bytes");
    for path in [&src, &output] {
        assert_eq!(fs::read(stream(path, "BinaryTag"))?, b"\0\xff\r\n");
        assert_eq!(fs::read(stream(path, "empty"))?, b"");
    }
    assert!(verify_exact_metadata_copy(&src, &output)?.passed);
    Ok(())
}

#[test]
fn failed_exact_delivery_keeps_the_original_and_previous_output() -> io::Result<()> {
    use foundation::conversion::commit_temp_to_output_preserving_exact_payload as commit;

    let dir = tempfile::tempdir()?;
    let src = dir.path().join("reference.jpg");
    let payload = dir.path().join("payload.jpg");
    let output = dir.path().join("published.jpg");
    fs::write(&src, b"original")?;
    fs::write(stream(&src, "BinaryTag"), b"\0\xff")?;
    fs::write(&output, b"prior output")?;
    fs::write(stream(&output, "older"), b"preserve")?;
    fs::write(&payload, b"candidate")?;
    fs::write(stream(&payload, "BinaryTag"), b"\xff\0")?;
    assert!(matches!(commit(&payload, &output, true, Some(&src)), Err(e)
        if e.kind() == io::ErrorKind::AlreadyExists));
    assert_eq!(fs::read(&src)?, b"original");
    assert_eq!(fs::read(stream(&src, "BinaryTag"))?, b"\0\xff");
    assert_eq!(fs::read(&output)?, b"prior output");
    assert_eq!(fs::read(stream(&output, "older"))?, b"preserve");
    assert!(!stream(&output, "BinaryTag").try_exists()?);
    Ok(())
}

#[test]
fn broken_or_linked_source_is_not_a_metadata_free_input() -> io::Result<()> {
    use foundation::conversion::commit_temp_to_output_preserving_exact_payload as commit;
    use std::os::windows::fs::{symlink_dir, symlink_file};

    let root = tempfile::tempdir()?;
    let missing = root.path().join("missing.jpg");
    let link = root.path().join("reference-link.jpg");
    if let Err(e) = symlink_file(&missing, &link) {
        if e.raw_os_error() == Some(1314) {
            eprintln!("symlink creation denied by Windows");
            return Ok(());
        }
        return Err(e);
    }
    let parent = tempfile::tempdir()?;
    let alias = parent.path().join("parent-alias");
    symlink_dir(root.path(), &alias)?;
    let output = root.path().join("published.jpg");
    fs::write(&output, b"prior")?;
    fs::write(stream(&output, "previous"), b"old")?;
    for source in [&link, &alias.join("missing.jpg")] {
        let payload = root.path().join("candidate.jpg");
        fs::write(&payload, b"candidate")?;
        let result = commit(&payload, &output, true, Some(source));
        assert!(
            result.is_err(),
            "published via a broken or linked source: {result:?}"
        );
        assert_eq!(fs::read(&output)?, b"prior");
        assert_eq!(fs::read(stream(&output, "previous"))?, b"old");
    }
    assert_eq!(
        preserve_filesystem_for_delivery(&missing, &output)?.xattr,
        MetadataLayerOutcome::SkippedNoSourceMetadata
    );
    Ok(())
}

#[test]
fn directory_copy_retains_named_data_and_rejects_collision() -> io::Result<()> {
    use foundation::metadata::preserve_directory;
    let root = tempfile::tempdir()?;
    let source = root.path().join("源目录");
    let output = root.path().join("other");
    fs::create_dir(&source)?;
    fs::create_dir(source.join("nested"))?;
    fs::write(stream(&source, "label"), b"\0\xff\x01")?;
    fs::write(stream(&source.join("nested"), "空"), [])?;
    let atime = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_234_567_000);
    let mtime = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_234_567_890);
    fs::set_times(
        &source,
        fs::FileTimes::new().set_accessed(atime).set_modified(mtime),
    )?;
    preserve_directory(&source, &output)?;
    let meta = fs::metadata(&output)?;
    assert_eq!(meta.accessed()?, atime);
    assert_eq!(meta.modified()?, mtime);
    assert_eq!(fs::read(stream(&output, "label"))?, b"\0\xff\x01");
    assert_eq!(fs::read(stream(&output.join("nested"), "空"))?, b"");
    fs::write(stream(&output, "label"), b"old")?;
    let prior = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_000_000_000);
    fs::set_times(&output, fs::FileTimes::new().set_modified(prior))?;
    assert!(preserve_directory(&source, &output).is_err());
    assert_eq!(fs::metadata(&output)?.modified()?, prior);
    assert_eq!(fs::read(stream(&source, "label"))?, b"\0\xff\x01");
    assert_eq!(fs::read(stream(&output, "label"))?, b"old");
    Ok(())
}

#[test]
fn adjacent_aae_requires_matching_streams_even_with_identical_payload() -> io::Result<()> {
    use foundation::metadata::{handle_aae_sidecar, verify_aae_sidecar_copy};
    let root = tempfile::tempdir()?;
    let original = root.path().join("source.jpg");
    let edited = root.path().join("delivery.jpg");
    let source = original.with_extension("AAE");
    let target = edited.with_extension("AAE");
    fs::write(&original, b"source")?;
    fs::write(&edited, b"processed")?;
    fs::write(&source, b"<plist/>")?;
    fs::write(stream(&source, "binary"), b"\0\xff")?;
    fs::write(stream(&source, "zero"), b"")?;
    handle_aae_sidecar(&original, &edited)?;
    assert_eq!(fs::read(&target)?, b"<plist/>");
    assert_eq!(fs::read(stream(&target, "binary"))?, b"\0\xff");
    assert_eq!(fs::read(stream(&target, "zero"))?, b"");
    verify_aae_sidecar_copy(&source, &target)?;
    handle_aae_sidecar(&original, &edited)?;
    fs::write(stream(&target, "binary"), b"xx")?;
    let verified = verify_aae_sidecar_copy(&source, &target);
    let delivery = handle_aae_sidecar(&original, &edited);
    assert!(
        matches!(&verified, Err(e) if e.kind() == io::ErrorKind::InvalidData)
            && matches!(&delivery, Err(e) if e.kind() == io::ErrorKind::AlreadyExists),
        "AAE verification {verified:?}, delivery {delivery:?}"
    );
    assert_eq!(fs::read(stream(&target, "binary"))?, b"xx");
    assert_eq!(fs::read(stream(&source, "binary"))?, b"\0\xff");
    assert_eq!(fs::read(&target)?, fs::read(&source)?);
    Ok(())
}

#[test]
fn directory_mirror_does_not_create_files_through_a_reparse_parent() -> io::Result<()> {
    use foundation::metadata::preserve_directory;
    use std::os::windows::fs::symlink_dir;
    let root = tempfile::tempdir()?;
    let src = root.path().join("source");
    let protected = root.path().join("protected");
    let link = root.path().join("alias");
    fs::create_dir(&src)?;
    fs::create_dir(&protected)?;
    fs::write(stream(&src, "tag"), b"preserve")?;
    if let Err(e) = symlink_dir(&protected, &link) {
        if e.raw_os_error() == Some(1314) {
            eprintln!("symlink creation denied by Windows");
            return Ok(());
        }
        return Err(e);
    }
    assert!(preserve_directory(&src, &link.join("should-not-exist")).is_err());
    assert!(!protected.join("should-not-exist").try_exists()?);
    assert_eq!(fs::read(stream(&src, "tag"))?, b"preserve");
    Ok(())
}
