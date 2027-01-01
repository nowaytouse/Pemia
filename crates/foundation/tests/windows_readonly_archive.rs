#![cfg(windows)]

use anyhow::Result;
use foundation::{metadata::verify_exact_metadata_copy, smart_copy_with_structure};
use std::fs;
use std::path::{Path, PathBuf};

fn stream(path: &Path, name: &str) -> PathBuf {
    let mut file = path.as_os_str().to_owned();
    file.push(format!(":{name}:$DATA"));
    file.into()
}

#[test]
fn readonly_archive_preserves_base_streams_and_conflict() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("输入");
    let out = dir.path().join("交付 𝄞");
    fs::create_dir(&input)?;
    fs::create_dir(&out)?;
    let src = input.join("视频 29.xmp");
    let body = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"></x:xmpmeta>"#;
    fs::write(&src, body)?;
    let tags: &[(&str, &[u8])] = &[
        ("空", b""),
        ("黑🟢", b"\x00\xff\x80\r\n"),
        ("line", b"line"),
    ];
    for &(key, data) in tags {
        fs::write(stream(&src, key), data)?;
    }
    let initial = fs::metadata(&src)?.permissions();
    let mut mode = initial.clone();
    mode.set_readonly(true);
    fs::set_permissions(&src, mode)?;
    let dest = smart_copy_with_structure(&src, &out, Some(&input), false)?;
    assert_eq!(dest, out.join("视频 29.xmp"));
    verify_exact_metadata_copy(&src, &dest)?;
    for path in [&src, &dest] {
        assert!(fs::metadata(path)?.permissions().readonly());
        assert_eq!(fs::read(path)?, body);
        for &(key, data) in tags {
            assert_eq!(fs::read(stream(path, key))?, data);
        }
    }
    let conflict = dir.path().join("conflict");
    fs::create_dir(&conflict)?;
    let prior = conflict.join("视频 29.xmp");
    fs::write(&prior, b"unrelated")?;
    fs::write(stream(&prior, "before"), b"unrelated\xff")?;
    assert!(smart_copy_with_structure(&src, &conflict, Some(&input), false).is_err());
    assert_eq!(fs::read_dir(&conflict)?.count(), 1, "leftover staging file");
    assert_eq!(fs::read(&prior)?, b"unrelated");
    assert_eq!(fs::read(stream(&prior, "before"))?, b"unrelated\xff");
    assert_eq!(fs::read(&src)?, body);
    assert!(fs::metadata(&src)?.permissions().readonly());
    for &(key, data) in tags {
        assert_eq!(fs::read(stream(&src, key))?, data);
    }
    // Restore the fixture's initial permissions for removal of the private test directory.
    fs::set_permissions(&src, initial.clone())?;
    fs::set_permissions(&dest, initial)?;
    dir.close()?;
    Ok(())
}
