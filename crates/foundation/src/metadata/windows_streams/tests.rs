use super::*;
use std::fs;
use std::io::Write;
use std::os::windows::fs::{symlink_dir, symlink_file};
use std::path::PathBuf;

const INPUT: &[u8] = b"original\x00media\xff";
const OUTPUT: &[u8] = b"different converted payload\x01";
const BINARY: &[u8] = &[0, 1, 2, 255, 254, 9, 10, 0, 128, 17, 127, 0];
const TEXT: &[u8] = b"rating=4";

fn paths() -> (tempfile::TempDir, PathBuf, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("源 '[u]' 🚲.png");
    let dst = dir.path().join("變換 差异.jxl");
    fs::write(&src, INPUT).unwrap();
    fs::write(&dst, OUTPUT).unwrap();
    (dir, src, dst)
}

fn stream(path: &Path, key: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(format!(":{key}:$DATA"));
    name.into()
}

fn intact(src: &Path, dst: &Path) {
    assert_eq!(fs::read(src).unwrap(), INPUT);
    assert_eq!(fs::read(dst).unwrap(), OUTPUT);
}

fn populated(src: &Path) {
    fs::write(stream(src, "BinaryTag"), BINARY).unwrap();
    fs::write(stream(src, "TextTag"), TEXT).unwrap();
}

#[test]
fn empty_inventory_never_copies_media_payload() {
    let (_tmp, src, dst) = paths();
    preflight(&src, &dst).unwrap();
    copy(&src, &dst).unwrap();
    assert_eq!(signature(&dst).unwrap(), Vec::<(String, String)>::new());
    intact(&src, &dst);
}

#[test]
fn byte_exact_idempotent_unicode_empty_and_zone_streams() {
    let (_tmp, src, dst) = paths();
    let large = (0..=255_u8).cycle().take(180_321).collect::<Vec<_>>();
    let fixture: &[(&str, &[u8])] = &[
        ("BinaryTag", BINARY),
        ("TextTag", TEXT),
        (" 空白 名'[]🚲 ", &large),
        ("empty", b""),
        ("Zone.Identifier", b"[ZoneTransfer]\r\nZoneId=3\r\n"),
        ("$DATA", b"literal named stream"),
        ("NULbyte", b"\0"),
    ];
    for &(key, data) in fixture {
        fs::write(stream(&src, key), data).unwrap();
    }
    for _ in 0..2 {
        copy(&src, &dst).unwrap();
        intact(&src, &dst);
        for path in [&src, &dst] {
            for &(key, data) in fixture {
                assert_eq!(fs::read(stream(path, key)).unwrap(), data, "{key}");
            }
            assert_eq!(signature(path).unwrap().len(), fixture.len());
        }
        assert_eq!(signature(&src).unwrap(), signature(&dst).unwrap());
    }
    fs::write(stream(&dst, "TextTag"), b"12345678").unwrap();
    assert_ne!(signature(&src).unwrap(), signature(&dst).unwrap());
}

#[test]
fn grows_inventory_beyond_first_buffer() {
    let (_tmp, src, dst) = paths();
    for n in 0..96_u8 {
        fs::write(stream(&src, &format!("流-{n:03}-named-stream")), [n]).unwrap();
    }
    copy(&src, &dst).unwrap();
    assert_eq!(signature(&dst).unwrap().len(), 96);
    for n in 0..96_u8 {
        assert_eq!(
            fs::read(stream(&dst, &format!("流-{n:03}-named-stream"))).unwrap(),
            [n]
        );
    }
    intact(&src, &dst);
}

#[test]
fn directories_support_both_empty_and_named_inventory() {
    let (tmp, _, _) = paths();
    let src = tmp.path().join("directory");
    let dst = tmp.path().join("副本");
    fs::create_dir(&src).unwrap();
    fs::create_dir(&dst).unwrap();
    copy(&src, &dst).unwrap();
    populated(&src);
    copy(&src, &dst).unwrap();
    assert_eq!(fs::read(stream(&dst, "BinaryTag")).unwrap(), BINARY);
    assert_eq!(fs::read(stream(&dst, "TextTag")).unwrap(), TEXT);
    assert_eq!(signature(&src).unwrap(), signature(&dst).unwrap());
    assert!(src.is_dir() && dst.is_dir());
}

#[test]
fn preexisting_conflict_and_extra_stream_are_untouched() {
    for key in ["TextTag", "texttag", "Extra"] {
        let (_tmp, src, dst) = paths();
        populated(&src);
        fs::write(stream(&dst, key), b"conflict").unwrap();
        let before = signature(&src).unwrap();
        let after = signature(&dst).unwrap();
        assert_eq!(
            preflight(&src, &dst).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert!(copy(&src, &dst).is_err());
        assert_eq!(before, signature(&src).unwrap());
        assert_eq!(after, signature(&dst).unwrap());
        assert_eq!(fs::read(stream(&dst, key)).unwrap(), b"conflict");
        intact(&src, &dst);
    }
}

#[test]
fn short_write_wrong_bytes_and_late_error_roll_back_only_created_streams() {
    for mode in 0..3 {
        let (_tmp, src, dst) = paths();
        populated(&src);
        for file in [&src, &dst] {
            fs::write(stream(file, "prior"), b"pre-existing").unwrap();
        }
        let before = signature(&src).unwrap();
        let after = signature(&dst).unwrap();
        let (source, target) = checked_pair(&src, &dst, named_streams).unwrap();
        let mut count = 0;
        let result = copy_with(source, &target, |reader, writer| {
            count += 1;
            if count == 1 {
                return io::copy(reader, writer);
            }
            match mode {
                0 => {
                    writer.write_all(b"short")?;
                    Ok(5)
                }
                1 => {
                    writer.write_all(b"12345678")?;
                    Ok(8)
                }
                _ => {
                    writer.write_all(b"partial")?;
                    Err(io::Error::other("injected write failure"))
                }
            }
        });
        drop(target);
        assert_eq!(count, 2);
        assert!(result.is_err());
        assert_eq!(before, signature(&src).unwrap());
        assert_eq!(after, signature(&dst).unwrap());
        assert_eq!(fs::read(stream(&dst, "prior")).unwrap(), b"pre-existing");
        assert_eq!(fs::read(stream(&src, "BinaryTag")).unwrap(), BINARY);
        assert_eq!(fs::read(stream(&src, "TextTag")).unwrap(), TEXT);
        intact(&src, &dst);
    }
}

#[test]
fn a_new_stream_during_copy_is_never_overwritten_or_deleted() {
    let (_tmp, src, dst) = paths();
    populated(&src);
    let (source, target) = checked_pair(&src, &dst, named_streams).unwrap();
    let result = copy_with(source, &target, |reader, writer| {
        fs::write(stream(&dst, "TextTag"), b"racing owner")?;
        io::copy(reader, writer)
    });
    drop(target);
    assert!(result.is_err());
    assert_eq!(signature(&dst).unwrap().len(), 1);
    assert_eq!(fs::read(stream(&dst, "TextTag")).unwrap(), b"racing owner");
    assert_eq!(fs::read(stream(&src, "TextTag")).unwrap(), TEXT);
    intact(&src, &dst);
}

#[test]
fn changed_inventory_after_successful_io_is_a_failure() {
    for change_src in [true, false] {
        let (_tmp, src, dst) = paths();
        fs::write(stream(&src, "first"), BINARY).unwrap();
        let (source, target) = checked_pair(&src, &dst, named_streams).unwrap();
        let extra = stream(if change_src { &src } else { &dst }, "extra");
        let result = copy_with(source, &target, |reader, writer| {
            let len = io::copy(reader, writer)?;
            fs::write(&extra, b"concurrent")?;
            Ok(len)
        });
        drop(target);
        assert!(result.is_err());
        assert_eq!(fs::read(&extra).unwrap(), b"concurrent");
        assert!(!stream(&dst, "first").try_exists().unwrap());
        assert_eq!(fs::read(stream(&src, "first")).unwrap(), BINARY);
        intact(&src, &dst);
    }
}

#[test]
fn locked_source_or_destination_stream_is_not_an_empty_inventory() {
    for lock_src in [true, false] {
        let (_tmp, src, dst) = paths();
        populated(&src);
        fs::write(stream(&dst, "TextTag"), TEXT).unwrap();
        let path = stream(if lock_src { &src } else { &dst }, "TextTag");
        let lock = File::options().read(true).share_mode(0).open(path).unwrap();
        assert!(copy(&src, &dst).is_err());
        drop(lock);
        assert_eq!(signature(&src).unwrap().len(), 2);
        assert_eq!(signature(&dst).unwrap().len(), 1);
        assert_eq!(fs::read(stream(&dst, "TextTag")).unwrap(), TEXT);
        intact(&src, &dst);
    }
}

#[test]
fn refuses_alias_hard_link_and_explicit_stream_paths() {
    let (tmp, src, dst) = paths();
    populated(&src);
    assert!(copy(&src, &src).is_err());
    assert!(copy(&stream(&src, "TextTag"), &dst).is_err());
    assert!(copy(&src, &stream(&dst, "explicit")).is_err());
    fs::hard_link(&dst, tmp.path().join("other")).unwrap();
    assert!(copy(&src, &dst).is_err());
    assert_eq!(fs::read(stream(&src, "TextTag")).unwrap(), TEXT);
    assert_eq!(signature(&dst).unwrap(), Vec::<(String, String)>::new());
    intact(&src, &dst);
}

#[test]
fn rejects_reparse_leaf_and_parent_on_both_sides() {
    let (tmp, src, dst) = paths();
    populated(&src);
    let link = tmp.path().join("link");
    if let Err(e) = symlink_file(&src, &link) {
        // Unprivileged Windows CI without Developer Mode cannot make symlinks.
        if e.raw_os_error() == Some(1314) {
            eprintln!("symlink creation denied by Windows");
            return;
        }
        panic!("{e}");
    }
    let dst_link = tmp.path().join("link-dst");
    symlink_file(&dst, &dst_link).unwrap();
    assert!(copy(&link, &dst).is_err());
    assert!(copy(&src, &dst_link).is_err());
    let parent = tempfile::tempdir().unwrap();
    let alias = parent.path().join("alias");
    symlink_dir(tmp.path(), &alias).unwrap();
    assert!(copy(&alias.join(src.file_name().unwrap()), &dst).is_err());
    assert!(copy(&src, &alias.join(dst.file_name().unwrap())).is_err());
    assert_eq!(signature(&src).unwrap().len(), 2);
    assert_eq!(signature(&dst).unwrap(), Vec::<(String, String)>::new());
    intact(&src, &dst);
}

#[test]
fn simulated_volume_capability_and_query_errors_fail_closed() {
    let (_tmp, src, dst) = paths();
    let (a, b) = checked_pair(&src, &dst, |_| Ok(false)).unwrap();
    copy_with(a, &b, |_, _| panic!("no named streams")).unwrap();
    drop(b);
    populated(&src);
    let identity = windows_file_identity(&open_base(&src).unwrap().metadata().unwrap()).unwrap();
    let deny_dst = |file: &File| Ok(windows_file_identity(&file.metadata()?)? == identity);
    let Err(unsupported) = checked_pair(&src, &dst, deny_dst) else {
        panic!("lost named streams")
    };
    assert_eq!(unsupported.kind(), io::ErrorKind::Unsupported);
    for fail_src in [true, false] {
        let result = checked_pair(&src, &dst, |file| {
            if (windows_file_identity(&file.metadata()?)? == identity) == fail_src {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "injected query error",
                ));
            }
            named_streams(file)
        });
        assert!(matches!(result,Err(e) if e.kind()==io::ErrorKind::PermissionDenied));
    }
    assert_eq!(signature(&src).unwrap().len(), 2);
    assert_eq!(signature(&dst).unwrap(), Vec::<(String, String)>::new());
    intact(&src, &dst);
}

#[test]
fn malformed_inventory_cannot_select_the_base_or_another_file() {
    fn record(name: &str) -> Vec<u8> {
        let mut data = vec![0_u8; 24];
        let encoded = name
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>();
        data[4..8].copy_from_slice(&u32::try_from(encoded.len()).unwrap().to_le_bytes());
        data.extend(encoded);
        data
    }
    assert!(parse(&record("::$DATA")).unwrap().is_empty());
    for bad in [
        "",
        ":bad",
        ":a:b:$DATA",
        ":..\\dst:$DATA",
        ":x/y:$DATA",
        ":a\0b:$DATA",
        ":Q:$INDEX_ALLOCATION",
    ] {
        assert!(parse(&record(bad)).is_err());
    }
    let mut truncated = record(":ok:$DATA");
    truncated.pop();
    assert!(parse(&truncated).is_err());
    let mut overlap = record(":ok:$DATA");
    overlap[0] = 8;
    assert!(parse(&overlap).is_err());
}

#[test]
fn directory_handle_rejects_a_replacement_or_an_ordinary_file() {
    let (tmp, src, _) = paths();
    let path = tmp.path().join("directory");
    fs::create_dir(&path).unwrap();
    let observed = open_base(&path).unwrap().metadata().unwrap();
    fs::rename(&path, tmp.path().join("prior")).unwrap();
    fs::create_dir(&path).unwrap();
    assert!(directory_for_times(&path, &observed).is_err());
    let file = open_base(&src).unwrap().metadata().unwrap();
    assert!(directory_for_times(&src, &file).is_err());
}
