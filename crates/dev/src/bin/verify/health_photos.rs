//! Read only the selected managed originals. The audit never contacts Photos or iCloud.
use anyhow::{Result, ensure};
use foundation::io_utils::open_regular_nofollow;
use rusqlite::{Connection, OpenFlags};
use std::fs::{self, File};
use std::path::{Component, Path, PathBuf};

pub(super) struct Original {
    pub(super) path: Option<PathBuf>,
    pub(super) filename: Option<String>,
    pub(super) live: bool,
    pub(super) paired: Option<PathBuf>,
}

fn leaf(value: &str) -> bool {
    let path = Path::new(value);
    matches!(path.components().next(), Some(Component::Normal(_)))
        && path.file_name() == Some(path.as_os_str())
        && !value.contains(['\\', '\0', ':'])
}

pub(super) fn open_local(path: &Path) -> std::io::Result<File> {
    #[cfg(target_os = "macos")]
    {
        use std::os::macos::fs::MetadataExt;
        // Darwin sys/stat.h. Opening a dataless placeholder can start a download.
        const SF_DATALESS: u32 = 0x4000_0000;
        if path.symlink_metadata()?.st_flags() & SF_DATALESS != 0 {
            return Err(std::io::Error::other("Photos resource is not local"));
        }
    }
    open_regular_nofollow(path)
}

fn local(path: PathBuf) -> Option<PathBuf> {
    open_local(&path).ok()?;
    Some(path)
}

// SQLite read-only connections can create -shm in the library. Let SQLite
// reconstruct its own WAL index only in a private, short-lived directory.
fn copy_db(file: &mut File, dir: &Path, name: &str, length: u64) -> Result<()> {
    use std::io::Read;
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        let directory = File::open(dir)?;
        let leaf = std::ffi::CString::new(name)?;
        // SAFETY: both descriptors and the NUL-terminated name live through the call.
        if unsafe { libc::fclonefileat(file.as_raw_fd(), directory.as_raw_fd(), leaf.as_ptr(), 0) }
            == 0
        {
            return Ok(());
        }
    }
    let mut out = File::create_new(dir.join(name))?;
    ensure!(
        std::io::copy(&mut file.take(length), &mut out)? == length,
        "Incomplete Photos snapshot"
    );
    Ok(())
}

fn stamp(file: &File) -> Result<(u64, std::time::SystemTime, u64, u64)> {
    let metadata = file.metadata()?;
    #[cfg(unix)]
    let id = {
        use std::os::unix::fs::MetadataExt;
        (metadata.dev(), metadata.ino())
    };
    #[cfg(not(unix))]
    let id = (0, 0);
    Ok((metadata.len(), metadata.modified()?, id.0, id.1))
}

fn snapshot(library: &Path, dir: &Path) -> Result<Connection> {
    let database = library.join("database");
    ensure!(
        database.symlink_metadata()?.is_dir(),
        "Expected a managed Photos database directory"
    );
    let primary = database.join("Photos.sqlite");
    let wal = database.join("Photos.sqlite-wal");
    let journal = database.join("Photos.sqlite-journal");
    let open_wal = || match open_local(&wal) {
        Ok(file) => Ok(Some(file)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    };
    let mut db = open_local(&primary)?;
    let mut log = open_wal()?;
    let before = stamp(&db)?;
    let pending = log.as_ref().map(stamp).transpose()?;
    ensure!(!journal.try_exists()?, "Photos rollback journal present");
    copy_db(&mut db, dir, "Photos.sqlite", before.0)?;
    if let (Some(file), Some((len, ..))) = (&mut log, pending) {
        copy_db(file, dir, "Photos.sqlite-wal", len)?;
    }
    ensure!(
        before == stamp(&open_local(&primary)?)?
            && pending == open_wal()?.as_ref().map(stamp).transpose()?
            && !journal.try_exists()?,
        "Photos library changed during snapshot"
    );
    let connection = Connection::open_with_flags(
        dir.join("Photos.sqlite"),
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    )?;
    connection.execute_batch(
        "PRAGMA query_only=ON; PRAGMA trusted_schema=OFF; PRAGMA temp_store=MEMORY;",
    )?;
    Ok(connection)
}

pub(super) fn enumerate(library: &Path) -> Result<Vec<Original>> {
    ensure!(
        library
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("photoslibrary"))
            && library.symlink_metadata()?.is_dir(),
        "Expected Photos library"
    );
    let mut temporary = tempfile::Builder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        temporary.permissions(fs::Permissions::from_mode(0o700));
    }
    let scratch = temporary.prefix("archive-health-").tempdir()?;
    let db = snapshot(library, &scratch.path().canonicalize()?)?;
    let root = library.join("originals");
    let mut statement = db.prepare(
        "SELECT a.ZDIRECTORY, a.ZFILENAME, a.ZKINDSUBTYPE, m.ZORIGINALFILENAME,
            COUNT(*) FILTER (WHERE r.ZDATASTORESUBTYPE=1)=1
                AND MAX(r.ZLOCALAVAILABILITY) FILTER (WHERE r.ZDATASTORESUBTYPE=1)=1,
            COUNT(*) FILTER (WHERE r.ZDATASTORESUBTYPE=3)=1
                AND MAX(r.ZLOCALAVAILABILITY) FILTER (WHERE r.ZDATASTORESUBTYPE=3)=1
         FROM ZASSET a
         LEFT JOIN ZADDITIONALASSETATTRIBUTES m ON m.ZASSET=a.Z_PK
         LEFT JOIN ZINTERNALRESOURCE r ON r.ZASSET=a.Z_PK AND r.ZDATASTORESUBTYPE IN (1,3)
         WHERE a.ZTRASHEDSTATE=0
         GROUP BY a.Z_PK ORDER BY a.Z_PK",
    )?;
    let records = statement.query_map([], |row| {
        let directory: Option<String> = row.get(0)?;
        let filename: Option<String> = row.get(1)?;
        let live = row.get::<_, Option<i64>>(2)? == Some(2);
        let original: Option<String> = row.get(3)?;
        let available = row.get::<_, Option<bool>>(4)? == Some(true);
        let paired_available = row.get::<_, Option<bool>>(5)? == Some(true);
        let path = directory
            .zip(filename)
            .filter(|(d, f)| available && leaf(d) && leaf(f))
            .and_then(|(d, f)| {
                let relative = Path::new(&d).join(f);
                foundation::pipeline::verification::validate_no_symlink_components(
                    &root, &relative,
                )
                .ok()?;
                local(root.join(relative))
            });
        let paired = path
            .as_ref()
            .filter(|_| live && paired_available)
            .and_then(|p| {
                // Managed Live resources use the asset's internal name, not the import name.
                let stem = p.file_stem()?.to_str()?;
                local(p.with_file_name(format!("{stem}_3.mov")))
            });
        Ok(Original {
            path,
            filename: original.filter(|name| leaf(name)),
            live,
            paired,
        })
    })?;
    Ok(records.collect::<rusqlite::Result<_>>()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archive_health_only_reads_local_managed_originals_including_wal() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let lib = temp.path().canonicalize()?.join("Synthetic.photoslibrary");
        let db = lib.join("database/Photos.sqlite");
        let originals = lib.join("originals/A");
        fs::create_dir_all(&originals)?;
        fs::create_dir(lib.join("database"))?;
        fs::write(originals.join("photo.heic"), b"synthetic")?;
        fs::write(originals.join("photo_3.mov"), b"companion")?;
        fs::write(originals.join("cloud.jpg"), b"placeholder")?;
        let writer = Connection::open(&db)?;
        writer.execute_batch(
            "PRAGMA journal_mode=WAL;
             CREATE TABLE ZASSET(Z_PK INTEGER PRIMARY KEY,ZDIRECTORY,ZFILENAME,ZKINDSUBTYPE,ZTRASHEDSTATE);
             CREATE TABLE ZADDITIONALASSETATTRIBUTES(ZASSET,ZORIGINALFILENAME);
             CREATE TABLE ZINTERNALRESOURCE(ZASSET,ZDATASTORESUBTYPE,ZLOCALAVAILABILITY);
             INSERT INTO ZASSET VALUES (1,'A','photo.heic',2,0),(2,'A','cloud.jpg',0,0),
                (3,'A','photo.heic',0,1),(4,'../outside','other.jpg',0,0);
             INSERT INTO ZADDITIONALASSETATTRIBUTES VALUES(1,'capture.heic'),(4,'../bad');
             INSERT INTO ZINTERNALRESOURCE VALUES(1,1,1),(1,3,1),(2,1,0),(3,1,1),(4,1,1);",
        )?;
        let read = || {
            ["", "-wal", "-shm"]
                .map(|suffix| fs::read(lib.join(format!("database/Photos.sqlite{suffix}"))))
        };
        let before = read();
        let records = enumerate(&lib)?;
        for (old, new) in before.into_iter().zip(read()) {
            assert_eq!(old?, new?);
        }
        assert_eq!(records.len(), 3);
        assert_eq!(records[0].filename.as_deref(), Some("capture.heic"));
        assert!(records[0].live);
        assert_eq!(records[0].path, Some(originals.join("photo.heic")));
        assert_eq!(records[0].paired, Some(originals.join("photo_3.mov")));
        assert!(records[1].path.is_none());
        assert!(records[2].path.is_none() && records[2].filename.is_none());
        // An existing paired path can be a placeholder even when its still is local.
        writer.execute(
            "UPDATE ZINTERNALRESOURCE SET ZLOCALAVAILABILITY=0 WHERE ZDATASTORESUBTYPE=3",
            [],
        )?;
        let records = enumerate(&lib)?;
        assert!(records[0].path.is_some() && records[0].paired.is_none());
        drop(writer);
        #[cfg(unix)]
        {
            fs::remove_file(originals.join("photo.heic"))?;
            std::os::unix::fs::symlink(&db, originals.join("photo.heic"))?;
            assert!(enumerate(&lib)?[0].path.is_none());
            assert!(!lib.join("database/Photos.sqlite-shm").exists());
        }
        Ok(())
    }
}
