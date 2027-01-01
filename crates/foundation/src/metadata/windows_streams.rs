//! Preserve Windows named data streams as bytes, including empty streams.
//! The media payload is a different (unnamed) stream, never a copy target.

use crate::io_utils::windows_file_identity;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Seek};
use std::os::windows::{
    fs::{MetadataExt, OpenOptionsExt},
    io::{AsRawHandle, FromRawHandle},
};
use std::path::{Component, Path, Prefix};
use std::ptr;
use windows_sys::{
    Wdk::{
        Foundation::OBJECT_ATTRIBUTES,
        Storage::FileSystem::{
            FILE_CREATE, FILE_NON_DIRECTORY_FILE, FILE_OPEN, FILE_OPEN_REPARSE_POINT,
            FILE_SYNCHRONOUS_IO_NONALERT, FileStreamInformation, NtCreateFile,
            NtQueryInformationFile,
        },
    },
    Win32::{
        Foundation::{
            RtlNtStatusToDosError, STATUS_BUFFER_OVERFLOW, STATUS_BUFFER_TOO_SMALL,
            STATUS_INFO_LENGTH_MISMATCH, UNICODE_STRING,
        },
        Storage::FileSystem::{
            DELETE, FILE_ATTRIBUTE_REPARSE_POINT, FILE_DISPOSITION_INFO,
            FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_GENERIC_READ,
            FILE_GENERIC_WRITE, FILE_READ_ATTRIBUTES, FILE_SHARE_READ, FILE_SHARE_WRITE,
            FILE_WRITE_ATTRIBUTES, FileDispositionInfo, GetVolumeInformationByHandleW,
            SetFileInformationByHandle,
        },
        System::{IO::IO_STATUS_BLOCK, SystemServices::FILE_NAMED_STREAMS},
    },
};

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "invalid Windows data stream inventory",
    )
}

fn nt_error(status: i32) -> io::Error {
    // SAFETY: Converts a status code, no pointers involved.
    io::Error::from_raw_os_error(unsafe { RtlNtStatusToDosError(status) }.cast_signed())
}

/// Open an ordinary file or directory for read-only inspection if the
/// caller's record format cannot preserve named data streams.
///
/// # Errors
/// Rejects reparse paths, explicit stream paths, additional streams and
/// filesystem errors instead of treating uncertain inventory as empty.
pub fn open_without_named_streams(path: &Path) -> io::Result<File> {
    let file = open_with_attributes(path, FILE_GENERIC_READ)?;
    if named_streams(&file)? && !inventory(&file)?.is_empty() {
        return Err(io::Error::other("file has untracked named data streams"));
    }
    Ok(file)
}

/// Open a validated ordinary Windows entry for read-only metadata queries.
///
/// # Errors
/// Rejects reparse points, explicit streams, non-filesystem paths and I/O errors.
pub fn open_base(path: &Path) -> io::Result<File> {
    open_with_attributes(path, FILE_READ_ATTRIBUTES)
}

// Keep timestamp writes bound to the inspected directory across stream I/O.
pub(super) fn directory_for_times(path: &Path, observed: &std::fs::Metadata) -> io::Result<File> {
    let dir = open_with_attributes(path, FILE_READ_ATTRIBUTES | FILE_WRITE_ATTRIBUTES)?;
    let metadata = dir.metadata()?;
    if !metadata.is_dir() || windows_file_identity(&metadata)? != windows_file_identity(observed)? {
        return Err(io::Error::other(
            "directory changed before stream preservation",
        ));
    }
    Ok(dir)
}

fn open_with_attributes(path: &Path, leaf_access: u32) -> io::Result<File> {
    let path = std::path::absolute(path)?;
    for part in path.components() {
        match part {
            Component::Prefix(p)
                if matches!(
                    p.kind(),
                    Prefix::Disk(_)
                        | Prefix::VerbatimDisk(_)
                        | Prefix::UNC(..)
                        | Prefix::VerbatimUNC(..)
                ) => {}
            Component::RootDir => {}
            Component::Normal(s) if !s.as_encoded_bytes().contains(&b':') => {}
            _ => {
                return Err(io::Error::other(
                    "refusing a device path or explicit data stream",
                ));
            }
        }
    }
    // Check parents first and deny delete sharing during traversal. Never
    // follow a junction / symlink or use an ADS path as the base handle.
    let mut parents = Vec::new();
    for name in path.ancestors().collect::<Vec<_>>().into_iter().rev() {
        let file = File::options()
            .access_mode(if name == path {
                leaf_access
            } else {
                FILE_READ_ATTRIBUTES
            })
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS)
            .open(name)?;
        let meta = file.metadata()?;
        if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
            || !(meta.is_file() || meta.is_dir())
        {
            return Err(io::Error::other(
                "refusing a reparse point or special Windows file",
            ));
        }
        parents.push(file);
    }
    parents.pop().ok_or_else(invalid)
}

fn named_streams(file: &File) -> io::Result<bool> {
    let mut flags = 0;
    // SAFETY: The file stays open, flags is writable, other outputs are optional.
    let ok = unsafe {
        GetVolumeInformationByHandleW(
            file.as_raw_handle(),
            ptr::null_mut(),
            0,
            ptr::null_mut(),
            ptr::null_mut(),
            &raw mut flags,
            ptr::null_mut(),
            0,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(flags & FILE_NAMED_STREAMS != 0)
}

type Inventory = BTreeMap<String, u64>;

fn parse(mut bytes: &[u8]) -> io::Result<Inventory> {
    let mut entries = Inventory::new();
    while !bytes.is_empty() {
        // FILE_STREAM_INFORMATION: two ULONGs, two LARGE_INTEGERs, UTF-16 name.
        let Some((header, rest)) = bytes.split_first_chunk::<24>() else {
            return Err(invalid());
        };
        let next = u32::from_le_bytes(header[..4].try_into().map_err(|_| invalid())?) as usize;
        let len = u32::from_le_bytes(header[4..8].try_into().map_err(|_| invalid())?) as usize;
        let size = u64::from_le_bytes(header[8..16].try_into().map_err(|_| invalid())?);
        let name = rest.get(..len).ok_or_else(invalid)?;
        let (pairs, tail) = name.as_chunks::<2>();
        if !tail.is_empty() || size > i64::MAX.cast_unsigned() {
            return Err(invalid());
        }
        let wide = pairs
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect::<Vec<_>>();
        let full = String::from_utf16(&wide).map_err(|_| invalid())?;
        if full != "::$DATA" {
            let key = full
                .strip_prefix(':')
                .and_then(|s| s.strip_suffix(":$DATA"))
                .ok_or_else(invalid)?;
            if key.is_empty()
                || key.contains([':', '/', '\\', '\0'])
                || entries.insert(full, size).is_some()
            {
                return Err(invalid());
            }
        }
        if next == 0 {
            break;
        }
        if next < 24 + len || !next.is_multiple_of(8) || next >= bytes.len() {
            return Err(invalid());
        }
        bytes = &bytes[next..];
    }
    Ok(entries)
}

fn inventory(base: &File) -> io::Result<Inventory> {
    // A large or truncated inventory is a failure, never a partial success.
    let mut data = vec![0_u64; 512];
    loop {
        let mut ios = IO_STATUS_BLOCK::default();
        let len = u32::try_from(size_of_val(&data[..])).map_err(|_| invalid())?;
        // SAFETY: Synchronous base handle and aligned writable storage of len bytes.
        let status = unsafe {
            NtQueryInformationFile(
                base.as_raw_handle(),
                &raw mut ios,
                data.as_mut_ptr().cast(),
                len,
                FileStreamInformation,
            )
        };
        match status {
            0 if ios.Information <= len as usize => {
                // SAFETY: All bytes are initialized and the returned count is bounded above.
                let bytes =
                    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), ios.Information) };
                return parse(bytes);
            }
            0 => return Err(invalid()),
            STATUS_BUFFER_OVERFLOW | STATUS_BUFFER_TOO_SMALL | STATUS_INFO_LENGTH_MISMATCH
                if len < 1024 * 1024 =>
            {
                data.resize(data.len() * 2, 0);
            }
            _ => return Err(nt_error(status)),
        }
    }
}

fn open_stream(base: &File, name: &str, create: bool) -> io::Result<File> {
    // The parser accepts only :non-empty-name:$DATA. Relative opens bind to
    // this exact base even if an ancestor changes after enumeration.
    let mut wide = name.encode_utf16().collect::<Vec<_>>();
    let len = u16::try_from(size_of_val(&wide[..])).map_err(|_| invalid())?;
    let mut name = UNICODE_STRING {
        Length: len,
        MaximumLength: len,
        Buffer: wide.as_mut_ptr(),
    };
    let attrs = OBJECT_ATTRIBUTES {
        Length: u32::try_from(size_of::<OBJECT_ATTRIBUTES>()).map_err(|_| invalid())?,
        RootDirectory: base.as_raw_handle(),
        ObjectName: &raw mut name,
        ..Default::default()
    };
    let (access, disposition) = if create {
        (FILE_GENERIC_READ | FILE_GENERIC_WRITE | DELETE, FILE_CREATE)
    } else {
        (FILE_GENERIC_READ, FILE_OPEN)
    };
    let mut handle = ptr::null_mut();
    let mut ios = IO_STATUS_BLOCK::default();
    // SAFETY: All referenced storage lives through this synchronous call.
    // FILE_CREATE fails on collision, including case-insensitive aliases.
    let status = unsafe {
        NtCreateFile(
            &raw mut handle,
            access,
            &raw const attrs,
            &raw mut ios,
            ptr::null(),
            0,
            if create { 0 } else { FILE_SHARE_READ },
            disposition,
            FILE_NON_DIRECTORY_FILE | FILE_SYNCHRONOUS_IO_NONALERT | FILE_OPEN_REPARSE_POINT,
            ptr::null(),
            0,
        )
    };
    if status != 0 {
        return Err(nt_error(status));
    }
    // SAFETY: NtCreateFile returned a newly owned file handle.
    Ok(unsafe { File::from_raw_handle(handle) })
}

fn remove_created(stream: &File) -> io::Result<()> {
    let info = FILE_DISPOSITION_INFO { DeleteFile: true };
    let size = u32::try_from(size_of_val(&info)).map_err(|_| invalid())?;
    // SAFETY: The live handle was created exclusively for this named stream.
    let ok = unsafe {
        SetFileInformationByHandle(
            stream.as_raw_handle(),
            FileDispositionInfo,
            (&raw const info).cast(),
            size,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

struct Streams {
    base: File,
    supported: bool,
    names: Inventory,
    open: BTreeMap<String, File>,
}

impl Streams {
    fn read(path: &Path, capability: impl FnOnce(&File) -> io::Result<bool>) -> io::Result<Self> {
        let base = open_base(path)?;
        let supported = capability(&base)?;
        let names = if supported {
            inventory(&base)?
        } else {
            Inventory::new()
        };
        let mut open = BTreeMap::new();
        for (key, size) in &names {
            let file = open_stream(&base, key, false)?;
            if file.metadata()?.len() != *size {
                return Err(invalid());
            }
            open.insert(key.clone(), file);
        }
        Ok(Self {
            base,
            supported,
            names,
            open,
        })
    }

    fn verify(&self, expected: &Inventory) -> io::Result<()> {
        if self.supported && inventory(&self.base)? != *expected {
            return Err(io::Error::other("Windows data streams changed during copy"));
        }
        Ok(())
    }
}

fn digest(file: &mut File) -> io::Result<blake3::Hash> {
    file.rewind()?;
    let mut hash = blake3::Hasher::new();
    hash.update_reader(&mut *file)?;
    if hash.count() != file.metadata()?.len() {
        return Err(invalid());
    }
    Ok(hash.finalize())
}

pub(super) fn signature(path: &Path) -> io::Result<Vec<(String, String)>> {
    let mut set = Streams::read(path, named_streams)?;
    let mut result = Vec::new();
    for (name, file) in &mut set.open {
        result.push((name.clone(), digest(file)?.to_string()));
    }
    set.verify(&set.names)?;
    Ok(result)
}

fn checked_pair(
    src: &Path,
    dst: &Path,
    capability: impl Fn(&File) -> io::Result<bool>,
) -> io::Result<(Streams, Streams)> {
    let mut source = Streams::read(src, &capability)?;
    let mut target = Streams::read(dst, capability)?;
    let before = source.base.metadata()?;
    let after = target.base.metadata()?;
    if before.is_dir() != after.is_dir()
        || windows_file_identity(&before)? == windows_file_identity(&after)?
        || (after.is_file() && after.number_of_links() != Some(1))
    {
        return Err(io::Error::other("unsafe Windows stream destination"));
    }
    if !source.names.is_empty() && !target.supported {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "destination volume cannot store named data streams",
        ));
    }
    // Windows file copies may have already preserved the streams. Reuse
    // exact matches and refuse to replace or discard any other data.
    for (name, existing) in &mut target.open {
        if let Some(original) = source.open.get_mut(name)
            && digest(original)? == digest(existing)?
        {
            continue;
        }
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "conflicting destination data stream",
        ));
    }
    Ok((source, target))
}

pub(super) fn preflight(src: &Path, dst: &Path) -> io::Result<()> {
    checked_pair(src, dst, named_streams).map(drop)
}

pub(super) fn copy(src: &Path, dst: &Path) -> io::Result<()> {
    let (source, target) = checked_pair(src, dst, named_streams)?;
    copy_with(source, &target, io::copy)
}

fn copy_with(
    mut source: Streams,
    target: &Streams,
    mut transfer: impl FnMut(&mut File, &mut File) -> io::Result<u64>,
) -> io::Result<()> {
    let mut created = Vec::new();
    let result = (|| {
        for (name, original) in &mut source.open {
            if target.open.contains_key(name) {
                continue;
            }
            created.push(open_stream(&target.base, name, true)?);
            let new = created.last_mut().ok_or_else(invalid)?;
            let copied = transfer(original, new)?;
            new.sync_all()?;
            if copied != source.names[name] || digest(original)? != digest(new)? {
                return Err(io::Error::other(
                    "Windows data stream failed byte verification",
                ));
            }
        }
        source.verify(&source.names)?;
        target.verify(&source.names)
    })();
    if let Err(error) = result {
        let mut failed = None;
        for stream in &created {
            if let Err(e) = remove_created(stream) {
                failed = Some(e);
            }
        }
        if let Some(e) = failed {
            return Err(io::Error::other(format!(
                "{error}, data stream rollback failed: {e}"
            )));
        }
        return Err(error);
    }
    Ok(())
}

#[cfg(test)]
mod tests;
