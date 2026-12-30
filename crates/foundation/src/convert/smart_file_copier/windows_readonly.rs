//! Publish a read-only archive without clearing its attributes or reopening for write.
//! tempfile's Windows persistence path sets `FILE_ATTRIBUTE_NORMAL` before the move.
use crate::io_utils::windows_file_identity;
use crate::metadata::open_windows_entry;
use std::fs::{File, Permissions};
use std::io;
use std::os::windows::{
    ffi::OsStrExt,
    fs::{MetadataExt, OpenOptionsExt},
    io::AsRawHandle,
};
use std::path::Path;
use tempfile::NamedTempFile;
use windows_sys::Win32::Storage::FileSystem::{
    DELETE, FILE_ATTRIBUTE_READONLY, FILE_ATTRIBUTE_REPARSE_POINT, FILE_ATTRIBUTE_TEMPORARY,
    FILE_FLAG_OPEN_REPARSE_POINT, FILE_READ_ATTRIBUTES, FILE_RENAME_INFO, FILE_SHARE_READ,
    FILE_SHARE_WRITE, FileRenameInfo, SetFileInformationByHandle,
};

pub(super) struct ReadonlyStage {
    file: File,
    initial: Option<Permissions>,
}

impl ReadonlyStage {
    pub(super) fn prepare(source: &Path, stage: &NamedTempFile) -> io::Result<Option<Self>> {
        let original = open_windows_entry(source)?.metadata()?;
        if !original.permissions().readonly() {
            return Ok(None);
        }
        let file = stage.as_file().try_clone()?;
        let meta = file.metadata()?;
        let id = windows_file_identity(&meta)?;
        if !meta.is_file()
            || meta.number_of_links() != Some(1)
            || id == windows_file_identity(&original)?
            || id != windows_file_identity(&open_windows_entry(stage.path())?.metadata()?)?
        {
            return Err(io::Error::other("unsafe read-only archive stage"));
        }
        let result = Self {
            file,
            initial: Some(meta.permissions()),
        };
        // Set permissions on the new file only, after every data stream was written.
        result.file.set_permissions(original.permissions())?;
        result.file.sync_all()?;
        Ok(Some(result))
    }

    pub(super) fn publish(&mut self, stage: &mut NamedTempFile, dst: &Path) -> io::Result<()> {
        let parent = dst
            .parent()
            .ok_or_else(|| io::Error::other("no archive parent"))?;
        if Some(parent) != stage.path().parent()
            || dst
                .file_name()
                .is_none_or(|n| n.as_encoded_bytes().contains(&b':'))
        {
            return Err(io::Error::other(
                "archive destination must be an adjacent file",
            ));
        }
        let _directory = open_windows_entry(parent)?;
        let handle = File::options()
            .access_mode(DELETE | FILE_READ_ATTRIBUTES)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(stage.path())?;
        let meta = handle.metadata()?;
        if windows_file_identity(&meta)? != windows_file_identity(&self.file.metadata()?)?
            || meta.number_of_links() != Some(1)
            || meta.file_attributes()
                & (FILE_ATTRIBUTE_READONLY
                    | FILE_ATTRIBUTE_TEMPORARY
                    | FILE_ATTRIBUTE_REPARSE_POINT)
                != FILE_ATTRIBUTE_READONLY
        {
            return Err(io::Error::other("read-only archive stage changed"));
        }
        rename_new(&handle, dst)?;
        // The name now belongs to the caller. Never clear permissions or
        // unlink a new file subsequently created under the old name.
        self.initial = None;
        stage.disable_cleanup(true);
        drop(handle);
        self.file.sync_all()
    }
}

impl Drop for ReadonlyStage {
    fn drop(&mut self) {
        if let Some(permissions) = self.initial.take()
            && let Err(error) = self.file.set_permissions(permissions)
        {
            tracing::warn!(%error,"could not unseal an unpublished archive stage");
        }
    }
}

fn rename_new(handle: &File, dst: &Path) -> io::Result<()> {
    use std::mem::{offset_of, size_of};
    let name: Vec<u16> = std::path::absolute(dst)?
        .as_os_str()
        .encode_wide()
        .collect();
    if name.contains(&0) || name.len() > 32_767 {
        return Err(io::Error::other("invalid Windows archive path"));
    }
    let bytes = name.len() * size_of::<u16>();
    let count = size_of::<FILE_RENAME_INFO>() + bytes;
    let mut buffer = vec![0usize; count.div_ceil(size_of::<usize>())];
    let length = u32::try_from(count).map_err(io::Error::other)?;
    let name_bytes = u32::try_from(bytes).map_err(io::Error::other)?;
    let base = buffer.as_mut_ptr().cast::<FILE_RENAME_INFO>();
    // SAFETY: The pointer-aligned, zeroed buffer holds the complete fixed
    // structure plus the UTF-16 name. RootDirectory is null, ReplaceIfExists
    // is false. Both the buffer and opened handle live throughout this call.
    let ok = unsafe {
        (*base).FileNameLength = name_bytes;
        base.cast::<u16>()
            .byte_add(offset_of!(FILE_RENAME_INFO, FileName))
            .copy_from_nonoverlapping(name.as_ptr(), name.len());
        SetFileInformationByHandle(handle.as_raw_handle(), FileRenameInfo, base.cast(), length)
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}
