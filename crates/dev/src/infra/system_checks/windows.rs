//! Inspect the opened object. A mount, link or path change cannot redirect
//! the free-space query to a different volume from the identity check.
use anyhow::{Result, ensure};
use foundation::metadata::open_windows_entry;
use std::{fs::File, io, mem::size_of_val, os::windows::io::AsRawHandle, path::Path};
use windows_sys::{
    Wdk::{
        Storage::FileSystem::{FileFsFullSizeInformation, NtQueryVolumeInformationFile},
        System::SystemServices::FILE_FS_FULL_SIZE_INFORMATION,
    },
    Win32::{
        Foundation::RtlNtStatusToDosError,
        Storage::FileSystem::{FILE_ID_INFO, FileIdInfo, GetFileInformationByHandleEx},
        System::IO::IO_STATUS_BLOCK,
    },
};

fn file_id(file: &File) -> Result<FILE_ID_INFO> {
    let mut id = FILE_ID_INFO::default();
    let len = u32::try_from(size_of_val(&id))?;
    // SAFETY: The file handle is live. FileIdInfo writes FILE_ID_INFO.
    if unsafe {
        GetFileInformationByHandleEx(file.as_raw_handle(), FileIdInfo, (&raw mut id).cast(), len)
    } == 0
    {
        return Err(io::Error::last_os_error().into());
    }
    ensure!(id.VolumeSerialNumber != 0, "volume ID unavailable");
    Ok(id)
}

fn directory_id(dir: &File) -> Result<u64> {
    ensure!(dir.metadata()?.is_dir(), "capacity path is not a directory");
    Ok(file_id(dir)?.VolumeSerialNumber)
}

/// Compare the full file ID on the observed volume, including hard links.
/// Returns an error if the selected entry cannot be identified safely.
pub fn entry_identity(path: &Path) -> Result<(u64, [u8; 16])> {
    let id = file_id(&open_windows_entry(path)?)?;
    Ok((id.VolumeSerialNumber, id.FileId.Identifier))
}

fn available(file: &File) -> Result<u64> {
    let mut info = FILE_FS_FULL_SIZE_INFORMATION::default();
    let mut iosb = IO_STATUS_BLOCK::default();
    let len = u32::try_from(size_of_val(&info))?;
    // SAFETY: open_windows_entry returns a synchronous handle. Both output
    // buffers remain valid for this call and match the requested info class.
    let status = unsafe {
        NtQueryVolumeInformationFile(
            file.as_raw_handle(),
            &raw mut iosb,
            (&raw mut info).cast(),
            len,
            FileFsFullSizeInformation,
        )
    };
    if status != 0 {
        // SAFETY: This conversion takes the status code by value.
        let code = unsafe { RtlNtStatusToDosError(status) };
        return Err(io::Error::from_raw_os_error(code.cast_signed()).into());
    }
    ensure!(
        iosb.Information == size_of_val(&info),
        "incomplete volume measurement"
    );
    // Use the caller's availability, which can be lower than the device total.
    available_bytes(
        info.CallerAvailableAllocationUnits,
        info.SectorsPerAllocationUnit,
        info.BytesPerSector,
    )
}

fn available_bytes(units: i64, sectors: u32, size: u32) -> Result<u64> {
    ensure!(sectors != 0 && size != 0, "invalid volume geometry");
    u64::try_from(units)?
        .checked_mul(u64::from(sectors))
        .and_then(|n| n.checked_mul(u64::from(size)))
        .ok_or_else(|| anyhow::anyhow!("available disk byte count overflow"))
}

/// Return device identity and caller-available bytes for the same directory.
pub fn volume_capacity(directory: &Path) -> Result<(u64, u64)> {
    let dir = open_windows_entry(directory)?;
    Ok((directory_id(&dir)?, available(&dir)?))
}

/// Read the opened directory's full volume serial number.
pub fn volume_identity(directory: &Path) -> Result<u64> {
    directory_id(&open_windows_entry(directory)?)
}

/// Read available bytes for an existing ordinary file or directory.
pub fn get_disk_free_space(path: &Path) -> Result<u64> {
    available(&open_windows_entry(path)?)
}

#[cfg(test)]
mod tests {
    use super::available_bytes;
    #[test]
    fn windows_disk_bytes_require_representable_geometry() {
        assert_eq!(available_bytes(3, 8, 512).unwrap(), 12_288);
        assert_eq!(available_bytes(0, 8, 512).unwrap(), 0);
        for invalid in [(-1, 8, 512), (1, 0, 512), (1, 8, 0), (i64::MAX, 2, 512)] {
            assert!(available_bytes(invalid.0, invalid.1, invalid.2).is_err());
        }
    }
}
