//! History metadata is bound to opened, non-reparse handles. The existing
//! receipt schema can represent a 64-bit inode only. Reject wider IDs.
use super::{Result, Stamp};
use anyhow::{Context as _, ensure};
use std::{
    fs::File,
    io,
    mem::{offset_of, size_of, size_of_val},
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    path::Path,
    ptr,
};
use windows_sys::Win32::{
    Foundation::{ERROR_SUCCESS, LocalFree},
    Security::{
        ACCESS_ALLOWED_ACE, ACE_HEADER, ACL,
        Authorization::{GetSecurityInfo, SE_FILE_OBJECT},
        DACL_SECURITY_INFORMATION, EqualSid, GetAce, GetTokenInformation, IsValidAcl, IsValidSid,
        IsWellKnownSid, OWNER_SECURITY_INFORMATION, PSID, TOKEN_QUERY, TokenUser,
        WinBuiltinAdministratorsSid, WinCreatorOwnerRightsSid, WinLocalSystemSid,
    },
    Storage::FileSystem::{
        FILE_BASIC_INFO, FILE_GENERIC_EXECUTE, FILE_GENERIC_READ, FILE_ID_INFO, FILE_STANDARD_INFO,
        FileBasicInfo, FileIdInfo, FileStandardInfo, GetFileInformationByHandleEx,
    },
    System::{
        SystemServices::{ACCESS_ALLOWED_ACE_TYPE, ACCESS_DENIED_ACE_TYPE, SE_TOKEN_USER},
        Threading::{GetCurrentProcess, OpenProcessToken},
    },
};

fn verify_owner(file: &File) -> Result<()> {
    let mut token = ptr::null_mut();
    // SAFETY: The current process is live and token is a writable handle slot.
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &raw mut token) } == 0 {
        return Err(io::Error::last_os_error().into());
    }
    // SAFETY: OpenProcessToken succeeded. The token has exactly one owner.
    let token = unsafe { OwnedHandle::from_raw_handle(token) };
    let mut user = SE_TOKEN_USER::default();
    let mut size = 0;
    let capacity = u32::try_from(size_of_val(&user))?;
    // SAFETY: SE_TOKEN_USER includes the trailing SID buffer. Keep it in place
    // for every comparison below, including the ACL walk.
    if unsafe {
        GetTokenInformation(
            token.as_raw_handle(),
            TokenUser,
            (&raw mut user).cast(),
            capacity,
            &raw mut size,
        )
    } == 0
    {
        return Err(io::Error::last_os_error().into());
    }
    // SAFETY: The successful TokenUser query initialized this union member.
    let me = unsafe { user.Anonymous1.TokenUser.User.Sid };
    let (mut owner, mut acl, mut descriptor) = (ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
    // SAFETY: The file has READ_CONTROL. owner and acl borrow descriptor until LocalFree.
    let status = unsafe {
        GetSecurityInfo(
            file.as_raw_handle(),
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            &raw mut owner,
            ptr::null_mut(),
            &raw mut acl,
            ptr::null_mut(),
            &raw mut descriptor,
        )
    };
    if status != ERROR_SUCCESS {
        return Err(io::Error::from_raw_os_error(status.cast_signed()).into());
    }
    // SAFETY: Both SIDs and ACL are borrowed from the live system buffers
    // above. A missing owner or NULL DACL never establishes private ownership.
    let private = unsafe {
        !owner.is_null()
            && !acl.is_null()
            && IsValidSid(owner) != 0
            && EqualSid(me, owner) != 0
            && IsValidAcl(acl) != 0
            && private_writers(acl, me)
    };
    // SAFETY: This buffer is allocated by GetSecurityInfo on success.
    unsafe {
        LocalFree(descriptor);
    }
    ensure!(private, "History entry is not privately owned");
    Ok(())
}

// SAFETY: The ACL must pass IsValidAcl. Both inputs must stay live while we
// inspect it. Be conservative about inherited, conditional and object grants.
unsafe fn private_writers(acl: *const ACL, me: PSID) -> bool {
    // SAFETY: acl and me satisfy the caller contract. GetAce supplies aligned
    // ACE headers inside this ACL. Check each trailing SID's size before use.
    unsafe {
        for index in 0..u32::from((*acl).AceCount) {
            let mut raw = ptr::null_mut();
            if GetAce(acl, index, &raw mut raw) == 0 || raw.is_null() {
                return false;
            }
            let header = *raw.cast::<ACE_HEADER>();
            if u32::from(header.AceType) == ACCESS_DENIED_ACE_TYPE {
                continue;
            }
            let bytes = usize::from(header.AceSize);
            let sid_offset = offset_of!(ACCESS_ALLOWED_ACE, SidStart);
            if u32::from(header.AceType) != ACCESS_ALLOWED_ACE_TYPE || bytes < sid_offset + 8 {
                return false;
            }
            let ace = &*raw.cast::<ACCESS_ALLOWED_ACE>();
            if ace.Mask & !(FILE_GENERIC_READ | FILE_GENERIC_EXECUTE) == 0 {
                continue;
            }
            let sid = raw.byte_add(sid_offset);
            let count = usize::from(*sid.cast::<u8>().add(1));
            if bytes < sid_offset + 8 + 4 * count
                || IsValidSid(sid) == 0
                || (EqualSid(me, sid) == 0
                    // Windows OWNER RIGHTS authorizes the object owner. The
                    // same descriptor already proved that owner equals me.
                    && IsWellKnownSid(sid, WinCreatorOwnerRightsSid) == 0
                    && IsWellKnownSid(sid, WinLocalSystemSid) == 0
                    && IsWellKnownSid(sid, WinBuiltinAdministratorsSid) == 0)
            {
                return false;
            }
        }
    }
    true
}

fn inspect(file: &File, directory: bool) -> Result<Stamp> {
    macro_rules! info {
        ($class:ident, $ty:ty) => {{
            let mut value = <$ty>::default();
            let size = u32::try_from(size_of::<$ty>())?;
            // SAFETY: Each file information class below is paired with its
            // exact fixed-size structure. file stays live across the query.
            if unsafe {
                GetFileInformationByHandleEx(
                    file.as_raw_handle(),
                    $class,
                    (&raw mut value).cast(),
                    size,
                )
            } == 0
            {
                return Err(io::Error::last_os_error().into());
            }
            value
        }};
    }
    let kind = info!(FileStandardInfo, FILE_STANDARD_INFO);
    ensure!(
        kind.Directory == directory
            && !kind.DeletePending
            && (directory || kind.NumberOfLinks == 1),
        "History entry changed type or has multiple links"
    );
    let id = info!(FileIdInfo, FILE_ID_INFO);
    let inode = u64::try_from(u128::from_le_bytes(id.FileId.Identifier))
        .context("History file ID exceeds the receipt format")?;
    ensure!(
        inode != 0 && id.VolumeSerialNumber != 0,
        "History identity unavailable"
    );
    let basic = info!(FileBasicInfo, FILE_BASIC_INFO);
    let (change, write) = (basic.ChangeTime, basic.LastWriteTime);
    ensure!(change > 0 && write > 0, "History timestamps unavailable");
    Ok(Stamp {
        device: id.VolumeSerialNumber,
        inode,
        len: u64::try_from(kind.EndOfFile)?,
        times: [
            change / 10_000_000,
            change % 10_000_000 * 100,
            write / 10_000_000,
            write % 10_000_000 * 100,
        ],
    })
}

pub(super) fn private_directory(path: &Path) -> Result<Stamp> {
    let file = foundation::metadata::open_without_named_streams(path)?;
    verify_owner(&file)?;
    inspect(&file, true)
}

pub(super) fn artifact_file(path: &Path) -> Result<File> {
    let file = foundation::metadata::open_without_named_streams(path)?;
    verify_owner(&file)?;
    stamp(&file)?;
    Ok(file)
}

pub(super) fn stamp(file: &File) -> Result<Stamp> {
    inspect(file, false)
}

pub(super) fn regular_at(path: &Path) -> Result<Stamp> {
    stamp(&artifact_file(path)?)
}
