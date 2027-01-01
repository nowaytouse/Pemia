//! Filesystem identity saved across application runs.
use std::{io, path::Path};

/// Keep legacy numeric observations readable. Never infer a UUID for an old record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum Volume {
    Device(u64),
    #[cfg(target_os = "macos")]
    Mac {
        device: u64,
        uuid: [u8; 16],
    },
}

impl Volume {
    /// Require the UUID lookup to refer to the same node as the caller's observation.
    pub fn observe(path: &Path, device: u64, inode: u64) -> io::Result<Self> {
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::fs::MetadataExt;
            let uuid = volume_uuid(path).map_err(io::Error::other)?;
            let current = std::fs::symlink_metadata(path)?;
            if current.dev() != device || current.ino() != inode {
                return Err(io::Error::other(
                    "file changed during volume identification",
                ));
            }
            Ok(Self::Mac { device, uuid })
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (path, inode);
            Ok(Self::Device(device))
        }
    }

    #[must_use]
    pub const fn device(self) -> u64 {
        match self {
            Self::Device(device) => device,
            #[cfg(target_os = "macos")]
            Self::Mac { device, .. } => device,
        }
    }

    /// Direction matters. A new receipt must never fall back to the device number.
    #[must_use]
    pub fn matches(self, observed: Self) -> bool {
        match self {
            Self::Device(device) => device == observed.device(),
            #[cfg(target_os = "macos")]
            Self::Mac { uuid, .. } => {
                uuid != [0; 16]
                    && matches!(observed, Self::Mac { uuid: other, .. } if uuid == other)
            }
        }
    }
}

// Darwin's st_dev is a mount number and can change across boots. Keep using
// it for live descriptor checks, but bind persistent receipts to the volume.
#[cfg(target_os = "macos")]
pub(crate) fn volume_uuid(path: &std::path::Path) -> anyhow::Result<[u8; 16]> {
    use anyhow::{Context, ensure};
    let path = std::ffi::CString::new(path.as_os_str().as_encoded_bytes())?;
    let mut attrs = libc::attrlist {
        bitmapcount: libc::ATTR_BIT_MAP_COUNT,
        reserved: 0,
        commonattr: 0,
        volattr: libc::ATTR_VOL_INFO | libc::ATTR_VOL_UUID,
        dirattr: 0,
        fileattr: 0,
        forkattr: 0,
    };
    // getattrlist packs a native u32 length followed by the 16 UUID bytes.
    let mut buffer = [0_u8; 20];
    // SAFETY: the NUL-terminated path, attribute list and output buffer remain
    // valid for the call, and the length is the exact writable buffer size.
    let status = unsafe {
        libc::getattrlist(
            path.as_ptr(),
            std::ptr::from_mut(&mut attrs).cast(),
            buffer.as_mut_ptr().cast(),
            buffer.len(),
            libc::FSOPT_NOFOLLOW,
        )
    };
    if status != 0 {
        return Err(std::io::Error::last_os_error()).context("Read volume identity");
    }
    let uuid: [u8; 16] = buffer[4..].try_into()?;
    ensure!(
        u32::from_ne_bytes(buffer[..4].try_into()?) == 20 && uuid != [0; 16],
        "Missing volume identity; state retained"
    );
    Ok(uuid)
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn remount_is_distinct_from_replacement_and_legacy_evidence() -> anyhow::Result<()> {
        let saved = Volume::Mac {
            device: 12,
            uuid: [1; 16],
        };
        let legacy = serde_json::from_str::<Volume>("12")?;
        let current = Volume::Mac {
            device: 45,
            uuid: [1; 16],
        };
        let disk = serde_json::from_str::<Volume>(&serde_json::to_string(&saved)?)?;
        assert!(disk.matches(current));
        assert!(!disk.matches(Volume::Mac {
            device: 12,
            uuid: [2; 16]
        }));
        assert!(legacy.matches(saved));
        assert!(!legacy.matches(current));
        assert!(!disk.matches(legacy));
        Ok(())
    }
}
