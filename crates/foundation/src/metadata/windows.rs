//! Windows-specific metadata preservation

use crate::builder_base::ToolBuilder;
use std::io;
use std::path::Path;

pub(super) fn preserve_windows_attributes(src: &Path, dst: &Path) -> io::Result<()> {
    let mut failures = Vec::new();

    // ACL via PowerShell
    if which::which("powershell").is_ok() {
        let ps_script = format!(
            "Get-Acl -LiteralPath '{}' | Set-Acl -LiteralPath '{}'",
            src.to_string_lossy().replace('\'', "''"),
            dst.to_string_lossy().replace('\'', "''")
        );
        match crate::tool_builders::PowershellBuilder::new()
            .command(&ps_script)
            .build()
            .output()
        {
            Ok(output) if !output.status.success() => {
                crate::media_conversion_gate::delivery_metadata_path_audit(
                    "delivery_metadata_platform",
                    dst,
                    format!(
                        "PowerShell ACL copy returned non-zero status for {path}: {err}",
                        path = dst.display(),
                        err = String::from_utf8_lossy(&output.stderr).trim()
                    ),
                );
                failures.push(format!(
                    "PowerShell ACL copy returned non-zero status for {}: {}",
                    dst.display(),
                    String::from_utf8_lossy(&output.stderr).trim()
                ));
            }
            Err(e) => {
                crate::media_conversion_gate::delivery_metadata_path_audit(
                    "delivery_metadata_platform",
                    dst,
                    format!(
                        "Failed to launch PowerShell ACL copy for {path}: {e}",
                        path = dst.display()
                    ),
                );
                failures.push(format!(
                    "failed to launch PowerShell ACL copy for {}: {e}",
                    dst.display()
                ));
            }
            _ => {}
        }
    }

    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        match std::fs::metadata(src) {
            Ok(meta) => {
                let file_attrs = meta.file_attributes();
                let is_hidden = (file_attrs & 0x2) != 0;
                let is_system = (file_attrs & 0x4) != 0;
                let mut cmd = crate::tool_builders::AttribBuilder::new();
                if is_hidden {
                    cmd.arg("+h");
                }
                if is_system {
                    cmd.arg("+s");
                }
                cmd.arg(dst);
                match cmd.build().output() {
                    Ok(output) if !output.status.success() => {
                        crate::media_conversion_gate::delivery_metadata_path_audit(
                            "delivery_metadata",
                            dst,
                            format!(
                                "attrib returned non-zero status for {path}: {err}",
                                path = dst.display(),
                                err = String::from_utf8_lossy(&output.stderr).trim()
                            ),
                        );
                        failures.push(format!(
                            "attrib returned non-zero status for {}: {}",
                            dst.display(),
                            String::from_utf8_lossy(&output.stderr).trim()
                        ));
                    }
                    Err(e) => {
                        crate::media_conversion_gate::delivery_metadata_path_audit(
                            "delivery_metadata",
                            dst,
                            format!(
                                "Failed to launch attrib for {path}: {e}",
                                path = dst.display()
                            ),
                        );
                        failures.push(format!(
                            "failed to launch attrib for {}: {e}",
                            dst.display()
                        ));
                    }
                    _ => {}
                }
            }
            Err(e) => {
                crate::media_conversion_gate::delivery_metadata_path_audit(
                    "delivery_metadata",
                    src,
                    format!(
                        "Failed to read Windows source file attributes for {path}: {e}",
                        path = src.display()
                    ),
                );
                failures.push(format!(
                    "failed to read Windows source file attributes from {}: {e}",
                    src.display()
                ));
            }
        }
    }

    if failures.is_empty() {
        Ok(())
    } else {
        Err(io::Error::other(failures.join("; ")))
    }
}
