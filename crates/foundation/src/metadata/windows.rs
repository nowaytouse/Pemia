//! Windows-specific metadata preservation

use crate::builder_base::ToolBuilder;
use std::io;
use std::path::Path;

fn acl_command(src: &Path, dst: &Path) -> std::process::Command {
    // A parent PowerShell Core can export incompatible modules to Windows
    // PowerShell. Use only the child shell's own modules for this ACL copy.
    // File names are data, never part of the PowerShell program text.
    let mut command = crate::tool_builders::PowershellBuilder::new()
        .command(concat!(
            "$ErrorActionPreference = 'Stop'; ",
            "$env:PSModulePath = $PSHOME + '\\Modules'; ",
            "Get-Acl -LiteralPath $env:PEMIA_ACL_SOURCE | ",
            "Set-Acl -LiteralPath $env:PEMIA_ACL_DESTINATION"
        ))
        .build();
    command
        .env("PEMIA_ACL_SOURCE", src)
        .env("PEMIA_ACL_DESTINATION", dst);
    command
}

pub(super) fn preserve_windows_attributes(src: &Path, dst: &Path) -> io::Result<()> {
    let mut failures = Vec::new();

    let failure = match acl_command(src, dst).output() {
        Ok(output) if output.status.success() => None,
        Ok(output) => Some(format!(
            "PowerShell ACL copy returned non-zero status for {}: {}",
            dst.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        )),
        Err(e) => Some(format!(
            "failed to launch PowerShell ACL copy for {}: {e}",
            dst.display()
        )),
    };
    if let Some(message) = failure {
        crate::media_conversion_gate::delivery_metadata_path_audit(
            "delivery_metadata_platform",
            dst,
            &message,
        );
        failures.push(message);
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

#[cfg(test)]
mod tests {
    #[test]
    fn acl_copy_scopes_modules_and_treats_names_as_data() -> std::io::Result<()> {
        let root = tempfile::tempdir()?;
        let src = root.path().join("源 '[1] $input.txt");
        let dst = root.path().join("目标 '[2] $output.txt");
        std::fs::write(&src, b"original")?;
        std::fs::write(&dst, b"delivery")?;
        let run = |path: &std::path::Path| {
            super::acl_command(path, &dst)
                .env("PSModulePath", root.path())
                .output()
        };
        assert!(run(&src)?.status.success());
        assert!(!run(&root.path().join("missing"))?.status.success());
        assert_eq!(std::fs::read(src)?, b"original");
        assert_eq!(std::fs::read(dst)?, b"delivery");
        Ok(())
    }
}
