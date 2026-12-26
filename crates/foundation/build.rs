fn main() -> Result<(), Box<dyn core::error::Error>> {
    // App revisions are stamped at packaging time. A Git ref is not a Rust input.
    for variable in ["DOCS_RS", "MFB_HOME_ROOT", "HOME", "SDKROOT"] {
        println!("cargo:rerun-if-env-changed={variable}");
    }
    println!("cargo:rustc-check-cfg=cfg(pemia_reference_image)");
    // Match libheif-sys's documentation-only build: no native linking or media I/O.
    if std::env::var_os("DOCS_RS").is_some() {
        return Ok(());
    }
    // The Rust bindings' API version is not the native library's security level.
    // Reject stale system/static libraries before any media-processing build.
    if std::env::var("CARGO_CFG_TARGET_OS")? != "windows" {
        pkg_config::Config::new()
            .atleast_version("1.23.5")
            .cargo_metadata(false)
            .probe("libheif")?;
    }
    if std::env::var("CARGO_CFG_TARGET_OS")? == "macos" {
        build_reference_probe()?;
    }
    // macOS Homebrew and Linker Workarounds
    if cfg!(target_os = "macos") {
        let manifest_dir = match std::env::var("CARGO_MANIFEST_DIR") {
            Ok(val) => val,
            Err(e) => return Err(Box::new(e)),
        };
        let Some(_workspace_root) = std::path::Path::new(&manifest_dir)
            .parent()
            .and_then(|path| path.parent())
        else {
            return Err(Box::from(
                "Could not find workspace root from manifest directory",
            ));
        };

        let home_root = std::env::var("MFB_HOME_ROOT")
            .map(std::path::PathBuf::from)
            .or_else(|_| std::env::var("HOME").map(|h| std::path::PathBuf::from(h).join(".pemia")))
            .unwrap_or_else(|_| std::env::temp_dir().join(".pemia"));
        let tmp_lib = home_root.join(".tmp_lib");
        if tmp_lib.exists() {
            println!("cargo:rustc-link-search=native={}", tmp_lib.display());
        }

        // Add standard Homebrew paths as fallback
        let homebrew_lib = if cfg!(target_arch = "aarch64") {
            "/opt/homebrew/lib"
        } else {
            "/usr/local/lib"
        };
        println!("cargo:rustc-link-search=native={homebrew_lib}");

        // Ensure we link to libc++ specifically on macOS
        println!("cargo:rustc-link-lib=c++");

        // Link to encoders that libheif might depend on
        println!("cargo:rustc-link-lib=x264");
        println!("cargo:rustc-link-lib=vvenc");
        println!("cargo:rustc-link-lib=vvdec");

        // Homebrew openh264 2.6.0 currently publishes `-lstdc++` in its
        // static pkg-config metadata even on Apple targets. Static libheif
        // consumes that metadata under `ci-static-build`; provide the
        // expected name as a private SDK stub without downgrading dependencies
        // or mutating the system/Homebrew installation.
        if std::env::var_os("CARGO_FEATURE_CI_STATIC_BUILD").is_some() {
            let sdk_root = if let Some(root) = std::env::var_os("SDKROOT") {
                std::path::PathBuf::from(root)
            } else {
                let output = std::process::Command::new("xcrun")
                    .args(["--sdk", "macosx", "--show-sdk-path"])
                    .output()?;
                if !output.status.success() {
                    return Err(Box::from(
                        "xcrun could not resolve the macOS SDK for the libstdc++ compatibility stub",
                    ));
                }
                std::path::PathBuf::from(String::from_utf8(output.stdout)?.trim())
            };
            let libcxx_stub = sdk_root.join("usr/lib/libc++.tbd");
            if !libcxx_stub.is_file() {
                return Err(Box::from(format!(
                    "macOS libc++ SDK stub is missing: {}",
                    libcxx_stub.display()
                )));
            }
            let out_dir = std::path::PathBuf::from(std::env::var_os("OUT_DIR").ok_or(
                "OUT_DIR is unavailable while preparing the libstdc++ compatibility stub",
            )?);
            let compatibility_stub = out_dir.join("libstdc++.tbd");
            std::fs::copy(&libcxx_stub, &compatibility_stub)?;
            println!("cargo:rustc-link-search=native={}", out_dir.display());
        }
    }
    Ok(())
}

// PHReferenceImageInfo has a Swift-only file API. Link one small local bridge
// so a batch does not need to launch a Swift process for every photograph.
fn build_reference_probe() -> Result<(), Box<dyn core::error::Error>> {
    use std::path::PathBuf;
    use std::process::Command;

    const SOURCE: &str = "src/image/reference_image.swift";
    println!("cargo:rerun-if-changed={SOURCE}");
    for key in ["DEVELOPER_DIR", "MACOSX_DEPLOYMENT_TARGET"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let sdk = std::env::var_os("SDKROOT").unwrap_or_else(|| "macosx".into());
    let xcrun = |args: &[&str]| -> Result<String, Box<dyn core::error::Error>> {
        let result = Command::new("/usr/bin/xcrun")
            .arg("--sdk")
            .arg(&sdk)
            .args(args)
            .output()?;
        if !result.status.success() {
            return Err(
                "Unable to resolve the macOS toolchain for Reference Image inspection".into(),
            );
        }
        Ok(String::from_utf8(result.stdout)?.trim().to_owned())
    };
    let version = xcrun(&["--show-sdk-version"])?;
    if version
        .split('.')
        .next()
        .ok_or("missing SDK version")?
        .parse::<u32>()?
        < 27
    {
        println!("cargo:warning=Apple Reference Image detection unavailable with SDK {version}");
        return Ok(());
    }
    let arch = match std::env::var("CARGO_CFG_TARGET_ARCH")?.as_str() {
        "aarch64" => "arm64",
        "x86_64" => "x86_64",
        _ => return Err("Unsupported macOS SDK architecture".into()),
    };
    let swiftc = PathBuf::from(xcrun(&["--find", "swiftc"])?);
    let runtime = swiftc
        .parent()
        .and_then(std::path::Path::parent)
        .ok_or("missing Swift toolchain directory")?
        .join("lib/swift/macosx");
    let sdk_root = PathBuf::from(xcrun(&["--show-sdk-path"])?);
    let out = PathBuf::from(std::env::var_os("OUT_DIR").ok_or("missing Cargo output directory")?);
    let minimum = std::env::var("MACOSX_DEPLOYMENT_TARGET").unwrap_or_else(|_| "11.0".into());
    let status = Command::new(swiftc)
        .args([
            "-parse-as-library",
            "-emit-library",
            "-static",
            "-O",
            "-module-name",
            "PemiaReference",
            "-target",
            &format!("{arch}-apple-macosx{minimum}"),
            "-sdk",
        ])
        .arg(&sdk_root)
        .arg("-module-cache-path")
        .arg(out.join("modules"))
        .arg(SOURCE)
        .arg("-o")
        .arg(out.join("libPemiaReference.a"))
        .status()?;
    if !status.success() {
        return Err("Failed to build the local Apple Reference Image probe".into());
    }
    for dir in [&out, &sdk_root.join("usr/lib/swift"), &runtime] {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    println!("cargo:rustc-link-lib=static=PemiaReference");
    println!("cargo:rustc-cfg=pemia_reference_image");
    Ok(())
}
