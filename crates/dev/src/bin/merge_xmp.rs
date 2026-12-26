//! Rust XMP sidecar merge utility.
//!
//! Scans a file or directory for `.xmp` sidecars, pairs each sidecar with an
//! adjacent media file by unique stem or full name. JXL containers receive an
//! append-only XMP overlay with reconstruction-state verification; other
//! supported media delegate metadata writing to `exiftool`.
//!
//! Reuses the core library implementation from `foundation::xmp_merger`.

use anyhow::{Context, Result, bail};
use clap::Parser;
use dev::infra::ui_tokens::pick_symbol;
use foundation::xmp_merger::{Config as XmpMergerConfig, LogLevel, OverwriteMode, XmpMerger};
#[cfg(test)]
use std::fs;
use std::path::{Path, PathBuf};

// ── CLI ──────────────────────────────────────────────────────────────────────

#[derive(Parser, Debug)]
#[command(
    name = "merge_xmp",
    version,
    about = "Merge adjacent XMP sidecars (JXL overlay/reconstruction-safe; timestamp-safe)"
)]
struct Args {
    #[arg(value_name = "FILE_OR_DIR")]
    target: PathBuf,

    /// Delete sidecar after verified merge (default: delete on success,
    /// matching py behaviour)
    #[arg(long, default_value = "true", action = clap::ArgAction::Set)]
    delete_sidecar: bool,

    /// Print planned merges without writing metadata
    #[arg(long)]
    dry_run: bool,

    /// Verbose output
    #[arg(long, short = 'v')]
    verbose: bool,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct MergeSummary {
    planned: usize,
    merged: usize,
    skipped: usize,
    failed: usize,
}

// ── top-level ────────────────────────────────────────────────────────────────

fn merge_target(target: &Path, args: &Args) -> Result<MergeSummary> {
    let config = XmpMergerConfig {
        delete_xmp_after_merge: args.delete_sidecar && !args.dry_run,
        overwrite_mode: OverwriteMode::Original,
        preserve_timestamps: true,
        log_level: if args.verbose {
            LogLevel::Verbose
        } else {
            LogLevel::Quiet
        },
    };
    let merger = XmpMerger::new(config);

    let xmps = if target.is_file() {
        if !target
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("xmp"))
        {
            bail!("Target file is not an XMP file: {}", target.display());
        }
        vec![target.to_path_buf()]
    } else {
        merger.find_xmp_files(target)?
    };

    if xmps.is_empty() {
        println!("No .xmp files found in target.");
        return Ok(MergeSummary::default());
    }

    println!(
        "Found {} XMP file(s). Checking adjacent media names...\n",
        xmps.len()
    );

    let mut summary = MergeSummary::default();
    for xmp in &xmps {
        // Processing owns selection, staging and revalidation before cleanup.
        // Keep the read-only planner independent of the mutation path.
        let (media_path, strategy) = if args.dry_run {
            match merger.plan_xmp(xmp) {
                Ok(res) => res,
                Err(err) => {
                    summary.failed += 1;
                    eprintln!(
                        "  {} Error matching {}: {err}",
                        pick_symbol("❌", "[ERROR]"),
                        xmp.display()
                    );
                    continue;
                }
            }
        } else {
            let result = merger.process_xmp(xmp);
            if !result.success && (result.media_path.is_some() || result.match_strategy.is_none()) {
                summary.failed += 1;
                eprintln!(
                    "  {} Failed {}: {}",
                    pick_symbol("❌", "[ERROR]"),
                    xmp.display(),
                    result.message
                );
                continue;
            }
            (result.media_path, result.match_strategy.unwrap_or_default())
        };
        let sidecar_name = xmp.file_name().unwrap_or_default().to_string_lossy();

        if let Some(media) = media_path {
            let media_name = media.file_name().unwrap_or_default().to_string_lossy();

            if args.verbose {
                println!(
                    "  {} Merge [{}]: {} → {}",
                    pick_symbol("🔗", "[MERGE]"),
                    strategy,
                    sidecar_name,
                    media_name
                );
            } else {
                println!("  Merge [{}]: {} → {}", strategy, sidecar_name, media_name);
            }

            if args.dry_run {
                summary.planned += 1;
            } else {
                println!("  {} Success (XMP merged)", pick_symbol("✅", "[OK]"));
                summary.merged += 1;
            }
        } else {
            summary.skipped += 1;
            println!(
                "  {} Skipped (no match): {}",
                pick_symbol("⚠️", "[WARN]"),
                sidecar_name
            );
        }
    }
    Ok(summary)
}

fn main() -> Result<()> {
    foundation::init_ghost_mode().context("initialize ghost mode")?;
    let args = Args::parse();

    let _production_lease = if args.dry_run {
        None
    } else {
        Some(foundation::infra::production_lock::acquire_production_lease()?)
    };

    println!();
    println!("Pemia XMP Merger");
    if args.dry_run {
        println!(
            "Preview only. No files will change. Final preservation checks run during the merge."
        );
    }
    println!("Target: {}", args.target.display());
    println!();

    let summary = merge_target(&args.target, &args)?;

    println!("\nSummary:");
    if args.dry_run {
        println!("  planned: {}", summary.planned);
    }
    println!("  merged : {}", summary.merged);
    println!("  skipped: {}", summary.skipped);
    println!("  failed : {}", summary.failed);

    if summary.failed > 0 || summary.skipped > 0 {
        std::process::exit(1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_merge_target_dry_run_success() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let xmp_path = temp.path().join("img.jpg.xmp");
        let media_path = temp.path().join("img.jpg");

        // Only the marker structure is inspected when planning a merge.
        let jfif = b"\xff\xd8\xff\xe0\x00\x10JFIF\0\x01\x01\0\0\x01\0\x01\0\0\xff\xd9";
        fs::write(&xmp_path, b"<metadata/>")?;
        fs::write(&media_path, jfif)?;

        let args = Args {
            target: temp.path().to_path_buf(),
            delete_sidecar: true,
            dry_run: true,
            verbose: true,
        };

        let summary = merge_target(temp.path(), &args)?;
        assert_eq!(summary.planned, 1);
        assert_eq!(summary.merged, 0);
        assert_eq!(summary.skipped, 0);
        assert_eq!(summary.failed, 0);

        assert_eq!(fs::read(&media_path)?, jfif);
        assert_eq!(fs::read(&xmp_path)?, b"<metadata/>");

        let packet =
            br#"<item xmlns:src="http://purl.org/dc/terms/" src:provenance="urn:example"/>"#;
        fs::write(&xmp_path, packet)?;
        for dry_run in [true, false] {
            let mut args = Args {
                target: temp.path().to_path_buf(),
                delete_sidecar: true,
                dry_run,
                verbose: false,
            };
            for delete in [true, false] {
                args.delete_sidecar = delete;
                let result = merge_target(&xmp_path, &args)?;
                assert_eq!((result.failed, result.merged, result.skipped), (1, 0, 0));
                assert_eq!(fs::read(&xmp_path)?, packet);
                assert_eq!(fs::read(&media_path)?, jfif);
            }
        }
        Ok(())
    }

    #[test]
    fn preview_rejects_unsupported_standalone_gif_writer() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let xmp = temp.path().join("still.xmp");
        let media = temp.path().join("still.gif");
        let single_pixel =
            b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xff\xff\xff,\0\0\0\0\x01\0\x01\0\0\x02\x02D\x01\0;";
        fs::write(&media, single_pixel)?;
        fs::write(&xmp, "<metadata/>")?;
        for dry_run in [true, false] {
            let args = Args {
                target: xmp.clone(),
                dry_run,
                delete_sidecar: true,
                verbose: false,
            };
            let result = merge_target(&xmp, &args)?;
            assert_eq!((result.failed, result.merged, result.skipped), (1, 0, 0));
            assert_eq!(fs::read(&media)?, single_pixel);
            assert_eq!(fs::read(&xmp)?, b"<metadata/>");
        }
        Ok(())
    }

    #[test]
    fn test_merge_target_no_match() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let xmp_path = temp.path().join("img.jpg.xmp");

        fs::write(&xmp_path, b"xmp_content")?;

        let args = Args {
            target: temp.path().to_path_buf(),
            delete_sidecar: true,
            dry_run: false,
            verbose: false,
        };

        let summary = merge_target(temp.path(), &args)?;
        assert_eq!(summary.merged, 0);
        assert_eq!(summary.skipped, 1);
        assert_eq!(summary.failed, 0);
        Ok(())
    }
}
