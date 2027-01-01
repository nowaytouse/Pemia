//! Private GUI worker for media processing, verification and session archival.

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use dev::app::session::{AppSession, RunContext, processor_history_counts};
use dev::app::worker::{CollectedChildError, LaunchCommand, WorkerAdmissionStopped, WorkerSession};
use dev::infra::drag_drop::{
    ContentScan, FastImgIndependentVerificationUnavailable, IntegrityUnavailableReason,
    OutputCleanupOutcome, OutputCleanupReceipt, PhotosQuarantineBlocked, ProcessingFilter,
    ScanRoute, acquire_global_lock, build_size_comparison_summary,
    delete_fast_img_shortest_path_output_dir, exact_fast_img_photos_cleanup_recovery,
    fast_img_cleanup_checkpoint_digest, fast_img_partial_cleanup_verified,
    fast_img_partial_delivery_presentation, fast_img_retained_file_names,
    fast_img_retained_only_verified, fast_img_session_size_metrics,
    observe_historical_fast_img_outputs, recover_fast_img_shortest_path_output_dir,
    run_unified_verification, safety_check, scan_content_with_progress, sync_non_media_files,
};
use dev::infra::elapsed_spinner::{print_elapsed, update_terminal_title};
use dev::infra::fastmode_paths::{build_fast_img_command, build_fast_img_restore_command};
use dev::infra::process_stream::ProcessorStats;
use dev::infra::rich_panel::{
    CompletedWithFileFailures, PipelineSummary, RuntimeDashboard, draw_banner, draw_separator,
    print_pipeline_failure_panel, print_runtime_panel, print_summary_report,
};
use dev::infra::signal_handlers::install_signal_handlers;

use dev::infra::ui_tokens::pick_symbol;
use dev::infra::watch_mode::{is_watch_trigger_ext, watch_directory_with_debounce};

use dev::infra::system_checks::{
    check_destination_volumes, check_system_resources, minimum_free_disk_bytes,
    needs_destination_gate, output_resource_check_dir, probe_system_snapshot,
};
use dev::media::scope::format_bytes;

use dev::media::scope::{
    INVENTORY_REJECTED_PREFIX, InventoryRejection, PIPELINE_IMAGE, PIPELINE_VIDEO,
    WORKER_FILE_REJECTED, classify_media_owner, extract_routed_video_paths_from_audit,
    report_handoff_preserve_gaps_from_paths,
};
use foundation::BatchErrorMode;
use foundation::batch::history_source_set::HISTORY_SOURCE_SET_EVENT;
use foundation::infra::runtime_config::{FallbackPolicy, ToolPolicy, VidCodec};
use foundation::process_lock::DirLock;
use std::collections::BTreeSet;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

const DRAG_DROP_CHILD_ULTIMATE: bool = true;
const DRAG_DROP_CHILD_VERBOSE: bool = true;

#[derive(Clone, Debug, PartialEq, Eq, ValueEnum)]
enum LaunchMode {
    Auto,
    Images,
    Videos,
    FastImg,
    #[value(name = "audit-photos-jxl")]
    RestoreJpeg,
    FastVid,
    Collect,
    Compare,
    MergeXmp,
    IcloudImport,
    Diagnostic,
    CacheClean,
    DatabaseManager,
}

#[derive(Parser, Debug, Clone)]
#[command(
    name = "drag_and_drop_processor",
    version,
    about = "Pemia private desktop processing worker"
)]
struct Args {
    #[arg(value_name = "INPUT")]
    inputs: Vec<PathBuf>,

    #[arg(long, value_enum, default_value_t = LaunchMode::Auto)]
    mode: LaunchMode,

    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Backup folder or Photos library used by recovery collection/comparison.
    #[arg(long, value_name = "PATH")]
    backup: Option<PathBuf>,

    #[arg(long = "gui-archive", hide = true)]
    archive: bool,

    /// Import Fast IMG output or Fast VID originals into Photos. Local Fast VID keeps originals in place.
    #[arg(long = "shortest-path")]
    shortest_path: bool,

    /// Delete source files after verified delivery.
    #[arg(long = "delete-source")]
    delete_source: bool,

    #[arg(long, conflicts_with = "no_resume")]
    retry: bool,

    /// Create or continue an isolated attempt containing only retained failures.
    #[arg(long, conflicts_with_all = ["retry", "resume", "no_resume", "watch"])]
    retry_failed: bool,

    /// Explicit completed task to use as the failed-only retry parent.
    #[arg(long, value_name = "WORKING_COPY", requires = "retry_failed")]
    retry_failed_parent: Option<PathBuf>,

    #[arg(
        long,
        hide = true,
        requires_all = ["retry", "output"],
        conflicts_with_all = ["retry_failed", "resume", "dry_run", "watch", "in_place", "force"]
    )]
    recover_photos_cleanup: bool,

    #[arg(short, long)]
    force: bool,

    #[arg(long)]
    dry_run: bool,

    /// Print a read-only routing plan or a checkpoint preview. Local GIF inspection uses --dry-run.
    /// Does not create sessions, outputs, locks, or launch processing workers.
    #[arg(long, conflicts_with_all = ["dry_run", "watch"])]
    plan_json: bool,

    /// Validate the GUI selection and preview its first public destination without writing.
    #[arg(long, hide = true, requires = "plan_json", conflicts_with_all = [
        "inspector_view", "inspect_saved_photos", "inspect_failed_inputs", "recover_photos_cleanup",
    ])]
    delivery_preview: bool,

    /// Use the bounded report consumed by the standard native routing inspector.
    #[arg(long, hide = true, requires = "plan_json")]
    inspector_view: bool,

    /// Explicitly inspect this saved Photos task's originals from the manual preview.
    #[arg(long, hide = true, value_name = "SAVED_OUTPUT", requires_all = ["plan_json", "shortest_path"])]
    inspect_saved_photos: Option<PathBuf>,

    /// Check current failed sources and companions without reserving their retry.
    #[arg(long, hide = true, requires_all = ["plan_json", "retry_failed_parent"], conflicts_with = "inspect_saved_photos")]
    inspect_failed_inputs: bool,

    /// Update old Fast IMG recovery records without processing media or opening Photos.
    #[arg(long, conflicts_with_all = [
        "plan_json", "dry_run", "watch", "output", "backup", "archive", "shortest_path",
        "retry", "retry_failed", "resume", "no_resume", "in_place", "base_dir",
        "photos_album_id", "photos_folder_id"
    ])]
    migrate_fast_img_state: bool,

    #[arg(long)]
    plain: bool,

    #[arg(long, conflicts_with = "no_resume")]
    resume: bool,

    /// Explicitly discard saved conversion state and start a fresh run.
    #[arg(long, conflicts_with = "resume")]
    no_resume: bool,

    #[arg(long = "gui-exploration", hide = true, require_equals = true)]
    ultimate: Option<bool>,

    #[arg(long)]
    in_place: bool,

    #[arg(short, long)]
    verbose: bool,

    #[arg(long)]
    base_dir: Option<PathBuf>,

    /// Watch input directory for new media (debounced re-run)
    #[arg(long)]
    watch: bool,

    /// Only process static images (maps to `--mode images`)
    #[arg(long, conflicts_with = "videos_only")]
    images_only: bool,

    /// Only process videos/animated media (maps to `--mode videos`)
    #[arg(long, conflicts_with = "images_only")]
    pub videos_only: bool,

    #[arg(long)]
    pub strategy: Option<String>,

    /// Image runtime JSON overlay; the file is not modified.
    #[arg(long, value_name = "PATH")]
    img_config: Option<PathBuf>,
    /// Video runtime JSON overlay; the file is not modified.
    #[arg(long, value_name = "PATH")]
    vid_config: Option<PathBuf>,
    /// Image/Fast IMG tool override, NAME=/absolute/path; may be repeated.
    #[arg(long = "img-tool", value_parser = foundation::runtime_config::parse_tool_override)]
    img_tools: Vec<(String, PathBuf)>,
    /// Standard VID tool override, NAME=/absolute/path; may be repeated.
    #[arg(long = "vid-tool", value_parser = foundation::runtime_config::parse_tool_override)]
    vid_tools: Vec<(String, PathBuf)>,
    #[command(flatten)]
    performance: foundation::runtime_config::PerformanceArgs,
    #[command(flatten)]
    cache: foundation::runtime_config::cache_args::CacheArgs,

    /// Advanced IMG only. Permit supported compatibility retries or repairs.
    #[arg(long, value_enum)]
    img_fallback_policy: Option<FallbackPolicy>,

    /// Advanced IMG only. Permit alternative encoders independently of repair permission.
    #[arg(long, value_enum)]
    img_tool_policy: Option<ToolPolicy>,

    /// Upper effort for adaptive reversible JPEG comparison, from 2 through 11.
    #[arg(long, value_parser = clap::value_parser!(u8).range(2..=11))]
    img_jpeg_effort: Option<u8>,
    /// JPEG search: adaptive compares E1 through its ceiling, full compares all E1..E11.
    #[arg(long, value_enum)]
    img_jpeg_effort_search: Option<foundation::runtime_config::JpegEffortSearch>,

    /// Pixel JXL fidelity bound: 0 requires exact output, positive values cap eligible search.
    #[arg(long, value_parser = foundation::infra::runtime_config::parse_jxl_distance)]
    img_jxl_distance: Option<f32>,

    /// Optional upper effort for direct pixel JXL exploration, from 2 through 10 (default E10).
    #[arg(long, value_parser = foundation::infra::runtime_config::parse_direct_jxl_effort)]
    img_jxl_effort: Option<u8>,
    #[arg(long, value_enum)]
    img_jxl_effort_search: Option<foundation::runtime_config::EffortSearch>,
    #[arg(long, value_enum)]
    img_quality_search: Option<foundation::runtime_config::QualitySearch>,
    /// Encoder speed for final Fast IMG AVIF quality comparison, from 0 through 10.
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=10))]
    img_avif_speed: Option<u8>,

    /// Advanced IMG compatibility preference. Quality heuristics remain disabled.
    #[arg(long, num_args = 1, require_equals = true)]
    img_quality_heuristic: Option<bool>,

    /// Advanced IMG compatibility preference. Quality database lookups remain frozen.
    #[arg(long, num_args = 1, require_equals = true)]
    img_allow_database: Option<bool>,
    /// Enable the configured image growth budget.
    #[arg(long, num_args = 1, require_equals = true)]
    img_allow_size_tolerance: Option<bool>,
    /// Image growth budget in bytes. Setting a budget alone keeps growth disabled.
    #[arg(long)]
    img_size_tolerance_bytes: Option<u64>,

    #[command(flatten)]
    photos: foundation::infra::runtime_config::photos_args::PhotosArgs,

    /// Pin and verify the external tools used by image processing.
    #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    external_tool_snapshot: Option<bool>,
    #[arg(long, num_args = 1, require_equals = true, hide = true)]
    merge_xmp: Option<bool>,
    #[arg(long, num_args = 1, require_equals = true, hide = true)]
    prefer_mov: Option<bool>,
    #[arg(long, num_args = 1, require_equals = true, hide = true)]
    special_media: Option<bool>,

    /// Standard image batch policy; FastImg retains its checkpointed handling.
    #[arg(long, value_enum)]
    img_error_mode: Option<BatchErrorMode>,

    /// Standard video batch policy; not applicable to Fast VID originals.
    #[arg(long, value_enum)]
    vid_error_mode: Option<BatchErrorMode>,

    /// Standard video codec; AV1 explicitly disables Apple compatibility.
    #[arg(long, value_enum)]
    vid_codec: Option<VidCodec>,

    /// Standard VID only: override full quality verification for long videos.
    #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    vid_force_ms_ssim_long: Option<bool>,

    /// Restrict the Photos JXL audit to one native album UUID.
    #[arg(long, conflicts_with = "photos_folder_id")]
    photos_album_id: Option<String>,

    /// Restrict the Photos JXL audit to one native folder UUID.
    #[arg(long, conflicts_with = "photos_album_id")]
    photos_folder_id: Option<String>,
}

fn resolve_runtime_root() -> Result<PathBuf> {
    if let Some(bundle) = app_bundle_root() {
        return Ok(bundle);
    }
    project_root()
}

fn app_bundle_root() -> Option<PathBuf> {
    let exe = match std::env::current_exe() {
        Ok(path) => path,
        Err(err) => {
            eprintln!(
                "{} current_exe lookup failed while resolving app bundle root: {err}",
                pick_symbol("⚠️", "[WARN]")
            );
            return None;
        }
    };
    #[allow(unused_variables)]
    let exe_dir = exe.parent()?;
    #[cfg(target_os = "macos")]
    {
        let exe_dir_name = exe_dir.file_name().and_then(|n| n.to_str());
        if exe_dir_name == Some("Resources") || exe_dir_name == Some("MacOS") {
            return Some(exe_dir.to_path_buf());
        }
    }
    None
}

fn is_app_bundle_resource_root(root: &Path) -> bool {
    #[cfg(target_os = "macos")]
    {
        let name = root.file_name().and_then(|n| n.to_str());
        matches!(name, Some("Resources" | "MacOS"))
            && root.parent().is_some_and(|parent| {
                parent.file_name().and_then(|n| n.to_str()) == Some("Contents")
            })
            && root
                .parent()
                .and_then(|contents| contents.parent())
                .is_some_and(|bundle| bundle.extension().and_then(|e| e.to_str()) == Some("app"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = root;
        false
    }
}

fn project_root() -> Result<PathBuf> {
    let exe = match std::env::current_exe() {
        Ok(path) => path,
        Err(err) => {
            bail!("cannot locate Modern Format Boost workspace: current_exe failed: {err}")
        }
    };

    if let Some(mut dir) = exe.parent() {
        for _ in 0..3 {
            if dir.join("Cargo.toml").is_file() && dir.join("crates").is_dir() {
                return Ok(dir.to_path_buf());
            }
            dir = match dir.parent() {
                Some(parent) => parent,
                None => break,
            };
        }
    }

    // Fallback to cwd search
    let cwd = std::env::current_dir().context("read current directory")?;
    let mut dir = cwd.as_path();
    loop {
        if dir.join("Cargo.toml").is_file() && dir.join("crates").is_dir() {
            return Ok(dir.to_path_buf());
        }
        let Some(parent) = dir.parent() else {
            break;
        };
        dir = parent;
    }
    bail!("cannot locate Pemia workspace root from {}", cwd.display())
}

fn workspace_profile(project_root: &Path, executable: &Path) -> &'static str {
    if executable
        .parent()
        .is_some_and(|dir| dir == project_root.join("target/debug"))
    {
        "debug"
    } else {
        "release"
    }
}

fn worker_profile(project_root: &Path) -> &'static str {
    std::env::current_exe().map_or("release", |exe| workspace_profile(project_root, &exe))
}

fn cli_binary(project_root: &Path, name: &str) -> PathBuf {
    #[cfg(windows)]
    let name = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    if is_app_bundle_resource_root(project_root) {
        // When running from an app bundle, binaries are packaged alongside the
        // executable.
        project_root.join(name)
    } else {
        project_root
            .join("target")
            .join(worker_profile(project_root))
            .join(name)
    }
}

fn adjacent_output(input: &Path, suffix: &str) -> PathBuf {
    let name = input
        .file_name()
        .unwrap_or_else(|| std::ffi::OsStr::new("output"))
        .to_string_lossy();
    let parent = input.parent().unwrap_or_else(|| Path::new("."));
    parent.join(format!("{name}_{suffix}"))
}

fn unique_adjacent_output(input: &Path, suffix: &str) -> PathBuf {
    let base = adjacent_output(input, suffix);
    let mut candidate = base;
    let mut count = 2;
    while candidate.exists() {
        candidate = adjacent_output(input, &format!("{suffix}_{count}"));
        count += 1;
    }
    candidate
}

const fn mode_needs_img_vid_binaries(mode: &LaunchMode) -> bool {
    matches!(
        mode,
        LaunchMode::Auto
            | LaunchMode::Images
            | LaunchMode::Videos
            | LaunchMode::FastImg
            | LaunchMode::RestoreJpeg
            | LaunchMode::FastVid
    )
}

const fn mode_needs_db_health(mode: &LaunchMode) -> bool {
    match mode {
        LaunchMode::Auto | LaunchMode::Videos => true,
        // img resolves JSON, environment and explicit flags before its own database setup.
        // A launcher-only environment probe cannot determine the effective image policy.
        LaunchMode::Images
        | LaunchMode::FastImg
        | LaunchMode::RestoreJpeg
        | LaunchMode::FastVid
        | LaunchMode::Collect
        | LaunchMode::Compare
        | LaunchMode::MergeXmp
        | LaunchMode::IcloudImport
        | LaunchMode::Diagnostic
        | LaunchMode::CacheClean
        | LaunchMode::DatabaseManager => false,
    }
}

// ── safety checks (ported from drag_and_drop_processor.py) ──────────────────

fn drag_drop_error_should_abort(mode: BatchErrorMode, error: &anyhow::Error) -> bool {
    mode.should_abort_error(error)
}

fn read_optional_text_file(path: &Path) -> Option<String> {
    match fs::read_to_string(path) {
        Ok(text) => Some(text),
        Err(err) if err.kind() == io::ErrorKind::NotFound => None,
        Err(err) => {
            eprintln!(
                "[DRAG] optional env read failed ({}): {err}",
                path.display()
            );
            None
        }
    }
}

/// Load the local environment once, before runtime resolution and worker threads.
///
/// Uses `serde_json` for robust JSON parsing — the previous hand-rolled
/// `split(',')` approach silently mishandled values containing commas (e.g.
/// `PostgreSQL` multi-host connection strings).
fn load_local_env() -> Result<()> {
    let conf_dir = foundation::process_lock::configuration_bootstrap_root()?;
    // JSON source (preferred)
    let json_path = conf_dir.join("local_env.json");
    if json_path.is_file() {
        if let Some(content) = read_optional_text_file(&json_path) {
            match serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(&content) {
                Ok(map) => {
                    for (key, val) in &map {
                        if key.is_empty() {
                            continue;
                        }
                        // Coerce all scalar types to strings, matching Python behaviour.
                        let str_val = match val {
                            serde_json::Value::String(s) => s.clone(),
                            other => other.to_string(),
                        };
                        // SAFETY: single-threaded startup; no concurrent env reads.
                        unsafe { std::env::set_var(key, &str_val) };
                    }
                }
                Err(err) => {
                    eprintln!(
                        "{} local_env.json parse error (skipping): {err}",
                        pick_symbol("⚠️", "[WARN]")
                    );
                }
            }
        }
        return Ok(()); // JSON wins; skip .sh fallback
    }

    // Shell fallback: `export KEY="VALUE"`
    let sh_path = conf_dir.join("local_env.sh");
    if sh_path.is_file()
        && let Some(content) = read_optional_text_file(&sh_path)
    {
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') || !line.contains("export ") {
                continue;
            }
            let stripped = line.replacen("export ", "", 1);
            let parts: Vec<&str> = stripped.splitn(2, '=').collect();
            if parts.len() == 2 {
                let key = parts[0].trim();
                let val = parts[1].trim().trim_matches('"').trim_matches('\'');
                if !key.is_empty() {
                    // SAFETY: single-threaded startup; no concurrent env reads.
                    unsafe { std::env::set_var(key, val) };
                }
            }
        }
    }
    Ok(())
}

/// Call `img db-health` and fail-fast with a helpful error if `PostgreSQL` is
/// unreachable.  Mirrors `verify_database_mandatory()` in the Python impl.
fn verify_database_mandatory(project_root: &Path) -> Result<()> {
    let img_bin = cli_binary(project_root, "img");
    if !img_bin.is_file() {
        // Binary absent — skip; ensure_tools_ready will handle the build.
        return Ok(());
    }
    let out = Command::new(&img_bin)
        .arg("db-health")
        .output()
        .context("run img db-health")?;
    if !out.status.success() {
        let diag = String::from_utf8_lossy(&out.stderr);
        let diag = if diag.trim().is_empty() {
            String::from_utf8_lossy(&out.stdout).into_owned()
        } else {
            diag.into_owned()
        };
        eprintln!();
        eprintln!(
            "{} MANDATORY DATABASE CONNECTION FAILED",
            pick_symbol("❌", "[ERROR]")
        );
        eprintln!("  Pemia requires a PostgreSQL backend for full forensic accuracy.");
        eprintln!();
        eprintln!("  HOW TO FIX:");
        eprintln!("  1. Ensure PostgreSQL is running locally.");
        eprintln!("  2. Run the private setup helper:");
        eprintln!("       rust-script crates/dev/src/bin/setup_private_db.rs");
        eprintln!("  3. Or create: ~/.pemia/local_env.json");
        eprintln!("     with: {{\"MFB_PG_CONNSTR\": \"postgresql://user:pass@localhost/db\"}}");
        if !diag.trim().is_empty() {
            eprintln!("  Diagnostic: {}", diag.trim());
        }
        bail!("database health check failed");
    }

    Ok(())
}

/// Only development checkouts can rebuild missing workers. Never touch the installed app.
fn worker_build_command(project_root: &Path, needs_img: bool, needs_vid: bool) -> Command {
    let mut command = Command::new("cargo");
    command.arg("build");
    if worker_profile(project_root) == "release" {
        command.arg("--release");
    }
    command
        .args(["--locked", "--target-dir"])
        .arg(project_root.join("target"))
        .args(["-p", "dev", "--bin", "verify"]);
    for (needed, name) in [(needs_img, "img"), (needs_vid, "vid")] {
        if needed {
            command.args(["-p", name, "--bin", name]);
        }
    }
    command
}

fn ensure_tools_ready(project_root: &Path, mode: &LaunchMode) -> Result<()> {
    let img_bin = cli_binary(project_root, "img");
    let vid_bin = cli_binary(project_root, "vid");
    let verify_bin = cli_binary(project_root, "verify");
    let needs_img = !matches!(mode, LaunchMode::Videos);
    let needs_vid = !matches!(
        mode,
        LaunchMode::Images | LaunchMode::FastImg | LaunchMode::FastVid | LaunchMode::RestoreJpeg
    );

    if is_app_bundle_resource_root(project_root) {
        // App bundle mode: binaries are pre-packaged. Just verify existence.
        if needs_img && !img_bin.is_file() {
            bail!("App bundle is missing img binary: {}", img_bin.display());
        }
        if needs_vid && !vid_bin.is_file() {
            bail!("App bundle is missing vid binary: {}", vid_bin.display());
        }
        if !verify_bin.is_file() {
            bail!(
                "App bundle is missing verify binary: {}",
                verify_bin.display()
            );
        }
        return Ok(());
    }

    if (!needs_img || img_bin.is_file())
        && (!needs_vid || vid_bin.is_file())
        && verify_bin.is_file()
    {
        return Ok(());
    }

    eprintln!(
        "{} Required worker is missing; running cargo build…",
        pick_symbol("⚙️", "[BUILD]")
    );

    let status = worker_build_command(project_root, needs_img, needs_vid)
        .current_dir(project_root)
        .status()
        .context("run cargo build")?;
    if !status.success() {
        bail!("cargo build failed — check the logs and retry");
    }

    if needs_img && !img_bin.is_file() {
        bail!(
            "cargo build completed but img binary is still missing: {}",
            img_bin.display()
        );
    }
    if needs_vid && !vid_bin.is_file() {
        bail!(
            "cargo build completed but vid binary is still missing: {}",
            vid_bin.display()
        );
    }
    if !verify_bin.is_file() {
        bail!(
            "cargo build completed but verify binary is still missing: {}",
            verify_bin.display()
        );
    }

    Ok(())
}
const fn processing_filter(args: &Args) -> ProcessingFilter {
    if args.images_only {
        ProcessingFilter::ImagesOnly
    } else if args.videos_only {
        ProcessingFilter::VideosOnly
    } else {
        match args.mode {
            LaunchMode::Images => ProcessingFilter::ImagesOnly,
            LaunchMode::Videos | LaunchMode::FastVid => ProcessingFilter::VideosOnly,
            _ => ProcessingFilter::Both,
        }
    }
}

const fn mode_uses_standard_pipeline(mode: &LaunchMode) -> bool {
    matches!(
        mode,
        LaunchMode::Auto | LaunchMode::Images | LaunchMode::Videos
    )
}

const fn mode_uses_external_tool_snapshot(mode: &LaunchMode) -> bool {
    matches!(
        mode,
        LaunchMode::Auto | LaunchMode::Images | LaunchMode::FastImg | LaunchMode::RestoreJpeg
    )
}

impl Args {
    const fn has_advanced_img_overrides(&self) -> bool {
        self.img_fallback_policy.is_some()
            || self.img_tool_policy.is_some()
            || self.img_quality_heuristic.is_some()
            || self.img_allow_database.is_some()
    }

    fn uses_checkpoint(&self) -> bool {
        self.mode == LaunchMode::FastImg || (self.mode == LaunchMode::FastVid && self.shortest_path)
    }

    fn keeps_vid_originals_in_place(&self) -> bool {
        self.mode == LaunchMode::FastVid && !self.shortest_path
    }

    fn delivery_strategy(&self) -> Option<&str> {
        if self.mode == LaunchMode::FastVid {
            Some(self.strategy.as_deref().unwrap_or("apple-vid"))
        } else {
            self.strategy.as_deref()
        }
    }
}

fn validate_photos_route(args: &Args) -> Result<()> {
    anyhow::ensure!(
        !args.shortest_path || matches!(args.mode, LaunchMode::FastImg | LaunchMode::FastVid),
        "PEMIA_DELIVERY_MISMATCH: requested Photos import on a route without a Photos worker"
    );
    foundation::delivery_codec_strategy::check_photos_intent(
        args.shortest_path || advanced_photos_requested(),
    )
}

fn validate_media_options(args: &Args) -> Result<()> {
    validate_photos_route(args)?;
    let advanced = mode_uses_standard_pipeline(&args.mode)
        && processing_filter(args) != ProcessingFilter::Both;
    if let Some(value) = std::env::var_os("PEMIA_ADVANCED_VID_REPAIR") {
        anyhow::ensure!(
            advanced
                && processing_filter(args) == ProcessingFilter::VideosOnly
                && (value == "0"
                    || (value == "1" && foundation::runtime_config::advanced_vid_repair())),
            "Lossless video repair requires VID with regular scope included"
        );
    }
    if let Some(value) = std::env::var_os("PEMIA_LOSSLESS_REPAIR") {
        anyhow::ensure!(
            (value == "0" || (value == "1" && foundation::runtime_config::lossless_repair()))
                && ((args.mode == LaunchMode::FastImg
                    && matches!(args.delivery_strategy(), None | Some("jxl")))
                    || (advanced && processing_filter(args) == ProcessingFilter::ImagesOnly)),
            "Lossless image repair requires IMG with regular scope included"
        );
    }
    if std::env::var_os("PEMIA_REGULAR_VID_ONLY").is_some() {
        anyhow::ensure!(
            foundation::runtime_config::regular_vid_only()
                && foundation::runtime_config::advanced_vid_repair()
                && advanced
                && processing_filter(args) == ProcessingFilter::VideosOnly
                && !foundation::delivery_codec_strategy::advanced_allows_lossy()
                && args.vid_codec != Some(VidCodec::Av1)
                && !args.force
                && !args.watch,
            "Regular VID recovery requires a lossless Apple VID request"
        );
    }
    for name in [
        "PEMIA_ADVANCED_ALLOW_LOSSY",
        "PEMIA_ADVANCED_MERGE_XMP",
        "PEMIA_ADVANCED_PREFER_MOV",
        "PEMIA_ADVANCED_SPECIAL_MEDIA",
        "PEMIA_ADVANCED_AV1",
    ] {
        if let Some(value) = std::env::var_os(name) {
            anyhow::ensure!(
                advanced && (value == "0" || value == "1"),
                "Invalid or out-of-scope advanced setting: {name}"
            );
            if name == "PEMIA_ADVANCED_AV1" {
                anyhow::ensure!(
                    (value == "1") == (args.vid_codec == Some(VidCodec::Av1)),
                    "Advanced delivery policy differs from the selected video codec"
                );
            }
        }
    }
    anyhow::ensure!(
        !args.delete_source || !foundation::delivery_codec_strategy::advanced_allows_lossy(),
        "Lossy processing requires keeping source files"
    );
    if std::env::var_os(foundation::video_explorer::VideoQualityLimits::KEY).is_some() {
        anyhow::ensure!(
            advanced
                && processing_filter(args) == ProcessingFilter::VideosOnly
                && foundation::delivery_codec_strategy::advanced_allows_lossy(),
            "Video quality limits require advanced VID with lossy processing enabled"
        );
        foundation::video_explorer::VideoQualityLimits::current()?;
    }
    if let Some(value) = std::env::var_os("PEMIA_ADVANCED_EXCLUDE_REGULAR") {
        anyhow::ensure!(
            value == "1" && advanced,
            "Regular scope exclusion requires advanced IMG or VID"
        );
        foundation::delivery_codec_strategy::check_advanced_overwrite(args.force, args.in_place)?;
    }
    if let Some(value) = std::env::var_os("PEMIA_VID_VERYSLOW") {
        anyhow::ensure!(
            value == "1"
                && ((args.mode == LaunchMode::FastVid
                    && args.delivery_strategy() == Some("apple-vid"))
                    || (advanced
                        && processing_filter(args) == ProcessingFilter::VideosOnly
                        && args.vid_codec == Some(VidCodec::Hevc))),
            "The veryslow preset requires a lossless HEVC route"
        );
    }
    anyhow::ensure!(
        args.special_media.is_none()
            || (args.mode == LaunchMode::FastImg
                && matches!(args.delivery_strategy(), None | Some("jxl")))
            || (args.mode == LaunchMode::FastVid && args.delivery_strategy() == Some("apple-vid")),
        "Special media processing requires regular JXL or Apple VID"
    );
    anyhow::ensure!(
        args.prefer_mov.is_none()
            || (args.mode == LaunchMode::FastVid && args.delivery_strategy() == Some("apple-vid")),
        "MOV preference requires regular Apple VID"
    );
    anyhow::ensure!(
        args.merge_xmp.is_none()
            || (args.mode == LaunchMode::FastImg
                && matches!(args.delivery_strategy(), None | Some("jxl")))
            || (args.mode == LaunchMode::FastVid
                && args.shortest_path
                && args.delivery_strategy() != Some("distribution-vid")),
        "XMP merging applies to regular IMG JXL and VID Photos originals"
    );
    if advanced_photos_requested() {
        anyhow::ensure!(
            mode_uses_standard_pipeline(&args.mode)
                && processing_filter(args) != ProcessingFilter::Both
                && args.inputs.len() == 1
                && !args.in_place
                && !args.shortest_path,
            "advanced Photos requires one selection and either advanced IMG or advanced VID"
        );
    }
    if args.mode == LaunchMode::FastVid {
        anyhow::ensure!(
            args.inputs.len() == 1,
            "Fast VID requires one original file or input folder"
        );
        anyhow::ensure!(
            matches!(
                args.strategy.as_deref(),
                None | Some("gif" | "hevc-mov" | "apple-vid" | "distribution-vid")
            ) && !args.archive
                && !args.in_place
                && !args.force
                && !args.images_only
                && !args.ultimate.unwrap_or(false)
                && !args.watch,
            "Fast VID requires a GIF or HEVC hvc1 (MOV/MP4) strategy and does not accept conversion, watch or in-place switches"
        );
        anyhow::ensure!(
            args.strategy.as_deref() != Some("distribution-vid") || !args.shortest_path,
            "Distribution VID delivers local files; Photos requires the Apple archive profile"
        );
        anyhow::ensure!(
            !args.keeps_vid_originals_in_place()
                || (args.output.is_none()
                    && !args.retry
                    && !args.resume
                    && !args.retry_failed
                    && (!args.delete_source
                        || foundation::delivery_codec_strategy::RegularLocalDestination::requested(
                        )?
                        .is_some()) && !args.recover_photos_cleanup),
            "local original inspection retains originals in place; output and recovery options require --shortest-path"
        );
    }
    if args.mode == LaunchMode::FastImg {
        anyhow::ensure!(
            matches!(args.strategy.as_deref(), None | Some("jxl" | "avif")),
            "Fast IMG requires JXL or AVIF; GIF and HEVC hvc1 (MOV/MP4) originals use Fast VID"
        );
    }
    if args.recover_photos_cleanup {
        anyhow::ensure!(
            args.uses_checkpoint()
                && args.shortest_path
                && args.inputs.len() == 1
                && matches!(
                    args.delivery_strategy(),
                    Some("jxl" | "avif" | "gif" | "hevc-mov" | "apple-vid")
                ),
            "Photos cleanup recovery requires one saved source and its Photos delivery strategy"
        );
    }
    anyhow::ensure!(
        !args.retry_failed || (args.uses_checkpoint() && args.inputs.len() == 1),
        "--retry-failed requires Fast IMG or Fast VID and exactly one source"
    );
    anyhow::ensure!(
        args.img_avif_speed.is_none()
            || (args.mode == LaunchMode::FastImg && args.strategy.as_deref() == Some("avif")),
        "AVIF search speed requires --mode fast-img --strategy avif"
    );
    anyhow::ensure!(
        args.mode != LaunchMode::FastImg
            || args.strategy.as_deref() != Some("avif")
            || (args.img_jpeg_effort.is_none() && args.img_jpeg_effort_search.is_none()),
        "JPEG effort does not apply to Fast IMG AVIF"
    );
    anyhow::ensure!(
        args.img_jpeg_effort.is_none()
            || args.img_jpeg_effort_search
                != Some(foundation::runtime_config::JpegEffortSearch::Full),
        "a JPEG effort ceiling applies only to adaptive comparison; full comparison always searches E1 through E11"
    );
    anyhow::ensure!(
        (args.img_jxl_effort.is_none() && args.img_jxl_effort_search.is_none())
            || (args.mode == LaunchMode::FastImg
                && args.delivery_strategy().unwrap_or("jxl") == "jxl")
            || (matches!(args.mode, LaunchMode::Auto | LaunchMode::Images)
                && processing_filter(args).accepts_image()),
        "JXL pixel effort requires selected standard images or Fast IMG JXL"
    );
    anyhow::ensure!(
        args.img_jxl_distance.is_none()
            || (matches!(args.mode, LaunchMode::Auto | LaunchMode::Images)
                && processing_filter(args).accepts_image()),
        "A configurable JXL distance requires standard images. Fast IMG JXL always uses lossless encoding."
    );
    anyhow::ensure!(
        args.img_quality_search.is_none()
            || (args.mode == LaunchMode::FastImg && args.strategy.as_deref() == Some("avif"))
            || (matches!(args.mode, LaunchMode::Auto | LaunchMode::Images)
                && processing_filter(args).accepts_image()),
        "Quality search requires standard images or Fast IMG AVIF. Fast IMG JXL always uses lossless encoding."
    );
    anyhow::ensure!(
        args.img_tools.is_empty()
            || args.mode == LaunchMode::FastImg
            || (matches!(args.mode, LaunchMode::Auto | LaunchMode::Images)
                && processing_filter(args).accepts_image()),
        "image tool paths require selected standard images or --mode fast-img"
    );
    anyhow::ensure!(
        args.vid_tools.is_empty()
            || (matches!(args.mode, LaunchMode::Auto | LaunchMode::Videos)
                && processing_filter(args).accepts_video()),
        "video tool paths require selected standard videos"
    );
    foundation::runtime_config::ToolsArgs {
        tools: args.img_tools.clone(),
    }
    .cli_arguments()?;
    foundation::runtime_config::ToolsArgs {
        tools: args.vid_tools.clone(),
    }
    .cli_arguments()?;
    anyhow::ensure!(
        args.cache.is_empty()
            || matches!(
                args.mode,
                LaunchMode::Auto
                    | LaunchMode::Images
                    | LaunchMode::Videos
                    | LaunchMode::FastImg
                    | LaunchMode::FastVid
            ),
        "cache policy settings require media processing mode"
    );
    anyhow::ensure!(
        args.photos.cli_arguments().is_empty()
            || args.uses_checkpoint()
            || advanced_photos_requested(),
        "Photos import settings require --mode fast-img or --mode fast-vid --shortest-path"
    );
    anyhow::ensure!(
        args.external_tool_snapshot.is_none() || mode_uses_external_tool_snapshot(&args.mode),
        "external tool pinning applies to IMG, Fast IMG, and JPEG restoration"
    );
    let image_options = args.img_config.is_some()
        || args.has_advanced_img_overrides()
        || args.img_jpeg_effort.is_some()
        || args.img_jpeg_effort_search.is_some()
        || args.img_jxl_distance.is_some()
        || args.img_jxl_effort.is_some()
        || args.img_jxl_effort_search.is_some()
        || args.img_quality_search.is_some()
        || args.img_avif_speed.is_some()
        || args.img_allow_size_tolerance.is_some()
        || args.img_size_tolerance_bytes.is_some()
        || args.img_error_mode.is_some();
    anyhow::ensure!(
        !image_options
            || matches!(
                args.mode,
                LaunchMode::Auto | LaunchMode::Images | LaunchMode::FastImg
            ),
        "image settings require --mode auto, images, or fast-img"
    );
    anyhow::ensure!(
        (args.vid_error_mode.is_none()
            && args.vid_codec.is_none()
            && args.vid_force_ms_ssim_long.is_none())
            || matches!(args.mode, LaunchMode::Auto | LaunchMode::Videos),
        "video settings require --mode auto or videos"
    );
    anyhow::ensure!(
        args.vid_config.is_none() || matches!(args.mode, LaunchMode::Auto | LaunchMode::Videos),
        "video config requires --mode auto or videos"
    );
    Ok(())
}

fn media_error_mode(args: &Args, pipeline: &str, inherited: BatchErrorMode) -> BatchErrorMode {
    match pipeline {
        "IMG" => args.img_error_mode.unwrap_or(inherited),
        "VID" => args.vid_error_mode.unwrap_or(inherited),
        _ => inherited,
    }
}

fn standard_error_modes(args: &Args) -> Result<(BatchErrorMode, BatchErrorMode)> {
    let inherited = BatchErrorMode::current();
    if !mode_uses_standard_pipeline(&args.mode) {
        return Ok((inherited, inherited));
    }
    let resolve = |pipeline, path| -> Result<BatchErrorMode> {
        let loaded = foundation::runtime_config::load(path, false)?;
        Ok(media_error_mode(
            args,
            pipeline,
            loaded.config.execution.error_mode,
        ))
    };
    let image = if args.mode == LaunchMode::Videos {
        inherited
    } else {
        resolve("IMG", args.img_config.as_deref()).context("resolve image failure policy")?
    };
    let video = if args.mode == LaunchMode::Images {
        inherited
    } else {
        resolve("VID", args.vid_config.as_deref()).context("resolve video failure policy")?
    };
    Ok((image, video))
}

fn reconcile_scheduled_worker_inventory(
    command: &LaunchCommand,
    stats: &mut ProcessorStats,
) -> Result<()> {
    if command.sources.is_empty() || command.args.first().is_none_or(|action| action != "run") {
        return Ok(());
    }
    let expected = command.sources.len();
    let accounted = stats.inventory_total();
    if accounted == Some(expected) {
        return Ok(());
    }
    stats.invalidate_inventory();
    match accounted {
        Some(count) => bail!(
            "{} worker reported {count} file outcomes for {expected} admitted file(s)",
            command.pipeline_label()
        ),
        None => bail!(
            "{} worker did not report a complete inventory for {expected} admitted file(s)",
            command.pipeline_label()
        ),
    }
}

/// Fast VID uses the shared image worker for its animation and Photos delivery paths.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ResultMedia {
    Img,
    Vid,
}

impl ResultMedia {
    const fn checkpoint(mode: &LaunchMode) -> Self {
        match mode {
            LaunchMode::FastVid => Self::Vid,
            _ => Self::Img,
        }
    }

    fn for_command(mode: &LaunchMode, command: &LaunchCommand) -> Option<Self> {
        match command.pipeline_label() {
            "IMG" => Some(Self::checkpoint(mode)),
            "VID" => Some(Self::Vid),
            _ => None,
        }
    }

    const fn key(self) -> &'static str {
        match self {
            Self::Img => "img",
            Self::Vid => "vid",
        }
    }

    fn record(self, summary: &mut PipelineSummary, stats: &ProcessorStats) {
        match self {
            Self::Img => summary.add_image_stats(stats),
            Self::Vid => summary.add_video_stats(stats),
        }
    }
}

fn run_scheduled_workers(
    commands: impl IntoIterator<Item = LaunchCommand>,
    args: &Args,
    session: Option<&AppSession>,
    started: Instant,
    error_mode: BatchErrorMode,
    (image_error_mode, video_error_mode): (BatchErrorMode, BatchErrorMode),
    summary: &mut PipelineSummary,
    progress: Option<(&foundation::progress::FileStageProgress, &mut u64)>,
) -> Result<(Option<anyhow::Error>, bool)> {
    let dry_run = args.dry_run;
    let mut reported_conversion = false;
    let mut first_error = None;
    let mut progress = progress;
    for command in commands {
        update_terminal_title(started.elapsed());
        let media = ResultMedia::for_command(&args.mode, &command);
        draw_separator(&command_phase_label(&command.program, media));
        // Regular VID shares the img executable. Report the requested media here.
        let pipeline = match media {
            Some(ResultMedia::Vid) => "VID",
            _ => command.pipeline_label(),
        };
        let command_error_mode = match pipeline {
            "IMG" => image_error_mode,
            "VID" => video_error_mode,
            _ => error_mode,
        };
        let result =
            command.run_collecting(dry_run, session.map(|s| s as &dyn WorkerSession), false);
        if let Some((reporter, completed)) = progress.as_mut() {
            **completed += 1;
            reporter.set(**completed);
        }
        match result {
            Ok(mut stats) => {
                let inventory = if dry_run {
                    Ok(())
                } else {
                    reconcile_scheduled_worker_inventory(&command, &mut stats)
                };
                print_batch_result(media, &stats, dry_run);
                let child_exit_code = stats.exit_code;
                let child_failed = stats.failed;
                let child_reported_conversion =
                    media.is_some() && stats.counts_complete() && stats.succeeded > 0;
                let child_counts_complete = stats.counts_complete();
                let child_pending = stats.unprocessed;
                let isolated_failure = stats.stop
                    == dev::infra::process_stream::WorkerStop::RecoverableFile
                    && child_exit_code == 1
                    && child_failed == 1
                    && child_pending == Some(0)
                    && command.sources.len() == 1
                    && command.args.first().is_some_and(|a| a == "run")
                    && media.is_some()
                    && !dry_run
                    && !args.in_place
                    && mode_uses_standard_pipeline(&args.mode)
                    && !args.resume
                    && !args.retry
                    && !args.retry_failed;
                // Local GIF counts are emitted only after every file and the input directory
                // have been rechecked. A crash or early return has no complete terminal counts.
                let completed_gif_inspection = !dry_run
                    && args.keeps_vid_originals_in_place()
                    && media == Some(ResultMedia::Vid)
                    && child_counts_complete
                    && child_pending == Some(0)
                    && child_exit_code == 1
                    && child_failed > 0;
                if let Some(media) = media {
                    media.record(summary, &stats);
                } else if summary.img.total() == 0 {
                    summary.img = stats.clone();
                } else {
                    summary.vid = stats;
                }
                inventory?;
                reported_conversion |= child_reported_conversion;
                if !dry_run
                    && media.is_some()
                    && command.args.first().is_some_and(|action| action == "run")
                    && child_pending.is_some_and(|pending| pending > 0)
                {
                    bail!("{pipeline} command left files unprocessed");
                }
                if child_result_needs_error(
                    dry_run,
                    child_exit_code,
                    child_failed,
                    child_counts_complete,
                ) {
                    let err = if completed_gif_inspection {
                        CompletedWithFileFailures::LocalGifInspection(child_failed).into()
                    } else if child_counts_complete {
                        anyhow::anyhow!(
                            "One {pipeline} worker exited with code {child_exit_code} and reported {child_failed} failed file(s)"
                        )
                    } else {
                        anyhow::anyhow!(
                            "{pipeline} command exited with code {child_exit_code}; final file counts are incomplete or invalid"
                        )
                    };
                    if !child_counts_complete
                        || child_failure_should_abort(
                            command_error_mode,
                            child_exit_code,
                            child_failed,
                        )
                    {
                        return Err(err);
                    }
                    // Only after exact inventory reconciliation and the fail-fast check.
                    // Photos excludes these paths. Local delivery still runs strict directory
                    // verification and requires current-run success proofs before cleanup.
                    if isolated_failure {
                        command.verify_rejected_input()?;
                        let source = &command.sources[0];
                        let path = source
                            .path()
                            .to_str()
                            .context("non-UTF-8 rejected input")?
                            .to_owned();
                        summary.failed_file_names.push(path.clone());
                        summary
                            .inventory_failures
                            .insert(path, WORKER_FILE_REJECTED);
                        continue;
                    }
                    if first_error.is_none() {
                        first_error = Some(err);
                    }
                }
            }
            Err(err) => {
                if let Some(collected) = err.downcast_ref::<CollectedChildError>() {
                    let mut stats = collected.stats.clone();
                    if let Err(error) = reconcile_scheduled_worker_inventory(&command, &mut stats) {
                        eprintln!("[WARN] {error:#}");
                    }
                    print_batch_result(media, &stats, dry_run);
                    if let Some(media) = media {
                        media.record(summary, &stats);
                    }
                    return Err(err);
                }
                if err.is::<WorkerAdmissionStopped>() {
                    return Err(err);
                }
                if err.is::<dev::app::worker::FileAdmissionRejected>()
                    && let Some(media) = media
                {
                    let stats = ProcessorStats::prelaunch_rejection();
                    print_batch_result(Some(media), &stats, dry_run);
                    media.record(summary, &stats);
                    let input = command.sources[0].path();
                    // A known ambiguous inventory entry never spawned a worker or
                    // contributed an output. Keep it out of other files' delivery.
                    if !command_error_mode.is_fail_fast()
                        && err
                            .downcast_ref::<foundation::UnifiedError>()
                            .is_some_and(foundation::UnifiedError::is_recoverable)
                        && command
                            .args
                            .windows(2)
                            .any(|pair| pair[0] == "--planned-xmp" && pair[1] == r#""ambiguous""#)
                        && command.sources[0].verify_unchanged().is_ok()
                    {
                        let path = input.display().to_string();
                        summary.failed_file_names.push(path.clone());
                        summary.inventory_failures.insert(path, "xmp_ambiguous");
                        eprintln!(
                            "[FAIL] XMP matching was ambiguous during inventory. Source and sidecars retained."
                        );
                        continue;
                    }
                    let detail = format!("{}: {err:#}", input.display());
                    eprintln!("[FAIL] {detail}");
                    summary.failed_file_names.push(detail);
                    if command_error_mode.is_fail_fast() {
                        return Err(err);
                    }
                    first_error.get_or_insert(err);
                    continue;
                }
                print_batch_launch_error(media, dry_run);
                if let Some(media) = media {
                    media.record(
                        summary,
                        &ProcessorStats {
                            // A launch/stream error carries no observed process status.
                            exit_code: -1,
                            ..ProcessorStats::default()
                        },
                    );
                }
                if drag_drop_error_should_abort(command_error_mode, &err) {
                    return Err(err);
                }
                eprintln!(
                    "{} command error (log-and-continue): {err:#}",
                    pick_symbol("⚠️", "[WARN]")
                );
                if first_error.is_none() {
                    first_error = Some(err);
                }
            }
        }
    }
    Ok((first_error, reported_conversion))
}

fn child_failure_should_abort(mode: BatchErrorMode, exit_code: i32, failed: usize) -> bool {
    // Only a normal per-file failure summary permits continuing after a child exits.
    // Signals, launch failures and absent summaries remain fatal/unknown.
    mode.is_fail_fast() || !matches!(exit_code, 0 | 1) || failed == 0
}

fn child_result_needs_error(
    dry_run: bool,
    exit_code: i32,
    failed: usize,
    counts_complete: bool,
) -> bool {
    exit_code != 0 || failed > 0 || (!dry_run && !counts_complete)
}

fn routing_fail_fast(args: &Args, image: BatchErrorMode, video: BatchErrorMode) -> bool {
    match processing_filter(args) {
        ProcessingFilter::VideosOnly => video.is_fail_fast(),
        ProcessingFilter::ImagesOnly => image.is_fail_fast(),
        ProcessingFilter::Both => image.is_fail_fast() && video.is_fail_fast(),
    }
}

fn batch_result_line(media: &str, stats: &ProcessorStats) -> String {
    let mut counts = processor_history_counts(stats, true);
    let payload = counts
        .as_object_mut()
        .expect("processor history counts object");
    payload.remove("active");
    if stats.only_prelaunch_rejections {
        payload.insert(
            "admission".to_owned(),
            serde_json::json!(if stats.failed == 1
                && stats.ignored == 0
                && stats.skipped == 0
                && stats.succeeded == 0
            {
                "rejected_before_spawn"
            } else {
                "inventory"
            }),
        );
    }
    payload.insert("schema_version".to_owned(), serde_json::json!(1));
    payload.insert("media".to_owned(), serde_json::json!(media));
    format!("MFB_BATCH_RESULT={counts}")
}

fn fast_img_file_only_completion(
    only_worker_exit: bool,
    verified_failed_sources: Option<usize>,
    stats: &ProcessorStats,
    summary: &PipelineSummary,
) -> Option<CompletedWithFileFailures> {
    (only_worker_exit
        && stats.exit_code == 1
        && stats.failed > 0
        && stats.counts_complete()
        && stats.unprocessed == Some(0)
        && verified_failed_sources == Some(stats.failed)
        && summary.integrity_state == Some("CLEAN")
        && summary.integrity_issue_count == 0)
        .then_some(CompletedWithFileFailures::OriginalsVerified(stats.failed))
}

// Presentation evidence does not authorize cleanup or retry. Those use their own stricter proof.
#[derive(Debug)]
struct FastImgPartialDelivery {
    delivered: usize,
    failed: usize,
}

impl std::fmt::Display for FastImgPartialDelivery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "fast-img exited with code 1")
    }
}
impl std::error::Error for FastImgPartialDelivery {}

/// Keep the persisted worker-exit text readable by existing history readers.
#[derive(Debug)]
struct RequestedVerificationDeferral;

impl std::fmt::Display for RequestedVerificationDeferral {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("fast-img exited with code 2")
    }
}

impl std::error::Error for RequestedVerificationDeferral {}

impl RequestedVerificationDeferral {
    fn from_receipt(
        report: &serde_json::Value,
        stats: &ProcessorStats,
        source: &Path,
        output: &Path,
    ) -> Option<Self> {
        let pending = u64::try_from(stats.unprocessed?).ok()?;
        (stats.exit_code == 2
            && stats.failed == 0
            && stats.counts_complete()
            && pending > 0
            && (report["verification_deferred"] == true
                || report["original_verification_deferred"] == true)
            && report.get("failed_source_verification_error")?.is_null()
            && report.get("photos_quarantine_blocked")?.is_null()
            && report.get("retention_unknown_reason")?.is_null()
            && report["source_retained"]
                .as_u64()
                .is_some_and(|count| count >= pending)
            && report["source_directory"].as_str().map(Path::new) == Some(source)
            && report["output_directory"].as_str().map(Path::new) == Some(output))
        .then_some(Self)
    }
}

fn print_batch_result(media: Option<ResultMedia>, stats: &ProcessorStats, dry_run: bool) {
    if !dry_run && let Some(media) = media {
        println!("{}", batch_result_line(media.key(), stats));
    }
}

fn print_batch_launch_error(media: Option<ResultMedia>, dry_run: bool) {
    if !dry_run && let Some(media) = media {
        println!(
            "MFB_BATCH_RESULT={}",
            serde_json::json!({
                "schema_version": 1,
                "media": media.key(),
                "succeeded": null,
                "skipped": null,
                "ignored": null,
                "failed": null,
                "exit_code": null,
            })
        );
    }
}

fn adjacent_output_dir(args: &Args) -> PathBuf {
    args.output.clone().unwrap_or_else(|| {
        unique_adjacent_output(args.inputs.first().expect("input required"), "optimized")
    })
}

fn advanced_photos_requested() -> bool {
    std::env::var_os("PEMIA_ADVANCED_PHOTOS").as_deref() == Some(std::ffi::OsStr::new("1"))
}

fn advanced_source_root(input: &Path) -> Result<PathBuf> {
    let input = input.canonicalize()?;
    if input.is_dir() {
        Ok(input)
    } else {
        Ok(input
            .parent()
            .context("selected file has no parent")?
            .to_owned())
    }
}

/// Inspect generations without creating private state. The execution step reserves the
/// chosen destination and verifies the checkpoint under an output lock.
fn advanced_photos_output(input: &Path, filter: ProcessingFilter, resume: bool) -> Result<PathBuf> {
    let input = input.canonicalize()?;
    let private = foundation::pipeline::verification::photos_working_copy_base(&input)?;
    let directory = private
        .parent()
        .context("missing private working directory")?;
    let kind = match filter {
        ProcessingFilter::ImagesOnly => "img",
        ProcessingFilter::VideosOnly => "vid",
        _ => bail!("advanced Photos requires a single media type"),
    };
    let key = blake3::hash(input.as_os_str().as_encoded_bytes()).to_hex();
    let scope = if foundation::delivery_codec_strategy::exclude_regular() {
        "exclusive-"
    } else {
        ""
    };
    let policy = foundation::delivery_codec_strategy::advanced_regular_policy();
    let fingerprint = blake3::hash(&serde_json::to_vec(&policy)?);
    let prefix = format!("advanced-{kind}-{scope}{fingerprint}-{key}-");
    let mut latest = 0u64;
    match fs::read_dir(directory) {
        Ok(entries) => {
            for entry in entries {
                let entry = entry?;
                let name = entry.file_name();
                let Some(suffix) = name.to_str().and_then(|n| n.strip_prefix(&prefix)) else {
                    continue;
                };
                let generation: u64 = suffix
                    .parse()
                    .context("invalid private delivery generation")?;
                anyhow::ensure!(
                    generation.to_string() == suffix
                        && generation != 0
                        && entry.file_type()?.is_dir(),
                    "invalid private delivery directory"
                );
                latest = latest.max(generation);
            }
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let generation = if resume {
        anyhow::ensure!(
            latest > 0,
            "no saved advanced Photos delivery matches this selection, scope and processing policy. Restore the previous settings or start a new task"
        );
        latest
    } else {
        latest
            .checked_add(1)
            .context("too many private delivery generations")?
    };
    Ok(directory.join(format!("{prefix}{generation}")))
}

fn advanced_adjacent_output(args: &Args, input: &Path, destination: &Path) -> Result<PathBuf> {
    if args.delete_source && (args.resume || args.retry) {
        let worker = match processing_filter(args) {
            ProcessingFilter::ImagesOnly => "IMG",
            ProcessingFilter::VideosOnly => "VID",
            ProcessingFilter::Both => bail!("Resume local cleanup with a single media type"),
        };
        return foundation::advanced_local_delete::resume_output(
            input,
            &adjacent_output(destination, "optimized"),
            worker,
        );
    }
    Ok(unique_adjacent_output(destination, "optimized"))
}

fn bind_processing_output(args: &Args) -> Result<Args> {
    let mut bound = args.clone();
    if advanced_photos_requested() {
        let [input] = args.inputs.as_slice() else {
            bail!("select one input per advanced Photos task")
        };
        anyhow::ensure!(
            !args.in_place && !args.shortest_path && !args.watch && args.output.is_none(),
            "advanced Photos manages its own private destination"
        );
        bound.output = Some(advanced_photos_output(
            input,
            processing_filter(args),
            args.resume || args.retry,
        )?);
        return Ok(bound);
    }
    if args.mode == LaunchMode::RestoreJpeg {
        anyhow::ensure!(
            args.inputs.len() == 1,
            "Photos JXL audit requires exactly one input; multiple inputs are not supported"
        );
        bound.output =
            resolve_restore_jpeg_launch_output(&args.inputs[0], args.output.as_deref())?.0;
    }
    if mode_uses_standard_pipeline(&args.mode)
        && args.inputs.len() == 1
        && !args.in_place
        && args.output.is_none()
        && (args.delete_source
            || foundation::runtime_config::advanced_vid_repair()
            || std::env::var_os("PEMIA_OUTPUT_NEXT_TO_SOURCE").is_some()
            || fs::metadata(&args.inputs[0])
                .with_context(|| format!("inspect input {}", args.inputs[0].display()))?
                .is_dir())
    {
        // All workers, verification and history must share the same chosen directory.
        let base = foundation::pipeline::verification::local_delivery_output_base(&args.inputs[0])?;
        let parent = base.parent().context("local output has no parent")?;
        let source_name = args.inputs[0]
            .file_name()
            .context("select a named source directory")?;
        bound.output = Some(advanced_adjacent_output(
            args,
            &args.inputs[0],
            &parent.join(source_name),
        )?);
    }
    Ok(bound)
}

// Entries already in the set are pairwise non-overlapping.
fn overlapping_path<'a>(paths: &'a BTreeSet<PathBuf>, path: &Path) -> Option<&'a PathBuf> {
    use std::ops::Bound::{Excluded, Included, Unbounded};
    let previous = paths
        .range::<Path, _>((Unbounded, Included(path)))
        .next_back();
    if let Some(previous) = previous
        && path.starts_with(previous)
    {
        return Some(previous);
    }
    paths
        .range::<Path, _>((Excluded(path), Unbounded))
        .next()
        .filter(|next| next.starts_with(path))
}

fn checked_input_paths(selections: &[PathBuf]) -> Result<BTreeSet<PathBuf>> {
    let inputs = selections
        .iter()
        .map(|input| {
            anyhow::ensure!(
                input.to_str().is_some(),
                "input path is not UTF-8: {}",
                input.display()
            );
            safety_check(input)?;
            fs::canonicalize(input).with_context(|| format!("inspect input {}", input.display()))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut input_paths = BTreeSet::new();
    #[cfg(any(unix, windows))]
    let mut identities = BTreeSet::new();
    for input in &inputs {
        let metadata = fs::metadata(input)?;
        anyhow::ensure!(
            metadata.is_dir() || metadata.is_file(),
            "input is not a regular file or directory: {}",
            input.display()
        );
        #[cfg(any(unix, windows))]
        if inputs.len() > 1 {
            #[cfg(unix)]
            let identity = {
                use std::os::unix::fs::MetadataExt;
                (metadata.dev(), metadata.ino())
            };
            #[cfg(windows)]
            let identity = dev::infra::system_checks::entry_identity(input)?;
            anyhow::ensure!(
                identities.insert(identity),
                "duplicate or overlapping inputs refer to the same file"
            );
        }
        anyhow::ensure!(
            input.to_str().is_some(),
            "input path is not UTF-8: {}",
            input.display()
        );
        if let Some(other) = overlapping_path(&input_paths, input) {
            bail!(
                "duplicate or overlapping inputs: {} and {}",
                other.display(),
                input.display()
            );
        }
        input_paths.insert(input.clone());
    }
    Ok(input_paths)
}

fn check_output_path(
    inputs: &BTreeSet<PathBuf>,
    outputs: &mut BTreeSet<PathBuf>,
    resolved: &Path,
) -> Result<()> {
    if let Some(source) = overlapping_path(inputs, resolved) {
        bail!(
            "output overlaps an input: {} and {}",
            resolved.display(),
            source.display()
        );
    }
    if let Some(previous) = overlapping_path(outputs, resolved) {
        bail!(
            "overlapping outputs: {} and {}",
            previous.display(),
            resolved.display()
        );
    }
    outputs.insert(resolved.to_owned());
    Ok(())
}

fn standard_input_plans(args: &Args) -> Result<Vec<Args>> {
    if !mode_uses_standard_pipeline(&args.mode) || args.inputs.len() < 2 {
        let planned = bind_processing_output(args)?;
        if mode_uses_standard_pipeline(&args.mode)
            && !args.in_place
            && let (Some(input), Some(output)) = (args.inputs.first(), &planned.output)
        {
            let source = fs::canonicalize(input)?;
            let source_is_dir = fs::metadata(&source)?.is_dir();
            let resolved = resolve_planned_output(output)?;
            anyhow::ensure!(
                !resolved.starts_with(&source)
                    && (!source_is_dir || !source.starts_with(&resolved)),
                "output overlaps an input: {} and {}",
                output.display(),
                source.display()
            );
        }
        return Ok(vec![planned]);
    }
    anyhow::ensure!(!args.watch, "--watch requires exactly one input directory");
    anyhow::ensure!(
        !args.in_place || args.output.is_none(),
        "--in-place cannot be combined with --output for multiple inputs"
    );
    let input_paths = checked_input_paths(&args.inputs)?;
    let mut plans: Vec<Args> = Vec::new();
    let mut outputs: BTreeSet<PathBuf> = BTreeSet::new();
    let mut template = args.clone();
    template.inputs.clear();
    for (index, input) in args.inputs.iter().enumerate() {
        let mut planned = template.clone();
        planned.inputs.push(std::path::absolute(input)?);
        if !args.in_place {
            let output = if let Some(root) = &args.output {
                let name = input
                    .file_name()
                    .and_then(|name| name.to_str())
                    .context("multi-input output requires a UTF-8 input name")?;
                root.join(format!(
                    "{:03}_{name}",
                    index.checked_add(1).context("input index overflow")?
                ))
            } else {
                advanced_adjacent_output(args, input, input)?
            };
            let output = std::path::absolute(output)?;
            let resolved = resolve_planned_output(&output)?;
            check_output_path(&input_paths, &mut outputs, &resolved)?;
            planned.output = Some(resolved);
        }
        plans.push(planned);
    }
    Ok(plans)
}

fn resolve_planned_output(output: &Path) -> Result<PathBuf> {
    let output = std::path::absolute(output)?;
    let existing = output_resource_check_dir(&output)?;
    let suffix = output.strip_prefix(&existing)?;
    // Collapsing a missing component can expose an unchecked symlink or file.
    anyhow::ensure!(
        !suffix
            .components()
            .any(|component| component == std::path::Component::ParentDir),
        "output traverses a missing directory: {}",
        output.display()
    );
    Ok(fs::canonicalize(&existing)?.join(suffix))
}

fn scan_standard_inputs(
    plans: &[Args],
    session: Option<&AppSession>,
    fail_fast: bool,
) -> Result<Vec<ContentScan>> {
    if plans.is_empty() {
        return Ok(Vec::new());
    }
    let total = u64::try_from(plans.len()).context("input count overflow")?;
    if let Some(session) = session {
        session.append_line(
            session.session_log(),
            &format!("STANDARD_INPUT_INVENTORY start completed=0/{total} complete=false"),
        )?;
    }
    let progress = foundation::progress::FileStageProgress::new(
        total,
        foundation::progress::FileProgressStage::StandardInputInventory,
    );
    let mut completed = 0u64;
    let result: Result<Vec<ContentScan>> = plans
        .iter()
        .enumerate()
        .map(|(index, args)| {
            let scoped = input_audit_session(session, index, plans.len());
            let scan = scan_content_with_progress(
                args.inputs.first().context("input required")?,
                processing_filter(args),
                scoped.as_ref().map(|s| s.session_audit()),
                fail_fast,
                || progress.inspected_file(),
            )?;
            completed += 1;
            progress.set(completed);
            Ok(scan)
        })
        .collect();
    progress.finish();
    let log_result = session.map_or(Ok(()), |session| {
        session.append_line(
            session.session_log(),
            &format!(
                "STANDARD_INPUT_INVENTORY end completed={completed}/{total} complete={}",
                result.is_ok()
            ),
        )
    });
    match (result, log_result) {
        (Ok(scans), Ok(())) => Ok(scans),
        (Ok(_), Err(error)) => Err(error),
        (Err(error), Ok(())) => Err(error),
        (Err(error), Err(log_error)) => {
            Err(error.context(format!("inventory end log write failed: {log_error:#}")))
        }
    }
}

fn input_audit_session(
    session: Option<&AppSession>,
    index: usize,
    count: usize,
) -> Option<AppSession> {
    session.map(|session| session.for_input_audit(index, count))
}

fn aggregate_content_scans(scans: &[ContentScan]) -> Result<ContentScan> {
    let mut total = ContentScan::default();
    for scan in scans {
        total.total_files = total
            .total_files
            .checked_add(scan.total_files)
            .context("batch inventory count overflow")?;
        total.img_count = total
            .img_count
            .checked_add(scan.img_count)
            .context("batch image count overflow")?;
        total.vid_count = total
            .vid_count
            .checked_add(scan.vid_count)
            .context("batch video count overflow")?;
        total.xmp_count = total
            .xmp_count
            .checked_add(scan.xmp_count)
            .context("batch sidecar count overflow")?;
        total.other_count = total
            .other_count
            .checked_add(scan.other_count)
            .context("batch other count overflow")?;
        total.media_total_size = total
            .media_total_size
            .checked_add(scan.media_total_size)
            .context("batch media byte count overflow")?;
    }
    Ok(total)
}

fn acquire_standard_input_locks(args: &Args, first_lock: Option<&DirLock>) -> Result<Vec<DirLock>> {
    let mut locks = Vec::new();
    if (args.in_place || args.delete_source)
        && mode_uses_standard_pipeline(&args.mode)
        && !args.dry_run
    {
        for (index, input) in args.inputs.iter().enumerate() {
            if index == 0 && first_lock.is_some() {
                continue;
            }
            locks.push(acquire_global_lock(input)?);
        }
    }
    Ok(locks)
}

fn merge_verification_outcome(
    summary: &mut PipelineSummary,
    verify: &dev::infra::drag_drop::VerifyOutcome,
) -> Result<()> {
    let warnings = verify
        .warnings
        .context("verification outcome is incomplete")?;
    let issues = summary
        .integrity_issue_count
        .checked_add(verify.issue_count)
        .context("batch integrity issue count overflow")?;
    summary.integrity_state = Some(if warnings || summary.integrity_state == Some("WARNINGS") {
        "WARNINGS"
    } else {
        "CLEAN"
    });
    summary.integrity_issue_count = issues;
    Ok(())
}

fn standard_resource_directory(input: &Path, output: Option<&Path>) -> Result<PathBuf> {
    if let Some(output) = output {
        return Ok(fs::canonicalize(output_resource_check_dir(output)?)?);
    }
    let canonical = fs::canonicalize(input)
        .with_context(|| format!("resolve input resource path {}", input.display()))?;
    if fs::metadata(&canonical)?.is_dir() {
        Ok(canonical)
    } else {
        canonical
            .parent()
            .map(Path::to_path_buf)
            .context("input has no parent directory")
    }
}

// Compare fresh sidecar observations (including hashes) with the directory plan.
// A changed or ambiguous claim must go through normal admission and reporting.
fn unchanged_movie_sidecars(command: &LaunchCommand, path: &Path) -> bool {
    let [.., xmp, xmp_claim, aae, aae_claim] = command.args.as_slice() else {
        return false;
    };
    xmp == "--planned-xmp"
        && xmp_claim != r#""ambiguous""#
        && aae == "--planned-aae"
        && aae_claim == r#""absent""#
        && foundation::batch::planned_source::encode_single_source_sidecars(path).is_ok_and(
            |(current_xmp, current_aae)| &current_xmp == xmp_claim && &current_aae == aae_claim,
        )
}

// Shared metadata does not authorize splitting a proven Live Photo into standalone files.
// Keep both resources under a single IMG inventory item. Never pull a companion
// from outside the observed selection, or take a single-file worker's deletion path.
fn plan_live_photos(scan: &mut ContentScan, commands: &mut Vec<LaunchCommand>) {
    let movies = scan
        .entries
        .iter()
        .filter(|item| {
            item.route == ScanRoute::Video
                && !item.selected
                && item
                    .source
                    .path()
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("mov"))
        })
        .map(|item| (item.source.path().with_extension(""), &item.source))
        .collect::<std::collections::HashMap<_, _>>();
    commands.retain(|command| {
        let [still] = command.sources.as_slice() else {
            return true;
        };
        if command.pipeline_label() != "IMG"
            || !still
                .path()
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("heic"))
        {
            return true;
        }
        let Some(&movie) = movies.get(&still.path().with_extension("")) else {
            return true;
        };
        let pair = foundation::advanced_photos::LivePair {
            still: still.clone(),
            movie: movie.clone(),
        };
        if pair.verify().is_err() {
            return true;
        }
        scan.live_photos.push(pair);
        false
    });
}

fn shared_live_photo(command: &LaunchCommand) -> bool {
    let ([source], [.., xmp, claim, aae, attachment]) =
        (command.sources.as_slice(), command.args.as_slice())
    else {
        return false;
    };
    if xmp != "--planned-xmp"
        || claim != r#""ambiguous""#
        || aae != "--planned-aae"
        || attachment != r#""absent""#
    {
        return false;
    }
    let path = source.path();
    let Ok(companions) = foundation::live_photo::find_live_companions(path) else {
        return false;
    };
    let [other] = companions.as_slice() else {
        return false;
    };
    let (still, movie) = match command.pipeline_label() {
        "IMG" => (path, other.as_path()),
        "VID" => (other.as_path(), path),
        _ => return false,
    };
    matches!(
        foundation::live_photo::inspect_identifier_pair(
            still,
            movie,
            Instant::now() + std::time::Duration::from_secs(5)
        ),
        foundation::live_photo::LivePhotoIdentifierEvidence::Match
    ) && shared_packet_only(still, movie)
        && source.verify_unchanged().is_ok()
}

fn shared_packet_only(still: &Path, movie: &Path) -> bool {
    use foundation::metadata::find_xmp_and_aae;
    matches!((find_xmp_and_aae(still), find_xmp_and_aae(movie)),
        (Ok(a), Ok(b)) if a.xmp.is_some() && a.aae.is_none() && a == b)
}

// Fresh Photos and in-place runs do not need an adjacent copy for a skip.
fn retain_policy_blocked_movies(
    commands: &mut Vec<LaunchCommand>,
    deleting: bool,
) -> Result<usize> {
    let total = commands.len();
    let videos = commands
        .iter()
        .filter(|item| item.pipeline_label() == "VID")
        .count();
    if videos == 0 {
        return Ok(0);
    }
    println!("[POLICY] Checking lossless route eligibility for {videos} videos before dispatch");
    let progress = foundation::progress::FileStageProgress::new(
        u64::try_from(videos)?,
        foundation::progress::FileProgressStage::VideoProcessing,
    );
    let mut checked = 0u64;
    for command in std::mem::take(commands) {
        foundation::batch_control::checkpoint()?;
        if command.pipeline_label() != "VID" {
            commands.push(command);
            continue;
        }
        let blocked = matches!(command.sources.as_slice(), [source] if
            foundation::video_detection::movie_blocked_by_exact_policy(source.path(), deleting)
            && unchanged_movie_sidecars(&command, source.path())
            && source.verify_unchanged().is_ok());
        checked += 1;
        progress.set(checked);
        if blocked {
            continue;
        }
        commands.push(command);
    }
    Ok(total - commands.len())
}

fn plan_routed_pipeline_commands(
    args: &Args,
    project_root: &Path,
    scan: &ContentScan,
    fail_fast: bool,
) -> Result<Vec<LaunchCommand>> {
    let commands = plan_routed_pipeline_commands_unbound(args, project_root, scan, fail_fast)?;
    let bound = bind_scanned_sources(commands, scan)?;
    scan.verify_directories()?;
    Ok(bound)
}

fn scanned_sidecars(scan: &ContentScan) -> impl Fn(&Path) -> Result<(String, String)> + '_ {
    use foundation::batch::planned_source::{
        PlannedSidecarIndex, SidecarKind, encode_single_source_sidecars,
    };
    let mut xmp_sources = std::collections::HashMap::new();
    let mut aae_sources = std::collections::HashMap::new();
    for entry in &scan.entries {
        if entry.route == ScanRoute::Sidecar {
            xmp_sources.insert(entry.source.path(), &entry.source);
        }
        if entry.route == ScanRoute::CopyOnly
            && entry
                .source
                .path()
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("aae"))
        {
            aae_sources.insert(entry.source.path(), &entry.source);
        }
    }
    let media = || {
        scan.entries
            .iter()
            .filter(|entry| entry.route.is_media())
            .map(|entry| entry.source.path())
    };
    let xmp_index =
        PlannedSidecarIndex::new(SidecarKind::Xmp, xmp_sources.keys().copied(), media());
    let aae_index =
        PlannedSidecarIndex::new(SidecarKind::Aae, aae_sources.keys().copied(), media());
    move |input| {
        if scan.source_root.is_none() {
            return encode_single_source_sidecars(input);
        }
        Ok((
            xmp_index.encode_for(input, &xmp_sources)?,
            aae_index.encode_for(input, &aae_sources)?,
        ))
    }
}

fn bind_scanned_sources(
    commands: Vec<LaunchCommand>,
    scan: &ContentScan,
) -> Result<Vec<LaunchCommand>> {
    use foundation::batch::planned_source::PlannedSource;
    let mut image_sources = std::collections::HashMap::new();
    let mut video_sources = std::collections::HashMap::new();
    for entry in &scan.entries {
        if !entry.selected {
            continue;
        }
        let sources = match entry.route {
            ScanRoute::Image => &mut image_sources,
            ScanRoute::Video => &mut video_sources,
            ScanRoute::Unclassified | ScanRoute::Sidecar | ScanRoute::CopyOnly => continue,
        };
        let path = entry.source.path();
        anyhow::ensure!(
            sources.insert(path.as_os_str(), &entry.source).is_none(),
            "media worker source was not uniquely observed during preflight: {}",
            path.display()
        );
    }
    anyhow::ensure!(
        image_sources.len() == scan.img_count && video_sources.len() == scan.vid_count,
        "scanned media source identities do not cover the routed inventory"
    );
    if image_sources.is_empty() && video_sources.is_empty() {
        return Ok(Vec::new());
    }
    let sidecars = scanned_sidecars(scan);
    commands
        .into_iter()
        .map(|mut command| {
            let sources = match command.pipeline_label() {
                "IMG" => &image_sources,
                "VID" => &video_sources,
                _ => return Ok(command),
            };
            let input = command
                .args
                .get(1)
                .context("media worker command omitted its input")?;
            let input = Path::new(input);
            let source = *sources.get(input.as_os_str()).with_context(|| {
                format!(
                    "media worker source was not uniquely observed during preflight: {}",
                    input.display()
                )
            })?;
            let (xmp_claim, aae_claim) = sidecars(input)?;
            command.args.extend([
                "--planned-source".to_owned(),
                PlannedSource::encode(source)?,
                "--planned-xmp".to_owned(),
                xmp_claim,
                "--planned-aae".to_owned(),
                aae_claim,
            ]);
            Ok(command.with_sources(vec![source.clone()]))
        })
        .collect()
}

fn plan_routed_pipeline_commands_unbound(
    args: &Args,
    project_root: &Path,
    scan: &ContentScan,
    _fail_fast: bool,
) -> Result<Vec<LaunchCommand>> {
    let target = args.inputs.first().context("input required")?;
    if scan.img_count == 0 && scan.vid_count == 0 && scan.probe_failures > 0 {
        return Ok(Vec::new());
    }
    if fs::metadata(target)?.is_file() {
        return plan_cli_invocations(args, project_root, None);
    }
    let output = args
        .output
        .clone()
        .or_else(|| (!args.in_place).then(|| adjacent_output_dir(args)));
    let mut commands = Vec::new();
    let run_images = matches!(args.mode, LaunchMode::Auto | LaunchMode::Images)
        && scan.img_count > 0
        && processing_filter(args).accepts_image();
    let run_videos = matches!(args.mode, LaunchMode::Auto | LaunchMode::Videos)
        && scan.vid_count > 0
        && processing_filter(args).accepts_video();
    if run_images {
        for rel in &scan.routed_images {
            let mut file_args = args.clone();
            file_args.inputs = vec![target.join(rel)];
            file_args.output.clone_from(&output);
            file_args.base_dir = Some(target.clone());
            commands.push(rust_run_command(
                project_root,
                "img",
                &file_args,
                &file_args.inputs[0],
            )?);
        }
    }
    if run_videos {
        for rel in &scan.routed_videos {
            let mut file_args = args.clone();
            file_args.inputs = vec![target.join(rel)];
            file_args.output.clone_from(&output);
            file_args.base_dir = Some(target.clone());
            commands.push(rust_run_command(
                project_root,
                "vid",
                &file_args,
                &file_args.inputs[0],
            )?);
        }
    }
    Ok(commands)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputWorkerOutcome {
    Incomplete,
    NoConversion,
    ReportedConversion,
}

enum AdjacentVerification {
    Verified,
    NoOutputRequired,
    MissingOutput,
}

fn run_post_adjacent_steps(
    args: &Args,
    project_root: &Path,
    session: &AppSession,
    scan: &ContentScan,
    summary: &mut PipelineSummary,
    reported_conversion: bool,
) -> Result<AdjacentVerification> {
    foundation::batch_control::checkpoint()?;
    let target = args.inputs.first().context("input required")?;
    let output = adjacent_output_dir(args);
    let selected = scan.img_count > 0 || scan.vid_count > 0;
    if output_resource_check_dir(&output)? != output {
        if reported_conversion {
            if scan.img_count > 0 {
                summary.img.converted_bytes_invalid = true;
            }
            if scan.vid_count > 0 {
                summary.vid.converted_bytes_invalid = true;
            }
            bail!(
                "worker reported a conversion but the expected output directory is missing: {}",
                output.display()
            );
        }
        return Ok(if selected {
            AdjacentVerification::MissingOutput
        } else {
            AdjacentVerification::NoOutputRequired
        });
    }
    // A previously absent output can appear between admission and this conditional sync.
    if !selected {
        let (_, free) = dev::infra::system_checks::volume_capacity(&fs::canonicalize(&output)?)?;
        dev::infra::system_checks::require_disk_capacity(
            &output,
            free,
            minimum_free_disk_bytes(0)?,
        )?;
    }
    finalize_handoff_preservation(target, &output, session)?;
    sync_non_media_files(target, &output, scan, Some(session.session_audit()))?;
    // Bind only this input group's confirmed rejections to its own verifier.
    for entry in scan.entries.iter().filter(|entry| entry.selected) {
        if summary
            .inventory_failures
            .get(entry.source.path().to_string_lossy().as_ref())
            != Some(&WORKER_FILE_REJECTED)
        {
            continue;
        }
        let rejection = InventoryRejection {
            relative_path: entry
                .relative_path
                .to_str()
                .context("invalid rejected path")?
                .to_owned(),
            blake3: entry.source.content_blake3(),
            reason: WORKER_FILE_REJECTED.into(),
        };
        dev::infra::log_paths::append_jsonl_audit_record(
            session.session_audit(),
            &format!(
                "{INVENTORY_REJECTED_PREFIX}{}",
                serde_json::to_string(&rejection)?
            ),
        )?;
    }
    foundation::batch_control::checkpoint()?;
    draw_separator("Auto Verification");
    println!(
        "   {} Running unified integrity verification via Rust verify...",
        pick_symbol("🔍", "[CHECK]")
    );
    let verify = run_unified_verification(
        &cli_binary(project_root, "verify"),
        target,
        Some(&output),
        processing_filter(args),
        Some(session.session_audit()),
        session.log_dir(),
        session.stamp(),
        dev::infra::drag_drop::VerificationFlags {
            include_logs: true,
            auto_mode: true,
            fast_img: dev::infra::drag_drop::VerifyFastImgMode::None,
            strategy: args.delivery_strategy().map(str::to_owned),
        },
    )?;
    session.record_history_verification(&verify, target, &output, None)?;
    merge_verification_outcome(summary, &verify)?;
    if args.delete_source {
        anyhow::ensure!(
            verify.warnings == Some(false),
            "local verification has unresolved warnings; sources retained"
        );
    }
    Ok(AdjacentVerification::Verified)
}

fn excluded_entire_input(plan: &Args, scan: &ContentScan) -> bool {
    !plan.resume
        && !plan.retry
        && (scan.excluded_regular_count > 0 || scan.probe_failures > 0)
        && scan.img_count == 0
        && scan.vid_count == 0
}

// Advanced Photos accepts one input. A fresh VID scan can account for every
// selected movie before dispatch, while unrelated probe failures stay visible.
fn only_preflight_movie_skips(
    plan: &Args,
    scan: &ContentScan,
    outcome: InputWorkerOutcome,
    summary: &PipelineSummary,
) -> bool {
    !plan.resume
        && !plan.retry
        && !plan.retry_failed
        && processing_filter(plan) == ProcessingFilter::VideosOnly
        && outcome == InputWorkerOutcome::NoConversion
        && scan.img_count == 0
        && scan.vid_count > 0
        && scan.recovered_videos.is_empty()
        && scan.live_photos.is_empty()
        && !summary.has_image_stats()
        && summary.vid.only_prelaunch_rejections
        && summary.vid.counts_complete()
        && summary.vid.unprocessed == Some(0)
        && summary.vid.succeeded == 0
        && summary.vid.skipped == scan.vid_count
        && summary.vid.ignored == scan.excluded_regular_count
        && summary.vid.failed == scan.probe_failures
}

fn photos_selection<'a>(
    plan: &Args,
    scan: &'a ContentScan,
    summary: &PipelineSummary,
) -> foundation::advanced_photos::Selection<'a> {
    let filter = processing_filter(plan);
    foundation::advanced_photos::Selection {
        resume: plan.resume || plan.retry,
        sources: scan
            .entries
            .iter()
            .filter(|entry| {
                entry.selected
                    && entry.probe_failure.is_none()
                    && !summary
                        .inventory_failures
                        .contains_key(entry.source.path().to_string_lossy().as_ref())
                    && match entry.route {
                        ScanRoute::Image => filter.accepts_image(),
                        ScanRoute::Video => filter.accepts_video(),
                        ScanRoute::Unclassified | ScanRoute::Sidecar | ScanRoute::CopyOnly => false,
                    }
            })
            .map(|entry| entry.relative_path.as_os_str())
            .collect(),
    }
}

fn finish_in_place_repairs(scan: &ContentScan, removed: &mut usize) -> Result<()> {
    use foundation::pipeline::verification::FinalInputObservation;

    let sidecars = scanned_sidecars(scan);
    for &index in &scan.recovered_videos {
        foundation::batch_control::checkpoint()?;
        let source = &scan.entries[index].source;
        let input = source.path();
        let output = match foundation::format_detect::detect_regular_file_format(input)? {
            foundation::format_detect::FormatKind::Mp4 => {
                input.with_added_extension("repaired.mp4")
            }
            _ => input.with_added_extension("repaired.gif"),
        };
        let (xmp, aae) = sidecars(input)?;
        let recheck = || -> Result<()> {
            source.verify_unchanged()?;
            foundation::batch::planned_source::verify_sidecars_before_launch(
                &xmp,
                Some(&aae),
                input,
            )?;
            Ok(())
        };
        recheck()?;
        let original = FinalInputObservation::capture(input)?;
        let delivered = FinalInputObservation::capture(&output)?;
        anyhow::ensure!(
            original.blake3() == source.content_blake3(),
            "Video repair source changed after discovery"
        );
        foundation::gif_recovery::Destination::Local.verify_video_repair(&original, &delivered)?;
        recheck()?;
        anyhow::ensure!(
            foundation::image::live_photo::find_live_companions(input)?.is_empty(),
            "Live Photo companion found before video repair cleanup"
        );
        foundation::batch_control::checkpoint()?;
        foundation::checkpoint::safe_delete_original_observed(
            input, &output, 1, &original, &delivered,
        )?;
        *removed += 1;
    }
    Ok(())
}

fn finish_standard_workers(
    project_root: &Path,
    session: Option<&AppSession>,
    plans: &[Args],
    scans: &[ContentScan],
    completed_workers: &[InputWorkerOutcome],
    summary: &mut PipelineSummary,
    error_mode: BatchErrorMode,
) -> Result<()> {
    foundation::batch_control::checkpoint()?;
    anyhow::ensure!(
        plans.len() == scans.len() && plans.len() == completed_workers.len(),
        "standard finalization scope does not match inventory and worker outcomes"
    );
    let mut incomplete = completed_workers.contains(&InputWorkerOutcome::Incomplete);
    let mut first_error = None;
    let mut repaired_deleted = 0;
    let outcome = (|| {
        for (index, (plan, scan)) in plans.iter().zip(scans).enumerate() {
            let excluded = excluded_entire_input(plan, scan);
            if (excluded && !advanced_photos_requested())
                || completed_workers[index] == InputWorkerOutcome::Incomplete
            {
                continue;
            }
            if plan.in_place {
                if plan.delete_source && !scan.recovered_videos.is_empty() {
                    finish_in_place_repairs(scan, &mut repaired_deleted)?;
                }
                continue;
            }
            let scoped = input_audit_session(session, index, plans.len());
            let Some(session) = scoped.as_ref() else {
                anyhow::ensure!(
                    !advanced_photos_requested(),
                    "PEMIA_DELIVERY_MISMATCH: Photos import has no session for its delivery receipt"
                );
                continue;
            };
            if advanced_photos_requested() {
                let source = advanced_source_root(&plan.inputs[0])?;
                let output = plan
                    .output
                    .as_deref()
                    .context("missing Photos delivery directory")?;
                let run_id = session
                    .run_id()
                    .context("missing advanced Photos run identity")?;
                let activity = foundation::image::PhotosImportActivity::snapshot();
                let joint = if excluded {
                    0
                } else {
                    foundation::advanced_photos::finish_live_pairs(
                        &source,
                        output,
                        &scan.live_photos,
                    )?
                };
                let outcome = if excluded {
                    // No output lease or marker was created for this fresh, empty selection.
                    anyhow::ensure!(
                        completed_workers[index] == InputWorkerOutcome::NoConversion
                            && summary.total_succeeded() == 0,
                        "PEMIA_DELIVERY_MISMATCH: excluded selection reported a conversion"
                    );
                    Ok(foundation::advanced_photos::Receipt {
                        photos_verified: 0,
                        repaired_verified: 0,
                        source_deleted: 0,
                    })
                } else {
                    foundation::advanced_photos::finish(
                        &source,
                        output,
                        plan.delete_source,
                        summary.total_succeeded(),
                        &photos_selection(plan, scan, summary),
                        run_id,
                        &img::lossless_converter::verify_advanced_lossless_output,
                    )
                };
                let activity = activity.since();
                println!(
                    "[PHOTOS] this run: submitted={} acknowledged={}",
                    activity.submitted, activity.acknowledged
                );
                let receipt = outcome?;
                anyhow::ensure!(
                    receipt.repaired_verified
                        == summary.vid_repair.as_ref().map_or(0, |r| r.recovered),
                    "PEMIA_DELIVERY_MISMATCH: repaired videos do not match the verified Photos checkpoint"
                );
                anyhow::ensure!(
                    joint != 0
                        || receipt.photos_verified != 0
                        || (scan.img_count == 0 && scan.vid_count == 0)
                        || (activity.submitted == 0
                            && activity.acknowledged == 0
                            && receipt.source_deleted == 0
                            && only_preflight_movie_skips(
                                plan,
                                scan,
                                completed_workers[index],
                                summary
                            )),
                    "PEMIA_DELIVERY_MISMATCH: advanced Photos selection contained media but produced no verified delivery; originals retained"
                );
                let receipt = serde_json::json!({
                    "schema_version": 1, "selected_input": std::path::absolute(&plan.inputs[0])?,
                    "output_path": output, "run_id": run_id, "delete_requested": plan.delete_source,
                    "photos_verified": receipt.photos_verified + joint, "source_deleted": receipt.source_deleted,
                    "live_photos_verified": joint,
                    "repaired_verified": receipt.repaired_verified,
                    "photos_import_activity": activity,
                });
                session.append_history_event("PEMIA_ADVANCED_PHOTOS_DELIVERY", receipt.clone())?;
                println!(
                    "PEMIA_ADVANCED_PHOTOS_DELIVERY={}",
                    serde_json::to_string(&receipt)?
                );
                if joint > 0 {
                    let stats = ProcessorStats {
                        succeeded: joint,
                        failed: 0,
                        ..ProcessorStats::prelaunch_rejection()
                    };
                    println!("{}", batch_result_line("img", &stats));
                    ResultMedia::Img.record(summary, &stats);
                }
                continue;
            }
            let reused = plan.delete_source
                && (plan.resume || plan.retry)
                && completed_workers[index] == InputWorkerOutcome::NoConversion
                && foundation::advanced_local_delete::has_current_proofs(
                    &advanced_source_root(&plan.inputs[0])?,
                    plan.output
                        .as_deref()
                        .context("missing local delivery directory")?,
                    session
                        .run_id()
                        .context("missing local cleanup run identity")?,
                )?;
            let verified = if fs::metadata(&plan.inputs[0])?.is_dir() {
                run_post_adjacent_steps(
                    plan,
                    project_root,
                    session,
                    scan,
                    summary,
                    completed_workers[index] == InputWorkerOutcome::ReportedConversion,
                )
            } else if reused || completed_workers[index] == InputWorkerOutcome::ReportedConversion {
                // Single-file workers validate the committed output as part of conversion.
                Ok(AdjacentVerification::Verified)
            } else {
                Ok(AdjacentVerification::NoOutputRequired)
            };
            match verified.and_then(|verification| {
                if matches!(verification, AdjacentVerification::Verified) && plan.delete_source {
                    // The directory can contain only byte-preserved skips. Its
                    // verification is required, but it authorizes no cleanup.
                    if !reused && completed_workers[index] == InputWorkerOutcome::NoConversion {
                        println!(
                            "[CLEANUP ] No files were converted successfully. Sources retained."
                        );
                        return Ok(verification);
                    }
                    let source = advanced_source_root(&plan.inputs[0])?;
                    let output = plan
                        .output
                        .as_deref()
                        .context("missing local delivery directory")?;
                    let run_id = session
                        .run_id()
                        .context("local cleanup requires a current run identity")?;
                    let count = foundation::advanced_local_delete::finish_with_repairs(
                        &source,
                        output,
                        run_id,
                        &img::lossless_converter::verify_advanced_lossless_output,
                        &mut repaired_deleted,
                    )?;
                    println!("[CLEANUP ] {count} verified source(s) removed");
                }
                Ok(verification)
            }) {
                Ok(AdjacentVerification::MissingOutput) => incomplete = true,
                Ok(AdjacentVerification::NoOutputRequired | AdjacentVerification::Verified) => {}
                Err(error) => {
                    incomplete = true;
                    if drag_drop_error_should_abort(error_mode, &error) {
                        return Err(error);
                    }
                    eprintln!(
                        "{} post-pipeline step error: {error:#}",
                        pick_symbol("⚠️", "[WARN]")
                    );
                    first_error.get_or_insert(error);
                }
            }
        }
        Ok(())
    })();
    if (incomplete || outcome.is_err()) && summary.integrity_state == Some("CLEAN") {
        summary.integrity_state = None;
    }
    if let Some(repair) = &mut summary.vid_repair
        && repair.delete_requested
        && repair.recovered > 0
        && !advanced_photos_requested()
    {
        repair.repaired_deleted = Some(repaired_deleted);
        println!(
            "PEMIA_VID_REPAIR_CLEANUP={}",
            serde_json::json!({
                "run_id": repair.run_id,
                "delivery": repair.delivery,
                "repaired_deleted": repaired_deleted,
            })
        );
        if !incomplete && outcome.is_ok() {
            anyhow::ensure!(
                repaired_deleted == repair.recovered,
                "Video repair cleanup did not confirm every requested source removal"
            );
        }
    }
    outcome?;
    // The last verifier may finish successfully while a stop request is pending.
    // Its measured result remains recorded, but the batch still reaches a stop boundary.
    foundation::batch_control::checkpoint()?;
    first_error.map_or(Ok(()), Err)
}

fn saved_photos_inspection<T>(result: Result<T>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.chain().any(|cause| cause.is::<foundation::fast_img::MissingPhotosIdentifiers>()) => {
            Err(error.context("MFB_SAVED_PHOTOS_IDENTIFIERS_MISSING: saved Photos identifiers are missing from the selected library"))
        }
        Err(_) => Ok(None),
    }
}

/// A clean discovery with no admissions has neither a checkpoint nor an output to verify.
fn verify_photos_worker_result(
    report: Option<serde_json::Value>,
    stats: &ProcessorStats,
    photos: bool,
) -> Result<Option<serde_json::Value>> {
    if photos && stats.exit_code == 0 {
        let current = report.as_ref().context(
            "PEMIA_DELIVERY_MISMATCH: Photos worker exited successfully without a delivery receipt",
        )?;
        let activity: foundation::image::PhotosImportActivity =
            serde_json::from_value(current["photos_import_activity"].clone()).context(
                "PEMIA_DELIVERY_MISMATCH: Photos worker omitted valid current-run import activity",
            )?;
        anyhow::ensure!(
            activity.acknowledged <= activity.submitted,
            "PEMIA_DELIVERY_MISMATCH: Photos acknowledgements exceed submissions"
        );
        // Empty inventory is checked against the filesystem before finalization.
        if current["discovery_outcome"].as_str() == Some("no_eligible_sources") {
            anyhow::ensure!(
                activity.submitted == 0,
                "PEMIA_DELIVERY_MISMATCH: empty inventory conflicts with Photos submissions"
            );
        } else {
            anyhow::ensure!(
                stats.succeeded > 0
                    && current["photos_verified"].as_u64() == Some(u64::try_from(stats.succeeded)?),
                "PEMIA_DELIVERY_MISMATCH: Photos worker success lacks matching verified library items"
            );
        }
    }
    Ok(report)
}

fn fast_img_no_delivery_required(
    report: Option<&serde_json::Value>,
    stats: &ProcessorStats,
    source: &Path,
    output: &Path,
    selected: Option<&foundation::batch::DiscoveredSource>,
) -> Result<bool> {
    let Some(report) =
        report.filter(|value| value["discovery_outcome"].as_str() == Some("no_eligible_sources"))
    else {
        return Ok(false);
    };
    anyhow::ensure!(
        stats.exit_code == 0
            && stats.counts_complete()
            && stats.unprocessed == Some(0)
            && stats.succeeded == 0
            && stats.failed == 0
            && stats.skipped == 0
            && report["source_directory"].as_str().map(Path::new) == Some(source)
            && report["output_directory"].as_str().map(Path::new) == Some(output)
            && report["ignored"].as_u64() == Some(u64::try_from(stats.ignored)?)
            && [
                "succeeded",
                "skipped",
                "failed",
                "unprocessed",
                "encoded",
                "photos_verified",
                "source_retained"
            ]
            .into_iter()
            .all(|key| report[key].as_u64() == Some(0))
            && [
                "primary_verification_complete",
                "primary_cleanup_complete",
                "photos_delivery_deferred",
                "retained_only_complete"
            ]
            .into_iter()
            .all(|key| report[key].as_bool() == Some(false))
            && report
                .get("finalization_error")
                .is_some_and(serde_json::Value::is_null)
            && report["original_delivery"].is_null()
            && report["photos_quarantine_blocked"].is_null()
            && report["retention_unknown_reason"].is_null()
            && matches!(fs::symlink_metadata(output), Err(error) if error.kind() == std::io::ErrorKind::NotFound)
            && matches!(foundation::pipeline::verification::read_marker(output), Err(error) if error.kind() == std::io::ErrorKind::NotFound),
        "no-eligible-input receipt conflicts with the current worker outcome or saved delivery"
    );
    if let Some(selected) = selected {
        anyhow::ensure!(
            stats.ignored == 1,
            "selected file is missing from the completed scan"
        );
        selected.verify_unchanged()?;
    }
    Ok(true)
}

fn run_fast_img_post_success(
    args: &Args,
    project_root: &Path,
    session: &AppSession,
    summary: &mut PipelineSummary,
    output_dir: &Path,
    failed_sources_verified: Option<usize>,
    source_root: Option<&Path>,
    recovery: Option<&foundation::pipeline::verification::WorkingCopyMarker>,
    selected_file: Option<&foundation::batch::DiscoveredSource>,
) -> Result<()> {
    let verify_bin = cli_binary(project_root, "verify");
    let recovery_digest = recovery
        .map(fast_img_cleanup_checkpoint_digest)
        .transpose()?;
    let record_blocked = |receipt: OutputCleanupReceipt| -> Result<()> {
        let outcome = receipt.outcome;
        session.record_output_cleanup(receipt)?;
        if let (Some(marker), Some(digest)) = (recovery, recovery_digest.as_deref()) {
            record_photos_cleanup_recovery(session, marker, digest, outcome, false)?;
        }
        Ok(())
    };
    let failed_only = recovery.is_none()
        && foundation::fast_img_store::failed_retry_context(output_dir)?.is_some();
    let cleanup_output_path =
        std::path::absolute(output_dir).context("resolve output cleanup receipt path")?;

    draw_separator("Auto Verification");
    println!(
        "   {} Running fast-img delivery verification via Rust verify...",
        pick_symbol("🔍", "[CHECK]")
    );
    let target = selected_file
        .map(foundation::batch::DiscoveredSource::path)
        .or_else(|| args.inputs.first().map(PathBuf::as_path))
        .context("input required")?;
    let selected_digest = selected_file.map(foundation::batch::DiscoveredSource::content_blake3);
    let verification = (|| {
        let selected_marker = if let Some(digest) = &selected_digest {
            let marker = foundation::pipeline::verification::read_marker(output_dir)
                .context(IntegrityUnavailableReason::Checkpoint)?;
            foundation::fast_img_store::verify_single_source_scope(&marker, target, digest)
                .context(IntegrityUnavailableReason::Checkpoint)?;
            Some(marker)
        } else {
            None
        };
        let mode = if let Some(digest) = &recovery_digest {
            dev::infra::drag_drop::VerifyFastImgMode::PhotosCleanupRecovery(digest.clone())
        } else {
            dev::infra::drag_drop::VerifyFastImgMode::Delivery {
                selected_source_blake3: selected_digest,
            }
        };
        run_unified_verification(
            &verify_bin,
            target,
            Some(output_dir),
            processing_filter(args),
            Some(session.session_audit()),
            session.log_dir(),
            session.stamp(),
            dev::infra::drag_drop::VerificationFlags {
                include_logs: false,
                auto_mode: true,
                fast_img: mode,
                strategy: args.delivery_strategy().map(str::to_owned),
            },
        )
        .map(|verified| (verified, selected_marker))
    })();
    let (verify, selected_marker) = match verification {
        Ok(verify) => verify,
        Err(error) => {
            let error = match error.downcast_ref::<IntegrityUnavailableReason>().copied() {
                Some(reason) => error.context(FastImgIndependentVerificationUnavailable(reason)),
                None => error,
            };
            let receipt = if args.shortest_path {
                OutputCleanupReceipt::verification_blocked(&cleanup_output_path)
            } else {
                OutputCleanupReceipt::not_requested(&cleanup_output_path)
            };
            if let Err(receipt_error) = record_blocked(receipt) {
                return Err(error.context(format!(
                    "also failed to persist output cleanup receipt: {receipt_error:#}"
                )));
            }
            return Err(error);
        }
    };
    let counts = verify
        .integrity_summary
        .as_ref()
        .context("fast-img verifier omitted its machine integrity summary")?;
    println!(
        "[VERIFY] inventory: {} optimized, {} skipped, {} failed; processing counters unchanged",
        counts.optimized_count, counts.skipped_count, counts.failed_count
    );
    record_fast_img_verification_before_cleanup(
        session,
        &verify,
        target,
        output_dir,
        failed_sources_verified,
        recovery.zip(recovery_digest.as_deref()),
        || {
            summary.integrity_state = verify
                .warnings
                .map(|w| if w { "WARNINGS" } else { "CLEAN" });
            summary.integrity_issue_count = verify.issue_count;
            if !args.shortest_path || !args.delete_source {
                return Ok(OutputCleanupReceipt::not_requested(&cleanup_output_path));
            }
            if verify.warnings != Some(false) {
                return Ok(OutputCleanupReceipt::verification_blocked(
                    &cleanup_output_path,
                ));
            }
            if counts.retained_local_aae.is_some_and(|count| count > 0) {
                return Ok(OutputCleanupReceipt::retained_local_companions(
                    &cleanup_output_path,
                ));
            }
            let mut receipt = if let Some(recovered) = recovery {
                recover_fast_img_shortest_path_output_dir(recovered)
            } else if let Some(selected) = &selected_marker {
                dev::infra::drag_drop::delete_selected_fast_img_outputs(selected)
            } else {
                delete_fast_img_shortest_path_output_dir(output_dir)
            };
            receipt.output_path = cleanup_output_path.clone();
            match receipt.outcome {
                OutputCleanupOutcome::Removed | OutputCleanupOutcome::AlreadyAbsent => {}
                OutputCleanupOutcome::Residual => {
                    eprintln!(
                        "   {} Shortest Path cleanup left residual files in {}",
                        pick_symbol("⚠️", "[WARN]"),
                        output_dir.display()
                    );
                }
                OutputCleanupOutcome::Failed => {
                    eprintln!(
                        "   {} Shortest Path cleanup failed for {}: {}",
                        pick_symbol("❌", "[ERROR]"),
                        output_dir.display(),
                        receipt.error.as_deref().unwrap_or("unknown cleanup error")
                    );
                }
                OutputCleanupOutcome::NotRequested | OutputCleanupOutcome::VerificationBlocked => {
                    bail!("output cleanup returned an unattempted outcome after execution");
                }
            }
            Ok(receipt)
        },
    )?;
    if recovery.is_some() {
        anyhow::ensure!(
            verify.warnings == Some(false),
            "Fast IMG cleanup recovery verification found unresolved evidence"
        );
    }
    if args.shortest_path
        && verify.warnings == Some(false)
        && !failed_only
        && selected_file.is_none()
        && let Some(source_root) = source_root
    {
        let historical = observe_historical_fast_img_outputs(
            source_root,
            args.delivery_strategy().unwrap_or("jxl"),
            &cleanup_output_path,
        );
        let recorded = serde_json::to_value(historical)
            .map_err(anyhow::Error::from)
            .and_then(|payload| {
                session.append_history_event("MFB_HISTORY_HISTORICAL_OUTPUT_CLEANUP", payload)
            });
        if let Err(error) = recorded {
            eprintln!(
                "[WARN] Historical working-copy cleanup details could not be saved in Processing History: {error:#}"
            );
        }
    }
    Ok(())
}

fn record_photos_cleanup_recovery(
    session: &AppSession,
    marker: &foundation::pipeline::verification::WorkingCopyMarker,
    checkpoint_blake3: &str,
    outcome: OutputCleanupOutcome,
    verified: bool,
) -> Result<()> {
    anyhow::ensure!(
        outcome != OutputCleanupOutcome::NotRequested
            && verified == (outcome != OutputCleanupOutcome::VerificationBlocked),
        "invalid cleanup recovery verification and outcome combination"
    );
    let payload = serde_json::json!({
        "schema_version": 1,
        "run_id": session.run_id().context("cleanup recovery requires an attempt identity")?,
        "source_path": marker.src_dir,
        "output_path": marker.working_copy,
        "strategy": marker.strategy,
        "checkpoint_blake3": checkpoint_blake3,
        "outcome": outcome,
        "verified": verified,
    });
    session.append_history_event("MFB_HISTORY_PHOTOS_CLEANUP_RECOVERY", payload.clone())?;
    writeln!(io::stdout().lock(), "MFB_PHOTOS_CLEANUP_RECOVERY={payload}")
        .context("write cleanup recovery result")
}

fn record_fast_img_verification_before_cleanup(
    session: &AppSession,
    verification: &dev::infra::drag_drop::VerifyOutcome,
    source: &Path,
    output: &Path,
    failed_sources_verified: Option<usize>,
    recovery: Option<(&foundation::pipeline::verification::WorkingCopyMarker, &str)>,
    cleanup: impl FnOnce() -> Result<OutputCleanupReceipt>,
) -> Result<()> {
    session
        .record_history_verification(
            verification,
            source,
            output,
            failed_sources_verified.filter(|_| verification.warnings == Some(false)),
        )
        .context("save independent verification before output cleanup")?;
    let receipt = cleanup()?;
    let cleanup_error = (receipt.outcome == OutputCleanupOutcome::Failed).then(|| {
        format!(
            "fresh Photos/output cleanup verification failed; remaining outputs retained: {}",
            receipt
                .error
                .as_deref()
                .unwrap_or("output cleanup failed without a diagnostic")
        )
    });
    let outcome = receipt.outcome;
    let recorded = session
        .record_output_cleanup(receipt)
        .context("save output cleanup outcome after independent verification")
        .and_then(|()| {
            if let Some((marker, digest)) = recovery {
                record_photos_cleanup_recovery(
                    session,
                    marker,
                    digest,
                    outcome,
                    verification.warnings == Some(false),
                )?;
            }
            Ok(())
        });
    if let Some(error) = cleanup_error {
        recorded.context(error.clone())?;
        bail!(error);
    }
    recorded
}

fn run_fast_img_restore_post_success(
    args: &Args,
    project_root: &Path,
    session: &AppSession,
    summary: &mut PipelineSummary,
    output_dir: &Path,
    selected_file: bool,
) -> Result<()> {
    draw_separator("Auto Verification");
    println!(
        "   {} Running fast-img restore verification via Rust verify...",
        pick_symbol("🔍", "[CHECK]")
    );
    let target = args.inputs.first().context("input required")?;
    let verify = run_unified_verification(
        &cli_binary(project_root, "verify"),
        target,
        Some(output_dir),
        processing_filter(args),
        Some(session.session_audit()),
        session.log_dir(),
        session.stamp(),
        dev::infra::drag_drop::VerificationFlags {
            include_logs: false,
            auto_mode: true,
            fast_img: dev::infra::drag_drop::VerifyFastImgMode::Restore { selected_file },
            strategy: args.delivery_strategy().map(str::to_owned),
        },
    )?;
    summary.integrity_state = verify
        .warnings
        .map(|w| if w { "WARNINGS" } else { "CLEAN" });
    summary.integrity_issue_count = verify.issue_count;
    session.record_history_verification(&verify, target, output_dir, None)?;
    let counts = verify
        .integrity_summary
        .as_ref()
        .context("restore-jpeg verifier omitted its machine integrity summary")?;
    println!(
        "[VERIFY] restore inventory: {} restored, {} skipped, {} failed; processing counters unchanged",
        counts.optimized_count, counts.skipped_count, counts.failed_count
    );
    anyhow::ensure!(
        !counts.has_warnings,
        "JPEG restoration has {} unverified integrity issue(s); see the verification report",
        counts.issue_count
    );
    Ok(())
}

fn fast_img_source_root_for_run(target: &Path) -> Result<PathBuf> {
    let canonical = foundation::media_conversion_gate::canonicalize_for_tool_input(target);
    if canonical.is_file() {
        return canonical.parent().map(Path::to_path_buf).with_context(|| {
            format!(
                "fast-img single-file input has no parent: {}",
                canonical.display()
            )
        });
    }
    Ok(canonical)
}

#[derive(serde::Serialize)]
struct DeliveryPreview {
    count: usize,
    directory: Option<PathBuf>,
}

// The Mac queue launches one worker per input. Check all roots together before
// the first one starts, but ask each worker's normal single-input planner.
fn preview_delivery(args: &Args) -> Result<DeliveryPreview> {
    use foundation::delivery_codec_strategy::RegularLocalDestination;
    anyhow::ensure!(!args.inputs.is_empty(), "select an input");
    let inputs = checked_input_paths(&args.inputs)?;
    let adjacent = !args.shortest_path
        && !advanced_photos_requested()
        && !args.in_place
        && RegularLocalDestination::requested()? != Some(RegularLocalDestination::InPlace);
    let mut outputs = BTreeSet::new();
    let mut directory = None;
    let mut item = args.clone();
    item.inputs.truncate(1);
    for (index, input) in args.inputs.iter().enumerate() {
        item.inputs[0].clone_from(input);
        if !adjacent {
            validate_media_options(&item)?;
            continue;
        }
        let output = preview_adjacent_directory(&item)?;
        let resolved = resolve_planned_output(&output)?;
        // Fast IMG groups sibling files by parent. A fresh directory is not
        // reserved until execution; the next worker resolves it again.
        if item.mode == LaunchMode::FastImg
            && outputs.contains(&resolved)
            && item.output.is_none()
            && !resolved.try_exists()?
        {
            continue;
        }
        check_output_path(&inputs, &mut outputs, &resolved)?;
        if index == 0 {
            directory = Some(output);
        }
    }
    Ok(DeliveryPreview {
        count: args.inputs.len(),
        directory,
    })
}

// Keep the home screen on the same planners as execution. A checkpoint's
// private staging area is never a user-facing destination.
fn preview_adjacent_directory(args: &Args) -> Result<PathBuf> {
    use foundation::delivery_codec_strategy::RegularLocalDestination;

    let [input] = args.inputs.as_slice() else {
        bail!("preview one selected input at a time");
    };
    validate_media_options(args)?;
    let local = RegularLocalDestination::requested()?;
    anyhow::ensure!(
        !args.shortest_path
            && !advanced_photos_requested()
            && !args.in_place
            && local != Some(RegularLocalDestination::InPlace),
        "an adjacent folder was not selected"
    );
    let metadata = fs::metadata(input)?;
    anyhow::ensure!(metadata.is_file() || metadata.is_dir(), "unsupported input");
    match args.mode {
        LaunchMode::FastImg => resolve_fast_img_output_for_run(args, input),
        LaunchMode::FastVid if local == Some(RegularLocalDestination::Adjacent) => Ok(
            foundation::pipeline::verification::resolve_fresh_working_copy_dir_for_delivery(
                input, false,
            )?,
        ),
        _ if mode_uses_standard_pipeline(&args.mode) => standard_input_plans(args)?
            .pop()
            .and_then(|plan| plan.output)
            .context("no adjacent output planned"),
        _ => bail!("this operation has no adjacent output"),
    }
}

fn resolve_fast_img_output_for_run(args: &Args, target: &Path) -> Result<PathBuf> {
    let source_root = fast_img_source_root_for_run(target)?;
    let live_output = if let Some(parent) = selected_failed_retry_parent(args, target)? {
        parent.child_working_copy().to_path_buf()
    } else if args.no_resume {
        foundation::pipeline::verification::resolve_fresh_working_copy_dir_for_delivery(
            &source_root,
            args.shortest_path,
        )?
    } else {
        foundation::pipeline::verification::resolve_working_copy_dir_for_delivery(
            &source_root,
            args.delivery_strategy().unwrap_or("jxl"),
            args.shortest_path,
        )?
    };
    if let Some(configured) = &args.output
        && !foundation::path_safety::same_output_location(configured, &live_output)
    {
        bail!(
            "fast-img output no longer matches live working-copy state: requested={} live={}; retry so the launcher can resolve current markers",
            configured.display(),
            live_output.display()
        );
    }
    Ok(live_output)
}

fn validate_failed_retry_input(
    parent: &foundation::fast_img_store::FailedRetryParent,
    target: &Path,
) -> Result<PathBuf> {
    match fs::symlink_metadata(target) {
        Ok(_) => fast_img_source_root_for_run(target),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            anyhow::ensure!(
                target.is_absolute()
                    && !target.components().any(|part| matches!(
                        part,
                        std::path::Component::CurDir | std::path::Component::ParentDir
                    )),
                "missing retry input must use its exact absolute saved path"
            );
            let saved = parent.marker();
            let sole_failure = (saved.failed_source_count() == 1)
                .then(|| saved.all_failed_sources().next().map(|(rel, _)| rel))
                .flatten()
                .map(|relative| saved.src_dir.join(relative));
            anyhow::ensure!(
                target == saved.src_dir || sole_failure.as_deref() == Some(target),
                "missing retry input does not match the parent's exact saved scope"
            );
            Ok(saved.src_dir.clone())
        }
        Err(error) => Err(error.into()),
    }
}

fn selected_failed_retry_parent(
    args: &Args,
    target: &Path,
) -> Result<Option<foundation::fast_img_store::FailedRetryParent>> {
    if args.retry_failed {
        return failed_retry_parent_for_run(args, target).map(Some);
    }
    if !(args.retry || args.resume) {
        return Ok(None);
    }
    let output = if let Some(output) = &args.output {
        output.clone()
    } else {
        let source = fast_img_source_root_for_run(target)?;
        let Some(child) = foundation::fast_img_store::resolve_failed_retry_child_for_source(
            &source,
            args.delivery_strategy().unwrap_or("jxl"),
        )?
        else {
            return Ok(None);
        };
        child.working_copy
    };
    let Some(context) = foundation::fast_img_store::failed_retry_context(&output)? else {
        return Ok(None);
    };
    let parent = foundation::fast_img_store::inspect_failed_retry_parent_for_delivery(
        &context.parent().working_copy,
        args.shortest_path,
    )?;
    let source = validate_failed_retry_input(&parent, target)?;
    anyhow::ensure!(
        source == parent.marker().src_dir
            && parent.marker().strategy == args.delivery_strategy().unwrap_or("jxl")
            && output == parent.child_working_copy(),
        "selected retry child belongs to a different source, strategy or output"
    );
    Ok(Some(parent))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FastImgRetryBeforeScan {
    RecoverChild,
    DiagnoseMissingSources,
}

fn fast_img_cleanup_recovery_for_run(
    args: &Args,
) -> Result<Option<foundation::pipeline::verification::WorkingCopyMarker>> {
    if args.recover_photos_cleanup {
        let (
            [source],
            Some(output),
            Some(strategy @ ("jxl" | "avif" | "gif" | "hevc-mov" | "apple-vid")),
        ) = (
            args.inputs.as_slice(),
            args.output.as_deref(),
            args.delivery_strategy(),
        )
        else {
            bail!("Photos cleanup recovery requires exact saved source, output and strategy");
        };
        anyhow::ensure!(
            args.uses_checkpoint(),
            "Photos cleanup recovery requires Fast IMG or Fast VID"
        );
        return exact_fast_img_photos_cleanup_recovery(source, output, strategy).map(Some);
    }
    let ([source], Some(output)) = (args.inputs.as_slice(), args.output.as_deref()) else {
        return Ok(None);
    };
    if !args.uses_checkpoint()
        || !args.shortest_path
        || args.dry_run
        || args.watch
        || args.retry_failed
        || !(args.retry || args.resume)
    {
        return Ok(None);
    }
    match fs::symlink_metadata(source) {
        Ok(_) => return Ok(None),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error).context("inspect Fast IMG cleanup recovery source"),
    }
    if foundation::fast_img_store::failed_retry_context(output)?.is_some() {
        return Ok(None);
    }
    exact_fast_img_photos_cleanup_recovery(
        source,
        output,
        args.delivery_strategy().unwrap_or("jxl"),
    )
    .map(Some)
}

fn fast_img_retry_before_scan(args: &Args) -> Result<Option<FastImgRetryBeforeScan>> {
    if !args.uses_checkpoint() || args.dry_run {
        return Ok(None);
    }
    let Some(target) = args.inputs.first() else {
        return Ok(None);
    };
    let Some(parent) = selected_failed_retry_parent(args, target)? else {
        return Ok(None);
    };
    let child = foundation::fast_img_store::find_failed_retry_child(
        &parent,
        &failed_retry_delivery(args)?,
    )?;
    if child
        .as_ref()
        .is_some_and(|child| child.is_delivery_complete())
    {
        return Ok(Some(FastImgRetryBeforeScan::RecoverChild));
    }
    match fs::symlink_metadata(&parent.marker().src_dir) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(if child.is_some() {
            Some(FastImgRetryBeforeScan::RecoverChild)
        } else if args.retry_failed {
            Some(FastImgRetryBeforeScan::DiagnoseMissingSources)
        } else {
            None
        }),
        Err(error) => Err(error.into()),
        Ok(_) => Ok(None),
    }
}

fn failed_retry_parent_for_run(
    args: &Args,
    target: &Path,
) -> Result<foundation::fast_img_store::FailedRetryParent> {
    let strategy = args.delivery_strategy().unwrap_or("jxl");
    let (parent, source) = if let Some(selected) = &args.retry_failed_parent {
        let parent = foundation::fast_img_store::inspect_failed_retry_parent_for_delivery(
            selected,
            args.shortest_path,
        )?;
        let source = validate_failed_retry_input(&parent, target)?;
        (parent, source)
    } else if let Some(selected) = &args.output {
        let selected = foundation::fast_img_store::failed_retry_context(selected)?.map_or_else(
            || selected.clone(),
            |context| context.parent().working_copy.clone(),
        );
        let parent = foundation::fast_img_store::inspect_failed_retry_parent_for_delivery(
            &selected,
            args.shortest_path,
        )?;
        let source = validate_failed_retry_input(&parent, target)?;
        (parent, source)
    } else {
        let source = fast_img_source_root_for_run(target)?;
        let selected = foundation::pipeline::verification::resolve_working_copy_dir_for_delivery(
            &source,
            strategy,
            args.shortest_path,
        )?;
        let selected = foundation::fast_img_store::failed_retry_context(&selected)?
            .map_or(selected, |context| context.parent().working_copy.clone());
        (
            foundation::fast_img_store::inspect_failed_retry_parent_for_delivery(
                &selected,
                args.shortest_path,
            )?,
            source,
        )
    };
    anyhow::ensure!(
        parent.marker().src_dir == source && parent.marker().strategy == strategy,
        "selected failed-only parent belongs to a different source or strategy"
    );
    Ok(parent)
}

fn failed_retry_delivery(
    args: &Args,
) -> Result<foundation::fast_img_store::FailedRetryDeliveryIntent> {
    if !args.shortest_path {
        return Ok(foundation::fast_img_store::FailedRetryDeliveryIntent::Local);
    }
    let mut loaded = foundation::runtime_config::load(args.img_config.as_deref(), false)?;
    args.photos.apply_to(&mut loaded);
    Ok(
        foundation::fast_img_store::FailedRetryDeliveryIntent::Photos {
            library_path: foundation::common_utils::explicit_photos_library_path()?,
            naming_policy: foundation::image::fast_img::photos_import_naming_policy_for(
                &loaded.config.photos,
            ),
        },
    )
}

struct FastImgTaskOutcome {
    stats: ProcessorStats,
    output: PathBuf,
    retry_request: Option<dev::app::session::FastImgRetryRequest>,
}

fn run_fast_img_task(
    args: &Args,
    project_root: &Path,
    session: &AppSession,
    retry_before_scan: Option<FastImgRetryBeforeScan>,
) -> Result<FastImgTaskOutcome> {
    let target = args.inputs.first().context("input required")?;
    let (mut command, output) = fast_img_launch_command(args, project_root, target)?;
    if !args.dry_run && retry_before_scan.is_none() {
        check_system_resources(
            &output_resource_check_dir(&output)?,
            minimum_free_disk_bytes(0)?,
        )?;
    }
    if retry_before_scan == Some(FastImgRetryBeforeScan::DiagnoseMissingSources) {
        command
            .args
            .push("--retry-failed-admission-diagnostic".into());
        if args.retry_failed_parent.is_none() {
            let parent = failed_retry_parent_for_run(args, target)?;
            command.args.extend([
                "--retry-failed-parent".into(),
                parent
                    .marker()
                    .working_copy
                    .to_str()
                    .context("failed-only parent path is not UTF-8")?
                    .to_owned(),
            ]);
        }
    }
    if !args.dry_run && !args.retry && !args.resume && !args.retry_failed {
        match foundation::fast_img_store::read_marker(&output) {
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                bind_fast_img_input_scope(&mut command, target)?;
            }
            Err(error) => {
                return Err(error).context("inspect Fast IMG output before launcher preflight");
            }
        }
    }
    let retry_request = if args.dry_run {
        None
    } else {
        selected_failed_retry_parent(args, target)?
            .map(|parent| {
                session.record_fast_img_failed_retry_request(
                    &parent,
                    &failed_retry_delivery(args)?,
                    target,
                )
            })
            .transpose()?
    };
    let media = ResultMedia::for_command(&args.mode, &command);
    let stats = command.run_collecting(args.dry_run, Some(session), false);
    match &stats {
        Ok(_) => {}
        Err(error) if error.downcast_ref::<CollectedChildError>().is_some() => {
            print_batch_result(
                media,
                &error
                    .downcast_ref::<CollectedChildError>()
                    .expect("checked")
                    .stats,
                args.dry_run,
            );
        }
        Err(error) if error.is::<WorkerAdmissionStopped>() => {}
        Err(_) => print_batch_launch_error(media, args.dry_run),
    }
    let stats = stats?;
    Ok(FastImgTaskOutcome {
        stats,
        output,
        retry_request,
    })
}

fn finish_fast_img_retry_before_scan(
    media: ResultMedia,
    session: &AppSession,
    retry: FastImgRetryBeforeScan,
    output_cursor: Option<i64>,
    outcome: Result<FastImgTaskOutcome>,
) -> Result<()> {
    let stats = match &outcome {
        Ok(outcome) => {
            println!("{}", batch_result_line(media.key(), &outcome.stats));
            &outcome.stats
        }
        Err(error) => match error.downcast_ref::<CollectedChildError>() {
            Some(collected) => &collected.stats,
            None => return outcome.map(|_| ()),
        },
    };
    let mut summary = PipelineSummary::default();
    media.record(&mut summary, stats);

    let result = outcome.and_then(|FastImgTaskOutcome { stats, retry_request, .. }| {
        let text = dev::infra::history_store::read_fast_img_finalization_since(
            session.log_dir(),
            session.stamp(),
            output_cursor.context("reused retry has no current output boundary")?,
        )?;
        let confirmed = session.record_fast_img_retry_outcome(&text, &stats, retry_request.as_ref())?;
        match retry {
            FastImgRetryBeforeScan::RecoverChild => anyhow::ensure!(
                confirmed,
                "retry recovery did not return its required durable outcome receipt"
            ),
            FastImgRetryBeforeScan::DiagnoseMissingSources => {
                anyhow::ensure!(
                    !confirmed && stats.exit_code != 0,
                    "missing-source admission diagnostic returned an unexpected successful worker outcome"
                );
                bail!("failed-only retry admission did not complete; see the recorded source diagnostics");
            }
        }
        Ok(())
    });
    if let Err(error) = session.finish_log(&summary, None) {
        return match result {
            Ok(()) => Err(error).context("write final processing summary"),
            Err(processing_error) => Err(processing_error)
                .context(format!("write final processing summary failed: {error:#}")),
        };
    }
    result
}

// Preview and execution must use exactly the same options and output binding.
fn fast_img_launch_command(
    args: &Args,
    project_root: &Path,
    target: &Path,
) -> Result<(LaunchCommand, PathBuf)> {
    target
        .to_str()
        .context("Fast IMG input path is not UTF-8")?;
    let output = resolve_fast_img_output_for_run(args, target)?;
    output
        .to_str()
        .context("Fast IMG output path is not UTF-8")?;
    let img_bin = cli_binary(project_root, "img");
    let retry = args.retry || args.resume;
    let mut command = LaunchCommand::from_argv(build_fast_img_command(
        &img_bin,
        target,
        &output,
        args.shortest_path,
        args.archive,
        retry,
        args.no_resume,
        args.delivery_strategy(),
        args.mode != LaunchMode::FastVid && (args.ultimate.unwrap_or(DRAG_DROP_CHILD_ULTIMATE)),
    ))?;
    if args.delete_source {
        command.args.push("--delete-source".into());
    }
    if args.retry_failed {
        command.args.push("--retry-failed".into());
        if let Some(parent) = &args.retry_failed_parent {
            command.args.extend([
                "--retry-failed-parent".into(),
                parent
                    .to_str()
                    .context("failed-only parent path is not UTF-8")?
                    .to_owned(),
            ]);
        }
    }
    push_img_policy_args(&mut command.args, args)?;
    let command = command.with_error_mode(args.img_error_mode);
    Ok((command, output))
}

fn bind_fast_img_input_scope(command: &mut LaunchCommand, target: &Path) -> Result<()> {
    let scope = foundation::batch::fast_img_scope::FastImgInputScope::observe(target, true)
        .context("observe Fast IMG input scope before launching the worker")?;
    command
        .args
        .push(format!("--planned-fast-img-scope={}", scope.token()));
    Ok(())
}

fn push_external_tool_snapshot_arg(command: &mut Vec<String>, args: &Args) {
    if let Some(enabled) = args.external_tool_snapshot {
        command.push(format!("--external-tool-snapshot={enabled}"));
    }
}

fn push_img_policy_args(command: &mut Vec<String>, args: &Args) -> Result<()> {
    push_external_tool_snapshot_arg(command, args);
    if let Some(enabled) = args.special_media {
        command.push(format!("--special-media={enabled}"));
    }
    if let Some(enabled) = args.prefer_mov {
        command.push(format!("--prefer-mov={enabled}"));
    }
    if let Some(enabled) = args.merge_xmp {
        command.push(format!("--merge-xmp={enabled}"));
    }
    command.extend(
        foundation::runtime_config::ToolsArgs {
            tools: args.img_tools.clone(),
        }
        .cli_arguments()?,
    );
    command.extend(args.performance.cli_arguments());
    command.extend(args.cache.cli_arguments());
    command.extend(args.photos.cli_arguments());
    if let Some(path) = &args.img_config {
        command.extend(["--config".to_owned(), path.to_string_lossy().into_owned()]);
    }
    if matches!(args.mode, LaunchMode::Auto | LaunchMode::Images) {
        if let Some(policy) = args.img_fallback_policy {
            let value = match policy {
                FallbackPolicy::Strict => "strict",
                FallbackPolicy::SameSemantics => "same-semantics",
                FallbackPolicy::Repair => "repair",
            };
            command.extend(["--fallback-policy".to_owned(), value.to_owned()]);
        }
        if let Some(policy) = args.img_tool_policy {
            let value = match policy {
                ToolPolicy::Single => "single",
                ToolPolicy::Fallback => "fallback",
            };
            command.extend(["--tool-policy".to_owned(), value.to_owned()]);
        }
        if let Some(heuristic) = args.img_quality_heuristic {
            command.push(format!("--quality-heuristic={heuristic}"));
        }
        if let Some(database) = args.img_allow_database {
            command.push(format!("--allow-database={database}"));
        }
    }
    if let Some(effort) = args.img_jpeg_effort {
        command.extend(["--jpeg-effort".to_owned(), effort.to_string()]);
    }
    if let Some(strategy) = args.img_jpeg_effort_search {
        command.extend([
            "--jpeg-effort-search".to_owned(),
            strategy.as_str().to_owned(),
        ]);
    }
    if let Some(distance) = args.img_jxl_distance {
        command.extend(["--jxl-distance".to_owned(), distance.to_string()]);
    }
    if let Some(effort) = args.img_jxl_effort {
        command.extend(["--jxl-effort".to_owned(), effort.to_string()]);
    }
    if let Some(strategy) = args.img_jxl_effort_search {
        let value = match strategy {
            foundation::runtime_config::EffortSearch::Fixed => "fixed",
            foundation::runtime_config::EffortSearch::Adaptive
            | foundation::runtime_config::EffortSearch::Full => "full",
        };
        command.extend(["--jxl-effort-search".to_owned(), value.to_owned()]);
    }
    if let Some(strategy) = args.img_quality_search {
        let value = match strategy {
            foundation::runtime_config::QualitySearch::ModeDefault => "mode-default",
            foundation::runtime_config::QualitySearch::Fixed => "fixed",
            foundation::runtime_config::QualitySearch::Adaptive => "adaptive",
        };
        command.extend(["--quality-search".to_owned(), value.to_owned()]);
    }
    if let Some(speed) = args.img_avif_speed {
        command.extend(["--avif-speed".to_owned(), speed.to_string()]);
    }
    if let Some(tolerance) = args.img_allow_size_tolerance {
        command.push(format!("--allow-size-tolerance={tolerance}"));
    }
    if let Some(bytes) = args.img_size_tolerance_bytes {
        command.extend(["--size-tolerance-bytes".to_owned(), bytes.to_string()]);
    }
    Ok(())
}

fn push_common_run_args(command: &mut Vec<String>, args: &Args, input: &Path) {
    command.push("run".to_string());
    command.push(input.to_string_lossy().into_owned());
    if let Some(output) = &args.output {
        command.push("--output".to_string());
        command.push(output.to_string_lossy().into_owned());
    }
    if let Some(base) = &args.base_dir {
        command.push("--base-dir".to_string());
        command.push(base.to_string_lossy().into_owned());
    } else if input.is_dir() {
        command.push("--base-dir".to_string());
        command.push(input.to_string_lossy().into_owned());
        command.push("--recursive".to_string());
    }
    if args.force {
        command.push("--force".to_string());
    }
    if args.archive {
        command.push("--archive".to_string());
    }
    if args.plain {
        command.push("--plain".to_string());
    }
    if args.resume {
        command.push("--resume".to_string());
    } else if args.no_resume {
        command.push("--no-resume".to_string());
    }
    if args.ultimate.unwrap_or(DRAG_DROP_CHILD_ULTIMATE) {
        command.push("--ultimate".to_string());
    }
    if args.in_place {
        command.push("--in-place".to_string());
        if args.delete_source {
            command.push("--delete-original".to_string());
        }
    }
    if args.verbose || DRAG_DROP_CHILD_VERBOSE {
        command.push("--verbose".to_string());
    }
}

fn rust_run_command(
    project_root: &Path,
    bin: &str,
    args: &Args,
    input: &Path,
) -> Result<LaunchCommand> {
    let mut command = vec![cli_binary(project_root, bin).to_string_lossy().into_owned()];
    push_common_run_args(&mut command, args, input);
    match bin {
        "img" => {
            command.push("--apple-compat".to_owned());
            push_img_policy_args(&mut command, args)?;
        }
        "vid" => {
            command.extend(
                foundation::runtime_config::ToolsArgs {
                    tools: args.vid_tools.clone(),
                }
                .cli_arguments()?,
            );
            command.extend(args.performance.cli_arguments());
            command.extend(args.cache.cli_arguments());
            if let Some(path) = &args.vid_config {
                command.extend(["--config".to_owned(), path.to_string_lossy().into_owned()]);
            }
            if let Some(codec) = args.vid_codec {
                command.extend(["--codec".to_owned(), codec.as_str().to_owned()]);
                if codec == VidCodec::Av1 {
                    command.push("--no-apple-compat".to_owned());
                }
            }
            if let Some(force) = args.vid_force_ms_ssim_long {
                command.push(format!("--force-ms-ssim-long={force}"));
            }
        }
        _ => {}
    }
    let mut launch = LaunchCommand::from_argv(command)?.with_error_mode(match bin {
        "img" => args.img_error_mode,
        "vid" => args.vid_error_mode,
        _ => None,
    });
    if matches!(bin, "img" | "vid") {
        let advanced_photos = advanced_photos_requested();
        let local_cleanup = !advanced_photos && !args.in_place && args.delete_source;
        let output = args
            .output
            .as_ref()
            .filter(|_| advanced_photos || local_cleanup);
        let root = if advanced_photos || local_cleanup {
            Some(advanced_source_root(
                args.base_dir.as_deref().unwrap_or(input),
            )?)
        } else {
            None
        };
        for (name, value) in [
            ("PEMIA_ADVANCED_PHOTOS_OUTPUT", output),
            ("PEMIA_ADVANCED_SOURCE_ROOT", root.as_ref()),
        ] {
            launch
                .env_overrides
                .push((name.into(), value.map(|p| p.to_string_lossy().into_owned())));
        }
        launch.env_overrides.push((
            "PEMIA_ADVANCED_RESUME".into(),
            ((args.resume || args.retry) && (advanced_photos || local_cleanup)).then(|| "1".into()),
        ));
        launch.env_overrides.push((
            "PEMIA_ADVANCED_DELETE_SOURCE".into(),
            (!args.in_place && args.delete_source).then(|| "1".into()),
        ));
        launch.env_overrides.push((
            "PEMIA_VERIFY_IN_PLACE_REMOVAL".into(),
            (args.in_place && args.delete_source).then(|| "1".into()),
        ));
        launch.bind_standard_target(
            args.output.as_deref(),
            args.base_dir.as_deref(),
            args.in_place,
        );
    }
    Ok(launch)
}

fn plan_auto_file(project_root: &Path, args: &Args, input: &Path) -> Result<LaunchCommand> {
    match classify_media_owner(input)? {
        Some(owner) if owner == PIPELINE_IMAGE => {
            rust_run_command(project_root, "img", args, input)
        }
        Some(owner) if owner == PIPELINE_VIDEO => {
            rust_run_command(project_root, "vid", args, input)
        }
        Some(owner) => bail!("unsupported media owner `{owner}` for {}", input.display()),
        None => bail!("unsupported drag/drop input: {}", input.display()),
    }
}

fn dev_bin_command(project_root: &Path, bin: &str, args: Vec<String>) -> Result<LaunchCommand> {
    let mut launch_argv = Vec::with_capacity(args.len() + 1);
    launch_argv.push(cli_binary(project_root, bin).to_string_lossy().into_owned());
    launch_argv.extend(args);
    LaunchCommand::from_argv(launch_argv)
}

fn resolve_restore_jpeg_launch_output(
    input: &Path,
    requested_output: Option<&Path>,
) -> Result<(Option<PathBuf>, bool)> {
    let is_photos_audit =
        foundation::image::photos_jxl_audit::detect_photos_audit_scope(input)?.is_some();
    anyhow::ensure!(
        is_photos_audit,
        "Photos JXL audit requires a Photos library or an asset inside one"
    );
    anyhow::ensure!(
        requested_output.is_none(),
        "Photos JXL audit does not accept an output directory"
    );
    Ok((None, true))
}

fn restore_jpeg_launch_command(
    img_bin: &Path,
    input: &Path,
    output: Option<&Path>,
    args: &Args,
) -> Result<LaunchCommand> {
    let mut command = LaunchCommand::from_argv(build_fast_img_restore_command(
        img_bin,
        input,
        output,
        args.photos_album_id.as_deref(),
        args.photos_folder_id.as_deref(),
    ))?;
    push_external_tool_snapshot_arg(&mut command.args, args);
    Ok(command)
}

fn is_photos_library_package_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| {
            let name = name.to_ascii_lowercase();
            name.ends_with(".photoslibrary") || name.ends_with(".photolibrary")
        })
}

fn plan_cli_invocations(
    args: &Args,
    project_root: &Path,
    session: Option<&AppSession>,
) -> Result<Vec<LaunchCommand>> {
    validate_media_options(args)?;
    if args.inputs.is_empty() {
        // Handled by main menu
        return Ok(Vec::new());
    }
    anyhow::ensure!(
        args.backup.is_none() || matches!(args.mode, LaunchMode::Collect | LaunchMode::Compare),
        "--backup is available only with --mode collect or --mode compare"
    );
    anyhow::ensure!(
        !matches!(args.mode, LaunchMode::Collect | LaunchMode::Compare) || args.backup.is_some(),
        "--mode collect/compare requires --backup; legacy optimized-media relocation was removed"
    );
    if args.mode == LaunchMode::Compare {
        let backup = args
            .backup
            .as_deref()
            .context("--mode compare requires --backup")?;
        anyhow::ensure!(
            is_photos_library_package_path(backup)
                && args
                    .inputs
                    .iter()
                    .all(|input| is_photos_library_package_path(input)),
            "--mode compare only supports comparing two Photos libraries; use an external file deduplicator for folders/files"
        );
    }

    let img_bin = cli_binary(project_root, "img");
    let mut commands = Vec::new();

    for input in &args.inputs {
        match args.mode {
            LaunchMode::Auto if input.is_dir() => {
                commands.push(rust_run_command(project_root, "img", args, input)?);
                commands.push(rust_run_command(project_root, "vid", args, input)?);
            }
            LaunchMode::Auto => commands.push(plan_auto_file(project_root, args, input)?),
            LaunchMode::Images => {
                commands.push(rust_run_command(project_root, "img", args, input)?)
            }
            LaunchMode::Videos => {
                commands.push(rust_run_command(project_root, "vid", args, input)?)
            }
            LaunchMode::FastVid if args.keeps_vid_originals_in_place() => {
                let mut command = dev_bin_command(
                    project_root,
                    "img",
                    vec![
                        "fast-img".into(),
                        "--strategy".into(),
                        args.delivery_strategy().unwrap_or("apple-vid").into(),
                        "--recursive".into(),
                    ],
                )?;
                if args.delete_source {
                    command.args.push("--delete-source".into());
                }
                push_img_policy_args(&mut command.args, args)?;
                let input =
                    std::path::absolute(input).context("resolve local original selection")?;
                command.args.extend([
                    "--".into(),
                    input
                        .to_str()
                        .context("original input is not UTF-8")?
                        .into(),
                ]);
                commands.push(command);
            }
            LaunchMode::FastImg | LaunchMode::FastVid => {
                commands.push(fast_img_launch_command(args, project_root, input)?.0);
            }
            LaunchMode::RestoreJpeg => {
                let (output, _) =
                    resolve_restore_jpeg_launch_output(input, args.output.as_deref())?;
                commands.push(restore_jpeg_launch_command(
                    &img_bin,
                    input,
                    output.as_deref(),
                    args,
                )?);
            }
            LaunchMode::Collect | LaunchMode::Compare => {
                let output = args.output.clone().unwrap_or_else(|| {
                    adjacent_output(
                        input,
                        if args.mode == LaunchMode::Compare {
                            "backup_comparison"
                        } else {
                            "recovery_originals"
                        },
                    )
                });
                let backup = args
                    .backup
                    .as_ref()
                    .context("recovery collection/comparison requires --backup")?;
                let mut collect_args = vec![
                    input.to_string_lossy().into_owned(),
                    output.to_string_lossy().into_owned(),
                    "--yes".to_string(),
                    "--backup".to_string(),
                    backup.to_string_lossy().into_owned(),
                ];
                if args.mode == LaunchMode::Compare {
                    collect_args.push("--compare".to_string());
                }
                commands.push(dev_bin_command(
                    project_root,
                    "collect_optimized",
                    collect_args,
                )?);
            }
            LaunchMode::MergeXmp => {
                commands.push(dev_bin_command(
                    project_root,
                    "merge_xmp",
                    vec![input.to_string_lossy().into_owned()],
                )?);
            }
            LaunchMode::IcloudImport => {
                commands.push(dev_bin_command(
                    project_root,
                    "icloud_import",
                    vec![input.to_string_lossy().into_owned()],
                )?);
            }
            LaunchMode::Diagnostic => {
                let mut verify_args =
                    vec!["--verify".to_string(), input.to_string_lossy().into_owned()];
                if let Some(output) = &args.output {
                    verify_args.push(output.to_string_lossy().into_owned());
                }
                verify_args.extend(["--mode".to_string(), "both".to_string()]);
                if let Some(s) = session {
                    verify_args.push("--session-audit".to_string());
                    verify_args.push(s.session_audit().to_string_lossy().into_owned());
                }
                commands.push(dev_bin_command(project_root, "verify", verify_args)?);
            }
            LaunchMode::CacheClean => {
                commands.push(dev_bin_command(project_root, "cache_cleaner", Vec::new())?);
            }
            LaunchMode::DatabaseManager => {
                commands.push(dev_bin_command(
                    project_root,
                    "database_manager",
                    Vec::new(),
                )?);
            }
        }
    }
    Ok(commands)
}

const fn mode_label(mode: &LaunchMode) -> &'static str {
    match mode {
        LaunchMode::Auto => "Standard Pipeline",
        LaunchMode::Images => "Images Only",
        LaunchMode::Videos => "Videos/Animated",
        LaunchMode::FastImg => "Fast Image",
        LaunchMode::RestoreJpeg => "Photos JXL Audit",
        LaunchMode::FastVid => "VID",
        LaunchMode::Collect => "Collect Recovery Originals",
        LaunchMode::Compare => "Compare Backup",
        LaunchMode::MergeXmp => "Merge XMP",
        LaunchMode::IcloudImport => "iCloud Import",
        LaunchMode::Diagnostic => "Diagnostic Verify",
        LaunchMode::CacheClean => "Cache Cleanup",
        LaunchMode::DatabaseManager => "Database Manager",
    }
}

const fn mode_supports_ultimate(mode: &LaunchMode) -> bool {
    matches!(
        mode,
        LaunchMode::Auto | LaunchMode::Images | LaunchMode::Videos | LaunchMode::FastImg
    )
}

const fn target_type_label(args: &Args) -> &'static str {
    if args.images_only {
        "Images Only"
    } else if args.videos_only {
        "Videos/Animated Media Only"
    } else {
        "Everything"
    }
}

fn build_runtime_dashboard(args: &Args) -> RuntimeDashboard {
    let target = args
        .inputs
        .first()
        .map_or_else(|| "(interactive)".to_string(), |p| p.display().to_string());
    let snapshot = args.inputs.first().map(|p| probe_system_snapshot(p));
    RuntimeDashboard {
        target_path: target,
        mode_label: mode_label(&args.mode).to_string(),
        target_type: target_type_label(args).to_string(),
        output_path: args.output.as_ref().map(|p| p.display().to_string()),
        ultimate: (args.ultimate.unwrap_or(DRAG_DROP_CHILD_ULTIMATE))
            && mode_supports_ultimate(&args.mode),
        watch: args.watch,
        cpu_percent: snapshot.as_ref().and_then(|s| s.cpu_percent),
        memory_percent: snapshot.as_ref().and_then(|s| s.memory_percent),
        disk_free_gb: snapshot
            .and_then(|s| s.disk_free_bytes)
            .map(|bytes| foundation::numeric_cast::u64_to_f64(bytes) / (1024.0 * 1024.0 * 1024.0)),
    }
}

fn command_phase_label(program: &Path, media: Option<ResultMedia>) -> String {
    let name = program
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("worker");
    match media {
        Some(ResultMedia::Img) => format!("Processing Images ({name})"),
        Some(ResultMedia::Vid) => format!("Processing Videos ({name})"),
        None => format!("Processing ({name})"),
    }
}

struct CursorGuard;

impl Drop for CursorGuard {
    fn drop(&mut self) {
        dev::infra::elapsed_spinner::show_cursor();
    }
}

fn pipeline_summary_has_reportable_outcome(summary: &PipelineSummary) -> bool {
    summary.has_image_stats()
        || summary.has_video_stats()
        || summary.integrity_state == Some("WARNINGS")
}

fn run_drag_drop(
    args: &Args,
    session: Option<&AppSession>,
    dir_lock: Option<&DirLock>,
) -> Result<()> {
    let scoped_session = session.map(AppSession::for_run).transpose()?;
    let session = scoped_session.as_ref();
    let plans = match standard_input_plans(args) {
        Ok(plans) => plans,
        Err(error) => return run_with_history(args, session, || Err(error)),
    };
    let args = if plans.len() == 1 { &plans[0] } else { args };
    run_with_history(args, session, || {
        if plans.len() > 1
            && let Some(session) = session
        {
            let inputs = plans
                .iter()
                .map(|plan| -> Result<serde_json::Value> {
                    Ok(serde_json::json!({
                        "source": plan.inputs[0],
                        "output": plan.output,
                        "in_place": plan.in_place,
                        "requires_verification": !plan.in_place && fs::metadata(&plan.inputs[0])?.is_dir(),
                    }))
                })
                .collect::<Result<Vec<_>>>()?;
            session.append_history_event(
                "MFB_HISTORY_INPUT_PLAN",
                serde_json::json!({
                    "schema_version": 1,
                    "inputs": inputs,
                }),
            )?;
        }
        if !args.dry_run
            && args.mode == LaunchMode::FastImg
            && !args.retry_failed
            && !args.recover_photos_cleanup
            && fast_img_cleanup_recovery_for_run(args)?.is_none()
            && fast_img_retry_before_scan(args)?.is_none()
        {
            for input in &args.inputs {
                let source = fast_img_source_root_for_run(input)?;
                let migration = foundation::fast_img_store::migrate_legacy_for_source(
                    &source,
                    args.output.as_deref(),
                )
                .with_context(|| {
                    format!("inspect Fast IMG recovery state for {}", source.display())
                })?;
                if migration.migrated != 0 || migration.retired != 0 {
                    let report = serde_json::json!({"schema_version":1,
                        "migrated":migration.migrated,"retired":migration.retired});
                    println!("MFB_FAST_IMG_STATE_MIGRATION={report}");
                    if let Some(session) = session {
                        session
                            .append_history_event("MFB_HISTORY_FAST_IMG_STATE_MIGRATION", report)?;
                    }
                }
            }
        }
        run_drag_drop_inner(args, session, dir_lock, &plans)
    })
}

fn run_with_history(
    args: &Args,
    session: Option<&AppSession>,
    run: impl FnOnce() -> Result<()>,
) -> Result<()> {
    dev::app::session::run_with_history(
        session,
        || {
            Ok(RunContext {
                // The multi-input plan records an absolute selected root for each worker.
                // Use the same identities in its enclosing run, including relative selections.
                inputs: if mode_uses_standard_pipeline(&args.mode) && args.inputs.len() > 1 {
                    args.inputs
                        .iter()
                        .map(std::path::absolute)
                        .collect::<io::Result<_>>()?
                } else {
                    args.inputs.clone()
                },
                output: args.output.clone(),
                backup: args.backup.clone(),
                mode: if args.mode == LaunchMode::FastVid {
                    format!(
                        "fast-vid-{}",
                        args.delivery_strategy().unwrap_or("apple-vid")
                    )
                } else {
                    args.mode
                        .to_possible_value()
                        .context("history mode has no CLI name")?
                        .get_name()
                        .to_owned()
                },
                dry_run: args.dry_run,
                in_place: args.in_place,
                shortest_path: args.shortest_path,
                advanced_photos: advanced_photos_requested(),
                delete_source: args.delete_source,
                retry: args.retry,
                resume: args.resume,
                no_resume: args.no_resume,
            })
        },
        run,
    )
}

fn recovery_candidates(
    scan: &ContentScan,
) -> impl Iterator<Item = (usize, &dev::infra::drag_drop::ScanEntry)> {
    scan.entries.iter().enumerate().filter(|(_, entry)| {
        entry
            .probe_failure
            .is_some_and(|reason| reason.starts_with("gif_") || reason == "movie_aac_config_sample")
    })
}

// Use the original scan for ownership and sidecars. Only proven copies join the delivery set.
fn recover_rejected_videos(
    plans: &[Args],
    scans: &mut [ContentScan],
    session: Option<&AppSession>,
    fail_fast: bool,
    summary: &mut PipelineSummary,
) -> Result<()> {
    if scans.is_empty() || !foundation::runtime_config::advanced_vid_repair() {
        return Ok(());
    }
    anyhow::ensure!(
        plans.len() == scans.len(),
        "repair selection differs from scan"
    );
    let photos = advanced_photos_requested();
    let mut receipt = dev::infra::rich_panel::VidRepair {
        delivery: if photos {
            "photos"
        } else if plans[0].in_place {
            "in_place"
        } else {
            "local"
        },
        run_id: session.and_then(WorkerSession::run_id).map(str::to_owned),
        delete_requested: plans[0].delete_source,
        ..Default::default()
    };
    for (index, (plan, scan)) in plans.iter().zip(scans).enumerate() {
        if recovery_candidates(scan).next().is_none() {
            continue;
        }
        let scoped = input_audit_session(session, index, plans.len());
        let source_root = advanced_source_root(&plan.inputs[0])?;
        let output = if plan.in_place {
            &source_root
        } else {
            plan.output
                .as_deref()
                .context("missing video recovery destination")?
        };
        // Multiple extensions can resolve to the same .gif. Reject those claims before writing.
        let mut claims = std::collections::HashMap::new();
        if !plan.in_place {
            for entry in scan
                .entries
                .iter()
                .filter(|item| item.selected)
                .chain(recovery_candidates(scan).map(|(_, item)| item))
            {
                let key = dev::media::scope::integrity_stem_key(&entry.relative_path);
                *claims.entry(key).or_insert(0usize) += 1;
            }
        }
        let sidecars = scanned_sidecars(scan);
        let mut proven = Vec::new();
        for (offset, entry) in recovery_candidates(scan) {
            foundation::batch_control::checkpoint()?;
            let aac = entry.probe_failure == Some("movie_aac_config_sample");
            let kind = if aac { "AAC" } else { "GIF" };
            let source = &entry.source;
            let input = source.path();
            let ready = sidecars(input).and_then(|(xmp, aae)| {
                foundation::batch::planned_source::verify_sidecars_before_launch(
                    &xmp,
                    Some(&aae),
                    input,
                )
            });
            let result = if !plan.in_place
                && claims[&dev::media::scope::integrity_stem_key(&entry.relative_path)] > 1
            {
                Err(if aac {
                    "aac_recovery_collision"
                } else {
                    "gif_recovery_collision"
                })
            } else if ready.is_err() {
                Err(if aac {
                    "aac_recovery_companion"
                } else {
                    "gif_recovery_companion"
                })
            } else {
                let snapshot = if photos || (plan.delete_source && !plan.in_place) {
                    Some(foundation::advanced_photos::SourceSnapshot::for_repair(
                        input,
                        &source_root,
                        output,
                        receipt
                            .run_id
                            .as_deref()
                            .context("missing video repair run identity")?,
                        plan.resume || plan.retry,
                    )?)
                } else {
                    None
                };
                if let Some(saved) = snapshot
                    .as_ref()
                    .map(|s| s.reuse_repair())
                    .transpose()?
                    .flatten()
                {
                    source.verify_unchanged()?;
                    Ok(fs::metadata(saved)?.len())
                } else {
                    let destination = foundation::gif_recovery::Destination::for_photos(photos);
                    let recovered = if aac {
                        foundation::aac_recovery::recover(
                            source,
                            output,
                            &entry.relative_path,
                            destination,
                        )
                    } else {
                        destination.recover(source, output, &entry.relative_path)
                    };
                    match recovered {
                        Ok((path, size)) => {
                            if let Some(snapshot) = &snapshot {
                                snapshot.record(&path)?;
                            }
                            Ok(size)
                        }
                        Err(reason) => Err(reason),
                    }
                }
            };
            match result {
                Ok(size) => {
                    if !photos
                        && !plan.in_place
                        && let Some(session) = &scoped
                    {
                        dev::infra::log_paths::append_jsonl_audit_record(
                            session.session_audit(),
                            &format!(
                                "{}{}",
                                if aac {
                                    dev::media::scope::AAC_RECOVERED_PREFIX
                                } else {
                                    dev::media::scope::GIF_RECOVERED_PREFIX
                                },
                                serde_json::to_string(&entry.relative_path)?
                            ),
                        )?;
                    }
                    receipt.recovered += 1;
                    receipt.input_bytes += source.bytes();
                    receipt.output_bytes += size;
                    proven.push(offset);
                    println!(
                        "[RECOVERY] {kind} verified=true destination={} delete_requested={} input_bytes={} output_bytes={size} compression_gate=not_applicable",
                        receipt.delivery,
                        receipt.delete_requested,
                        source.bytes()
                    );
                }
                Err(reason) => {
                    receipt.retained += 1;
                    if !matches!(reason, "gif_invalid" | "gif_unchanged") {
                        summary
                            .inventory_failures
                            .insert(input.display().to_string(), reason);
                    }
                    eprintln!("[RECOVERY] {kind} original_kept=true no_verified_copy={reason}");
                    if fail_fast {
                        bail!(
                            "{kind} recovery refused ({reason}). Stopped by fail-fast policy, originals retained"
                        );
                    }
                }
            }
        }
        drop(sidecars);
        scan.vid_count += proven.len();
        scan.probe_failures -= proven.len();
        scan.recovered_videos = proven;
        for &offset in &scan.recovered_videos {
            let entry = &mut scan.entries[offset];
            entry.route = ScanRoute::Video;
            entry.probe_failure = None;
            entry.selected = true;
        }
    }
    if receipt.recovered + receipt.retained > 0 {
        println!("PEMIA_VID_REPAIR={}", serde_json::to_string(&receipt)?);
        summary.vid_repair = Some(receipt);
    }
    Ok(())
}

fn run_drag_drop_inner(
    args: &Args,
    session: Option<&AppSession>,
    dir_lock: Option<&DirLock>,
    plans: &[Args],
) -> Result<()> {
    let output_cursor = session
        .map(|session| {
            dev::infra::history_store::session_output_cursor(session.log_dir(), session.stamp())
        })
        .transpose()
        .context("record per-run processing output boundary")?;
    foundation::batch_control::checkpoint()?;
    validate_media_options(args)?;
    if args.mode == LaunchMode::FastImg && args.has_advanced_img_overrides() {
        let notice = "[SETTINGS] Regular IMG ignores advanced overrides. Primary encoder only. Extra repair tools, quality heuristics and optional quality database disabled.";
        if let Some(session) = session {
            session.append_line(session.session_log(), notice)?;
        }
        println!("{notice}");
    }
    if args.photos_album_id.is_some() || args.photos_folder_id.is_some() {
        anyhow::ensure!(
            args.mode == LaunchMode::RestoreJpeg && args.inputs.len() == 1,
            "Photos album/folder selection requires one Photos library input"
        );
        let scope = foundation::image::photos_jxl_audit::detect_photos_audit_scope(
            args.inputs.first().expect("one validated Photos input"),
        )?
        .context("Photos album/folder selection requires a Photos library package")?;
        anyhow::ensure!(
            scope.selected_asset_path.is_none(),
            "Photos album/folder selection requires the library package, not one concrete asset"
        );
    }
    let root = resolve_runtime_root()?;
    let started = Instant::now();
    draw_banner(env!("CARGO_PKG_VERSION"));

    let (image_error_mode, video_error_mode) = standard_error_modes(args)?;
    let fail_fast = routing_fail_fast(args, image_error_mode, video_error_mode);

    if let Some(marker) = fast_img_cleanup_recovery_for_run(args)? {
        // Explicit cleanup recovery is already scoped to the saved delivery;
        // unlike ordinary Continue it takes no current naming preferences.
        if !args.recover_photos_cleanup {
            foundation::fast_img::validate_saved_delivery(&marker, &failed_retry_delivery(args)?)?;
        }
        let session =
            session.context("Fast IMG cleanup recovery requires an application session")?;
        let mut summary = PipelineSummary::default();
        let result = run_fast_img_post_success(
            args,
            &root,
            session,
            &mut summary,
            &marker.working_copy,
            None,
            None,
            Some(&marker),
            None,
        );
        if result.is_ok() {
            session.finish_log(&summary, None)?;
        }
        return result;
    }
    if let Some(retry) = fast_img_retry_before_scan(args)? {
        let session = session.context("failed-only retry requires an application session")?;
        let outcome = run_fast_img_task(args, &root, session, Some(retry));
        return finish_fast_img_retry_before_scan(
            ResultMedia::checkpoint(&args.mode),
            session,
            retry,
            output_cursor,
            outcome,
        );
    }

    if !args.inputs.is_empty() {
        print_runtime_panel(&build_runtime_dashboard(args));
    }
    for input in &args.inputs {
        safety_check(input)
            .with_context(|| format!("safety check failed for {}", input.display()))?;
    }

    let _input_locks = acquire_standard_input_locks(args, dir_lock)?;
    let mut scans =
        if !args.dry_run && !args.inputs.is_empty() && mode_uses_standard_pipeline(&args.mode) {
            scan_standard_inputs(plans, session, fail_fast)?
        } else {
            Vec::new()
        };
    let mut _photos_leases = Vec::new();
    if (advanced_photos_requested()
        || (mode_uses_standard_pipeline(&args.mode) && !args.in_place && args.delete_source))
        && !args.dry_run
    {
        for (plan, scan) in plans.iter().zip(&scans) {
            if excluded_entire_input(plan, scan)
                && !(foundation::runtime_config::advanced_vid_repair()
                    && recovery_candidates(scan).next().is_some())
            {
                continue;
            }
            let input = &plan.inputs[0];
            let output = plan
                .output
                .as_deref()
                .context("missing private Photos destination")?;
            let resume = plan.resume || plan.retry;
            let source = advanced_source_root(input)?;
            if advanced_photos_requested() {
                foundation::pipeline::verification::prepare_photos_working_copy_parent(
                    &source, output,
                )?;
            }
            let lease = foundation::process_lock::acquire_output_dir_lock(output)?;
            if !resume {
                fs::create_dir(output).context("reserve the new advanced delivery directory")?;
            }
            if advanced_photos_requested() {
                foundation::advanced_photos::open(
                    &source,
                    output,
                    input,
                    !resume,
                    plan.delete_source,
                )?;
            } else {
                foundation::advanced_local_delete::open(&source, output, input, !resume)?;
            }
            _photos_leases.push(lease);
        }
    }
    let scan = if scans.is_empty() {
        None
    } else {
        Some(aggregate_content_scans(&scans)?)
    };

    // Defer binary check until after scan (matches Python: ensure_tools_ready after
    // count_files)
    if mode_needs_img_vid_binaries(&args.mode) {
        ensure_tools_ready(&root, &args.mode)?;
    }
    if args.dry_run
        && (args.mode == LaunchMode::FastVid
            || (args.mode == LaunchMode::FastImg
                && (args.retry || args.resume || args.retry_failed)))
    {
        let commands = plan_cli_invocations(args, &root, session)?;
        anyhow::ensure!(!commands.is_empty(), "media preview requires an input");
        for mut command in commands {
            command.args.insert(1, "--dry-run".into());
            command.run(false)?;
        }
        return Ok(());
    }
    if !args.dry_run
        && mode_needs_db_health(&args.mode)
        && !scan.as_ref().is_some_and(|scan| scan.vid_count == 0)
    {
        verify_database_mandatory(&root)?;
    }

    if !scans.is_empty() && !args.dry_run {
        let mut demands = Vec::new();
        for (plan, scan) in plans.iter().zip(&scans) {
            let input = &plan.inputs[0];
            let output = plan.output.as_deref().filter(|_| !plan.in_place);
            let repair_bytes = if foundation::runtime_config::advanced_vid_repair() {
                recovery_candidates(scan)
                    .try_fold(0u64, |sum, (_, entry)| {
                        sum.checked_add(entry.source.bytes())
                    })
                    .context("video repair inventory size overflow")?
            } else {
                0
            };
            if needs_destination_gate(
                scan.img_count > 0 || scan.vid_count > 0 || repair_bytes > 0,
                input,
                output,
            )? {
                demands.push((
                    standard_resource_directory(input, output)?,
                    scan.media_total_size
                        .checked_add(repair_bytes)
                        .context("media size overflow")?,
                ));
            }
        }
        check_destination_volumes(&demands)?;
    } else if !args.dry_run
        && !args.inputs.is_empty()
        && !args.uses_checkpoint()
        && !args.keeps_vid_originals_in_place()
    {
        check_system_resources(&args.inputs[0], minimum_free_disk_bytes(0)?)?;
    }

    let error_mode = BatchErrorMode::current();
    let mut command_groups = if !scans.is_empty() {
        plans
            .iter()
            .zip(&scans)
            .map(|(plan, scan)| plan_routed_pipeline_commands(plan, &root, scan, fail_fast))
            .collect::<Result<Vec<_>>>()?
    } else {
        plans
            .iter()
            .map(|plan| plan_cli_invocations(plan, &root, session))
            .collect::<Result<Vec<_>>>()?
    };

    let mut summary = PipelineSummary::default();
    let exclusive = foundation::delivery_codec_strategy::exclude_regular();
    let lossy = !args.delete_source && foundation::delivery_codec_strategy::advanced_allows_lossy();
    if !scans.is_empty() {
        println!(
            "[POLICY] Delivery: regular_vid_only={}, exclude_regular={exclusive}, delete_source={}, lossy_consent={lossy}, in_place_img_requires_lossless={}",
            foundation::runtime_config::regular_vid_only(),
            args.delete_source,
            args.in_place
        );
    }
    let mut policy_skipped = 0usize;
    let mut live_photo_skipped = 0usize;
    let mut live_photo_planned = 0;
    if advanced_photos_requested()
        && processing_filter(args) == ProcessingFilter::ImagesOnly
        && args.inputs[0].is_dir()
        && let [scan] = scans.as_mut_slice()
        && let [commands] = command_groups.as_mut_slice()
    {
        plan_live_photos(scan, commands);
        live_photo_planned = scan.live_photos.len();
        if live_photo_planned > 0 {
            println!(
                "[POLICY] Live Photos: {live_photo_planned} paired originals. One native asset per pair. Both files and shared XMP retained."
            );
        }
    }
    if exclusive
        && !lossy
        && (args.in_place || advanced_photos_requested())
        && !scans.is_empty()
        && !args.retry
        && !args.resume
        && !args.retry_failed
        && !args.watch
    {
        let mut protected = [0usize; 2];
        for commands in &mut command_groups {
            commands.retain(|command| {
                if (!args.in_place && command.pipeline_label() != "VID")
                    || !shared_live_photo(command)
                {
                    return true;
                }
                protected[usize::from(command.pipeline_label() == "VID")] += 1;
                false
            });
            policy_skipped += retain_policy_blocked_movies(commands, args.delete_source)?;
        }
        for (media, skipped) in [ResultMedia::Img, ResultMedia::Vid]
            .into_iter()
            .zip(protected)
        {
            if skipped > 0 {
                let stats = ProcessorStats {
                    skipped,
                    failed: 0,
                    ..ProcessorStats::prelaunch_rejection()
                };
                println!(
                    "[POLICY] {}: {skipped} Live Photo members share XMP. Matched Apple identifiers, both resources and sidecar retained.",
                    media.key()
                );
                println!("{}", batch_result_line(media.key(), &stats));
                media.record(&mut summary, &stats);
                live_photo_skipped += skipped;
            }
        }
        if policy_skipped > 0 {
            let stats = ProcessorStats {
                skipped: policy_skipped,
                failed: 0,
                ..ProcessorStats::prelaunch_rejection()
            };
            println!(
                "[POLICY] VID: {policy_skipped} movies have no eligible exact route. Originals retained before worker launch."
            );
            println!("{}", batch_result_line("vid", &stats));
            ResultMedia::Vid.record(&mut summary, &stats);
        }
    }
    if !scans.is_empty()
        && let Some(session) = session
    {
        dev::app::worker::persist_standard_file_plans(&mut command_groups, session)?;
    }

    if !args.retry
        && !args.resume
        && !args.retry_failed
        && let [scan] = scans.as_slice()
        && let Some(session) = session
        && let Some(source_set) = scan.history_source_set()
    {
        let write_result = serde_json::to_value(source_set)
            .context("serialize source-set evidence")
            .and_then(|payload| session.append_history_event(HISTORY_SOURCE_SET_EVENT, payload));
        if let Err(error) = write_result {
            eprintln!("[WARN] could not save source-set evidence: {error:#}");
        }
    }

    let mut first_error: Option<anyhow::Error> = None;
    recover_rejected_videos(plans, &mut scans, session, fail_fast, &mut summary)?;
    if exclusive || foundation::runtime_config::regular_vid_only() || live_photo_planned > 0 {
        let scope = serde_json::json!({
            "regular_vid_only": foundation::runtime_config::regular_vid_only(),
            "live_photo_planned": live_photo_planned,
            "live_run_id": (live_photo_planned > 0).then(|| session.and_then(WorkerSession::run_id)).flatten(),
            "excluded": scans.iter().map(|s| s.excluded_regular_count).sum::<usize>(),
            "failed": scans.iter().map(|s| s.probe_failures).sum::<usize>(),
            "selected": scans.iter().map(|s| s.img_count + s.vid_count).sum::<usize>(),
            "policy_skipped": policy_skipped + live_photo_skipped,
            "live_photo_skipped": live_photo_skipped,
        });
        println!("PEMIA_ADVANCED_SCOPE={scope}");
    }
    for (plan, scan) in plans.iter().zip(&scans) {
        let succeeded = scan.recovered_videos.len();
        if succeeded > 0 || scan.excluded_regular_count > 0 || scan.probe_failures > 0 {
            let stats = ProcessorStats {
                succeeded,
                ignored: scan.excluded_regular_count,
                failed: scan.probe_failures,
                ..ProcessorStats::prelaunch_rejection()
            };
            let media = if processing_filter(plan) == ProcessingFilter::VideosOnly {
                ResultMedia::Vid
            } else {
                ResultMedia::Img
            };
            for entry in &scan.entries {
                let Some(code) = entry.probe_failure else {
                    continue;
                };
                let path = entry.source.path().display().to_string();
                summary.failed_file_names.push(path.clone());
                let code = summary.inventory_failures.entry(path).or_insert(code);
                eprintln!(
                    "[FAIL] Inventory rejected one source before encoding, retained ({code})"
                );
            }
            println!("{}", batch_result_line(media.key(), &stats));
            media.record(&mut summary, &stats);
            println!(
                "[POLICY] Inputs outside selected scope={}, inventory failures={}",
                stats.ignored, stats.failed
            );
        }
    }

    dev::infra::elapsed_spinner::hide_cursor();

    let _cursor_guard = CursorGuard;

    let mut spinner = dev::infra::elapsed_spinner::ElapsedSpinner::start();

    if matches!(args.mode, LaunchMode::FastImg) {
        println!("\n\x1B[36m⏳ Pacing start to ensure system stability...\x1B[0m");
        std::thread::sleep(std::time::Duration::from_millis(1500));
        spinner.stop();
        println!("\n\x1B[34m🚀 Launching Rust Fast Mode Pipeline...\x1B[0m");
    }

    if (args.uses_checkpoint() || args.mode == LaunchMode::RestoreJpeg) && !args.dry_run {
        if args.mode == LaunchMode::RestoreJpeg {
            let input = args.inputs.first().expect("input");
            let (output, is_photos_audit) =
                resolve_restore_jpeg_launch_output(input, args.output.as_deref())?;
            let selected_file = input.is_file();
            let command = restore_jpeg_launch_command(
                &cli_binary(&root, "img"),
                input,
                output.as_deref(),
                args,
            )?;
            draw_separator("Processing (Photos JXL audit)");
            match command.run_collecting(false, session.map(|s| s as &dyn WorkerSession), false) {
                Ok(stats) => {
                    print_batch_result(Some(ResultMedia::Img), &stats, false);
                    summary.img = stats.clone();
                    if stats.exit_code != 0 {
                        if fail_fast {
                            bail!("restore-jpeg exited with code {}", stats.exit_code);
                        }
                        if first_error.is_none() {
                            first_error = Some(anyhow::anyhow!(
                                "restore-jpeg exited with code {}",
                                stats.exit_code
                            ));
                        }
                    }
                }
                Err(err) if err.downcast_ref::<CollectedChildError>().is_some() => {
                    let stats = err
                        .downcast_ref::<CollectedChildError>()
                        .expect("checked")
                        .stats
                        .clone();
                    print_batch_result(Some(ResultMedia::Img), &stats, false);
                    summary.img = stats;
                    first_error = Some(err);
                }
                Err(err) if err.is::<WorkerAdmissionStopped>() => return Err(err),
                Err(err) if drag_drop_error_should_abort(error_mode, &err) => {
                    print_batch_launch_error(Some(ResultMedia::Img), false);
                    return Err(err);
                }
                Err(err) => {
                    print_batch_launch_error(Some(ResultMedia::Img), false);
                    first_error = Some(err);
                }
            }
            if first_error.is_none() && is_photos_audit {
                summary.integrity_state = Some("CLEAN");
                println!(
                    "   {} Photos JXL audit completed with live UUID/album proof",
                    pick_symbol("✅", "[OK]")
                );
            } else if first_error.is_none() {
                if output.as_deref().is_some_and(Path::is_dir) {
                    first_error = run_fast_img_restore_post_success(
                        args,
                        &root,
                        session.expect("session"),
                        &mut summary,
                        output.as_deref().expect("local restore output"),
                        selected_file,
                    )
                    .err();
                } else if summary.img.succeeded == 0 && summary.img.failed == 0 {
                    summary.integrity_state = Some("CLEAN");
                    println!(
                        "   {} No exact-reconstruction JPEG output was eligible; all source files were retained",
                        pick_symbol("ℹ️", "[INFO]")
                    );
                } else {
                    bail!(
                        "restore-jpeg reported successful outputs but output directory is missing: {}",
                        output.as_deref().map_or_else(
                            || "<not selected>".to_owned(),
                            |path| path.display().to_string()
                        )
                    );
                }
            }
        } else {
            draw_separator(mode_label(&args.mode));
            // The worker can delete the input before historical output cleanup.
            let target = args.inputs.first().context("input required")?;
            let source_root = fast_img_source_root_for_run(target)?;
            let selected_file =
                foundation::batch::fast_img_scope::FastImgInputScope::observe_selected_file(
                    target,
                )?;
            let media = ResultMedia::checkpoint(&args.mode);
            match run_fast_img_task(args, &root, session.expect("session"), None) {
                Ok(FastImgTaskOutcome {
                    stats,
                    output,
                    retry_request,
                }) => {
                    media.record(&mut summary, &stats);
                    let mut failed_sources_verified = None;
                    let mut retained_only_verified = false;
                    let mut quarantine_blocked = None;
                    let mut requested_deferral = None;
                    let mut evidence_available = false;
                    let mut no_delivery_required = false;
                    let mut presentation = None;
                    match dev::infra::history_store::read_fast_img_finalization_since(
                        session.expect("session").log_dir(),
                        session.expect("session").stamp(),
                        output_cursor.context("fast-img run has no processing output boundary")?,
                    ) {
                        Ok(text) => {
                            if session.expect("session").record_fast_img_retry_outcome(
                                &text,
                                &stats,
                                retry_request.as_ref(),
                            )? {
                                // The worker either referenced a completed attempt or freshly
                                // reverified and finalized it. Neither creates new media work.
                                println!("{}", batch_result_line(media.key(), &stats));
                                session.expect("session").finish_log(&summary, None)?;
                                return Ok(());
                            }
                            match session
                                .expect("session")
                                .record_fast_img_result(&text, &stats)
                                .and_then(|report| {
                                    verify_photos_worker_result(report, &stats, args.shortest_path)
                                }) {
                                Err(error) => {
                                    eprintln!("[ERROR] {error:#}");
                                    first_error =
                                        Some(error.context("confirm fast-img result receipt"));
                                }
                                Ok(report) => {
                                    evidence_available = true;
                                    requested_deferral = report.as_ref().and_then(|receipt| {
                                        RequestedVerificationDeferral::from_receipt(
                                            receipt,
                                            &stats,
                                            &source_root,
                                            &output,
                                        )
                                    });
                                    no_delivery_required = fast_img_no_delivery_required(
                                        report.as_ref(),
                                        &stats,
                                        &source_root,
                                        &output,
                                        selected_file.as_ref(),
                                    )?;
                                    presentation = fast_img_partial_delivery_presentation(
                                        &text,
                                        &stats,
                                        &source_root,
                                        &output,
                                        args.shortest_path,
                                    )
                                    .then_some(
                                        FastImgPartialDelivery {
                                            delivered: stats.succeeded,
                                            failed: stats.failed,
                                        },
                                    );
                                    retained_only_verified = fast_img_retained_only_verified(
                                        &text,
                                        &stats,
                                        &source_root,
                                        &output,
                                    );
                                    failed_sources_verified = fast_img_partial_cleanup_verified(
                                        &text,
                                        &stats,
                                        &source_root,
                                        &output,
                                        args.shortest_path,
                                    );
                                    if args.shortest_path {
                                        quarantine_blocked = report.as_ref().and_then(|report| {
                                            PhotosQuarantineBlocked::from_receipt(
                                                report,
                                                &stats,
                                                &source_root,
                                                &output,
                                            )
                                        });
                                    }
                                }
                            }
                            let metrics = fast_img_session_size_metrics(&text);
                            summary.fast_img_session_source_bytes = metrics.source_bytes_actual;
                            summary.fast_img_session_output_bytes = metrics.output_bytes_actual;
                            summary.fast_img_session_converted = metrics.files_converted;
                            // Collect per-file retained names for terminal + session log
                            for (name, disposition) in fast_img_retained_file_names(&text) {
                                if disposition == "failed" {
                                    summary.failed_file_names.push(name);
                                } else if disposition == "skipped" {
                                    summary.skipped_file_names.push(name);
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!(
                                "[ERROR] fast-img finalization evidence read failed: {err:#}"
                            );
                            first_error = Some(err.context("read fast-img finalization evidence"));
                        }
                    }
                    let only_worker_exit = stats.exit_code != 0 && first_error.is_none();
                    if only_worker_exit {
                        first_error = Some(anyhow::anyhow!(
                            "fast-img exited with code {}",
                            stats.exit_code
                        ));
                    }
                    let verified = if no_delivery_required {
                        session.expect("session").record_output_cleanup(
                            OutputCleanupReceipt::not_requested(&std::path::absolute(&output)?),
                        )
                    } else if evidence_available
                        && (stats.exit_code == 0 || failed_sources_verified.is_some())
                    {
                        run_fast_img_post_success(
                            args,
                            &root,
                            session.expect("session"),
                            &mut summary,
                            &output,
                            failed_sources_verified,
                            Some(&source_root),
                            None,
                            selected_file.as_ref(),
                        )
                    } else {
                        std::path::absolute(&output)
                            .context("resolve blocked output cleanup path")
                            .and_then(|path| {
                                session.expect("session").record_output_cleanup(
                                    if args.shortest_path && !retained_only_verified {
                                        OutputCleanupReceipt::verification_blocked(&path)
                                    } else {
                                        OutputCleanupReceipt::not_requested(&path)
                                    },
                                )
                            })
                    };
                    println!("{}", batch_result_line(media.key(), &stats));
                    match verified {
                        Err(error) => first_error = Some(error),
                        Ok(()) if only_worker_exit && retained_only_verified => {
                            first_error = Some(
                                CompletedWithFileFailures::OriginalsVerified(stats.failed).into(),
                            );
                        }
                        Ok(()) if only_worker_exit && quarantine_blocked.is_some() => {
                            first_error = quarantine_blocked.map(Into::into);
                        }
                        Ok(()) if only_worker_exit && requested_deferral.is_some() => {
                            first_error = requested_deferral.map(Into::into);
                        }
                        Ok(()) => {
                            if only_worker_exit && let Some(outcome) = presentation {
                                first_error = Some(outcome.into());
                            } else if let Some(completed) = fast_img_file_only_completion(
                                only_worker_exit,
                                failed_sources_verified,
                                &stats,
                                &summary,
                            ) {
                                first_error = Some(completed.into());
                            }
                        }
                    }
                }
                Err(err) if err.downcast_ref::<CollectedChildError>().is_some() => {
                    media.record(
                        &mut summary,
                        &err.downcast_ref::<CollectedChildError>()
                            .expect("checked")
                            .stats,
                    );
                    first_error = Some(err);
                }
                Err(err) if drag_drop_error_should_abort(error_mode, &err) => return Err(err),
                Err(err) => first_error = Some(err),
            }
        }
    } else {
        let mut completed_workers = Vec::with_capacity(command_groups.len());
        let total_commands = command_groups.iter().map(Vec::len).sum::<usize>();
        let progress = foundation::progress::FileStageProgress::new(
            u64::try_from(total_commands).context("worker count overflow")?,
            foundation::progress::FileProgressStage::WorkerProcessing,
        );
        let mut completed_commands = 0u64;
        let scheduled = (|| {
            let mut groups = command_groups.into_iter().enumerate();
            while let Some((index, commands)) = groups.next() {
                let scoped = input_audit_session(session, index, plans.len());
                let mut pending = commands.into_iter();
                let outcome = run_scheduled_workers(
                    &mut pending,
                    args,
                    scoped.as_ref(),
                    started,
                    error_mode,
                    (image_error_mode, video_error_mode),
                    &mut summary,
                    Some((&progress, &mut completed_commands)),
                );
                let (recoverable, reported_conversion) = match outcome {
                    Ok(group) => group,
                    Err(cause) => {
                        if let Some(session) = session {
                            let remaining = pending.chain(groups.flat_map(|(_, group)| group));
                            if let Err(error) = dev::app::worker::record_undispatched_file_plans(
                                remaining,
                                session,
                                cause.downcast_ref(),
                            ) {
                                return Err(cause.context(format!(
                                    "could not record the undispatched media queue: {error:#}"
                                )));
                            }
                        }
                        return Err(cause);
                    }
                };
                completed_workers.push(if recoverable.is_some() {
                    InputWorkerOutcome::Incomplete
                } else if reported_conversion
                    || scans
                        .get(index)
                        .is_some_and(|scan| !scan.recovered_videos.is_empty())
                {
                    InputWorkerOutcome::ReportedConversion
                } else {
                    InputWorkerOutcome::NoConversion
                });
                first_error = first_error.take().or(recoverable);
            }
            Ok::<_, anyhow::Error>(())
        })();

        progress.finish();
        if let Err(error) = scheduled {
            first_error = Some(error);
        } else if mode_uses_standard_pipeline(&args.mode)
            && !args.dry_run
            && let Err(error) = finish_standard_workers(
                &root,
                session,
                plans,
                &scans,
                &completed_workers,
                &mut summary,
                error_mode,
            )
        {
            first_error = Some(match first_error {
                Some(recoverable) => error.context(format!(
                    "post-processing also failed after a worker failure: {recoverable:#}"
                )),
                None => error,
            });
        }
    }

    let mut size_summary_block: Option<String> = None;
    if !args.dry_run && pipeline_summary_has_reportable_outcome(&summary) {
        if summary.integrity_state == Some("WARNINGS") {
            eprintln!(
                "{} Integrity verification reported {} issue(s); file outcome counts are unchanged",
                pick_symbol("⚠️", "[WARN]"),
                summary.integrity_issue_count
            );
        }
        if let Some(failed_files) = summary.total_count(3).filter(|count| *count > 0) {
            if let Some(error) = first_error.as_ref()
                && dev::infra::rich_panel::completed_file_failure_count(error) == Some(failed_files)
            {
                println!("[WARN] {error}");
            } else {
                eprintln!(
                    "\n   {} Exiting with failures: {failed_files} file(s) did not complete \
                 successfully.",
                    pick_symbol("❌", "[ERROR]")
                );
            }
            if !summary.failed_file_names.is_empty() || !summary.skipped_file_names.is_empty() {
                eprintln!("   Failed and skipped files:");
                for name in &summary.failed_file_names {
                    if let Some(code) = summary.inventory_failures.get(name) {
                        eprintln!("     [FAIL] Source retained ({code})");
                    } else {
                        eprintln!("     [FAIL] {name}");
                    }
                }
                for name in &summary.skipped_file_names {
                    eprintln!("     [SKIP] {name}");
                }
            }
        }
        print_summary_report(&summary);
        if (summary.total_count(0).is_some_and(|count| count > 0)
            || summary
                .fast_img_session_converted
                .is_some_and(|count| count > 0))
            && let Some((_, bytes)) = dev::app::session::converted_size_receipt(&summary)
            && let Some((before, after)) = bytes.input_bytes.zip(bytes.output_bytes)
        {
            let block = build_size_comparison_summary(
                before,
                after,
                if args.in_place { "in-place" } else { "normal" },
                processing_filter(args).verify_mode_label(),
            );
            println!("\n{block}");
            size_summary_block = Some(block);
        }
    }
    if let Some(sess) = session
        && let Err(error) = sess.finish_log(&summary, size_summary_block.as_deref())
    {
        if first_error.is_none() {
            return Err(error).context("write final processing summary");
        }
        return Err(error).context(format!(
            "write final processing summary; processing also failed: {}",
            first_error.as_ref().expect("checked")
        ));
    }
    print_elapsed(started.elapsed());
    eprintln!(
        "{} Session stamp: {}",
        pick_symbol("📋", "[LOG]"),
        session.map_or("-", |s| s.stamp())
    );

    if let Some(err) = first_error {
        // A worker can report one file even when several workers failed.
        if mode_uses_standard_pipeline(&args.mode)
            && !args.dry_run
            && summary.total_unprocessed() == Some(0)
            && let Some(failed) = summary.total_count(3).filter(|count| *count > 1)
            && dev::infra::rich_panel::completed_file_failure_count(&err).is_none()
        {
            return Err(err.context(format!(
                "Batch total: {failed} failed files. See individual diagnostics above"
            )));
        }
        return Err(err);
    }

    if !args.dry_run && pipeline_summary_has_reportable_outcome(&summary) {
        if summary.integrity_state == Some("WARNINGS") {
            bail!(
                "integrity verification reported {} issue(s); file outcome counts are unchanged",
                summary.integrity_issue_count
            );
        }
        if let Some(failed_files) = summary.total_count(3).filter(|count| *count > 0) {
            if summary.inventory_failures.len() == failed_files
                && summary.total_unprocessed() == Some(0)
                && (0..3).all(|index| summary.total_count(index).is_some())
            {
                for entry in scans.iter().flat_map(|scan| &scan.entries) {
                    if entry.probe_failure.is_some()
                        || summary
                            .inventory_failures
                            .contains_key(entry.source.path().to_string_lossy().as_ref())
                    {
                        foundation::batch_control::checkpoint()?;
                        entry
                            .source
                            .verify_unchanged()
                            .context("cannot confirm retention of rejected input")?;
                    }
                }
                return Err(CompletedWithFileFailures::OriginalsVerified(failed_files).into());
            }
            bail!("exiting with failures: {failed_files} file(s) did not complete successfully");
        }
    }

    Ok(())
}

fn finalize_handoff_preservation(
    source_root: &Path,
    optimized_root: &Path,
    session: &AppSession,
) -> Result<()> {
    draw_separator("Handoff Preserve (optional — post img/vid only)");
    let routed = extract_routed_video_paths_from_audit(session.session_audit())?;
    if routed.is_empty() {
        session.append_line(
            session.session_audit(),
            "HANDOFF_PRESERVE_SKIP reason=no_video_routes",
        )?;
        return Ok(());
    }

    let candidates = report_handoff_preserve_gaps_from_paths(source_root, optimized_root, &routed)?;
    session.append_line(
        session.session_audit(),
        &format!("HANDOFF_PRESERVE_SCAN candidates={}", candidates.len()),
    )?;

    if candidates.is_empty() {
        println!("   {} No handoff gaps detected", pick_symbol("✓", "[OK]"));
        session.append_line(session.session_audit(), "HANDOFF_PRESERVE_NONE_NEEDED")?;
        return Ok(());
    }

    let total_bytes: u64 = candidates.iter().map(|c| c.size_bytes).sum();
    println!(
        "   {} {} file(s) would be copied ({} total):",
        pick_symbol("⚠️", "[WARN]"),
        candidates.len(),
        format_bytes(total_bytes)
    );
    for candidate in &candidates {
        println!(
            "      • {}  ({})",
            candidate.rel_path,
            format_bytes(candidate.size_bytes)
        );
        session.append_line(
            session.session_audit(),
            &format!(
                "HANDOFF_PRESERVE_CANDIDATE path={} bytes={}",
                candidate.rel_path, candidate.size_bytes
            ),
        )?;
    }

    // The GUI retains unresolved handoff sources until a user selects the matching media operation.
    session.append_line(session.session_audit(), "HANDOFF_PRESERVE_SOURCE_RETAINED")?;
    Ok(())
}

const fn apply_mode_overrides(mut args: Args) -> Args {
    if mode_uses_standard_pipeline(&args.mode) {
        if args.images_only {
            args.mode = LaunchMode::Images;
        } else if args.videos_only {
            args.mode = LaunchMode::Videos;
        }
    }
    args
}

fn run_watch_loop(args: &Args, session: &AppSession) -> Result<()> {
    let watch_root = args
        .inputs
        .first()
        .context("watch mode requires an input directory")?
        .clone();
    let processing = AtomicBool::new(false);
    if args.watch {
        draw_separator("Watch Mode Enabled");
        println!(
            "{} Monitoring: {}",
            pick_symbol("👁", "[WATCH]"),
            watch_root.display()
        );
        println!("Press Ctrl+C to stop. Debouncing active.\n");
    }
    watch_directory_with_debounce(&watch_root, 2000, move |event| {
        let relevant = event.paths.iter().any(|path| {
            path.extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| is_watch_trigger_ext(&format!(".{ext}")))
        });
        if !relevant {
            return;
        }
        if processing
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return;
        }
        eprintln!(
            "{} Watch trigger — re-running pipeline",
            pick_symbol("🔄", "[UPDATE]")
        );
        if let Err(err) = run_drag_drop(args, Some(session), None) {
            eprintln!(
                "{} watch reprocess error: {err:#}",
                pick_symbol("⚠️", "[WARN]")
            );
        }
        processing.store(false, Ordering::SeqCst);
    })
}

fn validate_launcher_photos_working_copy_location(args: &Args) -> Result<()> {
    if !args.uses_checkpoint() || !args.shortest_path {
        return Ok(());
    }
    let [input] = args.inputs.as_slice() else {
        return Ok(());
    };
    use foundation::pipeline::verification::{
        matching_working_copy_markers, selected_working_copy_marker,
        validate_new_photos_working_copy_location, validate_photos_state_location,
    };
    let source = match fs::metadata(input) {
        Ok(_) => fast_img_source_root_for_run(input)?,
        Err(error)
            if error.kind() == io::ErrorKind::NotFound
                && (args.retry || args.resume || args.retry_failed) =>
        {
            if let Some(selected) = args
                .retry_failed_parent
                .as_deref()
                .or(args.output.as_deref())
            {
                // Retry admission checks the input against the exact recorded scope later.
                foundation::fast_img_store::read_marker(selected)?.src_dir
            } else {
                selected_failed_retry_parent(args, input)?
                    .context("missing Fast IMG Photos input requires an exact saved output")?
                    .marker()
                    .src_dir
                    .clone()
            }
        }
        Err(error) => return Err(error).context("inspect Fast IMG Photos input before starting"),
    };
    validate_photos_state_location(&source)?;
    if fast_img_cleanup_recovery_for_run(args)?.is_some() {
        return Ok(());
    }
    if args.retry_failed {
        // Existing children keep their location. Parent selection validates the
        // private working-copy location when it must propose a new child.
        failed_retry_parent_for_run(args, input)?;
        return Ok(());
    }
    if !args.no_resume {
        let markers =
            match matching_working_copy_markers(&source, args.delivery_strategy().unwrap_or("jxl"))
            {
                Ok(markers) => markers,
                Err(error) if foundation::fast_img_store::is_state_migration_required(&error) => {
                    return Ok(());
                }
                Err(error) => return Err(error.into()),
            };
        if selected_working_copy_marker(&markers)?.is_some() {
            return Ok(());
        }
    }
    validate_new_photos_working_copy_location(&source)?;
    Ok(())
}

fn initialize_launcher_runtime(args: &Args) -> Result<()> {
    load_local_env()?;
    validate_launcher_photos_working_copy_location(args)?;
    foundation::init_ghost_mode().context("Failed to initialize ghost mode")?;
    let mut runtime = foundation::runtime_config::load(None, false)?;
    args.performance.apply_to(&mut runtime);
    args.cache.apply_to(&mut runtime);
    args.photos.apply_to(&mut runtime);
    if args.mode == LaunchMode::FastImg {
        runtime.enforce_regular_img();
    }
    foundation::runtime_config::install(runtime.config)
}

fn inspect_routing_plan(
    args: &Args,
    scratch_directory: impl FnOnce() -> Result<PathBuf>,
) -> Result<dev::infra::preflight_plan::PreflightReport> {
    anyhow::ensure!(
        mode_uses_standard_pipeline(&args.mode),
        "--plan-json supports only auto, images, or videos; it does not preview Fast or management modes"
    );
    anyhow::ensure!(
        !args.inputs.is_empty(),
        "--plan-json requires at least one input"
    );
    anyhow::ensure!(
        args.backup.is_none() && args.photos_album_id.is_none() && args.photos_folder_id.is_none(),
        "backup and Photos recovery selections are not applicable to standard routing plans"
    );
    validate_media_options(args)?;
    let mut observed_volumes = std::collections::BTreeMap::new();
    let plans = standard_input_plans(args)?
        .iter()
        .map(|plan| {
            let input = plan
                .inputs
                .first()
                .context("routing plan omitted its input")?;
            safety_check(input)?;
            let mut routing = dev::infra::preflight_plan::RoutingPlan::inspect(
                input,
                plan.output.as_deref(),
                processing_filter(plan),
                plan.in_place,
            )?;
            use dev::infra::preflight_plan::StorageObservation;
            let output = plan.output.as_deref().filter(|_| !plan.in_place);
            routing.storage = StorageObservation::observe_destination(
                standard_resource_directory(input, output),
                &mut observed_volumes,
            );
            Ok(routing)
        })
        .collect::<Result<Vec<_>>>()?;
    let required = [
        ("img", plans.iter().any(|plan| plan.selected_images > 0)),
        ("vid", plans.iter().any(|plan| plan.selected_videos > 0)),
    ];
    let workers = if required.iter().any(|(_, selected)| *selected) {
        let root = resolve_runtime_root()?;
        required
            .into_iter()
            .filter(|(_, selected)| *selected)
            .map(|(name, _)| {
                dev::infra::preflight_plan::WorkerObservation::inspect(
                    name,
                    cli_binary(&root, name),
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    dev::infra::preflight_plan::PreflightReport::new(plans, workers, scratch_directory)
}

fn inspect_fast_img_retry_plan(args: &Args) -> Result<serde_json::Value> {
    use foundation::fast_img_store::{
        FailedRetryContext, failed_retry_context, inspect_failed_retry_parent_for_delivery,
        is_state_migration_required, read_marker,
    };
    use foundation::pipeline::verification::{
        inspect_fresh_working_copy_dir_for_delivery, is_photos_working_copy_unavailable,
        matching_working_copy_markers, selected_working_copy_marker,
    };

    const OCCUPIED_OUTPUT_LIMIT: usize = 128;

    let [input] = args.inputs.as_slice() else {
        bail!("Fast IMG conflict preview requires exactly one input");
    };
    anyhow::ensure!(
        args.uses_checkpoint()
            && !args.in_place
            && args.backup.is_none()
            && args.photos_album_id.is_none()
            && args.photos_folder_id.is_none(),
        "Fast IMG conflict preview requires a working copy and no recovery selections"
    );
    validate_media_options(args)?;
    input.to_str().context("Fast IMG input path is not UTF-8")?;
    let strategy = args.delivery_strategy().unwrap_or("jxl");
    anyhow::ensure!(
        matches!(strategy, "jxl" | "avif" | "gif" | "hevc-mov" | "apple-vid"),
        "unsupported Fast IMG strategy"
    );
    let metadata = match fs::symlink_metadata(input) {
        Ok(_) => {
            safety_check(input)?;
            let metadata = fs::metadata(input)?;
            anyhow::ensure!(
                metadata.is_dir() || metadata.is_file(),
                "Fast IMG preview input is not a file or directory"
            );
            Some(metadata)
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => None,
        Err(error) => return Err(error).context("inspect Fast IMG preview input"),
    };
    let decision = if args.retry_failed {
        "failed_only"
    } else if args.no_resume {
        "fresh"
    } else if args.retry || args.resume {
        "continue"
    } else {
        "automatic"
    };
    let migration_required = |source: &Path| -> Result<_> {
        foundation::pipeline::verification::validate_photos_state_location(source)?;
        Ok(serde_json::json!({
            "schema_version": 1,
            "kind": "fast_img_retry_plan_migration_required",
            "input_path": input,
            "source_root": source,
            "strategy": strategy,
            "photos": args.shortest_path,
            "decision": decision,
        }))
    };
    let explicit_parent = match selected_failed_retry_parent(args, input) {
        Ok(parent) => parent,
        Err(error)
            if !args.retry_failed
                && metadata.is_some()
                && error
                    .downcast_ref::<io::Error>()
                    .is_some_and(is_state_migration_required) =>
        {
            return migration_required(&fast_img_source_root_for_run(input)?);
        }
        Err(error) => return Err(error),
    };
    if let Some(parent) = &explicit_parent
        && metadata.as_ref().is_some_and(fs::Metadata::is_file)
    {
        let resolved = input.canonicalize()?;
        let marker = parent.marker();
        anyhow::ensure!(
            marker.failed_source_count() == 1
                && marker
                    .all_failed_sources()
                    .next()
                    .is_some_and(|(relative, _)| {
                        resolved.as_os_str() == marker.src_dir.join(relative).as_os_str()
                    }),
            "failed-only retry requires the exact saved source directory or its sole failed file"
        );
    }
    let cleanup_recovery = fast_img_cleanup_recovery_for_run(args)?;
    let source = if metadata.is_some() {
        let source = fast_img_source_root_for_run(input)?;
        safety_check(&source)?;
        source
    } else {
        cleanup_recovery
            .as_ref()
            .or_else(|| explicit_parent.as_ref().map(|parent| parent.marker()))
            .context("missing Fast IMG input has no exact saved retry scope")?
            .src_dir
            .clone()
    };
    let markers = match matching_working_copy_markers(&source, strategy) {
        Ok(markers) => markers,
        Err(error)
            if !args.retry_failed && metadata.is_some() && is_state_migration_required(&error) =>
        {
            return migration_required(&source);
        }
        Err(error) => return Err(error.into()),
    };
    anyhow::ensure!(
        markers.len() <= OCCUPIED_OUTPUT_LIMIT,
        "Fast IMG conflict preview has too many saved outputs"
    );
    let saved_previous = if let Some(parent) = &explicit_parent {
        let path = if args.retry_failed {
            parent.marker().working_copy.clone()
        } else {
            parent.child_working_copy().to_owned()
        };
        markers.iter().find(|marker| marker.working_copy == path)
    } else if let Some(recovery) = &cleanup_recovery {
        markers
            .iter()
            .find(|marker| marker.working_copy == recovery.working_copy)
    } else {
        selected_working_copy_marker(&markers)?
    };
    anyhow::ensure!(
        (explicit_parent.is_none() && cleanup_recovery.is_none()) || saved_previous.is_some(),
        "Fast IMG selected checkpoint changed while reading its saved scope"
    );
    let (fresh_output, fresh_unavailable_reason, collisions) =
        match inspect_fresh_working_copy_dir_for_delivery(
            &source,
            args.shortest_path,
            OCCUPIED_OUTPUT_LIMIT,
        ) {
            Ok((output, collisions)) => (Some(output), None, collisions),
            Err(error)
                if !args.retry_failed
                    && metadata.is_some()
                    && is_state_migration_required(&error) =>
            {
                return migration_required(&source);
            }
            Err(error)
                if args.shortest_path
                    && !args.no_resume
                    && saved_previous.is_some()
                    && is_photos_working_copy_unavailable(&error) =>
            {
                (None, Some("private_working_copy_unavailable"), Vec::new())
            }
            Err(error) => return Err(error.into()),
        };
    let mut requested_delivery = None;
    let mut delivery_conflict = |marker: &foundation::pipeline::verification::WorkingCopyMarker,
                                 context: Option<&FailedRetryContext>|
     -> Result<Option<&'static str>> {
        let requested = match &mut requested_delivery {
            Some(requested) => requested,
            None => requested_delivery.insert(failed_retry_delivery(args)?),
        };
        if let Some(context) = context {
            return Ok((requested != context.requested_delivery()).then_some(
                "Existing failed retry has a different requested delivery target; no task was reused or reset"
            ));
        }
        Ok(foundation::fast_img::saved_delivery_conflict(
            marker, requested,
        )?)
    };
    let previous_context = saved_previous
        .map(|marker| failed_retry_context(&marker.working_copy))
        .transpose()?
        .flatten();
    let conflict = if let Some(marker) = saved_previous
        && !args.retry_failed
        && !args.no_resume
        && !args.recover_photos_cleanup
    {
        delivery_conflict(marker, previous_context.as_ref())?
    } else {
        None
    };
    if let Some(reason) = conflict
        && (decision != "automatic" || fresh_output.is_none())
    {
        bail!("MFB_RESUME_DESTINATION_CONFLICT: {reason}");
    }
    let previous_delivery_conflict = conflict.is_some();
    let recorded_receipts = saved_previous
        .filter(|_| args.shortest_path)
        .map(|marker| marker.photos_imported_assets.len() + marker.tier2_imported_assets.len())
        .filter(|&count| count > 0);
    let inspectable_receipts = recorded_receipts.filter(|_| {
        !previous_delivery_conflict
            && saved_previous.is_some_and(|marker| {
                marker.is_delivery_complete() && marker.photos_library_path.is_some()
            })
    });
    let can_confirm_legacy_cleanup = args.shortest_path
        && !previous_delivery_conflict
        && saved_previous
            .is_some_and(foundation::fast_img_store::legacy_cleanup_authorization_available);
    let previous = saved_previous.map(|marker| serde_json::json!({
        "checkpoints": markers.iter().map(|entry| entry.resume_choice()).collect::<Vec<_>>(),
        "selected_token": marker.resume_choice()["token"],
        "output_path": marker.working_copy,
        "stage": marker.stage.as_str(),
        "terminal": marker.is_delivery_complete(),
        "recorded_failed_count": marker.failed_source_count(),
        "recorded_photos_receipts": recorded_receipts,
        "inspectable_photos_receipts": inspectable_receipts,
        "failed_retry_parent_output": previous_context.as_ref().map(|context| &context.parent().working_copy),
        "delivery_conflict": previous_delivery_conflict,
        "saved_delete_source": marker.delete_source,
        "legacy_cleanup_authorization_available": can_confirm_legacy_cleanup,
        "legacy_preimport_encoded_count": (can_confirm_legacy_cleanup && marker.photos_library_path.is_none()).then_some(marker.blake3_log.len()),
        "saved_in_source_directory": marker.in_source_directory,
        "cleanup_conflict": marker.delete_source.unwrap_or(false) != args.delete_source,
    }));
    let failed_parent = if args.retry_failed {
        explicit_parent
    } else {
        match saved_previous.filter(|marker| {
            !previous_delivery_conflict
                && marker.is_delivery_complete()
                && marker.failed_source_count() > 0
                && marker.source_disposition_is_complete()
                && marker.processing_contract.is_some()
        }) {
            Some(marker) => match inspect_failed_retry_parent_for_delivery(
                &marker.working_copy,
                args.shortest_path,
            ) {
                Ok(parent) => Some(parent),
                Err(error) if args.shortest_path && is_photos_working_copy_unavailable(&error) => {
                    None
                }
                Err(error) => return Err(error.into()),
            },
            None => None,
        }
    };
    let mut occupied: std::collections::BTreeMap<PathBuf, &str> = markers
        .iter()
        .map(|marker| (marker.working_copy.clone(), "saved_task"))
        .collect();
    for (path, saved) in collisions {
        occupied.entry(path).or_insert(if saved {
            "saved_task"
        } else {
            "filesystem_only"
        });
    }
    let failed_only = failed_parent
        .as_ref()
        .map(|parent| -> Result<_> {
            let path = parent.child_working_copy();
            let current = match fs::symlink_metadata(path) {
                Ok(metadata) => Some(metadata),
                Err(error) if error.kind() == io::ErrorKind::NotFound => None,
                Err(error) => return Err(error).context("inspect prospective failed-only output"),
            };
            let state = if current.as_ref().is_some_and(|metadata| !metadata.is_dir()) {
                occupied.entry(path.to_owned()).or_insert("filesystem_only");
                "conflict"
            } else {
                match read_marker(path) {
                    Ok(child) => {
                        occupied.insert(path.to_owned(), "saved_task");
                        let matches = match failed_retry_context(path)? {
                            Some(context) if context.parent() == parent.marker() => {
                                let conflict = delivery_conflict(&child, Some(&context))?;
                                if let Some(reason) = conflict
                                    && args.retry_failed
                                {
                                    bail!("MFB_RESUME_DESTINATION_CONFLICT: {reason}");
                                }
                                conflict.is_none()
                            }
                            _ => false,
                        };
                        if !matches {
                            "conflict"
                        } else if child.is_delivery_complete() {
                            "completed"
                        } else {
                            "existing"
                        }
                    }
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {
                        if current.is_some() {
                            occupied.insert(path.to_owned(), "filesystem_only");
                            "conflict"
                        } else {
                            "available"
                        }
                    }
                    Err(error) => {
                        return Err(error).context("read prospective failed-only checkpoint");
                    }
                }
            };
            Ok(serde_json::json!({"output_path": path, "state": state}))
        })
        .transpose()?;
    let proposed = if args.retry_failed {
        anyhow::ensure!(
            fresh_unavailable_reason.is_none()
                || failed_only.as_ref().is_some_and(|child| {
                    matches!(child["state"].as_str(), Some("existing" | "completed"))
                }),
            "Photos private working-copy storage is unavailable and there is no reusable failed-only output"
        );
        failed_parent
            .as_ref()
            .context("failed-only selection has no exact parent")?
            .child_working_copy()
    } else if let Some(marker) =
        saved_previous.filter(|_| !args.no_resume && !previous_delivery_conflict)
    {
        &marker.working_copy
    } else {
        fresh_output
            .as_deref()
            .context("no available output for the requested Fast IMG operation")?
    };
    anyhow::ensure!(
        args.output
            .as_deref()
            .is_none_or(|configured| configured == proposed),
        "Fast IMG requested output no longer matches the observed output"
    );

    anyhow::ensure!(
        occupied.len() <= OCCUPIED_OUTPUT_LIMIT,
        "Fast IMG conflict preview has too many occupied outputs"
    );
    let storage = dev::infra::preflight_plan::StorageObservation::observe(
        output_resource_check_dir(proposed),
    );
    let mut unknown = vec!["current_media_verification"];
    if args.shortest_path {
        unknown.push("photos_duplicate_count");
    }
    let mut overlap = None;
    let saved_photos = args.inspect_saved_photos.as_deref().map(|selected| -> Result<_> {
        let marker = saved_previous.context("no saved task for the requested Photos inspection")?;
        anyhow::ensure!(selected.as_os_str() == marker.working_copy.as_os_str(), "saved Photos task changed before inspection");
        let recorded = inspectable_receipts.context("Photos inspection requires a completed task with matching library and recorded originals")?;
        let verified = if delivery_conflict(marker, previous_context.as_ref())?.is_none() {
            if decision == "fresh" {
                saved_photos_inspection(foundation::fast_img::inspect_saved_photos_overlap(marker, input))?.map(|(verified, count)| {
                    overlap = count;
                    verified
                })
            } else {
                saved_photos_inspection(foundation::fast_img::inspect_saved_photos_originals(marker))?
            }
        } else {
            None
        };
        Ok(serde_json::json!({"output_path": selected, "recorded": recorded, "verified": verified}))
    }).transpose()?;
    let mut report = serde_json::json!({
        "schema_version": 2,
        "kind": "fast_img_retry_plan",
        "input_path": input,
        "source_root": source,
        "strategy": strategy,
        "photos": args.shortest_path,
        "decision": decision,
        "proposed_output": proposed,
        "storage": {"output_path": proposed, "observation": storage},
        "fresh_output": fresh_output,
        "fresh_unavailable_reason": fresh_unavailable_reason,
        "previous": previous,
        "failed_only": failed_only,
        "occupied_outputs": occupied.into_iter().map(|(path, ownership)| serde_json::json!({"path": path, "ownership": ownership})).collect::<Vec<_>>(),
        "currently_verified_completed": null,
        "currently_verified_reusable": null,
        "potential_duplicate_photos": overlap,
        "unknown": unknown,
    });
    if let Some(inspection) = saved_photos {
        report["saved_photos_originals"] = inspection;
    }
    if args.inspect_failed_inputs {
        let parent = failed_parent
            .as_ref()
            .context("missing failed-only parent")?;
        anyhow::ensure!(
            args.retry_failed_parent.as_ref() == Some(&parent.marker().working_copy),
            "failed-only input inspection requires the exact selected parent"
        );
        let child = parent.child_working_copy();
        let selected = parent.marker().failed_source_count();
        let inputs = match report["failed_only"]["state"].as_str() {
            Some("available") => {
                let blocked = match foundation::fast_img_store::capture_failed_retry_admissions(
                    parent,
                ) {
                    Ok(admissions) => {
                        anyhow::ensure!(
                            admissions.len() == selected,
                            "incomplete failed-only admission observation"
                        );
                        0
                    }
                    Err(error) => {
                        let Some(evidence) = error.downcast_ref::<foundation::fast_img_store::FailedRetryAdmissionBlocked>() else { return Err(error); };
                        evidence.issues.len()
                    }
                };
                anyhow::ensure!(
                    read_marker(child).is_err_and(|e| e.kind() == io::ErrorKind::NotFound)
                        && fs::symlink_metadata(child)
                            .is_err_and(|e| e.kind() == io::ErrorKind::NotFound),
                    "failed-only task changed during input inspection"
                );
                serde_json::json!({"selected": selected, "blocked": blocked})
            }
            Some("existing") => {
                let marker = read_marker(child)?;
                let context = failed_retry_context(child)?
                    .context("missing failed-only admission manifest")?;
                anyhow::ensure!(
                    !marker.is_delivery_complete()
                        && context.parent() == parent.marker()
                        && context.admissions().len() == selected
                        && delivery_conflict(&marker, Some(&context))?.is_none(),
                    "failed-only child does not match the selected task"
                );
                let plan =
                    foundation::fast_img_store::inspect_failed_retry_inputs(&marker, &context)?;
                anyhow::ensure!(
                    read_marker(child)? == marker
                        && failed_retry_context(child)?.as_ref() == Some(&context),
                    "failed-only task changed during input inspection"
                );
                serde_json::json!({"selected": selected, "blocked": plan.blocked.len(),
                    "absent_with_delivery_record": plan.absent_with_delivery_record})
            }
            _ => bail!("failed-only input inspection requires a new or unfinished retry"),
        };
        let current = inspect_failed_retry_parent_for_delivery(
            &parent.marker().working_copy,
            args.shortest_path,
        )?;
        anyhow::ensure!(
            current.snapshot_blake3() == parent.snapshot_blake3()
                && current.child_working_copy() == child,
            "failed-only task changed during input inspection"
        );
        report["failed_inputs"] = inputs;
    }
    Ok(report)
}

fn migrate_fast_img_state(args: &Args) -> Result<serde_json::Value> {
    let [input] = args.inputs.as_slice() else {
        bail!("Fast IMG state migration requires exactly one input");
    };
    validate_media_options(args)?;
    anyhow::ensure!(
        args.uses_checkpoint(),
        "Shared media checkpoint migration requires Fast IMG or Fast VID"
    );
    anyhow::ensure!(
        matches!(
            args.delivery_strategy().unwrap_or("jxl"),
            "jxl" | "avif" | "gif" | "hevc-mov" | "apple-vid"
        ),
        "unsupported Fast IMG strategy"
    );
    input.to_str().context("Fast IMG input path is not UTF-8")?;
    safety_check(input)?;
    let metadata = fs::metadata(input)?;
    anyhow::ensure!(
        metadata.is_dir() || metadata.is_file(),
        "Fast IMG migration input is not a file or directory"
    );
    let source = fast_img_source_root_for_run(input)?;
    safety_check(&source)?;
    // Explicit migration may be offered by a Photos preview and writes the
    // formal store before normal launch admission. Guard every delivery mode.
    foundation::pipeline::verification::validate_photos_state_location(&source)?;
    let _production_lease = foundation::production_lock::acquire_production_lease()?;
    let _source_lock = acquire_global_lock(&source)?;
    anyhow::ensure!(
        fast_img_source_root_for_run(input)? == source && source.canonicalize()? == source,
        "Fast IMG migration source changed while acquiring its lock"
    );
    let report = foundation::fast_img_store::migrate_legacy_for_source(&source, None)?;
    Ok(serde_json::json!({
        "schema_version": 1,
        "kind": "fast_img_state_migration",
        "input_path": input,
        "source_root": source,
        "migrated": report.migrated,
        "retired": report.retired,
    }))
}

#[cfg(unix)]
fn isolate_preflight_process_group() -> Result<()> {
    // Read-only probes inherit this group, allowing GUI cancellation to reap them together.
    let already_isolated = unsafe { libc::getpgrp() == libc::getpid() };
    if !already_isolated && unsafe { libc::setpgid(0, 0) } != 0 {
        return Err(std::io::Error::last_os_error())
            .context("isolate read-only preflight process group");
    }
    Ok(())
}

fn start_leased_session<L>(
    acquire_lease: impl FnOnce() -> Result<L>,
    start_session: impl FnOnce() -> Result<AppSession>,
) -> Result<(L, AppSession)> {
    let lease = acquire_lease()?;
    Ok((lease, start_session()?))
}

fn main() -> Result<std::process::ExitCode> {
    let args = apply_mode_overrides(Args::parse());
    foundation::entry_guard::require_gui_worker()?;
    validate_photos_route(&args)?;
    if args.plan_json {
        // The GUI reads a single JSON report. Keep probe stderr for classification only.
        foundation::progress_mode::set_verbose_mode(false);
        #[cfg(unix)]
        isolate_preflight_process_group()?;
        if args.delivery_preview {
            println!("{}", serde_json::to_string(&preview_delivery(&args)?)?);
            return Ok(std::process::ExitCode::SUCCESS);
        }
        anyhow::ensure!(
            !args.keeps_vid_originals_in_place(),
            "local original inspection has no checkpoint plan; use --dry-run to inspect the selected sources"
        );
        if args.uses_checkpoint() {
            anyhow::ensure!(
                !args.inspector_view,
                "the routing inspector requires standard processing"
            );
            if args.shortest_path {
                load_local_env()?;
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&inspect_fast_img_retry_plan(&args)?)?
            );
        } else {
            anyhow::ensure!(
                args.inspect_saved_photos.is_none() && !args.inspect_failed_inputs,
                "saved task inspection requires a checkpoint preview"
            );
            load_local_env()?;
            let report = inspect_routing_plan(&args, || {
                let scratch = foundation::process_lock::inspect_mfb_root_path()?.join("tmp");
                output_resource_check_dir(&scratch)
            })?;
            if args.inspector_view {
                use std::io::Write;
                std::io::stdout()
                    .lock()
                    .write_all(&report.into_inspector_json()?)?;
            } else {
                println!("{}", serde_json::to_string_pretty(&report)?);
            }
        }
        return Ok(std::process::ExitCode::SUCCESS);
    }
    if args.migrate_fast_img_state {
        #[cfg(unix)]
        isolate_preflight_process_group()?;
        load_local_env()?;
        println!(
            "{}",
            serde_json::to_string_pretty(&migrate_fast_img_state(&args)?)?
        );
        return Ok(std::process::ExitCode::SUCCESS);
    }
    unsafe {
        std::env::set_var("MFB_GUI_LAUNCH", "1");
        std::env::set_var("FORCE_COLOR", "1");
        std::env::set_var("CLICOLOR_FORCE", "1");
        if std::env::var("MODERN_FORMAT_DISABLE_STRICT_MEDIA_CONVERSION").is_err() {
            std::env::set_var("MODERN_FORMAT_DISABLE_STRICT_MEDIA_CONVERSION", "0");
        }
    }
    initialize_launcher_runtime(&args)?;
    install_signal_handlers()?;
    // Registration and final archival both write history, including in a dry run.
    let (_production_lease, mut session) = start_leased_session(
        foundation::production_lock::acquire_production_lease,
        AppSession::start,
    )?;
    println!(
        "MFB_LOG_DIRECTORY={}",
        serde_json::to_string(&session.log_dir().to_string_lossy())?
    );
    let mut dir_lock = None;

    let mut run_result = (|| {
        if args.shortest_path || advanced_photos_requested() {
            println!(
                "[PHOTOS] configured=photos route={} preview={} resume={} delete_after_verification={}",
                if advanced_photos_requested() {
                    "advanced"
                } else {
                    "regular"
                },
                args.dry_run,
                args.retry || args.resume || args.retry_failed,
                args.delete_source
            );
        }
        if args.inputs.is_empty() {
            return run_with_history(&args, Some(&session), || {
                bail!("at least one input path is required")
            });
        }
        let setup_result: Result<()> = (|| {
            session.set_project_label(&args.inputs[0]);
            if args.in_place && !matches!(args.mode, LaunchMode::FastImg) {
                dir_lock = Some(acquire_global_lock(args.inputs.first().expect("input"))?);
            }
            Ok(())
        })();
        if let Err(error) = setup_result {
            return run_with_history(&args, Some(&session), || Err(error));
        }
        run_drag_drop(&args, Some(&session), dir_lock.as_ref())?;
        if args.watch {
            run_watch_loop(&args, &session)?;
        }
        Ok(())
    })();

    match session.archive() {
        Ok(Some(bundle)) => {
            println!(
                "{} Archived session bundle: {}",
                pick_symbol("📦", "[ARCHIVE]"),
                bundle.display()
            );
        }
        Ok(None) => {}
        Err(err) => {
            if run_result.is_ok() {
                return Err(err);
            }
            eprintln!("drag/drop session archive failed: {err:#}");
            let processing = format!("{:#}", run_result.as_ref().expect_err("checked"));
            run_result = Err(err.context(format!(
                "archive session; processing also reported: {processing}"
            )));
        }
    }
    if run_result.is_err() {
        if foundation::batch_control::is_cancelled()? {
            eprintln!("Batch cancelled after active media work reached a safe boundary.");
            std::process::exit(130);
        }
        report_drag_drop_failure(&run_result);
    }
    match run_result {
        Err(error)
            if error.chain().count() == 1
                && (error.is::<FastImgPartialDelivery>()
                    || error.is::<RequestedVerificationDeferral>()) =>
        {
            Ok(std::process::ExitCode::FAILURE)
        }
        Err(error) if dev::infra::rich_panel::completed_file_failure_count(&error).is_some() => {
            Ok(std::process::ExitCode::FAILURE)
        }
        other => other.map(|()| std::process::ExitCode::SUCCESS),
    }
}

fn report_drag_drop_failure(result: &Result<()>) {
    if let Err(err) = result {
        if foundation::production_lock::is_production_task_busy(err) {
            return;
        }
        let completed_failures = dev::infra::rich_panel::completed_file_failure_count(err);
        if err.chain().count() == 1 && err.is::<RequestedVerificationDeferral>() {
            println!(
                "[VERIFICATION DEFERRED] Final verification was deferred by request. Resume the task for strict verification and cleanup."
            );
            return;
        }
        if err.chain().count() == 1
            && let Some(outcome) = err.downcast_ref::<FastImgPartialDelivery>()
        {
            eprintln!(
                "[PARTIAL DELIVERY] {} file(s) delivered; {} file(s) failed. See the individual failure records and source cleanup receipts.",
                outcome.delivered, outcome.failed
            );
            return;
        }
        if let Some(blocked) = PhotosQuarantineBlocked::from_error(err) {
            println!(
                "MFB_BATCH_PHOTOS_QUARANTINE_BLOCKED={}",
                serde_json::json!({"schema_version": 1, "quarantined": blocked.count})
            );
            println!("[WARN] {blocked}");
            return;
        }
        if let Some(failed) = completed_failures {
            println!(
                "MFB_BATCH_FILE_ERRORS_COMPLETE={}",
                serde_json::json!({"schema_version": 1, "failed": failed})
            );
        } else {
            eprintln!("{err:#}");
        }
        print_pipeline_failure_panel(completed_failures);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dev::app::session::history_summary_payload;
    use dev::app::worker::{
        BinaryObservation, ChildConfigMarker, INVOCATION_MAX_ARGUMENT_BYTES,
        INVOCATION_MAX_ARGUMENTS, collect_config_leaf_paths,
    };
    use dev::infra::process_stream::ProcessorByteTotals;
    use foundation::infra::runtime_config::RuntimeConfig;
    use std::collections::BTreeMap;

    #[test]
    fn photos_route_rejects_silent_local_execution() -> Result<()> {
        let args = Args::try_parse_from(["pemia", "--mode", "images", "--shortest-path"])?;
        anyhow::ensure!(validate_photos_route(&args).is_err());
        Ok(())
    }

    #[test]
    fn photos_worker_cannot_claim_local_success_as_an_import() -> Result<()> {
        let stats = ProcessorStats {
            succeeded: 1,
            ..Default::default()
        };
        let local = || Some(serde_json::json!({"photos_verified": 0}));
        assert!(verify_photos_worker_result(None, &stats, true).is_err());
        assert!(verify_photos_worker_result(local(), &stats, true).is_err());
        verify_photos_worker_result(local(), &stats, false)?;
        let receipt = |verified, sent, confirmed| {
            Some(serde_json::json!({
                "photos_verified": verified, "photos_import_activity": {"submitted": sent, "acknowledged": confirmed}
            }))
        };
        assert!(verify_photos_worker_result(receipt(0, 1, 0), &stats, true).is_err());
        assert!(verify_photos_worker_result(receipt(1, 0, 1), &stats, true).is_err());
        assert!(
            verify_photos_worker_result(
                Some(serde_json::json!({"photos_verified": 1})),
                &stats,
                true
            )
            .is_err()
        );
        verify_photos_worker_result(receipt(1, 1, 1), &stats, true)?;
        verify_photos_worker_result(receipt(1, 0, 0), &stats, true)?;
        Ok(())
    }

    #[test]
    fn adjacent_preview_uses_live_planners_without_reserving_or_scanning() -> Result<()> {
        const CHILD: &str = "PEMIA_TEST_ADJACENT_PREVIEW";
        if let Some(root) = std::env::var_os(CHILD) {
            let dir = PathBuf::from(root);
            let album = dir.join("Test album");
            fs::create_dir(&album)?;
            let file = album.join("photo.png");
            fs::write(&file, b"synthetic, deliberately undecodable")?;
            let flags = ["pemia", "--plan-json", "--delivery-preview"];
            for (mode, input, expected) in [
                ("fast-img", &file, dir.join("Test album_optimized")),
                ("fast-vid", &file, album.join("photo.png_optimized")),
                ("images", &file, album.join("photo.png_optimized")),
                ("videos", &file, album.join("photo.png_optimized")),
                ("images", &album, dir.join("Test album_optimized")),
            ] {
                let args = Args::try_parse_from(flags.into_iter().chain([
                    "--mode",
                    mode,
                    "--",
                    input.to_str().unwrap(),
                ]))?;
                assert_eq!(preview_adjacent_directory(&args)?, expected);
                assert!(!expected.try_exists()?);
            }
            for name in ["photo.png_optimized", "photo.png_optimized_2"] {
                fs::create_dir(album.join(name))?;
            }
            for mode in ["videos", "fast-vid"] {
                let mut args = Args::try_parse_from(flags.into_iter().chain([
                    "--mode",
                    mode,
                    "--",
                    file.to_str().unwrap(),
                ]))?;
                let planned = preview_adjacent_directory(&args)?;
                assert_eq!(planned, album.join("photo.png_optimized_3"));
                assert!(!planned.try_exists()?);
                args.inputs.push(album.clone());
                assert!(preview_adjacent_directory(&args).is_err());
            }
            let other = dir.join("separate").join("Test album");
            fs::create_dir_all(&other)?;
            let hardlink = other.join("alias.png");
            fs::hard_link(&file, &hardlink)?;
            let sibling = album.join("keep.png");
            fs::write(&sibling, b"another image")?;
            fs::create_dir(dir.join("Test album_optimized"))?;
            for mode in ["images", "videos", "fast-img", "fast-vid"] {
                let mut args = Args::try_parse_from(flags.into_iter().chain(["--mode", mode]))?;
                for pair in [
                    [&file, &file],
                    [&album, &file],
                    [&file, &album],
                    [&album, &album],
                ] {
                    args.inputs = pair.into_iter().cloned().collect();
                    assert!(preview_delivery(&args).is_err());
                }
                #[cfg(any(unix, windows))]
                {
                    args.inputs = vec![file.clone(), hardlink.clone()];
                    assert!(preview_delivery(&args).is_err());
                }
                args.inputs = vec![album.clone(), other.clone()];
                let batch = preview_delivery(&args)?;
                assert_eq!(batch.count, 2);
                assert_eq!(batch.directory, Some(dir.join("Test album_optimized_2")));
                assert!(!dir.join("Test album_optimized_2").try_exists()?);
                args.inputs = vec![file.clone(), sibling.clone()];
                assert_eq!(preview_delivery(&args)?.count, 2);
                if mode == "images" {
                    args.in_place = true;
                    assert!(preview_delivery(&args)?.directory.is_none());
                    args.inputs.push(album.clone());
                    assert!(preview_delivery(&args).is_err());
                }
            }
            let mut outputs = BTreeSet::new();
            let sources = checked_input_paths(&[album.clone(), other.clone()])?;
            assert!(check_output_path(&sources, &mut outputs, &other.join("inside")).is_err());
            assert!(check_output_path(&sources, &mut outputs, &dir).is_err());
            let planned = dir.join("fresh");
            check_output_path(&sources, &mut outputs, &planned)?;
            assert!(check_output_path(&sources, &mut outputs, &planned.join("nested")).is_err());
            assert!(!planned.try_exists()?);
            assert_eq!(fs::read(&file)?, b"synthetic, deliberately undecodable");
            assert!(!dir.join("state").try_exists()?);
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let status = Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "tests::adjacent_preview_uses_live_planners_without_reserving_or_scanning",
                "--nocapture",
            ])
            .env(CHILD, &root)
            .env("PEMIA_OUTPUT_NEXT_TO_SOURCE", "0")
            .env("PEMIA_DELIVERY_INTENT", "local")
            .env("PEMIA_REGULAR_LOCAL_DESTINATION", "adjacent")
            .env("PEMIA_LOCAL_OUTPUT_PARENT", "")
            .env("MFB_HOME_ROOT", root.join("state"))
            .env_remove("MFB_LOG_DIR")
            .env_remove("PEMIA_ADVANCED_PHOTOS")
            .status()?;
        anyhow::ensure!(status.success(), "adjacent preview failed");
        Ok(())
    }

    #[test]
    fn advanced_photos_plan_separates_media_and_resumes_only_a_saved_generation() -> Result<()> {
        const CHILD: &str = "PEMIA_TEST_ADVANCED_PHOTOS_PLAN";
        if let Some(root) = std::env::var_os(CHILD) {
            let dir = PathBuf::from(root);
            let input = dir.join("inputs/selected");
            fs::create_dir_all(&input)?;
            let args = Args::try_parse_from(["pemia", "--images-only", input.to_str().unwrap()])?;
            validate_media_options(&args)?;
            let first = bind_processing_output(&args)?.output.unwrap();
            anyhow::ensure!(!first.starts_with(&input) && !first.try_exists()?);
            anyhow::ensure!(
                advanced_photos_output(&input, ProcessingFilter::ImagesOnly, true).is_err()
            );
            foundation::pipeline::verification::prepare_photos_working_copy_parent(&input, &first)?;
            fs::create_dir(&first)?;
            let second = advanced_photos_output(&input, ProcessingFilter::ImagesOnly, false)?;
            anyhow::ensure!(first != second && !second.try_exists()?);
            anyhow::ensure!(
                advanced_photos_output(&input, ProcessingFilter::ImagesOnly, true)? == first
            );
            anyhow::ensure!(
                advanced_photos_output(&input, ProcessingFilter::VideosOnly, true).is_err()
            );
            anyhow::ensure!(fs::read_dir(&input)?.next().is_none());
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let path = temp.path().canonicalize()?;
        let status = Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "tests::advanced_photos_plan_separates_media_and_resumes_only_a_saved_generation",
                "--nocapture",
            ])
            .env(CHILD, &path)
            .env("PEMIA_ADVANCED_PHOTOS", "1")
            .env("MFB_HOME_ROOT", path.join("private"))
            .env_remove("MFB_LOG_DIR")
            .status()?;
        anyhow::ensure!(status.success(), "synthetic advanced Photos plan failed");
        Ok(())
    }

    #[test]
    fn partial_delivery_presentation_requires_current_complete_delivery_evidence() {
        let stats = ProcessorStats {
            succeeded: 12,
            failed: 2,
            reported: [true; 4],
            unprocessed: Some(0),
            exit_code: 1,
            ..Default::default()
        };
        let receipt = serde_json::json!({"schema_version": 1, "succeeded": 12, "failed": 2,
            "skipped": 0, "ignored": 0, "unprocessed": 0, "encoded": 9,
            "photos_verified": 12, "source_directory": "/source", "output_directory": "/output",
            "primary_verification_complete": true, "primary_cleanup_complete": true,
            "original_delivery": {"photos_verified": 3, "source_cleanup_confirmed": 3},
            "photos_delivery_deferred": false, "finalization_error": null,
            "failed_sources_retained": null, "failed_sources_verified": null,
            "retention_unknown_reason": "inspection failed", "failed_source_verification_error": null});
        let classify = |value: &serde_json::Value| {
            fast_img_partial_delivery_presentation(
                &format!("MFB_FAST_IMG_RESULT={value}"),
                &stats,
                std::path::Path::new("/source"),
                std::path::Path::new("/output"),
                true,
            )
        };
        assert!(classify(&receipt));
        for (key, value) in [
            ("primary_cleanup_complete", false.into()),
            ("finalization_error", "system failure".into()),
            ("unprocessed", 1.into()),
            ("source_directory", "/other".into()),
            ("photos_verified", 11.into()),
        ] {
            let mut invalid = receipt.clone();
            invalid[key] = value;
            assert!(!classify(&invalid), "{key}");
        }
        let mut pending = receipt.clone();
        pending["original_delivery"]["source_cleanup_confirmed"] = 2.into();
        assert!(!classify(&pending));
        let mut encoded_only = receipt.clone();
        encoded_only
            .as_object_mut()
            .unwrap()
            .remove("original_delivery");
        assert!(!classify(&encoded_only));
        encoded_only["encoded"] = 12.into();
        assert!(classify(&encoded_only));
        let mut complete_proof = receipt.clone();
        complete_proof["failed_sources_retained"] = 2.into();
        complete_proof["failed_sources_verified"] = 2.into();
        complete_proof["retention_unknown_reason"] = serde_json::Value::Null;
        assert!(!classify(&complete_proof));
        complete_proof["source_retained"] = 2.into();
        complete_proof["failures_outside_retry_inventory"] = 1.into();
        assert!(classify(&complete_proof));
        let mut originals = complete_proof.clone();
        originals["encoded"] = 0.into();
        originals["primary_verification_complete"] = false.into();
        originals["original_verification_deferred"] = false.into();
        originals["verification_deferred"] = false.into();
        originals["original_delivery"] =
            serde_json::json!({"photos_verified":12,"source_cleanup_confirmed":12});
        assert!(classify(&originals));
        assert!(
            fast_img_partial_cleanup_verified(
                &format!("MFB_FAST_IMG_RESULT={originals}"),
                &stats,
                Path::new("/source"),
                Path::new("/output"),
                true,
            )
            .is_none()
        );
        for (key, value) in [
            ("failed_sources_verified", 1.into()),
            ("original_verification_deferred", true.into()),
            ("primary_cleanup_complete", false.into()),
            ("source_directory", "/wrong".into()),
        ] {
            let mut invalid = originals.clone();
            invalid[key] = value;
            assert!(!classify(&invalid), "{key}");
        }
        originals["original_delivery"]["source_cleanup_confirmed"] = 11.into();
        assert!(!classify(&originals));
        assert_eq!(
            fast_img_partial_cleanup_verified(
                &format!("MFB_FAST_IMG_RESULT={complete_proof}"),
                &stats,
                Path::new("/source"),
                Path::new("/output"),
                true,
            ),
            None
        );
        for bad_count in [3.into(), "unknown".into()] {
            complete_proof["failures_outside_retry_inventory"] = bad_count;
            assert!(!classify(&complete_proof));
        }
        let mut missing = receipt.clone();
        missing
            .as_object_mut()
            .unwrap()
            .remove("failed_sources_verified");
        assert!(!classify(&missing));
        let mut wrong_total = receipt.clone();
        wrong_total["encoded"] = 8.into();
        assert!(!classify(&wrong_total));
        let mut wrong_exit = stats.clone();
        wrong_exit.exit_code = 2;
        assert!(!fast_img_partial_delivery_presentation(
            &format!("MFB_FAST_IMG_RESULT={receipt}"),
            &wrong_exit,
            std::path::Path::new("/source"),
            std::path::Path::new("/output"),
            true
        ));
    }

    #[test]
    fn completed_file_errors_require_full_delivery_and_no_other_failure() {
        let mut stats = ProcessorStats {
            succeeded: 2,
            failed: 6,
            exit_code: 1,
            unprocessed: Some(0),
            reported: [true; 4],
            ..Default::default()
        };
        let mut summary = PipelineSummary {
            integrity_state: Some("CLEAN"),
            ..Default::default()
        };
        assert_eq!(
            fast_img_file_only_completion(true, Some(6), &stats, &summary)
                .unwrap()
                .failed(),
            6
        );
        assert!(fast_img_file_only_completion(false, Some(6), &stats, &summary).is_none());
        assert!(fast_img_file_only_completion(true, Some(5), &stats, &summary).is_none());
        for exit in [0, 2, 130] {
            stats.exit_code = exit;
            assert!(fast_img_file_only_completion(true, Some(6), &stats, &summary).is_none());
        }
        stats.exit_code = 1;
        stats.unprocessed = Some(1);
        assert!(fast_img_file_only_completion(true, Some(6), &stats, &summary).is_none());
        stats.unprocessed = Some(0);
        summary.integrity_issue_count = 1;
        assert!(fast_img_file_only_completion(true, Some(6), &stats, &summary).is_none());
        summary.integrity_issue_count = 0;
        summary.integrity_state = Some("WARNINGS");
        assert!(fast_img_file_only_completion(true, Some(6), &stats, &summary).is_none());
    }

    #[test]
    fn run_identity_is_distinct_per_attempt_and_binds_every_event() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let first = session.for_run().unwrap();
        let second = session.for_run().unwrap();
        assert!(!std::ptr::eq(
            first.tool_snapshots(),
            second.tool_snapshots()
        ));
        assert_ne!(first.run_id(), second.run_id());
        assert!(session.run_id().is_none());
        assert_eq!(first.clone().run_id(), first.run_id());
        let args = Args::try_parse_from(["mfb", "--mode", "images", "--dry-run"]).unwrap();
        for scoped in [&first, &second] {
            run_with_history(&args, Some(scoped), || {
                scoped.append_history_event(
                    "MFB_HISTORY_INPUT_PLAN",
                    serde_json::json!({"schema_version":1,"inputs":[]}),
                )
            })
            .unwrap();
        }
        for name in [
            "MFB_HISTORY_CONTEXT",
            "MFB_HISTORY_INPUT_PLAN",
            "MFB_HISTORY_FINISHED",
        ] {
            let events = history_payloads(&session, name);
            assert_eq!(events.len(), 2);
            assert_eq!(events[0]["run_id"], first.run_id().unwrap());
            assert_eq!(events[1]["run_id"], second.run_id().unwrap());
        }
        assert!(
            first
                .append_history_event(
                    "MFB_HISTORY_FINISHED",
                    serde_json::json!({"schema_version":1,"run_id":second.run_id()})
                )
                .is_err()
        );
        let unchanged = history_payloads(&session, "MFB_HISTORY_FINISHED");
        assert_eq!(unchanged.len(), 2);
    }

    #[test]
    fn output_cleanup_receipt_is_persisted_with_the_active_run_identity() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let run = session.for_run().unwrap();
        let output_path = temp.path().join("output");

        run.record_output_cleanup(OutputCleanupReceipt::verification_blocked(&output_path))
            .unwrap();

        let events = history_payloads(&session, "MFB_HISTORY_OUTPUT_CLEANUP");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["schema_version"], 1);
        assert_eq!(events[0]["run_id"], run.run_id().unwrap());
        assert_eq!(
            events[0]["output_path"],
            output_path.to_string_lossy().as_ref()
        );
        assert_eq!(events[0]["outcome"], "verification_blocked");
        assert!(events[0]["removed_files"].is_null());
        assert!(events[0]["already_absent_files"].is_null());
        assert!(events[0]["pruned_directories"].is_null());
        assert!(events[0]["error"].is_null());

        let mut boundary = OutputCleanupReceipt::not_requested(Path::new("/"));
        boundary.run_id = run.run_id().map(str::to_owned);
        let base_bytes = serde_json::to_string(&boundary).unwrap().len();
        let stdout_payload_budget = 64 * 1024 - "MFB_OUTPUT_CLEANUP=".len() - 1;
        boundary.output_path = PathBuf::from(format!(
            "/{}",
            "x".repeat(stdout_payload_budget - base_bytes)
        ));
        assert_eq!(
            serde_json::to_string(&boundary).unwrap().len(),
            stdout_payload_budget
        );
        let error = run.record_output_cleanup(boundary).unwrap_err();
        assert!(format!("{error:#}").contains("exceeds 64 KiB"));
        assert_eq!(
            history_payloads(&session, "MFB_HISTORY_OUTPUT_CLEANUP").len(),
            events.len()
        );
    }

    #[test]
    fn explicit_standard_modes_and_filter_flags_share_scan_scope() {
        for (mode, expected) in [
            ("auto", ProcessingFilter::Both),
            ("images", ProcessingFilter::ImagesOnly),
            ("videos", ProcessingFilter::VideosOnly),
        ] {
            let args = Args::try_parse_from(["mfb", "--mode", mode]).unwrap();
            assert_eq!(processing_filter(&args), expected);
        }
        for (flag, expected) in [
            ("--images-only", ProcessingFilter::ImagesOnly),
            ("--videos-only", ProcessingFilter::VideosOnly),
        ] {
            let args = apply_mode_overrides(
                Args::try_parse_from(["mfb", "--mode", "auto", flag]).unwrap(),
            );
            assert_eq!(processing_filter(&args), expected);
        }
        let args = Args::try_parse_from(["mfb", "--mode", "fast-img"]).unwrap();
        assert_eq!(processing_filter(&args), ProcessingFilter::Both);
    }

    #[test]
    fn single_directory_plans_refuse_overlapping_outputs_without_creating_them() {
        let temp = tempfile::tempdir().unwrap();
        let input = temp.path().join("input");
        fs::create_dir(&input).unwrap();
        let mut args = Args::try_parse_from(["mfb", "--mode", "images"]).unwrap();
        args.inputs = vec![input.clone()];
        for output in [
            input.clone(),
            input.join("nested"),
            temp.path().to_path_buf(),
        ] {
            args.output = Some(output);
            assert!(
                standard_input_plans(&args)
                    .unwrap_err()
                    .to_string()
                    .contains("output overlaps")
            );
        }
        #[cfg(unix)]
        {
            let link = temp.path().join("alias");
            std::os::unix::fs::symlink(&input, &link).unwrap();
            args.output = Some(link.join("output"));
            assert!(standard_input_plans(&args).is_err());
            args.output = Some(temp.path().join("absent/../alias/output"));
            assert!(
                standard_input_plans(&args)
                    .unwrap_err()
                    .to_string()
                    .contains("output traverses a missing directory")
            );
            assert!(!temp.path().join("absent").exists());
            args.output = Some(input.join("../safe"));
            assert!(standard_input_plans(&args).is_ok());
        }
        assert_eq!(fs::read_dir(&input).unwrap().count(), 0);
        args.output = Some(temp.path().join("safe"));
        assert!(standard_input_plans(&args).is_ok());
        assert!(!temp.path().join("safe").exists());
    }

    #[test]
    fn read_only_plan_rejects_invalid_single_file_output_before_submission() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let input = temp.path().join("synthetic.jpg");
        let image = b"\xff\xd8\xff\xe0synthetic";
        fs::write(&input, image)?;
        let file = temp.path().join("occupied");
        fs::write(&file, b"synthetic")?;
        let mut args = Args::try_parse_from(["mfb", "--plan-json", "--mode", "images"])?;
        args.inputs = vec![input.clone()];
        for output in [input.clone(), file.clone(), file.join("nested")] {
            args.output = Some(output);
            assert!(
                inspect_routing_plan(&args, || anyhow::bail!(
                    "synthetic scratch observation unavailable"
                ))
                .is_err()
            );
        }
        #[cfg(unix)]
        {
            let dangling = temp.path().join("dangling");
            std::os::unix::fs::symlink(temp.path().join("absent"), &dangling)?;
            args.output = Some(dangling.join("nested"));
            assert!(
                inspect_routing_plan(&args, || anyhow::bail!(
                    "synthetic scratch observation unavailable"
                ))
                .is_err()
            );
        }
        let prospective = temp.path().join("new/nested");
        for output in [temp.path().to_path_buf(), prospective.clone()] {
            args.output = Some(output.clone());
            let report = inspect_routing_plan(&args, || {
                anyhow::bail!("synthetic scratch observation unavailable")
            })?;
            assert_eq!(report.plans[0].entries[0].action, "submit_img");
            assert_eq!(
                standard_input_plans(&args)?[0].output.as_ref(),
                Some(&output)
            );
        }
        assert!(!prospective.exists());
        assert_eq!(fs::read(&input)?.as_slice(), image);
        Ok(())
    }

    #[test]
    fn xmp_merge_reaches_only_supported_archive_workers() -> Result<()> {
        for (mode, strategy, photos, supported) in [
            ("fast-img", "jxl", false, true),
            ("fast-img", "jxl", true, true),
            ("fast-img", "avif", false, false),
            ("fast-vid", "apple-vid", true, true),
            ("fast-vid", "apple-vid", false, false),
        ] {
            let mut args = Args::try_parse_from([
                "pemia",
                "--mode",
                mode,
                "--strategy",
                strategy,
                "--merge-xmp=false",
                "synthetic",
            ])?;
            args.shortest_path = photos;
            assert_eq!(
                validate_media_options(&args).is_ok(),
                supported,
                "{strategy} photos={photos}"
            );
            if supported {
                let mut forwarded = vec![];
                push_img_policy_args(&mut forwarded, &args)?;
                assert!(forwarded.iter().any(|arg| arg == "--merge-xmp=false"));
            }
        }
        Ok(())
    }

    #[test]
    fn mov_preference_reaches_regular_vid_only() -> Result<()> {
        for (mode, strategy, supported) in [
            ("fast-vid", "apple-vid", true),
            ("fast-vid", "distribution-vid", false),
            ("fast-img", "jxl", false),
        ] {
            let mut args = Args::try_parse_from([
                "pemia",
                "--mode",
                mode,
                "--strategy",
                strategy,
                "--prefer-mov=false",
                "--special-media=false",
                "synthetic",
            ])?;
            for photos in [false, true] {
                args.shortest_path = photos;
                assert_eq!(validate_media_options(&args).is_ok(), supported);
                if supported {
                    let mut forwarded = vec![];
                    push_img_policy_args(&mut forwarded, &args)?;
                    assert!(forwarded.iter().any(|arg| arg == "--prefer-mov=false"));
                    assert!(forwarded.iter().any(|arg| arg == "--special-media=false"));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn fast_vid_defaults_to_unified_archive_in_private_state() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        let input = tempfile::tempdir()?;
        let source = input.path().join("renamed.bin");
        fs::write(
            &source,
            b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xff\xff\xff,\0\0\0\0\x01\0\x01\0\0\x02\x02D\x01\0;",
        )?;
        for selection in [input.path(), source.as_path()] {
            let mut args = Args::try_parse_from([
                "mfb",
                "--mode",
                "fast-vid",
                "--shortest-path",
                "--no-resume",
            ])?;
            args.inputs.push(selection.to_path_buf());
            let plan = inspect_fast_img_retry_plan(&args)?;
            assert_eq!(plan["strategy"], "apple-vid");
            assert_eq!(plan["photos"], true);
            assert_eq!(plan["decision"], "fresh");
            let (command, output) = fast_img_launch_command(&args, Path::new("/repo"), selection)?;
            assert_eq!(plan["proposed_output"].as_str(), output.to_str());
            assert!(!output.starts_with(input.path()));
            assert_eq!(command.args.first().map(String::as_str), Some("fast-img"));
            assert!(
                command
                    .args
                    .windows(2)
                    .any(|p| p == ["--strategy", "apple-vid"])
            );
            assert!(command.args.iter().any(|arg| arg == "--shortest-path"));
            assert!(command.args.iter().any(|arg| arg == "--no-resume"));
            assert!(!command.args.iter().any(|arg| arg == "--delete-source"));
            args.delete_source = true;
            let (delete_command, _) =
                fast_img_launch_command(&args, Path::new("/repo"), selection)?;
            assert!(
                delete_command
                    .args
                    .iter()
                    .any(|arg| arg == "--delete-source")
            );
            args.delete_source = false;
            assert!(!output.exists());
            args.strategy = Some("avif".into());
            assert!(validate_media_options(&args).is_err());
            args.strategy = None;
            args.shortest_path = false;
            validate_media_options(&args)?;
            args.no_resume = false;
            args.retry = true;
            assert!(validate_media_options(&args).is_err());
            args.retry = false;
            let commands = plan_cli_invocations(&args, Path::new("/repo"), None)?;
            assert_eq!(
                commands[0].args,
                [
                    "fast-img",
                    "--strategy",
                    "apple-vid",
                    "--recursive",
                    "--",
                    selection.to_str().unwrap()
                ]
            );
            assert!(inspect_fast_img_retry_plan(&args).is_err());
        }
        assert!(source.is_file());
        Ok(())
    }

    #[test]
    fn fast_vid_counts_and_phase_use_the_media_type_while_auditing_the_shared_worker() -> Result<()>
    {
        let input = tempfile::tempdir()?;
        for (mode, strategy, photos, expected) in [
            ("fast-vid", "distribution-vid", false, ResultMedia::Vid),
            ("fast-vid", "apple-vid", true, ResultMedia::Vid),
            ("fast-img", "jxl", false, ResultMedia::Img),
        ] {
            let mut args = Args::try_parse_from(["pemia", "--mode", mode, "--strategy", strategy])?;
            args.inputs.push(input.path().to_owned());
            args.shortest_path = photos;
            let commands = plan_cli_invocations(&args, Path::new("/repo"), None)?;
            let command = commands.first().context("expected a worker")?;
            assert_eq!(command.pipeline_label(), "IMG");
            let media = ResultMedia::for_command(&args.mode, command).context("expected media")?;
            assert_eq!(media, expected);
            let mut summary = PipelineSummary::default();
            let stats = ProcessorStats {
                succeeded: 1,
                reported: [true; 4],
                unprocessed: Some(0),
                ..ProcessorStats::default()
            };
            media.record(&mut summary, &stats);
            summary.fast_img_session_source_bytes = Some(100);
            summary.fast_img_session_output_bytes = Some(65);
            summary.fast_img_session_converted = Some(1);
            let summary = dev::app::session::history_summary_payload(&summary);
            let result = batch_result_line(media.key(), &stats);
            let result: serde_json::Value =
                serde_json::from_str(result.strip_prefix("MFB_BATCH_RESULT=").unwrap())?;
            let (opposite, phase, size_scope) = if expected == ResultMedia::Vid {
                ("img", "Processing Videos (img)", "converted_this_run")
            } else {
                (
                    "vid",
                    "Processing Images (img)",
                    "fast_img_converted_this_run",
                )
            };
            assert_eq!(result["media"], expected.key());
            assert_eq!(command_phase_label(&command.program, Some(media)), phase);
            assert_eq!(summary[expected.key()]["succeeded"], 1);
            assert_eq!(summary[opposite]["active"], false);
            assert_eq!(summary["size"]["scope"], size_scope);
        }
        Ok(())
    }

    #[test]
    fn fast_vid_routes_mov_for_local_and_photos() -> Result<()> {
        let input = tempfile::tempdir()?;
        for photos in [false, true] {
            let mut args =
                Args::try_parse_from(["mfb", "--mode", "fast-vid", "--strategy", "hevc-mov"])?;
            args.inputs.push(input.path().to_path_buf());
            args.shortest_path = photos;
            validate_media_options(&args)?;
            let commands = plan_cli_invocations(&args, Path::new("/repo"), None)?;
            assert!(
                commands[0]
                    .args
                    .windows(2)
                    .any(|p| p == ["--strategy", "hevc-mov"])
            );
            assert_eq!(
                commands[0].args.iter().any(|p| p == "--shortest-path"),
                photos
            );
        }
        Ok(())
    }

    #[test]
    fn fast_img_conflict_preview_does_not_create_state_or_guess_media_counts() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let state = root.join("state");
        let _state = foundation::common_utils::EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            state
                .to_str()
                .context("synthetic state path is not UTF-8")?,
        );
        let input = root.join("source");
        fs::create_dir(&input)?;
        let mut args = Args::try_parse_from(["mfb", "--mode", "fast-img", "--plan-json"])?;
        args.inputs = vec![input.clone()];
        let report = inspect_fast_img_retry_plan(&args)?;
        assert_eq!(report["kind"], "fast_img_retry_plan");
        assert_eq!(report["decision"], "automatic");
        assert_eq!(
            report["proposed_output"].as_str(),
            root.join("source_optimized").to_str()
        );
        assert!(report.get("saved_photos_originals").is_none());
        let selected = root.join("unrelated-saved-output");
        args.inspect_saved_photos = Some(selected);
        assert!(inspect_fast_img_retry_plan(&args).is_err());
        args.inspect_saved_photos = None;
        assert!(report["previous"].is_null());
        assert!(report["currently_verified_completed"].is_null());
        assert!(report["currently_verified_reusable"].is_null());
        assert_eq!(report["storage"]["output_path"], report["proposed_output"]);
        let storage = &report["storage"]["observation"];
        #[cfg(unix)]
        {
            assert_eq!(storage["status"], "observed");
            assert_eq!(storage["directory"].as_str(), root.to_str());
            assert!(storage["available_bytes"].as_u64().is_some());
            assert!(storage["diagnostic"].is_null());
        }
        #[cfg(not(unix))]
        assert_eq!(storage["status"], "unknown");
        assert!(!state.exists());
        assert!(!root.join("source_optimized").exists());

        let manual = root.join("source_optimized");
        fs::write(&manual, b"user-owned synthetic collision")?;
        let second = root.join("source_optimized_2");
        fs::create_dir(&second)?;
        fs::create_dir(root.join("source_optimized_99"))?;
        args.no_resume = true;
        let report = inspect_fast_img_retry_plan(&args)?;
        assert_eq!(report["decision"], "fresh");
        assert_eq!(
            report["proposed_output"].as_str(),
            root.join("source_optimized_3").to_str()
        );
        assert_eq!(report["fresh_output"], report["proposed_output"]);
        assert_eq!(
            report["occupied_outputs"],
            serde_json::json!([
                {"path": manual, "ownership": "filesystem_only"},
                {"path": second, "ownership": "filesystem_only"},
            ])
        );
        assert_eq!(
            report["unknown"],
            serde_json::json!(["current_media_verification"])
        );
        assert!(report["potential_duplicate_photos"].is_null());
        assert_eq!(fs::read(&manual)?, b"user-owned synthetic collision");
        assert!(!state.exists());
        args.output = Some(manual);
        assert!(inspect_fast_img_retry_plan(&args).is_err());
        args.inputs.push(input);
        assert!(inspect_fast_img_retry_plan(&args).is_err());
        Ok(())
    }

    #[test]
    fn fast_img_photos_preview_and_worker_bind_private_fresh_and_exact_legacy_output() -> Result<()>
    {
        if isolated_state_test() {
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let state = root.join("state");
        let _state = foundation::common_utils::EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            state
                .to_str()
                .context("synthetic state path is not UTF-8")?,
        );
        let input_parent = root.join("inputs");
        let source = input_parent.join("source");
        fs::create_dir_all(&source)?;
        let adjacent = input_parent.join("source_optimized");
        fs::create_dir(&adjacent)?;
        let occupant = adjacent.join("keep.txt");
        fs::write(&occupant, b"user-owned adjacent data")?;

        let mut args = Args::try_parse_from(["mfb", "--mode", "fast-img", "--shortest-path"])?;
        args.inputs = vec![source.clone()];
        let report = inspect_fast_img_retry_plan(&args)?;
        let fresh = PathBuf::from(
            report["fresh_output"]
                .as_str()
                .context("missing fresh output")?,
        );
        assert!(fresh.starts_with(&state) && fresh != state);
        assert_eq!(report["proposed_output"], report["fresh_output"]);
        assert_eq!(report["occupied_outputs"], serde_json::json!([]));
        assert_eq!(
            report["unknown"],
            serde_json::json!(["current_media_verification", "photos_duplicate_count"])
        );

        let assert_worker_output = |args: &Args, expected: &Path| -> Result<()> {
            let (command, output) = fast_img_launch_command(args, Path::new("/repo"), &source)?;
            assert_eq!(output, expected);
            assert!(command.args.iter().any(|arg| arg == "--shortest-path"));
            let output_arg = expected.to_str().context("test output path is not UTF-8")?;
            assert!(
                command
                    .args
                    .windows(2)
                    .any(|pair| pair == ["--output", output_arg])
            );
            Ok(())
        };
        assert_worker_output(&args, &fresh)?;
        assert_eq!(output_resource_check_dir(&fresh)?, root);
        assert_eq!(report["storage"]["output_path"], report["proposed_output"]);
        #[cfg(unix)]
        assert_eq!(
            report["storage"]["observation"]["directory"].as_str(),
            root.to_str()
        );
        assert!(
            !state.exists(),
            "preview and launch assembly must be read-only"
        );

        let marker = foundation::pipeline::verification::WorkingCopyMarker::new(
            source.clone(),
            adjacent.clone(),
            0,
        );
        foundation::pipeline::verification::write_marker_atomic(&marker)?;
        args.retry = true;
        let resumed = inspect_fast_img_retry_plan(&args)?;
        assert_eq!(resumed["proposed_output"].as_str(), adjacent.to_str());
        assert_eq!(
            resumed["previous"]["output_path"].as_str(),
            adjacent.to_str()
        );
        assert_eq!(resumed["fresh_output"].as_str(), fresh.to_str());
        assert_eq!(
            resumed["storage"]["output_path"],
            resumed["proposed_output"]
        );
        #[cfg(unix)]
        assert_eq!(
            resumed["storage"]["observation"]["directory"].as_str(),
            adjacent.to_str()
        );
        assert_worker_output(&args, &adjacent)?;
        validate_launcher_photos_working_copy_location(&args)?;
        assert_eq!(output_resource_check_dir(&adjacent)?, adjacent);

        args.retry = false;
        args.no_resume = true;
        assert_eq!(
            inspect_fast_img_retry_plan(&args)?["proposed_output"].as_str(),
            fresh.to_str()
        );
        assert_worker_output(&args, &fresh)?;
        args.output = Some(adjacent);
        assert!(inspect_fast_img_retry_plan(&args).is_err());
        assert!(fast_img_launch_command(&args, Path::new("/repo"), &source).is_err());
        assert_eq!(fs::read(occupant)?, b"user-owned adjacent data");
        assert!(!fresh.exists());
        Ok(())
    }

    #[test]
    fn fast_img_photos_preview_keeps_saved_output_when_private_storage_is_unavailable() -> Result<()>
    {
        if isolated_state_test() {
            return Ok(());
        }
        use foundation::pipeline::verification::{
            FastImgEncodingParameters, FastImgProcessingContract, FastImgStageName,
            SkippedSourceEntry, WorkingCopyMarker,
        };
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let state = root.join("state");
        let _state = foundation::common_utils::EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            state
                .to_str()
                .context("synthetic state path is not UTF-8")?,
        );
        let source = root.join("inputs/source");
        fs::create_dir_all(&source)?;
        let fresh =
            foundation::pipeline::verification::resolve_fresh_working_copy_dir_for_delivery(
                &source, true,
            )?;
        let private_parent = fresh.parent().context("synthetic private storage")?;
        fs::create_dir_all(&state)?;
        fs::write(private_parent, b"synthetic non-directory")?;
        let mut args = Args::try_parse_from(["mfb", "--mode", "fast-img", "--shortest-path"])?;
        args.inputs = vec![source.clone()];
        assert!(inspect_fast_img_retry_plan(&args).is_err());

        let output = source.with_file_name("source_optimized");
        let mut marker = WorkingCopyMarker::new(source, output.clone(), 1);
        marker.stage = FastImgStageName::CleanupComplete;
        marker.processing_contract = Some(FastImgProcessingContract {
            keep_xmp_pairs: false,
            special_media: false,
            schema: 1,
            size_tolerance_bytes: None,
            tool_policy: ToolPolicy::Single,
            fallback_policy: FallbackPolicy::Strict,
            encoding: FastImgEncodingParameters::Jxl {
                pixel_effort_ceiling: None,
                lossless_repair: false,
                jpeg_effort: 11,
                jpeg_effort_search: foundation::runtime_config::JpegEffortSearch::Full,
                archive: false,
                allow_expert_options: false,
            },
        });
        marker.failed_sources.insert(
            "missing.jpg".into(),
            SkippedSourceEntry {
                src: "a".repeat(64),
                reason: "synthetic retained failure".into(),
            },
        );
        foundation::pipeline::verification::write_marker_atomic(&marker)?;
        for retry in [false, true] {
            args.retry = retry;
            let report = inspect_fast_img_retry_plan(&args)?;
            assert_eq!(report["schema_version"], 2);
            assert_eq!(report["proposed_output"].as_str(), output.to_str());
            assert_eq!(report["previous"]["output_path"].as_str(), output.to_str());
            assert!(report["fresh_output"].is_null());
            assert_eq!(
                report["fresh_unavailable_reason"],
                "private_working_copy_unavailable"
            );
            assert!(report["failed_only"].is_null());
        }
        args.retry = false;
        args.no_resume = true;
        assert!(inspect_fast_img_retry_plan(&args).is_err());
        args.no_resume = false;
        args.retry_failed = true;
        args.retry_failed_parent = Some(output.clone());
        assert!(inspect_fast_img_retry_plan(&args).is_err());
        assert_eq!(fs::read(private_parent)?, b"synthetic non-directory");
        assert_eq!(
            foundation::pipeline::verification::read_marker(&output)?,
            marker
        );
        Ok(())
    }

    #[test]
    fn fast_img_photos_startup_rejects_overlapping_bootstrap_state_before_creating_it() -> Result<()>
    {
        if isolated_state_test() {
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let source = root.join("source");
        let bootstrap = root.join("bootstrap");
        let state = source.join("private-state");
        fs::create_dir(&source)?;
        fs::create_dir(&bootstrap)?;
        fs::write(
            bootstrap.join("local_env.json"),
            serde_json::to_vec(&serde_json::json!({"MFB_HOME_ROOT": state}))?,
        )?;
        let _bootstrap = foundation::common_utils::EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            bootstrap
                .to_str()
                .context("synthetic bootstrap path is not UTF-8")?,
        );
        let mut args = Args::try_parse_from(["mfb", "--mode", "fast-img", "--shortest-path"])?;
        args.inputs = vec![source.clone()];
        let error = initialize_launcher_runtime(&args).unwrap_err();
        assert!(format!("{error:#}").contains("overlaps the source or its parent"));
        for (dry_run, retry, retry_failed) in [
            (true, false, false),
            (false, true, false),
            (false, false, true),
        ] {
            args.dry_run = dry_run;
            args.retry = retry;
            args.retry_failed = retry_failed;
            let error = validate_launcher_photos_working_copy_location(&args).unwrap_err();
            assert!(format!("{error:#}").contains("overlaps the source or its parent"));
        }
        assert_eq!(fs::read_dir(&source)?.count(), 0);
        assert!(!state.exists());
        assert!(!bootstrap.join("tmp").exists());
        Ok(())
    }

    #[test]
    fn fast_img_conflict_preview_observes_different_strategy_reservations() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let state = root.join("state");
        let _state = foundation::common_utils::EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            state
                .to_str()
                .context("synthetic state path is not UTF-8")?,
        );
        let input = root.join("source");
        let first = root.join("source_optimized");
        let second = root.join("source_optimized_2");
        fs::create_dir(&input)?;
        fs::create_dir(&first)?;
        for output in [&first, &second] {
            let mut marker = foundation::pipeline::verification::WorkingCopyMarker::new(
                input.clone(),
                output.clone(),
                1,
            );
            marker.strategy = "avif".into();
            foundation::pipeline::verification::write_marker_atomic(&marker)?;
        }
        let args = Args::try_parse_from([
            "mfb",
            "--mode",
            "fast-img",
            "--plan-json",
            input.to_str().unwrap(),
        ])?;
        let report = inspect_fast_img_retry_plan(&args)?;
        assert!(report["previous"].is_null());
        assert_eq!(
            report["proposed_output"].as_str(),
            root.join("source_optimized_3").to_str()
        );
        assert_eq!(
            report["occupied_outputs"],
            serde_json::json!([
                {"path": first, "ownership": "saved_task"},
                {"path": second, "ownership": "saved_task"},
            ])
        );
        assert!(!second.exists());
        Ok(())
    }

    #[test]
    fn fast_img_conflict_preview_requires_explicit_legacy_state_migration() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let state = root.join("state");
        let _state = foundation::common_utils::EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            state
                .to_str()
                .context("synthetic state path is not UTF-8")?,
        );
        let input = root.join("inputs/source");
        let output = input.with_file_name("source_optimized");
        fs::create_dir_all(&input)?;
        fs::create_dir(&output)?;
        let marker = foundation::pipeline::verification::WorkingCopyMarker::new(
            input.clone(),
            output.clone(),
            1,
        );
        let legacy = output.join(".mfb_wc");
        let raw = serde_json::to_vec(&marker)?;
        fs::write(&legacy, &raw)?;
        let input_arg = input.to_str().unwrap();
        let plan = Args::try_parse_from(["mfb", "--mode", "fast-img", "--plan-json", input_arg])?;
        let report = inspect_fast_img_retry_plan(&plan)?;
        assert_eq!(report["kind"], "fast_img_retry_plan_migration_required");
        assert!(report.get("proposed_output").is_none());
        assert_eq!(fs::read(&legacy)?, raw);
        assert!(!state.exists());

        let migration = Args::try_parse_from([
            "mfb",
            "--mode",
            "fast-img",
            "--migrate-fast-img-state",
            input_arg,
        ])?;
        let migrated = migrate_fast_img_state(&migration)?;
        assert_eq!(migrated["kind"], "fast_img_state_migration");
        assert_eq!(migrated["migrated"], 1);
        assert_eq!(migrated["retired"], 1);
        assert!(!legacy.exists());
        assert!(fs::read_dir(&input)?.next().is_none());
        assert!(fs::read_dir(&output)?.next().is_none());
        let report = inspect_fast_img_retry_plan(&plan)?;
        assert_eq!(report["kind"], "fast_img_retry_plan");
        assert_eq!(report["previous"]["output_path"].as_str(), output.to_str());
        assert_eq!(report["previous"]["delivery_conflict"], true);
        assert_eq!(report["proposed_output"], report["fresh_output"]);
        assert_ne!(report["proposed_output"].as_str(), output.to_str());
        assert_eq!(foundation::fast_img_store::read_marker(&output)?, marker);
        Ok(())
    }

    #[test]
    fn fast_img_legacy_migration_rejects_source_overlapping_state_before_writes() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let input = root.join("source");
        let output = input.with_file_name("source_optimized");
        let state = input.join("private-state");
        let bootstrap = root.join("bootstrap");
        fs::create_dir(&input)?;
        fs::create_dir(&output)?;
        fs::create_dir(&bootstrap)?;
        let config = bootstrap.join("local_env.json");
        fs::write(
            &config,
            serde_json::to_vec(&serde_json::json!({"MFB_HOME_ROOT": state}))?,
        )?;
        let _bootstrap = foundation::common_utils::EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            bootstrap
                .to_str()
                .context("synthetic bootstrap path is not UTF-8")?,
        );
        // An invalid inherited lease would fail differently if migration reached lease acquisition.
        let _lease = foundation::common_utils::EnvGuard::set(
            "MFB_PRODUCTION_TASK_LEASE_FD",
            "fixture-invalid",
        );
        let marker = foundation::pipeline::verification::WorkingCopyMarker::new(
            input.clone(),
            output.clone(),
            1,
        );
        let legacy = output.join(".mfb_wc");
        let raw = serde_json::to_vec(&marker)?;
        fs::write(&legacy, &raw)?;
        let input_arg = input
            .to_str()
            .context("synthetic input path is not UTF-8")?;
        load_local_env()?;
        let plan = Args::try_parse_from([
            "mfb",
            "--mode",
            "fast-img",
            "--plan-json",
            "--shortest-path",
            input_arg,
        ])?;
        let error = inspect_fast_img_retry_plan(&plan).unwrap_err();
        assert!(format!("{error:#}").contains("overlaps the source or its parent"));
        let migration = Args::try_parse_from([
            "mfb",
            "--mode",
            "fast-img",
            "--migrate-fast-img-state",
            input_arg,
        ])?;
        let error = migrate_fast_img_state(&migration).unwrap_err();
        assert!(format!("{error:#}").contains("overlaps the source or its parent"));
        assert!(!state.exists());
        assert_eq!(fs::read_dir(&input)?.count(), 0);
        assert_eq!(fs::read_dir(&bootstrap)?.count(), 1);
        assert_eq!(fs::read(&legacy)?, raw);
        Ok(())
    }

    #[test]
    fn fast_img_conflict_preview_binds_saved_parent_and_preserves_stable_child_conflict()
    -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        use foundation::pipeline::verification::{
            FastImgEncodingParameters, FastImgProcessingContract, FastImgStageName,
            SkippedSourceEntry, WorkingCopyMarker,
        };
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let state = root.join("state");
        let _state = foundation::common_utils::EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            state
                .to_str()
                .context("synthetic state path is not UTF-8")?,
        );
        let input = root.join("source");
        let output = root.join("source_optimized");
        fs::create_dir(&input)?;
        let mut marker = WorkingCopyMarker::new(input.clone(), output.clone(), 1);
        marker.stage = FastImgStageName::CleanupComplete;
        marker.processing_contract = Some(FastImgProcessingContract {
            keep_xmp_pairs: false,
            special_media: false,
            schema: 1,
            size_tolerance_bytes: None,
            tool_policy: ToolPolicy::Single,
            fallback_policy: FallbackPolicy::Strict,
            encoding: FastImgEncodingParameters::Jxl {
                pixel_effort_ceiling: None,
                lossless_repair: false,
                jpeg_effort: 11,
                jpeg_effort_search: foundation::runtime_config::JpegEffortSearch::Full,
                archive: false,
                allow_expert_options: false,
            },
        });
        marker.failed_sources.insert(
            "missing.jpg".into(),
            SkippedSourceEntry {
                src: "a".repeat(64),
                reason: "synthetic historical failure".into(),
            },
        );
        foundation::pipeline::verification::write_marker_atomic(&marker)?;
        let parent = foundation::fast_img_store::inspect_failed_retry_parent(&output)?;
        let child = parent.child_working_copy();
        let mut args = Args::try_parse_from(["mfb", "--mode", "fast-img", "--plan-json"])?;
        args.inputs = vec![input.clone()];
        let report = inspect_fast_img_retry_plan(&args)?;
        assert_eq!(report["previous"]["output_path"].as_str(), output.to_str());
        assert_eq!(report["previous"]["recorded_failed_count"], 1);
        assert_eq!(report["failed_only"]["state"], "available");
        assert!(report.get("failed_inputs").is_none());
        args.retry_failed_parent = Some(output.clone());
        args.retry_failed = true;
        args.inspect_failed_inputs = true;
        assert_eq!(
            inspect_fast_img_retry_plan(&args)?["failed_inputs"],
            serde_json::json!({"selected":1,"blocked":1})
        );
        fs::write(input.join("missing.jpg"), b"synthetic source now available")?;
        assert_eq!(
            inspect_fast_img_retry_plan(&args)?["failed_inputs"],
            serde_json::json!({"selected":1,"blocked":0})
        );
        fs::remove_file(input.join("missing.jpg"))?;
        args.inspect_failed_inputs = false;
        assert!(!child.exists());
        fs::write(child, b"preserve this unmanaged child path")?;
        fs::remove_dir(&input)?;
        args.retry_failed = true;
        args.retry_failed_parent = Some(output.clone());
        let report = inspect_fast_img_retry_plan(&args)?;
        assert_eq!(report["decision"], "failed_only");
        assert_eq!(report["proposed_output"].as_str(), child.to_str());
        assert_eq!(report["failed_only"]["state"], "conflict");
        assert_eq!(fs::read(child)?, b"preserve this unmanaged child path");
        assert_eq!(foundation::fast_img_store::read_marker(&output)?, marker);
        Ok(())
    }

    #[test]
    fn retained_delivery_failed_retry_preview_binds_parent_and_forwards_selection() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        use foundation::pipeline::verification::{
            FastImgEncodingParameters, FastImgProcessingContract, FastImgStageName,
            SkippedSourceEntry, WorkingCopyMarker,
        };
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let _state = foundation::common_utils::EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            root.join("state").to_str().unwrap(),
        );
        let source = root.join("source");
        let output = root.join("source_optimized");
        fs::create_dir(&source)?;
        let failed = source.join("failed.jpg");
        fs::write(&failed, b"synthetic failed source")?;
        let mut marker = WorkingCopyMarker::new(source.clone(), output.clone(), 1);
        marker.stage = FastImgStageName::TranscodeComplete;
        foundation::fast_img_store::FailedRetryDeliveryIntent::Local
            .bind_new_marker(&mut marker)?;
        marker.delete_source = Some(false);
        marker.retained_delivery_complete = true;
        marker.processing_contract = Some(FastImgProcessingContract {
            keep_xmp_pairs: false,
            special_media: false,
            schema: 1,
            size_tolerance_bytes: None,
            tool_policy: ToolPolicy::Single,
            fallback_policy: FallbackPolicy::Strict,
            encoding: FastImgEncodingParameters::Jxl {
                pixel_effort_ceiling: None,
                lossless_repair: false,
                jpeg_effort: 11,
                jpeg_effort_search: foundation::runtime_config::JpegEffortSearch::Full,
                archive: false,
                allow_expert_options: false,
            },
        });
        marker.failed_sources.insert(
            "failed.jpg".into(),
            SkippedSourceEntry {
                src: blake3::hash(b"synthetic failed source")
                    .to_hex()
                    .to_string(),
                reason: "synthetic failure".into(),
            },
        );
        foundation::pipeline::verification::write_marker_atomic(&marker)?;
        let mut args = Args::try_parse_from(["mfb", "--mode", "fast-img", "--plan-json"])?;
        args.inputs = vec![source.clone()];
        let preview = inspect_fast_img_retry_plan(&args)?;
        assert_eq!(preview["failed_only"]["state"], "available");
        args.retry_failed = true;
        args.retry_failed_parent = Some(output.clone());
        let retry = inspect_fast_img_retry_plan(&args)?;
        assert_eq!(retry["decision"], "failed_only");
        let (command, _) = fast_img_launch_command(&args, Path::new("/repo"), &source)?;
        assert!(command.args.contains(&"--retry-failed".to_owned()));
        assert!(!command.args.contains(&"--delete-source".to_owned()));
        assert_eq!(fs::read(failed)?, b"synthetic failed source");
        assert_eq!(foundation::fast_img_store::read_marker(&output)?, marker);
        Ok(())
    }

    #[test]
    fn fast_img_conflict_preview_protects_ordinary_photos_delivery() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        use foundation::common_utils::EnvGuard;
        use foundation::pipeline::verification::{
            FastImgStageName, WorkingCopyMarker, write_marker_atomic,
        };

        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let state = root.join("state");
        let _state = EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            state.to_str().unwrap(),
        );
        let source = root.join("sample");
        let output = root.join("sample_optimized");
        fs::create_dir(&source)?;
        fs::create_dir(&output)?;
        let file = source.join("synthetic.jpg");
        fs::write(&file, b"retained synthetic source")?;
        let library = root.join("Saved.photoslibrary");
        let other = root.join("Other.photoslibrary");
        for path in [&library, &other] {
            fs::create_dir_all(path.join("database"))?;
            fs::write(
                path.join("database/Photos.sqlite"),
                b"synthetic path identity",
            )?;
        }
        let _library = EnvGuard::set("MFB_PHOTOS_LIBRARY_PATH", library.to_str().unwrap());
        let mut args = Args::try_parse_from([
            "pemia",
            "--mode",
            "fast-img",
            "--plan-json",
            "--shortest-path",
            "--photos-album-name",
            "Archive A",
        ])?;
        args.inputs = vec![source.clone()];
        let mut marker = WorkingCopyMarker::new(source, output.clone(), 1);
        marker.stage = FastImgStageName::Importing;
        marker.photos_import_naming_policy = Some(r#"[null,"Archive A",true]"#.into());
        marker.photos_library_path = Some(library);
        write_marker_atomic(&marker)?;

        let same = inspect_fast_img_retry_plan(&args)?;
        assert!(same["potential_duplicate_photos"].is_null());
        assert!(same.get("saved_photos_originals").is_none());
        assert_eq!(same["previous"]["delivery_conflict"], false);
        assert_eq!(same["proposed_output"].as_str(), output.to_str());
        let conflict = |args: &Args, cause: &str| -> Result<()> {
            let auto = inspect_fast_img_retry_plan(args)?;
            assert!(auto["previous"]["failed_retry_parent_output"].is_null());
            assert_eq!(auto["previous"]["delivery_conflict"], true);
            assert_eq!(auto["proposed_output"], auto["fresh_output"]);
            let fresh = PathBuf::from(auto["fresh_output"].as_str().unwrap());
            assert_ne!(fresh, output);
            assert!(!fresh.exists());
            let mut selection = args.clone();
            selection.resume = true;
            selection.output = Some(output.clone());
            assert!(
                format!("{:#}", inspect_fast_img_retry_plan(&selection).unwrap_err())
                    .contains(cause)
            );
            selection.resume = false;
            selection.no_resume = true;
            selection.output = Some(fresh.clone());
            assert_eq!(
                inspect_fast_img_retry_plan(&selection)?["proposed_output"].as_str(),
                fresh.to_str()
            );
            assert!(!fresh.exists());
            assert_eq!(foundation::fast_img_store::read_marker(&output)?, marker);
            assert_eq!(fs::read(&file)?, b"retained synthetic source");
            Ok(())
        };
        let mut local = args.clone();
        local.shortest_path = false;
        conflict(&local, "cannot be continued as local delivery")?;
        {
            let _other = EnvGuard::set("MFB_PHOTOS_LIBRARY_PATH", other.to_str().unwrap());
            conflict(&args, "library binding mismatch")?;
        }
        let mut changed_album = Args::try_parse_from([
            "pemia",
            "--mode",
            "fast-img",
            "--plan-json",
            "--shortest-path",
            "--photos-album-name",
            "Archive B",
        ])?;
        changed_album.inputs = args.inputs;
        conflict(&changed_album, "naming policy changed")?;
        Ok(())
    }

    #[test]
    fn fast_img_conflict_preview_checks_exact_failed_retry_delivery() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        use foundation::common_utils::EnvGuard;
        use foundation::fast_img_store::{
            FailedRetryDeliveryIntent, capture_failed_retry_admissions,
            create_or_resume_failed_retry, inspect_failed_retry_parent_for_delivery,
        };
        use foundation::pipeline::verification::{
            FastImgEncodingParameters, FastImgProcessingContract, FastImgStageName,
            SkippedSourceEntry, WorkingCopyMarker,
        };

        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let state = root.join("state");
        let _state = EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            state.to_str().unwrap(),
        );
        let fake_library = |name: &str| -> Result<PathBuf> {
            let library = root.join(name).with_extension("photoslibrary");
            fs::create_dir_all(library.join("database"))?;
            fs::write(
                library.join("database/Photos.sqlite"),
                b"synthetic path fixture",
            )?;
            Ok(library)
        };
        let library = fake_library("first")?;
        let other_library = fake_library("second")?;
        let _library = EnvGuard::set("MFB_PHOTOS_LIBRARY_PATH", library.to_str().unwrap());
        let config = root.join("config.json");
        let other_config = root.join("other.json");
        fs::write(
            &config,
            r#"{"config_version":1,"photos":{"import_root":"Test Root","album_name":"Config Album","preserve_folder_structure":true}}"#,
        )?;
        fs::write(
            &other_config,
            r#"{"config_version":1,"photos":{"import_root":"Other Root","album_name":"Config Album","preserve_folder_structure":true}}"#,
        )?;

        let request = |album: &str| -> Result<Args> {
            let mut args = Args::try_parse_from([
                "mfb",
                "--mode",
                "fast-img",
                "--plan-json",
                "--shortest-path",
                "--photos-album-name",
                album,
                "--preserve-folder-structure=false",
            ])?;
            args.img_config = Some(config.clone());
            Ok(args)
        };
        let delivery = FailedRetryDeliveryIntent::Photos {
            library_path: Some(library.clone()),
            naming_policy: r#"["Test Root","CLI Album",false]"#.into(),
        };
        let checkpoint = |name: &str, parent_started: &str| -> Result<_> {
            let source = root.join("inputs").join(name);
            fs::create_dir_all(&source)?;
            let file = source.join("sample.jpg");
            fs::write(&file, b"retained synthetic source")?;
            let output = source.with_file_name(format!("{name}_optimized"));
            let mut marker = WorkingCopyMarker::new(source.clone(), output.clone(), 1);
            marker.started_at = parent_started.into();
            marker.stage = FastImgStageName::CleanupComplete;
            marker.processing_contract = Some(FastImgProcessingContract {
                keep_xmp_pairs: false,
                special_media: false,
                schema: 1,
                size_tolerance_bytes: None,
                tool_policy: ToolPolicy::Single,
                fallback_policy: FallbackPolicy::Strict,
                encoding: FastImgEncodingParameters::Jxl {
                    pixel_effort_ceiling: None,
                    lossless_repair: false,
                    jpeg_effort: 11,
                    jpeg_effort_search: foundation::runtime_config::JpegEffortSearch::Full,
                    archive: false,
                    allow_expert_options: false,
                },
            });
            marker.failed_sources.insert(
                "sample.jpg".into(),
                SkippedSourceEntry {
                    src: foundation::common_utils::calculate_blake3_hash(&file)?,
                    reason: "synthetic failure".into(),
                },
            );
            foundation::pipeline::verification::write_marker_atomic(&marker)?;
            let parent = inspect_failed_retry_parent_for_delivery(&output, true)?;
            let admissions = capture_failed_retry_admissions(&parent)?;
            let child = create_or_resume_failed_retry(&parent, &admissions, &delivery, None)?;
            Ok((source, output, child.working_copy))
        };

        let legacy_source = root.join("legacy-source");
        fs::create_dir_all(&legacy_source)?;
        let legacy_output = root.join("legacy-output");
        let mut legacy = WorkingCopyMarker::new(legacy_source.clone(), legacy_output, 0);
        legacy.stage = FastImgStageName::Gate3Passed;
        legacy.photos_library_path = Some(library.clone());
        foundation::pipeline::verification::write_marker_atomic(&legacy)?;
        let mut legacy_args = request("CLI Album")?;
        legacy_args.inputs = vec![legacy_source];
        assert_eq!(
            inspect_fast_img_retry_plan(&legacy_args)?["previous"]["legacy_cleanup_authorization_available"],
            true
        );
        {
            let _other = EnvGuard::set("MFB_PHOTOS_LIBRARY_PATH", other_library.to_str().unwrap());
            assert_eq!(
                inspect_fast_img_retry_plan(&legacy_args)?["previous"]["legacy_cleanup_authorization_available"],
                false
            );
        }
        legacy_args.shortest_path = false;
        assert_eq!(
            inspect_fast_img_retry_plan(&legacy_args)?["previous"]["legacy_cleanup_authorization_available"],
            false
        );

        let source = root.join("before-first-import");
        fs::create_dir(&source)?;
        let output = foundation::verification::photos_working_copy_base(&source)?;
        foundation::verification::prepare_photos_working_copy_parent(&source, &output)?;
        let mut before_import = WorkingCopyMarker::new(source.clone(), output.clone(), 1);
        before_import.stage = FastImgStageName::Gate1Failed;
        before_import.encoded_count = 1;
        before_import.blake3_log.insert(
            "sample.png".into(),
            foundation::verification::Blake3Entry {
                out_rel: Some("sample.JXL".into()),
                src: blake3::hash(b"synthetic source").to_hex().to_string(),
                out: blake3::hash(b"synthetic output").to_hex().to_string(),
                library_asset: None,
            },
        );
        foundation::verification::write_marker_atomic(&before_import)?;
        let mut before_args = request("CLI Album")?;
        before_args.inputs = vec![source];
        before_args.delete_source = true;
        let plan = inspect_fast_img_retry_plan(&before_args)?;
        assert_eq!(plan["proposed_output"].as_str(), output.to_str());
        assert_eq!(
            plan["previous"]["legacy_cleanup_authorization_available"],
            true
        );
        assert_eq!(plan["previous"]["legacy_preimport_encoded_count"], 1);
        assert_eq!(
            foundation::fast_img_store::read_marker(&output)?,
            before_import
        );
        assert!(
            !plan["fresh_output"]
                .as_str()
                .map(Path::new)
                .unwrap()
                .exists()
        );

        let (source, parent, child) = checkpoint("optional", "2099-01-01T00:00:00Z")?;
        let mut args = request("CLI Album")?;
        args.inputs = vec![source];
        let report = inspect_fast_img_retry_plan(&args)?;
        assert_eq!(report["previous"]["output_path"].as_str(), parent.to_str());
        assert_eq!(report["failed_only"]["state"], "existing");
        assert_eq!(
            report["failed_only"]["output_path"].as_str(),
            child.to_str()
        );
        let mut changed_config = args.clone();
        let mut inspect = args.clone();
        inspect.retry_failed = true;
        inspect.retry_failed_parent = Some(parent.clone());
        inspect.inspect_failed_inputs = true;
        let file = inspect.inputs[0].join("sample.jpg");
        for (observation, blocked) in [("original", 0), ("missing", 1), ("replaced", 1)] {
            match observation {
                "missing" => fs::remove_file(&file)?,
                "replaced" => fs::write(&file, b"replacement synthetic bytes")?,
                _ => {}
            }
            assert_eq!(
                inspect_fast_img_retry_plan(&inspect)?["failed_inputs"],
                serde_json::json!({"selected": 1, "blocked": blocked, "absent_with_delivery_record": 0}),
                "{observation} failed-only input"
            );
        }
        changed_config.img_config = Some(other_config);
        assert_eq!(
            inspect_fast_img_retry_plan(&changed_config)?["failed_only"]["state"],
            "conflict"
        );

        let mut changed_album = request("Other Album")?;
        changed_album.inputs.clone_from(&args.inputs);
        assert_eq!(
            inspect_fast_img_retry_plan(&changed_album)?["failed_only"]["state"],
            "conflict"
        );
        changed_album.retry_failed = true;
        changed_album.retry_failed_parent = Some(parent);
        assert!(
            inspect_fast_img_retry_plan(&changed_album)
                .unwrap_err()
                .to_string()
                .contains("different requested delivery target")
        );

        let (source, _, child) = checkpoint("selected", "2000-01-01T00:00:00Z")?;
        args.inputs = vec![source];
        let report = inspect_fast_img_retry_plan(&args)?;
        assert_eq!(report["proposed_output"].as_str(), child.to_str());
        assert_eq!(report["previous"]["delivery_conflict"], false);
        assert!(report["previous"]["saved_delete_source"].is_null());
        assert_eq!(report["previous"]["saved_in_source_directory"], false);
        assert_eq!(report["previous"]["cleanup_conflict"], false);
        let mut cleanup_request = args.clone();
        cleanup_request.delete_source = true;
        let cleanup_preview = inspect_fast_img_retry_plan(&cleanup_request)?;
        assert_eq!(cleanup_preview["previous"]["cleanup_conflict"], true);
        assert_eq!(
            cleanup_preview["proposed_output"],
            report["proposed_output"]
        );
        {
            let _other = EnvGuard::set("MFB_PHOTOS_LIBRARY_PATH", other_library.to_str().unwrap());
            let report = inspect_fast_img_retry_plan(&args)?;
            assert_eq!(report["previous"]["output_path"].as_str(), child.to_str());
            assert_eq!(report["previous"]["delivery_conflict"], true);
            assert_eq!(report["proposed_output"], report["fresh_output"]);
            assert!(report["failed_only"].is_null());
            let mut selected = args.clone();
            selected.retry = true;
            selected.output = Some(child.clone());
            assert!(
                inspect_fast_img_retry_plan(&selected)
                    .unwrap_err()
                    .to_string()
                    .contains("MFB_RESUME_DESTINATION_CONFLICT:")
            );
        }
        args.retry = true;
        args.output = Some(child.clone());
        assert_eq!(
            inspect_fast_img_retry_plan(&args)?["proposed_output"].as_str(),
            child.to_str()
        );
        assert!(!child.exists());
        Ok(())
    }

    #[test]
    fn read_only_plan_reports_all_inputs_without_output_or_session_side_effects() {
        let temp = tempfile::tempdir().unwrap();
        let first = temp.path().join("First");
        let second = temp.path().join("Second");
        fs::create_dir(&first).unwrap();
        fs::create_dir(&second).unwrap();
        fs::write(first.join("misnamed.bin"), b"\xff\xd8\xff\xe0synthetic").unwrap();
        fs::write(second.join("notes.txt"), "synthetic notes").unwrap();
        let mut args = Args::try_parse_from(["mfb", "--plan-json", "--mode", "auto"]).unwrap();
        args.inputs = vec![first.clone(), second.clone()];
        let plan = inspect_routing_plan(&args, || Ok(temp.path().to_path_buf())).unwrap();
        assert_eq!(plan.schema_version, 12);
        #[cfg(not(unix))]
        assert_eq!(plan.plans[0].disk_admission.minimum(), None);
        #[cfg(unix)]
        assert_eq!(
            plan.plans[0].disk_admission.minimum(),
            Some(2_147_483_648 + plan.plans[0].selected_media_bytes)
        );
        let scratch = plan.scratch_storage.unwrap();
        #[cfg(unix)]
        assert_eq!(scratch.directory, Some(temp.path().canonicalize().unwrap()));
        assert_eq!(plan.workers.len(), 1);
        assert_eq!(plan.workers[0].name, "img");
        assert_eq!(plan.plans.len(), 2);
        assert_eq!(plan.plans[0].entries[0].action, "submit_img");
        assert_eq!(plan.plans[1].entries[0].action, "copy_after_success");
        #[cfg(unix)]
        for routing in &plan.plans {
            assert_eq!(routing.storage.status, "observed");
            assert_eq!(
                routing.storage_scope,
                dev::infra::preflight_plan::StorageScope::Output
            );
            assert_eq!(
                routing.storage.directory,
                Some(temp.path().canonicalize().unwrap())
            );
            assert!(routing.storage.available_bytes.is_some());
            assert!(routing.storage.diagnostic.is_none());
        }
        assert!(
            plan.plans
                .iter()
                .all(|plan| !plan.output_requested.as_ref().unwrap().exists())
        );
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 2);
        args.mode = LaunchMode::Videos;
        let filtered =
            inspect_routing_plan(&args, || panic!("no scratch probe without selected media"))
                .unwrap();
        assert!(filtered.workers.is_empty());
        assert_eq!(filtered.plans[0].disk_admission.minimum(), None);
        assert!(filtered.scratch_storage.is_none());
        assert!(filtered.host_memory.is_none());
        assert_eq!(filtered.plans[0].filtered_media, 1);
        args.mode = LaunchMode::FastImg;
        assert!(
            inspect_routing_plan(&args, || anyhow::bail!(
                "synthetic scratch observation unavailable"
            ))
            .is_err()
        );
        args.mode = LaunchMode::Images;
        args.inputs.push(temp.path().join("missing"));
        assert!(
            inspect_routing_plan(&args, || anyhow::bail!(
                "synthetic scratch observation unavailable"
            ))
            .is_err()
        );
        assert!(Args::try_parse_from(["mfb", "--plan-json", "--dry-run"]).is_err());
        assert!(Args::try_parse_from(["mfb", "--plan-json", "--watch"]).is_err());
    }

    #[test]
    fn read_only_storage_plan_uses_the_input_filesystem_for_implicit_single_file_output()
    -> Result<()> {
        let temp = tempfile::tempdir()?;
        let input = temp.path().join("image.jpg");
        let image = b"\xff\xd8\xff\xe0synthetic";
        fs::write(&input, image)?;
        let mut args = Args::try_parse_from(["mfb", "--plan-json", "--mode", "auto"])?;
        args.inputs = vec![input];
        let report = inspect_routing_plan(&args, || {
            anyhow::bail!("synthetic scratch observation unavailable")
        })?;
        assert_eq!(
            report.plans[0].storage_scope,
            dev::infra::preflight_plan::StorageScope::Input
        );
        #[cfg(not(unix))]
        assert_eq!(report.plans[0].disk_admission.minimum(), None);
        #[cfg(unix)]
        assert_eq!(
            report.plans[0].disk_admission.minimum(),
            Some(2_147_483_648 + u64::try_from(image.len())?)
        );
        #[cfg(unix)]
        {
            assert_eq!(report.plans[0].storage.status, "observed");
            assert_eq!(
                report.plans[0].storage.directory,
                Some(temp.path().canonicalize()?)
            );
        }
        args.output = Some(temp.path().join("new").join("output"));
        let report = inspect_routing_plan(&args, || {
            anyhow::bail!("synthetic scratch observation unavailable")
        })?;
        assert_eq!(
            report.plans[0].storage_scope,
            dev::infra::preflight_plan::StorageScope::Output
        );
        #[cfg(unix)]
        {
            assert_eq!(report.plans[0].storage.status, "observed");
            assert_eq!(
                report.plans[0].storage.directory,
                Some(temp.path().canonicalize()?)
            );
        }
        assert_eq!(fs::read_dir(temp.path())?.count(), 1);
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn read_only_plan_group_child_fixture() {
        let Some(path) = std::env::var_os("MFB_PREFLIGHT_GROUP_FIXTURE") else {
            return;
        };
        isolate_preflight_process_group().unwrap();
        let mut child = Command::new("/bin/sleep").arg("60").spawn().unwrap();
        let staged = PathBuf::from(&path).with_extension("pending");
        fs::write(&staged, child.id().to_string()).unwrap();
        fs::rename(staged, path).unwrap();
        child.wait().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn read_only_plan_group_cancellation_removes_probe_children() {
        let temp = tempfile::tempdir().unwrap();
        let receipt = temp.path().join("probe-pid");
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "tests::read_only_plan_group_child_fixture"])
            .env("MFB_PREFLIGHT_GROUP_FIXTURE", &receipt)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut probe_pid = None;
        let mut receipt_failure = None;
        while std::time::Instant::now() < deadline {
            match fs::read_to_string(&receipt) {
                Ok(value) => match value.parse::<i32>() {
                    Ok(pid) if pid > 0 => {
                        probe_pid = Some(pid);
                        break;
                    }
                    Ok(pid) => {
                        receipt_failure = Some(format!("invalid fixture probe PID: {pid}"));
                        break;
                    }
                    Err(error) => {
                        receipt_failure = Some(format!("parse fixture probe PID: {error}"));
                        break;
                    }
                },
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    receipt_failure = Some(format!("read fixture probe PID: {error}"));
                    break;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let pid = i32::try_from(child.id()).unwrap();
        // These PIDs belong exclusively to the fixture process group we just started.
        unsafe {
            libc::kill(-pid, libc::SIGKILL);
            libc::kill(pid, libc::SIGKILL);
        }
        child.wait().unwrap();
        assert!(
            receipt_failure.is_none(),
            "fixture receipt failed: {receipt_failure:?}"
        );
        let probe_pid = probe_pid.expect("fixture probe did not start before the deadline");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while unsafe { libc::kill(probe_pid, 0) } == 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let remained = unsafe { libc::kill(probe_pid, 0) };
        if remained == 0 {
            unsafe {
                libc::kill(probe_pid, libc::SIGKILL);
            }
        }
        assert_ne!(remained, 0, "cancelled preflight left a live probe");
    }

    #[test]
    fn advanced_vid_recovery_enters_delivery_but_not_compression() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        use foundation::common_utils::EnvGuard;
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("state");
        let _root = EnvGuard::set("MFB_HOME_ROOT", root.to_str().unwrap());
        let _exclusive = EnvGuard::set("PEMIA_ADVANCED_EXCLUDE_REGULAR", "1");
        let _repair = EnvGuard::set("PEMIA_ADVANCED_VID_REPAIR", "1");
        let mut video = Args::try_parse_from(["pemia", "--mode", "videos"])?;
        assert!(!foundation::runtime_config::advanced_vid_repair());
        assert!(validate_media_options(&video).is_err());
        drop(_exclusive);
        let _regular = EnvGuard::set("PEMIA_REGULAR_VID_ONLY", "1");
        validate_media_options(&video)?;
        {
            let _lossy = EnvGuard::set("PEMIA_ADVANCED_ALLOW_LOSSY", "1");
            assert!(validate_media_options(&video).is_err());
        }
        for other in ["fast-vid", "images"] {
            assert!(
                validate_media_options(&Args::try_parse_from(["pemia", "--mode", other])?).is_err()
            );
        }
        let input = dir.path().join("inputs");
        fs::create_dir(&input)?;
        let good = b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xff\xff\xff,\0\0\0\0\x01\0\x01\0\0\x02\x02\x44\x01\0,\0\0\0\0\x01\0\x01\0\0\x02\x02\x4c\x01\0;";
        fs::write(input.join("ordinary.gif"), good)?;
        fs::write(input.join("truncated.gif"), &good[..good.len() - 1])?;
        let unknown = input.join("unknown.gif");
        fs::write(
            &unknown,
            [&good[..good.len() - 5], b"\x01\x0c\0;GIF89a"].concat(),
        )?;
        let mut scan = dev::infra::drag_drop::inspect_content(&input, processing_filter(&video))?;
        assert_eq!(
            (
                scan.excluded_regular_count,
                scan.probe_failures,
                scan.vid_count
            ),
            (0, 2, 1)
        );
        assert!(!root.join("recovered-vid").exists());
        let mut summary = PipelineSummary::default();
        let output = dir.path().join("visible");
        video.inputs = vec![input.clone()];
        video.output = Some(output.clone());
        recover_rejected_videos(
            std::slice::from_ref(&video),
            std::slice::from_mut(&mut scan),
            None,
            false,
            &mut summary,
        )?;
        assert_eq!(scan.recovered_videos.len(), 1);
        assert!(!root.join("recovered-vid").exists());
        assert_eq!(fs::read(output.join("truncated.gif"))?, good);
        assert!(!output.join("unknown.gif").exists());
        assert_eq!((scan.vid_count, scan.probe_failures), (2, 1));
        assert!(!excluded_entire_input(&video, &scan));
        video.resume = true;
        assert_eq!(
            photos_selection(&video, &scan, &summary).sources,
            BTreeSet::from([
                std::ffi::OsStr::new("ordinary.gif"),
                std::ffi::OsStr::new("truncated.gif")
            ])
        );
        assert_eq!(
            summary.inventory_failures[unknown.to_str().unwrap()],
            "gif_appended_stream"
        );
        let receipt = summary.vid_repair.as_ref().unwrap();
        assert_eq!(receipt.delivery, "local");
        assert_eq!((receipt.recovered, receipt.retained), (1, 1));
        assert_eq!(receipt.input_bytes + 1, receipt.output_bytes);
        summary.add_video_stats(&ProcessorStats {
            succeeded: receipt.recovered,
            failed: receipt.retained,
            ..ProcessorStats::prelaunch_rejection()
        });
        assert_eq!(summary.total_succeeded(), 1);
        assert!(dev::app::session::converted_size_receipt(&summary).is_none());
        for entry in scan.entries {
            entry.source.verify_unchanged()?;
        }
        fs::copy(input.join("truncated.gif"), input.join("truncated.mp4"))?;
        let mut collision =
            dev::infra::drag_drop::inspect_content(&input, processing_filter(&video))?;
        let occupied = dir.path().join("collision");
        video.output = Some(occupied.clone());
        let mut result = PipelineSummary::default();
        recover_rejected_videos(
            &[video],
            std::slice::from_mut(&mut collision),
            None,
            false,
            &mut result,
        )?;
        assert!(collision.recovered_videos.is_empty());
        assert!(!occupied.exists());
        assert_eq!(
            result
                .inventory_failures
                .values()
                .filter(|reason| **reason == "gif_recovery_collision")
                .count(),
            2
        );
        Ok(())
    }

    #[test]
    fn advanced_vid_recovery_in_place_rechecks_each_delivered_file() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        use foundation::common_utils::EnvGuard;
        let dir = tempfile::tempdir()?;
        let _root = EnvGuard::set("MFB_HOME_ROOT", dir.path().to_str().unwrap());
        let _repair = EnvGuard::set("PEMIA_ADVANCED_VID_REPAIR", "1");
        let input = dir.path().join("synthetic");
        fs::create_dir(&input)?;
        let data = b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xff\xff\xff,\0\0\0\0\x01\0\x01\0\0\x02\x02\x44\x01\0,\0\0\0\0\x01\0\x01\0\0\x02\x02\x4c\x01\0";
        for name in ["one.gif", "two.mp4"] {
            fs::write(input.join(name), data)?;
        }
        for delete in [false, true] {
            let mut plan = Args::try_parse_from(["pemia", "--mode", "videos", "--in-place"])?;
            plan.inputs = vec![input.clone()];
            plan.delete_source = delete;
            let mut scan =
                dev::infra::drag_drop::inspect_content(&input, processing_filter(&plan))?;
            let mut summary = PipelineSummary::default();
            recover_rejected_videos(
                std::slice::from_ref(&plan),
                std::slice::from_mut(&mut scan),
                None,
                false,
                &mut summary,
            )?;
            assert_eq!(scan.recovered_videos.len(), 2);
            let paths = scan
                .recovered_videos
                .iter()
                .map(|&i| scan.entries[i].source.path().to_owned())
                .collect::<Vec<_>>();
            if delete {
                fs::write(
                    paths[1].with_added_extension("repaired.gif"),
                    b"substitution",
                )?;
            }
            let result = finish_standard_workers(
                dir.path(),
                None,
                &[plan],
                &[scan],
                &[InputWorkerOutcome::ReportedConversion],
                &mut summary,
                BatchErrorMode::LogAndContinue,
            );
            assert_eq!(result.is_err(), delete);
            assert_eq!(
                summary.vid_repair.unwrap().repaired_deleted,
                delete.then_some(1)
            );
            assert_eq!(paths[0].exists(), !delete);
            assert_eq!(fs::read(&paths[1])?, data);
        }
        Ok(())
    }

    #[test]
    fn advanced_scope_exclusion_applies_before_single_and_directory_worker_planning() -> Result<()>
    {
        if isolated_state_test() {
            return Ok(());
        }
        let scope = foundation::common_utils::EnvGuard::set("PEMIA_ADVANCED_EXCLUDE_REGULAR", "1");
        let temp = tempfile::tempdir()?;
        let image = temp.path().join("still.bin");
        fs::write(&image, b"\xff\xd8\xff\xe0jpeg")?;
        let mut args = Args::try_parse_from(["pemia", "--mode", "images"])?;
        for source in [image.as_path(), temp.path()] {
            args.inputs = vec![source.to_path_buf()];
            validate_media_options(&args)?;
            let scan = dev::infra::drag_drop::inspect_content(source, processing_filter(&args))?;
            assert_eq!((scan.excluded_regular_count, scan.media_total_size), (1, 0));
            assert!(excluded_entire_input(&args, &scan));
            assert!(
                plan_routed_pipeline_commands(&args, Path::new("/repo"), &scan, false)?.is_empty()
            );
            let summary = PipelineSummary::default();
            let fresh = photos_selection(&args, &scan, &summary);
            assert!(!fresh.resume && fresh.sources.is_empty());
            args.resume = true;
            let resumed = photos_selection(&args, &scan, &summary);
            assert!(resumed.resume && resumed.sources.is_empty());
            args.resume = false;
        }
        let destination = tempfile::tempdir()?;
        foundation::advanced_local_delete::open(temp.path(), destination.path(), &image, true)?;
        foundation::advanced_local_delete::open(temp.path(), destination.path(), &image, false)?;
        {
            let _lossy = foundation::common_utils::EnvGuard::set("PEMIA_ADVANCED_ALLOW_LOSSY", "1");
            validate_media_options(&args)?;
            assert!(foundation::delivery_codec_strategy::advanced_allows_lossy());
            assert!(
                foundation::advanced_local_delete::open(
                    temp.path(),
                    destination.path(),
                    &image,
                    false
                )
                .is_err()
            );
        }
        {
            let _bad = foundation::common_utils::EnvGuard::set("PEMIA_ADVANCED_ALLOW_LOSSY", "yes");
            assert!(validate_media_options(&args).is_err());
            assert!(!foundation::delivery_codec_strategy::advanced_allows_lossy());
        }
        args.mode = LaunchMode::FastImg;
        assert!(validate_media_options(&args).is_err());
        args.mode = LaunchMode::Images;
        args.in_place = true;
        args.force = true;
        assert!(validate_media_options(&args).is_err());
        drop(scope);
        assert!(
            foundation::advanced_local_delete::open(temp.path(), destination.path(), &image, false)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn scanned_sources_are_bound_to_each_standard_worker_command() {
        let temp = tempfile::tempdir().unwrap();
        fs::write(temp.path().join("first.bin"), b"\xff\xd8\xff\xe0first").unwrap();
        fs::write(temp.path().join("second.bin"), b"\xff\xd8\xff\xe0second").unwrap();
        let scan =
            dev::infra::drag_drop::inspect_content(temp.path(), ProcessingFilter::ImagesOnly)
                .unwrap();
        let mut args = Args::try_parse_from(["mfb", "--mode", "images"]).unwrap();
        args.inputs = vec![temp.path().to_path_buf()];
        let plans = [false, true].map(|fail_fast| {
            plan_routed_pipeline_commands(&args, Path::new("/repo"), &scan, fail_fast).unwrap()
        });
        fs::write(temp.path().join("late.bin"), b"\xff\xd8\xff\xe0late").unwrap();
        for (commands, fail_fast) in plans.iter().zip([false, true]) {
            let error = plan_routed_pipeline_commands(&args, Path::new("/repo"), &scan, fail_fast)
                .expect_err("a changed directory must invalidate the earlier inventory");
            assert!(
                format!("{error:#}").contains("directory changed during content scan"),
                "{error:#}"
            );
            assert_eq!(commands.len(), 2);
            assert_eq!(
                commands
                    .iter()
                    .map(|command| command.sources.len())
                    .sum::<usize>(),
                2
            );
            for command in commands {
                assert_ne!(Path::new(&command.args[1]), temp.path());
                assert!(!command.args[1].ends_with("late.bin"));
                let encoded = command
                    .args
                    .windows(2)
                    .find(|pair| pair[0] == "--planned-source")
                    .unwrap();
                foundation::batch::planned_source::PlannedSource::verify(
                    &encoded[1],
                    Path::new(&command.args[1]),
                )
                .unwrap();
                for source in &command.sources {
                    source.verify_unchanged().unwrap();
                }
            }
        }
        let incomplete = ContentScan {
            img_count: 2,
            ..ContentScan::default()
        };
        assert!(
            plan_routed_pipeline_commands(&args, Path::new("/repo"), &incomplete, true).is_err()
        );
        assert!(
            plan_routed_pipeline_commands(&args, Path::new("/repo"), &ContentScan::default(), true)
                .unwrap()
                .is_empty()
        );
        fs::write(temp.path().join("first.bin"), b"changed").unwrap();
        assert!(
            plans
                .iter()
                .flatten()
                .flat_map(|command| &command.sources)
                .any(|source| source.verify_unchanged().is_err())
        );
    }

    #[test]
    fn live_pair_policy_requires_one_shared_packet_without_edits() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let still = dir.path().join("sample.heic");
        let movie = dir.path().join("sample.mov");
        fs::write(&still, b"still")?;
        fs::write(&movie, b"motion")?;
        assert!(!shared_packet_only(&still, &movie));
        fs::write(still.with_extension("xmp"), b"shared")?;
        assert!(shared_packet_only(&still, &movie));
        let edit = movie.with_extension("aae");
        fs::write(&edit, b"recipe")?;
        assert!(!shared_packet_only(&still, &movie));
        fs::remove_file(&edit)?;
        fs::write(still.with_added_extension("xmp"), b"separate")?;
        assert!(!shared_packet_only(&still, &movie));
        Ok(())
    }

    #[test]
    fn planned_xmp_launch_blocks_drift_from_directory_inventory_per_file() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let input = temp.path().join("synthetic.jpg");
        let sidecar = temp.path().join("synthetic.JPG.xmp");
        fs::write(&input, b"\xff\xd8\xff\xe0synthetic")?;
        fs::write(&sidecar, b"<xmp/>")?;
        let scan =
            dev::infra::drag_drop::inspect_content(temp.path(), ProcessingFilter::ImagesOnly)?;
        let input_arg = input.to_str().context("synthetic source path")?;
        let command = LaunchCommand::from_argv(vec!["img".into(), "run".into(), input_arg.into()])?;
        let video = LaunchCommand::from_argv(vec!["vid".into(), "run".into(), input_arg.into()])?;
        assert!(bind_scanned_sources(vec![video], &scan).is_err());

        fs::remove_file(&sidecar)?;
        let bound = bind_scanned_sources(vec![command], &scan)?.remove(0);
        let claim = bound
            .args
            .windows(2)
            .find(|pair| pair[0] == "--planned-xmp")
            .context("launcher must send an XMP claim")?;
        assert!(claim[1].contains("synthetic.JPG.xmp"));
        let error = bound
            .run_collecting(false, None, false)
            .expect_err("removed scanned sidecar must prevent worker launch");
        assert!(format!("{error:#}").contains("XMP selection changed"));
        assert!(!BatchErrorMode::LogAndContinue.should_abort_error(&error));
        assert!(BatchErrorMode::FailFast.should_abort_error(&error));
        assert_eq!(fs::read(&input)?, b"\xff\xd8\xff\xe0synthetic");
        Ok(())
    }

    #[test]
    fn policy_blocked_movie_requires_current_sidecar_claim() -> Result<()> {
        if !foundation::ffprobe::is_ffprobe_available()
            || std::process::Command::new("ffmpeg")
                .arg("-version")
                .output()
                .is_err()
        {
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let video = temp.path().join("small.mp4");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=64x64:rate=4:duration=1",
                "-c:v",
                "mpeg4",
                "-threads",
                "1",
            ])
            .arg(&video)
            .status()?;
        assert!(status.success());
        let xmp = video.with_extension("xmp");
        fs::write(&xmp, b"<xmp/>")?;
        let scan =
            dev::infra::drag_drop::inspect_content(temp.path(), ProcessingFilter::VideosOnly)?;
        let command = LaunchCommand::from_argv(vec![
            "vid".into(),
            "run".into(),
            video.to_str().context("synthetic video path")?.into(),
        ])?;
        let mut bound = bind_scanned_sources(vec![command], &scan)?;
        assert_eq!(retain_policy_blocked_movies(&mut bound.clone(), false)?, 0);
        let mut deleting = bound.clone();
        assert_eq!(retain_policy_blocked_movies(&mut deleting, true)?, 1);
        assert!(deleting.is_empty());
        fs::write(&xmp, b"<changed/>")?;
        assert_eq!(retain_policy_blocked_movies(&mut bound, true)?, 0);
        assert_eq!(bound.len(), 1);
        assert!(video.exists() && xmp.exists());
        Ok(())
    }

    #[test]
    fn video_plan_binds_xmp_presence_and_absence_from_the_inventory() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let video = temp.path().join("synthetic.mp4");
        let xmp = temp.path().join("synthetic.mp4.xmp");
        let bytes = b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00isommp42";
        fs::write(&video, bytes)?;
        for sidecar_present in [false, true] {
            if sidecar_present {
                fs::write(&xmp, b"<xmp/>")?;
            }
            let scan =
                dev::infra::drag_drop::inspect_content(temp.path(), ProcessingFilter::VideosOnly)?;
            let command = LaunchCommand::from_argv(vec![
                "vid".into(),
                "run".into(),
                video.to_str().context("synthetic video path")?.into(),
            ])?;
            let bound = bind_scanned_sources(vec![command], &scan)?.remove(0);
            let claim = &bound
                .args
                .windows(2)
                .find(|pair| pair[0] == "--planned-xmp")
                .context("video worker must receive scanned XMP evidence")?[1];
            assert!(unchanged_movie_sidecars(&bound, &video));
            foundation::batch::planned_source::verify_sidecars_before_launch(claim, None, &video)?;
            if sidecar_present {
                fs::write(&xmp, b"<alt/>")?;
                assert!(!unchanged_movie_sidecars(&bound, &video));
                fs::remove_file(&xmp)?;
            } else {
                fs::write(&xmp, b"<late/>")?;
            }
            assert!(!unchanged_movie_sidecars(&bound, &video));
            let error = bound
                .run_collecting(false, None, false)
                .expect_err("changed XMP selection must stop before launching VID");
            assert!(format!("{error:#}").contains("XMP selection changed"));
            assert_eq!(fs::read(&video)?, bytes);
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn planned_aae_blocks_drift_and_shared_filtered_media_only() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let image = temp.path().join("clip.jpg");
        let other = temp.path().join("other.jpg");
        let video = temp.path().join("CLIP.mp4");
        let aae = temp.path().join("Clip.aae");
        for path in [&image, &other] {
            fs::write(path, b"\xff\xd8\xff\xe0synthetic")?;
        }
        fs::write(&video, b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00isommp42")?;
        fs::write(&aae, b"synthetic edits")?;
        let scan =
            dev::infra::drag_drop::inspect_content(temp.path(), ProcessingFilter::ImagesOnly)?;
        let mut bound = Vec::new();
        for input in [&image, &other] {
            let command = LaunchCommand::from_argv(vec![
                "img".into(),
                "run".into(),
                input.to_str().unwrap().into(),
            ])?;
            bound.push(bind_scanned_sources(vec![command], &scan)?.remove(0));
        }
        let verify = |command: &LaunchCommand, input: &Path| {
            let arg = |name: &str| {
                command
                    .args
                    .windows(2)
                    .find(|pair| pair[0] == name)
                    .unwrap()[1]
                    .as_str()
            };
            foundation::batch::planned_source::verify_sidecars_before_launch(
                arg("--planned-xmp"),
                Some(arg("--planned-aae")),
                input,
            )
        };
        assert!(verify(&bound[0], &image).is_err());
        verify(&bound[1], &other)?;
        let tools = tempfile::tempdir()?;
        let worker = tools.path().join("img");
        std::os::unix::fs::symlink("/usr/bin/true", &worker)?;
        bound[1].program = worker;
        bound[1].run_collecting(false, None, false)?;

        fs::remove_file(&video)?;
        let scan =
            dev::infra::drag_drop::inspect_content(temp.path(), ProcessingFilter::ImagesOnly)?;
        let command = LaunchCommand::from_argv(vec![
            "img".into(),
            "run".into(),
            image.to_str().unwrap().into(),
        ])?;
        let bound = bind_scanned_sources(vec![command], &scan)?.remove(0);
        verify(&bound, &image)?;
        fs::write(&aae, b"changed edits")?;
        assert!(verify(&bound, &image).is_err());
        assert!(bound.run_collecting(false, None, false).is_err());
        Ok(())
    }

    #[test]
    fn shared_xmp_with_filtered_video_blocks_only_its_image() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let image = temp.path().join("clip.jpg");
        let other = temp.path().join("other.jpg");
        let video = temp.path().join("CLIP.mp4");
        let xmp = temp.path().join("Clip.xmp");
        for path in [&image, &other] {
            fs::write(path, b"\xff\xd8\xff\xe0synthetic")?;
        }
        fs::write(&video, b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00isommp42")?;
        fs::write(&xmp, b"<xmp/>")?;
        let scan =
            dev::infra::drag_drop::inspect_content(temp.path(), ProcessingFilter::ImagesOnly)?;
        for input in [&image, &other] {
            let command = LaunchCommand::from_argv(vec![
                "img".into(),
                "run".into(),
                input.to_str().context("synthetic path")?.into(),
            ])?;
            let bound = bind_scanned_sources(vec![command], &scan)?.remove(0);
            let claim = &bound
                .args
                .windows(2)
                .find(|pair| pair[0] == "--planned-xmp")
                .context("missing XMP claim")?[1];
            let result = foundation::batch::planned_source::verify_sidecars_before_launch(
                claim, None, input,
            );
            if input == &image {
                let error = result.expect_err("filtered media still share this XMP");
                assert!(format!("{error:#}").contains("XMP selection changed"));
            } else {
                result?;
            }
        }
        assert_eq!(fs::read(&xmp)?, b"<xmp/>");
        Ok(())
    }

    #[test]
    fn scanned_source_binding_rejects_duplicate_and_reused_path_spellings() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let input = temp.path().join("synthetic.bin");
        fs::write(&input, b"\xff\xd8\xff\xe0synthetic")?;
        let mut scan =
            dev::infra::drag_drop::inspect_content(temp.path(), ProcessingFilter::ImagesOnly)?;
        let command = LaunchCommand::from_argv(vec![
            "img".into(),
            "run".into(),
            input
                .to_str()
                .context("synthetic path must be UTF-8")?
                .into(),
        ])?;
        assert!(bind_scanned_sources(vec![command.clone()], &scan).is_ok());

        let mut alias = command.clone();
        alias.args[1] = format!("{}/./synthetic.bin", temp.path().display());
        assert_eq!(Path::new(&alias.args[1]), input);
        assert!(bind_scanned_sources(vec![alias], &scan).is_err());

        scan.entries.push(scan.entries[0].clone());
        scan.img_count += 1;
        assert!(bind_scanned_sources(vec![command], &scan).is_err());
        Ok(())
    }
    use serial_test::serial;
    use std::path::{Path, PathBuf};

    fn isolated_state_test() -> bool {
        let thread = std::thread::current();
        let name = thread.name().unwrap();
        if std::env::var("MFB_LAUNCHER_STATE_TEST").as_deref() == Ok(name) {
            return false;
        }
        // Formal storage binds its root for the process lifetime. Keep each
        // synthetic root alive until its one-test child has fully exited.
        let state = tempfile::tempdir().unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([name, "--exact", "--nocapture", "--test-threads=1"])
            .env("MFB_LAUNCHER_STATE_TEST", name)
            .env(
                foundation::constants::ENV_MFB_HOME_ROOT,
                state.path().join("state"),
            )
            .output()
            .unwrap();
        assert!(
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        true
    }

    fn fast_img_plan_fixture() -> (tempfile::TempDir, foundation::common_utils::EnvGuard) {
        let input = tempfile::tempdir().unwrap();
        let guard = foundation::common_utils::EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            input.path().to_str().unwrap(),
        );
        (input, guard)
    }

    fn history_payloads(session: &AppSession, name: &str) -> Vec<serde_json::Value> {
        let prefix = format!("{name}=");
        let connection = rusqlite::Connection::open_with_flags(
            session
                .log_dir()
                .join(dev::infra::history_store::HISTORY_DATABASE),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .unwrap();
        let mut query = connection
            .prepare("SELECT event FROM history_events WHERE session_id=?1 ORDER BY sequence")
            .unwrap();
        query
            .query_map([session.stamp()], |row| row.get::<_, String>(0))
            .unwrap()
            .filter_map(|event| {
                event
                    .unwrap()
                    .strip_prefix(&prefix)
                    .map(|payload| serde_json::from_str(payload).unwrap())
            })
            .collect()
    }

    #[cfg(unix)]
    #[test]
    fn standard_media_plans_are_atomic_and_bind_unattempted_files() {
        use dev::app::worker::{persist_standard_file_plans, record_undispatched_file_plans};
        let temp = tempfile::tempdir().unwrap();
        let input = temp.path().join("input");
        let output = temp.path().join("output");
        let session = AppSession::start_in(&temp.path().join("logs"))
            .unwrap()
            .for_run()
            .unwrap();
        fs::create_dir(&input).unwrap();
        fs::write(input.join("first.bin"), b"\xff\xd8\xff\xe0synthetic").unwrap();
        fs::write(
            input.join("second.bin"),
            b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00isommp42",
        )
        .unwrap();
        fs::write(input.join("SECOND.bin.XMP"), b"<xmp/>").unwrap();
        fs::write(input.join("SECOND.AAE"), b"synthetic edits").unwrap();
        let worker = temp.path().join("img");
        let video_worker = temp.path().join("vid");
        std::os::unix::fs::symlink("/usr/bin/false", &video_worker).unwrap();
        use std::os::unix::fs::PermissionsExt as _;
        fs::write(&worker, "#!/bin/sh\nexit 2\n").unwrap();
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o700)).unwrap();
        let mut args = Args::try_parse_from(["mfb", "--mode", "auto"]).unwrap();
        args.inputs = vec![input.clone()];
        args.output = Some(output.clone());
        let scan = dev::infra::drag_drop::inspect_content(&input, ProcessingFilter::Both).unwrap();
        let mut in_place = args.clone();
        in_place.in_place = true;
        in_place.output = None;
        let in_place_commands =
            plan_routed_pipeline_commands(&in_place, temp.path(), &scan, true).unwrap();
        assert!(
            in_place_commands
                .iter()
                .all(|command| command.args.iter().any(|s| s == "--in-place")
                    && command.args.iter().all(|s| s != "--output"))
        );
        let mut commands = plan_routed_pipeline_commands(&args, temp.path(), &scan, true).unwrap();
        for command in &mut commands {
            command.program = if command.pipeline_label() == "IMG" {
                worker.clone()
            } else {
                video_worker.clone()
            };
        }
        let mut groups = vec![commands.clone()];
        let db = rusqlite::Connection::open(
            session
                .log_dir()
                .join(dev::infra::history_store::HISTORY_DATABASE),
        )
        .unwrap();
        db.execute_batch(
            "CREATE TRIGGER reject_second BEFORE INSERT ON history_events
            WHEN NEW.event LIKE 'MFB_HISTORY_FILE_PLAN=%' AND instr(NEW.event,'second.bin') > 0
            BEGIN SELECT RAISE(ABORT,'synthetic plan failure'); END;",
        )
        .unwrap();
        let error = persist_standard_file_plans(&mut groups, &session).unwrap_err();
        assert!(
            format!("{error:#}").contains("synthetic plan failure"),
            "{error:#}"
        );
        assert!(history_payloads(&session, "MFB_HISTORY_FILE_PLAN").is_empty());
        assert!(history_payloads(&session, "MFB_HISTORY_INVOCATION").is_empty());
        assert!(!output.exists());
        db.execute_batch("DROP TRIGGER reject_second;").unwrap();

        let mut groups = vec![commands];
        persist_standard_file_plans(&mut groups, &session).unwrap();
        let plans = history_payloads(&session, "MFB_HISTORY_FILE_PLAN");
        assert_eq!(plans.len(), 2);
        assert!(history_payloads(&session, "MFB_HISTORY_INVOCATION").is_empty());
        for (index, (command, plan)) in groups[0].iter().zip(&plans).enumerate() {
            let source = &command.sources[0];
            assert_eq!(plan["queue_index"], index);
            assert_eq!(plan["queue_total"], 2);
            assert_eq!(plan["run_id"], session.run_id().unwrap());
            assert_eq!(plan["schema_version"], 4);
            let xmp = command
                .args
                .windows(2)
                .find(|args| args[0] == "--planned-xmp")
                .unwrap();
            assert_eq!(plan["planned_xmp"], xmp[1]);
            let aae = command
                .args
                .windows(2)
                .find(|args| args[0] == "--planned-aae")
                .unwrap();
            assert_eq!(plan["planned_aae"], aae[1]);
            assert_eq!(plan["pipeline"], ["img", "vid"][index]);
            assert_eq!(
                plan["action"],
                [
                    dev::infra::preflight_plan::SUBMIT_IMG,
                    dev::infra::preflight_plan::SUBMIT_VID
                ][index]
            );
            assert_eq!(plan["source"]["content_blake3"], source.content_blake3());
            assert_eq!(plan["source"]["source"], source.path().to_str().unwrap());
            assert_eq!(plan["target"]["output_directory"], output.to_str().unwrap());
            assert_eq!(plan["target"]["base_directory"], input.to_str().unwrap());
            assert_eq!(plan["target"]["in_place"], false);
        }
        assert_eq!(plans[0]["planned_xmp"], r#""absent""#);
        let planned_xmp: serde_json::Value =
            serde_json::from_str(plans[1]["planned_xmp"].as_str().unwrap()).unwrap();
        assert_eq!(
            planned_xmp["present"]["source"],
            input.join("SECOND.bin.XMP").to_str().unwrap()
        );
        let planned_aae: serde_json::Value =
            serde_json::from_str(plans[1]["planned_aae"].as_str().unwrap()).unwrap();
        assert_eq!(
            planned_aae["present"]["source"],
            input.join("SECOND.AAE").to_str().unwrap()
        );
        assert_ne!(plans[0]["invocation_id"], plans[1]["invocation_id"]);
        assert!(
            record_undispatched_file_plans(groups[0][..1].iter().cloned(), &session, None).is_err()
        );
        assert!(
            record_undispatched_file_plans(
                groups[0].clone().into_iter(),
                &session.for_run().unwrap(),
                None
            )
            .is_err()
        );
        let mut changed = groups[0][0].clone();
        changed.args.push("--in-place".to_owned());
        assert!(changed.invocation(&session).is_err());
        assert!(
            groups[0][0]
                .invocation(&session.for_run().unwrap())
                .is_err()
        );
        let mode = BatchErrorMode::FailFast;
        let mut pending = groups.pop().unwrap().into_iter();
        let mut failed_summary = PipelineSummary::default();
        let result = run_scheduled_workers(
            &mut pending,
            &args,
            Some(&session),
            Instant::now(),
            mode,
            (mode, mode),
            &mut failed_summary,
            None,
        );
        assert!(result.is_err());
        assert_eq!(
            processor_history_counts(&failed_summary.img, true)["exit_code"],
            2
        );
        assert!(history_payloads(&session, "MFB_HISTORY_FILE_QUEUE_STOP").is_empty());
        record_undispatched_file_plans(pending, &session, None).unwrap();
        record_undispatched_file_plans(std::iter::empty(), &session, None).unwrap();
        let stops = history_payloads(&session, "MFB_HISTORY_FILE_QUEUE_STOP");
        assert_eq!(stops.len(), 1);
        assert_eq!(stops[0]["schema_version"], 4);
        assert_eq!(stops[0]["first_index"], 1);
        assert_eq!(stops[0]["queue_total"], 2);
        assert_eq!(stops[0]["scope"], "undispatched_standard_media_tail");
        assert_eq!(stops[0]["run_id"], plans[0]["run_id"]);
        let suffix = format!(
            "{}\0{}\0{}\0{}\0",
            plans[1]["invocation_id"].as_str().unwrap(),
            plans[1]["arguments_sha256"].as_str().unwrap(),
            plans[1]["planned_xmp"].as_str().unwrap(),
            plans[1]["planned_aae"].as_str().unwrap()
        );
        use sha2::Digest as _;
        let recorded = stops[0]["tail_sha256"].as_str().unwrap();
        assert_eq!(recorded.len(), 64);
        for (pair, expected) in recorded
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .zip(sha2::Sha256::digest(suffix.as_bytes()))
        {
            assert_eq!(
                u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap(),
                expected
            );
        }
        let requests = history_payloads(&session, "MFB_HISTORY_INVOCATION");
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0]["invocation_id"], plans[0]["invocation_id"]);
        assert_eq!(
            requests[0]["plan_arguments_sha256"],
            plans[0]["arguments_sha256"]
        );
        let observed = history_payloads(&session, "MFB_HISTORY_WORKER_EXECUTION");
        assert_eq!(
            observed
                .iter()
                .map(|e| e["state"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["spawned", "exited"]
        );
        assert!(
            observed
                .iter()
                .all(|e| e["invocation_id"] == requests[0]["invocation_id"])
        );
        assert_eq!(observed[1]["exit_code"], 2);
        // A real OS permission error occurs after the request was recorded but before any PID exists.
        let denied = AppSession::start_in(&temp.path().join("denied-logs"))
            .unwrap()
            .for_run()
            .unwrap();
        fs::remove_file(&worker).unwrap();
        fs::write(&worker, b"synthetic non-executable").unwrap();
        let mut commands = plan_routed_pipeline_commands(&args, temp.path(), &scan, true).unwrap();
        for command in &mut commands {
            command.program = if command.pipeline_label() == "IMG" {
                worker.clone()
            } else {
                video_worker.clone()
            };
        }
        let mut groups = vec![commands];
        persist_standard_file_plans(&mut groups, &denied).unwrap();
        let mut pending = groups.pop().unwrap().into_iter();
        let mut denied_summary = PipelineSummary::default();
        let error = run_scheduled_workers(
            &mut pending,
            &args,
            Some(&denied),
            Instant::now(),
            mode,
            (mode, mode),
            &mut denied_summary,
            None,
        )
        .unwrap_err();
        let counts = processor_history_counts(&denied_summary.img, true);
        assert!(counts["failed"].is_null() && counts["exit_code"].is_null());
        assert!(history_payloads(&denied, "MFB_HISTORY_FILE_ADMISSION").is_empty());
        assert!(error.chain().any(|cause| {
            cause
                .downcast_ref::<io::Error>()
                .is_some_and(|e| e.kind() == io::ErrorKind::PermissionDenied)
        }));
        record_undispatched_file_plans(pending, &denied, None).unwrap();
        assert_eq!(history_payloads(&denied, "MFB_HISTORY_INVOCATION").len(), 1);
        assert!(history_payloads(&denied, "MFB_HISTORY_WORKER_EXECUTION").is_empty());
        assert_eq!(
            history_payloads(&denied, "MFB_HISTORY_FILE_QUEUE_STOP")[0]["first_index"],
            1
        );
        for source in &scan.entries {
            source.source.verify_unchanged().unwrap();
        }
        assert!(!output.exists());
    }

    #[cfg(unix)]
    #[test]
    fn cancellation_before_first_request_confirms_the_entire_mixed_queue_was_not_started()
    -> Result<()> {
        use dev::app::worker::{persist_standard_file_plans, record_undispatched_file_plans};
        use std::os::unix::fs::PermissionsExt;

        if isolated_state_test() {
            return Ok(());
        }
        let fixture = tempfile::tempdir()?;
        fs::set_permissions(fixture.path(), fs::Permissions::from_mode(0o700))?;
        let input = fixture.path().join("input");
        fs::create_dir(&input)?;
        fs::write(input.join("a"), b"\xff\xd8\xff\xe0synthetic")?;
        fs::write(
            input.join("b"),
            b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00isommp42",
        )?;
        let mut args = Args::try_parse_from(["mfb", "--mode", "auto"])?;
        args.inputs = vec![input.clone()];
        args.output = Some(fixture.path().join("output"));
        let session = AppSession::start_in(&fixture.path().join("logs"))?.for_run()?;
        let scan = dev::infra::drag_drop::inspect_content(&input, ProcessingFilter::Both)?;
        let mut groups = vec![plan_routed_pipeline_commands(
            &args,
            fixture.path(),
            &scan,
            true,
        )?];
        persist_standard_file_plans(&mut groups, &session)?;
        let control = fixture.path().join("control");
        fs::write(&control, "cancelled\nsynthetic-stop")?;
        let _control = foundation::common_utils::EnvGuard::set(
            "MFB_BATCH_CONTROL_FILE",
            control.to_str().context("synthetic control path")?,
        );
        let mut pending = groups.into_iter().flatten();
        let mut summary = PipelineSummary::default();
        let mode = BatchErrorMode::LogAndContinue;
        let stop = run_scheduled_workers(
            &mut pending,
            &args,
            Some(&session),
            Instant::now(),
            mode,
            (mode, mode),
            &mut summary,
            None,
        )
        .unwrap_err();
        assert!(stop.is::<WorkerAdmissionStopped>());
        record_undispatched_file_plans(pending, &session, stop.downcast_ref())?;
        let tail = history_payloads(&session, "MFB_HISTORY_FILE_QUEUE_STOP");
        assert_eq!(tail.len(), 1);
        assert_eq!(tail[0]["first_index"], 0);
        assert_eq!(tail[0]["queue_total"], 2);
        assert!(history_payloads(&session, "MFB_HISTORY_INVOCATION").is_empty());
        assert!(history_payloads(&session, "MFB_HISTORY_WORKER_EXECUTION").is_empty());
        assert_eq!((summary.img_events, summary.vid_events), (0, 0));
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn precall_file_refusal_preserves_counts_processes_and_undispatched_tail() -> Result<()> {
        use dev::app::worker::{persist_standard_file_plans, record_undispatched_file_plans};
        use std::os::unix::fs::PermissionsExt;
        for (mode, rejected, changed, history_writable) in [
            (BatchErrorMode::LogAndContinue, "a", false, true),
            (BatchErrorMode::LogAndContinue, "b", true, true),
            (BatchErrorMode::FailFast, "a", false, true),
            (BatchErrorMode::FailFast, "a", true, true),
            (BatchErrorMode::LogAndContinue, "a", false, false),
        ] {
            let temp = tempfile::tempdir()?;
            let input = temp.path().join("inputs");
            fs::create_dir(&input)?;
            for stem in ["a", "b"] {
                fs::write(
                    input.join(format!("{stem}.jpg")),
                    b"\xff\xd8\xff\xe0synthetic",
                )?;
            }
            let sidecar = input.join(format!("{rejected}.xmp"));
            if !changed {
                fs::write(&sidecar, b"<xmp/>")?;
                fs::write(input.join(format!("{rejected}.jpg.xmp")), b"<xmp/>")?;
            }
            let mut args = Args::try_parse_from(["mfb", "--mode", "images"])?;
            args.inputs = vec![input.clone()];
            args.delete_source = true;
            assert!(!args.in_place);
            args.output = Some(temp.path().join("out"));
            let session = AppSession::start_in(&temp.path().join("logs"))?.for_run()?;
            let scan =
                dev::infra::drag_drop::inspect_content(&input, ProcessingFilter::ImagesOnly)?;
            let mut commands =
                plan_routed_pipeline_commands(&args, temp.path(), &scan, mode.is_fail_fast())?;
            let worker = temp.path().join("img");
            fs::write(
                &worker,
                "#!/bin/sh\nprintf '%s\\n' 'Succeeded: 1' 'Skipped: 0' 'Ignored: 0' 'Failed: 0' 'Unprocessed: 0'\n",
            )?;
            fs::set_permissions(&worker, fs::Permissions::from_mode(0o700))?;
            for command in &mut commands {
                command.program = worker.clone();
            }
            commands.sort_by(|a, b| a.sources[0].path().cmp(b.sources[0].path()));
            let mut grouped = vec![commands];
            persist_standard_file_plans(&mut grouped, &session)?;
            if !history_writable {
                rusqlite::Connection::open(
                    session
                        .log_dir()
                        .join(dev::infra::history_store::HISTORY_DATABASE),
                )?
                .execute_batch(
                    "CREATE TRIGGER refuse_log BEFORE INSERT ON history_events
                        WHEN NEW.event LIKE 'MFB_HISTORY_FILE_ADMISSION=%'
                        BEGIN SELECT RAISE(ABORT,'synthetic admission history failure'); END;",
                )?;
            }
            if changed {
                fs::write(&sidecar, b"<new/>")?;
            }
            let mut pending = grouped.pop().unwrap().into_iter();
            let mut summary = PipelineSummary::default();
            let result = run_scheduled_workers(
                &mut pending,
                &args,
                Some(&session),
                Instant::now(),
                mode,
                (mode, mode),
                &mut summary,
                None,
            );
            if !history_writable {
                let error = result.unwrap_err();
                assert!(format!("{error:#}").contains("synthetic admission history failure"));
                assert!(!error.is::<dev::app::worker::FileAdmissionRejected>());
                let counts = processor_history_counts(&summary.img, true);
                assert!(counts["failed"].is_null() && counts["exit_code"].is_null());
                assert!(history_payloads(&session, "MFB_HISTORY_WORKER_EXECUTION").is_empty());
                assert!(history_payloads(&session, "MFB_HISTORY_FILE_ADMISSION").is_empty());
                record_undispatched_file_plans(pending, &session, None)?;
                assert_eq!(
                    history_payloads(&session, "MFB_HISTORY_FILE_QUEUE_STOP")[0]["first_index"],
                    1
                );
                continue;
            }
            if !changed && !mode.is_fail_fast() {
                let (error, converted) = result?;
                assert!(error.is_none() && converted);
                let path = input.join(format!("{rejected}.jpg"));
                assert_eq!(summary.inventory_failures.len(), 1);
                assert_eq!(
                    summary.inventory_failures[path.to_str().unwrap()],
                    "xmp_ambiguous"
                );
                assert_eq!(fs::read(&path)?, b"\xff\xd8\xff\xe0synthetic");
                assert_eq!(fs::read(&sidecar)?, b"<xmp/>");
                assert_eq!(fs::read(path.with_added_extension("xmp"))?, b"<xmp/>");
            } else {
                let error = if mode.is_fail_fast() {
                    result.unwrap_err()
                } else {
                    result?.0.unwrap()
                };
                assert!(
                    error.is::<dev::app::worker::FileAdmissionRejected>(),
                    "{error:#}"
                );
            }
            record_undispatched_file_plans(pending, &session, None)?;
            let refused = history_payloads(&session, "MFB_HISTORY_FILE_ADMISSION");
            assert_eq!(refused.len(), 1);
            let plans = history_payloads(&session, "MFB_HISTORY_FILE_PLAN");
            let plan = plans
                .iter()
                .find(|p| {
                    p["input_argument"] == input.join(format!("{rejected}.jpg")).to_str().unwrap()
                })
                .unwrap();
            assert_eq!(refused[0]["invocation_id"], plan["invocation_id"]);
            let workers = history_payloads(&session, "MFB_HISTORY_WORKER_EXECUTION");
            assert!(
                workers
                    .iter()
                    .all(|w| w["invocation_id"] != refused[0]["invocation_id"])
            );
            let counts = processor_history_counts(&summary.img, true);
            assert_eq!(counts["failed"], 1);
            assert_eq!(counts["unprocessed"], 0);
            if mode.is_fail_fast() {
                assert!(workers.is_empty() && counts["exit_code"].is_null());
                assert_eq!(counts["succeeded"], 0);
                assert_eq!(
                    history_payloads(&session, "MFB_HISTORY_FILE_QUEUE_STOP")[0]["first_index"],
                    1
                );
            } else {
                assert_eq!(workers.len(), 2);
                assert_eq!(counts["succeeded"], 1);
                assert_eq!(counts["exit_code"], 0);
                assert!(history_payloads(&session, "MFB_HISTORY_FILE_QUEUE_STOP").is_empty());
            }
        }
        Ok(())
    }

    fn synthetic_config_marker(pipeline: &str) -> serde_json::Value {
        let config = RuntimeConfig::default();
        let mut paths = BTreeSet::new();
        collect_config_leaf_paths(&serde_json::to_value(&config).unwrap(), "", &mut paths);
        let sources = paths
            .into_iter()
            .map(|path| (path, "default"))
            .collect::<BTreeMap<_, _>>();
        serde_json::json!({
            "schema_version": 1,
            "pipeline": pipeline,
            "package_version": "0.12.0",
            "config": config,
            "sources": sources,
        })
    }

    #[test]
    fn child_config_marker_requires_matching_valid_resolved_values() {
        let valid = synthetic_config_marker("img");
        assert!(ChildConfigMarker::parse(&valid.to_string(), "img").is_ok());
        let mut invalid = valid.clone();
        invalid["pipeline"] = serde_json::json!("vid");
        assert!(ChildConfigMarker::parse(&invalid.to_string(), "img").is_err());
        invalid = valid.clone();
        invalid["schema_version"] = serde_json::json!(2);
        assert!(ChildConfigMarker::parse(&invalid.to_string(), "img").is_err());
        invalid = valid.clone();
        invalid["package_version"] = serde_json::json!(" ");
        assert!(ChildConfigMarker::parse(&invalid.to_string(), "img").is_err());
        invalid = valid.clone();
        invalid["config"]["img"]["jpeg_effort"] = serde_json::json!(0);
        assert!(ChildConfigMarker::parse(&invalid.to_string(), "img").is_err());
        invalid = valid.clone();
        invalid["config"] = serde_json::json!({});
        assert!(ChildConfigMarker::parse(&invalid.to_string(), "img").is_err());
        invalid = valid.clone();
        invalid["sources"]
            .as_object_mut()
            .unwrap()
            .remove("vid.codec");
        assert!(ChildConfigMarker::parse(&invalid.to_string(), "img").is_err());
    }

    #[test]
    fn child_config_marker_preserves_fast_avif_search_speed() -> Result<()> {
        let mut marker = synthetic_config_marker("img");
        marker["config"]["img"]["avif_speed"] = serde_json::json!(10);
        marker["sources"]["img.avif_speed"] = serde_json::json!("CLI");

        let resolved = ChildConfigMarker::parse(&marker.to_string(), "img")?;
        assert_eq!(resolved.config.img.avif_speed, 10);
        assert_eq!(resolved.sources["img.avif_speed"], "CLI");
        Ok(())
    }

    #[test]
    fn user_deferral_requires_retention_evidence_and_no_real_failures() {
        let source = Path::new("/fixture/source");
        let output = Path::new("/fixture/output");
        let mut stats = ProcessorStats {
            exit_code: 2,
            reported: [true; 4],
            unprocessed: Some(1),
            ..ProcessorStats::default()
        };
        let mut receipt = serde_json::json!({
            "source_directory":source, "output_directory":output, "verification_deferred":true,
            "source_retained":1, "failed_source_verification_error":null,
            "photos_quarantine_blocked":null, "retention_unknown_reason":null
        });
        assert!(
            RequestedVerificationDeferral::from_receipt(&receipt, &stats, source, output).is_some()
        );
        assert!(
            RequestedVerificationDeferral::from_receipt(&receipt, &stats, output, source).is_none()
        );
        stats.failed = 1;
        assert!(
            RequestedVerificationDeferral::from_receipt(&receipt, &stats, source, output).is_none()
        );
        stats.failed = 0;
        receipt["source_retained"] = serde_json::Value::Null;
        assert!(
            RequestedVerificationDeferral::from_receipt(&receipt, &stats, source, output).is_none()
        );
    }

    #[test]
    fn fast_img_result_history_binds_current_run_and_rejects_count_conflicts() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path())
            .unwrap()
            .for_run()
            .unwrap();
        let stats = ProcessorStats {
            failed: 1,
            unprocessed: Some(3),
            exit_code: 2,
            reported: [true; 4],
            ..ProcessorStats::default()
        };
        let payload = serde_json::json!({
            "schema_version":1,"succeeded":0,"failed":1,"skipped":0,"ignored":0,"unprocessed":3,
            "photos_verified":3,"original_delivery":{"photos_verified":2,"source_cleanup_confirmed":0},
            "photos_delivery_deferred":true,"source_directory":"/fixture/source","output_directory":"/fixture/output"
        });
        let line = format!("MFB_FAST_IMG_RESULT={payload}");
        assert!(
            session
                .record_fast_img_result(&line, &stats)
                .unwrap()
                .is_some()
        );
        let receipts = history_payloads(&session, "MFB_HISTORY_FAST_IMG_RESULT");
        assert_eq!(receipts.len(), 1);
        assert_eq!(receipts[0]["run_id"].as_str(), session.run_id());
        assert_eq!(receipts[0]["photos_delivery_deferred"], true);
        let mut wrong_original = payload.clone();
        wrong_original["original_delivery"]["source_cleanup_confirmed"] = serde_json::json!(1);
        let mut wrong = payload;
        wrong["unprocessed"] = serde_json::json!(4);
        for invalid in [
            format!("MFB_FAST_IMG_RESULT={wrong}"),
            format!("MFB_FAST_IMG_RESULT={wrong_original}"),
            format!("{line}\n{line}"),
            "MFB_FAST_IMG_RESULT={}".into(),
            format!("ERR: {line}"),
        ] {
            assert!(session.record_fast_img_result(&invalid, &stats).is_err());
        }
        assert_eq!(
            history_payloads(&session, "MFB_HISTORY_FAST_IMG_RESULT").len(),
            1
        );
    }

    #[test]
    fn saved_photos_inspection_distinguishes_missing_identifiers() {
        let missing = foundation::unified_error::UnifiedError::from(anyhow::Error::new(
            foundation::fast_img::MissingPhotosIdentifiers {
                requested: 3,
                missing: 1,
            },
        ));
        let error = saved_photos_inspection::<()>(Err(anyhow::Error::new(missing))).unwrap_err();
        assert!(
            error
                .to_string()
                .starts_with("MFB_SAVED_PHOTOS_IDENTIFIERS_MISSING:")
        );
        assert!(
            saved_photos_inspection::<()>(Err(anyhow::anyhow!("unrelated")))
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn photos_repair_stop_reaches_batch_and_history_without_inventing_counts() -> Result<()> {
        use dev::infra::process_stream::{ingest_stats_line, parse_stats_from_output};
        use foundation::unified_error::PendingPhotosRepairCleanup;

        let marker = PendingPhotosRepairCleanup::RECEIPT;
        let mut stats = parse_stats_from_output(&format!("[SCAN] 32 candidates\n{marker}"));
        stats.exit_code = 2;
        let live: serde_json::Value = serde_json::from_str(
            batch_result_line("img", &stats)
                .strip_prefix("MFB_BATCH_RESULT=")
                .unwrap(),
        )?;
        let saved = processor_history_counts(&stats, true);
        assert_eq!(live["stop_reason"], PendingPhotosRepairCleanup::REASON);
        assert_eq!(live["stop_reason"], saved["stop_reason"]);
        for field in ["succeeded", "skipped", "failed", "ignored", "unprocessed"] {
            assert!(live[field].is_null() && saved[field].is_null());
        }
        assert!(
            processor_history_counts(&stats, false)
                .get("stop_reason")
                .is_none()
        );
        let ignored = |stats: &ProcessorStats| {
            processor_history_counts(stats, true)
                .get("stop_reason")
                .is_none()
        };
        for code in [0, 1, -1] {
            assert!(ignored(&ProcessorStats {
                exit_code: code,
                ..stats.clone()
            }));
        }
        let mut contradictory = stats.clone();
        ingest_stats_line(&mut contradictory, "Failed: 4");
        assert!(ignored(&contradictory));
        ingest_stats_line(&mut stats, marker);
        assert!(ignored(&stats));
        let lookalike = parse_stats_from_output(&format!("file: {marker}"));
        assert!(ignored(&ProcessorStats {
            exit_code: 2,
            ..lookalike
        }));
        Ok(())
    }

    #[test]
    fn photos_repair_blocker_requires_consistent_delivery_evidence() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path())
            .unwrap()
            .for_run()
            .unwrap();
        let stats = ProcessorStats {
            succeeded: 3,
            failed: 1,
            exit_code: 2,
            unprocessed: Some(0),
            reported: [true; 4],
            ..ProcessorStats::default()
        };
        let mut payload = serde_json::json!({
            "schema_version": 1, "succeeded": 3, "failed": 1, "skipped": 0, "ignored": 0,
            "unprocessed": 0, "encoded": 3, "photos_verified": 3, "primary_verification_complete": true,
            "primary_cleanup_complete": false, "photos_repair_failure": "receipt_commit",
            "finalization_error": "synthetic persistence error"
        });
        let record = |report: &serde_json::Value| {
            session.record_fast_img_result(&format!("MFB_FAST_IMG_RESULT={report}"), &stats)
        };
        assert!(record(&payload).unwrap().is_some());
        for (field, value) in [
            ("primary_cleanup_complete", true.into()),
            ("photos_delivery_deferred", true.into()),
            ("photos_repair_failure", "unrecognized".into()),
            ("photos_verified", 0.into()),
        ] {
            let mut conflict = payload.clone();
            conflict[field] = value;
            assert!(record(&conflict).is_err(), "{field}");
        }
        payload
            .as_object_mut()
            .unwrap()
            .remove("photos_repair_failure");
        payload["photos_source_cleanup_stopped"] = true.into();
        assert!(record(&payload).unwrap().is_some());
        for (field, value) in [
            ("primary_verification_complete", false.into()),
            ("photos_repair_failure", "receipt_commit".into()),
            ("photos_source_cleanup_stopped", false.into()),
            ("photos_verified", 2.into()),
        ] {
            let mut conflict = payload.clone();
            conflict[field] = value;
            assert!(record(&conflict).is_err(), "{field}");
        }
        payload
            .as_object_mut()
            .unwrap()
            .remove("photos_source_cleanup_stopped");
        let mut metadata = payload.clone();
        metadata["primary_verification_complete"] = false.into();
        metadata["photos_import_activity"] = serde_json::json!({"submitted": 3, "acknowledged": 3});
        metadata["photos_final_metadata_failure"] =
            serde_json::json!({"expected": 3, "verified": 2, "failed": 1});
        assert!(record(&metadata).unwrap().is_some());
        for (field, bad) in [("verified", 3), ("expected", 4), ("failed", 0)] {
            let mut conflict = metadata.clone();
            conflict["photos_final_metadata_failure"][field] = bad.into();
            assert!(record(&conflict).is_err(), "{field}");
        }
        payload["final_photos_quarantine_observation"] =
            serde_json::json!({"affected": 2, "working_copies": 1, "photos_originals": 2});
        assert!(record(&payload).unwrap().is_some());
        payload["final_photos_quarantine_observation"]["affected"] = 4.into();
        assert!(record(&payload).is_err());
    }

    #[test]
    fn photos_identifier_blocker_requires_validated_counts_and_preserves_archive_retention() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path())
            .unwrap()
            .for_run()
            .unwrap();
        let mut stats = ProcessorStats {
            succeeded: 3,
            exit_code: 2,
            unprocessed: Some(0),
            reported: [true; 4],
            ..ProcessorStats::default()
        };
        let mut payload = serde_json::json!({
            "schema_version": 1, "succeeded": 3, "failed": 0, "skipped": 0, "ignored": 0, "unprocessed": 0,
            "photos_verified": 3, "original_delivery": {"photos_verified": 3, "source_cleanup_confirmed": 0},
            "retained_delivery_complete": true, "primary_cleanup_complete": true,
            "finalization_error": "missing Photos identifiers", "final_photos_identifiers_missing": {"requested": 3, "missing": 2}
        });
        assert!(
            session
                .record_fast_img_result(&format!("MFB_FAST_IMG_RESULT={payload}"), &stats)
                .unwrap()
                .is_some()
        );
        stats.reported[0] = false;
        assert!(
            session
                .record_fast_img_result(&format!("MFB_FAST_IMG_RESULT={payload}"), &stats)
                .is_err()
        );
        let records = history_payloads(&session, "MFB_HISTORY_FAST_IMG_RESULT");
        assert_eq!(records.len(), 1);
        assert_eq!(records[0]["final_photos_identifiers_missing"]["missing"], 2);
        stats.reported[0] = true;
        payload["final_photos_identifiers_missing"]["missing"] = 4.into();
        assert!(
            session
                .record_fast_img_result(&format!("MFB_FAST_IMG_RESULT={payload}"), &stats)
                .is_err()
        );
        assert_eq!(
            history_payloads(&session, "MFB_HISTORY_FAST_IMG_RESULT").len(),
            1
        );
    }

    #[test]
    fn photos_empty_delivery_requires_complete_preflight_skips() -> Result<()> {
        let mut plan = Args::try_parse_from(["pemia", "--mode", "videos"])?;
        plan.delete_source = true;
        let mut scan = ContentScan {
            vid_count: 2,
            excluded_regular_count: 3,
            probe_failures: 1,
            ..Default::default()
        };
        let mut summary = PipelineSummary::default();
        summary.add_video_stats(&ProcessorStats {
            skipped: 2,
            failed: 0,
            ..ProcessorStats::prelaunch_rejection()
        });
        let outcome = InputWorkerOutcome::NoConversion;
        assert!(!only_preflight_movie_skips(&plan, &scan, outcome, &summary));
        summary.add_video_stats(&ProcessorStats {
            ignored: 3,
            failed: 1,
            ..ProcessorStats::prelaunch_rejection()
        });
        assert!(only_preflight_movie_skips(&plan, &scan, outcome, &summary));
        assert!(!only_preflight_movie_skips(
            &plan,
            &scan,
            InputWorkerOutcome::ReportedConversion,
            &summary
        ));
        plan.resume = true;
        assert!(!only_preflight_movie_skips(&plan, &scan, outcome, &summary));
        plan.resume = false;
        scan.vid_count += 1;
        assert!(!only_preflight_movie_skips(&plan, &scan, outcome, &summary));
        scan.vid_count -= 1;
        summary.vid.only_prelaunch_rejections = false;
        assert!(!only_preflight_movie_skips(&plan, &scan, outcome, &summary));
        Ok(())
    }

    #[test]
    fn advanced_photos_fully_excluded_scan_records_zero_without_creating_output() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        let root = tempfile::tempdir()?;
        let session = AppSession::start_in(root.path())?.for_run()?;
        let _photos = foundation::common_utils::EnvGuard::set("PEMIA_ADVANCED_PHOTOS", "1");
        let _exclusive =
            foundation::common_utils::EnvGuard::set("PEMIA_ADVANCED_EXCLUDE_REGULAR", "1");
        let mut args = apply_mode_overrides(Args::try_parse_from(["pemia", "--images-only"])?);
        let input = root.path().join("input");
        let output = root.path().join("unused");
        fs::create_dir(&input)?;
        let original = input.join("regular.jpeg");
        fs::write(&original, b"\xff\xd8\xff\xe0synthetic")?;
        args.inputs = vec![input];
        args.output = Some(output.clone());
        args.delete_source = true;
        let plans = [args];
        let scans = scan_standard_inputs(&plans, Some(&session), false)?;
        assert!(excluded_entire_input(&plans[0], &scans[0]));
        let finish = |outcome| {
            finish_standard_workers(
                root.path(),
                Some(&session),
                &plans,
                &scans,
                &[outcome],
                &mut PipelineSummary::default(),
                BatchErrorMode::LogAndContinue,
            )
        };
        assert!(finish(InputWorkerOutcome::ReportedConversion).is_err());
        assert!(history_payloads(&session, "PEMIA_ADVANCED_PHOTOS_DELIVERY").is_empty());
        finish(InputWorkerOutcome::NoConversion)?;
        let receipts = history_payloads(&session, "PEMIA_ADVANCED_PHOTOS_DELIVERY");
        assert_eq!(receipts.len(), 1);
        let receipt = &receipts[0];
        assert_eq!(receipt["photos_verified"], 0);
        assert_eq!(receipt["source_deleted"], 0);
        assert_eq!(receipt["photos_import_activity"]["submitted"], 0);
        assert!(!output.exists() && original.exists());
        Ok(())
    }

    #[test]
    fn advanced_history_persists_policy_and_accepts_verified_photos_receipt() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        let root = tempfile::tempdir()?;
        let session = AppSession::start_in(root.path())?;
        let _photos = foundation::common_utils::EnvGuard::set("PEMIA_ADVANCED_PHOTOS", "1");
        let mut args = apply_mode_overrides(Args::try_parse_from(["pemia", "--images-only"])?);
        args.inputs = vec![root.path().join("synthetic")];
        args.output = Some(root.path().join("staged"));
        run_with_history(&args, Some(&session), || {
            session.append_history_event("PEMIA_ADVANCED_PHOTOS_DELIVERY", serde_json::json!({
                "schema_version": 1, "selected_input": args.inputs[0], "output_path": args.output,
                "photos_verified": 1, "source_deleted": 0, "delete_requested": false
            }))
        })?;
        let context = &history_payloads(&session, "MFB_HISTORY_CONTEXT")[0];
        assert_eq!(
            context["advanced_policy"]["processing"]["allow_lossy"],
            false
        );
        assert_eq!(context["advanced_photos"], true);
        assert_eq!(
            history_payloads(&session, "PEMIA_ADVANCED_PHOTOS_DELIVERY")[0]["photos_verified"],
            1
        );
        assert_eq!(
            history_payloads(&session, "MFB_HISTORY_FINISHED")[0]["outcome"],
            "completed"
        );
        Ok(())
    }

    #[test]
    fn history_preserves_escaped_context_and_separate_run_outcomes() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let mut args = Args::try_parse_from(["mfb", "--mode", "collect"]).unwrap();
        args.inputs = vec![PathBuf::from("/tmp/source with spaces\nsecond line")];
        args.output = Some(PathBuf::from("/tmp/output \"quoted\""));
        args.backup = Some(PathBuf::from("/tmp/backup"));
        run_with_history(&args, Some(&session), || Ok(())).unwrap();
        let error = run_with_history(&args, Some(&session), || {
            bail!("synthetic processing failure")
        })
        .unwrap_err();
        assert_eq!(error.to_string(), "synthetic processing failure");
        let log = fs::read_to_string(session.session_log()).unwrap();
        let outcomes: Vec<_> = log
            .lines()
            .filter_map(|line| {
                line.split_once("Processing outcome: ")
                    .map(|(_, outcome)| outcome)
            })
            .collect();
        assert_eq!(outcomes, ["completed.", "failed."]);
        let contexts = history_payloads(&session, "MFB_HISTORY_CONTEXT");
        assert_eq!(contexts.len(), 2);
        assert_eq!(
            contexts[0]["inputs"][0],
            "/tmp/source with spaces\nsecond line"
        );
        assert_eq!(contexts[0]["output"], "/tmp/output \"quoted\"");
        assert_eq!(contexts[0]["backup"], "/tmp/backup");
        assert_eq!(contexts[0]["mode"], "collect");
        let outcomes = history_payloads(&session, "MFB_HISTORY_FINISHED");
        assert_eq!(outcomes.len(), 2);
        assert_eq!(outcomes[0]["outcome"], "completed");
        assert!(outcomes[0]["error"].is_null());
        assert_eq!(outcomes[1]["outcome"], "failed");
        assert_eq!(outcomes[1]["error"], "synthetic processing failure");
        args.inputs = vec![PathBuf::from("synthetic-relative-input")];
        args.output = Some(PathBuf::from("synthetic-relative-output"));
        run_with_history(&args, Some(&session), || Ok(())).unwrap();
        let context = history_payloads(&session, "MFB_HISTORY_CONTEXT")
            .pop()
            .unwrap();
        assert_eq!(
            context["inputs"][0],
            serde_json::to_value(
                std::env::current_dir()
                    .unwrap()
                    .join("synthetic-relative-input")
            )
            .unwrap()
        );
        assert_eq!(
            context["output"],
            serde_json::to_value(
                std::env::current_dir()
                    .unwrap()
                    .join("synthetic-relative-output")
            )
            .unwrap()
        );
        let verify = dev::infra::drag_drop::VerifyOutcome {
            integrity_summary: Some(dev::infra::drag_drop::IntegritySummaryMachine {
                has_warnings: false,
                issue_count: 0,
                source_count: 1,
                optimized_count: 1,
                skipped_count: 0,
                failed_count: 0,
                source_remaining_count: 1,
                verified_deleted_count: 0,
                count_status: Some("MATCH".to_owned()),
                retained_local_aae: None,
            }),
            ..Default::default()
        };
        session
            .record_history_verification(
                &verify,
                &args.inputs[0],
                args.output.as_deref().unwrap(),
                None,
            )
            .unwrap();
        let receipt = history_payloads(&session, "MFB_HISTORY_VERIFICATION")
            .pop()
            .unwrap();
        assert_eq!(receipt["source_path"], context["inputs"][0]);
        assert_eq!(receipt["output_path"], context["output"]);
        assert_eq!(receipt["optimized_count"], 1);
    }

    #[test]
    fn fast_img_persists_verification_before_cleanup_and_keeps_it_on_receipt_failure() -> Result<()>
    {
        let fixture = tempfile::tempdir()?;
        let source = fixture.path().join("synthetic-source");
        let output = fixture.path().join("synthetic-working-copy");
        fs::create_dir(&source)?;
        fs::create_dir(&output)?;
        let retained = source.join("unconverted.jpg");
        fs::write(&retained, b"synthetic retained bytes")?;
        let working_file = output.join("working.jxl");
        let mut args = Args::try_parse_from([
            "mfb",
            "--mode",
            "fast-img",
            "--shortest-path",
            source.to_str().context("synthetic source path")?,
        ])?;
        args.output = Some(output.clone());

        for (blocked, warnings, expected, removed) in [
            (
                "MFB_HISTORY_VERIFICATION=",
                false,
                "save independent verification",
                false,
            ),
            (
                "MFB_HISTORY_OUTPUT_CLEANUP=",
                false,
                "save output cleanup outcome",
                true,
            ),
            ("", true, "run reported verification warnings", false),
            (
                "",
                false,
                "fresh Photos/output cleanup verification failed",
                false,
            ),
        ] {
            fs::write(&working_file, b"synthetic working bytes")?;
            let session = AppSession::start_in(fixture.path())?.for_run()?;
            let database = rusqlite::Connection::open(
                session
                    .log_dir()
                    .join(dev::infra::history_store::HISTORY_DATABASE),
            )?;
            database.execute_batch(&format!(
                "CREATE TRIGGER reject_selected BEFORE INSERT ON history_events
                 WHEN NEW.event LIKE '{blocked}%' AND '{blocked}' != ''
                 BEGIN SELECT RAISE(ABORT, 'synthetic receipt failure'); END;"
            ))?;
            let verify = dev::infra::drag_drop::VerifyOutcome {
                warnings: Some(warnings),
                issue_count: usize::from(warnings),
                integrity_summary: Some(dev::infra::drag_drop::IntegritySummaryMachine {
                    has_warnings: warnings,
                    issue_count: usize::from(warnings),
                    source_count: 2,
                    optimized_count: 1,
                    skipped_count: 0,
                    failed_count: 1,
                    source_remaining_count: 1,
                    verified_deleted_count: 1,
                    count_status: (!warnings).then(|| "EXPLAINED".to_owned()),
                    retained_local_aae: None,
                }),
            };
            let called = AtomicBool::new(false);
            let error = run_with_history(&args, Some(&session), || {
                record_fast_img_verification_before_cleanup(
                    &session,
                    &verify,
                    &source,
                    &output,
                    Some(1),
                    None,
                    || {
                        called.store(true, Ordering::Relaxed);
                        assert_eq!(
                            history_payloads(&session, "MFB_HISTORY_VERIFICATION").len(),
                            1
                        );
                        let mut receipt = OutputCleanupReceipt::retained_local_companions(&output);
                        if warnings {
                            receipt = OutputCleanupReceipt::verification_blocked(&output);
                        } else if blocked.is_empty() {
                            receipt.outcome = OutputCleanupOutcome::Failed;
                            receipt.error = Some("synthetic current custody rejection".into());
                        } else {
                            fs::remove_file(&working_file)?;
                            receipt.outcome = OutputCleanupOutcome::Removed;
                            receipt.removed_files = Some(1);
                            receipt.residual_inventory = None;
                        }
                        Ok(receipt)
                    },
                )?;
                bail!("run reported verification warnings")
            })
            .unwrap_err();
            assert!(format!("{error:#}").contains(expected));
            assert_eq!(working_file.is_file(), !removed);
            assert_eq!(fs::read(&retained)?, b"synthetic retained bytes");
            let terminal = history_payloads(&session, "MFB_HISTORY_FINISHED");
            assert_eq!(terminal.len(), 1);
            assert_eq!(terminal[0]["outcome"], "failed");
            let proofs = history_payloads(&session, "MFB_HISTORY_VERIFICATION");
            let cleanups = history_payloads(&session, "MFB_HISTORY_OUTPUT_CLEANUP");
            if blocked == "MFB_HISTORY_VERIFICATION=" {
                assert!(!called.load(Ordering::Relaxed));
                assert!(proofs.is_empty() && cleanups.is_empty());
            } else {
                assert!(called.load(Ordering::Relaxed));
                let [proof] = proofs.as_slice() else {
                    bail!("expected one independent verifier receipt");
                };
                assert_eq!(proof["run_id"], terminal[0]["run_id"]);
                assert_eq!(proof["source_path"], serde_json::to_value(&source)?);
                assert_eq!(proof["output_path"], serde_json::to_value(&output)?);
                if warnings {
                    assert_eq!(proof["has_warnings"], true);
                    assert!(proof["failed_sources_verified"].is_null());
                    assert_eq!(cleanups.len(), 1);
                    assert_eq!(cleanups[0]["outcome"], "verification_blocked");
                } else {
                    assert_eq!(proof["count_status"], "EXPLAINED");
                    assert_eq!(proof["failed_sources_verified"], 1);
                    if blocked.is_empty() {
                        assert_eq!(cleanups.len(), 1);
                        assert_eq!(cleanups[0]["outcome"], "failed");
                        assert_eq!(cleanups[0]["error"], "synthetic current custody rejection");
                    } else {
                        assert!(cleanups.is_empty());
                    }
                }
            }
            database.execute_batch("DROP TRIGGER reject_selected;")?;
        }
        Ok(())
    }

    #[test]
    fn independent_sessions_do_not_share_history_or_logs() {
        let temp = tempfile::tempdir().unwrap();
        let first = AppSession::start_in(temp.path()).unwrap();
        let second = AppSession::start_in(temp.path()).unwrap();
        assert_ne!(first.stamp(), second.stamp());
        let args = Args::try_parse_from(["mfb", "/tmp/synthetic source"]).unwrap();
        run_with_history(&args, Some(&first), || Ok(())).unwrap();
        run_with_history(&args, Some(&second), || bail!("second failed")).unwrap_err();
        assert_eq!(
            history_payloads(&first, "MFB_HISTORY_FINISHED")[0]["outcome"],
            "completed"
        );
        assert_eq!(
            history_payloads(&second, "MFB_HISTORY_FINISHED")[0]["outcome"],
            "failed"
        );
    }

    #[test]
    fn history_retains_primary_error_when_terminal_audit_write_fails() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let args = Args::try_parse_from(["mfb", "/tmp/source"]).unwrap();
        let error = run_with_history(&args, Some(&session), || {
            let database = session
                .log_dir()
                .join(dev::infra::history_store::HISTORY_DATABASE);
            fs::remove_file(&database)?;
            fs::create_dir(&database)?;
            bail!("primary processing failure")
        })
        .unwrap_err();
        assert_eq!(error.to_string(), "primary processing failure");
    }

    #[cfg(unix)]
    #[test]
    fn history_invalid_utf8_paths_fail_explicitly_without_panicking() {
        use std::os::unix::ffi::OsStringExt;
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let mut args = Args::try_parse_from(["mfb", "/tmp/source"]).unwrap();
        args.inputs = vec![PathBuf::from(std::ffi::OsString::from_vec(
            b"/tmp/invalid\xff".to_vec(),
        ))];
        let called = AtomicBool::new(false);
        let error = run_with_history(&args, Some(&session), || {
            called.store(true, Ordering::Relaxed);
            Ok(())
        })
        .unwrap_err();
        assert!(error.to_string().contains("encode history input paths"));
        assert!(!called.load(Ordering::Relaxed));
        let outcomes = history_payloads(&session, "MFB_HISTORY_FINISHED");
        assert_eq!(outcomes[0]["outcome"], "failed");
        assert!(
            outcomes[0]["error"]
                .as_str()
                .unwrap()
                .contains("encode history input paths")
        );
    }

    #[test]
    fn history_requires_context_and_terminal_audit_writes() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let args = Args::try_parse_from(["mfb", "/tmp/source"]).unwrap();
        let called = AtomicBool::new(false);
        let database = session
            .log_dir()
            .join(dev::infra::history_store::HISTORY_DATABASE);
        // Session startup already registered artifacts in this disposable DB.
        // Replace that file with a directory to reach the intended write failure.
        fs::remove_file(&database).unwrap();
        fs::create_dir(&database).unwrap();
        assert!(
            run_with_history(&args, Some(&session), || {
                called.store(true, Ordering::Relaxed);
                Ok(())
            })
            .is_err()
        );
        assert!(!called.load(Ordering::Relaxed));
        fs::remove_dir(&database).unwrap();
        assert!(
            run_with_history(&args, Some(&session), || {
                fs::remove_file(&database)?;
                fs::create_dir(&database)?;
                Ok(())
            })
            .unwrap_err()
            .to_string()
            .contains("write history terminal outcome")
        );
    }

    #[test]
    fn history_summary_keeps_unknown_counts_and_integrity_separate() {
        let mut summary = PipelineSummary::default();
        summary.add_image_stats(&ProcessorStats {
            succeeded: 7,
            failed: 1,
            reported: [true, false, true, true],
            ..ProcessorStats::default()
        });
        let payload = history_summary_payload(&summary);
        assert_eq!(payload["count_scope"], "processor_outcomes");
        assert_eq!(payload["img"]["succeeded"], 7);
        assert!(payload["img"]["skipped"].is_null());
        assert_eq!(payload["img"]["failed"], 1);
        assert!(payload["img"]["unprocessed"].is_null());
        assert_eq!(payload["vid"]["active"], false);
        assert!(payload["vid"]["succeeded"].is_null());
        assert!(payload["vid"]["exit_code"].is_null());
        assert!(payload["integrity"]["state"].is_null());
        assert!(payload["integrity"]["issue_count"].is_null());
        assert!(payload["size"].is_null());
        summary.fast_img_session_source_bytes = Some(1_000);
        assert!(history_summary_payload(&summary)["size"].is_null());
        summary.fast_img_session_converted = Some(0);
        assert!(history_summary_payload(&summary)["size"].is_null());
        summary.fast_img_session_converted = Some(1);
        let payload = history_summary_payload(&summary);
        assert_eq!(payload["size"]["scope"], "fast_img_converted_this_run");
        assert_eq!(payload["size"]["input_bytes"], 1_000);
        assert!(payload["size"]["output_bytes"].is_null());
        summary.fast_img_session_output_bytes = Some(1_200);
        let payload = history_summary_payload(&summary);
        assert_eq!(payload["size"]["output_bytes"], 1_200);
        summary.img.converted_bytes = Some(ProcessorByteTotals {
            input_bytes: Some(1_000),
            output_bytes: None,
        });
        assert!(history_summary_payload(&summary)["size"]["output_bytes"].is_null());
        summary.img.converted_bytes_invalid = true;
        let invalid = history_summary_payload(&summary);
        assert!(invalid["size"].is_null());
        assert_eq!(invalid["size_invalid"], true);
        summary.integrity_state = Some("WARNINGS");
        summary.integrity_issue_count = 4;
        let payload = history_summary_payload(&summary);
        assert_eq!(payload["img"]["succeeded"], 7);
        assert_eq!(payload["integrity"]["issue_count"], 4);
        for (status, expected) in [(-1, None), (0, Some(0)), (130, Some(130))] {
            summary.img.exit_code = status;
            assert_eq!(
                history_summary_payload(&summary)["img"]["exit_code"],
                serde_json::json!(expected)
            );
            let line = batch_result_line("img", &summary.img);
            let live: serde_json::Value =
                serde_json::from_str(line.strip_prefix("MFB_BATCH_RESULT=").unwrap()).unwrap();
            assert_eq!(live["exit_code"], serde_json::json!(expected));
        }
        summary.img.succeeded = usize::MAX;
        assert!(history_summary_payload(&summary)["img"]["succeeded"].is_null());
    }

    #[test]
    fn history_output_boundary_excludes_previous_run_retained_files() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let mut output = dev::infra::history_store::HistoryOutputWriter::open(
            session.log_dir(),
            session.stamp(),
        )
        .unwrap();
        output
            .push_line("IMG", "[FAIL    ]   prior\u{00e9}.jpg: old failure")
            .unwrap();
        output.flush().unwrap();
        let cursor =
            dev::infra::history_store::session_output_cursor(session.log_dir(), session.stamp())
                .unwrap();
        output
            .push_line(
                "IMG",
                "[SKIP    ]   current.jpg: no gain  [SOURCE RETAINED]",
            )
            .unwrap();
        output
            .push_line(
                "IMG",
                "[FAIL    ]   nested/fixture.heic: original-media XMP delivery verification failed; source and sidecar retained",
            )
            .unwrap();
        output
            .push_line(
                "IMG",
                "[FAIL    ]   nested/gate.jpg: Gate 1 rejected this asset; batch check details: Bad IFD1 directory",
            )
            .unwrap();
        output.flush().unwrap();
        let current = dev::infra::history_store::read_session_output_since(
            session.log_dir(),
            session.stamp(),
            cursor,
        )
        .unwrap();
        assert_eq!(
            fast_img_retained_file_names(&current),
            vec![
                ("current.jpg: no gain".to_owned(), "skipped".to_owned()),
                (
                    "nested/fixture.heic: original-media XMP delivery verification failed; source and sidecar retained".to_owned(),
                    "failed".to_owned(),
                ),
                (
                    "nested/gate.jpg: Gate 1 rejected this asset; batch check details: Bad IFD1 directory".to_owned(),
                    "failed".to_owned(),
                ),
            ]
        );
        assert!(!current.contains("prior"));
    }

    #[test]
    fn ordinary_history_bytes_cover_all_active_workers_without_inventing_totals() {
        let measured = ProcessorStats {
            succeeded: 1,
            reported: [true; 4],
            converted_bytes: Some(ProcessorByteTotals {
                input_bytes: Some(1000),
                output_bytes: Some(1200),
            }),
            ..ProcessorStats::default()
        };
        let mut summary = PipelineSummary::default();
        summary.add_video_stats(&measured);
        let payload = history_summary_payload(&summary);
        assert_eq!(payload["size"]["scope"], "converted_this_run");
        assert_eq!(payload["size"]["input_bytes"], 1000);
        assert_eq!(payload["size"]["output_bytes"], 1200);
        summary.add_image_stats(&measured);
        assert_eq!(
            history_summary_payload(&summary)["size"]["input_bytes"],
            2000
        );
        summary.add_image_stats(&ProcessorStats::default());
        let partial = history_summary_payload(&summary);
        assert!(partial["size"]["input_bytes"].is_null());
        assert!(partial["size"]["output_bytes"].is_null());
        assert_eq!(partial["size_invalid"], false);
        summary.add_video_stats(&ProcessorStats {
            converted_bytes_invalid: true,
            ..ProcessorStats::default()
        });
        let invalid = history_summary_payload(&summary);
        assert_eq!(invalid["size_invalid"], true);
        assert!(invalid["size"].is_null());
        assert_eq!(invalid["vid"]["active"], true);
    }

    #[cfg(unix)]
    #[test]
    fn launcher_output_is_sqlite_only_and_write_failure_does_not_interrupt_child() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let command = LaunchCommand::from_argv(vec![
            "/bin/sh".into(), "-c".into(),
            "printf 'synthetic worker output\\nSucceeded: 1\\nFailed: 0\\nSkipped: 0\\nIgnored: 0\\nUnprocessed: 0\\nMFB_CONVERTED_BYTES={\"schema_version\":1,\"scope\":\"converted_this_run\",\"input_bytes\":1000,\"output_bytes\":1200}\\n'".into(),
        ]).unwrap();
        let stats = command
            .run_collecting(false, Some(&session), false)
            .unwrap();
        assert_eq!(stats.succeeded, 1);
        assert!(stats.counts_complete());
        assert_eq!(
            stats.converted_bytes,
            Some(ProcessorByteTotals {
                input_bytes: Some(1000),
                output_bytes: Some(1200)
            })
        );
        assert!(!stats.converted_bytes_invalid);
        let text = dev::infra::history_store::read_session_output_since(
            session.log_dir(),
            session.stamp(),
            0,
        )
        .unwrap();
        assert!(text.contains("synthetic worker output"));
        assert!(text.contains("MFB_CONVERTED_BYTES="));
        for path in [session.session_log(), session.verbose_log()] {
            assert!(
                !fs::read_to_string(path)
                    .unwrap()
                    .lines()
                    .any(|line| line == "synthetic worker output" || line == "Succeeded: 1")
            );
        }
        let database = rusqlite::Connection::open(
            session
                .log_dir()
                .join(dev::infra::history_store::HISTORY_DATABASE),
        )
        .unwrap();
        database.execute_batch("CREATE TRIGGER reject_output BEFORE INSERT ON history_output BEGIN SELECT RAISE(ABORT, 'synthetic output failure'); END;").unwrap();
        let finished = temp.path().join("child_finished");
        let child = LaunchCommand::from_argv(vec![
            "/bin/sh".into(), "-c".into(),
            "printf 'MFB_HISTORY_CONFIG={}\\n'; i=0; while [ $i -lt 140 ]; do printf 'synthetic failure test\\n'; i=$((i+1)); done; printf done > \"$1\"".into(),
            "test".into(), finished.to_str().unwrap().into(),
        ]).unwrap();
        let error = child
            .run_collecting(false, Some(&session), false)
            .unwrap_err();
        assert!(format!("{error:#}").contains("synthetic output failure"));
        assert!(format!("{error:#}").contains("child configuration marker failed"));
        let collected = error.downcast_ref::<CollectedChildError>().unwrap();
        assert_eq!(collected.stats.exit_code, 0);
        assert_eq!(fs::read_to_string(finished).unwrap(), "done");
    }

    #[cfg(unix)]
    #[test]
    fn launcher_records_one_child_config_per_invocation_and_passes_session_id() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let program = temp.path().join("img");
        symlink("/bin/sh", &program).unwrap();
        let receipt = temp.path().join("session_id");
        let marker = format!("MFB_HISTORY_CONFIG={}", synthetic_config_marker("img"));
        let progress = "MFB_PROGRESS={\"schema_version\":1,\"stage_id\":\"synthetic-1\",\"stage\":\"image_processing\",\"processed\":1,\"total\":1,\"state\":\"finished\"}";
        let command = LaunchCommand::from_argv(vec![
            program.to_string_lossy().into_owned(),
            "-c".into(),
            "printf '%s\\n' \"$1\" \"$3\"; printf 'Succeeded: 1\\nFailed: 0\\nSkipped: 0\\nIgnored: 0\\nUnprocessed: 0\\n'; printf '%s' \"$MFB_SESSION_ID\" > \"$2\"".into(),
            "test".into(),
            marker,
            receipt.to_string_lossy().into_owned(),
            progress.to_owned(),
        ])
        .unwrap();
        for expected in 1..=2 {
            let stats = command
                .run_collecting(false, Some(&session), false)
                .unwrap();
            assert_eq!(stats.succeeded, 1);
            assert_eq!(
                history_payloads(&session, "MFB_HISTORY_CONFIG").len(),
                expected
            );
        }
        assert_eq!(fs::read_to_string(receipt).unwrap(), session.stamp());
        let recorded = history_payloads(&session, "MFB_HISTORY_CONFIG");
        let invocations = history_payloads(&session, "MFB_HISTORY_INVOCATION");
        assert_eq!(invocations.len(), 2);
        assert_ne!(
            invocations[0]["invocation_id"],
            invocations[1]["invocation_id"]
        );
        for (invocation, config) in invocations.iter().zip(&recorded) {
            assert_eq!(invocation["state"], "launch_requested");
            assert_eq!(invocation["pipeline"], "img");
            assert_eq!(
                invocation["program_path"],
                serde_json::to_value(std::path::absolute(&program).unwrap()).unwrap()
            );
            assert_eq!(
                invocation["arguments"],
                serde_json::to_value(&command.args).unwrap()
            );
            assert_eq!(
                invocation["binary"]["bytes"],
                fs::metadata(&program).unwrap().len()
            );
            assert_eq!(invocation["binary"]["blake3"].as_str().unwrap().len(), 64);
            assert_eq!(config["invocation_id"], invocation["invocation_id"]);
        }
        assert_eq!(recorded[0]["pipeline"], "img");
        assert_eq!(recorded[0]["config"]["vid"]["codec"], "hevc");
        let worker_output = dev::infra::history_store::read_session_output_since(
            session.log_dir(),
            session.stamp(),
            0,
        )
        .unwrap();
        assert!(!worker_output.contains("MFB_HISTORY_CONFIG="));
        assert_eq!(
            worker_output
                .lines()
                .filter(|line| *line == progress)
                .count(),
            2
        );
    }

    #[cfg(unix)]
    #[test]
    fn worker_launch_observations_preserve_exact_arguments_unknowns_and_dry_run() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let mut command = LaunchCommand::from_argv(vec![
            "sh".into(),
            "-c".into(),
            "printf '%s\\n' \"$1\"".into(),
            "test".into(),
            "Unicode 界面 with spaces\nnext line".into(),
        ])
        .unwrap();
        command.env_overrides = vec![("PATH".into(), Some("/bin:/usr/bin".into()))];
        let observation = command.invocation(&session).unwrap();
        assert_eq!(
            observation.arguments[3],
            "Unicode 界面 with spaces\nnext line"
        );
        assert_eq!(observation.program_path, Some(PathBuf::from("/bin/sh")));
        assert!(observation.binary.blake3.is_some());
        let unknown = BinaryObservation::observe(Some(&temp.path().join("unreadable-or-missing")));
        assert!(unknown.bytes.is_none() && unknown.blake3.is_none());
        assert!(unknown.diagnostic.is_some());
        command.env_overrides = vec![("PATH".into(), None)];
        assert!(command.invocation(&session).unwrap().program_path.is_none());
        assert!(
            command
                .invocation(&session)
                .unwrap()
                .binary
                .diagnostic
                .is_some()
        );
        let database_path = session
            .log_dir()
            .join(dev::infra::history_store::HISTORY_DATABASE);
        let history_snapshot = || {
            let database = rusqlite::Connection::open_with_flags(
                &database_path,
                rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
            )
            .unwrap();
            [
                "SELECT session_id,updated_at FROM history_sessions ORDER BY session_id",
                "SELECT sequence,session_id,ts,event FROM history_events ORDER BY sequence",
                "SELECT sequence,session_id,ts,pipeline,line FROM history_output ORDER BY sequence",
                "SELECT session_id,owner_pid,artifacts_json FROM history_session_ownership_v1 ORDER BY session_id",
            ].into_iter().map(|sql| {
                let mut statement = database.prepare(sql).unwrap();
                let columns = statement.column_count();
                statement.query_map([], |row| {
                    (0..columns).map(|column| row.get::<_, rusqlite::types::Value>(column))
                        .collect::<rusqlite::Result<Vec<_>>>()
                }).unwrap().collect::<rusqlite::Result<Vec<_>>>().unwrap()
            }).collect::<Vec<_>>()
        };
        let before = history_snapshot();
        assert_eq!(
            before.iter().map(Vec::len).collect::<Vec<_>>(),
            [1, 0, 0, 1]
        );
        command.run_collecting(true, Some(&session), false).unwrap();
        assert_eq!(
            history_snapshot(),
            before,
            "dry-run must not persist worker observations or output"
        );
        command.args = vec!["too many".into(); INVOCATION_MAX_ARGUMENTS + 1];
        assert!(command.invocation(&session).is_err());
        command.args = vec!["x".repeat(INVOCATION_MAX_ARGUMENT_BYTES + 1)];
        assert!(command.invocation(&session).is_err());
        command.args = vec!["invalid\0argument".into()];
        assert!(command.invocation(&session).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn worker_invocation_persistence_failure_drains_child_and_preserves_counts() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        drop(
            dev::infra::history_store::HistoryOutputWriter::open(
                session.log_dir(),
                session.stamp(),
            )
            .unwrap(),
        );
        let database = rusqlite::Connection::open(
            session
                .log_dir()
                .join(dev::infra::history_store::HISTORY_DATABASE),
        )
        .unwrap();
        database.execute_batch("CREATE TRIGGER reject_invocation BEFORE INSERT ON history_events WHEN NEW.event LIKE 'MFB_HISTORY_INVOCATION=%' BEGIN SELECT RAISE(ABORT, 'synthetic invocation failure'); END;").unwrap();
        let completed = temp.path().join("child_completed");
        let command = LaunchCommand::from_argv(vec!["/bin/sh".into(), "-c".into(),
            "printf 'Succeeded: 3\\nFailed: 1\\nSkipped: 0\\nIgnored: 0\\nUnprocessed: 0\\n'; printf 'tail drained\\n'; printf done > \"$1\"; exit 7".into(),
            "test".into(), completed.to_str().unwrap().into()]).unwrap();
        let error = command
            .run_collecting(false, Some(&session), false)
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("synthetic invocation failure"),
            "unexpected invocation persistence error: {error:#}"
        );
        let collected = error.downcast_ref::<CollectedChildError>().unwrap();
        assert_eq!(collected.stats.succeeded, 3);
        assert_eq!(collected.stats.failed, 1);
        assert_eq!(collected.stats.exit_code, 7);
        assert_eq!(fs::read_to_string(completed).unwrap(), "done");
        assert!(
            dev::infra::history_store::read_session_output_since(
                session.log_dir(),
                session.stamp(),
                0
            )
            .unwrap()
            .contains("tail drained")
        );
    }

    #[cfg(unix)]
    #[test]
    fn duplicate_child_config_fails_after_draining_child_output() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let program = temp.path().join("vid");
        symlink("/bin/sh", &program).unwrap();
        let finished = temp.path().join("child_finished");
        let marker = format!("MFB_HISTORY_CONFIG={}", synthetic_config_marker("vid"));
        let child = LaunchCommand::from_argv(vec![
            program.to_string_lossy().into_owned(),
            "-c".into(),
            "printf '%s\\n' \"$1\" \"$1\"; printf 'Succeeded: 3\\nFailed: 1\\nSkipped: 0\\nIgnored: 0\\nUnprocessed: 0\\ntail persisted\\n'; printf done > \"$2\"; exit 7".into(),
            "test".into(),
            marker,
            finished.to_string_lossy().into_owned(),
        ])
        .unwrap();
        let error = child
            .run_collecting(false, Some(&session), false)
            .unwrap_err();
        assert!(format!("{error:#}").contains("duplicate child config marker"));
        let collected = error.downcast_ref::<CollectedChildError>().unwrap();
        assert_eq!(collected.stats.succeeded, 3);
        assert_eq!(collected.stats.failed, 1);
        assert_eq!(collected.stats.exit_code, 7);
        assert_eq!(fs::read_to_string(finished).unwrap(), "done");
        assert_eq!(history_payloads(&session, "MFB_HISTORY_CONFIG").len(), 1);
        let output = dev::infra::history_store::read_session_output_since(
            session.log_dir(),
            session.stamp(),
            0,
        )
        .unwrap();
        assert!(output.contains("tail persisted"));
    }

    #[cfg(unix)]
    #[test]
    fn invalid_child_config_preserves_collected_counts_and_tail() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let program = temp.path().join("img");
        symlink("/bin/sh", &program).unwrap();
        let child = LaunchCommand::from_argv(vec![
            program.to_string_lossy().into_owned(),
            "-c".into(),
            "printf 'MFB_HISTORY_CONFIG={}\\nSucceeded: 2\\nFailed: 1\\nSkipped: 0\\nIgnored: 0\\nUnprocessed: 0\\nlast child line\\n'; exit 9".into(),
        ])
        .unwrap();
        let error = child
            .run_collecting(false, Some(&session), false)
            .unwrap_err();
        let collected = error.downcast_ref::<CollectedChildError>().unwrap();
        assert_eq!(collected.stats.succeeded, 2);
        assert_eq!(collected.stats.failed, 1);
        assert_eq!(collected.stats.exit_code, 9);
        assert!(
            dev::infra::history_store::read_session_output_since(
                session.log_dir(),
                session.stamp(),
                0,
            )
            .unwrap()
            .contains("last child line")
        );
    }

    fn assert_standard_worker_environment(command: &LaunchCommand) {
        let mut overrides = command
            .env_overrides
            .iter()
            .map(|(name, value)| (name.as_str(), value.as_deref()))
            .collect::<Vec<_>>();
        overrides.sort_unstable();
        assert_eq!(
            overrides,
            [
                ("PEMIA_ADVANCED_DELETE_SOURCE", None),
                ("PEMIA_ADVANCED_PHOTOS_OUTPUT", None),
                ("PEMIA_ADVANCED_RESUME", None),
                ("PEMIA_ADVANCED_SOURCE_ROOT", None),
                ("PEMIA_VERIFY_IN_PLACE_REMOVAL", None),
            ]
        );
    }

    #[test]
    #[serial]
    fn regular_img_ignores_stale_advanced_overrides_on_preview_and_resume() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        let (input, _guard) = fast_img_plan_fixture();
        for strategy in ["jxl", "avif"] {
            let mut args = apply_mode_overrides(Args::try_parse_from([
                "pemia",
                "--images-only",
                "--mode",
                "fast-img",
                "--strategy",
                strategy,
                "--img-config",
                "/synthetic/preferences.json",
                "--img-fallback-policy",
                "repair",
                "--img-tool-policy",
                "fallback",
                "--img-quality-heuristic=true",
                "--img-allow-database=true",
                input.path().to_str().context("synthetic input")?,
            ])?);
            for resume in [false, true] {
                args.resume = resume;
                validate_media_options(&args)?;
                let (command, _) =
                    fast_img_launch_command(&args, Path::new("/repo"), input.path())?;
                let preview = plan_cli_invocations(&args, Path::new("/repo"), None)?;
                assert_eq!(command.args, preview[0].args);
                for flag in [
                    "--fallback-policy",
                    "--tool-policy",
                    "--quality-heuristic",
                    "--allow-database",
                ] {
                    assert!(
                        !command.args.iter().any(|arg| arg.starts_with(flag)),
                        "{flag}"
                    );
                }
                assert!(
                    command
                        .args
                        .windows(2)
                        .any(|pair| pair == ["--config", "/synthetic/preferences.json"])
                );
            }
        }
        Ok(())
    }

    #[test]
    fn media_settings_are_typed_scoped_and_forwarded() {
        let args = apply_mode_overrides(
            Args::try_parse_from([
                "mfb",
                "--images-only",
                "--img-config",
                "/tmp/preferences.json",
                "--img-fallback-policy",
                "strict",
                "--img-tool-policy",
                "single",
                "--img-jpeg-effort-search",
                "adaptive",
                "--img-jpeg-effort",
                "11",
                "--img-quality-heuristic=false",
                "--img-allow-database=true",
                "--img-allow-size-tolerance=false",
                "--img-size-tolerance-bytes",
                "1234",
                "--img-error-mode",
                "log-and-continue",
                "/tmp/media",
            ])
            .unwrap(),
        );
        validate_media_options(&args).unwrap();
        let command =
            rust_run_command(Path::new("/repo"), "img", &args, Path::new("/tmp/media")).unwrap();
        assert!(
            command
                .args
                .windows(2)
                .any(|pair| pair == ["--size-tolerance-bytes", "1234"])
        );
        assert!(
            command
                .args
                .contains(&"--allow-size-tolerance=false".to_owned())
        );
        assert!(
            command
                .args
                .windows(2)
                .any(|pair| pair == ["--config", "/tmp/preferences.json"])
        );
        assert!(
            command
                .args
                .windows(2)
                .any(|pair| pair == ["--fallback-policy", "strict"])
        );
        assert!(
            command
                .args
                .windows(2)
                .any(|pair| pair == ["--tool-policy", "single"])
        );
        assert!(
            command
                .args
                .contains(&"--quality-heuristic=false".to_owned())
        );
        assert!(command.args.contains(&"--allow-database=true".to_owned()));
        assert!(
            command
                .args
                .windows(2)
                .any(|pair| pair == ["--error-mode", "log-and-continue"])
        );
        assert_standard_worker_environment(&command);
        let video =
            rust_run_command(Path::new("/repo"), "vid", &args, Path::new("/tmp/video")).unwrap();
        assert!(!video.args.contains(&"--config".to_owned()));
        assert_standard_worker_environment(&video);
        assert!(Args::try_parse_from(["mfb", "--img-jpeg-effort", "12", "/tmp/media"]).is_err());
        assert!(
            Args::try_parse_from(["mfb", "--img-fallback-policy", "silent", "/tmp/media"]).is_err()
        );
        assert!(Args::try_parse_from(["mfb", "--img-tool-policy", "unknown"]).is_err());
    }

    #[test]
    #[serial]
    fn fast_avif_search_speed_is_isolated_and_forwarded_exactly() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        let (input, _guard) = fast_img_plan_fixture();
        assert!(Args::try_parse_from(["mfb", "--img-avif-quality", "80"]).is_err());
        for speed in ["-1", "11"] {
            assert!(Args::try_parse_from(["mfb", "--img-avif-speed", speed]).is_err());
        }
        for speed in ["0", "10"] {
            let mut args = Args::try_parse_from([
                "mfb",
                "--mode",
                "fast-img",
                "--strategy",
                "avif",
                "--img-avif-speed",
                speed,
            ])?;
            validate_media_options(&args)?;
            let (command, _) = fast_img_launch_command(&args, Path::new("/repo"), input.path())?;
            assert!(
                command
                    .args
                    .windows(2)
                    .any(|pair| pair == ["--avif-speed", speed])
            );
            args.strategy = Some("jxl".to_owned());
            assert!(validate_media_options(&args).is_err());
            args.mode = LaunchMode::Images;
            assert!(validate_media_options(&args).is_err());
        }
        Ok(())
    }

    #[test]
    #[serial]
    fn no_delivery_requires_explicit_empty_discovery_and_unchanged_selected_file() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let source = root.join("source");
        let output = root.join("output");
        fs::create_dir(&source)?;
        let file = source.join("unsupported.txt");
        fs::write(&file, b"synthetic ignored source")?;
        let selected =
            foundation::batch::fast_img_scope::FastImgInputScope::observe_selected_file(&file)?;
        let mut stats = ProcessorStats {
            ignored: 1,
            reported: [true; 4],
            unprocessed: Some(0),
            ..Default::default()
        };
        let receipt = serde_json::json!({
            "schema_version":1, "discovery_outcome":"no_eligible_sources", "source_directory":source, "output_directory":output,
            "succeeded":0, "skipped":0, "failed":0, "unprocessed":0, "encoded":0, "photos_verified":0, "source_retained":0, "ignored":1,
            "primary_verification_complete":false, "primary_cleanup_complete":false, "photos_delivery_deferred":false,
            "retained_only_complete":false, "finalization_error":null,
        });
        let check = |receipt: &serde_json::Value, stats: &ProcessorStats| {
            fast_img_no_delivery_required(Some(receipt), stats, &source, &output, selected.as_ref())
        };
        assert!(check(&receipt, &stats)?);
        let mut missing = receipt.clone();
        missing.as_object_mut().unwrap().remove("discovery_outcome");
        assert!(!check(&missing, &stats)?);
        for (key, value) in [
            ("encoded", 1.into()),
            ("photos_verified", 1.into()),
            ("primary_cleanup_complete", true.into()),
            ("finalization_error", "incomplete".into()),
        ] {
            let mut conflicting = receipt.clone();
            conflicting[key] = value;
            assert!(check(&conflicting, &stats).is_err());
        }
        stats.reported[0] = false;
        assert!(check(&receipt, &stats).is_err());
        stats.reported[0] = true;
        stats.ignored = 0;
        let mut empty = receipt.clone();
        empty["ignored"] = 0.into();
        assert!(check(&empty, &stats).is_err());
        assert!(fast_img_no_delivery_required(
            Some(&empty),
            &stats,
            &source,
            &output,
            None
        )?);
        stats.ignored = 1;
        fs::write(&file, b"replacement")?;
        assert!(check(&receipt, &stats).is_err());
        fs::create_dir(&output)?;
        assert!(
            fast_img_no_delivery_required(Some(&receipt), &stats, &source, &output, None).is_err()
        );
        Ok(())
    }

    #[test]
    #[serial]
    fn jxl_pixel_effort_is_independent_scoped_and_forwarded() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        let (input, _guard) = fast_img_plan_fixture();
        let args = Args::try_parse_from([
            "mfb",
            "--mode",
            "images",
            "--img-jxl-effort",
            "8",
            "--img-jxl-distance",
            "0.4",
            "--img-jpeg-effort-search",
            "adaptive",
            "--img-jpeg-effort",
            "11",
        ])?;
        validate_media_options(&args)?;
        let command = rust_run_command(
            Path::new("/repo"),
            "img",
            &args,
            Path::new("/synthetic/input"),
        )?;
        assert!(
            command
                .args
                .windows(2)
                .any(|pair| pair == ["--jxl-effort", "8"])
        );
        assert!(
            command
                .args
                .windows(2)
                .any(|pair| pair == ["--jpeg-effort", "11"])
        );
        assert!(
            command
                .args
                .windows(2)
                .any(|pair| pair == ["--jxl-distance", "0.4"])
        );
        assert!(command.args.contains(&"--ultimate".to_owned()));
        let mut fast = args.clone();
        fast.mode = LaunchMode::FastImg;
        assert!(validate_media_options(&fast).is_err());
        fast.img_jxl_distance = Some(0.001);
        assert!(validate_media_options(&fast).is_err());
        fast.img_jxl_distance = None;
        fast.img_jxl_effort_search = Some(foundation::runtime_config::EffortSearch::Full);
        fast.img_jpeg_effort_search = Some(foundation::runtime_config::JpegEffortSearch::Adaptive);
        validate_media_options(&fast)?;
        let (command, _) = fast_img_launch_command(&fast, Path::new("/repo"), input.path())?;
        assert!(
            command
                .args
                .windows(2)
                .any(|pair| pair == ["--jpeg-effort-search", "adaptive"])
        );
        assert!(!command.args.contains(&"--ultimate".to_owned()));
        assert!(!command.args.contains(&"--extreme-precision".to_owned()));
        assert!(!command.args.contains(&"--jxl-distance".to_owned()));
        for expected in [["--jxl-effort", "8"], ["--jxl-effort-search", "full"]] {
            assert!(command.args.windows(2).any(|pair| pair == expected));
        }
        for mode in [LaunchMode::Images, LaunchMode::FastImg] {
            let mut full = fast.clone();
            full.mode = mode;
            full.img_jpeg_effort_search = Some(foundation::runtime_config::JpegEffortSearch::Full);
            assert!(validate_media_options(&full).is_err());
            full.img_jpeg_effort = None;
            validate_media_options(&full)?;
            let command = if full.mode == LaunchMode::FastImg {
                fast_img_launch_command(&full, Path::new("/repo"), input.path())?.0
            } else {
                rust_run_command(Path::new("/repo"), "img", &full, input.path())?
            };
            assert!(
                command
                    .args
                    .windows(2)
                    .any(|pair| pair == ["--jpeg-effort-search", "full"])
            );
            assert!(!command.args.iter().any(|arg| arg == "--jpeg-effort"));
        }
        fast.img_jxl_distance = Some(0.4);
        assert!(validate_media_options(&fast).is_err());
        fast.img_jxl_distance = Some(0.001);
        fast.strategy = Some("avif".to_owned());
        fast.img_jpeg_effort = None;
        assert!(validate_media_options(&fast).is_err());
        for value in ["0", "1", "11", "12", "255"] {
            assert!(Args::try_parse_from(["mfb", "--img-jxl-effort", value]).is_err());
        }
        assert!(Args::try_parse_from(["mfb", "--img-jpeg-effort", "1"]).is_err());
        for flag in [
            "--img-jpeg-effort-search",
            "--img-jxl-effort-search",
            "--img-quality-search",
        ] {
            assert!(Args::try_parse_from(["mfb", flag, "fixed"]).is_err());
        }
        assert!(Args::try_parse_from(["mfb", "--img-quality-search", "mode-default"]).is_err());
        for effort in 2..=10 {
            let value = effort.to_string();
            assert!(Args::try_parse_from(["mfb", "--img-jxl-effort", &value]).is_ok());
        }
        assert!(Args::try_parse_from(["mfb", "--img-jpeg-effort-search", "adaptive"]).is_ok());
        assert!(Args::try_parse_from(["mfb", "--img-jpeg-effort-search", "full"]).is_ok());
        assert!(Args::try_parse_from(["mfb", "--img-jxl-effort-search", "full"]).is_ok());
        let exact = Args::try_parse_from(["mfb", "--mode", "images", "--img-jxl-distance", "0"])?;
        assert_eq!(exact.img_jxl_distance, Some(0.0));
        validate_media_options(&exact)?;
        for value in ["-0.1", "0.0001", "25.1", "NaN", "inf"] {
            assert!(Args::try_parse_from(["mfb", "--img-jxl-distance", value]).is_err());
        }
        let fast_avif = Args::try_parse_from([
            "mfb",
            "--mode",
            "fast-img",
            "--strategy",
            "avif",
            "--img-jxl-effort",
            "8",
        ])?;
        assert!(validate_media_options(&fast_avif).is_err());
        for mode in ["videos", "fast-vid", "audit-photos-jxl", "collect"] {
            let args = Args::try_parse_from(["mfb", "--mode", mode, "--img-jxl-effort", "8"])?;
            assert!(validate_media_options(&args).is_err());
        }
        let videos_only = Args::try_parse_from([
            "mfb",
            "--mode",
            "auto",
            "--videos-only",
            "--img-jxl-effort",
            "8",
        ])?;
        assert!(validate_media_options(&videos_only).is_err());
        for mode in ["videos", "fast-vid", "audit-photos-jxl", "collect"] {
            let args =
                Args::try_parse_from(["mfb", "--mode", mode, "--img-jxl-distance", "0.001"])?;
            assert!(validate_media_options(&args).is_err());
        }
        let args = Args::try_parse_from(["mfb", "--mode", "images"])?;
        let command = rust_run_command(
            Path::new("/repo"),
            "img",
            &args,
            Path::new("/synthetic/input"),
        )?;
        assert!(!command.args.contains(&"--jxl-effort".to_owned()));
        assert!(!command.args.contains(&"--jxl-distance".to_owned()));
        assert!(command.args.contains(&"--ultimate".to_owned()));
        Ok(())
    }

    #[test]
    fn tool_paths_are_pipeline_scoped_exact_and_preview_only() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        let root = tempfile::tempdir()?;
        let input = root.path().join("input");
        fs::create_dir(&input)?;
        let image_tool = root.path().join("\u{5de5}\u{5177} nightly=1 cjxl");
        let video_tool = root.path().join("ffmpeg nightly=2");
        let image_value = format!(
            "cjxl={}",
            image_tool.to_str().context("synthetic image tool path")?
        );
        let video_value = format!(
            "ffmpeg={}",
            video_tool.to_str().context("synthetic video tool path")?
        );
        let args = Args::try_parse_from([
            "mfb",
            "--mode",
            "auto",
            "--img-tool",
            "cjxl=/synthetic/first=cjxl",
            "--img-tool",
            &image_value,
            "--vid-tool",
            &video_value,
            input.to_str().context("synthetic input path")?,
        ])?;
        let commands = plan_cli_invocations(&args, root.path(), None)?;
        assert_eq!(commands.len(), 2);
        assert!(
            commands[0]
                .args
                .windows(2)
                .any(|pair| pair == ["--tool", &image_value])
        );
        assert!(
            commands[0]
                .args
                .windows(2)
                .any(|pair| pair == ["--tool", "cjxl=/synthetic/first=cjxl"])
        );
        assert!(!commands[0].args.contains(&video_value));
        assert!(
            commands[1]
                .args
                .windows(2)
                .any(|pair| pair == ["--tool", &video_value])
        );
        assert!(!commands[1].args.contains(&image_value));
        for command in &commands {
            assert_standard_worker_environment(command);
        }
        assert!(!image_tool.exists() && !video_tool.exists());
        let mut fast = args.clone();
        fast.mode = LaunchMode::FastImg;
        fast.vid_tools.clear();
        let (execution, output) = fast_img_launch_command(&fast, root.path(), &input)?;
        let preview = plan_cli_invocations(&fast, root.path(), None)?;
        assert_eq!(execution.args, preview[0].args);
        assert!(
            execution
                .args
                .windows(2)
                .any(|pair| pair == ["--tool", &image_value])
        );
        assert!(!output.exists());
        assert_eq!(fs::read_dir(root.path())?.count(), 1);
        Ok(())
    }

    #[test]
    fn tool_paths_reject_inapplicable_scopes_and_non_utf8_forwarding() -> Result<()> {
        for (mode, flag) in [
            ("images", "--vid-tool"),
            ("videos", "--img-tool"),
            ("fast-img", "--vid-tool"),
            ("fast-vid", "--img-tool"),
            ("fast-vid", "--vid-tool"),
            ("audit-photos-jxl", "--img-tool"),
            ("collect", "--vid-tool"),
        ] {
            let args =
                Args::try_parse_from(["mfb", "--mode", mode, flag, "ffmpeg=/synthetic/tool"])?;
            assert!(validate_media_options(&args).is_err());
        }
        for (filter, flag) in [
            ("--images-only", "--vid-tool"),
            ("--videos-only", "--img-tool"),
        ] {
            let args = Args::try_parse_from([
                "mfb",
                "--mode",
                "auto",
                filter,
                flag,
                "ffmpeg=/synthetic/tool",
            ])?;
            assert!(validate_media_options(&args).is_err());
            assert!(validate_media_options(&apply_mode_overrides(args)).is_err());
        }
        for value in ["CJXL=/synthetic/tool", "cjxl=relative", "cjxl="] {
            assert!(Args::try_parse_from(["mfb", "--img-tool", value]).is_err());
            assert!(Args::try_parse_from(["mfb", "--vid-tool", value]).is_err());
        }
        #[cfg(unix)]
        {
            use std::ffi::OsString;
            use std::os::unix::ffi::OsStringExt;
            let mut args = Args::try_parse_from(["mfb", "--mode", "auto"])?;
            let path = PathBuf::from(OsString::from_vec(b"/synthetic/\xff".to_vec()));
            args.img_tools.push(("cjxl".into(), path.clone()));
            assert!(validate_media_options(&args).is_err());
            assert!(
                rust_run_command(Path::new("/repo"), "img", &args, Path::new("/input")).is_err()
            );
            args.img_tools.clear();
            args.vid_tools.push(("ffmpeg".into(), path));
            assert!(validate_media_options(&args).is_err());
            assert!(
                rust_run_command(Path::new("/repo"), "vid", &args, Path::new("/input")).is_err()
            );
        }
        Ok(())
    }

    #[test]
    #[serial]
    fn launcher_startup_applies_local_environment_before_runtime() -> Result<()> {
        const CHILD: &str = "MFB_TEST_LAUNCHER_STARTUP_CASE";
        const ROOT: &str = "MFB_TEST_LAUNCHER_RESOLVED_ROOT";
        let case = match std::env::var(CHILD) {
            Ok(case) => Some(case),
            Err(std::env::VarError::NotPresent) => None,
            Err(error) => return Err(error).context("Invalid launcher startup test case"),
        };
        if let Some(case) = case {
            let mode = if case == "regular" {
                "fast-img"
            } else {
                "images"
            };
            let args = Args::try_parse_from(["mfb", "--mode", mode])?;
            let result = initialize_launcher_runtime(&args);
            if case == "invalid" {
                assert!(result.is_err());
                assert!(foundation::runtime_config::active().is_none());
                return Ok(());
            }
            result?;
            if case == "regular" {
                let config = foundation::runtime_config::active().context("launcher runtime")?;
                assert_eq!(config.img.fallback_policy, FallbackPolicy::Strict);
                assert_eq!(config.tools.policy, ToolPolicy::Single);
                assert!(!config.img.allow_database && !config.img.quality_heuristic);
                assert_eq!(config.img.avif_speed, 7);
                return Ok(());
            }
            let expected = if case == "file" {
                BatchErrorMode::LogAndContinue
            } else {
                BatchErrorMode::FailFast
            };
            assert_eq!(BatchErrorMode::current(), expected);
            assert_eq!(standard_error_modes(&args)?.0, expected);
            let resolved = foundation::runtime_config::load(None, false)?;
            let sources = &resolved.source_chain["execution.error_mode"];
            assert_eq!(sources[1], "env:MFB_ERROR_MODE");
            if case == "file" {
                assert_eq!(sources.len(), 3);
                assert_eq!(
                    sources[2],
                    foundation::runtime_config::project_config_path()?
                        .display()
                        .to_string()
                );
            } else {
                assert_eq!(sources.len(), 2);
            }
            let root = PathBuf::from(std::env::var_os(ROOT).context("test root")?);
            assert_eq!(foundation::process_lock::get_mfb_root()?, root);
            assert_eq!(
                PathBuf::from(std::env::var_os("TMPDIR").context("test TMPDIR")?),
                root.join("tmp")
            );
            // Later edits take effect on restart, not during an active launcher session.
            fs::write(
                root.join("local_env.json"),
                r#"{"MFB_ERROR_MODE":"log-and-continue"}"#,
            )?;
            assert_eq!(std::env::var("MFB_ERROR_MODE")?, "fail-fast");
            assert_eq!(BatchErrorMode::current(), expected);
            return Ok(());
        }
        let before = ["MFB_ERROR_MODE", "MFB_HOME_ROOT", "TMPDIR"]
            .map(|name| (name, std::env::var_os(name)));
        let temp = tempfile::tempdir()?;
        for case in ["environment", "file", "regular", "invalid"] {
            let directory = temp.path().join(case);
            let bootstrap = directory.join("bootstrap");
            let root = directory.join("state");
            fs::create_dir_all(&bootstrap)?;
            fs::write(
                bootstrap.join("local_env.json"),
                serde_json::to_vec(&serde_json::json!({
                    "MFB_ERROR_MODE": if case == "invalid" { "unknown" } else { "fail-fast" },
                    "MFB_HOME_ROOT": root,
                }))?,
            )?;
            if case == "regular" {
                fs::write(
                    directory.join("mfb.json"),
                    r#"{"config_version":1,"img":{"fallback_policy":"repair","allow_database":true,"quality_heuristic":true,"avif_speed":7},"tools":{"policy":"fallback"}}"#,
                )?;
            } else if case == "file" {
                fs::write(
                    directory.join("mfb.json"),
                    r#"{"config_version":1,"execution":{"error_mode":"log-and-continue"}}"#,
                )?;
            }
            let output = Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "tests::launcher_startup_applies_local_environment_before_runtime",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env_clear()
                .env(CHILD, case)
                .env(ROOT, &root)
                .env("MFB_HOME_ROOT", &bootstrap)
                .env("HOME", directory.join("home"))
                .env("XDG_CONFIG_HOME", directory.join("config"))
                .current_dir(&directory)
                .output()?;
            assert!(
                output.status.success()
                    && String::from_utf8_lossy(&output.stdout).contains("running 1 test"),
                "startup case {case}: {}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
        for (name, value) in before {
            assert_eq!(std::env::var_os(name), value);
        }
        Ok(())
    }

    #[test]
    fn standard_failure_policy_uses_each_config_and_cli_override() {
        let temp = tempfile::tempdir().unwrap();
        let image_config = temp.path().join("image.json");
        let video_config = temp.path().join("video.json");
        fs::write(
            &image_config,
            r#"{"config_version":1,"execution":{"error_mode":"fail-fast"}}"#,
        )
        .unwrap();
        fs::write(
            &video_config,
            r#"{"config_version":1,"execution":{"error_mode":"log-and-continue"}}"#,
        )
        .unwrap();
        let mut args = Args::try_parse_from(["mfb", "--mode", "auto"]).unwrap();
        args.img_config = Some(image_config.clone());
        args.vid_config = Some(video_config.clone());
        let (image, video) = standard_error_modes(&args).unwrap();
        assert_eq!(image, BatchErrorMode::FailFast);
        assert_eq!(video, BatchErrorMode::LogAndContinue);
        assert!(!routing_fail_fast(&args, image, video));
        assert!(child_failure_should_abort(image, 1, 1));
        assert!(!child_failure_should_abort(video, 1, 1));
        args.img_error_mode = Some(BatchErrorMode::LogAndContinue);
        args.vid_error_mode = Some(BatchErrorMode::FailFast);
        assert_eq!(
            standard_error_modes(&args).unwrap(),
            (BatchErrorMode::LogAndContinue, BatchErrorMode::FailFast)
        );
        let command = rust_run_command(temp.path(), "vid", &args, Path::new("input")).unwrap();
        assert!(
            command
                .args
                .windows(2)
                .any(|pair| pair == ["--error-mode", "fail-fast"])
        );
        assert_standard_worker_environment(&command);
        args.mode = LaunchMode::Images;
        args.vid_config = Some(temp.path().join("absent-unused-video.json"));
        assert!(standard_error_modes(&args).is_ok());
        fs::write(
            &image_config,
            r#"{"config_version":1,"execution":{"error_mode":"silent"}}"#,
        )
        .unwrap();
        assert!(standard_error_modes(&args).is_err());
    }

    #[test]
    fn fast_img_failure_policy_reaches_worker_invocation() {
        if isolated_state_test() {
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let source = root.path().join("input");
        fs::create_dir(&source).unwrap();
        for mode in ["log-and-continue", "fail-fast"] {
            let args = Args::try_parse_from([
                "mfb",
                "--mode",
                "fast-img",
                "--img-error-mode",
                mode,
                source.to_str().unwrap(),
            ])
            .unwrap();
            validate_media_options(&args).unwrap();
            let (command, _) = fast_img_launch_command(&args, root.path(), &source).unwrap();
            assert!(
                command
                    .args
                    .windows(2)
                    .any(|pair| pair == ["--error-mode", mode])
            );
        }
    }

    #[test]
    fn video_av1_and_inapplicable_options_are_explicit() {
        let args = apply_mode_overrides(
            Args::try_parse_from([
                "mfb",
                "--videos-only",
                "--vid-codec",
                "av1",
                "--vid-config",
                "/tmp/vid.json",
                "--vid-error-mode",
                "fail-fast",
                "--vid-force-ms-ssim-long=false",
                "/tmp/media",
            ])
            .unwrap(),
        );
        validate_media_options(&args).unwrap();
        let command =
            rust_run_command(Path::new("/repo"), "vid", &args, Path::new("/tmp/media")).unwrap();
        assert!(
            command
                .args
                .windows(2)
                .any(|pair| pair == ["--codec", "av1"])
        );
        assert!(command.args.contains(&"--no-apple-compat".to_owned()));
        assert!(
            command
                .args
                .contains(&"--force-ms-ssim-long=false".to_owned())
        );
        let image =
            rust_run_command(Path::new("/repo"), "img", &args, Path::new("/tmp/media")).unwrap();
        assert!(
            !image
                .args
                .iter()
                .any(|arg| arg.starts_with("--force-ms-ssim-long"))
        );
        assert!(
            command
                .args
                .windows(2)
                .any(|pair| pair == ["--config", "/tmp/vid.json"])
        );
        assert!(!command.args.contains(&"--apple-compat".to_owned()));
        assert_eq!(
            media_error_mode(&args, "VID", BatchErrorMode::LogAndContinue),
            BatchErrorMode::FailFast
        );
        assert_eq!(
            media_error_mode(&args, "IMG", BatchErrorMode::LogAndContinue),
            BatchErrorMode::LogAndContinue
        );
        for argv in [
            vec!["mfb", "--videos-only", "--img-allow-size-tolerance=true"],
            vec!["mfb", "--videos-only", "--img-size-tolerance-bytes", "0"],
            vec![
                "mfb",
                "--mode",
                "audit-photos-jxl",
                "--img-size-tolerance-bytes",
                "1",
            ],
            vec!["mfb", "--videos-only", "--img-jpeg-effort", "10"],
            vec!["mfb", "--images-only", "--vid-codec", "av1"],
            vec!["mfb", "--images-only", "--vid-force-ms-ssim-long=false"],
            vec!["mfb", "--mode", "fast-vid", "--vid-force-ms-ssim-long"],
            vec!["mfb", "--images-only", "--vid-config", "/tmp/vid.json"],
            vec!["mfb", "--videos-only", "--img-tool-policy", "single"],
            vec!["mfb", "--mode", "fast-vid", "--vid-codec", "av1"],
            vec![
                "mfb",
                "--mode",
                "audit-photos-jxl",
                "--img-config",
                "/tmp/config.json",
            ],
        ] {
            let args = apply_mode_overrides(Args::try_parse_from(argv).unwrap());
            assert!(validate_media_options(&args).is_err());
        }
        let fast_vid = apply_mode_overrides(
            Args::try_parse_from([
                "mfb",
                "--mode",
                "fast-vid",
                "--vid-config",
                "/tmp/vid.json",
                "/tmp/media",
            ])
            .unwrap(),
        );
        assert!(validate_media_options(&fast_vid).is_err());
    }

    #[test]
    fn explicit_performance_is_forwarded_as_cli_precedence() {
        let args = Args::try_parse_from(["mfb", "--performance", "tight"]).unwrap();
        for bin in ["img", "vid"] {
            let command =
                rust_run_command(Path::new("/tmp"), bin, &args, Path::new("input")).unwrap();
            assert!(
                command
                    .args
                    .windows(2)
                    .any(|pair| pair == ["--performance", "tight"])
            );
        }
        assert_eq!(
            Args::try_parse_from(["mfb"])
                .unwrap()
                .performance
                .cli_arguments(),
            Vec::<String>::new()
        );
    }

    #[test]
    #[serial]
    fn cache_policy_is_forwarded_only_to_supported_processing_modes() {
        if isolated_state_test() {
            return;
        }
        let input = tempfile::tempdir().unwrap();
        for mode in ["images", "videos", "fast-img", "fast-vid"] {
            let mut args = Args::try_parse_from([
                "mfb",
                "--mode",
                mode,
                "--cache-max-bytes",
                "8192",
                "--cache-ttl-seconds",
                "60",
                "synthetic-input",
            ])
            .unwrap();
            args.inputs = vec![input.path().to_path_buf()];
            let commands = plan_cli_invocations(&args, Path::new("/tmp"), None).unwrap();
            assert!(!commands.is_empty());
            for command in commands {
                for expected in [["--cache-max-bytes", "8192"], ["--cache-ttl-seconds", "60"]] {
                    assert_eq!(
                        command
                            .args
                            .windows(2)
                            .filter(|pair| *pair == expected)
                            .count(),
                        1
                    );
                }
            }
        }
        let mut args = Args::try_parse_from(["mfb", "--cache-ttl-seconds", "60"]).unwrap();
        args.mode = LaunchMode::RestoreJpeg;
        assert!(validate_media_options(&args).is_err());
        let default = Args::try_parse_from(["mfb"]).unwrap();
        for bin in ["img", "vid"] {
            let command =
                rust_run_command(Path::new("/tmp"), bin, &default, Path::new("input")).unwrap();
            assert!(!command.args.iter().any(|arg| arg.starts_with("--cache-")));
        }
    }

    #[test]
    fn fast_image_size_policy_forwards_explicit_overrides() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        let input = tempfile::tempdir()?;
        for strategy in ["jxl", "avif"] {
            let args = Args::try_parse_from([
                "mfb",
                "--mode",
                "fast-img",
                "--strategy",
                strategy,
                "--img-allow-size-tolerance=true",
                "--img-size-tolerance-bytes",
                "1048576",
                input.path().to_str().unwrap(),
            ])?;
            validate_media_options(&args)?;
            let commands = plan_cli_invocations(&args, Path::new("/tmp"), None)?;
            assert_eq!(commands.len(), 1);
            assert!(
                commands[0]
                    .args
                    .iter()
                    .any(|arg| arg == "--allow-size-tolerance=true")
            );
            assert!(
                commands[0]
                    .args
                    .windows(2)
                    .any(|pair| pair == ["--size-tolerance-bytes", "1048576"])
            );
        }
        Ok(())
    }

    #[test]
    fn photos_settings_are_forwarded_only_to_fast_img() {
        let mut args = Args::try_parse_from([
            "mfb",
            "--mode",
            "fast-img",
            "--photos-backend",
            "native",
            "--photos-native-batch-size",
            "200",
            "--photos-import-batch-size",
            "20",
            "--photos-album-name",
            "Selected",
            "--preserve-folder-structure=false",
            "/tmp/unused",
        ])
        .unwrap();
        validate_media_options(&args).unwrap();
        let mut forwarded = Vec::new();
        push_img_policy_args(&mut forwarded, &args).unwrap();
        assert!(
            forwarded
                .windows(2)
                .any(|pair| pair == ["--photos-native-batch-size", "200"])
        );
        assert!(
            forwarded
                .windows(2)
                .any(|pair| pair == ["--photos-album-name", "Selected"])
        );
        assert!(forwarded.contains(&"--preserve-folder-structure=false".into()));
        args.mode = LaunchMode::Images;
        assert!(validate_media_options(&args).is_err());
    }

    #[test]
    fn batch_results_preserve_unknown_and_failure_semantics() {
        let retained = ProcessorStats {
            failed: 0,
            skipped: 4,
            ..ProcessorStats::prelaunch_rejection()
        };
        let receipt = batch_result_line("vid", &retained);
        let counts: serde_json::Value =
            serde_json::from_str(receipt.strip_prefix("MFB_BATCH_RESULT=").unwrap()).unwrap();
        assert_eq!(counts["admission"], "inventory");
        assert_eq!(counts["skipped"], 4);
        assert!(counts["exit_code"].is_null());
        assert_eq!(
            command_phase_label(Path::new("/bin/img"), Some(ResultMedia::Img)),
            "Processing Images (img)"
        );
        assert_eq!(
            command_phase_label(Path::new("/bin/vid"), Some(ResultMedia::Vid)),
            "Processing Videos (vid)"
        );
        let stats = ProcessorStats {
            succeeded: 3,
            skipped: 2,
            failed: 1,
            exit_code: 1,
            reported: [true, true, false, true],
            ..ProcessorStats::default()
        };
        let line = batch_result_line("img", &stats);
        let result: serde_json::Value =
            serde_json::from_str(line.strip_prefix("MFB_BATCH_RESULT=").unwrap()).unwrap();
        assert_eq!(result["schema_version"], 1);
        assert_eq!(result["succeeded"], 3);
        assert_eq!(result["skipped"], 2);
        assert_eq!(result["failed"], 1);
        assert!(result["ignored"].is_null());
        assert_eq!(result["exit_code"], 1);
        assert!(!child_failure_should_abort(
            BatchErrorMode::LogAndContinue,
            1,
            1
        ));
        assert!(!child_failure_should_abort(
            BatchErrorMode::LogAndContinue,
            0,
            1
        ));
        assert!(child_failure_should_abort(BatchErrorMode::FailFast, 0, 1));
        assert!(child_failure_should_abort(BatchErrorMode::FailFast, 1, 1));
        assert!(child_failure_should_abort(
            BatchErrorMode::LogAndContinue,
            137,
            1
        ));
        assert!(child_failure_should_abort(
            BatchErrorMode::LogAndContinue,
            1,
            0
        ));
        assert!(!child_result_needs_error(true, 0, 0, false));
        assert!(child_result_needs_error(true, 1, 0, false));
        assert!(child_result_needs_error(true, 0, 1, false));
        assert!(child_result_needs_error(false, 0, 0, false));
        assert!(child_result_needs_error(false, 1, 0, true));
    }

    #[test]
    fn batch_result_preserves_pending_and_rejects_overflowing_inventory() {
        let mut stats = ProcessorStats {
            succeeded: 3,
            unprocessed: Some(2),
            reported: [true; 4],
            ..ProcessorStats::default()
        };
        let decode = |stats: &ProcessorStats| -> serde_json::Value {
            serde_json::from_str(
                batch_result_line("img", stats)
                    .strip_prefix("MFB_BATCH_RESULT=")
                    .unwrap(),
            )
            .unwrap()
        };
        assert_eq!(decode(&stats)["unprocessed"], 2);
        stats.succeeded = usize::MAX;
        let result = decode(&stats);
        for key in ["succeeded", "skipped", "ignored", "failed", "unprocessed"] {
            assert!(
                result[key].is_null(),
                "overflowing inventory reported {key}"
            );
        }
    }

    #[test]
    fn session_log_reports_rounded_success_ratio() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let mut summary = PipelineSummary::default();
        summary.add_image_stats(&ProcessorStats {
            succeeded: 1_829,
            skipped: 4,
            ignored: 7,
            failed: 1,
            reported: [true; 4],
            ..ProcessorStats::default()
        });
        session.finish_log(&summary, None).unwrap();
        let log = fs::read_to_string(session.session_log()).unwrap();
        assert!(log.contains("Processor inventory including unprocessed: unknown"));
        assert!(log.contains("Conversion Success Rate: 1829/1830 (99.95%)"));
    }

    #[test]
    fn session_log_retains_file_counts_and_reports_integrity_separately() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let mut summary = PipelineSummary {
            integrity_state: Some("WARNINGS"),
            integrity_issue_count: 56,
            ..PipelineSummary::default()
        };
        summary.add_image_stats(&ProcessorStats {
            succeeded: 3,
            skipped: 2,
            ignored: 4,
            failed: 1,
            unprocessed: Some(5),
            reported: [true; 4],
            ..ProcessorStats::default()
        });
        session.finish_log(&summary, None).unwrap();
        let log = fs::read_to_string(session.session_log()).unwrap();
        assert!(log.contains("Total: 3 succeeded, 2 skipped, 4 ignored, 1 failed, 5 unprocessed"));
        assert!(log.contains("Processor inventory including unprocessed: 15"));
        assert!(log.contains("Conversion Success Rate: 3/4 (75.00%)"));
        assert!(log.contains("Integrity: WARNINGS; issues=56"));
        let audit = fs::read_to_string(session.session_audit()).unwrap();
        assert!(audit.contains("images_ignore=4 images_fail=1 images_unprocessed=5"));
        assert!(audit.contains("integrity_issues=56"));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn fast_img_history_survives_post_verification_failure() -> Result<()> {
        const FIXTURE_ROOT: &str = "MFB_TEST_POST_VERIFICATION_ROOT";
        if let Some(root) = std::env::var_os(FIXTURE_ROOT) {
            let root = PathBuf::from(root);
            let source = root.join("inputs").join("synthetic-source");
            fs::create_dir_all(&source)?;
            let args = Args::try_parse_from([
                "drag_and_drop_processor",
                "--mode",
                "fast-img",
                "--shortest-path",
                source.to_str().context("UTF-8 fixture source")?,
            ])?;
            let receipt = serde_json::json!({
                "schema_version": 1, "succeeded": 1, "skipped": 0, "ignored": 0, "failed": 0,
                "unprocessed": 0, "encoded": 1, "photos_verified": 1, "source_retained": 1,
                "photos_import_activity": {"submitted": 1, "acknowledged": 1},
                "source_directory": source, "output_directory": resolve_fast_img_output_for_run(&args, &source)?,
                "primary_verification_complete": true, "primary_cleanup_complete": false
            });
            let worker_receipt = std::env::current_exe()?.with_file_name("img.receipt");
            fs::write(worker_receipt, format!("MFB_FAST_IMG_RESULT={receipt}\n"))?;
            let session = AppSession::start_in(&root.join("logs"))?;
            let error = run_drag_drop(&args, Some(&session), None).unwrap_err();
            assert!(
                format!("{error:#}").contains("current Photos original-resource custody"),
                "{error:#}"
            );
            let deliveries = history_payloads(&session, "MFB_HISTORY_FAST_IMG_RESULT");
            assert_eq!(deliveries.len(), 1);
            assert_eq!(
                deliveries[0]["photos_import_activity"],
                receipt["photos_import_activity"]
            );

            let summaries = history_payloads(&session, "MFB_HISTORY_SUMMARY");
            let [summary] = summaries.as_slice() else {
                bail!("expected one persisted summary, found {}", summaries.len());
            };
            assert_eq!(summary["img"]["succeeded"], 1);
            assert_eq!(summary["img"]["failed"], 0);
            assert_eq!(summary["img"]["unprocessed"], 0);
            assert_eq!(summary["img"]["exit_code"], 0);
            assert!(summary["integrity"]["state"].is_null());
            assert!(summary["integrity"]["issue_count"].is_null());

            let cleanups = history_payloads(&session, "MFB_HISTORY_OUTPUT_CLEANUP");
            let [cleanup] = cleanups.as_slice() else {
                bail!("expected one blocked cleanup receipt");
            };
            assert_eq!(cleanup["outcome"], "verification_blocked");
            assert!(cleanup["removed_files"].is_null());

            let finished_events = history_payloads(&session, "MFB_HISTORY_FINISHED");
            let [finished] = finished_events.as_slice() else {
                bail!("expected one terminal result");
            };
            assert_eq!(finished["outcome"], "failed");
            assert_eq!(finished["verification_unavailable"], "photos_custody");
            let terminal_error = finished["error"]
                .as_str()
                .context("terminal verifier error")?;
            assert!(terminal_error.contains("current Photos original-resource custody"));
            assert!(!terminal_error.contains("synthetic private verifier stderr"));
            assert_eq!(summary["run_id"], finished["run_id"]);
            assert_eq!(cleanup["run_id"], finished["run_id"]);
            assert!(source.is_dir());
            return Ok(());
        }

        use std::os::unix::fs::PermissionsExt;
        let fixture = tempfile::tempdir()?;
        let resources = fixture.path().join("Synthetic.app/Contents/Resources");
        fs::create_dir_all(&resources)?;
        let launcher = resources.join("drag_and_drop_processor");
        fs::copy(std::env::current_exe()?, &launcher)?;
        for (name, script) in [
            (
                "img",
                "#!/bin/sh\nprintf 'Succeeded: 1\nFailed: 0\nSkipped: 0\nIgnored: 0\nUnprocessed: 0\n'\ncat \"$0.receipt\"\n",
            ),
            (
                "verify",
                "#!/bin/sh\nprintf 'MFB_INTEGRITY_UNAVAILABLE_JSON {\"status\":\"unavailable\",\"reason\":\"photos_custody\"}\n'\nprintf 'synthetic private verifier stderr\n' >&2\nexit 1\n",
            ),
        ] {
            let path = resources.join(name);
            fs::write(&path, script)?;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o700))?;
        }
        let name = std::thread::current()
            .name()
            .context("test name")?
            .to_owned();
        let mut child = std::process::Command::new(launcher);
        for (key, _) in std::env::vars_os() {
            if key.to_string_lossy().starts_with("MFB_") {
                child.env_remove(key);
            }
        }
        let result = child
            .args([name.as_str(), "--exact", "--nocapture", "--test-threads=1"])
            .env(FIXTURE_ROOT, fixture.path())
            .env("MFB_HOME_ROOT", fixture.path().join("state"))
            .env("MFB_LOG_DIR", fixture.path().join("logs"))
            .output()?;
        anyhow::ensure!(
            result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
            "synthetic launcher test failed:\n{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        let live = String::from_utf8_lossy(&result.stdout);
        let live_receipts = live
            .lines()
            .filter_map(|line| line.strip_prefix("MFB_BATCH_VERIFICATION_UNAVAILABLE="))
            .map(serde_json::from_str::<serde_json::Value>)
            .collect::<serde_json::Result<Vec<_>>>()?;
        let [receipt] = live_receipts.as_slice() else {
            bail!("expected one live verifier-unavailable receipt");
        };
        assert_eq!(receipt["reason"], "photos_custody");
        assert!(receipt["run_id"].as_str().is_some_and(|id| !id.is_empty()));
        Ok(())
    }

    #[test]
    fn session_log_does_not_invent_file_counts_for_process_failure() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let mut summary = PipelineSummary::default();
        summary.add_image_stats(&ProcessorStats {
            exit_code: 2,
            ..ProcessorStats::default()
        });
        session.finish_log(&summary, None).unwrap();
        let log = fs::read_to_string(session.session_log()).unwrap();
        assert!(log.contains("No file count receipt was recorded."));
        assert!(!log.contains("Total:"));
        assert!(!log.contains("Conversion Success Rate:"));
        assert!(!log.contains("Session completed."));
        assert!(!log.contains("1 failed"));
    }

    #[test]
    fn drag_drop_error_policy_continues_only_classified_recoverable_errors() {
        let recoverable: anyhow::Error =
            foundation::UnifiedError::analysis_error("bad media").into();
        assert!(!drag_drop_error_should_abort(
            BatchErrorMode::LogAndContinue,
            &recoverable
        ));
        assert!(drag_drop_error_should_abort(
            BatchErrorMode::FailFast,
            &recoverable
        ));

        let unknown = anyhow::anyhow!("spawn or system failure");
        assert!(drag_drop_error_should_abort(
            BatchErrorMode::LogAndContinue,
            &unknown
        ));
    }

    #[test]
    #[serial]
    fn image_database_preflight_defers_to_resolved_child_configuration() {
        let _heuristic = foundation::common_utils::EnvGuard::set(
            foundation::constants::HEURISTIC_QUALITY_ENV_KEY,
            "1",
        );

        assert!(!mode_needs_db_health(&LaunchMode::Images));
        assert!(mode_needs_db_health(&LaunchMode::Videos));
    }

    #[test]
    fn cli_binary_uses_release_path_for_workspace_like_roots() {
        let root = Path::new("/repo");
        assert_eq!(
            workspace_profile(root, &root.join("target/debug/launcher")),
            "debug"
        );
        assert_eq!(
            workspace_profile(root, Path::new("/other/target/debug/launcher")),
            "release"
        );
        assert_eq!(
            cli_binary(Path::new("/repo"), "img"),
            PathBuf::from("/repo/target/release/img")
        );
    }

    #[test]
    fn missing_workspace_workers_only_build_requested_targets() {
        for (img, vid) in [(true, false), (false, true), (true, true)] {
            let root = Path::new("/repo");
            let command = worker_build_command(root, img, vid);
            assert_eq!(command.get_program(), "cargo");
            let args: Vec<_> = command.get_args().collect();
            assert!(args.iter().any(|arg| *arg == "--locked"));
            assert!(
                args.windows(2)
                    .any(|v| v[0] == "--target-dir" && v[1] == root.join("target"))
            );
            let bins: Vec<_> = args
                .windows(2)
                .filter(|v| v[0] == "--bin")
                .map(|v| v[1])
                .collect();
            for (name, expected) in [("img", img), ("vid", vid), ("verify", true)] {
                assert_eq!(bins.iter().any(|bin| *bin == name), expected);
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cli_binary_uses_packaged_binary_inside_macos_app_bundle() {
        let resources = Path::new("/Applications/Pemia.app/Contents/Resources");
        assert!(is_app_bundle_resource_root(resources));
        assert_eq!(
            cli_binary(resources, "img"),
            PathBuf::from("/Applications/Pemia.app/Contents/Resources/img")
        );
    }

    #[test]
    #[serial]
    fn gui_fast_img_mode_survives_images_only_filter() {
        if isolated_state_test() {
            return;
        }
        let input = tempfile::tempdir().unwrap();
        let source = input.path().join("inputs").join("Album");
        fs::create_dir_all(&source).unwrap();
        let state = input.path().join("state");
        let _guard = foundation::common_utils::EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            state.to_str().unwrap(),
        );
        let parsed = Args::try_parse_from([
            "drag_and_drop_processor",
            "--images-only",
            "--mode",
            "fast-img",
            "--strategy",
            "jxl",
            "--shortest-path",
            "/input/Album",
        ])
        .expect("parse GUI FastImg command");
        let mut args = apply_mode_overrides(parsed);
        args.inputs = vec![source];
        let commands = plan_cli_invocations(&args, Path::new("/repo"), None)
            .expect("plan GUI FastImg command");

        assert_eq!(args.mode, LaunchMode::FastImg);
        assert_eq!(commands.len(), 1);
        assert_eq!(
            commands[0].program,
            PathBuf::from("/repo/target/release/img")
        );
        assert_eq!(
            commands[0].args.first().map(String::as_str),
            Some("fast-img")
        );
        assert!(commands[0].args.iter().any(|arg| arg == "--shortest-path"));
        assert!(!commands[0].args.iter().any(|arg| arg == "run"));
    }

    #[test]
    #[serial]
    fn photos_cleanup_recovery_records_verification_before_its_result() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        let fixture = tempfile::tempdir()?;
        let root = fixture.path().canonicalize()?;
        let source = root.join("source");
        let output = root.join("output");
        let marker = foundation::pipeline::verification::WorkingCopyMarker::new(
            source.clone(),
            output.clone(),
            0,
        );
        let digest = fast_img_cleanup_checkpoint_digest(&marker)?;
        let session = AppSession::start_in(fixture.path())?.for_run()?;
        let verification = dev::infra::drag_drop::VerifyOutcome {
            warnings: Some(false),
            issue_count: 0,
            integrity_summary: Some(dev::infra::drag_drop::IntegritySummaryMachine {
                has_warnings: false,
                issue_count: 0,
                source_count: 1,
                optimized_count: 0,
                skipped_count: 0,
                failed_count: 0,
                source_remaining_count: 0,
                verified_deleted_count: 0,
                count_status: Some("MATCH".into()),
                retained_local_aae: None,
            }),
        };
        record_fast_img_verification_before_cleanup(
            &session,
            &verification,
            &source,
            &output,
            None,
            Some((&marker, &digest)),
            || {
                assert_eq!(
                    history_payloads(&session, "MFB_HISTORY_VERIFICATION").len(),
                    1
                );
                assert!(
                    history_payloads(&session, "MFB_HISTORY_PHOTOS_CLEANUP_RECOVERY").is_empty()
                );
                let mut receipt = OutputCleanupReceipt::not_requested(&output);
                receipt.outcome = OutputCleanupOutcome::AlreadyAbsent;
                Ok(receipt)
            },
        )?;
        let results = history_payloads(&session, "MFB_HISTORY_PHOTOS_CLEANUP_RECOVERY");
        let [recovery] = results.as_slice() else {
            bail!("expected one recovery result")
        };
        assert_eq!(recovery["run_id"].as_str(), session.run_id());
        assert_eq!(recovery["checkpoint_blake3"], digest);
        assert_eq!(recovery["outcome"], "already_absent");
        assert_eq!(recovery["verified"], true);
        assert_eq!(
            history_payloads(&session, "MFB_HISTORY_OUTPUT_CLEANUP").len(),
            1
        );
        Ok(())
    }

    #[test]
    #[serial]
    fn photos_cleanup_recovery_only_admits_its_exact_completed_checkpoint() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        use foundation::pipeline::verification::{
            FastImgStageName, Gate1Checks, Gate2Checks, Gate3Checks, WorkingCopyMarker,
            write_marker_atomic,
        };
        let temporary = tempfile::tempdir()?;
        let root = temporary.path().canonicalize()?;
        let source = root.join("input").join("Album");
        let output = root.join("output");
        fs::create_dir(source.parent().context("synthetic source parent")?)?;
        fs::create_dir(&output)?;
        let state = root.join("state");
        let _state_guard = foundation::common_utils::EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            state.to_str().context("synthetic state path")?,
        );
        let mut marker = WorkingCopyMarker::new(source.clone(), output.clone(), 0);
        marker.stage = FastImgStageName::CleanupComplete;
        marker.gate1_checks = Gate1Checks {
            count: true.into(),
            blake3: true.into(),
            metadata: true.into(),
            size: true.into(),
            orient: true.into(),
            decode: true.into(),
        };
        marker.gate2_checks = Gate2Checks {
            count: true.into(),
            blake3_sample: true.into(),
            no_error: true.into(),
        };
        marker.gate3_checks = Gate3Checks {
            count_x3: true.into(),
            sync: true.into(),
            quarantine: true.into(),
            chain: true.into(),
        };
        marker.photos_library_path = Some(root.join("synthetic.photoslibrary"));
        let hash = blake3::hash(b"synthetic original").to_hex().to_string();
        marker
            .tier2_imported_assets
            .push(serde_json::from_value(serde_json::json!({
                "rel_path": "synthetic.avif", "blake3": hash, "sync_status": "photos_local",
                "photos_uuid": "synthetic-original", "quarantined": false, "library_blake3": hash,
            }))?);
        write_marker_atomic(&marker)?;
        let mut args = Args::try_parse_from([
            "mfb",
            "--mode",
            "fast-img",
            "--shortest-path",
            "--retry",
            "--output",
            output.to_str().context("synthetic output path")?,
            "--",
            source.to_str().context("synthetic source path")?,
        ])?;
        assert_eq!(fast_img_cleanup_recovery_for_run(&args)?, Some(marker));
        validate_launcher_photos_working_copy_location(&args)?;
        let preview = inspect_fast_img_retry_plan(&args)?;
        assert_eq!(preview["proposed_output"], serde_json::to_value(&output)?);
        assert_eq!(preview["decision"], "continue");
        args.inputs[0] = source.with_file_name("Unrelated");
        assert!(fast_img_cleanup_recovery_for_run(&args).is_err());
        args.inputs[0] = source.clone();
        args.retry = false;
        assert!(fast_img_cleanup_recovery_for_run(&args)?.is_none());
        args.retry = true;
        args.recover_photos_cleanup = true;
        assert!(validate_media_options(&args).is_err());
        args.strategy = Some("jxl".into());
        args.mode = LaunchMode::Auto;
        assert!(validate_media_options(&args).is_err());
        args.mode = LaunchMode::FastImg;
        validate_media_options(&args)?;
        assert!(fast_img_cleanup_recovery_for_run(&args)?.is_some());
        fs::create_dir(&source)?;
        assert!(fast_img_cleanup_recovery_for_run(&args).is_err());
        args.recover_photos_cleanup = false;
        assert!(fast_img_cleanup_recovery_for_run(&args)?.is_none());
        assert!(Args::try_parse_from(["mfb", "--recover-photos-cleanup", "/input/Album"]).is_err());
        Ok(())
    }

    #[test]
    #[serial]
    fn fresh_fast_img_output_uses_live_marker_state_instead_of_guessing() {
        if isolated_state_test() {
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let state_root = temp.path().join("state");
        let _state_guard = foundation::common_utils::EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            state_root.to_str().unwrap(),
        );
        let source = temp.path().join("Album");
        std::fs::create_dir(&source).unwrap();
        let source = source.canonicalize().unwrap();
        let parent = source.parent().unwrap();
        std::fs::create_dir(parent.join("Album_optimized")).unwrap();
        for suffix in [2, 3] {
            let working_copy = parent.join(format!("Album_optimized_{suffix}"));
            let marker = foundation::pipeline::verification::WorkingCopyMarker::new(
                source.clone(),
                working_copy,
                1,
            );
            foundation::pipeline::verification::write_marker_atomic(&marker).unwrap();
        }
        let args = Args::try_parse_from([
            "drag_and_drop_processor",
            "--mode",
            "fast-img",
            "--no-resume",
            source.to_str().unwrap(),
        ])
        .unwrap();

        assert_eq!(
            resolve_fast_img_output_for_run(&args, &source).unwrap(),
            parent.join("Album_optimized_4")
        );
    }

    #[test]
    fn fast_img_preview_and_execution_share_archive_choice() {
        if isolated_state_test() {
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let input = temp.path().join("Album");
        std::fs::create_dir(&input).unwrap();
        let mut args = Args::try_parse_from([
            "drag_and_drop_processor",
            "--mode",
            "fast-img",
            "--dry-run",
            input.to_str().unwrap(),
        ])
        .unwrap();
        for archive in [false, true] {
            args.archive = archive;
            let (execution, _) =
                fast_img_launch_command(&args, Path::new("/repo"), &input).unwrap();
            let preview = plan_cli_invocations(&args, Path::new("/repo"), None).unwrap();
            assert_eq!(execution.program, preview[0].program);
            assert_eq!(execution.args, preview[0].args);
            assert_eq!(execution.args.contains(&"--archive".to_owned()), archive);
        }
        args.resume = true;
        for retry in [false, true] {
            args.retry = retry;
            let (execution, _) =
                fast_img_launch_command(&args, Path::new("/repo"), &input).unwrap();
            let preview = plan_cli_invocations(&args, Path::new("/repo"), None).unwrap();
            assert_eq!(execution.args, preview[0].args);
            // fast-img has one explicit resume/retry entry point.
            assert!(execution.args.contains(&"--retry".to_owned()));
        }
        assert!(
            Args::try_parse_from(["drag_and_drop_processor", "--retry", "--no-resume",]).is_err()
        );
    }

    #[test]
    fn failed_only_retry_is_separate_from_continue_and_requires_an_explicit_valid_parent() {
        for incompatible in ["--retry", "--resume", "--no-resume", "--watch"] {
            assert!(
                Args::try_parse_from([
                    "launcher",
                    "--mode",
                    "fast-img",
                    "--retry-failed",
                    incompatible,
                    "/tmp/source"
                ])
                .is_err()
            );
        }
        assert!(
            Args::try_parse_from([
                "launcher",
                "--retry-failed-parent",
                "/tmp/parent",
                "/tmp/source"
            ])
            .is_err()
        );
        let wrong_mode = Args::try_parse_from([
            "launcher",
            "--mode",
            "images",
            "--retry-failed",
            "/tmp/source",
        ])
        .unwrap();
        assert!(validate_media_options(&wrong_mode).is_err());
    }

    #[test]
    fn failed_retry_absent_root_selects_read_only_diagnostics_when_no_child_exists() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        use foundation::pipeline::verification::{
            FastImgEncodingParameters, FastImgProcessingContract, FastImgStageName,
            SkippedSourceEntry, WorkingCopyMarker,
        };
        let temp = tempfile::tempdir()?;
        let _state = foundation::common_utils::EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            temp.path().join("state").to_str().unwrap(),
        );
        let root = temp.path().canonicalize()?;
        let source = root.join("source");
        let mut marker = WorkingCopyMarker::new(source.clone(), root.join("source_optimized"), 1);
        marker.stage = FastImgStageName::CleanupComplete;
        marker.processing_contract = Some(FastImgProcessingContract {
            keep_xmp_pairs: false,
            special_media: false,
            schema: 1,
            size_tolerance_bytes: None,
            tool_policy: foundation::runtime_config::ToolPolicy::Single,
            fallback_policy: foundation::runtime_config::FallbackPolicy::Strict,
            encoding: FastImgEncodingParameters::Jxl {
                pixel_effort_ceiling: None,
                lossless_repair: false,
                jpeg_effort: 11,
                jpeg_effort_search: foundation::runtime_config::JpegEffortSearch::Full,
                archive: false,
                allow_expert_options: false,
            },
        });
        marker.failed_sources.insert(
            "one.jpg".into(),
            SkippedSourceEntry {
                src: blake3::hash(b"synthetic").to_hex().to_string(),
                reason: "synthetic".into(),
            },
        );
        foundation::pipeline::verification::write_marker_atomic(&marker)?;
        let mut args = Args::try_parse_from(["mfb", "--mode", "fast-img", "--retry-failed"])?;
        args.inputs = vec![source.clone()];
        args.retry_failed_parent = Some(marker.working_copy.clone());
        assert_eq!(
            fast_img_retry_before_scan(&args)?,
            Some(FastImgRetryBeforeScan::DiagnoseMissingSources)
        );
        fs::create_dir(&source)?;
        assert_eq!(fast_img_retry_before_scan(&args)?, None);
        let parent = foundation::fast_img_store::inspect_failed_retry_parent(&marker.working_copy)?;
        assert!(!foundation::fast_img_store::is_reserved(
            parent.child_working_copy()
        )?);
        Ok(())
    }

    #[test]
    fn reused_retry_receipt_requires_the_exact_completed_core_child_and_zero_current_work()
    -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        use foundation::pipeline::verification::{
            FastImgEncodingParameters, FastImgProcessingContract, FastImgStageName,
            SkippedSourceEntry, WorkingCopyMarker,
        };
        let temp = tempfile::tempdir()?;
        let _state = foundation::common_utils::EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            temp.path().join("state").to_str().unwrap(),
        );
        let source = temp.path().join("source");
        fs::create_dir(&source)?;
        let source = source.canonicalize()?;
        fs::write(source.join("b.jpg"), b"retained synthetic source")?;
        let mut marker =
            WorkingCopyMarker::new(source.clone(), source.with_file_name("source_optimized"), 1);
        marker.stage = FastImgStageName::CleanupComplete;
        marker.processing_contract = Some(FastImgProcessingContract {
            keep_xmp_pairs: false,
            special_media: false,
            schema: 1,
            size_tolerance_bytes: None,
            tool_policy: foundation::runtime_config::ToolPolicy::Single,
            fallback_policy: foundation::runtime_config::FallbackPolicy::Strict,
            encoding: FastImgEncodingParameters::Jxl {
                pixel_effort_ceiling: None,
                lossless_repair: false,
                jpeg_effort: 11,
                jpeg_effort_search: foundation::runtime_config::JpegEffortSearch::Full,
                archive: false,
                allow_expert_options: false,
            },
        });
        marker.failed_sources.insert(
            "b.jpg".into(),
            SkippedSourceEntry {
                src: foundation::common_utils::calculate_blake3_hash(&source.join("b.jpg"))?,
                reason: "synthetic retained failure".into(),
            },
        );
        foundation::pipeline::verification::write_marker_atomic(&marker)?;
        let parent = foundation::fast_img_store::inspect_failed_retry_parent(&marker.working_copy)?;
        let admissions = foundation::fast_img_store::capture_failed_retry_admissions(&parent)?;
        let delivery = foundation::fast_img_store::FailedRetryDeliveryIntent::Local;
        let mut child = foundation::fast_img_store::create_or_resume_failed_retry(
            &parent,
            &admissions,
            &delivery,
            None,
        )?;
        child.failed_sources = marker.failed_sources.clone();
        child.stage = FastImgStageName::CleanupComplete;
        foundation::pipeline::verification::write_marker_atomic(&child)?;
        assert!(
            !child.working_copy.exists(),
            "the no-work fixture must not depend on old outputs"
        );
        fs::remove_file(source.join("b.jpg"))?;
        fs::remove_dir(&source)?;
        let mut retry_args = Args::try_parse_from(["mfb", "--mode", "fast-img", "--retry-failed"])?;
        retry_args.retry_failed_parent = Some(marker.working_copy.clone());
        assert_eq!(
            failed_retry_parent_for_run(&retry_args, &source)?.task_key(),
            parent.task_key()
        );
        assert_eq!(
            failed_retry_parent_for_run(&retry_args, &source.join("b.jpg"))?.task_key(),
            parent.task_key()
        );
        assert!(failed_retry_parent_for_run(&retry_args, &source.join("other.jpg")).is_err());
        assert!(failed_retry_parent_for_run(&retry_args, &source.join("nested/../b.jpg")).is_err());
        let mut located = retry_args.clone();
        located.retry_failed_parent = None;
        located.output = Some(child.working_copy.clone());
        assert_eq!(
            failed_retry_parent_for_run(&located, &source.join("b.jpg"))?.task_key(),
            parent.task_key()
        );
        assert_eq!(
            resolve_fast_img_output_for_run(&located, &source.join("b.jpg"))?,
            child.working_copy
        );
        assert!(failed_retry_parent_for_run(&located, &source.join("other.jpg")).is_err());
        let mut ordinary = retry_args.clone();
        ordinary.retry_failed = false;
        ordinary.retry_failed_parent = None;
        ordinary.retry = true;
        ordinary.inputs = vec![source.clone()];
        assert_eq!(
            fast_img_retry_before_scan(&ordinary)?,
            Some(FastImgRetryBeforeScan::RecoverChild)
        );
        assert_eq!(
            resolve_fast_img_output_for_run(&ordinary, &source)?,
            child.working_copy
        );
        let mut photos_location_check = ordinary.clone();
        photos_location_check.shortest_path = true;
        // Check the storage guard separately from the child's eventual delivery admission.
        validate_launcher_photos_working_copy_location(&photos_location_check)?;
        assert!(
            selected_failed_retry_parent(&ordinary, &source.join("b.jpg"))?.is_none(),
            "without a saved locator, a missing file must not be guessed to be its parent task"
        );
        let session = AppSession::start_in(&temp.path().join("logs"))?.for_run()?;
        let request = session.record_fast_img_failed_retry_request(&parent, &delivery, &source)?;
        let stats = ProcessorStats {
            reported: [true; 4],
            unprocessed: Some(0),
            ..ProcessorStats::default()
        };
        let payload = serde_json::json!({"schema_version":1,"parent_task_key":parent.task_key(),
            "request_key":parent.request_key(),"child_working_copy":child.working_copy,
            "newly_processed":0,"newly_delivered":0,"newly_saved_bytes":0});
        let line = format!("MFB_FAST_IMG_RETRY_REUSED={payload}");
        assert!(!session.record_fast_img_retry_outcome(
            "ordinary output",
            &stats,
            Some(&request)
        )?);
        assert!(
            session
                .record_fast_img_retry_outcome(&line, &stats, None)
                .is_err()
        );
        assert!(
            session
                .record_fast_img_retry_outcome(&format!("{line}\n{line}"), &stats, Some(&request))
                .is_err()
        );
        assert!(
            session
                .record_fast_img_retry_outcome(
                    &format!("{line}\nMFB_FAST_IMG_RESULT={{}}"),
                    &stats,
                    Some(&request)
                )
                .is_err()
        );
        let mut wrong = payload.clone();
        wrong["newly_processed"] = serde_json::json!(1);
        assert!(
            session
                .record_fast_img_retry_outcome(
                    &format!("MFB_FAST_IMG_RETRY_REUSED={wrong}"),
                    &stats,
                    Some(&request)
                )
                .is_err()
        );
        wrong = payload.clone();
        wrong["request_key"] = serde_json::json!("f".repeat(64));
        assert!(
            session
                .record_fast_img_retry_outcome(
                    &format!("MFB_FAST_IMG_RETRY_REUSED={wrong}"),
                    &stats,
                    Some(&request)
                )
                .is_err()
        );
        let changed_delivery = foundation::fast_img_store::FailedRetryDeliveryIntent::Photos {
            library_path: None,
            naming_policy: foundation::image::fast_img::photos_import_naming_policy_for(
                &foundation::runtime_config::PhotosPolicy::default(),
            ),
        };
        assert!(
            session
                .record_fast_img_failed_retry_request(&parent, &changed_delivery, &source)
                .is_err()
        );
        assert!(session.record_fast_img_retry_outcome(&line, &stats, Some(&request))?);
        assert_eq!(
            history_payloads(&session, "MFB_HISTORY_FAST_IMG_RETRY_REUSED").len(),
            1
        );
        assert_eq!(
            foundation::pipeline::verification::read_marker(&marker.working_copy)?,
            marker
        );
        assert!(!child.working_copy.exists());
        assert!(
            !source.exists(),
            "reused references must not recreate or inspect missing media roots"
        );
        Ok(())
    }

    #[test]
    fn filtered_adjacent_input_does_not_erase_completed_verification() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        use dev::infra::drag_drop::VerifyOutcome;
        let temp = tempfile::tempdir()?;
        let active = temp.path().join("active.jpg");
        let verified = temp.path().join("verified.jpg");
        fs::write(&active, b"synthetic steady content")?;
        fs::copy(&active, &verified)?;
        let matched = blake3::hash(&fs::read(&active)?) == blake3::hash(&fs::read(&verified)?);
        assert!(matched);
        let mut summary = PipelineSummary::default();
        merge_verification_outcome(
            &mut summary,
            &VerifyOutcome {
                warnings: Some(!matched),
                ..VerifyOutcome::default()
            },
        )?;
        let source = temp.path().join("filtered");
        fs::create_dir(&source)?;
        fs::write(source.join("details.txt"), b"retained")?;
        let mut args = Args::try_parse_from(["mfb", "--mode", "images"])?;
        args.inputs = vec![source.clone()];
        args.output = Some(temp.path().join("unused"));
        let session = AppSession::start_in(temp.path())?.for_run()?;
        let scans = scan_standard_inputs(std::slice::from_ref(&args), None, false)?;
        let finish = |summary: &mut PipelineSummary, completed: bool| {
            finish_standard_workers(
                temp.path(),
                Some(&session),
                std::slice::from_ref(&args),
                &scans,
                &[if completed {
                    InputWorkerOutcome::NoConversion
                } else {
                    InputWorkerOutcome::Incomplete
                }],
                summary,
                BatchErrorMode::LogAndContinue,
            )
        };
        finish(&mut summary, true)?;
        assert_eq!(summary.integrity_state, Some("CLEAN"));
        finish(&mut summary, false)?;
        assert_eq!(summary.integrity_state, None);
        finish(&mut summary, true)?;
        assert_eq!(summary.integrity_state, None);
        assert!(!args.output.as_ref().unwrap().exists());
        assert_eq!(fs::read(source.join("details.txt"))?, b"retained");
        let mut selected_scan = ContentScan {
            img_count: 1,
            ..ContentScan::default()
        };
        assert!(matches!(
            run_post_adjacent_steps(
                &args,
                temp.path(),
                &session,
                &selected_scan,
                &mut summary,
                false
            )?,
            AdjacentVerification::MissingOutput
        ));
        assert_eq!(summary.integrity_state, None);
        summary.add_image_stats(&ProcessorStats {
            succeeded: 1,
            reported: [true; 4],
            ..ProcessorStats::default()
        });
        let error = finish_standard_workers(
            temp.path(),
            Some(&session),
            std::slice::from_ref(&args),
            std::slice::from_ref(&selected_scan),
            &[InputWorkerOutcome::ReportedConversion],
            &mut summary,
            BatchErrorMode::LogAndContinue,
        )
        .expect_err("a reported conversion requires an output directory");
        assert!(format!("{error:#}").contains("expected output directory is missing"));
        assert!(summary.img.converted_bytes_invalid);
        assert_eq!(summary.total_count(0), Some(1));
        assert!(history_payloads(&session, "MFB_HISTORY_VERIFICATION").is_empty());
        selected_scan.img_count = 0;
        let output = args.output.as_ref().unwrap();
        fs::write(output, b"unexpected file")?;
        assert!(
            run_post_adjacent_steps(
                &args,
                temp.path(),
                &session,
                &selected_scan,
                &mut summary,
                false
            )
            .is_err()
        );
        assert_eq!(fs::read(output)?, b"unexpected file");
        assert_eq!(summary.integrity_state, None);
        Ok(())
    }

    #[test]
    fn integrity_only_warning_is_a_reportable_failure() {
        let mut summary = PipelineSummary {
            integrity_state: Some("WARNINGS"),
            integrity_issue_count: 56,
            ..PipelineSummary::default()
        };
        assert!(pipeline_summary_has_reportable_outcome(&summary));
        summary.integrity_state = Some("CLEAN");
        assert!(!pipeline_summary_has_reportable_outcome(&summary));
    }

    #[test]
    fn external_tool_snapshot_override_reaches_image_workers_only() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let input = temp.path().join("input");
        fs::create_dir(&input)?;
        let library = temp.path().join("Debug.photoslibrary");
        fs::create_dir(&library)?;
        for mode in ["auto", "images", "fast-img", "audit-photos-jxl"] {
            let mut args = Args::try_parse_from(["mfb", "--mode", mode, "--no-resume"])?;
            args.inputs = vec![if mode == "audit-photos-jxl" {
                library.clone()
            } else {
                input.clone()
            }];
            for value in [None, Some(false), Some(true)] {
                args.external_tool_snapshot = value;
                let commands = plan_cli_invocations(&args, temp.path(), None)?;
                assert!(
                    commands
                        .iter()
                        .any(|command| command.pipeline_label() == "IMG")
                );
                for command in commands {
                    let actual = command
                        .args
                        .iter()
                        .find(|argument| argument.starts_with("--external-tool-snapshot="));
                    let expected = value
                        .filter(|_| command.pipeline_label() == "IMG")
                        .map(|enabled| format!("--external-tool-snapshot={enabled}"));
                    assert_eq!(actual, expected.as_ref(), "{mode}");
                }
            }
        }
        let args =
            Args::try_parse_from(["mfb", "--mode", "videos", "--external-tool-snapshot=true"])?;
        assert!(validate_media_options(&args).is_err());
        Ok(())
    }

    #[test]
    fn explicit_gui_exploration_off_reaches_worker_and_dashboard() -> Result<()> {
        for (setting, enabled) in [(None, true), (Some("--gui-exploration=false"), false)] {
            let args = Args::try_parse_from(
                ["pemia", "--mode", "images", "/input"]
                    .into_iter()
                    .chain(setting),
            )?;
            let mut command = Vec::new();
            push_common_run_args(&mut command, &args, Path::new("/input"));
            assert_eq!(command.iter().any(|arg| arg == "--ultimate"), enabled);
            assert_eq!(build_runtime_dashboard(&args).ultimate, enabled);
        }
        Ok(())
    }

    #[test]
    fn restore_jpeg_dashboard_uses_restore_semantics() {
        let args = Args::try_parse_from([
            "drag_and_drop_processor",
            "--mode",
            "audit-photos-jxl",
            "--gui-exploration=true",
        ])
        .expect("parse restore-jpeg dashboard arguments");

        let dashboard = build_runtime_dashboard(&args);

        assert_eq!(dashboard.mode_label, "Photos JXL Audit");
        assert!(!dashboard.ultimate);
    }

    #[test]
    fn restore_jpeg_launch_output_is_selected_by_input_location() {
        let temp = tempfile::tempdir().unwrap();
        let local = temp.path().join("Album");
        let library = temp.path().join("Debug.photoslibrary");
        let library_asset = library.join("originals/photo.jxl");
        std::fs::create_dir_all(&local).unwrap();
        std::fs::create_dir_all(library_asset.parent().unwrap()).unwrap();
        std::fs::write(&library_asset, b"jxl").unwrap();

        assert!(resolve_restore_jpeg_launch_output(&local, None).is_err());

        for input in [&library, &library_asset] {
            let (output, is_photos) = resolve_restore_jpeg_launch_output(input, None).unwrap();
            assert!(is_photos);
            assert_eq!(output, None);
        }
    }

    #[test]
    fn retired_restore_mode_is_rejected() {
        assert!(Args::try_parse_from(["mfb", "--mode", "restore-jpeg"]).is_err());
    }

    #[test]
    fn busy_production_start_does_not_open_or_register_history() {
        let temp = tempfile::tempdir().unwrap();
        let result = start_leased_session(
            || Err::<(), _>(foundation::production_lock::ProductionTaskBusy.into()),
            || AppSession::start_in(temp.path()),
        );
        let Err(error) = result else {
            panic!("processing session started while the production lease was busy");
        };

        assert!(foundation::production_lock::is_production_task_busy(&error));
        assert_eq!(
            format!("{error:#}"),
            "MFB_PRODUCTION_TASK_BUSY: another Modern Format Boost production task is active"
        );
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 0);
    }

    #[test]
    fn standard_multi_input_plans_scan_and_route_every_input() {
        let temp = tempfile::tempdir().unwrap();
        let first = temp.path().join("Album");
        let second = temp.path().join("Other");
        let file = temp.path().join("standalone.bin");
        fs::create_dir(&first).unwrap();
        fs::create_dir(&second).unwrap();
        for path in [first.join("one.bin"), second.join("two.bin"), file.clone()] {
            fs::write(path, b"\xff\xd8\xff\xe0synthetic").unwrap();
        }
        let mut args = Args::try_parse_from(["mfb", "--mode", "images"]).unwrap();
        args.inputs = vec![first.clone(), second.clone(), file.clone()];
        let plans = standard_input_plans(&args).unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let scans = scan_standard_inputs(&plans, Some(&session), false).unwrap();
        assert_eq!(aggregate_content_scans(&scans).unwrap().img_count, 3);
        for fail_fast in [false, true] {
            let commands = plans
                .iter()
                .zip(&scans)
                .flat_map(|(plan, scan)| {
                    plan_routed_pipeline_commands(plan, Path::new("/repo"), scan, fail_fast)
                        .unwrap()
                })
                .collect::<Vec<_>>();
            assert_eq!(commands.len(), 3);
            for (index, command) in commands.iter().enumerate() {
                let input = if index == 2 {
                    plans[index].inputs[0].clone()
                } else {
                    plans[index].inputs[0].join(["one.bin", "two.bin"][index])
                };
                assert_eq!(PathBuf::from(&command.args[1]), input);
                let output = command
                    .args
                    .windows(2)
                    .find(|pair| pair[0] == "--output")
                    .unwrap();
                assert_eq!(
                    PathBuf::from(&output[1]),
                    *plans[index].output.as_ref().unwrap()
                );
            }
        }
        let first_audit = input_audit_session(Some(&session), 0, plans.len()).unwrap();
        let second_audit = input_audit_session(Some(&session), 1, plans.len()).unwrap();
        assert_ne!(first_audit.session_audit(), second_audit.session_audit());
        assert_eq!(first_audit.stamp(), second_audit.stamp());
        assert!(
            fs::read_to_string(first_audit.session_audit())
                .unwrap()
                .contains("one.bin")
        );
        assert!(
            !fs::read_to_string(second_audit.session_audit())
                .unwrap()
                .contains("one.bin")
        );
        for plan in &plans {
            assert!(!plan.output.as_ref().unwrap().exists());
        }
        args.output = Some(temp.path().join("Selected"));
        let plans = standard_input_plans(&args).unwrap();
        let resolved_root = temp.path().canonicalize().unwrap();
        assert_eq!(
            plans[0].output,
            Some(resolved_root.join("Selected/001_Album"))
        );
        assert_eq!(
            plans[1].output,
            Some(resolved_root.join("Selected/002_Other"))
        );
        assert!(!temp.path().join("Selected").exists());
    }

    #[test]
    fn overlapping_path_matches_exhaustive_component_comparison() {
        let candidates: Vec<PathBuf> = [
            "/fixture/a",
            "/fixture/ab",
            "/fixture/a/child",
            "/fixture/a/child/deep",
            "/fixture/b",
            "/fixture/b/child",
            "/fixture/middle",
            "/fixture/z",
        ]
        .into_iter()
        .map(PathBuf::from)
        .collect();
        let queries: Vec<PathBuf> = [
            "/fixture",
            "/fixture/a",
            "/fixture/ab",
            "/fixture/a/child",
            "/fixture/a/other",
            "/fixture/b",
            "/fixture/b/child/deep",
            "/fixture/c",
            "/fixture/y",
            "/fixture/z",
        ]
        .into_iter()
        .map(PathBuf::from)
        .collect();
        for mask in 0..(1usize << candidates.len()) {
            let set: BTreeSet<PathBuf> = candidates
                .iter()
                .enumerate()
                .filter(|(index, _)| mask & (1 << index) != 0)
                .map(|(_, path)| path.clone())
                .collect();
            if set.iter().enumerate().any(|(i, path)| {
                set.iter()
                    .skip(i + 1)
                    .any(|other| path.starts_with(other) || other.starts_with(path))
            }) {
                continue;
            }
            for query in &queries {
                let expected = set
                    .iter()
                    .any(|path| path.starts_with(query) || query.starts_with(path));
                assert_eq!(
                    overlapping_path(&set, query).is_some(),
                    expected,
                    "{set:?} {query:?}"
                );
            }
        }
    }

    #[test]
    fn standard_inventory_reports_and_archives_completed_roots() -> Result<()> {
        const CHILD: &str = "MFB_SYNTHETIC_INVENTORY_TEST";
        if std::env::var_os(CHILD).is_none() {
            let output = Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "tests::standard_inventory_reports_and_archives_completed_roots",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("MFB_SESSION_ID", "synthetic")
                .output()?;
            anyhow::ensure!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let stdout = String::from_utf8(output.stdout)?;
            let events: Vec<serde_json::Value> = stdout
                .lines()
                .filter_map(|line| line.strip_prefix("MFB_PROGRESS="))
                .map(serde_json::from_str)
                .collect::<std::result::Result<_, _>>()?;
            let events: Vec<_> = events
                .iter()
                .filter(|event| {
                    event["stage"] == "standard_input_inventory"
                        && (event["inspected_files"] == 0 || event["state"] == "finished")
                })
                .collect();
            assert_eq!(events.len(), 6);
            for (event, processed, total, inspected, state) in [
                (events[0], 0, 1, 0, "running"),
                (events[1], 1, 1, 3, "finished"),
                (events[2], 0, 2, 0, "running"),
                (events[3], 2, 2, 4, "finished"),
                (events[4], 0, 2, 0, "running"),
                (events[5], 1, 2, 3, "finished"),
            ] {
                assert_eq!(event["processed"], processed);
                assert_eq!(event["total"], total);
                assert_eq!(event["inspected_files"], inspected);
                assert_eq!(event["state"], state);
            }
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let source = temp.path().join("source");
        fs::create_dir(&source)?;
        fs::write(source.join("synthetic.jpg"), b"\xff\xd8\xff\xe0synthetic")?;
        fs::write(
            source.join("synthetic.mp4"),
            b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00isommp42",
        )?;
        fs::write(source.join("synthetic.xmp"), b"<xmp/>")?;
        let second = temp.path().join("second");
        fs::create_dir(&second)?;
        fs::write(second.join("other.jpg"), b"\xff\xd8\xff\xe0synthetic")?;
        let mut args = Args::try_parse_from(["mfb", "--mode", "images"])?;
        args.inputs = vec![source];
        let session = AppSession::start_in(&temp.path().join("logs"))?;
        scan_standard_inputs(std::slice::from_ref(&args), Some(&session), false)?;
        let mut second_args = args.clone();
        second_args.inputs = vec![second];
        scan_standard_inputs(&[args.clone(), second_args], Some(&session), false)?;
        let mut missing = args.clone();
        missing.inputs = vec![temp.path().join("missing")];
        assert!(scan_standard_inputs(&[args, missing], Some(&session), false).is_err());
        let bundle = session.archive()?.context("session archive missing")?;
        let log = fs::read_to_string(bundle.join(format!("MFB_Session_{}.log", session.stamp())))?;
        assert!(log.contains("STANDARD_INPUT_INVENTORY end completed=1/1 complete=true"));
        assert!(log.contains("STANDARD_INPUT_INVENTORY end completed=1/2 complete=false"));
        Ok(())
    }

    #[test]
    fn standard_multi_input_rejects_overlaps_and_late_scan_failure() {
        let temp = tempfile::tempdir().unwrap();
        let first = temp.path().join("Album");
        let second = temp.path().join("Other");
        fs::create_dir(&first).unwrap();
        fs::create_dir(&second).unwrap();
        let mut args = Args::try_parse_from(["mfb", "--mode", "auto"]).unwrap();
        args.inputs = vec![first.clone(), second.clone()];
        let plans = standard_input_plans(&args).unwrap();
        fs::remove_dir(&second).unwrap();
        assert!(scan_standard_inputs(&plans, None, false).is_err());
        assert!(!plans[0].output.as_ref().unwrap().exists());
        fs::create_dir(&second).unwrap();
        args.inputs = vec![first.clone(), first.clone()];
        assert!(standard_input_plans(&args).is_err());
        let nested = first.join("nested");
        fs::create_dir(&nested).unwrap();
        args.inputs = vec![first.clone(), nested];
        assert!(standard_input_plans(&args).is_err());
        args.inputs = vec![first.clone(), second.clone()];
        args.output = Some(first.join("outputs"));
        assert!(standard_input_plans(&args).is_err());
        args.in_place = true;
        args.output = Some(temp.path().join("selected"));
        assert!(standard_input_plans(&args).is_err());
        args.in_place = false;
        args.output = None;
        args.watch = true;
        assert!(standard_input_plans(&args).is_err());
        args.watch = false;
        args.in_place = true;
        assert!(
            standard_input_plans(&args)
                .unwrap()
                .iter()
                .all(|plan| plan.output.is_none())
        );
        #[cfg(unix)]
        {
            let alias = temp.path().join("alias");
            std::os::unix::fs::symlink(&first, &alias).unwrap();
            args.inputs = vec![first, alias];
            assert!(standard_input_plans(&args).is_err());
        }
    }

    #[test]
    fn standard_multi_input_aggregates_counts_and_verification_without_masking() {
        let mut first = ContentScan {
            img_count: 2,
            media_total_size: 10,
            ..ContentScan::default()
        };
        let second = ContentScan {
            vid_count: 3,
            media_total_size: 20,
            ..ContentScan::default()
        };
        let total = aggregate_content_scans(&[first.clone(), second.clone()]).unwrap();
        assert_eq!(
            (total.img_count, total.vid_count, total.media_total_size),
            (2, 3, 30)
        );
        first.media_total_size = u64::MAX;
        assert!(aggregate_content_scans(&[first, second]).is_err());
        let mut summary = PipelineSummary::default();
        let warned = dev::infra::drag_drop::VerifyOutcome {
            warnings: Some(true),
            issue_count: 2,
            ..Default::default()
        };
        let clean = dev::infra::drag_drop::VerifyOutcome {
            warnings: Some(false),
            ..Default::default()
        };
        merge_verification_outcome(&mut summary, &warned).unwrap();
        merge_verification_outcome(&mut summary, &clean).unwrap();
        assert_eq!(summary.integrity_state, Some("WARNINGS"));
        assert_eq!(summary.integrity_issue_count, 2);
        assert!(merge_verification_outcome(&mut summary, &Default::default()).is_err());
        summary.integrity_issue_count = usize::MAX;
        assert!(merge_verification_outcome(&mut summary, &warned).is_err());
        assert_eq!(summary.integrity_issue_count, usize::MAX);
    }

    #[test]
    fn scheduled_worker_requires_counts_to_cover_its_exact_admitted_inventory() -> Result<()> {
        let file = tempfile::NamedTempFile::new()?;
        let source = foundation::batch::DiscoveredSource::from_metadata(
            file.path(),
            &file.as_file().metadata()?,
        )?;
        let command =
            LaunchCommand::from_argv(vec!["img".into(), "run".into()])?.with_sources(vec![source]);
        let stats = ProcessorStats {
            succeeded: 1,
            reported: [true; 4],
            unprocessed: Some(0),
            ..ProcessorStats::default()
        };
        reconcile_scheduled_worker_inventory(&command, &mut stats.clone())?;
        let mut pending = ProcessorStats {
            succeeded: 0,
            unprocessed: Some(1),
            ..stats.clone()
        };
        reconcile_scheduled_worker_inventory(&command, &mut pending)?;
        assert_eq!(pending.unprocessed, Some(1));

        for mut mismatched in [
            ProcessorStats {
                succeeded: 2,
                ..stats.clone()
            },
            ProcessorStats {
                succeeded: 0,
                ..stats.clone()
            },
            ProcessorStats {
                unprocessed: None,
                ..stats.clone()
            },
            ProcessorStats {
                failed: usize::MAX,
                ..stats.clone()
            },
            ProcessorStats {
                reported: [true, true, false, true],
                ..stats.clone()
            },
        ] {
            mismatched.converted_bytes =
                Some(dev::infra::process_stream::ProcessorByteTotals::unknown());
            assert!(reconcile_scheduled_worker_inventory(&command, &mut mismatched).is_err());
            let counts = processor_history_counts(&mismatched, true);
            assert!(
                ["succeeded", "failed", "ignored", "skipped", "unprocessed"]
                    .into_iter()
                    .all(|key| counts[key].is_null())
            );
            assert_eq!(counts["exit_code"], 0);
            assert!(mismatched.converted_bytes.is_none());
            assert!(mismatched.converted_bytes_invalid);
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn scheduled_workers_continue_adjacent_vid_after_typed_rejection_only_with_permission()
    -> Result<()> {
        use foundation::batch::planned_source::{PlannedSource, encode_single_source_sidecars};
        use std::os::unix::fs::PermissionsExt;
        if isolated_state_test() {
            return Ok(());
        }
        let fixture = tempfile::tempdir()?;
        let worker = fixture.path().join("vid");
        let input = fixture.path().join("media");
        fs::create_dir(&input)?;
        fs::write(
            &worker,
            format!(
                r#"#!/bin/sh
case "$2" in
    */rejected.mov)
        if [ "$TEST_EDIT_XMP" = "1" ]; then echo changed > "$2.xmp"; fi
        echo '{}'
        printf 'Succeeded: 0\nSkipped: 0\nIgnored: 0\nFailed: 1\nUnprocessed: 0\n'
        exit 1 ;;
    */accepted.mov)
        printf 'Succeeded: 1\nSkipped: 0\nIgnored: 0\nFailed: 0\nUnprocessed: 0\n' ;;
    *) exit 9 ;;
esac
"#,
                foundation::report::FILE_REJECTION_RECEIPT
            ),
        )?;
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o700))?;
        let mut args = Args::try_parse_from(["ddp", "--mode", "videos"])?;
        args.inputs = vec![input.clone()];
        args.output = Some(fixture.path().join("out"));
        args.delete_source = true;
        fs::write(input.join("rejected.mov.xmp"), b"<xmp/>")?;
        let mut commands = Vec::new();
        for name in ["rejected.mov", "accepted.mov"] {
            let source = input.join(name);
            fs::write(&source, b"synthetic video")?;
            let observed = foundation::batch::DiscoveredSource::from_metadata(
                &source,
                &fs::metadata(&source)?,
            )?;
            let (xmp, aae) = encode_single_source_sidecars(&source)?;
            let mut cmd = LaunchCommand::from_argv(vec![
                worker.to_string_lossy().into_owned(),
                "run".into(),
                source.to_string_lossy().into_owned(),
                "--planned-source".into(),
                PlannedSource::encode(&observed)?,
                "--planned-xmp".into(),
                xmp,
                "--planned-aae".into(),
                aae,
            ])?
            .with_sources(vec![observed]);
            cmd.bind_standard_target(args.output.as_deref(), Some(&input), false);
            commands.push(cmd);
        }
        let log = BatchErrorMode::LogAndContinue;
        for (mode, edit) in [(log, false), (BatchErrorMode::FailFast, false), (log, true)] {
            let session = AppSession::start_in(fixture.path())?.for_run()?;
            let mut summary = PipelineSummary::default();
            let mut group = commands.clone();
            group[0]
                .env_overrides
                .push(("TEST_EDIT_XMP".into(), Some(u8::from(edit).to_string())));
            dev::app::worker::persist_standard_file_plans(
                std::slice::from_mut(&mut group),
                &session,
            )?;
            let mut pending = group.into_iter();
            let result = run_scheduled_workers(
                &mut pending,
                &args,
                Some(&session),
                Instant::now(),
                log,
                (log, mode),
                &mut summary,
                None,
            );
            assert_eq!(summary.vid.failed, 1);
            assert_eq!(fs::read(input.join("rejected.mov"))?, b"synthetic video");
            if edit || mode.is_fail_fast() {
                assert!(result.is_err());
                if edit {
                    assert!(
                        result
                            .unwrap_err()
                            .to_string()
                            .contains("companions changed")
                    );
                }
                assert_eq!(pending.len(), 1);
                assert_eq!(summary.vid.succeeded, 0);
            } else {
                let (error, converted) = result?;
                assert!(error.is_none() && converted);
                assert_eq!(pending.len(), 0);
                assert_eq!(summary.vid.succeeded, 1);
                assert_eq!(summary.inventory_failures.len(), 1);
                assert_eq!(
                    summary.inventory_failures[input.join("rejected.mov").to_str().unwrap()],
                    "worker_file_rejected",
                );
            }
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn scheduled_workers_isolate_only_a_confirmed_photos_file_rejection() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;
        if isolated_state_test() {
            return Ok(());
        }
        let _photos = foundation::common_utils::EnvGuard::set("PEMIA_ADVANCED_PHOTOS", "1");
        let fixture = tempfile::tempdir()?;
        let worker = fixture.path().join("img");
        let path = fixture.path().join("synthetic.jpg");
        fs::write(&path, b"synthetic media bytes")?;
        let observed =
            foundation::batch::DiscoveredSource::from_metadata(&path, &fs::metadata(&path)?)?;
        let command = LaunchCommand::from_argv(vec![
            worker.to_string_lossy().into_owned(),
            "run".into(),
            path.to_string_lossy().into_owned(),
        ])?
        .with_sources(vec![observed]);
        let mut args = Args::try_parse_from(["ddp", "--mode", "images", "synthetic.jpg"])?;
        let receipt = foundation::report::FILE_REJECTION_RECEIPT;
        let mode = BatchErrorMode::LogAndContinue;
        for (marker, resume, isolated) in [
            (receipt, false, true),
            ("", false, false),
            (receipt, true, false),
            ("PEMIA_WORKER_STOP=invalid", false, false),
        ] {
            fs::write(
                &worker,
                format!(
                    "#!/bin/sh\necho '{marker}'\nprintf 'Succeeded: 0\\nSkipped: 0\\nIgnored: 0\\nFailed: 1\\nUnprocessed: 0\\n'\nexit 1\n"
                ),
            )?;
            fs::set_permissions(&worker, fs::Permissions::from_mode(0o700))?;
            args.resume = resume;
            let mut summary = PipelineSummary::default();
            let session = AppSession::start_in(fixture.path())?.for_run()?;
            let (failure, converted) = run_scheduled_workers(
                [command.clone()],
                &args,
                Some(&session),
                Instant::now(),
                mode,
                (mode, mode),
                &mut summary,
                None,
            )?;
            assert_eq!(failure.is_none(), isolated);
            assert!(!converted);
            assert_eq!(
                summary
                    .inventory_failures
                    .contains_key(path.to_str().unwrap()),
                isolated
            );
            assert_eq!(summary.img.failed, 1);
        }
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn scheduled_workers_stop_on_impossible_bound_counts_even_in_record_and_continue() -> Result<()>
    {
        use std::os::unix::fs::PermissionsExt;

        if isolated_state_test() {
            return Ok(());
        }
        let fixture = tempfile::tempdir()?;
        let worker = fixture.path().join("img");
        fs::write(
            &worker,
            "#!/bin/sh\nprintf 'Succeeded: 2\\nSkipped: 0\\nIgnored: 0\\nFailed: 0\\nUnprocessed: 0\\n'\n",
        )?;
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o700))?;
        let path = fixture.path().join("synthetic.jpg");
        fs::write(&path, b"synthetic media bytes")?;
        let observed =
            foundation::batch::DiscoveredSource::from_metadata(&path, &fs::metadata(&path)?)?;
        let command = LaunchCommand::from_argv(vec![
            worker.to_string_lossy().into_owned(),
            "run".into(),
            path.to_string_lossy().into_owned(),
        ])?
        .with_sources(vec![observed]);
        let next = LaunchCommand::from_argv(vec![
            fixture
                .path()
                .join("missing/vid")
                .to_string_lossy()
                .into_owned(),
        ])?;
        let session = AppSession::start_in(fixture.path())?.for_run()?;
        let mut summary = PipelineSummary::default();
        let mode = BatchErrorMode::LogAndContinue;
        let error = run_scheduled_workers(
            vec![command, next],
            &Args::try_parse_from(["ddp", "--mode", "images", "--", "synthetic.jpg"])?,
            Some(&session),
            Instant::now(),
            mode,
            (mode, mode),
            &mut summary,
            None,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("2 file outcomes for 1 admitted file(s)")
        );
        assert_eq!(
            history_payloads(&session, "MFB_HISTORY_INVOCATION").len(),
            1
        );
        assert_eq!(summary.img_events, 1);
        assert_eq!(summary.vid_events, 0);
        assert_eq!(summary.total_count(0), None);
        assert_eq!(summary.total_unprocessed(), None);
        session.finish_log(&summary, None)?;
        let history = history_payloads(&session, "MFB_HISTORY_SUMMARY");
        assert!(history[0]["img"]["succeeded"].is_null());
        assert!(history[0]["img"]["unprocessed"].is_null());
        assert_eq!(history[0]["img"]["exit_code"], 0);
        assert_eq!(fs::read(&path)?, b"synthetic media bytes");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn scheduled_workers_keep_drained_outcomes_and_stop_before_the_next_worker() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;

        if isolated_state_test() {
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700))?;
        let img = temp.path().join("img");
        let vid = temp.path().join("vid");
        let control = temp.path().join("control");
        let next_request = temp.path().join("request.next");
        let _control = foundation::common_utils::EnvGuard::set(
            "MFB_BATCH_CONTROL_FILE",
            control.to_str().context("synthetic control path")?,
        );
        fs::write(
            &img,
            "#!/bin/sh\nprintf 'Succeeded: 1\\nSkipped: 0\\nIgnored: 0\\nFailed: 0\\nUnprocessed: 0\\n'\n",
        )?;
        fs::write(
            &vid,
            "#!/bin/sh\nprintf 'Succeeded: 2\\nSkipped: 0\\nIgnored: 0\\nFailed: 0\\nUnprocessed: 0\\n'\nprintf 'cancelled\\nsynthetic-stop' > \"$1\" && /bin/mv \"$1\" \"$2\"\n",
        )?;
        for worker in [&img, &vid] {
            fs::set_permissions(worker, fs::Permissions::from_mode(0o700))?;
        }
        fs::write(&control, "running\nsynthetic-start")?;

        let session = AppSession::start_in(temp.path())?.for_run()?;
        let args = Args::try_parse_from(["mfb", "--mode", "auto", "/synthetic/source"])?;
        let command = |path: &Path, arguments: &[&Path]| {
            LaunchCommand::from_argv(
                std::iter::once(path)
                    .chain(arguments.iter().copied())
                    .map(|arg| arg.to_string_lossy().into_owned())
                    .collect(),
            )
        };
        let outcome = run_with_history(&args, Some(&session), || {
            let mut summary = PipelineSummary::default();
            let modes = (
                BatchErrorMode::LogAndContinue,
                BatchErrorMode::LogAndContinue,
            );
            let commands = vec![
                command(&img, &[])?,
                command(&vid, &[&next_request, &control])?,
                command(&temp.path().join("missing/vid"), &[])?,
            ];
            let stopped = run_scheduled_workers(
                commands,
                &args,
                Some(&session),
                Instant::now(),
                modes.0,
                modes,
                &mut summary,
                None,
            )
            .unwrap_err();
            let collected = stopped
                .downcast_ref::<CollectedChildError>()
                .context("drained worker has no outcome")?;
            assert!(
                collected
                    .cause
                    .downcast_ref::<io::Error>()
                    .is_some_and(|error| error.kind() == io::ErrorKind::Interrupted)
            );
            assert_eq!(collected.stats.succeeded, 2);
            assert_eq!((summary.img_events, summary.vid_events), (1, 1));
            assert_eq!(summary.total_count(0), Some(3));

            // A separate invocation attempt reaches the pre-spawn boundary with
            // cancellation already pending. The unavailable binary must not be inspected.
            let rejected = run_scheduled_workers(
                vec![command(&temp.path().join("missing/vid"), &[])?],
                &args,
                Some(&session),
                Instant::now(),
                modes.0,
                modes,
                &mut summary,
                None,
            )
            .unwrap_err();
            assert!(rejected.is::<WorkerAdmissionStopped>());
            assert_eq!((summary.img_events, summary.vid_events), (1, 1));
            assert_eq!(summary.total_count(0), Some(3));
            session.finish_log(&summary, None)?;
            Err(stopped)
        });
        assert!(outcome.unwrap_err().is::<CollectedChildError>());
        let executions = history_payloads(&session, "MFB_HISTORY_WORKER_EXECUTION");
        assert_eq!(executions.len(), 4);
        assert_eq!(
            executions
                .iter()
                .filter(|entry| entry["state"] == "exited" && entry["exit_code"] == 0)
                .count(),
            2
        );
        assert_eq!(
            history_payloads(&session, "MFB_HISTORY_INVOCATION").len(),
            2
        );
        let history = history_payloads(&session, "MFB_HISTORY_SUMMARY");
        assert_eq!(history[0]["img"]["succeeded"], 1);
        assert_eq!(history[0]["vid"]["succeeded"], 2);
        assert_eq!(
            history_payloads(&session, "MFB_HISTORY_FINISHED")[0]["outcome"],
            "cancelled"
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn fast_img_early_retry_preserves_worker_counts_without_confirming_delivery() -> Result<()> {
        use std::os::unix::fs::PermissionsExt;

        if isolated_state_test() {
            return Ok(());
        }
        let fixture = tempfile::tempdir()?;
        fs::set_permissions(fixture.path(), fs::Permissions::from_mode(0o700))?;
        let worker = fixture.path().join("img");
        let control = fixture.path().join("control");
        let next = fixture.path().join("control.next");
        let _control = foundation::common_utils::EnvGuard::set(
            "MFB_BATCH_CONTROL_FILE",
            control.to_str().context("synthetic control path")?,
        );
        fs::write(
            &worker,
            "#!/bin/sh\nprintf 'Succeeded: 2\\nSkipped: 0\\nIgnored: 0\\nFailed: 0\\nUnprocessed: 0\\n'\nif [ \"$1\" = cancel ]; then\n  printf 'cancelled\\nsynthetic-stop' > \"$2\" && /bin/mv \"$2\" \"$3\"\nfi\n",
        )?;
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o700))?;
        let args = Args::try_parse_from(["mfb", "--mode", "fast-img", "/synthetic/source"])?;
        for (request, expected_outcome, expected_error) in [
            ("cancel", "cancelled", "batch cancelled at a safe boundary"),
            ("finish", "failed", "required durable outcome receipt"),
        ] {
            fs::write(&control, "running\nsynthetic-start")?;
            let logs = fixture.path().join(request);
            let session = AppSession::start_in(&logs)?.for_run()?;
            let command = LaunchCommand::from_argv(vec![
                worker.to_str().context("synthetic worker path")?.to_owned(),
                request.to_owned(),
                next.to_str()
                    .context("synthetic next control path")?
                    .to_owned(),
                control
                    .to_str()
                    .context("synthetic control path")?
                    .to_owned(),
            ])?;
            let cursor = dev::infra::history_store::session_output_cursor(
                session.log_dir(),
                session.stamp(),
            )?;
            let error = run_with_history(&args, Some(&session), || {
                let outcome = command
                    .run_collecting(false, Some(&session), false)
                    .map(|stats| FastImgTaskOutcome {
                        stats,
                        output: fixture.path().join("unused-output"),
                        retry_request: None,
                    });
                finish_fast_img_retry_before_scan(
                    ResultMedia::checkpoint(&args.mode),
                    &session,
                    FastImgRetryBeforeScan::RecoverChild,
                    Some(cursor),
                    outcome,
                )
            })
            .unwrap_err();
            assert!(format!("{error:#}").contains(expected_error));
            let executions = history_payloads(&session, "MFB_HISTORY_WORKER_EXECUTION");
            assert!(
                executions
                    .iter()
                    .any(|event| event["state"] == "exited" && event["exit_code"] == 0)
            );
            let summaries = history_payloads(&session, "MFB_HISTORY_SUMMARY");
            let [summary] = summaries.as_slice() else {
                bail!("expected one processor summary");
            };
            assert_eq!(summary["img"]["succeeded"], 2);
            assert_eq!(summary["img"]["failed"], 0);
            assert_eq!(summary["img"]["unprocessed"], 0);
            assert!(summary["integrity"]["state"].is_null());
            assert_eq!(
                history_payloads(&session, "MFB_HISTORY_FINISHED")[0]["outcome"],
                expected_outcome
            );
            assert!(history_payloads(&session, "MFB_HISTORY_OUTPUT_CLEANUP").is_empty());
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn standard_multi_input_finalizes_only_successful_worker_scopes() -> Result<()> {
        const FIXTURE_ROOT: &str = "MFB_TEST_STANDARD_PARTIAL_FINALIZATION_ROOT";
        if let Some(root) = std::env::var_os(FIXTURE_ROOT) {
            let root = PathBuf::from(root);
            let inputs = ["first", "failed", "last", "failed_again"]
                .map(|name| root.join("inputs").join(name));
            for input in &inputs {
                fs::create_dir_all(input)?;
                fs::write(input.join("photo.jpg"), b"\xff\xd8\xff\xe0synthetic")?;
                fs::write(input.join("data.txt"), b"synthetic adjacent side file")?;
            }
            let output = root.join("outputs");
            let mut args = Args::try_parse_from([
                "drag_and_drop_processor",
                "--mode",
                "images",
                "--img-error-mode",
                "log-and-continue",
            ])?;
            args.inputs = inputs.to_vec();
            args.output = Some(output);
            let planned = standard_input_plans(&args)?;
            let session = AppSession::start_in(&root.join("logs"))?;
            let error = run_drag_drop(&args, Some(&session), None).unwrap_err();
            anyhow::ensure!(
                error.to_string().starts_with("Batch total: 2 failed files")
                    && format!("{error:#}").contains("reported 1 failed file(s)"),
                "unexpected workflow error: {error:#}"
            );

            let receipts = history_payloads(&session, "MFB_HISTORY_VERIFICATION");
            let summary = history_payloads(&session, "MFB_HISTORY_SUMMARY");
            let finished = history_payloads(&session, "MFB_HISTORY_FINISHED");
            assert_eq!(receipts.len(), 2);
            for (receipt, index) in receipts.iter().zip([0, 2]) {
                let output = planned[index]
                    .output
                    .as_ref()
                    .context("missing planned output")?;
                assert_eq!(
                    receipt["source_path"],
                    serde_json::to_value(&inputs[index])?
                );
                assert_eq!(receipt["output_path"], serde_json::to_value(output)?);
                assert_eq!(receipt["run_id"], finished[0]["run_id"]);
                assert_eq!(receipt["count_status"], "MATCH");
                assert_eq!(
                    fs::read(output.join("data.txt"))?,
                    b"synthetic adjacent side file"
                );
            }
            let failed_output = planned[1]
                .output
                .as_ref()
                .context("missing failed scope output")?;
            assert!(failed_output.join("partial.jpg").is_file());
            assert!(!failed_output.join("data.txt").exists());
            assert_eq!(summary[0]["img"]["succeeded"], 2);
            assert_eq!(summary[0]["img"]["failed"], 2);
            assert!(summary[0]["integrity"]["state"].is_null());
            assert_eq!(finished[0]["outcome"], "failed");

            // An all-skipped output still requires directory verification. Only
            // a reported conversion should require a deletion receipt.
            let retained = root.join("retained");
            let output = root.join("preserved");
            fs::create_dir(&retained)?;
            fs::create_dir(&output)?;
            fs::copy(inputs[0].join("photo.jpg"), retained.join("photo.jpg"))?;
            fs::copy(retained.join("photo.jpg"), output.join("photo.jpg"))?;
            args.inputs = vec![retained.clone()];
            args.output = Some(output);
            args.delete_source = true;
            let plans = std::slice::from_ref(&args);
            let scans = scan_standard_inputs(plans, None, false)?;
            let finish = |worker| -> Result<()> {
                let session = AppSession::start_in(&root.join("logs"))?.for_run()?;
                let mut summary = PipelineSummary::default();
                finish_standard_workers(
                    &root.join("Synthetic.app/Contents/Resources"),
                    Some(&session),
                    plans,
                    &scans,
                    &[worker],
                    &mut summary,
                    BatchErrorMode::LogAndContinue,
                )?;
                assert_eq!(summary.integrity_state, Some("CLEAN"));
                Ok(())
            };
            finish(InputWorkerOutcome::NoConversion)?;
            assert!(finish(InputWorkerOutcome::ReportedConversion).is_err());
            assert!(retained.join("photo.jpg").is_file());
            return Ok(());
        }

        use std::os::unix::fs::PermissionsExt;
        let fixture = tempfile::tempdir()?;
        let root = fixture.path().canonicalize()?;
        let resources = root.join("Synthetic.app/Contents/Resources");
        fs::create_dir_all(&resources)?;
        let launcher = resources.join("drag_and_drop_processor");
        fs::copy(std::env::current_exe()?, &launcher)?;
        for (name, script) in [
            (
                "img",
                r#"#!/bin/sh
case "$1" in
    restore-timestamps) exit 0 ;;
    run) source="$2"; shift 2 ;;
    *) exit 2 ;;
esac
[ "$1" = "--output" ] || exit 3
mkdir -p "$2" || exit 3
case "$source" in
    */failed/*|*/failed_again/*)
        printf 'synthetic partial output' > "$2/partial.jpg" || exit 3
        printf 'Succeeded: 0\nFailed: 1\nSkipped: 0\nIgnored: 0\nUnprocessed: 0\n'
        exit 1 ;;
esac
cp "$source" "$2/photo.jpg" || exit 3
printf 'Succeeded: 1\nFailed: 0\nSkipped: 0\nIgnored: 0\nUnprocessed: 0\n'
"#,
            ),
            (
                "verify",
                r#"#!/bin/sh
[ "$1" = "--verify" ] && [ -f "$2/photo.jpg" ] && [ -f "$3/photo.jpg" ] || exit 3
case "$2" in */failed) exit 4 ;; esac
printf '%s\n' 'MFB_INTEGRITY_SUMMARY_JSON {"has_warnings":false,"issue_count":0,"source_count":1,"optimized_count":1,"skipped_count":0,"failed_count":0,"source_remaining_count":1,"verified_deleted_count":0,"count_status":"MATCH"}'
"#,
            ),
        ] {
            let path = resources.join(name);
            fs::write(&path, script)?;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o700))?;
        }
        let thread = std::thread::current();
        let name = thread.name().context("test name")?;
        let mut child = std::process::Command::new(launcher);
        for (key, _) in std::env::vars_os() {
            if key.to_string_lossy().starts_with("MFB_") {
                child.env_remove(key);
            }
        }
        let result = child
            .args([name, "--exact", "--nocapture", "--test-threads=1"])
            .env(FIXTURE_ROOT, &root)
            .env("MFB_HOME_ROOT", root.join("state"))
            .env("MFB_LOG_DIR", root.join("logs"))
            .output()?;
        anyhow::ensure!(
            result.status.success() && String::from_utf8_lossy(&result.stdout).contains("1 passed"),
            "synthetic launcher test failed:\n{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        Ok(())
    }

    #[test]
    fn standard_multi_input_cancellation_keeps_completed_worker_counts() -> Result<()> {
        if isolated_state_test() {
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(temp.path(), fs::Permissions::from_mode(0o700))?;
        }
        let source_a = temp.path().join("first");
        let source_b = temp.path().join("second");
        for source in [&source_a, &source_b] {
            fs::create_dir(source)?;
            fs::write(source.join("original.txt"), b"synthetic retained original")?;
        }
        let mut args = Args::try_parse_from(["mfb", "--mode", "images"])?;
        args.inputs = vec![source_a, source_b];
        let plans = standard_input_plans(&args)?;
        for plan in &plans {
            fs::create_dir(plan.output.as_ref().context("missing fixture output")?)?;
        }
        let session = AppSession::start_in(temp.path())?.for_run()?;
        let scans = scan_standard_inputs(&plans, Some(&session), false)?;
        let control = temp.path().join("control");
        fs::write(&control, "running\nsynthetic-running")?;
        let _control = foundation::common_utils::EnvGuard::set(
            "MFB_BATCH_CONTROL_FILE",
            control.to_str().context("test control path is not UTF-8")?,
        );
        let outcome = run_with_history(&args, Some(&session), || {
            let mut summary = PipelineSummary::default();
            let stats = ProcessorStats {
                succeeded: 2,
                reported: [true; 4],
                ..ProcessorStats::default()
            };
            summary.add_image_stats(&stats);
            // The first and second media workers passed before a stop request
            // arrived. Adjacent handoff and verification have not started.
            let request = control.with_extension("next");
            fs::write(&request, "cancelled\nsynthetic-stop")?;
            fs::rename(request, &control)?;
            let result = finish_standard_workers(
                temp.path(),
                Some(&session),
                &plans,
                &scans,
                &[InputWorkerOutcome::ReportedConversion; 2],
                &mut summary,
                BatchErrorMode::LogAndContinue,
            );
            session.finish_log(&summary, None)?;
            result
        });
        assert!(
            outcome
                .unwrap_err()
                .downcast_ref::<io::Error>()
                .is_some_and(|error| error.kind() == io::ErrorKind::Interrupted)
        );
        assert_eq!(
            history_payloads(&session, "MFB_HISTORY_FINISHED")[0]["outcome"],
            "cancelled"
        );
        assert_eq!(
            history_payloads(&session, "MFB_HISTORY_SUMMARY")[0]["img"]["succeeded"],
            2
        );
        assert!(history_payloads(&session, "MFB_HISTORY_VERIFICATION").is_empty());
        for (index, plan) in plans.iter().enumerate() {
            let output = plan.output.as_ref().context("missing fixture output")?;
            assert!(fs::read_dir(output)?.next().is_none());
            let scoped = input_audit_session(Some(&session), index, plans.len()).unwrap();
            let audit = fs::read_to_string(scoped.session_audit())?;
            assert!(!audit.contains("HANDOFF_PRESERVE") && !audit.contains("RSYNC_START"));
            assert_eq!(
                fs::read(plan.inputs[0].join("original.txt"))?,
                b"synthetic retained original"
            );
        }
        Ok(())
    }

    #[test]
    fn standard_multi_input_records_resolved_plan_before_early_failure() {
        let temp = tempfile::tempdir().unwrap();
        let first = temp.path().join("Album");
        let second = temp.path().join("Other");
        fs::create_dir(&first).unwrap();
        fs::create_dir(&second).unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let mut args =
            Args::try_parse_from(["mfb", "--mode", "images", "--photos-backend", "native"])
                .unwrap();
        args.inputs = vec![first.join("."), second.clone()];
        assert!(run_drag_drop(&args, Some(&session), None).is_err());
        let plans = history_payloads(&session, "MFB_HISTORY_INPUT_PLAN");
        let contexts = history_payloads(&session, "MFB_HISTORY_CONTEXT");
        assert_eq!(plans[0]["inputs"][0]["source"], contexts[0]["inputs"][0]);
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0]["inputs"].as_array().unwrap().len(), 2);
        assert_eq!(
            plans[0]["inputs"][1]["source"],
            serde_json::to_value(second).unwrap()
        );
        assert_eq!(
            plans[0]["inputs"][0]["output"],
            serde_json::to_value(temp.path().canonicalize().unwrap().join("Album_optimized"))
                .unwrap()
        );
        assert_eq!(plans[0]["inputs"][0]["requires_verification"], true);
        assert_eq!(
            history_payloads(&session, "MFB_HISTORY_FINISHED")[0]["outcome"],
            "failed"
        );
        assert!(!temp.path().join("Album_optimized").exists());
    }

    #[test]
    #[serial]
    fn standard_multi_input_locks_cover_every_in_place_source() {
        if isolated_state_test() {
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let _state = foundation::common_utils::EnvGuard::set(
            foundation::constants::ENV_MFB_HOME_ROOT,
            temp.path().join("state").to_str().unwrap(),
        );
        let first = temp.path().join("Album");
        let second = temp.path().join("Other");
        fs::create_dir(&first).unwrap();
        fs::create_dir(&second).unwrap();
        let mut args = Args::try_parse_from(["mfb", "--mode", "images", "--in-place"]).unwrap();
        args.inputs = vec![first.clone(), second.clone()];
        let first_lock = acquire_global_lock(&first).unwrap();
        let other_locks = acquire_standard_input_locks(&args, Some(&first_lock)).unwrap();
        assert_eq!(other_locks.len(), 1);
        assert!(acquire_global_lock(&first).is_err());
        assert!(acquire_global_lock(&second).is_err());
        drop(other_locks);
        let second_lock = acquire_global_lock(&second).unwrap();
        assert!(acquire_standard_input_locks(&args, Some(&first_lock)).is_err());
        drop(second_lock);
        drop(first_lock);
        assert_eq!(acquire_standard_input_locks(&args, None).unwrap().len(), 2);
        args.dry_run = true;
        assert!(
            acquire_standard_input_locks(&args, None)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn standard_adjacent_output_is_bound_for_entire_run() {
        let temp = tempfile::tempdir().unwrap();
        let input = temp.path().join("Album");
        fs::create_dir(&input).unwrap();
        let mut args = Args::try_parse_from(["mfb", "--mode", "auto"]).unwrap();
        args.inputs = vec![input.clone()];
        fs::create_dir(temp.path().join("Album_optimized")).unwrap();
        let args = bind_processing_output(&args).unwrap();
        assert_eq!(args.output, Some(temp.path().join("Album_optimized_2")));
        fs::write(input.join("synthetic.jpg"), b"\xff\xd8\xff\xe0synthetic").unwrap();
        fs::write(
            input.join("synthetic.mp4"),
            b"\x00\x00\x00\x14ftypisom\x00\x00\x00\x00isom",
        )
        .unwrap();
        let scan = dev::infra::drag_drop::inspect_content(&input, ProcessingFilter::Both).unwrap();
        assert_eq!((scan.img_count, scan.vid_count), (1, 1));
        let commands =
            plan_routed_pipeline_commands(&args, Path::new("/repo"), &scan, false).unwrap();
        assert_eq!(commands.len(), 2);
        let output = args.output.as_ref().unwrap();
        assert!(!output.exists());
        assert_eq!(output_resource_check_dir(output).unwrap(), temp.path());
        fs::create_dir(output).unwrap();
        assert_eq!(adjacent_output_dir(&args), *output);
        for command in commands
            .into_iter()
            .chain(plan_routed_pipeline_commands(&args, Path::new("/repo"), &scan, true).unwrap())
        {
            let output_arg = command
                .args
                .windows(2)
                .find(|pair| pair[0] == "--output")
                .unwrap();
            assert_eq!(PathBuf::from(&output_arg[1]), *output);
        }
        let session = AppSession::start_in(temp.path()).unwrap();
        run_with_history(&args, Some(&session), || Ok(())).unwrap();
        let contexts = history_payloads(&session, "MFB_HISTORY_CONTEXT");
        assert_eq!(contexts[0]["output"], serde_json::to_value(output).unwrap());
    }

    #[test]
    fn standard_output_binding_preserves_explicit_in_place_multi_and_file_inputs() {
        let temp = tempfile::tempdir().unwrap();
        let first = temp.path().join("Album");
        let second = temp.path().join("Other");
        let file = temp.path().join("synthetic.png");
        fs::create_dir(&first).unwrap();
        fs::create_dir(&second).unwrap();
        fs::write(&file, b"\x89PNG\r\n\x1a\n").unwrap();
        let mut args = Args::try_parse_from(["mfb", "--mode", "images"]).unwrap();
        args.inputs = vec![first.clone()];
        args.output = Some(temp.path().join("Selected"));
        assert_eq!(bind_processing_output(&args).unwrap().output, args.output);
        args.output = None;
        args.in_place = true;
        assert!(bind_processing_output(&args).unwrap().output.is_none());
        args.in_place = false;
        args.inputs = vec![first.clone(), second];
        let bound = bind_processing_output(&args).unwrap();
        assert!(bound.output.is_none());
        let commands = plan_cli_invocations(&bound, Path::new("/repo"), None).unwrap();
        assert_eq!(commands.len(), 2);
        assert!(
            commands
                .iter()
                .all(|command| !command.args.iter().any(|arg| arg == "--output"))
        );
        args.inputs = vec![file];
        let original = plan_cli_invocations(&args, Path::new("/repo"), None).unwrap();
        let bound = bind_processing_output(&args).unwrap();
        assert!(bound.output.is_none());
        assert_eq!(
            plan_cli_invocations(&bound, Path::new("/repo"), None).unwrap()[0].args,
            original[0].args
        );
        args.inputs = vec![first];
        args.mode = LaunchMode::FastImg;
        assert!(bind_processing_output(&args).unwrap().output.is_none());
    }

    #[test]
    fn standard_output_binding_records_selected_path_before_processing_failure() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let input = temp.path().join("Album");
        fs::create_dir(&input).unwrap();
        let mut args =
            Args::try_parse_from(["mfb", "--mode", "images", "--photos-backend", "native"])
                .unwrap();
        args.inputs = vec![input];
        let error = run_drag_drop(&args, Some(&session), None).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Photos import settings require --mode fast-img")
        );
        let output = temp.path().join("Album_optimized");
        let contexts = history_payloads(&session, "MFB_HISTORY_CONTEXT");
        assert_eq!(
            contexts[0]["output"],
            serde_json::to_value(&output).unwrap()
        );
        assert!(!output.exists());
        assert_eq!(
            history_payloads(&session, "MFB_HISTORY_FINISHED")[0]["outcome"],
            "failed"
        );
    }

    #[test]
    fn output_resource_directory_is_read_only_and_rejects_invalid_ancestors() {
        let temp = tempfile::tempdir().unwrap();
        let output = temp.path().join("new/nested/output");
        assert_eq!(output_resource_check_dir(&output).unwrap(), temp.path());
        assert!(!temp.path().join("new").exists());
        assert_eq!(output_resource_check_dir(temp.path()).unwrap(), temp.path());
        let file = temp.path().join("file");
        fs::write(&file, b"synthetic").unwrap();
        assert!(output_resource_check_dir(&file).is_err());
        assert!(output_resource_check_dir(&file.join("output")).is_err());
        assert!(output_resource_check_dir(Path::new("invalid\0output")).is_err());
        #[cfg(unix)]
        {
            let dangling = temp.path().join("dangling");
            std::os::unix::fs::symlink(temp.path().join("missing"), &dangling).unwrap();
            assert!(output_resource_check_dir(&dangling).is_err());
            assert!(output_resource_check_dir(&dangling.join("output")).is_err());
            let link = temp.path().join("directory-link");
            std::os::unix::fs::symlink(temp.path(), &link).unwrap();
            assert_eq!(
                output_resource_check_dir(&link.join("output")).unwrap(),
                link
            );
        }
    }

    #[test]
    fn test_auto_directory_defaults_to_rust_img_and_vid_cli() {
        let temp = tempfile::tempdir().unwrap();
        let input = temp.path().join("Album");
        std::fs::create_dir(&input).unwrap();
        let args = Args {
            inputs: vec![input],
            mode: LaunchMode::Auto,
            output: Some(PathBuf::from("/tmp/Album_optimized")),
            backup: None,
            archive: true,
            shortest_path: false,
            delete_source: false,
            retry: false,
            retry_failed: false,
            retry_failed_parent: None,
            recover_photos_cleanup: false,
            force: false,
            dry_run: true,
            plan_json: false,
            delivery_preview: false,
            inspector_view: false,
            inspect_saved_photos: None,
            inspect_failed_inputs: false,
            migrate_fast_img_state: false,
            resume: false,
            no_resume: false,
            ultimate: None,
            in_place: false,
            verbose: false,
            base_dir: None,
            plain: true,
            watch: false,
            images_only: false,
            videos_only: false,
            strategy: None,
            photos_album_id: None,
            photos_folder_id: None,
            img_config: None,
            vid_config: None,
            img_tools: Vec::new(),
            vid_tools: Vec::new(),
            performance: Default::default(),
            cache: Default::default(),
            merge_xmp: None,
            prefer_mov: None,
            special_media: None,
            external_tool_snapshot: None,
            img_fallback_policy: None,
            img_tool_policy: None,
            img_jpeg_effort: None,
            img_jpeg_effort_search: None,
            img_jxl_distance: None,
            img_jxl_effort: None,
            img_jxl_effort_search: None,
            img_quality_search: None,
            img_avif_speed: None,
            img_quality_heuristic: None,
            img_allow_database: None,
            img_allow_size_tolerance: None,
            img_size_tolerance_bytes: None,
            photos: Default::default(),
            img_error_mode: None,
            vid_error_mode: None,
            vid_codec: None,
            vid_force_ms_ssim_long: None,
        };

        let commands = plan_cli_invocations(&args, Path::new("/repo"), None).unwrap();
        assert_eq!(commands.len(), 2);
        assert_eq!(
            commands[0].program,
            PathBuf::from("/repo/target/release/img")
        );
        assert_eq!(
            commands[1].program,
            PathBuf::from("/repo/target/release/vid")
        );
        assert!(commands[0].args.iter().any(|i| i == "run"));
        assert!(commands[1].args.iter().any(|i| i == "run"));
        assert!(commands[0].args.iter().any(|i| i == "--archive"));
        assert!(commands[1].args.iter().any(|i| i == "--archive"));
        assert!(commands[0].args.iter().any(|i| i == "--plain"));
        assert!(commands[1].args.iter().any(|i| i == "--plain"));
    }

    #[test]
    fn test_workspace_tool_modes_delegate_to_rust_bins() {
        let target = PathBuf::from("/input/Album");
        let modes = [
            (
                LaunchMode::Collect,
                Some(PathBuf::from("/backup/Album")),
                "/repo/target/release/collect_optimized",
                vec![
                    "/input/Album",
                    "/input/Album_recovery_originals",
                    "--yes",
                    "--backup",
                    "/backup/Album",
                ],
            ),
            (
                LaunchMode::Compare,
                Some(PathBuf::from("/backup/Album.photoslibrary")),
                "/repo/target/release/collect_optimized",
                vec![
                    "/input/Album.photoslibrary",
                    "/input/Album.photoslibrary_backup_comparison",
                    "--yes",
                    "--backup",
                    "/backup/Album.photoslibrary",
                    "--compare",
                ],
            ),
            (
                LaunchMode::MergeXmp,
                None,
                "/repo/target/release/merge_xmp",
                vec!["/input/Album"],
            ),
            (
                LaunchMode::IcloudImport,
                None,
                "/repo/target/release/icloud_import",
                vec!["/input/Album"],
            ),
        ];

        for (mode, backup, program, expected_args) in modes {
            let input = if mode == LaunchMode::Compare {
                PathBuf::from("/input/Album.photoslibrary")
            } else {
                target.clone()
            };
            let args = Args {
                inputs: vec![input],
                mode,
                output: None,
                backup,
                archive: false,
                shortest_path: false,
                delete_source: false,
                retry: false,
                retry_failed: false,
                retry_failed_parent: None,
                recover_photos_cleanup: false,
                force: false,
                dry_run: true,
                plan_json: false,
                delivery_preview: false,
                inspector_view: false,
                inspect_saved_photos: None,
                inspect_failed_inputs: false,
                migrate_fast_img_state: false,
                resume: false,
                no_resume: false,
                ultimate: None,
                in_place: false,
                verbose: false,
                base_dir: None,
                plain: true,
                watch: false,
                images_only: false,
                videos_only: false,
                strategy: None,
                photos_album_id: None,
                photos_folder_id: None,
                img_config: None,
                vid_config: None,
                img_tools: Vec::new(),
                vid_tools: Vec::new(),
                performance: Default::default(),
                cache: Default::default(),
                merge_xmp: None,
                prefer_mov: None,
                special_media: None,
                external_tool_snapshot: None,
                img_fallback_policy: None,
                img_tool_policy: None,
                img_jpeg_effort: None,
                img_jpeg_effort_search: None,
                img_jxl_distance: None,
                img_jxl_effort: None,
                img_jxl_effort_search: None,
                img_quality_search: None,
                img_avif_speed: None,
                img_quality_heuristic: None,
                img_allow_database: None,
                img_allow_size_tolerance: None,
                img_size_tolerance_bytes: None,
                photos: Default::default(),
                img_error_mode: None,
                vid_error_mode: None,
                vid_codec: None,
                vid_force_ms_ssim_long: None,
            };
            let commands = plan_cli_invocations(&args, Path::new("/repo"), None).unwrap();
            assert_eq!(commands.len(), 1);
            assert_eq!(commands[0].program, PathBuf::from(program));
            assert_eq!(commands[0].args, expected_args);
        }
    }

    #[test]
    fn compare_planner_rejects_folder_inputs() {
        let args = Args {
            inputs: vec![PathBuf::from("/input/Album")],
            mode: LaunchMode::Compare,
            output: None,
            backup: Some(PathBuf::from("/backup/Album")),
            archive: false,
            shortest_path: false,
            delete_source: false,
            retry: false,
            retry_failed: false,
            retry_failed_parent: None,
            recover_photos_cleanup: false,
            force: false,
            dry_run: true,
            plan_json: false,
            delivery_preview: false,
            inspector_view: false,
            inspect_saved_photos: None,
            inspect_failed_inputs: false,
            migrate_fast_img_state: false,
            resume: false,
            no_resume: false,
            ultimate: None,
            in_place: false,
            verbose: false,
            base_dir: None,
            plain: true,
            watch: false,
            images_only: false,
            videos_only: false,
            strategy: None,
            photos_album_id: None,
            photos_folder_id: None,
            img_config: None,
            vid_config: None,
            img_tools: Vec::new(),
            vid_tools: Vec::new(),
            performance: Default::default(),
            cache: Default::default(),
            merge_xmp: None,
            prefer_mov: None,
            special_media: None,
            external_tool_snapshot: None,
            img_fallback_policy: None,
            img_tool_policy: None,
            img_jpeg_effort: None,
            img_jpeg_effort_search: None,
            img_jxl_distance: None,
            img_jxl_effort: None,
            img_jxl_effort_search: None,
            img_quality_search: None,
            img_avif_speed: None,
            img_quality_heuristic: None,
            img_allow_database: None,
            img_allow_size_tolerance: None,
            img_size_tolerance_bytes: None,
            photos: Default::default(),
            img_error_mode: None,
            vid_error_mode: None,
            vid_codec: None,
            vid_force_ms_ssim_long: None,
        };
        let error = plan_cli_invocations(&args, Path::new("/repo"), None)
            .expect_err("folder comparison must be rejected before spawning a worker");
        assert!(
            error
                .to_string()
                .contains("only supports comparing two Photos libraries")
        );
    }

    #[test]
    fn test_maintenance_tool_modes_delegate_to_rust_bins() {
        let target = PathBuf::from("/input/Album");
        let modes = [
            (
                LaunchMode::Diagnostic,
                "/repo/target/release/verify",
                vec!["--verify", "/input/Album", "--mode", "both"],
            ),
            (
                LaunchMode::CacheClean,
                "/repo/target/release/cache_cleaner",
                vec![],
            ),
            (
                LaunchMode::DatabaseManager,
                "/repo/target/release/database_manager",
                vec![],
            ),
        ];

        for (mode, program, expected_args) in modes {
            let args = Args {
                inputs: vec![target.clone()],
                mode,
                output: None,
                backup: None,
                archive: false,
                shortest_path: false,
                delete_source: false,
                retry: false,
                retry_failed: false,
                retry_failed_parent: None,
                recover_photos_cleanup: false,
                force: false,
                dry_run: true,
                plan_json: false,
                delivery_preview: false,
                inspector_view: false,
                inspect_saved_photos: None,
                inspect_failed_inputs: false,
                migrate_fast_img_state: false,
                resume: false,
                no_resume: false,
                ultimate: None,
                in_place: false,
                verbose: false,
                base_dir: None,
                plain: true,
                watch: false,
                images_only: false,
                videos_only: false,
                strategy: None,
                photos_album_id: None,
                photos_folder_id: None,
                img_config: None,
                vid_config: None,
                img_tools: Vec::new(),
                vid_tools: Vec::new(),
                performance: Default::default(),
                cache: Default::default(),
                merge_xmp: None,
                prefer_mov: None,
                special_media: None,
                external_tool_snapshot: None,
                img_fallback_policy: None,
                img_tool_policy: None,
                img_jpeg_effort: None,
                img_jpeg_effort_search: None,
                img_jxl_distance: None,
                img_jxl_effort: None,
                img_jxl_effort_search: None,
                img_quality_search: None,
                img_avif_speed: None,
                img_quality_heuristic: None,
                img_allow_database: None,
                img_allow_size_tolerance: None,
                img_size_tolerance_bytes: None,
                photos: Default::default(),
                img_error_mode: None,
                vid_error_mode: None,
                vid_codec: None,
                vid_force_ms_ssim_long: None,
            };
            let commands = plan_cli_invocations(&args, Path::new("/repo"), None).unwrap();
            assert_eq!(commands.len(), 1);
            assert_eq!(commands[0].program, PathBuf::from(program));
            assert_eq!(commands[0].args, expected_args);
        }
    }

    #[test]
    fn test_session_archive_moves_drag_drop_logs() {
        let temp = tempfile::tempdir().unwrap();
        let session = AppSession::start_in(temp.path()).unwrap();
        let stamp = session.stamp().to_owned();
        let args = Args::try_parse_from(["mfb", "/tmp/synthetic source"]).unwrap();
        run_with_history(&args, Some(&session), || {
            session.finish_log(&PipelineSummary::default(), None)
        })
        .unwrap();

        let bundle = session.archive().unwrap().expect("bundle created");

        assert!(bundle.join(format!("MFB_Session_{stamp}.log")).is_file());
        assert!(bundle.join(format!("verbose_{stamp}.log")).is_file());
        let audit = bundle.join(format!("session_audit_{stamp}.jsonl"));
        assert!(audit.is_file());
        let audit_content = std::fs::read_to_string(audit).unwrap();
        assert!(audit_content.contains("SESSION_STARTED"));
        assert!(audit_content.contains("SESSION_ARCHIVE_BEGIN"));
        assert!(audit_content.contains("SESSION_ARCHIVE_DONE"));
        assert!(!audit_content.contains("MFB_HISTORY_"));
        for name in [
            "MFB_HISTORY_CONTEXT",
            "MFB_HISTORY_SUMMARY",
            "MFB_HISTORY_FINISHED",
        ] {
            assert_eq!(history_payloads(&session, name).len(), 1);
        }
        assert!(
            !bundle
                .join(dev::infra::history_store::HISTORY_DATABASE)
                .exists()
        );
        let manifest = std::fs::read_to_string(bundle.join("manifest.json")).unwrap();
        assert!(manifest.contains(&format!("MFB_Session_{stamp}.log")));
    }
}
