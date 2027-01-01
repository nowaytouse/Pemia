//! Checkpointed Photos delivery for verified advanced conversion outputs.

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::pipeline::verification::{
    Blake3Entry, FinalInputObservation, LibraryAssetRecord, LibraryHandle, WorkingCopyMarker,
    read_marker, write_marker_atomic,
};

const STRATEGY: &str = "advanced-photos";

#[derive(Debug, Clone)]
pub struct LivePair {
    pub still: crate::batch::DiscoveredSource,
    pub movie: crate::batch::DiscoveredSource,
}

impl LivePair {
    /// Recheck both sides against the folder inventory, including edits and ambiguous extra companions.
    pub fn verify(&self) -> Result<()> {
        use crate::live_photo::{
            LivePhotoIdentifierEvidence, find_live_companions, inspect_identifier_pair,
        };
        let still = self.still.path();
        let movie = self.movie.path();
        ensure!(
            still
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("heic"))
                && movie
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("mov"))
                && find_live_companions(still)? == [movie]
                && find_live_companions(movie)? == [still]
                && inspect_identifier_pair(
                    still,
                    movie,
                    std::time::Instant::now() + Duration::from_secs(5)
                ) == LivePhotoIdentifierEvidence::Match,
            "Live Photo requires one HEIC and one MOV with matching Apple identifiers"
        );
        let sidecars = crate::metadata::find_xmp_and_aae(still)?;
        ensure!(
            sidecars.aae.is_none() && sidecars == crate::metadata::find_xmp_and_aae(movie)?,
            "Live Photo has separate edit or metadata files"
        );
        self.still.verify_unchanged()?;
        self.movie.verify_unchanged()?;
        Ok(())
    }
}

/// Import paired originals independently of the single-output cleanup ledger.
/// # Errors
/// Refuses partial evidence or a changed task. Neither source nor its XMP is removed.
pub fn finish_live_pairs(source: &Path, output: &Path, pairs: &[LivePair]) -> Result<usize> {
    let (source, output) = canonical_roots(source, output)?;
    let _lock = marker_lock(&output)?;
    let mut marker = load(&source, &output)?;
    if pairs.is_empty() && marker.advanced_live_intents.is_empty() {
        return Ok(0);
    }
    #[cfg(target_os = "macos")]
    return crate::fast_img::live_delivery::deliver(&mut marker, pairs);
    #[cfg(not(target_os = "macos"))]
    {
        let _ = &mut marker;
        bail!("Live Photos require the native macOS importer")
    }
}

#[derive(Debug, Serialize)]
pub struct Receipt {
    pub photos_verified: usize,
    pub repaired_verified: usize,
    pub source_deleted: usize,
}

pub struct SourceSnapshot {
    source_root: PathBuf,
    output_root: PathBuf,
    source: PathBuf,
    hash: String,
    inputs: crate::checkpoint::DeliveryInputs,
    run_id: String,
    resume_recorded: bool,
    repair_output: Option<PathBuf>,
}

impl SourceSnapshot {
    /// Capture source bytes before a conversion in an explicitly enabled advanced Photos task.
    pub fn from_environment(source: &Path) -> Result<Option<Self>> {
        Self::for_worker(source, None)
    }

    /// Single-file dispatch bypasses directory checkpoints. Bind the same effective
    /// codec settings before allowing it to reuse or add an output.
    pub fn for_worker(source: &Path, settings: Option<(&str, String)>) -> Result<Option<Self>> {
        let photos = std::env::var_os("PEMIA_ADVANCED_PHOTOS");
        let deletion = std::env::var_os("PEMIA_ADVANCED_DELETE_SOURCE");
        if photos.is_none() && deletion.is_none() {
            return Ok(None);
        }
        ensure!(
            photos
                .as_deref()
                .is_none_or(|value| value == std::ffi::OsStr::new("1"))
                && deletion
                    .as_deref()
                    .is_none_or(|value| value == std::ffi::OsStr::new("1")),
            "invalid advanced delivery request"
        );
        let source_root = std::env::var_os("PEMIA_ADVANCED_SOURCE_ROOT")
            .context("advanced source root missing")?;
        let output_root = std::env::var_os("PEMIA_ADVANCED_PHOTOS_OUTPUT")
            .context("advanced output root missing")?;
        let run_id = std::env::var("MFB_RUN_ID").context("advanced invocation identity missing")?;
        Self::capture(
            source,
            Path::new(&source_root),
            Path::new(&output_root),
            &run_id,
            std::env::var_os("PEMIA_ADVANCED_RESUME").is_some_and(|value| value == "1"),
            settings,
            false,
        )
        .map(Some)
    }

    /// Launcher-side recovery shares the task checkpoint, never the codec settings key.
    pub fn for_repair(
        source: &Path,
        source_root: &Path,
        output_root: &Path,
        run_id: &str,
        resume: bool,
    ) -> Result<Self> {
        ensure!(
            crate::runtime_config::advanced_vid_repair(),
            "advanced VID recovery disabled"
        );
        Self::capture(source, source_root, output_root, run_id, resume, None, true)
    }

    fn capture(
        source: &Path,
        source_root: &Path,
        output_root: &Path,
        run_id: &str,
        resume: bool,
        settings: Option<(&str, String)>,
        repair: bool,
    ) -> Result<Self> {
        ensure!(
            !run_id.is_empty() && run_id.len() <= 256 && run_id.is_ascii(),
            "invalid advanced invocation identity"
        );
        let (source_root, output_root) = canonical_roots(source_root, output_root)?;
        let source_path = source.canonicalize()?;
        let relative = source_path
            .strip_prefix(&source_root)?
            .to_str()
            .context("source path is not UTF-8")?;
        let resume_recorded = {
            let _lock = marker_lock(&output_root)?;
            let mut marker = load(&source_root, &output_root)?;
            ensure!(
                marker
                    .advanced_single_source
                    .as_deref()
                    .is_none_or(|single| single == relative),
                "advanced source is outside the selected file scope"
            );
            if let Some((worker, id)) = settings {
                if let Some(previous) = marker.advanced_worker_settings.get(worker) {
                    ensure!(
                        previous == &id,
                        "Advanced {worker} encoding settings changed. Restore the settings or start a new task."
                    );
                } else {
                    ensure!(
                        !marker.blake3_log.contains_key(relative),
                        "Missing original encoding settings. Start a new task."
                    );
                    marker
                        .advanced_worker_settings
                        .insert(worker.to_owned(), id);
                    write_marker_atomic(&marker)?;
                }
            }
            resume && marker.blake3_log.contains_key(relative)
        };
        let metadata = std::fs::symlink_metadata(source)?;
        ensure!(metadata.is_file(), "advanced source is not a regular file");
        let sidecars =
            crate::metadata::XmpSidecarIndex::capture_xmp_and_aae(&[source.to_path_buf()])?;
        let inputs = crate::checkpoint::DeliveryInputs::capture(&source_root, source, &sidecars)?;
        let hash =
            crate::batch::DiscoveredSource::from_metadata(source, &metadata)?.content_blake3();
        crate::pipeline::verification::verify_regular_file_blake3(source, &hash)?;
        let repair_output = if repair {
            // A GIF can arrive with a .mp4 name. Only genuine movies keep their name.
            let path = output_root.join(relative);
            Some(
                match crate::format_detect::detect_regular_file_format(source)? {
                    crate::format_detect::FormatKind::Mov
                    | crate::format_detect::FormatKind::Mp4 => path,
                    _ => path.with_extension("gif"),
                },
            )
        } else {
            None
        };
        Ok(Self {
            repair_output,
            source_root,
            output_root,
            source: source.to_path_buf(),
            hash,
            inputs,
            run_id: run_id.to_owned(),
            resume_recorded,
        })
    }

    fn verify_inputs(&self) -> Result<()> {
        let sidecars = crate::metadata::XmpSidecarIndex::capture_xmp_and_aae(
            std::slice::from_ref(&self.source),
        )?;
        let current =
            crate::checkpoint::DeliveryInputs::capture(&self.source_root, &self.source, &sidecars)?;
        ensure!(
            current == self.inputs,
            "advanced source or companion changed during processing"
        );
        Ok(())
    }

    pub fn record(&self, output: &Path) -> Result<()> {
        self.verify_inputs()?;
        record(self, output)
    }

    pub fn require_output_root(&self, output: Option<&Path>) -> Result<()> {
        let output = output
            .context("advanced output directory missing")?
            .canonicalize()?;
        ensure!(
            output == self.output_root,
            "advanced conversion output differs from its checkpoint"
        );
        Ok(())
    }

    /// The launcher dispatches each file separately, outside the worker's
    /// directory checkpoint. Never fall back to encoding a conflicting entry.
    pub fn reuse_recorded(&self) -> Result<bool> {
        if self.resume_recorded {
            self.require_recorded()?;
        }
        Ok(self.resume_recorded)
    }

    /// Returns the absolute, revalidated output path only for a saved VID repair.
    pub fn reuse_repair(&self) -> Result<Option<PathBuf>> {
        let output = self
            .repair_output
            .as_ref()
            .context("not a VID repair snapshot")?;
        Ok(self.reuse_recorded()?.then(|| output.clone()))
    }

    pub fn require_recorded(&self) -> Result<()> {
        let _lock = marker_lock(&self.output_root)?;
        let mut marker = load(&self.source_root, &self.output_root)?;
        let source = self.source.canonicalize()?;
        let relative = source
            .strip_prefix(&self.source_root)?
            .to_str()
            .context("source path is not UTF-8")?;
        let entry = marker
            .blake3_log
            .get(relative)
            .context("reused conversion has no advanced Photos record")?;
        ensure!(
            marker.advanced_vid_repairs.contains(relative) == self.repair_output.is_some(),
            "reused conversion changed its VID recovery policy"
        );
        let (recorded_run, saved) = marker
            .advanced_source_inputs
            .get_mut(relative)
            .context("reused conversion has no saved source observation")?;
        ensure!(
            entry.src == self.hash && saved.matches_observation(&self.inputs),
            "reused conversion source evidence changed"
        );
        let output = entry
            .out_rel
            .as_deref()
            .context("reused conversion output missing")?;
        crate::pipeline::verification::validate_no_symlink_components(
            &self.output_root,
            Path::new(output),
        )
        .map_err(anyhow::Error::msg)?;
        crate::pipeline::verification::verify_regular_file_blake3(
            &self.output_root.join(output),
            &entry.out,
        )?;
        if let Some(expected) = &self.repair_output {
            ensure!(
                self.output_root.join(output) == *expected,
                "reused VID recovery path changed"
            );
            verify_repair(
                &source,
                expected,
                entry,
                marker.photos_library_path.is_some(),
            )?;
        } else if entry.src != entry.out {
            super::special_media::verify_advanced_replacement(
                &source,
                &self.output_root.join(output),
            )?;
        }
        self.verify_inputs()?;
        // Re-admission binds a repair to this run, never to a new deletion choice.
        if (marker.delete_source == Some(true) || self.repair_output.is_some())
            && *recorded_run != self.run_id
        {
            recorded_run.clone_from(&self.run_id);
            write_marker_atomic(&marker)?;
        }
        Ok(())
    }
}

fn verify_repair(source: &Path, output: &Path, entry: &Blake3Entry, photos: bool) -> Result<()> {
    let original = FinalInputObservation::capture(source)?;
    let repaired = FinalInputObservation::capture(output)?;
    ensure!(
        original.blake3() == entry.src && repaired.blake3() == entry.out && entry.src != entry.out,
        "VID recovery bytes changed"
    );
    crate::gif_recovery::Destination::for_photos(photos).verify_video_repair(&original, &repaired)
}

fn canonical_roots(source: &Path, output: &Path) -> Result<(PathBuf, PathBuf)> {
    let source = source
        .canonicalize()
        .context("resolve advanced source root")?;
    let output = output
        .canonicalize()
        .context("resolve advanced private output")?;
    ensure!(
        source.is_dir() && output.is_dir(),
        "advanced task roots must be directories"
    );
    ensure!(
        output != source
            && !source.starts_with(&output)
            && (!output.starts_with(&source) || output.parent() == Some(source.as_path())),
        "advanced output must be separate from the selected source"
    );
    Ok((source, output))
}

pub(crate) fn selected_single_source(source: &Path, selected: &Path) -> Result<Option<String>> {
    let metadata = std::fs::symlink_metadata(selected)?;
    if metadata.is_dir() {
        ensure!(
            selected.canonicalize()? == source,
            "selected directory differs from source root"
        );
        return Ok(None);
    }
    ensure!(metadata.is_file(), "selected source is not a regular file");
    let parent = selected
        .parent()
        .context("selected source has no parent")?
        .canonicalize()?;
    ensure!(parent == source, "selected file is outside the source root");
    let name = selected
        .file_name()
        .and_then(|value| value.to_str())
        .context("selected source is not UTF-8")?;
    crate::pipeline::verification::validate_marker_relative_path("selected source", name)
        .map_err(anyhow::Error::msg)?;
    Ok(Some(name.to_owned()))
}

pub(crate) fn marker_lock(output: &Path) -> Result<crate::process_lock::DirLock> {
    let key = crate::common_utils::blake3_hex(output.as_os_str().as_encoded_bytes());
    let lock = crate::process_lock::get_mfb_root()?
        .join("advanced-photos-locks")
        .join(key);
    std::fs::create_dir_all(&lock).context("create advanced Photos checkpoint lock")?;
    for _ in 0..1200 {
        match crate::process_lock::acquire_dir_lock(&lock) {
            Ok(guard) => return Ok(guard),
            Err(error)
                if error
                    .to_string()
                    .starts_with("This directory is already being processed") => {}
            Err(error) => return Err(error).context("acquire advanced Photos checkpoint lock"),
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    bail!("advanced Photos checkpoint lock unavailable; saved state retained")
}

pub(super) fn load(source: &Path, output: &Path) -> Result<WorkingCopyMarker> {
    let marker = read_marker(output).context("read advanced Photos checkpoint")?;
    ensure!(
        marker.strategy == STRATEGY && marker.src_dir == source && marker.working_copy == output,
        "advanced Photos checkpoint belongs to another task"
    );
    ensure!(
        marker.advanced_exclude_regular == crate::delivery_codec_strategy::exclude_regular()
            && marker.advanced_policy
                == Some(crate::delivery_codec_strategy::advanced_regular_policy()),
        "Advanced media scope or processing policy changed or is missing. Restore the previous settings or start a new task."
    );
    marker
        .validate_advanced_source_scope()
        .map_err(anyhow::Error::msg)?;
    Ok(marker)
}

/// Create a new private task or reopen exactly its existing checkpoint.
pub fn open(
    source: &Path,
    output: &Path,
    selected: &Path,
    fresh: bool,
    delete_source: bool,
) -> Result<()> {
    let (source, output) = canonical_roots(source, output)?;
    let single = selected_single_source(&source, selected)?;
    let _lock = marker_lock(&output)?;
    let mut marker = if fresh {
        ensure!(
            std::fs::read_dir(&output)?.next().is_none(),
            "new advanced output is not empty"
        );
        match read_marker(&output) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Ok(_) => bail!("advanced output already has a checkpoint"),
            Err(error) => return Err(error).context("inspect advanced Photos checkpoint"),
        }
        let mut marker = WorkingCopyMarker::new(source, output, 0).with_strategy(STRATEGY.into());
        marker.delete_source = Some(delete_source);
        marker.advanced_single_source.clone_from(&single);
        marker.advanced_exclude_regular = crate::delivery_codec_strategy::exclude_regular();
        marker.advanced_policy = Some(crate::delivery_codec_strategy::advanced_regular_policy());
        marker
            .validate_advanced_source_scope()
            .map_err(anyhow::Error::msg)?;
        write_marker_atomic(&marker)?;
        marker
    } else {
        load(&source, &output)?
    };
    ensure!(
        marker.delete_source == Some(delete_source) && marker.advanced_single_source == single,
        "advanced Photos cleanup intent changed"
    );
    crate::fast_img::bind_marker_to_selected_photos_library(&mut marker)?;
    Ok(())
}

/// Record a committed output only if its source still matches the pre-conversion hash.
fn record(snapshot: &SourceSnapshot, output: &Path) -> Result<()> {
    let source = &snapshot.source;
    let source_hash = snapshot.hash.as_str();
    let run_id = snapshot.run_id.as_str();
    let inputs = &snapshot.inputs;
    let (source_root, output_root) = canonical_roots(&snapshot.source_root, &snapshot.output_root)?;
    crate::pipeline::verification::verify_regular_file_blake3(source, source_hash)?;
    let source = source.canonicalize()?;
    let output = output.canonicalize()?;
    let source_rel = source
        .strip_prefix(&source_root)?
        .to_str()
        .context("source path is not UTF-8")?
        .to_owned();
    let output_rel = output
        .strip_prefix(&output_root)?
        .to_str()
        .context("output path is not UTF-8")?
        .to_owned();
    let output_hash = crate::common_utils::calculate_blake3_hash(&output)?;
    crate::pipeline::verification::verify_regular_file_blake3(&output, &output_hash)?;
    crate::pipeline::verification::verify_regular_file_blake3(&source, source_hash)?;
    let entry = Blake3Entry {
        out_rel: Some(output_rel.clone()),
        src: source_hash.to_owned(),
        out: output_hash,
        library_asset: None,
    };
    let _lock = marker_lock(&output_root)?;
    let mut marker = load(&source_root, &output_root)?;
    if let Some(expected) = &snapshot.repair_output {
        ensure!(output == *expected, "unexpected VID recovery output path");
        verify_repair(
            &source,
            &output,
            &entry,
            marker.photos_library_path.is_some(),
        )?;
    }
    ensure!(
        marker
            .advanced_single_source
            .as_deref()
            .is_none_or(|single| single == source_rel),
        "advanced source is outside the selected file scope"
    );
    ensure!(
        marker.photos_imported_assets.is_empty()
            && marker
                .photos_submission_history()
                .is_some_and(|history| history.intents.is_empty()),
        "advanced Photos submission has begun; conversion records cannot change"
    );
    if let Some(existing) = marker.blake3_log.get(&source_rel) {
        ensure!(
            existing == &entry
                && marker.advanced_vid_repairs.contains(&source_rel)
                    == snapshot.repair_output.is_some(),
            "advanced source or output differs from the saved checkpoint"
        );
        ensure!(
            marker
                .advanced_source_inputs
                .get(&source_rel)
                .is_some_and(|(_, saved)| saved.matches_observation(inputs)),
            "advanced source snapshot differs from the saved checkpoint"
        );
        marker
            .advanced_source_inputs
            .insert(source_rel, (run_id.to_owned(), inputs.clone()));
        write_marker_atomic(&marker)?;
        return Ok(());
    }
    ensure!(
        !marker
            .blake3_log
            .values()
            .any(|value| value.out_rel.as_deref() == Some(&output_rel)),
        "multiple advanced sources resolve to the same output"
    );
    marker
        .advanced_source_inputs
        .insert(source_rel.clone(), (run_id.to_owned(), inputs.clone()));
    if snapshot.repair_output.is_some() {
        marker.advanced_vid_repairs.insert(source_rel.clone());
    }
    marker.blake3_log.insert(source_rel, entry);
    marker.src_jpeg_count = marker.blake3_log.len();
    marker.encoded_count = marker.blake3_log.len();
    write_marker_atomic(&marker)?;
    Ok(())
}

fn verify_sources(
    marker: &WorkingCopyMarker,
    run_id: &str,
    resume_sources: Option<&BTreeSet<&OsStr>>,
) -> Result<()> {
    ensure!(
        marker.advanced_source_inputs.len() == marker.blake3_log.len(),
        "advanced source observations are incomplete"
    );
    let mut assets: std::collections::HashMap<_, _> = marker
        .photos_imported_assets
        .iter()
        .map(|asset| (asset.rel_path.as_str(), asset))
        .collect();
    ensure!(
        assets.len() == marker.photos_imported_assets.len(),
        "duplicate Photos receipts"
    );
    let mut pending = Vec::new();
    for (relative, entry) in &marker.blake3_log {
        let (recorded_run, _) = marker
            .advanced_source_inputs
            .get(relative)
            .context("advanced source observation missing")?;
        if entry.library_asset.is_some() {
            let out_rel = entry
                .out_rel
                .as_deref()
                .context("advanced output path missing")?;
            let asset = assets
                .remove(out_rel)
                .context("previous Photos receipt missing")?;
            ensure!(
                entry.library_asset.as_deref() == Some(entry.out.as_str())
                    && asset.blake3 == entry.out
                    && asset
                        .photos_uuid
                        .as_deref()
                        .is_some_and(|id| !id.trim().is_empty()),
                "previous Photos receipt is incomplete"
            );
            if marker.advanced_vid_repairs.contains(relative) {
                ensure!(
                    library_digest(asset) == asset.blake3,
                    "VID recovery requires an exact Photos original"
                );
                if recorded_run != run_id {
                    // A previous run may already have removed the authorized source.
                    // Reconcile its UUID and output only. Never infer a new deletion.
                    crate::pipeline::verification::validate_no_symlink_components(
                        &marker.src_dir,
                        Path::new(relative),
                    )
                    .map_err(anyhow::Error::msg)?;
                    ensure!(
                        resume_sources
                            .is_some_and(|selected| !selected.contains(OsStr::new(relative)))
                            && marker.delete_source == Some(true)
                            && marker.photos_library_path.is_some()
                            && accepts_custody(asset, true)
                            && !marker.src_dir.join(relative).try_exists()?,
                        "previous VID repair requires fresh source admission or an exact saved Photos receipt after authorized cleanup"
                    );
                    crate::pipeline::verification::validate_no_symlink_components(
                        &marker.working_copy,
                        Path::new(out_rel),
                    )
                    .map_err(anyhow::Error::msg)?;
                    crate::pipeline::verification::verify_regular_file_blake3(
                        &marker.working_copy.join(out_rel),
                        &entry.out,
                    )?;
                }
            }
            if recorded_run != run_id {
                continue;
            }
        }
        // The importer enumerates the whole checkpoint. Unsubmitted outputs
        // need fresh admission, even when their source bytes are unchanged.
        ensure!(
            recorded_run == run_id || !marker.advanced_vid_repairs.contains(relative),
            "A saved VID repair was not reverified in this run. No new import or cleanup was started."
        );
        ensure!(
            resume_sources.is_none_or(|selected| selected.contains(OsStr::new(relative))),
            "A saved Photos output is outside this run's selection. No new import or source cleanup was started. Check the input and regular-scope exclusions before resuming."
        );
        pending.push(relative);
    }
    ensure!(assets.is_empty(), "unmatched previous Photos receipt");
    let paths: Vec<_> = pending
        .iter()
        .map(|relative| marker.src_dir.join(relative))
        .collect();
    let sidecars = crate::metadata::XmpSidecarIndex::capture_xmp_and_aae(&paths)?;
    let mut paired = crate::live_photo::LivePhotoScan::default();
    for relative in pending {
        let entry = &marker.blake3_log[relative];
        let source = marker.src_dir.join(relative);
        ensure!(
            !paired.is_live(&source)? && sidecars.find_aae(&source)?.is_none(),
            "A Live Photo or Apple edit record cannot be imported as a standalone file"
        );
        sidecars.find_exclusive(&source)?;
        let (_, saved) = marker
            .advanced_source_inputs
            .get(relative)
            .context("advanced source observation missing")?;
        let current =
            crate::checkpoint::DeliveryInputs::capture(&marker.src_dir, &source, &sidecars)?;
        ensure!(
            saved.matches_observation(&current),
            "advanced source or companion changed after conversion"
        );
        crate::pipeline::verification::verify_regular_file_blake3(&source, &entry.src)?;
        if marker.advanced_vid_repairs.contains(relative) {
            let output = entry
                .out_rel
                .as_deref()
                .context("VID recovery output missing")?;
            crate::pipeline::verification::validate_no_symlink_components(
                &marker.working_copy,
                Path::new(output),
            )
            .map_err(anyhow::Error::msg)?;
            let delivered = marker.working_copy.join(output);
            if marker.delete_source == Some(true) {
                // Both gates run prepare_locked for cleanup. It replays the entire
                // repair on fresh inputs, so only re-read the output digest here.
                crate::pipeline::verification::verify_regular_file_blake3(&delivered, &entry.out)?;
            } else {
                verify_repair(
                    &source,
                    &delivered,
                    entry,
                    marker.photos_library_path.is_some(),
                )?;
            }
        } else if entry.src != entry.out {
            let output = entry
                .out_rel
                .as_deref()
                .context("advanced output path missing")?;
            super::special_media::verify_indexed_replacement(
                &source,
                &marker.working_copy.join(output),
                &sidecars,
            )?;
        }
    }
    paired.verify_unchanged()?;
    sidecars.verify_unchanged()?;
    Ok(())
}

fn library_digest(asset: &LibraryAssetRecord) -> &str {
    asset.library_blake3.as_deref().unwrap_or(&asset.blake3)
}

fn accepts_custody(asset: &LibraryAssetRecord, exact_bytes: bool) -> bool {
    !asset.quarantined
        && ["uploaded", "photos_local"].contains(&asset.sync_status.as_str())
        && (!exact_bytes || library_digest(asset) == asset.blake3)
}

/// Match fresh library observations to the saved identities. A mapped hash can
/// prove pixels for some conversions, but cannot prove a repaired media stream.
fn verify_custody<'a>(
    library: Option<&Path>,
    verified: &LibraryHandle,
    expected: impl IntoIterator<Item = (&'a LibraryAssetRecord, bool)>,
) -> Result<()> {
    ensure!(
        library.is_some()
            && verified.photos_library_path.as_deref() == library
            && verified.import_error_count == 0,
        "advanced Photos library binding or re-verification failed"
    );
    let mut fresh: std::collections::HashMap<_, _> = verified
        .imported_assets
        .iter()
        .map(|asset| (asset.rel_path.as_str(), asset))
        .collect();
    ensure!(
        fresh.len() == verified.imported_assets.len(),
        "duplicate Photos observations"
    );
    for (saved, exact) in expected {
        let actual = fresh
            .remove(saved.rel_path.as_str())
            .context("missing Photos observation")?;
        let uuid = crate::fast_img::osxphotos_uuid_from_photos_import_identifier(
            saved
                .photos_uuid
                .as_deref()
                .context("missing saved Photos identifier")?,
        )?;
        ensure!(
            actual.photos_uuid.as_deref() == Some(uuid)
                && actual.blake3 == saved.blake3
                && library_digest(actual) == library_digest(saved)
                && accepts_custody(actual, exact),
            "advanced Photos custody mismatch, incomplete or quarantined"
        );
    }
    ensure!(fresh.is_empty(), "unmatched Photos observation");
    Ok(())
}

/// Only the current admitted sources may produce new Photos assets.
pub struct Selection<'a> {
    pub resume: bool,
    pub sources: BTreeSet<&'a OsStr>,
}

/// Import recorded outputs and freshly verify the persisted UUIDs and bytes.
pub fn finish(
    source: &Path,
    output: &Path,
    delete_source: bool,
    converted_this_run: usize,
    selection: &Selection<'_>,
    run_id: &str,
    extra: &impl Fn(&Path, &Path) -> Result<()>,
) -> Result<Receipt> {
    let (source, output) = canonical_roots(source, output)?;
    let _lock = marker_lock(&output)?;
    let mut marker = load(&source, &output)?;
    ensure!(
        marker.delete_source == Some(delete_source),
        "advanced Photos cleanup intent changed"
    );
    ensure!(
        if selection.resume {
            marker.blake3_log.len() >= converted_this_run
        } else {
            marker.blake3_log.len() == converted_this_run
        },
        "advanced converted output count does not match its checkpoint"
    );
    if marker.blake3_log.is_empty() {
        return Ok(Receipt {
            photos_verified: 0,
            repaired_verified: 0,
            source_deleted: 0,
        });
    }
    verify_sources(&marker, run_id, Some(&selection.sources))?;
    let cleanup_requested = delete_source
        && (converted_this_run > 0
            || (selection.resume
                && super::advanced_local_delete::has_run_entries(&marker, run_id)));
    ensure!(
        !delete_source
            || cleanup_requested
            || !super::advanced_local_delete::has_run_entries(&marker, run_id),
        "missing cleanup verification for current advanced delivery"
    );
    if cleanup_requested {
        // Discard local proofs before import. Only a fresh check with Photos custody can delete.
        super::advanced_local_delete::prepare_locked(&marker, run_id, extra)
            .context("Gate 1 advanced source recovery check failed before Photos import")?;
    }
    crate::fast_img::import_media_outputs_with_checkpointed_library_verifier(&mut marker, true)?;
    let candidates = crate::fast_img::build_fast_img_output_import_candidates(&marker)?;
    ensure!(
        marker.photos_imported_assets.len() == candidates.len(),
        "advanced Photos receipt count is incomplete"
    );
    let verified = crate::fast_img::reverify_media_outputs_in_library(
        &candidates,
        &marker.photos_imported_assets,
        marker.photos_library_path.as_deref(),
    )?;
    let repaired_outputs = marker
        .advanced_vid_repairs
        .iter()
        .map(|relative| {
            marker
                .blake3_log
                .get(relative)
                .and_then(|entry| entry.out_rel.as_deref())
                .context("missing VID recovery output")
        })
        .collect::<Result<BTreeSet<_>>>()?;
    verify_custody(
        marker.photos_library_path.as_deref(),
        &verified,
        marker.photos_imported_assets.iter().map(|asset| {
            // A still-frame match cannot prove the animation, timing or embedded XMP.
            let animation = Path::new(&asset.rel_path)
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("png") || e.eq_ignore_ascii_case("webp"));
            (
                asset,
                animation || repaired_outputs.contains(asset.rel_path.as_str()),
            )
        }),
    )?;
    verify_sources(&marker, run_id, Some(&selection.sources))?;
    let mut removed_repairs = 0;
    let source_deleted = if cleanup_requested {
        let candidates_by_path: std::collections::HashMap<_, _> = candidates
            .iter()
            .map(|candidate| (candidate.path.as_path(), candidate))
            .collect();
        let assets_by_path: std::collections::HashMap<_, _> = marker
            .photos_imported_assets
            .iter()
            .map(|asset| (asset.rel_path.as_str(), asset))
            .collect();
        let verify_photos = |input: &Path, delivered: &Path| -> Result<()> {
            crate::fast_img::verify_marker_active_photos_library(&marker)?;
            let candidate = *candidates_by_path
                .get(delivered)
                .context("Photos cleanup output has no verified candidate")?;
            let asset = *assets_by_path
                .get(candidate.rel_path.as_str())
                .context("Photos cleanup output has no persisted UUID")?;
            let checked = crate::fast_img::reverify_media_output_for_cleanup(
                input,
                candidate,
                asset,
                marker
                    .photos_library_path
                    .as_deref()
                    .context("Photos cleanup requires a bound library")?,
            )?;
            verify_custody(
                marker.photos_library_path.as_deref(),
                &checked,
                [(asset, true)],
            )
        };
        super::advanced_local_delete::finish_locked(
            &marker,
            run_id,
            extra,
            &verify_photos,
            &mut removed_repairs,
        )?
    } else {
        0
    };
    let repaired_verified = marker
        .advanced_vid_repairs
        .iter()
        .filter(|relative| {
            marker
                .advanced_source_inputs
                .get(*relative)
                .is_some_and(|(run, _)| run == run_id)
        })
        .count();
    ensure!(
        !cleanup_requested || removed_repairs == repaired_verified,
        "Photos cleanup did not confirm every repaired VID source removal"
    );
    Ok(Receipt {
        photos_verified: candidates.len(),
        repaired_verified,
        source_deleted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apng_repack_old_receipt_requires_both_default_image_and_playback() -> Result<()> {
        use crate::advanced_local_delete::{open, prepare_locked};
        use crate::image::vid_delivery::{advanced, tests::apng_with_default};
        use image::codecs::gif::{GifEncoder, Repeat};
        use std::fs;

        if crate::common_utils::isolated_test_process() {
            return Ok(());
        }
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let _home = crate::common_utils::EnvGuard::set(
            crate::constants::ENV_MFB_HOME_ROOT,
            root.join("state").to_str().unwrap(),
        );
        let source = root.join("source");
        fs::create_dir(&source)?;
        let input = source.join("example.png");
        let bytes = apng_with_default(255, 8, Some([0, 0, 255, 255]), 0)?;
        fs::write(&input, &bytes)?;
        for exact in [false, true] {
            let output = root.join(if exact { "repack" } else { "legacy" });
            fs::create_dir(&output)?;
            open(&source, &output, &source, true)?;
            let snapshot = |run, resume| {
                SourceSnapshot::capture(
                    &input,
                    &source,
                    &output,
                    run,
                    resume,
                    Some(("VID", "synthetic".into())),
                    false,
                )
            };
            let first = snapshot("saved", false)?;
            let file = if exact {
                let config = crate::conversion_types::ConversionConfig {
                    output_dir: Some(output.clone()),
                    ..Default::default()
                };
                let repacked =
                    advanced::repack_animation(&input, &config)?.context("missing APNG")?;
                PathBuf::from(repacked.output_path)
            } else {
                // A valid legacy GIF with the same playback but without the default image.
                let path = output.join("example.gif");
                let mut encoder = GifEncoder::new(fs::File::create(&path)?);
                encoder.set_repeat(Repeat::Infinite)?;
                for rgba in [[255, 0, 0, 255], [0, 64, 200, 255]] {
                    encoder.encode_frame(image::Frame::from_parts(
                        image::RgbaImage::from_pixel(64, 64, image::Rgba(rgba)),
                        0,
                        0,
                        image::Delay::from_millis(70),
                    ))?;
                }
                drop(encoder);
                crate::metadata::preserve_filesystem_for_delivery(&input, &path)?;
                path
            };
            first.record(&file)?;
            let saved = read_marker(&output)?;
            let pending = verify_sources(&saved, "saved", None);
            let resume = snapshot("resume", true)?.reuse_recorded();
            let prepared = prepare_locked(&saved, "saved", &|_, _| {
                anyhow::bail!("unexpected fallback")
            });
            if exact {
                pending?;
                assert!(resume?);
                assert_eq!(prepared?.len(), 1);
            } else {
                assert!(
                    pending.is_err() && resume.is_err(),
                    "legacy reimport admitted={}, resume admitted={}",
                    pending.is_ok(),
                    resume.is_ok()
                );
                for error in [pending.err(), resume.err(), prepared.err()] {
                    let denied = error.context("accepted a playback-only receipt")?;
                    assert!(denied.to_string().contains("default image"), "{denied:#}");
                }
                assert_eq!(
                    read_marker(&output)?.advanced_source_inputs["example.png"].0,
                    "saved"
                );
            }
            assert_eq!(fs::read(&input)?, bytes);
            assert!(file.is_file());
        }
        Ok(())
    }

    #[test]
    fn gif_recovery_requires_cleanup_consent_and_exact_custody() -> Result<()> {
        if crate::common_utils::isolated_test_process() {
            return Ok(());
        }
        let state = tempfile::tempdir()?;
        let _home = crate::common_utils::EnvGuard::set(
            crate::constants::ENV_MFB_HOME_ROOT,
            state.path().canonicalize()?.join("state").to_str().unwrap(),
        );
        check_repair_delivery(false)?;
        check_repair_delivery(true)
    }

    fn check_repair_delivery(photos: bool) -> Result<()> {
        use crate::advanced_local_delete::{open, prepare_locked};
        use crate::common_utils::EnvGuard;
        use std::fs;

        let dir = tempfile::tempdir()?;
        let root = dir.path().canonicalize()?;
        let source = root.join("source");
        let output = root.join("output");
        fs::create_dir(&source)?;
        fs::create_dir(&output)?;
        let _env = [
            EnvGuard::set("PEMIA_ADVANCED_DELETE_SOURCE", "1"),
            EnvGuard::set("PEMIA_ADVANCED_VID_REPAIR", "1"),
            EnvGuard::set("PEMIA_ADVANCED_MERGE_XMP", "1"),
            EnvGuard::set("PEMIA_ADVANCED_SOURCE_ROOT", source.to_str().unwrap()),
            EnvGuard::set("PEMIA_ADVANCED_PHOTOS_OUTPUT", output.to_str().unwrap()),
            EnvGuard::set("MFB_RUN_ID", "resume"),
        ];
        let relative = Path::new("fixture.mp4");
        let input = source.join(relative);
        let original = b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xff\xff\xff,\0\0\0\0\x01\0\x01\0\0\x02\x02\x44\x01\0,\0\0\0\0\x01\0\x01\0\0\x02\x01\x0c\0;";
        fs::write(&input, original)?;
        let xmp = input.with_extension("xmp");
        let xml = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="4"/></rdf:RDF></x:xmpmeta>"#;
        let merge = crate::ExiftoolBuilder::check_available();
        if merge {
            fs::write(&xmp, xml)?;
        }
        open(&source, &output, &source, true)?;
        let snapshot =
            |run, resume| SourceSnapshot::for_repair(&input, &source, &output, run, resume);
        let first = snapshot("first", false)?;
        assert_eq!(first.reuse_repair()?, None);
        let file = crate::batch::DiscoveredSource::from_metadata(&input, &fs::metadata(&input)?)?;
        let (delivered, _) = crate::gif_recovery::Destination::for_photos(photos)
            .recover(&file, &output, relative)
            .map_err(anyhow::Error::msg)?;
        first.record(&delivered)?;
        {
            let _off = EnvGuard::set("PEMIA_ADVANCED_VID_REPAIR", "0");
            assert!(open(&source, &output, &source, false).is_err());
        }
        let resume = snapshot("resume", true)?;
        assert_eq!(resume.reuse_repair()?, Some(output.join("fixture.gif")));
        let marker = read_marker(&output)?;
        assert!(marker.advanced_vid_repairs.contains("fixture.mp4"));
        assert!(crate::advanced_local_delete::resume_output(&source, &output, "IMG").is_err());
        let candidates = crate::fast_img::build_fast_img_output_import_candidates(&marker)?;
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].path, delivered);
        let no_extra = |_: &Path, _: &Path| anyhow::bail!("unexpected conversion");
        assert_eq!(prepare_locked(&marker, "resume", &no_extra)?.len(), 1);
        let saved = root.join("saved.gif");
        fs::rename(&delivered, &saved)?;
        fs::write(&delivered, b"tampered")?;
        assert!(resume.reuse_repair().is_err());
        assert!(verify_sources(&marker, "resume", None).is_err());
        assert!(prepare_locked(&marker, "resume", &no_extra).is_err());
        assert_eq!(fs::read(&input)?, original);
        fs::remove_file(&delivered)?;
        fs::rename(saved, &delivered)?;

        if photos {
            check_mock_photos_cleanup(marker, &input, &delivered)?;
        } else {
            // A mixed VID job removes both independently verified deliveries.
            let other = source.join("normal.gif");
            let copy = output.join("normal.gif");
            fs::copy(&delivered, &other)?;
            let normal =
                SourceSnapshot::for_worker(&other, Some(("VID", "synthetic-settings".into())))?
                    .context("worker snapshot missing")?;
            fs::copy(&other, &copy)?;
            fs::File::open(&copy)?.set_modified(fs::metadata(&other)?.modified()?)?;
            normal.record(&copy)?;
            assert_eq!(
                crate::advanced_local_delete::finish(&source, &output, "resume", &no_extra)?,
                2
            );
            assert!(!other.exists());
        }
        assert!(!input.exists());
        assert!(delivered.is_file());
        assert!(!xmp.try_exists()?);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires FFmpeg with libx265, aac_fixed and AudioToolbox plus ExifTool"]
    fn aac_recovery_requires_cleanup_consent_and_exact_custody() -> Result<()> {
        use crate::common_utils::EnvGuard;
        use crate::gif_recovery::Destination;
        use std::fs;
        if crate::common_utils::isolated_test_process() {
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let root = dir.path().canonicalize()?;
        let _env = [
            EnvGuard::set(crate::constants::ENV_MFB_HOME_ROOT, root.to_str().unwrap()),
            EnvGuard::set("PEMIA_ADVANCED_VID_REPAIR", "1"),
            EnvGuard::set("PEMIA_ADVANCED_MERGE_XMP", "1"),
        ];
        let source = root.join("source");
        let output = root.join("work");
        fs::create_dir(&source)?;
        fs::create_dir(&output)?;
        let relative = Path::new("fixture.mp4");
        let input = source.join(relative);
        crate::aac_recovery::write_test_movie(&input)?;
        let xml = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="4"/></rdf:RDF></x:xmpmeta>"#;
        let xmp = input.with_added_extension("XMP");
        fs::write(&xmp, xml)?;
        // Exercise the Photos policy without opening the active library.
        crate::advanced_local_delete::open(&source, &output, &source, true)?;
        let mut marker = read_marker(&output)?;
        marker.photos_library_path = Some(root.join("Synthetic.photoslibrary"));
        write_marker_atomic(&marker)?;
        let snapshot =
            |run, resume| SourceSnapshot::for_repair(&input, &source, &output, run, resume);
        let first = snapshot("first", false)?;
        let file = crate::batch::DiscoveredSource::from_metadata(&input, &fs::metadata(&input)?)?;
        {
            let _disabled = EnvGuard::set("PEMIA_ADVANCED_MERGE_XMP", "0");
            assert_eq!(
                crate::aac_recovery::recover(&file, &output, relative, Destination::Photos),
                Err("aac_recovery_xmp_required")
            );
            assert!(!output.join(relative).exists());
        }
        let (delivered, _) =
            crate::aac_recovery::recover(&file, &output, relative, Destination::Photos)
                .map_err(anyhow::Error::msg)?;
        first.record(&delivered)?;
        assert_eq!(delivered, output.join(relative));
        assert!(crate::metadata::find_xmp_sidecar(&delivered)?.is_none());
        let old = read_marker(&output)?;
        assert!(
            verify_sources(
                &old,
                "resume",
                Some(&BTreeSet::from([relative.as_os_str()]))
            )
            .is_err()
        );
        assert_eq!(
            snapshot("resume", true)?.reuse_repair()?.as_ref(),
            Some(&delivered)
        );
        let marker = read_marker(&output)?;
        let extra = |_: &Path, _: &Path| anyhow::bail!("unexpected conversion");
        let stale = output.join("fixture.XMP");
        fs::write(&stale, xml)?;
        assert!(crate::advanced_local_delete::prepare_locked(&marker, "resume", &extra).is_err());
        fs::remove_file(stale)?;
        check_mock_photos_cleanup(marker, &input, &delivered)?;
        assert!(!input.exists());
        assert!(!xmp.try_exists()?);
        Ok(())
    }

    fn check_mock_photos_cleanup(
        mut marker: WorkingCopyMarker,
        input: &Path,
        delivered: &Path,
    ) -> Result<()> {
        use crate::advanced_local_delete::finish_locked;
        use std::fs;

        let fake = tempfile::tempdir()?;
        let library = fake.path().join("synthetic.photoslibrary");
        fs::create_dir(&library)?;
        let original = library.join(delivered.file_name().unwrap());
        marker.photos_library_path = Some(library.clone());
        let entry = marker.blake3_log.get_mut("fixture.mp4").unwrap();
        entry.library_asset = Some(entry.out.clone());
        let saved = LibraryAssetRecord {
            rel_path: entry.out_rel.clone().unwrap(),
            blake3: entry.out.clone(),
            photos_uuid: Some("synthetic-uuid/L0/001".into()),
            sync_status: "photos_local".into(),
            ..Default::default()
        };
        marker.photos_imported_assets.push(saved.clone());
        let no_extra = |_: &Path, _: &Path| anyhow::bail!("unexpected conversion");
        let check = |source: &Path, path: &Path| {
            assert_eq!((source, path), (input, delivered));
            let current = FinalInputObservation::capture(&original)?;
            let fresh = LibraryHandle {
                photos_library_path: Some(library.clone()),
                imported_assets: vec![LibraryAssetRecord {
                    blake3: current.blake3().to_owned(),
                    photos_uuid: Some("synthetic-uuid".into()),
                    ..saved.clone()
                }],
                ..Default::default()
            };
            verify_custody(Some(&library), &fresh, [(&saved, true)])
        };
        let excluded = BTreeSet::new();
        verify_sources(&marker, "resume", None)?;
        assert!(verify_sources(&marker, "later", Some(&excluded)).is_err());
        // Neither missing nor changed Photos bytes allow cleanup.
        let mut repairs = 0;
        assert!(finish_locked(&marker, "resume", &no_extra, &check, &mut repairs).is_err());
        fs::write(&original, b"wrong bytes")?;
        assert!(finish_locked(&marker, "resume", &no_extra, &check, &mut repairs).is_err());
        fs::copy(delivered, &original)?;
        marker.delete_source = Some(false);
        verify_sources(&marker, "resume", None)?;
        assert!(finish_locked(&marker, "resume", &no_extra, &check, &mut repairs).is_err());
        assert!(input.is_file());
        marker.delete_source = Some(true);
        assert_eq!(repairs, 0);
        assert_eq!(
            finish_locked(&marker, "resume", &no_extra, &check, &mut repairs)?,
            1
        );
        assert_eq!(repairs, 1);

        // Reconcile an already removed source only against the exact saved receipt.
        verify_sources(&marker, "later", Some(&excluded))?;
        assert!(!crate::advanced_local_delete::has_run_entries(
            &marker, "later"
        ));
        marker.photos_imported_assets[0].library_blake3 = Some("b".repeat(64));
        assert!(verify_sources(&marker, "later", Some(&excluded)).is_err());
        marker.photos_imported_assets[0].library_blake3 = None;
        marker.delete_source = Some(false);
        assert!(verify_sources(&marker, "later", Some(&excluded)).is_err());
        Ok(())
    }

    #[test]
    fn source_verification_rejects_changed_companions_and_missing_observations() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("source");
        let output = dir.path().join("output");
        std::fs::create_dir(&source)?;
        std::fs::create_dir(&output)?;
        let media = source.join("image.jpg");
        let delivered = output.join("image.jxl");
        let bytes = b"synthetic derivative";
        let digest = blake3::hash(bytes).to_hex().to_string();
        let xmp = source.join("image.jpg.xmp");
        std::fs::write(&media, b"synthetic source")?;
        std::fs::write(&xmp, b"synthetic xmp")?;
        let sidecars =
            crate::metadata::XmpSidecarIndex::capture_xmp_and_aae(std::slice::from_ref(&media))?;
        let inputs = crate::checkpoint::DeliveryInputs::capture(&source, &media, &sidecars)?;
        let mut marker = WorkingCopyMarker::new(source, output, 1).with_strategy(STRATEGY.into());
        marker.blake3_log.insert(
            "image.jpg".into(),
            Blake3Entry {
                src: crate::common_utils::calculate_blake3_hash(&media)?,
                out: digest.clone(),
                out_rel: Some("image.jxl".into()),
                library_asset: None,
            },
        );
        assert!(verify_sources(&marker, "synthetic-run", None).is_err());
        marker
            .advanced_source_inputs
            .insert("image.jpg".into(), ("synthetic-run".into(), inputs));
        // An unidentified source needs the actual output before choosing
        // the video or still-image presentation check.
        assert!(verify_sources(&marker, "synthetic-run", None).is_err());
        std::fs::write(&delivered, bytes)?;
        verify_sources(&marker, "synthetic-run", None)?;
        let excluded = BTreeSet::new();
        let sibling = BTreeSet::from([OsStr::new("other/image.jpg")]);
        let selected = BTreeSet::from([OsStr::new("image.jpg")]);
        for outside in [&excluded, &sibling] {
            let error = verify_sources(&marker, "later-run", Some(outside)).unwrap_err();
            assert!(error.to_string().contains("outside this run's selection"));
        }
        verify_sources(&marker, "later-run", Some(&selected))?;
        std::fs::write(&xmp, b"changed xmp")?;
        assert!(verify_sources(&marker, "later-run", Some(&selected)).is_err());
        std::fs::remove_file(&media)?;
        marker
            .blake3_log
            .get_mut("image.jpg")
            .context("synthetic entry missing")?
            .library_asset = Some(digest.clone());
        marker
            .photos_imported_assets
            .push(crate::pipeline::verification::LibraryAssetRecord {
                rel_path: "image.jxl".into(),
                blake3: digest,
                photos_uuid: Some("synthetic-uuid".into()),
                ..Default::default()
            });
        // A complete prior receipt may be reverified even if the source is
        // gone, but an unpaired receipt cannot turn back into a pending import.
        verify_sources(&marker, "later-run", Some(&excluded))?;
        assert!(verify_sources(&marker, "synthetic-run", Some(&selected)).is_err());
        marker.photos_imported_assets.clear();
        assert!(verify_sources(&marker, "later-run", Some(&excluded)).is_err());
        Ok(())
    }

    #[test]
    fn fresh_photos_proof_distinguishes_rewritten_bytes_from_equivalent_hash_forms() {
        let library = Path::new("synthetic.photoslibrary");
        let mut saved = LibraryAssetRecord {
            rel_path: "clip.gif".into(),
            blake3: "a".repeat(64),
            sync_status: "photos_local".into(),
            photos_uuid: Some("fixture/L0/001".into()),
            ..Default::default()
        };
        let mut observed = LibraryHandle {
            photos_library_path: Some(library.into()),
            imported_assets: vec![LibraryAssetRecord {
                photos_uuid: Some("fixture".into()),
                library_blake3: Some(saved.blake3.clone()),
                ..saved.clone()
            }],
            ..Default::default()
        };
        assert!(verify_custody(Some(library), &observed, [(&saved, true)]).is_ok());
        saved.library_blake3 = Some("b".repeat(64));
        observed.imported_assets[0]
            .library_blake3
            .clone_from(&saved.library_blake3);
        assert!(verify_custody(Some(library), &observed, [(&saved, false)]).is_ok());
        assert!(verify_custody(Some(library), &observed, [(&saved, true)]).is_err());
        observed.imported_assets[0].photos_uuid = Some("different".into());
        assert!(verify_custody(Some(library), &observed, [(&saved, false)]).is_err());
    }

    #[test]
    fn source_cleanup_requires_unquarantined_exact_photos_bytes() {
        let mut asset = crate::pipeline::verification::LibraryAssetRecord {
            blake3: "a".repeat(64),
            sync_status: "photos_local".into(),
            ..Default::default()
        };
        assert!(accepts_custody(&asset, true));
        asset.quarantined = true;
        assert!(!accepts_custody(&asset, false));
        asset.quarantined = false;
        asset.library_blake3 = Some("b".repeat(64));
        assert!(accepts_custody(&asset, false));
        assert!(!accepts_custody(&asset, true));
        asset.sync_status = "unknown".into();
        assert!(!accepts_custody(&asset, false));
    }

    #[test]
    fn single_file_scope_allows_sibling_output_without_admitting_other_files() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let source = root.join("one.jpg");
        let other = root.join("other.jpg");
        let output = root.join("one_optimized");
        std::fs::write(&source, b"one")?;
        std::fs::write(&other, b"other")?;
        std::fs::create_dir(&output)?;
        let single = selected_single_source(&root, &source)?;
        assert_eq!(single.as_deref(), Some("one.jpg"));
        let mut marker = WorkingCopyMarker::new(root, output, 0).with_strategy(STRATEGY.into());
        assert!(marker.validate_advanced_source_scope().is_err());
        marker.advanced_single_source = single;
        marker
            .validate_advanced_source_scope()
            .map_err(anyhow::Error::msg)?;
        marker
            .blake3_log
            .insert("other.jpg".into(), Blake3Entry::default());
        assert!(marker.validate_advanced_source_scope().is_err());
        marker.blake3_log.clear();
        marker.strategy = "jxl".into();
        assert!(marker.validate_advanced_source_scope().is_err());
        Ok(())
    }
}
