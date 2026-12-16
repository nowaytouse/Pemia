//! Checkpointed Photos delivery for verified advanced conversion outputs.

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::pipeline::verification::{
    Blake3Entry, WorkingCopyMarker, read_marker, write_marker_atomic,
};

const STRATEGY: &str = "advanced-photos";

#[derive(Debug, Serialize)]
pub struct Receipt {
    pub photos_verified: usize,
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
        ensure!(
            !run_id.is_empty() && run_id.len() <= 256 && run_id.is_ascii(),
            "invalid advanced invocation identity"
        );
        let (source_root, output_root) =
            canonical_roots(Path::new(&source_root), Path::new(&output_root))?;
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
            std::env::var_os("PEMIA_ADVANCED_RESUME").is_some_and(|value| value == "1")
                && marker.blake3_log.contains_key(relative)
        };
        let metadata = std::fs::symlink_metadata(source)?;
        ensure!(metadata.is_file(), "advanced source is not a regular file");
        let sidecars =
            crate::metadata::XmpSidecarIndex::capture_xmp_and_aae(&[source.to_path_buf()])?;
        let inputs = crate::checkpoint::DeliveryInputs::capture(&source_root, source, &sidecars)?;
        let hash =
            crate::batch::DiscoveredSource::from_metadata(source, &metadata)?.content_blake3();
        crate::pipeline::verification::verify_regular_file_blake3(source, &hash)?;
        Ok(Some(Self {
            source_root,
            output_root,
            source: source.to_path_buf(),
            hash,
            inputs,
            run_id,
            resume_recorded,
        }))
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
        record(
            &self.source_root,
            &self.output_root,
            &self.source,
            output,
            &self.hash,
            &self.run_id,
            &self.inputs,
        )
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
        if entry.src != entry.out {
            super::special_media::verify_advanced_replacement(
                &source,
                &self.output_root.join(output),
            )?;
        }
        self.verify_inputs()?;
        // Only a source actually re-admitted and verified by this worker can
        // enter the current cleanup pass. Keep the original Photos receipt.
        if marker.delete_source == Some(true) && *recorded_run != self.run_id {
            recorded_run.clone_from(&self.run_id);
            write_marker_atomic(&marker)?;
        }
        Ok(())
    }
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
fn record(
    source_root: &Path,
    output_root: &Path,
    source: &Path,
    output: &Path,
    source_hash: &str,
    run_id: &str,
    inputs: &crate::checkpoint::DeliveryInputs,
) -> Result<()> {
    let (source_root, output_root) = canonical_roots(source_root, output_root)?;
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
            existing == &entry,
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
                        .is_some_and(|id| !id.is_empty()),
                "previous Photos receipt is incomplete"
            );
            if recorded_run != run_id {
                continue;
            }
        }
        // The importer enumerates the whole checkpoint. Unsubmitted outputs
        // need fresh admission, even when their source bytes are unchanged.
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
        if entry.src != entry.out {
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

fn accepts_custody(
    asset: &crate::pipeline::verification::LibraryAssetRecord,
    exact_bytes: bool,
) -> bool {
    !asset.quarantined
        && ["uploaded", "photos_local"].contains(&asset.sync_status.as_str())
        && (!exact_bytes
            || asset
                .library_blake3
                .as_ref()
                .is_none_or(|hash| hash == &asset.blake3))
}

/// Import recorded outputs and freshly verify the persisted UUIDs and bytes.
pub fn finish(
    source: &Path,
    output: &Path,
    delete_source: bool,
    converted_this_run: usize,
    resume_sources: Option<&BTreeSet<&OsStr>>,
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
        if resume_sources.is_some() {
            marker.blake3_log.len() >= converted_this_run
        } else {
            marker.blake3_log.len() == converted_this_run
        },
        "advanced converted output count does not match its checkpoint"
    );
    if marker.blake3_log.is_empty() {
        return Ok(Receipt {
            photos_verified: 0,
            source_deleted: 0,
        });
    }
    verify_sources(&marker, run_id, resume_sources)?;
    let cleanup_requested = delete_source
        && (converted_this_run > 0
            || (resume_sources.is_some()
                && super::advanced_local_delete::has_run_entries(&marker, run_id)));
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
    ensure!(
        verified.imported_assets.len() == candidates.len()
            && verified.import_error_count == 0
            && verified
                .imported_assets
                .iter()
                .all(|asset| accepts_custody(asset, false)),
        "advanced Photos re-verification is incomplete"
    );
    verify_sources(&marker, run_id, resume_sources)?;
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
        let verify_photos = |_: &Path, delivered: &Path| -> Result<()> {
            crate::fast_img::verify_marker_active_photos_library(&marker)?;
            let candidate = *candidates_by_path
                .get(delivered)
                .context("Photos cleanup output has no verified candidate")?;
            let asset = *assets_by_path
                .get(candidate.rel_path.as_str())
                .context("Photos cleanup output has no persisted UUID")?;
            let checked = crate::fast_img::reverify_media_outputs_in_library(
                std::slice::from_ref(candidate),
                std::slice::from_ref(asset),
                marker.photos_library_path.as_deref(),
            )?;
            ensure!(
                checked.imported_assets.len() == 1
                    && checked.import_error_count == 0
                    && checked
                        .imported_assets
                        .iter()
                        .all(|asset| accepts_custody(asset, true)),
                "Photos cleanup custody re-verification incomplete or quarantined"
            );
            Ok(())
        };
        super::advanced_local_delete::finish_locked(&marker, run_id, extra, &verify_photos)?
    } else {
        0
    };
    Ok(Receipt {
        photos_verified: candidates.len(),
        source_deleted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
