//! Final source cleanup for explicitly requested, independently verified local deliveries.

use anyhow::{Context, Result, bail, ensure};
use std::path::{Path, PathBuf};

use crate::pipeline::verification::{
    FinalInputObservation, WorkingCopyMarker, read_marker, write_marker_atomic,
};

/// A resume must use a matching saved destination, never allocate the next suffix.
pub fn resume_output(selected: &Path, base: &Path, worker: &str) -> Result<PathBuf> {
    use crate::pipeline::verification::{
        allocated_working_copy_name, matching_working_copy_markers, selected_working_copy_marker,
    };
    let input = selected.canonicalize()?;
    let source = if input.is_dir() {
        &input
    } else {
        input.parent().context("missing source folder")?
    };
    let single = super::advanced_photos::selected_single_source(source, selected)?;
    let parent = base
        .parent()
        .context("missing destination folder")?
        .canonicalize()?;
    let name = base
        .file_name()
        .and_then(|n| n.to_str())
        .context("invalid output name")?;
    let mut markers = matching_working_copy_markers(source, "advanced-photos")?;
    let policy = crate::delivery_codec_strategy::advanced_regular_policy();
    markers.retain(|m| {
        m.working_copy.parent() == Some(&parent)
            && m.working_copy
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| allocated_working_copy_name(name, n))
            && m.advanced_single_source == single
            && (m.advanced_vid_repairs.is_empty() || worker == "VID")
            && (m.advanced_worker_settings.is_empty()
                || m.advanced_worker_settings.contains_key(worker))
            && m.advanced_policy == Some(policy)
            && m.advanced_exclude_regular == crate::delivery_codec_strategy::exclude_regular()
            && m.delete_source == Some(true)
            && m.photos_library_path.is_none()
    });
    let saved = selected_working_copy_marker(&markers)?.context(
        "No matching local cleanup checkpoint. Restore the previous settings or start a new task",
    )?;
    Ok(saved.working_copy.clone())
}

/// Reserve a local delivery checkpoint before any worker starts.
pub fn open(source: &Path, output: &Path, selected: &Path, fresh: bool) -> Result<()> {
    let source = source.canonicalize()?;
    let output = output.canonicalize()?;
    ensure!(
        source.is_dir() && output.is_dir(),
        "local task roots must be directories"
    );
    let single = super::advanced_photos::selected_single_source(&source, selected)?;
    let _lock = super::advanced_photos::marker_lock(&output)?;
    if fresh {
        ensure!(
            std::fs::read_dir(&output)?.next().is_none(),
            "new local output is not empty"
        );
        match read_marker(&output) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Ok(_) => bail!("local output already has a checkpoint"),
            Err(error) => return Err(error.into()),
        }
        let mut marker =
            WorkingCopyMarker::new(source, output, 0).with_strategy("advanced-photos".into());
        marker.delete_source = Some(true);
        marker.advanced_single_source = single;
        marker.advanced_exclude_regular = crate::delivery_codec_strategy::exclude_regular();
        marker.advanced_policy = Some(crate::delivery_codec_strategy::advanced_regular_policy());
        marker
            .validate_advanced_source_scope()
            .map_err(anyhow::Error::msg)?;
        write_marker_atomic(&marker)?;
    } else {
        let marker = load_local(&source, &output)?;
        ensure!(
            marker.advanced_single_source == single,
            "saved local cleanup selection differs"
        );
    }
    Ok(())
}

fn load_local(source: &Path, output: &Path) -> Result<WorkingCopyMarker> {
    let marker = super::advanced_photos::load(source, output)?;
    ensure!(
        marker.delete_source == Some(true)
            && marker.photos_library_path.is_none()
            && marker.photos_package_binding.is_none()
            && marker.photos_imported_assets.is_empty()
            && marker
                .photos_submission_history()
                .is_some_and(|history| history.intents.is_empty()),
        "local cleanup requires a local checkpoint with source deletion enabled"
    );
    Ok(marker)
}

pub(super) fn has_run_entries(marker: &WorkingCopyMarker, run_id: &str) -> bool {
    marker
        .advanced_source_inputs
        .values()
        .any(|(run, _)| run == run_id)
}

/// Reused outputs count as skips. Only a freshly rechecked delivery may
/// proceed to final verification when there were no new conversions.
pub fn has_current_proofs(source: &Path, output: &Path, run_id: &str) -> Result<bool> {
    let source = source.canonicalize()?;
    let output = output.canonicalize()?;
    let _lock = super::advanced_photos::marker_lock(&output)?;
    Ok(has_run_entries(&load_local(&source, &output)?, run_id))
}

/// Delete only current-run successful sources after fresh proof of their exact delivery.
pub fn finish(
    source: &Path,
    output: &Path,
    run_id: &str,
    verify_extra: &impl Fn(&Path, &Path) -> Result<()>,
) -> Result<usize> {
    finish_with_repairs(source, output, run_id, verify_extra, &mut 0)
}

/// Count confirmed repair removals even if a later item stops cleanup.
///
/// # Errors
/// Returns the same verification and cleanup failures as [`finish`].
pub fn finish_with_repairs(
    source: &Path,
    output: &Path,
    run_id: &str,
    verify_extra: &impl Fn(&Path, &Path) -> Result<()>,
    repaired_deleted: &mut usize,
) -> Result<usize> {
    let source = source.canonicalize()?;
    let output = output.canonicalize()?;
    let _lock = super::advanced_photos::marker_lock(&output)?;
    let marker = load_local(&source, &output)?;
    finish_locked(
        &marker,
        run_id,
        verify_extra,
        &|_, _| Ok(()),
        repaired_deleted,
    )
}

pub(super) struct VerifiedPair<'a> {
    relative: &'a str,
    before: &'a crate::checkpoint::DeliveryInputs,
    input: PathBuf,
    delivered: PathBuf,
    source_proof: FinalInputObservation,
    output_proof: FinalInputObservation,
}

pub(super) fn prepare_locked<'a>(
    marker: &'a WorkingCopyMarker,
    run_id: &str,
    verify_extra: &impl Fn(&Path, &Path) -> Result<()>,
) -> Result<Vec<VerifiedPair<'a>>> {
    ensure!(
        marker.strategy == "advanced-photos" && marker.delete_source == Some(true),
        "source cleanup was not authorized for this task"
    );
    let source = marker.src_dir.canonicalize()?;
    let output = marker.working_copy.canonicalize()?;
    ensure!(
        source == marker.src_dir && output == marker.working_copy,
        "source or output root changed"
    );
    marker
        .validate_advanced_source_scope()
        .map_err(anyhow::Error::msg)?;
    let items = marker
        .advanced_source_inputs
        .iter()
        .filter(|(_, (run, _))| run == run_id)
        .collect::<Vec<_>>();
    ensure!(
        !items.is_empty(),
        "this run has no source cleanup evidence; originals retained"
    );
    let paths = items
        .iter()
        .map(|(rel, _)| source.join(rel))
        .collect::<Vec<_>>();
    let index = crate::metadata::XmpSidecarIndex::capture_xmp_and_aae(&paths)?;
    let mut paired = crate::live_photo::LivePhotoScan::default();
    let mut verified = Vec::with_capacity(items.len());
    for (relative, (_, before)) in items {
        crate::batch_control::checkpoint()?;
        let entry = marker
            .blake3_log
            .get(relative)
            .context("missing delivered output evidence")?;
        let out_rel = entry
            .out_rel
            .as_deref()
            .context("missing delivered output path")?;
        crate::pipeline::verification::validate_no_symlink_components(&source, Path::new(relative))
            .map_err(anyhow::Error::msg)?;
        crate::pipeline::verification::validate_no_symlink_components(&output, Path::new(out_rel))
            .map_err(anyhow::Error::msg)?;
        let input = source.join(relative);
        ensure!(
            !paired.is_live(&input)?,
            "A single-file receipt cannot authorize Live Photo cleanup"
        );
        let delivered = output.join(out_rel);
        ensure!(
            before.matches_observation(&crate::checkpoint::DeliveryInputs::capture(
                &source, &input, &index
            )?),
            "source or companion changed since conversion; sources retained"
        );
        let source_proof = FinalInputObservation::capture(&input)?;
        let output_proof = FinalInputObservation::capture(&delivered)?;
        ensure!(
            source_proof.blake3() == entry.src && output_proof.blake3() == entry.out,
            "source or output changed since delivery"
        );
        crate::metadata::verify_exact_metadata_copy(&input, &delivered)?;
        let repair = marker.advanced_vid_repairs.contains(relative);
        if let Some(xmp) = index.find(&input)? {
            let packet = FinalInputObservation::capture(&xmp)?;
            let destination = crate::metadata::find_xmp_sidecar(&delivered)?
                .as_deref()
                .map(FinalInputObservation::capture)
                .transpose()?;
            // Photos only imports the media, not an adjacent XML file.
            ensure!(
                !repair || marker.photos_library_path.is_none() || destination.is_none(),
                "private Photos staging cannot authorize source XMP cleanup"
            );
            crate::checkpoint::verify_cleanup_xmp(
                &input,
                &delivered,
                &packet,
                destination.as_ref(),
                marker.photos_library_path.is_some(),
            )
            .context("source XMP preservation could not be verified before cleanup")?;
            packet.verify_unchanged()?;
        }
        ensure!(
            !repair || entry.src != entry.out,
            "a VID repair cannot be a byte copy"
        );
        if source_proof.blake3() != output_proof.blake3() {
            use super::special_media::ReplacementProof;
            use crate::image::format_detect::FormatKind;
            let proof = if repair
                && matches!(
                    crate::format_detect::detect_regular_file_format(&delivered)?,
                    FormatKind::Mov | FormatKind::Mp4
                ) {
                // The damaged audio packet cannot pass a generic decode. The repair proof
                // below compares the exact bitstream change and all decoded samples.
                if let Some(packet) = index.find(&input)?
                    && let Some(reason) = super::special_media::sidecar_reason(&packet)?
                {
                    bail!("XMP sidecar declares special media: {reason}");
                }
                ReplacementProof::Presentation
            } else {
                super::special_media::verify_indexed_replacement(&input, &delivered, &index)?
            };
            if repair {
                crate::gif_recovery::Destination::for_photos(marker.photos_library_path.is_some())
                    .verify_video_repair(&source_proof, &output_proof)?;
            } else if crate::image::format_detect::detect_true_format(&input)? == FormatKind::Jpeg
                && crate::image::format_detect::detect_true_format(&delivered)? == FormatKind::Jxl
            {
                ensure!(
                    matches!(crate::fast_img::verify_final_jxl_delivery_integrity(&input, &delivered)?,
                        crate::fast_img::IntegrityResult::RoundtripMatch { source_hash, output_hash }
                            if source_hash == entry.src && output_hash == entry.out),
                    "JPEG reconstruction proof did not match the recorded delivery"
                );
            } else if matches!(
                crate::image::format_detect::detect_true_format(&delivered)?,
                FormatKind::Mov | FormatKind::Mp4 | FormatKind::Gif | FormatKind::Mkv
            ) {
                super::vid_delivery::advanced::verify(&source_proof, &output_proof)?;
            } else if !matches!(proof, ReplacementProof::ExactAnimation) {
                verify_extra(&input, &delivered).context(
                    "no strict source deletion proof for this conversion; source retained",
                )?;
            }
        }
        verified.push(VerifiedPair {
            relative,
            before,
            input,
            delivered,
            source_proof,
            output_proof,
        });
    }
    paired.verify_unchanged()?;
    index.verify_unchanged()?;
    Ok(verified)
}

pub(crate) fn finish_locked(
    marker: &WorkingCopyMarker,
    run_id: &str,
    verify_extra: &impl Fn(&Path, &Path) -> Result<()>,
    before_delete: &impl Fn(&Path, &Path) -> Result<()>,
    repaired_deleted: &mut usize,
) -> Result<usize> {
    let _uncached = crate::common_utils::UncachedVerificationScope::new()?;
    let verified = prepare_locked(marker, run_id, verify_extra)?;
    let source = &marker.src_dir;
    let mut deleted = 0;
    for VerifiedPair {
        relative,
        before,
        input,
        delivered,
        source_proof,
        output_proof,
    } in verified
    {
        (|| -> Result<()> {
            crate::batch_control::checkpoint()?;
            let index = crate::metadata::XmpSidecarIndex::capture_xmp_and_aae(std::slice::from_ref(&input))?;
            ensure!(before.matches_observation(&crate::checkpoint::DeliveryInputs::capture(source, &input, &index)?), "source or companion changed before cleanup");
            source_proof.verify_unchanged()?;
            output_proof.verify_unchanged()?;
            crate::checkpoint::delete_after_custody_check(&source_proof, &output_proof, marker.photos_library_path.is_some(), || {
                crate::batch_control::checkpoint()?;
                before_delete(&input, &delivered)?;
                ensure!(crate::live_photo::find_live_companions(&input)?.is_empty(),"Live Photo companion found before cleanup. Original retained");
                let index = crate::metadata::XmpSidecarIndex::capture_xmp_and_aae(std::slice::from_ref(&input))?;
                ensure!(before.matches_observation(&crate::checkpoint::DeliveryInputs::capture(source, &input, &index)?), "source or companion changed during final custody verification");
                if marker.photos_library_path.is_some() && marker.advanced_vid_repairs.contains(relative) {
                    ensure!(crate::metadata::standalone_delivery_xmp(&delivered)?.is_none(), "unexpected private repair companion");
                }
                Ok(())
            })?;
            Ok(())
        })().with_context(|| format!("source cleanup stopped after {deleted} confirmed deletion(s), relative path {relative:?}"))?;
        deleted += 1;
        if marker.advanced_vid_repairs.contains(relative) {
            *repaired_deleted += 1;
        }
    }
    Ok(deleted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::verification::Blake3Entry;

    #[test]
    fn observed_delete_rejects_a_changed_source() -> Result<()> {
        let root = tempfile::tempdir()?;
        let source = root.path().join("source");
        let output = root.path().join("output");
        std::fs::write(&source, b"original source")?;
        std::fs::write(&output, b"verified output")?;
        let source_proof = FinalInputObservation::capture(&source)?;
        let output_proof = FinalInputObservation::capture(&output)?;
        std::fs::write(&source, b"changed source")?;
        assert!(
            crate::checkpoint::safe_delete_original_observed(
                &source,
                &output,
                1,
                &source_proof,
                &output_proof
            )
            .is_err()
        );
        assert_eq!(std::fs::read(&source)?, b"changed source");
        Ok(())
    }

    #[test]
    fn observed_delete_rechecks_output_after_library_query() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("source.gif");
        let output = dir.path().join("copy.gif");
        let bytes =
            b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xff\xff\xff,\0\0\0\0\x01\0\x01\0\0\x02\x02D\x01\0;";
        std::fs::write(&input, bytes)?;
        std::fs::write(&output, bytes)?;
        let source = FinalInputObservation::capture(&input)?;
        let copy = FinalInputObservation::capture(&output)?;
        let result = crate::checkpoint::delete_after_custody_check(&source, &copy, true, || {
            std::fs::write(&output, b"replaced during library lookup")?;
            Ok(())
        });
        assert!(result.is_err());
        assert_eq!(std::fs::read(&output)?, b"replaced during library lookup");
        source.verify_unchanged()?;
        Ok(())
    }

    #[test]
    fn nested_single_file_output_binds_only_the_selected_source() -> Result<()> {
        if crate::common_utils::isolated_test_process() {
            return Ok(());
        }
        let root = tempfile::tempdir()?;
        let _env = crate::common_utils::EnvGuard::set(
            crate::constants::ENV_MFB_HOME_ROOT,
            root.path().join("state").to_str().unwrap(),
        );
        let source = root.path().join("source");
        let output = source.join("optimized");
        std::fs::create_dir_all(&output)?;
        let selected = source.join("selected.jpg");
        let other = source.join("other.jpg");
        std::fs::write(&selected, b"selected synthetic file")?;
        std::fs::write(&other, b"other synthetic file")?;
        open(&source, &output, &selected, true)?;
        let marker = read_marker(&output)?;
        assert_eq!(
            marker.advanced_single_source.as_deref(),
            Some("selected.jpg")
        );
        assert!(open(&source, &output, &other, false).is_err());
        let mut escaped = marker;
        escaped.blake3_log.insert(
            "other.jpg".into(),
            Blake3Entry {
                src: "a".repeat(64),
                out: "b".repeat(64),
                out_rel: Some("other.jxl".into()),
                library_asset: None,
            },
        );
        assert!(write_marker_atomic(&escaped).is_err());
        assert_eq!(std::fs::read(selected)?, b"selected synthetic file");
        assert_eq!(std::fs::read(other)?, b"other synthetic file");
        Ok(())
    }

    #[test]
    fn verified_reuse_activates_cleanup_but_xmp_conflicts_fail_before_import() -> Result<()> {
        use crate::advanced_photos::SourceSnapshot;
        use crate::common_utils::EnvGuard;

        if crate::common_utils::isolated_test_process() {
            return Ok(());
        }
        let root = tempfile::tempdir()?;
        let source = root.path().join("source");
        let output = root.path().join("output");
        std::fs::create_dir(&source)?;
        std::fs::create_dir(&output)?;
        let source = source.canonicalize()?;
        let output = output.canonicalize()?;
        let _environment = [
            EnvGuard::set(
                crate::constants::ENV_MFB_HOME_ROOT,
                root.path().join("state").to_str().unwrap(),
            ),
            EnvGuard::set("PEMIA_ADVANCED_DELETE_SOURCE", "1"),
            EnvGuard::set("PEMIA_ADVANCED_SOURCE_ROOT", source.to_str().unwrap()),
            EnvGuard::set("PEMIA_ADVANCED_PHOTOS_OUTPUT", output.to_str().unwrap()),
        ];
        let input = source.join("clip.gif");
        let delivered = output.join("clip.gif");
        let bytes =
            b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xff\xff\xff,\0\0\0\0\x01\0\x01\0\0\x02\x02D\x01\0;";
        std::fs::write(&input, bytes)?;
        std::fs::write(source.join("clip.xmp"), b"synthetic packet")?;
        open(&source, &output, &source, true)?;
        let snapshot = || {
            SourceSnapshot::for_worker(&input, Some(("VID", "synthetic-settings".into())))?
                .context("expected cleanup snapshot")
        };
        {
            let _id = EnvGuard::set("MFB_RUN_ID", "first");
            let proof = snapshot()?;
            std::fs::copy(&input, &delivered)?;
            proof.record(&delivered)?;
        }
        let _id = EnvGuard::set("MFB_RUN_ID", "resume");
        open(&source, &output, &source, false)?;
        assert!(!snapshot()?.reuse_recorded()?);
        let _resume = EnvGuard::set("PEMIA_ADVANCED_RESUME", "1");
        assert_eq!(resume_output(&source, &output, "VID")?, output);
        assert!(resume_output(&source, &output, "IMG").is_err());
        assert!(SourceSnapshot::for_worker(&input, Some(("VID", "changed".into()))).is_err());
        std::fs::write(&delivered, b"changed output")?;
        assert!(snapshot()?.reuse_recorded().is_err());
        assert!(!has_current_proofs(&source, &output, "resume")?);
        std::fs::copy(&input, &delivered)?;
        std::fs::File::open(&delivered)?.set_modified(std::fs::metadata(&input)?.modified()?)?;
        assert!(snapshot()?.reuse_recorded()?);
        assert!(has_current_proofs(&source, &output, "resume")?);
        let marker = read_marker(&output)?;
        let no_extra = |_: &Path, _: &Path| anyhow::bail!("unexpected conversion");
        let xmp = output.join("clip.xmp");
        std::fs::write(&xmp, b"conflicting packet")?;
        let blocked = prepare_locked(&marker, "resume", &no_extra)
            .err()
            .context("XMP conflict accepted")?;
        assert!(format!("{blocked:#}").contains("conflicting adjacent XMP"));
        assert_eq!(std::fs::read(&input)?, bytes);
        std::fs::copy(source.join("clip.xmp"), &xmp)?;
        assert_eq!(finish(&source, &output, "resume", &no_extra)?, 1);
        assert!(!input.exists());
        assert_eq!(std::fs::read(delivered)?, bytes);
        assert_eq!(std::fs::read(xmp)?, b"synthetic packet");
        Ok(())
    }

    #[test]
    fn local_cleanup_uses_only_current_run_and_rechecks_companions() -> Result<()> {
        if crate::common_utils::isolated_test_process() {
            return Ok(());
        }
        let root = tempfile::tempdir()?;
        let _env = crate::common_utils::EnvGuard::set(
            crate::constants::ENV_MFB_HOME_ROOT,
            root.path().join("state").to_str().unwrap(),
        );
        let source = root.path().join("source");
        let output = root.path().join("output");
        std::fs::create_dir(&source)?;
        std::fs::create_dir(&output)?;
        let source = source.canonicalize()?;
        let output = output.canonicalize()?;
        let input = source.join("example.gif");
        let delivered = output.join("example.gif");
        let gif =
            b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xff\xff\xff,\0\0\0\0\x01\0\x01\0\0\x02\x02D\x01\0;";
        std::fs::write(&input, gif)?;
        std::fs::copy(&input, &delivered)?;
        std::fs::File::open(&delivered)?.set_modified(std::fs::metadata(&input)?.modified()?)?;
        let index =
            crate::metadata::XmpSidecarIndex::capture_xmp_and_aae(std::slice::from_ref(&input))?;
        let inputs = crate::checkpoint::DeliveryInputs::capture(&source, &input, &index)?;
        let hash = blake3::hash(gif).to_hex().to_string();
        let mut marker = WorkingCopyMarker::new(source.clone(), output.clone(), 1)
            .with_strategy("advanced-photos".into());
        marker.delete_source = Some(true);
        marker.advanced_policy = Some(crate::delivery_codec_strategy::advanced_regular_policy());
        marker.blake3_log.insert(
            "example.gif".into(),
            Blake3Entry {
                src: hash.clone(),
                out: hash,
                out_rel: Some("example.gif".into()),
                library_asset: None,
            },
        );
        marker
            .advanced_source_inputs
            .insert("example.gif".into(), ("run-one".into(), inputs));
        write_marker_atomic(&marker)?;

        let no_extra = |_: &Path, _: &Path| anyhow::bail!("unsupported conversion");
        assert!(finish(&source, &output, "another-run", &no_extra).is_err());
        assert_eq!(prepare_locked(&marker, "run-one", &no_extra)?.len(), 1);
        assert_eq!(std::fs::read(&input)?, gif);
        let sidecar = source.join("example.xmp");
        std::fs::write(&sidecar, b"new companion")?;
        assert!(prepare_locked(&marker, "run-one", &no_extra).is_err());
        assert!(finish(&source, &output, "run-one", &no_extra).is_err());
        assert_eq!(std::fs::read(&input)?, gif);
        std::fs::remove_file(sidecar)?;
        assert_eq!(finish(&source, &output, "run-one", &no_extra)?, 1);
        assert!(!input.exists());
        assert_eq!(std::fs::read(&delivered)?, gif);
        assert!(finish(&source, &output, "run-one", &no_extra).is_err());

        let next = source.join("next.gif");
        let next_output = output.join("next.gif");
        let old_kept = source.join("old-kept.gif");
        let old_output = output.join("old-kept.gif");
        std::fs::write(&old_kept, gif)?;
        std::fs::copy(&old_kept, &old_output)?;
        let old_index =
            crate::metadata::XmpSidecarIndex::capture_xmp_and_aae(std::slice::from_ref(&old_kept))?;
        let old_inputs =
            crate::checkpoint::DeliveryInputs::capture(&source, &old_kept, &old_index)?;
        std::fs::write(&next, gif)?;
        std::fs::copy(&next, &next_output)?;
        std::fs::File::open(&next_output)?.set_modified(std::fs::metadata(&next)?.modified()?)?;
        let next_index =
            crate::metadata::XmpSidecarIndex::capture_xmp_and_aae(std::slice::from_ref(&next))?;
        let next_inputs = crate::checkpoint::DeliveryInputs::capture(&source, &next, &next_index)?;
        let mut resumed = read_marker(&output)?;
        let hash = blake3::hash(gif).to_hex().to_string();
        resumed.blake3_log.insert(
            "next.gif".into(),
            Blake3Entry {
                src: hash.clone(),
                out: hash,
                out_rel: Some("next.gif".into()),
                library_asset: None,
            },
        );
        let old_hash = blake3::hash(gif).to_hex().to_string();
        resumed.blake3_log.insert(
            "old-kept.gif".into(),
            Blake3Entry {
                src: old_hash.clone(),
                out: old_hash,
                out_rel: Some("old-kept.gif".into()),
                library_asset: None,
            },
        );
        resumed
            .advanced_source_inputs
            .insert("old-kept.gif".into(), ("run-one".into(), old_inputs));
        resumed.src_jpeg_count = 3;
        resumed
            .advanced_source_inputs
            .insert("next.gif".into(), ("run-two".into(), next_inputs));
        write_marker_atomic(&resumed)?;
        assert_eq!(finish(&source, &output, "run-two", &no_extra)?, 1);
        assert!(!input.exists() && !next.exists());
        assert_eq!(std::fs::read(old_kept)?, gif);
        assert_eq!(std::fs::read(delivered)?, gif);
        assert_eq!(std::fs::read(next_output)?, gif);
        Ok(())
    }
}
