//! Final source cleanup for explicitly requested, independently verified local deliveries.

use anyhow::{Context, Result, bail, ensure};
use std::path::{Path, PathBuf};

use crate::pipeline::verification::{
    FinalInputObservation, WorkingCopyMarker, read_marker, write_marker_atomic,
};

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
        marker
            .validate_advanced_source_scope()
            .map_err(anyhow::Error::msg)?;
        write_marker_atomic(&marker)?;
    } else {
        let marker = read_marker(&output)?;
        ensure!(
            marker.strategy == "advanced-photos"
                && marker.src_dir == source
                && marker.working_copy == output
                && marker.advanced_single_source == single
                && marker.advanced_exclude_regular
                    == crate::delivery_codec_strategy::exclude_regular()
                && marker.delete_source == Some(true),
            "saved local cleanup choice or task roots differ"
        );
        marker
            .validate_advanced_source_scope()
            .map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

/// Delete only current-run successful sources after fresh proof of their exact delivery.
pub fn finish(
    source: &Path,
    output: &Path,
    run_id: &str,
    verify_extra: &impl Fn(&Path, &Path) -> Result<()>,
) -> Result<usize> {
    let source = source.canonicalize()?;
    let output = output.canonicalize()?;
    let _lock = super::advanced_photos::marker_lock(&output)?;
    let marker = read_marker(&output)?;
    ensure!(
        marker.strategy == "advanced-photos"
            && marker.src_dir == source
            && marker.working_copy == output
            && marker.advanced_exclude_regular == crate::delivery_codec_strategy::exclude_regular()
            && marker.delete_source == Some(true),
        "local cleanup checkpoint or choice differs"
    );
    finish_locked(&marker, run_id, verify_extra, &|_, _| Ok(()))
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
        if source_proof.blake3() != output_proof.blake3() {
            use crate::image::format_detect::FormatKind;
            super::special_media::verify_indexed_replacement(&input, &delivered, &index)?;
            if crate::image::format_detect::detect_true_format(&input)? == FormatKind::Jpeg
                && crate::image::format_detect::detect_true_format(&delivered)? == FormatKind::Jxl
            {
                ensure!(
                    matches!(crate::fast_img::verify_final_jxl_delivery_integrity(&input, &delivered)?,
                        crate::fast_img::IntegrityResult::RoundtripMatch { source_hash, output_hash }
                            if source_hash == entry.src && output_hash == entry.out),
                    "JPEG reconstruction proof did not match the recorded delivery"
                );
            } else {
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
    Ok(verified)
}

pub(crate) fn finish_locked(
    marker: &WorkingCopyMarker,
    run_id: &str,
    verify_extra: &impl Fn(&Path, &Path) -> Result<()>,
    before_delete: &impl Fn(&Path, &Path) -> Result<()>,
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
            before_delete(&input, &delivered)?;
            ensure!(crate::live_photo::find_live_companions(&input)?.is_empty(),"Live Photo companion found before cleanup. Original retained");
            let index = crate::metadata::XmpSidecarIndex::capture_xmp_and_aae(std::slice::from_ref(&input))?;
            ensure!(before.matches_observation(&crate::checkpoint::DeliveryInputs::capture(source, &input, &index)?), "source or companion changed during final custody verification");
            source_proof.verify_unchanged()?;
            output_proof.verify_unchanged()?;
            crate::checkpoint::safe_delete_original_observed(&input, &delivered, 1, &source_proof, &output_proof)?;
            Ok(())
        })().with_context(|| format!("source cleanup stopped after {deleted} confirmed deletion(s), relative path {relative:?}"))?;
        deleted += 1;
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
