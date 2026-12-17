//! Inspect Fast VID originals in place or admit them to Photos with an exact byte hash.
#![expect(
    clippy::redundant_pub_crate,
    reason = "the worker exposes these helpers only within the binary crate"
)]
use super::fast_img_ignored::{IgnoredInventory, IgnoredReason};
use super::fast_img_result::ProbeFailures;
use super::{
    FastImgInputScope, FastImgRunOptions, FastImgSourceInventory, fast_img_file_failure_line,
};
use anyhow::{Context, Result};
use foundation::ModernLossyStaticCandidate;
use foundation::batch::AdmittedImageFile;
use foundation::delivery_codec_strategy::{FastVidOriginal, OriginalProbe, probe_original};
use foundation::fast_img_store::{FastImgAdmissionPlan, FastImgAdmissionRoute};
use foundation::image::format_detect::FormatKind;
use foundation::live_photo::LivePhotoScan;
use foundation::metadata::XmpSidecarIndex;
use foundation::pipeline::verification::fast_img_relative_key;
use foundation::pipeline::verification::{
    FastImgStageName, FinalInputObservation, WorkingCopyMarker,
};
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

pub(super) fn validate_selection(input: &Path) -> Result<()> {
    match std::fs::symlink_metadata(input) {
        Ok(metadata) => anyhow::ensure!(
            !metadata.file_type().is_symlink(),
            "select the original file or folder directly; the selection is a symbolic link"
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

struct OriginalInspection<'a> {
    observed: &'a [AdmittedImageFile],
    ignored: Vec<(PathBuf, IgnoredReason)>,
    finder_metadata: HashSet<&'a Path>,
}

impl OriginalInspection<'_> {
    fn verify(&self) -> Result<()> {
        for source in self.observed {
            // Finder can rewrite its database in place during long media probes.
            if self.finder_metadata.contains(source.path())
                && foundation::io_utils::is_finder_metadata(source.path())?
            {
                continue;
            }
            source.verify_regular_file_unchanged()?;
        }
        Ok(())
    }
}

/// Both delivery routes must agree on exclusions and probe errors. A changed
/// Live Photo index still aborts the entire scan before either route publishes.
fn inspect_originals<'a>(
    observed: &'a [AdmittedImageFile],
    root: &Path,
    original: FastVidOriginal,
    saved_scope: Option<&FastImgAdmissionPlan>,
    lossless: bool,
    live_photos: &mut LivePhotoScan,
    mut classify: impl FnMut(&'a AdmittedImageFile, String, Result<(FormatKind, bool)>),
) -> Result<OriginalInspection<'a>> {
    let progress = foundation::progress::FileStageProgress::new(
        observed.len() as u64,
        foundation::progress::FileProgressStage::FastImgSourcePreparation,
    );
    let mut ignored = Vec::new();
    let mut finder_metadata = HashSet::new();
    let mut deferred = 0;
    for (index, source) in observed.iter().enumerate() {
        foundation::batch_control::checkpoint()?;
        let path = source.path();
        let rel =
            fast_img_relative_key(path, root, "Fast VID original").map_err(anyhow::Error::msg)?;
        // A resumed cleanup cannot admit or reject files outside the saved plan.
        if saved_scope.is_some_and(|saved| !saved.contains_key(&rel)) {
            let reason = match original {
                FastVidOriginal::AppleVid => IgnoredReason::OutsideSavedVidTask,
                FastVidOriginal::AnimatedGif => IgnoredReason::OutsideSavedGifTask,
                FastVidOriginal::HevcMov => IgnoredReason::OutsideSavedMovTask,
            };
            ignored.push((path.to_owned(), reason));
            deferred += 1;
        } else {
            match foundation::media_conversion_gate::reject_suspected_apate_wrapper(path)
                .map_err(anyhow::Error::from)
                .and_then(|()| probe_original(original, path, lossless))
            {
                Ok(OriginalProbe::StaticGif) => {
                    ignored.push((path.to_owned(), IgnoredReason::StaticGif));
                }
                Ok(OriginalProbe::Outside) => {
                    if foundation::io_utils::is_finder_metadata(path)? {
                        source.verify_regular_file_unchanged()?;
                        finder_metadata.insert(path);
                    }
                    ignored.push((path.to_owned(), IgnoredReason::OutsideCurrentPolicyScope));
                }
                Ok(OriginalProbe::Eligible(_) | OriginalProbe::Lossless(_))
                    if live_photos.is_live(path)? =>
                {
                    ignored.push((path.to_owned(), IgnoredReason::LivePhotoPairMember));
                }
                Ok(OriginalProbe::Eligible(format)) => classify(source, rel, Ok((format, false))),
                Ok(OriginalProbe::Lossless(format)) => classify(source, rel, Ok((format, true))),
                Err(error) => classify(source, rel, Err(error)),
            }
        }
        progress.set((index + 1) as u64);
    }
    progress.finish();
    if deferred > 0 {
        let label = original.label();
        println!(
            "[RESUME  ] {deferred} file(s) outside the saved {label} Photos task were not rechecked. This includes files excluded before admission. Select only unprocessed files for a new task to avoid duplicate imports."
        );
    }
    Ok(OriginalInspection {
        observed,
        ignored,
        finder_metadata,
    })
}

pub(super) fn report_mov_policy(enabled: bool, lossless: bool) {
    if lossless {
        foundation::log_eprintln!(
            "[POLICY  ] Proven lossless movies: x265 {}, all presets ultrafast through {}, keep a smaller hvc1 MOV only after complete sample and timeline verification.",
            foundation::x265_params::LOSSLESS,
            if foundation::image::vid_delivery::lossless_mov::veryslow_enabled() {
                "veryslow"
            } else {
                "slower"
            }
        );
    }
    foundation::log_eprintln!(
        "[SETTINGS] prefer_mov={enabled} special_media={} • {}",
        foundation::runtime_config::active().is_none_or(|config| config.execution.special_media),
        if enabled {
            "hvc1 MP4 → MOV, stream copy only, verify all packets and timing or retain MP4"
        } else {
            "keep original hvc1 container"
        }
    );
}

pub(super) fn verify_local(
    options: FastImgRunOptions<'_>,
    original: FastVidOriginal,
) -> Result<()> {
    use foundation::delivery_codec_strategy::RegularLocalDestination;
    let destination = RegularLocalDestination::requested()?;
    let apple_archive = options.strategy == "apple-vid";
    let prefer_mov = apple_archive
        && foundation::runtime_config::active().is_none_or(|config| config.execution.prefer_mov);
    if apple_archive {
        report_mov_policy(prefer_mov, true);
    }
    let mut live_photos = LivePhotoScan::default();
    let label = if options.strategy == "distribution-vid" {
        "GIF / HEVC hvc1 (MOV/MP4)"
    } else {
        original.label()
    };
    validate_selection(options.input)?;
    let scope = FastImgInputScope::observe(options.input, options.recursive.0)?;
    anyhow::ensure!(
        options
            .planned_scope
            .is_none_or(|expected| expected == scope.token()),
        "{label} input selection changed after preview. Review the selection and start again."
    );
    let root = scope.src_root.clone();
    let (observed, witness) = scope.into_scan();
    let mut skipped = 0;
    let mut eligible = Vec::new();
    let mut failed = 0;
    if options.dry_run.0 {
        println!("[DRY RUN ] Verify {label} originals and keep them in place.");
    }
    let inspection = inspect_originals(
        &observed,
        &root,
        original,
        None,
        apple_archive,
        &mut live_photos,
        |source, rel, result| match result {
            Ok((format, encode)) if destination.is_some() && !options.dry_run.0 => {
                eligible.push((source, format, encode));
            }
            Ok(_) => {
                skipped += 1;
                println!(
                    "[SKIP    ]   {}: {label} original retained in place",
                    rel.replace(char::is_control, "�")
                );
            }
            Err(error) => {
                failed += 1;
                let hash =
                    admission_failure_code(&error).and_then(|_| source.content_blake3().ok());
                report_admission_failure(source.path(), &rel, &error, hash.as_deref());
            }
        },
    )?;
    inspection.verify()?;
    witness.verify_unchanged()?;
    live_photos.verify_unchanged()?;
    validate_selection(options.input)?;
    let mut delivered = 0;
    if let Some(destination) = destination.filter(|_| !eligible.is_empty()) {
        let output = match destination {
            RegularLocalDestination::InPlace => root.clone(),
            RegularLocalDestination::Adjacent => {
                let path = foundation::pipeline::verification::resolve_fresh_working_copy_dir_for_delivery(options.input, false)?;
                std::fs::create_dir(&path).context("create a new directory for VID originals")?;
                path
            }
        };
        println!("[DELIVER ] VID output directory: {}", output.display());
        let writer = foundation::metadata::ScannedCopyRoot::open(&output)?;
        let directories = (output != root)
            .then(|| {
                foundation::metadata::save_delivery_ancestors(
                    &root,
                    eligible.iter().map(|(file, _, _)| file.path()),
                )
            })
            .transpose()?;
        let mut delivered_dirs = std::collections::BTreeSet::new();
        let mut pending_deletes = Vec::new();
        // Give existing MOVs their own names before considering same-stem MP4s.
        eligible
            .sort_by_key(|(_, format, encode)| (*encode, prefer_mov && *format == FormatKind::Mp4));
        for (source, format, encode) in eligible {
            foundation::batch_control::checkpoint()?;
            let rel = source.path().strip_prefix(&root)?;
            match deliver_local_original(
                source,
                rel,
                format,
                &output,
                &writer,
                options.delete_source.0.then_some(&mut pending_deletes),
                if encode {
                    LocalMovie::EncodeLossless
                } else if prefer_mov && format == FormatKind::Mp4 {
                    LocalMovie::PreferMov
                } else {
                    LocalMovie::Preserve
                },
            ) {
                Ok(true) => {
                    delivered += 1;
                    if directories.is_some() {
                        delivered_dirs.extend(rel.ancestors().skip(1).map(Path::to_owned));
                    }
                }
                Ok(false) => skipped += 1,
                Err(error) => {
                    local_failure(source.path(), rel, &error);
                    failed += 1;
                }
            }
        }
        if let Some(saved) = directories {
            foundation::metadata::apply_scoped_delivery_directory_metadata(
                &saved,
                &root,
                &output,
                &delivered_dirs,
                foundation::metadata::ScopedDeliveryDirectoryMetadata::default(),
            )
            .context("VID folder metadata could not be preserved. Source files retained")?;
        }
        for pending in pending_deletes {
            foundation::batch_control::checkpoint()?;
            if let Err(error) = pending.commit() {
                let path = pending.original.path();
                local_failure(path, path.strip_prefix(&root)?, &error);
                delivered -= 1;
                failed += 1;
            }
        }
    }
    let expected_ignored = observed
        .len()
        .checked_sub(delivered + skipped + failed)
        .context("overlapping Fast VID local verification results")?;
    let ignored = IgnoredInventory::new(&root, inspection.ignored, expected_ignored)?;
    ignored.emit_markers_from_environment()?;
    super::fast_img_result::print_processor_counts(delivered, skipped, failed, ignored.count(), 0);
    anyhow::ensure!(
        failed == 0,
        "Local {label} verification failed for {failed} file(s). Review per-file results."
    );
    Ok(())
}

fn local_failure(path: &Path, relative: &Path, error: &anyhow::Error) {
    let reason = error.to_string();
    super::log_file_failure_at_phase(
        "img",
        path,
        &reason,
        None,
        super::FileFailurePhase::LocalVerification,
    );
    println!(
        "{}",
        fast_img_file_failure_line(&relative.to_string_lossy(), &reason)
    );
}

struct LocalCleanup {
    original: FinalInputObservation,
    delivery: FinalInputObservation,
    companions: foundation::metadata::AdjacentSidecars,
    sidecars: Vec<FinalInputObservation>,
}

impl LocalCleanup {
    fn commit(&self) -> Result<()> {
        let path = self.original.path();
        anyhow::ensure!(
            foundation::metadata::find_xmp_and_aae(path)? == self.companions,
            "VID sidecar selection changed after publication, source retained"
        );
        for observed in &self.sidecars {
            observed.verify_unchanged()?;
        }
        // The shared cleanup rechecks companion ownership and removes an exclusive XMP once.
        foundation::checkpoint::safe_delete_original_observed(
            path,
            self.delivery.path(),
            1,
            &self.original,
            &self.delivery,
        )?;
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LocalMovie {
    Preserve,
    PreferMov,
    EncodeLossless,
}

fn deliver_local_original(
    source: &AdmittedImageFile,
    relative: &Path,
    format: FormatKind,
    root: &Path,
    writer: &foundation::metadata::ScannedCopyRoot,
    pending: Option<&mut Vec<LocalCleanup>>,
    operation: LocalMovie,
) -> Result<bool> {
    use foundation::metadata::find_xmp_and_aae;
    source.verify_regular_file_unchanged()?;
    let original = FinalInputObservation::capture(source.path())?;
    let companions = find_xmp_and_aae(source.path())?;
    let xmp = companions
        .xmp
        .as_deref()
        .map(FinalInputObservation::capture)
        .transpose()?;
    let mut temporary = None;
    let mut prepared = None;
    let encode = operation == LocalMovie::EncodeLossless;
    if encode {
        anyhow::ensure!(
            companions.aae.is_none(),
            "Lossless MOV cannot carry an AAE adjustment, source retained"
        );
        let stage = tempfile::tempdir()?;
        let path = stage.path().join("delivery.mov");
        let Some(observed) = foundation::image::vid_delivery::lossless_mov::prepare_local(
            &original,
            &path,
            xmp.as_ref(),
        )?
        else {
            println!("[SKIP    ] No smaller lossless HEVC MOV, source retained");
            return Ok(false);
        };
        prepared = Some(observed);
        temporary = Some(stage);
    } else if operation == LocalMovie::PreferMov
        && format == FormatKind::Mp4
        && companions.aae.is_none()
    {
        let destination = root.join(relative.with_extension("mov"));
        // Never replace a real MOV or overwrite an in-place, mislabeled MP4.
        if destination.try_exists()? {
            foundation::log_eprintln!(
                "[KEEP    ] MOV destination occupied, preserving the MP4 container"
            );
        } else {
            let stage = tempfile::tempdir()?;
            let path = stage.path().join("delivery.mov");
            if let Some(hash) = foundation::image::vid_delivery::prepare_hvc1_mov(
                source.path(),
                original.blake3(),
                &path,
                companions.xmp.as_deref(),
            )? {
                let observed = FinalInputObservation::capture(&path)?;
                anyhow::ensure!(observed.blake3() == hash, "MOV changed before publication");
                prepared = Some(observed);
                temporary = Some(stage);
            }
        }
    }
    let format = if prepared.is_some() {
        FormatKind::Mov
    } else {
        format
    };
    let extension = match format {
        FormatKind::Gif => "gif",
        FormatKind::Mov => "mov",
        FormatKind::Mp4 => "mp4",
        _ => anyhow::bail!("unrecognized VID original"),
    };
    let target = if encode
        && source.path() == root.join(relative)
        && relative
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("mov"))
    {
        relative.with_extension("lossless.mov")
    } else if relative
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case(extension))
    {
        relative.to_owned()
    } else {
        relative.with_extension(extension)
    };
    let output = root.join(&target);
    if source.path() == output {
        // An already correctly named original is the only copy in this delivery mode.
        return Ok(false);
    }
    original.verify_unchanged()?;
    let deliverable = prepared.as_ref().unwrap_or(&original);
    let published = writer.publish(&target, deliverable)?;
    let mut sidecars = Vec::new();
    let aae = companions
        .aae
        .as_deref()
        .map(FinalInputObservation::capture)
        .transpose()?;
    for observed in xmp.into_iter().chain(aae) {
        let path = observed.path();
        let extension = path.extension().context("invalid companion name")?;
        let compound = companions.xmp.as_deref() == Some(path)
            && path
                .file_stem()
                .zip(source.path().file_name())
                .is_some_and(|(a, b)| a.eq_ignore_ascii_case(b));
        let rel = if compound {
            target.with_added_extension(extension)
        } else {
            target.with_extension(extension)
        };
        if root.join(&rel) != path {
            writer.publish(&rel, &observed)?;
            if pending.is_some() {
                let copy = FinalInputObservation::capture(&root.join(&rel))?;
                anyhow::ensure!(
                    observed.blake3() == copy.blake3(),
                    "Copied sidecar differs, source retained"
                );
                sidecars.push(copy);
            }
        }
        sidecars.push(observed);
    }
    if let Some(pending) = pending {
        let delivery = FinalInputObservation::capture(&output)?;
        anyhow::ensure!(
            deliverable.blake3() == delivery.blake3(),
            "VID copy differs; source retained"
        );
        original.verify_unchanged()?;
        source.verify_regular_file_unchanged()?;
        pending.push(LocalCleanup {
            original,
            delivery,
            companions,
            sidecars,
        });
        return Ok(true);
    }
    drop(temporary);
    Ok(published)
}

/// Keep newly decodable files out of cleanup when receipts and recorded failures cover the plan.
pub(super) fn pending_receipt_scope(
    marker: &WorkingCopyMarker,
) -> Result<Option<FastImgAdmissionPlan>> {
    let Some(original) = FastVidOriginal::from_strategy(&marker.strategy) else {
        return Ok(None);
    };
    if marker.stage != FastImgStageName::CleanupComplete
        || !marker.tier2_in_progress
        || !marker.tier2_cleanup_journal
        || marker.photos_library_path.is_none()
        || marker.tier2_imported_assets.is_empty()
    {
        return Ok(None);
    }
    let Some(plan) = foundation::fast_img_store::read_admission_plan(marker)? else {
        return Ok(None);
    };
    if marker
        .tier2_imported_assets
        .len()
        .checked_add(marker.tier2_failed_sources.len())
        != Some(plan.len())
    {
        return Ok(None);
    }
    for (rel, failure) in &marker.tier2_failed_sources {
        anyhow::ensure!(
            plan.get(rel).is_some_and(|entry| {
                entry.route == FastImgAdmissionRoute::Original && entry.source_blake3 == failure.src
            }),
            "saved Fast VID preparation failure differs from its original admission; sources retained"
        );
    }
    // Loading the saved marker rejects duplicate receipt paths and UUIDs.
    for asset in &marker.tier2_imported_assets {
        anyhow::ensure!(
            !marker.tier2_failed_sources.contains_key(&asset.rel_path)
                && asset
                    .photos_uuid
                    .as_ref()
                    .is_some_and(|uuid| !uuid.is_empty())
                && plan
                    .get(&asset.rel_path)
                    .is_some_and(|entry| entry.matches_fast_vid_receipt(original, asset)),
            "saved Fast VID Photos receipt differs from its original admission; sources retained"
        );
    }
    Ok(Some(plan))
}

pub(super) fn scan_originals(
    original: FastVidOriginal,
    observed: &[AdmittedImageFile],
    root: &Path,
    saved_scope: Option<&FastImgAdmissionPlan>,
) -> Result<FastImgSourceInventory> {
    scan_for_contract(original, observed, root, saved_scope, true)
}

pub(super) fn scan_for_contract(
    original: FastVidOriginal,
    observed: &[AdmittedImageFile],
    root: &Path,
    saved_scope: Option<&FastImgAdmissionPlan>,
    lossless: bool,
) -> Result<FastImgSourceInventory> {
    let label = original.label();
    let mut verified = Vec::new();
    let mut failures = ProbeFailures::new(0);
    let mut live_photos = LivePhotoScan::default();
    let inspection = inspect_originals(
        observed,
        root,
        original,
        saved_scope,
        lossless,
        &mut live_photos,
        |source, rel, result| match result {
            Ok((format, _)) => verified.push((source, format, rel)),
            Err(error) => record_failure(&mut failures, source, &rel, &error),
        },
    )?;
    let paths: Vec<_> = verified
        .iter()
        .map(|(source, _, _)| source.path().to_owned())
        .collect();
    let sidecars = XmpSidecarIndex::capture_xmp_and_aae(&paths)?;
    let mut originals = Vec::with_capacity(verified.len());
    for (source, format, rel) in verified {
        foundation::batch_control::checkpoint()?;
        let path = source.path();
        let admission = (|| -> Result<String> {
            anyhow::ensure!(
                sidecars.find_aae(path)?.is_none(),
                "{label} has an AAE edit companion without a Photos adjustment receipt; source and companion retained"
            );
            if let Some(xmp) = sidecars.find(path)? {
                foundation::metadata::validate_xmp_sidecar(&xmp)?;
            }
            Ok(source.content_blake3()?)
        })();
        match admission {
            Ok(blake3) => originals.push(ModernLossyStaticCandidate {
                path: path.to_owned(),
                rel_path: rel,
                format,
                blake3,
            }),
            Err(error) => record_failure(&mut failures, source, &rel, &error),
        }
    }
    sidecars.verify_unchanged()?;
    live_photos.verify_unchanged()?;
    inspection.verify()?;
    let expected_ignored = observed
        .len()
        .checked_sub(originals.len() + failures.total)
        .context("overlapping Fast VID source classifications")?;
    println!(
        "[FASTVID ] selected {} verified {label} original(s) for Apple Photos",
        originals.len()
    );
    Ok(FastImgSourceInventory {
        ignored: IgnoredInventory::new(root, inspection.ignored, expected_ignored)?,
        modern_lossy_candidates: originals,
        modern_probe_failures: failures,
        source_files: Vec::new(),
        source_hashes: BTreeMap::new(),
        scan_failures: BTreeMap::new(),
        planned_encode_count: 0,
    })
}

fn record_failure(
    failures: &mut ProbeFailures,
    source: &AdmittedImageFile,
    rel: &str,
    error: &anyhow::Error,
) {
    failures.total += 1;
    match source.content_blake3() {
        Ok(hash) => {
            failures.hashes.insert(rel.to_owned(), hash);
        }
        Err(error) => {
            tracing::warn!(target: "fast_vid", source_rel = rel, %error, "Fast VID failure hash unavailable");
        }
    }
    report_admission_failure(
        source.path(),
        rel,
        error,
        failures.hashes.get(rel).map(String::as_str),
    );
}

pub(super) fn gif_failure_code(reason: &str) -> Option<&'static str> {
    match reason {
        "End-Code Not Found" => Some("gif_missing_end_code"),
        "additional non-padding data follows the GIF trailer" => Some("gif_trailing_data"),
        "GIF palette index out of bounds" => Some("gif_palette_index"),
        "unknown block type encountered" => Some("gif_unknown_block"),
        "Unexpected End of File" => Some("gif_incomplete"),
        _ => None,
    }
}

fn admission_failure_code(error: &anyhow::Error) -> Option<&'static str> {
    use foundation::ffprobe::FFprobeError;
    match error.downcast_ref::<FFprobeError>() {
        Some(FFprobeError::AudioDecode(_)) => Some("movie_audio_decode"),
        Some(FFprobeError::VideoDecode(_)) => Some("movie_video_decode"),
        _ => gif_failure_code(&error.to_string()),
    }
}

fn report_admission_failure(path: &Path, rel: &str, error: &anyhow::Error, hash: Option<&str>) {
    let reason = error.to_string();
    super::log_file_failure_with_source_hash(
        "img",
        path,
        &reason,
        admission_failure_code(error),
        super::FileFailurePhase::Admission,
        hash,
    );
    println!("{}", fast_img_file_failure_line(rel, &reason));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cli, scan_fast_img_sources_with_policy};
    use clap::Parser;
    use std::fs;

    const HEADER: &[u8] = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff";
    const FRAME: &[u8] = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x44\x01\x00";
    const FRAME_2: &[u8] = b",\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02\x4c\x01\x00";

    #[test]
    fn gif_admission_failures_keep_distinct_causes_without_accepting_corrupt_streams() -> Result<()>
    {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("misnamed.mp4");
        let missing_end = [&FRAME[..11], &[1, 4, 0]].concat();
        let bad_index = [&FRAME[..12], &[0x54, 1, 0]].concat();
        for (frame, trailer, code) in [
            (
                missing_end.as_slice(),
                b";".as_slice(),
                "gif_missing_end_code",
            ),
            (FRAME, b";payload", "gif_trailing_data"),
            (FRAME, b"?;", "gif_unknown_block"),
            (FRAME, b"", "gif_incomplete"),
            (bad_index.as_slice(), b";", "gif_palette_index"),
        ] {
            fs::write(&path, [HEADER, FRAME, frame, trailer].concat())?;
            let err = foundation::media_meta_utils::gif_motion(&path)
                .err()
                .context("corrupt GIF passed the motion check")?;
            assert_eq!(gif_failure_code(&err.to_string()), Some(code), "{err}");
        }
        Ok(())
    }

    #[test]
    fn local_original_custody_uses_verified_content_and_explicit_deletion() -> Result<()> {
        use foundation::metadata::ScannedCopyRoot;

        let temp = tempfile::tempdir()?;
        let source_root = temp.path().join("input");
        let output_root = temp.path().join("output");
        fs::create_dir(&source_root)?;
        fs::create_dir(&output_root)?;
        let relative = Path::new("animated.mp4");
        let input = source_root.join(relative);
        let xmp = source_root.join("animated.MP4.XMP");
        fs::write(&xmp, b"synthetic companion")?;
        let bytes = [HEADER, FRAME, FRAME_2, b";"].concat();
        fs::write(&input, &bytes)?;
        let admitted = AdmittedImageFile::from_metadata(&input, &fs::metadata(&input)?)?;
        let writer = ScannedCopyRoot::open(&output_root)?;
        let mut pending = Vec::new();
        let mut deliver = |delete: bool| {
            deliver_local_original(
                &admitted,
                relative,
                FormatKind::Gif,
                &output_root,
                &writer,
                delete.then_some(&mut pending),
                LocalMovie::Preserve,
            )
        };
        let output = output_root.join("animated.gif");
        fs::write(&output, b"occupied")?;
        assert!(deliver(true).is_err());
        assert_eq!(fs::read(&input)?, bytes);
        assert_eq!(fs::read(&output)?, b"occupied");
        fs::remove_file(&output)?;
        assert!(deliver(false)?);
        assert_eq!(fs::read(&input)?, fs::read(&output)?);
        assert!(deliver(true)?);
        assert!(input.try_exists()?);
        assert_eq!(pending.len(), 1);
        pending[0].commit()?;
        assert!(!input.try_exists()?);
        assert!(!xmp.try_exists()?);
        assert_eq!(
            fs::read(output_root.join("animated.gif.XMP"))?,
            b"synthetic companion"
        );
        let retained = AdmittedImageFile::from_metadata(&output, &fs::metadata(&output)?)?;
        assert!(!deliver_local_original(
            &retained,
            Path::new("animated.gif"),
            FormatKind::Gif,
            &output_root,
            &writer,
            Some(&mut pending),
            LocalMovie::Preserve
        )?);
        assert_eq!(fs::read(output)?, bytes);
        Ok(())
    }

    #[test]
    fn valid_gifs_alone_enter_original_delivery_without_any_encoder_probe() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = fs::canonicalize(dir.path())?;
        let single = [HEADER, FRAME, b";"].concat();
        let animated = [HEADER, FRAME, FRAME_2, b";"].concat();
        let repeated = [HEADER, FRAME, FRAME, b";"].concat();
        let inputs = [
            ("no-extension", single.as_slice()),
            ("animated.mp4", animated.as_slice()),
            ("original.GIF", single.as_slice()),
            ("repeated.gif", repeated.as_slice()),
            ("movie.MOV", animated.as_slice()),
            ("still.jpeg", animated.as_slice()),
            ("web.webp", animated.as_slice()),
            ("unknown.anything", animated.as_slice()),
            ("disguised-x.xmp", animated.as_slice()),
            ("disguised-a.aae", animated.as_slice()),
            ("broken.gif", HEADER),
            ("pretend.gif", b"not an image".as_slice()),
            ("with-xmp.gif", animated.as_slice()),
            ("with-xmp.xmp", b"<xmp/>".as_slice()),
            ("with-aae.gif", animated.as_slice()),
            ("with-aae.AAE", b"<plist/>".as_slice()),
        ];
        let mut observed = Vec::new();
        for (name, contents) in inputs {
            let path = root.join(name);
            fs::write(&path, contents)?;
            observed.push(AdmittedImageFile::from_metadata(
                &path,
                &fs::symlink_metadata(&path)?,
            )?);
        }
        let inventory = scan_fast_img_sources_with_policy(&observed, &root, "gif", false, |_| {
            anyhow::bail!("unexpected Fast IMG format probe")
        })?;
        assert_eq!(
            (inventory.source_files.len(), inventory.planned_encode_count),
            (0, 0)
        );
        assert_eq!(inventory.ignored.count(), 6);
        assert_eq!(inventory.modern_probe_failures.total, 2);
        assert_eq!(inventory.modern_probe_failures.hashes.len(), 2);
        let plan = inventory.admission_plan(&root)?;
        assert_eq!(plan.len(), 8);
        assert!(matches!(
            &plan["with-xmp.gif"].xmp,
            Some(foundation::fast_img_store::FastImgAdmissionSidecar::Present { blake3, .. })
                if blake3 == &foundation::common_utils::blake3_hex(b"<xmp/>")
        ));
        for (name, contents) in inputs
            .iter()
            .take(10)
            .filter(|(_, contents)| *contents == animated.as_slice())
        {
            let admitted = &plan[*name];
            assert_eq!(
                admitted.route,
                foundation::fast_img_store::FastImgAdmissionRoute::Original
            );
            assert_eq!(
                admitted.source_blake3,
                foundation::common_utils::blake3_hex(contents)
            );
        }
        assert_eq!(fs::read_dir(&root)?.count(), inputs.len());
        Ok(())
    }

    #[test]
    fn vid_preflight_tolerates_only_confirmed_finder_metadata_rewrites() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path().canonicalize()?;
        let finder = root.join(".DS_Store");
        let hidden = root.join(".hidden.gif");
        let disguised = root.join("nested/.DS_Store");
        let gif = [HEADER, FRAME, FRAME_2, b";"].concat();
        fs::create_dir(root.join("nested"))?;
        fs::write(&finder, b"\0\0\0\x01Bud1")?;
        fs::write(&hidden, &gif)?;
        fs::write(&disguised, &gif)?;

        let (observed, witness) = FastImgInputScope::observe(&root, true)?.into_scan();
        let mut admitted = Vec::new();
        let inspection = inspect_originals(
            &observed,
            &root,
            FastVidOriginal::AppleVid,
            None,
            true,
            &mut LivePhotoScan::default(),
            |source, _, result| {
                assert!(matches!(result, Ok((FormatKind::Gif, false))));
                admitted.push(source.path());
            },
        )?;
        assert_eq!(admitted, [hidden.as_path(), disguised.as_path()]);
        assert_eq!(inspection.ignored.len(), 1);
        assert_eq!(inspection.ignored[0].0, finder);

        fs::write(&finder, b"\0\0\0\x01Bud1updated")?;
        inspection.verify()?;
        witness.verify_unchanged()?;
        fs::write(&finder, &gif)?;
        assert!(inspection.verify().is_err());
        fs::write(&finder, b"\0\0\0\x01Bud1")?;
        fs::write(&disguised, b"\0\0\0\x01Bud1")?;
        assert!(inspection.verify().is_err());
        fs::write(root.join("added.gif"), gif)?;
        assert!(witness.verify_unchanged().is_err());
        Ok(())
    }

    #[test]
    fn apple_vid_ignores_static_images_and_recognizes_mislabeled_gif() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let animated = dir.path().join("animated.png");
        let still = dir.path().join("still.gif");
        let repeated = dir.path().join("repeated.gif");
        let png = dir.path().join("static.png");
        fs::write(&animated, [HEADER, FRAME, FRAME_2, b";"].concat())?;
        fs::write(&still, [HEADER, FRAME, b";"].concat())?;
        fs::write(&repeated, [HEADER, FRAME, FRAME, b";"].concat())?;
        image::RgbaImage::new(1, 1).save(&png)?;
        for excluded in [&still, &repeated, &png] {
            assert!(matches!(
                probe_original(FastVidOriginal::AppleVid, excluded, true)?,
                OriginalProbe::StaticGif | OriginalProbe::Outside
            ));
        }
        assert!(matches!(
            probe_original(FastVidOriginal::AppleVid, &animated, true)?,
            OriginalProbe::Eligible(_)
        ));
        Ok(())
    }

    #[test]
    fn distribution_vid_excludes_archive_only_movies_before_probing() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = fs::canonicalize(dir.path())?;
        // A truncated Matroska header would fail the archive's FFV1 probe.
        // Distribution only checks GIF and hvc1 originals, even in a mixed folder.
        let movie = root.join("incomplete.mkv");
        let header = b"\x1a\x45\xdf\xa3\x00\x00\x00\x00\x00\x00\x00\x00";
        fs::write(&movie, header)?;
        fs::write(
            root.join("animated.gif"),
            [HEADER, FRAME, FRAME_2, b";"].concat(),
        )?;
        let cli = Cli::try_parse_from([
            "img",
            "fast-img",
            root.to_str().context("synthetic directory must be UTF-8")?,
            "--strategy",
            "distribution-vid",
            "--dry-run",
        ])?;
        let options = FastImgRunOptions::for_command(&cli.command).context("expected Fast VID")?;
        crate::run_fast_img_with_format_resolver(options, |_| {
            anyhow::bail!("unexpected IMG format probe")
        })?;
        assert_eq!(fs::read(&movie)?, header);
        assert_eq!(fs::read_dir(&root)?.count(), 2);
        Ok(())
    }

    #[test]
    fn gif_worker_accepts_local_and_photos_but_rejects_encoder_settings() -> Result<()> {
        let args = ["img", "fast-img", "sample", "--strategy", "gif"];
        let cli = Cli::try_parse_from(args)?;
        crate::validate_command_strategy(&cli.command)?;
        for flags in [
            &["--output", "working"][..],
            &["--retry"],
            &["--retry-failed"],
            &["--delete-source"],
        ] {
            let local = Cli::try_parse_from(args.into_iter().chain(flags.iter().copied()))?;
            assert!(crate::validate_command_strategy(&local.command).is_err());
        }
        let cli = Cli::try_parse_from(args.into_iter().chain(["--shortest-path"]))?;
        crate::validate_command_strategy(&cli.command)?;
        let config = foundation::runtime_config::RuntimeConfig::default();
        let contract = crate::fast_img_processing_contract(&config, "gif", false, false)?;
        assert!(!contract.keep_xmp_pairs);
        assert!(
            serde_json::to_value(&contract)?
                .get("keep_xmp_pairs")
                .is_none()
        );
        let mut disabled = config;
        disabled.execution.merge_xmp = false;
        let changed = crate::fast_img_processing_contract(&disabled, "gif", false, false)?;
        assert!(changed.keep_xmp_pairs);
        assert!(!contract.matches_current_settings(&changed));
        assert!(matches!(
            contract.encoding,
            crate::FastImgEncodingParameters::Gif
        ));
        assert!(contract.validate("jxl").is_err());
        for settings in [["--jpeg-effort", "6"], ["--avif-speed", "4"]] {
            let cli =
                Cli::try_parse_from(args.into_iter().chain(["--shortest-path"]).chain(settings))?;
            assert!(cli.policy.validate_fast_strategy("gif").is_err());
        }
        Ok(())
    }

    #[test]
    fn single_gif_never_admits_its_sibling_or_a_selected_link() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = fs::canonicalize(dir.path())?;
        let gif = [HEADER, FRAME, FRAME_2, b";"].concat();
        let selected = root.join("selected");
        fs::write(&selected, &gif)?;
        fs::write(root.join("sibling.gif"), &gif)?;
        let scope = foundation::batch::fast_img_scope::FastImgInputScope::observe(&selected, true)?;
        assert!(!scope.selected_is_directory);
        let (observed, witness) = scope.into_scan();
        let inventory = scan_originals(FastVidOriginal::AnimatedGif, &observed, &root, None)?;
        let plan = inventory.admission_plan(&root)?;
        assert_eq!(plan.keys().collect::<Vec<_>>(), ["selected"]);
        witness.verify_unchanged()?;
        #[cfg(unix)]
        {
            let link = root.join("shortcut.gif");
            std::os::unix::fs::symlink(&selected, &link)?;
            assert!(validate_selection(&link).is_err());
            assert_eq!(fs::read(&selected)?, gif);
        }
        Ok(())
    }
}
