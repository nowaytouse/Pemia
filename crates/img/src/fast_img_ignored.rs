use anyhow::{Context, Result, bail, ensure};
use foundation::batch::AdmittedImageFile;
use foundation::image::modern_lossy_static::ModernRetention;
use foundation::pipeline::verification::{
    WorkingCopyMarker, marker_for_selection, matching_working_copy_markers,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};

const MARKER_PREFIX: &str = "MFB_FAST_IMG_IGNORED=";
const MAX_MARKER_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IgnoredReason {
    PreviousFailure,
    LivePhotoPairMember,
    AnimatedImageContainer,
    StaticGif,
    XmpCompanion,
    XmpMergeDisabled,
    OutsideCurrentPolicyScope,
    OutsideSavedVidTask,
    OutsideSavedGifTask,
    OutsideSavedMovTask,
    ModernTierNotAdmitted,
    Modern(ModernRetention),
}

impl IgnoredReason {
    const fn reason_code(self) -> &'static str {
        match self {
            Self::PreviousFailure => "previous_failure",
            Self::LivePhotoPairMember => "live_photo_pair_member",
            Self::AnimatedImageContainer => "animated_image_container",
            Self::OutsideCurrentPolicyScope => "outside_current_policy_scope",
            Self::OutsideSavedVidTask => "outside_saved_vid_task",
            Self::StaticGif => "static_gif",
            Self::XmpCompanion => "xmp_companion",
            Self::XmpMergeDisabled => "xmp_merge_disabled",
            Self::OutsideSavedGifTask => "outside_saved_gif_task",
            Self::OutsideSavedMovTask => "outside_saved_mov_task",
            Self::ModernTierNotAdmitted => "modern_tier_not_admitted_for_original_delivery",
            Self::Modern(ModernRetention::StaticNotConfirmed) => "static_image_unconfirmed",
            Self::Modern(ModernRetention::CompressionUnproven) => "compression_unproven",
            Self::Modern(ModernRetention::LosslessOutsidePolicy) => "lossless_outside_policy",
            Self::Modern(ModernRetention::ProtectedContainer) => "preserve_original_container",
        }
    }

    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            Self::PreviousFailure => {
                "Excluded by request: identical source failed in the selected task"
            }
            Self::LivePhotoPairMember => {
                "Live Photo pair member is not eligible for standalone processing"
            }
            Self::AnimatedImageContainer => {
                "Animated image container is outside the static-only fast-img policy"
            }
            Self::OutsideCurrentPolicyScope => {
                "Source format is outside the selected processing strategy"
            }
            Self::StaticGif => "GIF has no displayed motion; use IMG",
            Self::XmpMergeDisabled => "XMP merging is off. Source and sidecar retained together.",
            Self::XmpCompanion => {
                "XMP is not a separate media item. Matching metadata is checked with the source."
            }
            Self::OutsideSavedMovTask => {
                "File retained for a new task; outside the saved HEVC hvc1 (MOV/MP4) Photos delivery"
            }
            Self::OutsideSavedVidTask => {
                "Outside the saved VID Photos task. This resume did not inspect the file."
            }
            Self::OutsideSavedGifTask => {
                "File retained for a new task; outside the saved GIF Photos delivery"
            }
            Self::Modern(ModernRetention::StaticNotConfirmed) => {
                "A standalone still image could not be confirmed; original retained"
            }
            Self::Modern(ModernRetention::CompressionUnproven) => {
                "Compression could not be proven from the coded image; original retained"
            }
            Self::Modern(ModernRetention::LosslessOutsidePolicy) => {
                "Confirmed lossless original retained by the selected policy"
            }
            Self::Modern(ModernRetention::ProtectedContainer) => {
                "Original container retained to preserve its embedded content"
            }
            Self::ModernTierNotAdmitted => {
                "Modern-format source was not admitted for original-byte delivery by the current fast-img policy"
            }
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct IgnoredItem {
    source_path: String,
    absolute_path: String,
    reason: IgnoredReason,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IgnoredInventory {
    items: Vec<IgnoredItem>,
}

#[derive(Serialize)]
struct IgnoredMarker<'a> {
    schema_version: u8,
    pipeline: &'static str,
    run_id: &'a str,
    invocation_id: &'a str,
    source_path: &'a str,
    absolute_path: &'a str,
    reason_code: &'static str,
    message: &'static str,
    ordinal: usize,
    total: usize,
}

/// Only exclusions from the selected source and strategy are eligible. A stale
/// preview must not silently switch to the newest task or retry all its failures.
pub(super) fn failure_exclusions(
    src_root: &Path,
    strategy: &str,
    fresh: bool,
    existing: Option<&WorkingCopyMarker>,
) -> Result<BTreeMap<String, String>> {
    let Some(selection) = std::env::var_os("PEMIA_SKIP_FAILED_SELECTION").filter(|s| !s.is_empty())
    else {
        return Ok(existing.map_or_else(BTreeMap::new, |m| m.excluded_failures.clone()));
    };
    ensure!(
        fresh && existing.is_none(),
        "Previous failures can only be excluded on a fresh start"
    );
    let markers = matching_working_copy_markers(src_root, strategy)?;
    let previous = marker_for_selection(
        &markers,
        selection
            .to_str()
            .context("Invalid failed task selection")?,
    )?;
    Ok(previous.failure_exclusions()?)
}

/// Keep the pair out of every delivery and cleanup route when merging is disabled.
pub(super) fn retain_xmp_pairs(
    candidates: &mut Vec<AdmittedImageFile>,
) -> Result<Vec<(PathBuf, IgnoredReason)>> {
    let paths: Vec<_> = candidates
        .iter()
        .map(|file| file.path().to_owned())
        .collect();
    let index = foundation::metadata::XmpSidecarIndex::capture(&paths)?;
    let mut excluded = Vec::new();
    let mut retained = Vec::with_capacity(candidates.len());
    for file in std::mem::take(candidates) {
        foundation::batch_control::checkpoint()?;
        match index.find(file.path()) {
            Ok(None) => retained.push(file),
            Ok(Some(_)) => excluded.push((file.path().to_owned(), IgnoredReason::XmpMergeDisabled)),
            Err(err) if err.kind() == io::ErrorKind::InvalidData => {
                excluded.push((file.path().to_owned(), IgnoredReason::XmpMergeDisabled));
            }
            Err(err) => return Err(err.into()),
        }
    }
    *candidates = retained;
    Ok(excluded)
}

/// Filter before routing. Excluded files must never reach a Photos manifest,
/// an encoder, or a cleanup plan. Only rehash files at matching relative paths.
pub(super) fn exclude_unchanged(
    root: &Path,
    candidates: &mut Vec<AdmittedImageFile>,
    exclusions: &mut BTreeMap<String, String>,
) -> Result<Vec<(PathBuf, IgnoredReason)>> {
    if exclusions.is_empty() {
        return Ok(Vec::new());
    }
    let mut ignored = Vec::new();
    let mut matched = BTreeMap::new();
    let mut retained = Vec::with_capacity(candidates.len());
    for file in std::mem::take(candidates) {
        if let Some(relative) = file.path().strip_prefix(root)?.to_str()
            && let Some(digest) = exclusions.get(relative)
        {
            foundation::batch_control::checkpoint()?;
            if file.content_blake3()? == *digest {
                ignored.push((file.path().to_owned(), IgnoredReason::PreviousFailure));
                matched.insert(relative.to_owned(), digest.clone());
                continue;
            }
        }
        retained.push(file);
    }
    *candidates = retained;
    println!(
        "[RESTART ] previous failures matched by path and BLAKE3: {} of {}. Excluded sources retained, counted as ignored.",
        matched.len(),
        exclusions.len()
    );
    *exclusions = matched;
    Ok(ignored)
}

impl IgnoredInventory {
    pub(super) fn append_exclusions(
        &mut self,
        root: &Path,
        entries: Vec<(PathBuf, IgnoredReason)>,
    ) -> Result<()> {
        let count = entries.len();
        self.items.extend(Self::new(root, entries, count)?.items);
        Ok(())
    }

    pub fn new(
        src_root: &Path,
        candidates: Vec<(PathBuf, IgnoredReason)>,
        expected_count: usize,
    ) -> Result<Self> {
        ensure!(
            src_root.is_absolute(),
            "fast-img source root is not absolute"
        );
        ensure!(
            candidates.len() == expected_count,
            "fast-img ignored inventory count mismatch: classified={} expected={expected_count}",
            candidates.len()
        );

        let mut seen = BTreeSet::new();
        let mut items = Vec::with_capacity(candidates.len());
        for (path, reason) in candidates {
            ensure!(
                path.is_absolute(),
                "fast-img ignored path is not absolute: {}",
                path.display()
            );
            let relative = path.strip_prefix(src_root).with_context(|| {
                format!(
                    "fast-img ignored path escaped source root: source={} root={}",
                    path.display(),
                    src_root.display()
                )
            })?;
            ensure!(
                !relative.as_os_str().is_empty()
                    && relative
                        .components()
                        .all(|component| matches!(component, Component::Normal(_))),
                "fast-img ignored path is not a normalized source-relative path: {}",
                path.display()
            );
            let source_path = relative.to_str().with_context(|| {
                format!(
                    "fast-img ignored relative path is not UTF-8: {}",
                    path.display()
                )
            })?;
            let absolute_path = path.to_str().with_context(|| {
                format!(
                    "fast-img ignored absolute path is not UTF-8: {}",
                    path.display()
                )
            })?;
            ensure!(
                !source_path.contains('\0') && !absolute_path.contains('\0'),
                "fast-img ignored path contains a NUL byte"
            );
            ensure!(
                seen.insert(source_path.to_owned()),
                "fast-img ignored inventory contains duplicate source path: {source_path}"
            );
            // Label only after content routing, as a media file can itself be named .xmp.
            let reason = if reason == IgnoredReason::OutsideCurrentPolicyScope
                && path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("xmp"))
            {
                IgnoredReason::XmpCompanion
            } else {
                reason
            };
            items.push(IgnoredItem {
                source_path: source_path.to_owned(),
                absolute_path: absolute_path.to_owned(),
                reason,
            });
        }
        Ok(Self { items })
    }

    #[must_use]
    pub const fn count(&self) -> usize {
        self.items.len()
    }

    pub fn emit_markers_from_environment(&self) -> Result<()> {
        let run_id = environment_identity("MFB_RUN_ID")?;
        let invocation_id = environment_identity("MFB_INVOCATION_ID")?;
        let mut stdout = io::stdout().lock();
        if let Some((run_id, invocation_id)) = resolve_identity(run_id, invocation_id)? {
            let lines = self.marker_lines(&run_id, &invocation_id)?;
            write_lines(
                &mut stdout,
                &lines,
                "write MFB_FAST_IMG_IGNORED marker to stdout",
            )
        } else {
            let lines = self.cli_lines();
            write_lines(
                &mut stdout,
                &lines,
                "write fast-img ignored classification to stdout",
            )
        }
    }

    fn marker_lines(&self, run_id: &str, invocation_id: &str) -> Result<Vec<Vec<u8>>> {
        validate_identity("MFB_RUN_ID", run_id)?;
        validate_identity("MFB_INVOCATION_ID", invocation_id)?;

        self.items
            .iter()
            .enumerate()
            .map(|(index, item)| {
                let marker = IgnoredMarker {
                    schema_version: 1,
                    pipeline: "img",
                    run_id,
                    invocation_id,
                    source_path: &item.source_path,
                    absolute_path: &item.absolute_path,
                    reason_code: item.reason.reason_code(),
                    message: item.reason.message(),
                    ordinal: index + 1,
                    total: self.items.len(),
                };
                let json =
                    serde_json::to_vec(&marker).context("serialize MFB_FAST_IMG_IGNORED marker")?;
                let line_len = MARKER_PREFIX
                    .len()
                    .checked_add(json.len())
                    .and_then(|length| length.checked_add(1))
                    .context("MFB_FAST_IMG_IGNORED marker length overflow")?;
                ensure!(
                    line_len <= MAX_MARKER_BYTES,
                    "MFB_FAST_IMG_IGNORED marker exceeds 64 KiB including prefix and newline"
                );
                let mut line = Vec::with_capacity(line_len - 1);
                line.extend_from_slice(MARKER_PREFIX.as_bytes());
                line.extend_from_slice(&json);
                Ok(line)
            })
            .collect()
    }

    fn cli_lines(&self) -> Vec<Vec<u8>> {
        self.items
            .iter()
            .map(|item| {
                format!(
                    "[IGNORED] {:?}: {}",
                    item.source_path,
                    item.reason.message()
                )
                .into_bytes()
            })
            .collect()
    }
}

fn environment_identity(name: &str) -> Result<Option<String>> {
    std::env::var_os(name)
        .map(|value| {
            value
                .into_string()
                .map_err(|_| anyhow::anyhow!("{name} is set but is not valid UTF-8"))
        })
        .transpose()
}

fn resolve_identity(
    run_id: Option<String>,
    invocation_id: Option<String>,
) -> Result<Option<(String, String)>> {
    match (run_id, invocation_id) {
        (None, None) => Ok(None),
        (Some(run_id), Some(invocation_id)) => {
            validate_identity("MFB_RUN_ID", &run_id)?;
            validate_identity("MFB_INVOCATION_ID", &invocation_id)?;
            Ok(Some((run_id, invocation_id)))
        }
        (Some(_), None) => bail!(
            "MFB_RUN_ID is set without MFB_INVOCATION_ID; refusing unbound fast-img ignored markers"
        ),
        (None, Some(_)) => bail!(
            "MFB_INVOCATION_ID is set without MFB_RUN_ID; refusing unbound fast-img ignored markers"
        ),
    }
}

fn write_lines(writer: &mut impl Write, lines: &[Vec<u8>], context: &'static str) -> Result<()> {
    for line in lines {
        writer
            .write_all(line)
            .and_then(|()| writer.write_all(b"\n"))
            .context(context)?;
    }
    Ok(())
}

fn validate_identity(name: &str, value: &str) -> Result<()> {
    ensure!(
        !value.is_empty()
            && value.len() <= 256
            && value.bytes().all(|byte| (33..=126).contains(&byte)),
        "{name} must contain 1..=256 visible ASCII bytes"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        IgnoredInventory, IgnoredReason, MARKER_PREFIX, MAX_MARKER_BYTES, resolve_identity,
        write_lines,
    };
    use std::io::{self, Write};
    use std::path::{Path, PathBuf};

    fn inventory(entries: &[(&str, IgnoredReason)]) -> anyhow::Result<IgnoredInventory> {
        let root = Path::new("/tmp/fast-img-source");
        IgnoredInventory::new(
            root,
            entries
                .iter()
                .map(|(relative, reason)| (root.join(relative), *reason))
                .collect(),
            entries.len(),
        )
    }

    #[test]
    fn restart_excludes_only_unchanged_failed_sources_and_survives_resume() -> anyhow::Result<()> {
        use super::{AdmittedImageFile, WorkingCopyMarker, exclude_unchanged};
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let mut marker = WorkingCopyMarker::new(root.to_owned(), root.join("output"), 1);
        let mut files = Vec::new();
        for (name, text) in [
            ("bad.gif", "failed"),
            ("fixed.png", "changed"),
            ("other.png", "failed"),
        ] {
            let path = root.join(name);
            std::fs::write(&path, text)?;
            files.push(AdmittedImageFile::from_metadata(&path, &path.metadata()?)?);
        }
        for name in ["bad.gif", "fixed.png", "missing.png"] {
            marker.excluded_failures.insert(
                name.to_owned(),
                foundation::common_utils::blake3_hex(b"failed"),
            );
        }
        let mut first = files.clone();
        let excluded = exclude_unchanged(root, &mut first, &mut marker.excluded_failures)?;
        assert_eq!(
            excluded,
            vec![(root.join("bad.gif"), IgnoredReason::PreviousFailure)]
        );
        assert_eq!(first.len(), 2);
        assert_eq!(marker.excluded_failures.len(), 1);
        assert_eq!(marker.failed_source_count(), 0);
        let mut restored: WorkingCopyMarker =
            serde_json::from_slice(&serde_json::to_vec(&marker)?)?;
        assert_eq!(
            exclude_unchanged(root, &mut files, &mut restored.excluded_failures)?,
            excluded
        );
        assert_eq!(std::fs::read(root.join("bad.gif"))?, b"failed");
        Ok(())
    }

    #[test]
    fn disabled_merge_keeps_stem_full_name_and_ambiguous_pairs() -> anyhow::Result<()> {
        use super::AdmittedImageFile;
        let dir = tempfile::tempdir()?;
        for file in ["a.XMP", "b.png.xmp", "c.xmp", "c.gif.xmp"] {
            std::fs::write(dir.path().join(file), b"sidecar")?;
        }
        let mut files = vec![];
        for name in ["a.mov", "b.png", "c.gif", "d.jpeg"] {
            let path = dir.path().join(name);
            std::fs::write(&path, b"source")?;
            files.push(AdmittedImageFile::from_metadata(&path, &path.metadata()?)?);
        }
        let kept = super::retain_xmp_pairs(&mut files)?;
        assert_eq!(kept.len(), 3);
        assert!(
            kept.iter()
                .all(|(path, reason)| path.exists() && *reason == IgnoredReason::XmpMergeDisabled)
        );
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].path(), dir.path().join("d.jpeg"));
        Ok(())
    }

    #[test]
    fn xmp_label_does_not_override_a_specific_disposition() -> anyhow::Result<()> {
        let values = inventory(&[
            ("image.XMP", IgnoredReason::OutsideCurrentPolicyScope),
            ("still.xmp", IgnoredReason::StaticGif),
        ])?;
        assert_eq!(values.items[0].reason, IgnoredReason::XmpCompanion);
        assert_eq!(values.items[1].reason, IgnoredReason::StaticGif);
        Ok(())
    }

    #[test]
    fn records_all_explicit_ignored_categories_and_emits_ordered_markers() -> anyhow::Result<()> {
        let values = inventory(&[
            ("live.heic", IgnoredReason::LivePhotoPairMember),
            ("animated.avif", IgnoredReason::AnimatedImageContainer),
            ("outside.mp4", IgnoredReason::OutsideCurrentPolicyScope),
            ("modern.jxl", IgnoredReason::ModernTierNotAdmitted),
            (
                "unknown.jxl",
                IgnoredReason::Modern(super::ModernRetention::CompressionUnproven),
            ),
            ("deferred.mp4", IgnoredReason::OutsideSavedVidTask),
        ])?;
        assert_eq!(values.count(), 6);

        let lines = values.marker_lines("run-1", "invocation-1")?;
        assert!(
            lines
                .iter()
                .all(|line| MARKER_PREFIX.len() + line.len() < MAX_MARKER_BYTES)
        );
        let decoded = lines
            .iter()
            .map(|line| serde_json::from_slice::<serde_json::Value>(&line[MARKER_PREFIX.len()..]))
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(decoded.len(), 6);
        assert_eq!(decoded[0]["reason_code"], "live_photo_pair_member");
        assert_eq!(decoded[1]["reason_code"], "animated_image_container");
        assert_eq!(decoded[2]["reason_code"], "outside_current_policy_scope");
        assert_eq!(
            decoded[3]["reason_code"],
            "modern_tier_not_admitted_for_original_delivery"
        );
        assert_eq!(decoded[4]["reason_code"], "compression_unproven");
        assert_eq!(decoded[5]["reason_code"], "outside_saved_vid_task");
        for (index, marker) in decoded.iter().enumerate() {
            assert_eq!(marker["ordinal"], index + 1);
            assert_eq!(marker["total"], 6);
            assert_eq!(marker["pipeline"], "img");
            assert_eq!(marker["schema_version"], 1);
        }
        Ok(())
    }

    #[test]
    fn scan_classifies_synthetic_text_as_outside_policy_without_media_processing()
    -> anyhow::Result<()> {
        let directory = tempfile::tempdir()?;
        let source = directory.path().join("notes.txt");
        std::fs::write(&source, b"synthetic text header only\n")?;

        let scan = super::super::scan_fast_img_sources(&[source], directory.path(), "jxl")?;

        assert_eq!(scan.ignored.count(), 1);
        assert_eq!(scan.ignored.items[0].source_path, "notes.txt");
        assert_eq!(
            scan.ignored.items[0].reason,
            IgnoredReason::OutsideCurrentPolicyScope
        );
        assert_eq!(scan.source_files.len(), 0);
        assert_eq!(scan.ignored.count(), 1);
        Ok(())
    }

    #[test]
    fn rejects_count_mismatch_duplicate_and_escaped_paths() {
        let root = Path::new("/tmp/fast-img-source");
        let reason = IgnoredReason::OutsideCurrentPolicyScope;
        assert!(IgnoredInventory::new(root, vec![(root.join("one.mp4"), reason)], 2).is_err());
        assert!(
            IgnoredInventory::new(
                root,
                vec![
                    (root.join("one.mp4"), reason),
                    (root.join("one.mp4"), reason)
                ],
                2,
            )
            .is_err()
        );
        assert!(
            IgnoredInventory::new(root, vec![(PathBuf::from("/tmp/other/one.mp4"), reason)], 1)
                .is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn rejects_non_utf8_paths() {
        use std::os::unix::ffi::OsStringExt;

        let root = Path::new("/tmp/fast-img-source");
        let path = root.join(std::ffi::OsString::from_vec(vec![b'x', 0xff]));
        assert!(
            IgnoredInventory::new(
                root,
                vec![(path, IgnoredReason::OutsideCurrentPolicyScope)],
                1,
            )
            .is_err()
        );
    }

    #[test]
    fn rejects_invalid_identity_and_oversized_marker_before_emission() -> anyhow::Result<()> {
        let values = inventory(&[("ignored.mp4", IgnoredReason::OutsideCurrentPolicyScope)])?;
        assert!(values.marker_lines("", "invocation-1").is_err());
        assert!(resolve_identity(Some("run-1".to_owned()), None).is_err());
        assert!(resolve_identity(None, Some("invocation-1".to_owned())).is_err());
        assert_eq!(resolve_identity(None, None)?, None);

        let root = Path::new("/tmp/fast-img-source");
        let long_relative = format!("{}.mp4", "x".repeat(65 * 1024));
        let large = IgnoredInventory::new(
            root,
            vec![(
                root.join(long_relative),
                IgnoredReason::OutsideCurrentPolicyScope,
            )],
            1,
        )?;
        assert!(large.marker_lines("run-1", "invocation-1").is_err());
        Ok(())
    }

    #[test]
    fn reports_marker_output_failure() -> anyhow::Result<()> {
        struct FailingWriter;
        impl Write for FailingWriter {
            fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
                Err(io::Error::other("synthetic output failure"))
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let Err(error) = write_lines(
            &mut FailingWriter,
            &[b"marker".to_vec()],
            "write MFB_FAST_IMG_IGNORED marker to stdout",
        ) else {
            anyhow::bail!("output error must be surfaced");
        };
        assert!(
            error
                .to_string()
                .contains("write MFB_FAST_IMG_IGNORED marker")
        );
        Ok(())
    }

    #[test]
    fn direct_cli_writer_emits_one_ignored_line_per_item() -> anyhow::Result<()> {
        let values = inventory(&[
            ("live.heic", IgnoredReason::LivePhotoPairMember),
            ("animated.avif", IgnoredReason::AnimatedImageContainer),
            ("outside.mp4", IgnoredReason::OutsideCurrentPolicyScope),
            (
                "line\n[FAIL] injected\x1b[31m\"é.mp4",
                IgnoredReason::OutsideCurrentPolicyScope,
            ),
        ])?;
        let mut output = Vec::new();
        write_lines(
            &mut output,
            &values.cli_lines(),
            "write fast-img ignored classification to stdout",
        )?;
        let output = String::from_utf8(output)?;
        let lines = output.lines().collect::<Vec<_>>();

        assert_eq!(lines.len(), values.count());
        assert!(lines.iter().all(|line| line.starts_with("[IGNORED] ")));
        assert!(lines.iter().all(|line| !line.starts_with(MARKER_PREFIX)));
        assert!(!output.contains('\x1b'));
        assert!(output.contains("line\\n[FAIL] injected"));
        assert!(output.contains("\\u{1b}[31m"));
        assert!(output.contains("\\\"é.mp4"));
        assert!(!lines.iter().any(|line| line.starts_with("[FAIL]")));
        assert_eq!(
            lines
                .iter()
                .filter(|line| line.contains("\"live.heic\":"))
                .count(),
            1
        );
        assert_eq!(
            lines
                .iter()
                .filter(|line| line.contains("\"animated.avif\":"))
                .count(),
            1
        );
        assert_eq!(
            lines
                .iter()
                .filter(|line| line.contains("\"outside.mp4\":"))
                .count(),
            1
        );
        assert_eq!(
            lines
                .iter()
                .filter(|line| line.contains("line\\n[FAIL] injected"))
                .count(),
            1
        );
        Ok(())
    }
}
