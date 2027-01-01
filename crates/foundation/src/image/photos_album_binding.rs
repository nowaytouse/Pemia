//! A name selects a destination once. A saved task addresses the selected Photos collection by ID.
use super::{
    ImgQualityError, Result, WorkingCopyMarker, retry_checkpoint,
    run_photos_import_applescript_session_mode_in_library, write_marker_atomic,
};
use crate::pipeline::verification::{
    PhotosSubmissionBackend, PhotosSubmissionIntent, valid_photos_album_id as valid_id,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

type Bindings = BTreeMap<String, String>;
type Entry = (PathBuf, String);

fn error(message: &str) -> ImgQualityError {
    ImgQualityError::AnalysisError(format!(
        "Photos album binding: {message}; task and sources retained"
    ))
}

fn insert(bindings: &mut Bindings, name: &str, id: &str) -> Result<()> {
    if !valid_id(id) || bindings.get(name).is_some_and(|saved| saved != id) {
        return Err(error("invalid or conflicting saved album identifier"));
    }
    bindings.insert(name.to_owned(), id.to_owned());
    Ok(())
}

pub(super) fn targets(entries: &[Entry], bindings: &Bindings) -> Result<Vec<Entry>> {
    entries
        .iter()
        .map(|(path, name)| {
            let id = bindings
                .get(name)
                .filter(|id| valid_id(id))
                .ok_or_else(|| error("no verified identifier for the requested album"))?;
            Ok((path.clone(), id.clone()))
        })
        .collect()
}

// Index each journal once, even if hundreds of media in it share a destination.
fn recover_native(
    bindings: &mut Bindings,
    intents: &[&PhotosSubmissionIntent],
    read: &mut impl FnMut(&Path) -> Result<serde_json::Value>,
) -> Result<()> {
    let mut groups = BTreeMap::<&Path, Vec<_>>::new();
    for &intent in intents {
        let PhotosSubmissionBackend::Native { journal_path, .. } = &intent.backend else {
            return Err(error(
                "the earlier AppleScript submission did not record its destination album ID",
            ));
        };
        groups.entry(journal_path).or_default().push(intent);
    }
    for (path, group) in groups {
        let record = read(path)?;
        let request = &record["request"];
        if request["version"] != 1
            || request["operation"] != "import"
            || request["journalPath"] != serde_json::json!(path)
        {
            return Err(error("the saved native request does not match its journal"));
        }
        let digest = blake3::hash(
            &serde_json::to_vec(request).map_err(|_| error("unreadable native request"))?,
        )
        .to_hex();
        let mut assets = BTreeMap::new();
        for asset in request["assets"]
            .as_array()
            .ok_or_else(|| error("missing native request entries"))?
        {
            let key = asset["entryID"]
                .as_str()
                .ok_or_else(|| error("missing native request entry ID"))?;
            if assets.insert(key, asset).is_some() {
                return Err(error("duplicate entry in the saved native request"));
            }
        }
        for intent in group {
            let asset = assets
                .get(intent.output_rel.as_str())
                .ok_or_else(|| error("saved entry missing from native request"))?;
            if !matches!(&intent.backend, PhotosSubmissionBackend::Native { request_blake3, .. } if request_blake3 == digest.as_str())
                || asset["resources"]
                    .as_array()
                    .is_none_or(|r| r.len() != 1 || r[0]["blake3"] != intent.output_blake3)
            {
                return Err(error(
                    "the previous request fingerprint or resource differs",
                ));
            }
            insert(
                bindings,
                &intent.album_name,
                asset["albumIdentifier"].as_str().unwrap_or_default(),
            )?;
        }
    }
    Ok(())
}

fn resolve_rows(entries: &[Entry], reply: &str) -> Result<Bindings> {
    let ids = reply.lines().collect::<Vec<_>>();
    if ids.len() != entries.len() {
        return Err(error("Photos returned an incomplete destination list"));
    }
    let mut result = Bindings::new();
    for ((_, name), id) in entries.iter().zip(ids) {
        insert(&mut result, name, id)?;
    }
    Ok(result)
}

/// Check a previously bound sibling before creating an additional destination under
/// the same folder tree. Moving or replacing the folder must not silently split the task.
fn anchors_for(new: &[Entry], names: &BTreeSet<&str>) -> Vec<Entry> {
    let mut anchors = BTreeMap::new();
    for (path, name) in new {
        let directory = Path::new(name).parent();
        if let Some(anchor) = directory
            .into_iter()
            .flat_map(Path::ancestors)
            .take_while(|parent| !parent.as_os_str().is_empty())
            .find_map(|parent| {
                let prefix = format!("{}/", parent.display());
                names
                    .range::<str, _>((
                        std::ops::Bound::Included(prefix.as_str()),
                        std::ops::Bound::Unbounded,
                    ))
                    .next()
                    .filter(|key| key.starts_with(&prefix))
            })
        {
            anchors.insert((*anchor).to_owned(), path.clone());
        }
    }
    anchors
        .into_iter()
        .map(|(name, path)| (path, name))
        .collect()
}

fn prepare_with(
    marker: &mut WorkingCopyMarker,
    entries: &[Entry],
    library: Option<&Path>,
    ancestors: &[WorkingCopyMarker],
    read: &mut impl FnMut(&Path) -> Result<serde_json::Value>,
    resolve: &mut impl FnMut(&[Entry], &str) -> Result<String>,
    persist: impl FnOnce(&WorkingCopyMarker) -> Result<()>,
) -> Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    if marker.photos_library_path.as_deref() != library {
        return Err(error("the active library differs from the task library"));
    }
    let required: BTreeMap<_, _> = entries
        .iter()
        .map(|(path, name)| (name.as_str(), path))
        .collect();
    if required.keys().all(|name| {
        marker
            .photos_album_identifiers
            .get(*name)
            .is_some_and(|id| valid_id(id))
    }) {
        return Ok(());
    }
    let mut bindings = marker.photos_album_identifiers.clone();
    for previous in ancestors.iter().chain(std::iter::once(&*marker)) {
        if previous.photos_library_path.is_some()
            && previous.photos_library_path.as_deref() != library
        {
            return Err(error("an earlier attempt belongs to a different library"));
        }
        for (name, id) in &previous.photos_album_identifiers {
            insert(&mut bindings, name, id)?;
        }
        let history = previous.photos_submission_history();
        if let Some(history) = history {
            let unbound = history
                .intents
                .iter()
                .enumerate()
                .filter(|(index, intent)| {
                    !history.confirmed_unsent.contains(index)
                        && !previous
                            .photos_album_identifiers
                            .contains_key(&intent.album_name)
                })
                .map(|(_, intent)| intent)
                .collect::<Vec<_>>();
            if !unbound.is_empty() {
                let historical = unbound
                    .iter()
                    .map(|intent| intent.album_name.as_str())
                    .chain(bindings.keys().map(String::as_str))
                    .collect::<BTreeSet<_>>();
                let fresh = required
                    .iter()
                    .filter(|(name, _)| !historical.contains(**name))
                    .map(|(name, path)| ((*path).clone(), (*name).to_owned()))
                    .collect::<Vec<_>>();
                let anchors = anchors_for(&fresh, &historical)
                    .into_iter()
                    .map(|(_, name)| name)
                    .collect::<BTreeSet<_>>();
                let needed = unbound
                    .into_iter()
                    .filter(|i| {
                        required.contains_key(i.album_name.as_str())
                            || anchors.contains(&i.album_name)
                    })
                    .collect::<Vec<_>>();
                if needed
                    .iter()
                    .any(|intent| intent.photos_library_path.as_deref() != library)
                {
                    return Err(error(
                        "an earlier submission belongs to a different library",
                    ));
                }
                recover_native(&mut bindings, &needed, read)?;
            }
        }
        let past_import_possible = !matches!(
            previous.stage,
            crate::pipeline::verification::FastImgStageName::ScanComplete
                | crate::pipeline::verification::FastImgStageName::OutputPrepared
                | crate::pipeline::verification::FastImgStageName::TranscodeComplete
                | crate::pipeline::verification::FastImgStageName::Gate1Failed
        );
        if history.is_none_or(|h| !h.complete_from_creation)
            && required.keys().any(|name| !bindings.contains_key(*name))
            && (past_import_possible
                || previous.tier2_in_progress
                || !previous.photos_imported_assets.is_empty()
                || !previous.tier2_imported_assets.is_empty())
        {
            return Err(error(
                "the legacy import has incomplete destination history and no saved ID for this album",
            ));
        }
    }
    let fresh = required
        .into_iter()
        .filter(|(name, _)| !bindings.contains_key(*name))
        .map(|(name, path)| (path.clone(), name.to_owned()))
        .collect::<Vec<_>>();
    if !fresh.is_empty() {
        let anchors = anchors_for(&fresh, &bindings.keys().map(String::as_str).collect());
        let check_anchors = |reply: &str| -> Result<()> {
            if resolve_rows(&anchors, reply)?
                .iter()
                .any(|(name, id)| bindings.get(name) != Some(id))
            {
                return Err(error(
                    "the previous album hierarchy changed while adding a destination",
                ));
            }
            Ok(())
        };
        if !anchors.is_empty() {
            check_anchors(&resolve(&anchors, "lookup_album_ids")?)?;
        }
        let resolved = resolve_rows(&fresh, &resolve(&fresh, "prepare_albums")?)?;
        if !anchors.is_empty() {
            check_anchors(&resolve(&anchors, "lookup_album_ids")?)?;
        }
        for (name, id) in resolved {
            insert(&mut bindings, &name, &id)?;
        }
    }
    if bindings.values().collect::<BTreeSet<_>>().len() != bindings.len() {
        return Err(error(
            "different album paths resolved to the same collection",
        ));
    }
    let old = std::mem::replace(&mut marker.photos_album_identifiers, bindings);
    if let Err(e) = persist(marker) {
        marker.photos_album_identifiers = old;
        return Err(e);
    }
    Ok(())
}

pub(super) fn prepare(
    marker: &mut WorkingCopyMarker,
    entries: &[Entry],
    library: Option<&Path>,
) -> Result<()> {
    if entries.is_empty() {
        return Ok(());
    }
    if library.is_none() || marker.photos_library_path.as_deref() != library {
        return Err(error(
            "the pending album destinations require the task's bound library",
        ));
    }
    let context = if marker.failed_retry_manifest_blake3.is_some() {
        Some(
            crate::fast_img_store::failed_retry_context(&marker.working_copy)?
                .ok_or_else(|| error("missing failed-only parent task"))?,
        )
    } else {
        None
    };
    prepare_with(
        marker,
        entries,
        library,
        context.as_ref().map_or(&[], |c| c.ancestors()),
        &mut retry_checkpoint::read_journal,
        &mut |batch, op| {
            run_photos_import_applescript_session_mode_in_library(
                "task album binding",
                batch,
                op,
                library,
            )
        },
        |m| Ok(write_marker_atomic(m)?),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn marker() -> WorkingCopyMarker {
        WorkingCopyMarker::new("/test/input".into(), "/test/output".into(), 2)
    }

    fn request(name: &str) -> Vec<Entry> {
        vec![(PathBuf::from("/test/input/item.gif"), name.into())]
    }

    #[test]
    fn resumed_album_uses_saved_id_even_when_another_album_has_its_old_name() {
        let mut task = marker();
        let batch = request("Folder/Album");
        let mut persisted = Vec::new();
        prepare_with(
            &mut task,
            &batch,
            None,
            &[],
            &mut |_| unreachable!(),
            &mut |rows, op| {
                assert_eq!(rows, batch);
                assert_eq!(op, "prepare_albums");
                Ok("original-id".into())
            },
            |m| {
                persisted = serde_json::to_vec(m).unwrap();
                Ok(())
            },
        )
        .unwrap();
        let mut resumed: WorkingCopyMarker = serde_json::from_slice(&persisted).unwrap();
        prepare_with(
            &mut resumed,
            &batch,
            None,
            &[],
            &mut |_| unreachable!(),
            &mut |_, _| panic!("must not look up the reused name"),
            |_| unreachable!(),
        )
        .unwrap();
        assert_eq!(
            targets(&batch, &resumed.photos_album_identifiers).unwrap()[0].1,
            "original-id"
        );
        let result = prepare_with(
            &mut resumed,
            &request("Folder/New album"),
            None,
            &[],
            &mut |_| unreachable!(),
            &mut |rows, op| {
                assert_eq!(op, "lookup_album_ids");
                assert_eq!(rows[0].1, "Folder/Album");
                Ok("replacement-id".into())
            },
            |_| panic!("changed parent must not gain authority"),
        );
        assert!(result.is_err());
        assert_eq!(
            resumed.photos_album_identifiers,
            task.photos_album_identifiers
        );
    }

    #[test]
    fn binding_requires_one_id_per_destination_and_durable_write_before_use() {
        let mut task = marker();
        let mut batch = request("Root/First");
        batch.extend(request("Root/Second"));
        for bad in ["", "only-one", "id\nid", "id\nmissing value"] {
            let result = prepare_with(
                &mut task,
                &batch,
                None,
                &[],
                &mut |_| unreachable!(),
                &mut |_, _| Ok(bad.into()),
                |_| unreachable!(),
            );
            assert!(result.is_err());
            assert!(task.photos_album_identifiers.is_empty());
        }
        assert!(
            prepare_with(
                &mut task,
                &batch,
                None,
                &[],
                &mut |_| unreachable!(),
                &mut |_, _| Ok("a\nb".into()),
                |_| Err(error("simulated write failure"))
            )
            .is_err()
        );
        assert!(targets(&batch, &task.photos_album_identifiers).is_err());
    }

    #[test]
    fn persisted_ids_remain_unique_and_tied_to_a_library() {
        let mut task = marker();
        task.photos_album_identifiers
            .insert("Root/First".into(), "album-id".into());
        assert!(crate::pipeline::verification::validate_marker_structure(&task).is_err());
        task.photos_library_path = Some("/test/Archive.photoslibrary".into());
        assert!(crate::pipeline::verification::validate_marker_structure(&task).is_ok());
        task.photos_album_identifiers
            .insert("Root/Other".into(), "album-id".into());
        assert!(crate::pipeline::verification::validate_marker_structure(&task).is_err());
    }

    #[test]
    fn legacy_album_is_recovered_only_from_the_exact_saved_request() {
        let journal = PathBuf::from("/test/native/batch.json");
        let hash = "a".repeat(64);
        let req = serde_json::json!({"version":1,"operation":"import","journalPath":journal,"assets":[
            {"entryID":"item.JXL","albumIdentifier":"historic-id","resources":[{"blake3":hash}]}]});
        let intent = PhotosSubmissionIntent {
            kind: crate::pipeline::verification::PhotosSubmissionKind::Encoded,
            source_rel: "item.jpg".into(),
            output_rel: "item.JXL".into(),
            source_blake3: "b".repeat(64),
            output_blake3: hash,
            album_name: "Root/Archive".into(),
            photos_library_path: None,
            backend: PhotosSubmissionBackend::Native {
                journal_path: journal.clone(),
                request_blake3: blake3::hash(&serde_json::to_vec(&req).unwrap())
                    .to_hex()
                    .to_string(),
            },
        };
        let mut task = marker();
        task.record_photos_submissions(&[intent]).unwrap();
        let mut changed = req.clone();
        changed["assets"][0]["albumIdentifier"] = "other-id".into();
        assert!(
            prepare_with(
                &mut task,
                &request("Root/Archive"),
                None,
                &[],
                &mut |_| Ok(serde_json::json!({"request":changed})),
                &mut |_, _| unreachable!(),
                |_| unreachable!()
            )
            .is_err()
        );
        assert!(task.photos_album_identifiers.is_empty());
        prepare_with(
            &mut task,
            &request("Root/Archive"),
            None,
            &[],
            &mut |p| {
                assert_eq!(p, journal);
                Ok(serde_json::json!({"request":req}))
            },
            &mut |_, _| unreachable!(),
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(task.photos_album_identifiers["Root/Archive"], "historic-id");
    }
}
