//! A Live Photo is one transaction. Neither member can authorize single-file cleanup.
use super::{
    PhotosImportPendingEntry, WorkingCopyMarker, album_binding,
    fast_img_optimized_import_album_name, native_checkpoint, retry_checkpoint,
    submission_checkpoint, verify_marker_active_photos_library, write_marker_atomic,
};
use crate::advanced_photos::LivePair;
use crate::common_utils::calculate_blake3_hash;
use crate::image::{
    photos_import_metrics,
    photos_native::{Client, committed_pairs},
};
use crate::pipeline::verification::{
    Blake3Entry, fast_img_relative_key, validate_no_symlink_components,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{collections::BTreeSet, path::Path};

fn entry(marker: &WorkingCopyMarker, path: &Path) -> Result<PhotosImportPendingEntry> {
    let key =
        fast_img_relative_key(path, &marker.src_dir, "Live Photo").map_err(anyhow::Error::msg)?;
    validate_no_symlink_components(&marker.src_dir, Path::new(&key)).map_err(anyhow::Error::msg)?;
    ensure!(
        !marker.blake3_log.contains_key(&key),
        "Live Photo member already has a separate output"
    );
    let hash = calculate_blake3_hash(path)?;
    Ok(PhotosImportPendingEntry {
        album_name: fast_img_optimized_import_album_name(marker, &key),
        source_rel: key.clone(),
        rel_path: key,
        path: path.to_owned(),
        blake3_entry: Blake3Entry {
            src: hash.clone(),
            out: hash,
            ..Default::default()
        },
    })
}

fn digest(value: &Value) -> Result<String> {
    Ok(blake3::hash(&serde_json::to_vec(value)?).to_string())
}

// A fresh library witness can differ on resume. Bind the original witness and every
// other field of the submitted request before accepting a previously issued ID.
fn committed_id(request: &Value, intent: &str, record: &Value) -> Result<String> {
    let mut original = request.clone();
    original["witnessIdentifiers"] = record["request"]["witnessIdentifiers"].clone();
    ensure!(
        digest(&original)? == intent,
        "Live Photo inputs or destination changed since submission"
    );
    let mut pairs = committed_pairs(&original, record)?;
    ensure!(pairs.len() == 1, "expected exactly one paired Photos asset");
    Ok(pairs.remove(0).1)
}

pub(in crate::image) fn deliver(
    marker: &mut WorkingCopyMarker,
    pairs: &[LivePair],
) -> Result<usize> {
    let library = marker
        .photos_library_path
        .clone()
        .context("Live Photos require a bound library")?;
    ensure!(
        marker.advanced_single_source.is_none()
            && native_checkpoint::configured_backend()? != "applescript",
        "Select a folder and the native or automatic importer for Live Photos"
    );
    let mut entries = Vec::with_capacity(pairs.len());
    let mut keys = BTreeSet::new();
    for pair in pairs {
        crate::batch_control::checkpoint()?;
        pair.verify()?;
        let still = entry(marker, pair.still.path())?;
        let movie = entry(marker, pair.movie.path())?;
        ensure!(
            keys.insert(still.rel_path.clone()),
            "duplicate Live Photo in inventory"
        );
        entries.push([still, movie]);
    }
    ensure!(
        marker
            .advanced_live_intents
            .keys()
            .all(|key| keys.contains(key)),
        "previously submitted Live Photo missing from inventory; no resubmission"
    );
    verify_marker_active_photos_library(marker)?;
    let app = native_checkpoint::helper_app()?.context("Live Photo importer unavailable")?;
    let state = crate::process_lock::get_mfb_root()?.join("photos-native");
    let witnesses = [native_checkpoint::selected_library_witness(Some(&library))?];
    let mut client = Client::start(&app, &state, &witnesses)?;
    let albums = entries
        .iter()
        .map(|[s, _]| (s.path.clone(), s.album_name.clone()))
        .collect::<Vec<_>>();
    album_binding::prepare(marker, &albums, Some(&library))?;
    let mut verified = BTreeSet::new();
    // Reconcile earlier requests before issuing any new writes.
    let mut work = pairs.iter().zip(&entries).collect::<Vec<_>>();
    work.sort_by_key(|(_, resources)| {
        !marker
            .advanced_live_intents
            .contains_key(&resources[0].rel_path)
    });
    for (pair, resources) in work {
        crate::batch_control::checkpoint()?;
        verify_marker_active_photos_library(marker)?;
        let [still, movie] = resources;
        let key = &still.rel_path;
        let album = marker
            .photos_album_identifiers
            .get(&still.album_name)
            .context("Live Photo album missing")?;
        let mut motion = native_checkpoint::resource(movie)?;
        motion["kind"] = json!("pairedVideo");
        let batch = format!(
            "live-{}",
            digest(&json!([marker.working_copy, library, key]))?
        );
        let journal = state.join(format!("{batch}.json"));
        let mut request = json!({
            "version":1, "operation":"import", "batchID":batch, "journalPath":journal,
            "witnessIdentifiers": witnesses,
            "assets":[{"entryID":key, "albumIdentifier":album,
                "resources":[native_checkpoint::resource(still)?, motion]}]
        });
        let _tx = crate::batch_control::begin_transaction()?;
        let reply = if marker.advanced_live_intents.contains_key(key) {
            None
        } else {
            ensure!(
                !journal.try_exists()?,
                "unbound Live Photo journal; no resubmission"
            );
            submission_checkpoint::require_library_space(Some(&library), resources)?;
            // Reject invalid timed metadata before persisting an uncertain write.
            request["operation"] = json!("preflightLivePhoto");
            ensure!(
                client.request(&request)?["state"] == "readyLivePhoto",
                "Live Photo preflight did not confirm both originals and the album"
            );
            request["operation"] = json!("import");
            pair.still.verify_unchanged()?;
            pair.movie.verify_unchanged()?;
            marker
                .advanced_live_intents
                .insert(key.clone(), digest(&request)?);
            write_marker_atomic(marker)?;
            client.begin_request(&request)?;
            photos_import_metrics::submitted_media(1);
            let reply = client.finish_request()?;
            let id = committed_id(&request, &marker.advanced_live_intents[key], &reply)?;
            photos_import_metrics::acknowledged_media(1);
            Some(id)
        };
        let record = retry_checkpoint::read_journal(&journal)
            .context("Live Photo receipt unavailable; no automatic resubmission")?;
        let id = committed_id(&request, &marker.advanced_live_intents[key], &record)?;
        ensure!(
            reply.is_none_or(|value| value == id) && verified.insert(id.clone()),
            "conflicting or duplicate Live Photo identifiers"
        );
        request["operation"] = json!("verifyLivePhoto");
        request["identifiers"] = json!([id]);
        request
            .as_object_mut()
            .context("invalid Live Photo request")?
            .remove("journalPath");
        let proof = client.request(&request)?;
        ensure!(
            proof["state"] == "verifiedLivePhoto" && proof["identifiers"] == request["identifiers"],
            "Photos could not verify both original resources"
        );
        pair.verify()?;
        for item in resources {
            ensure!(
                calculate_blake3_hash(&item.path)? == item.blake3_entry.src,
                "Live Photo source changed during verification"
            );
        }
    }
    verify_marker_active_photos_library(marker)?;
    Ok(verified.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resume_binds_both_resources_album_and_durable_identifier() -> Result<()> {
        let mut request = json!({"version":1,"operation":"import","batchID":"live-1",
            "witnessIdentifiers":["old"],"assets":[{"entryID":"still","albumIdentifier":"A",
            "resources":[{"kind":"photo","blake3":"a"},{"kind":"pairedVideo","blake3":"b"}]}]});
        let intent = digest(&request)?;
        let mut record = json!({"version":1,"batchID":"live-1","state":"committed","request":request,
            "identities":[{"entryID":"still","localIdentifier":"asset"}]});
        request["witnessIdentifiers"] = json!(["fresh"]);
        assert_eq!(committed_id(&request, &intent, &record)?, "asset");
        for pointer in [
            "/assets/0/resources/0/blake3",
            "/assets/0/resources/1/blake3",
            "/assets/0/albumIdentifier",
        ] {
            let mut changed = request.clone();
            *changed.pointer_mut(pointer).unwrap() = json!("changed");
            assert!(committed_id(&changed, &intent, &record).is_err());
        }
        record["state"] = json!("submitted");
        assert!(committed_id(&request, &intent, &record).is_err());
        Ok(())
    }
}
