//! Historical evidence of a fresh decoder run at a journaled JPEG source-cleanup boundary.

use super::{JpegExecutionAttempt, WorkingCopyMarker, canonical_bytes};
use crate::image::fast_img::FinalJpegDecode;
use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OptionalExtension, Row, params};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FinalDecodeReceipt {
    schema_version: u8,
    task_key: String,
    source_relative: String,
    output_relative: String,
    attempt: Option<JpegExecutionAttempt>,
    execution: FinalJpegDecode,
}

fn delivered_output(
    marker: &WorkingCopyMarker,
    source: &str,
) -> Result<(String, std::path::PathBuf)> {
    let rel = marker
        .blake3_log
        .get(source)
        .and_then(|outcome| outcome.out_rel.as_ref())
        .context("Final JPEG decode has no recorded output")?;
    if marker.in_source_directory {
        let published =
            crate::pipeline::verification::in_place_delivery_relative_path(Path::new(rel))?;
        let path = marker.src_dir.join(&published);
        Ok((
            published
                .into_os_string()
                .into_string()
                .map_err(|_| anyhow::anyhow!("invalid in-place delivery name"))?,
            path,
        ))
    } else {
        Ok((rel.clone(), marker.working_copy.join(rel)))
    }
}

impl FinalDecodeReceipt {
    pub(super) fn from_execution(
        marker: &WorkingCopyMarker,
        task_key: &str,
        source: &str,
        execution: &FinalJpegDecode,
        attempt: Option<&JpegExecutionAttempt>,
    ) -> Result<Self> {
        let receipt = Self {
            schema_version: 1,
            task_key: task_key.to_owned(),
            source_relative: source.to_owned(),
            output_relative: delivered_output(marker, source)?.0,
            attempt: attempt.cloned(),
            execution: execution.clone(),
        };
        receipt.validate(marker, task_key, source)?;
        Ok(receipt)
    }

    fn validate(&self, marker: &WorkingCopyMarker, key: &str, source: &str) -> Result<()> {
        let outcome = marker
            .blake3_log
            .get(source)
            .context("Final JPEG decode source is unknown")?;
        let proof = &self.execution;
        let command = &proof.decoder;
        super::jpeg_execution::validate_invocation(command)?;
        let argv = &command.argv;
        let (expected_relative, expected_input) = delivered_output(marker, source)?;
        let temp = Path::new(&argv[1]);
        ensure!(
            self.schema_version == 1
                && self.task_key == key
                && self.source_relative == source
                && marker.strategy == "jxl"
                && marker.primary_cleanup_journal
                && self.output_relative == expected_relative
                && outcome.src == proof.source_blake3
                && outcome.out == proof.output_blake3
                && proof.source_blake3 == proof.reconstructed_blake3
                && super::cleanup::hash_is_valid(&proof.source_blake3)
                && super::cleanup::hash_is_valid(&proof.output_blake3)
                && crate::safe_path_arg(&expected_input) == std::ffi::OsStr::new(&argv[0])
                && temp.is_absolute()
                && temp
                    .extension()
                    .is_some_and(|v| v.eq_ignore_ascii_case("jpg"))
                && (argv.len() == 2 || (argv.len() == 3 && argv[2] == "--reconstruct_jpeg")),
            "Final JPEG decoder evidence does not match the cleanup source and output"
        );
        if let Some(attempt) = &self.attempt {
            ensure!(
                attempt
                    .run_id
                    .iter()
                    .chain([&attempt.invocation_id])
                    .all(|id| !id.is_empty()
                        && id.len() <= 256
                        && id.bytes().all(|byte| byte.is_ascii_graphic())),
                "Final JPEG decode attempt identity is invalid"
            );
        }
        Ok(())
    }

    pub(super) fn store(&self, tx: &Connection) -> Result<()> {
        let payload = canonical_bytes(self)?;
        ensure!(
            payload.len() <= 32768,
            "Final JPEG decode receipt exceeds its size limit"
        );
        let digest = blake3::hash(&payload);
        let args = params![
            self.task_key,
            self.source_relative,
            digest.as_bytes().as_slice(),
            payload
        ];
        tx.execute(
            "INSERT INTO fast_img_final_jpeg_decode(task_key,source_rel,receipt_key,payload)
            VALUES(?1,?2,?3,?4) ON CONFLICT(task_key,source_rel,receipt_key) DO NOTHING",
            args,
        )?;
        let exact: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM fast_img_final_jpeg_decode
            WHERE task_key=?1 AND source_rel=?2 AND receipt_key=?3 AND payload=?4)",
            args,
            |row| row.get(0),
        )?;
        ensure!(exact, "Final JPEG decode receipt was not persisted");
        Ok(())
    }
}

fn read_row(row: &Row<'_>, marker: &WorkingCopyMarker, key: &str) -> Result<FinalDecodeReceipt> {
    let source = row.get_ref(0)?.as_str()?;
    let digest = row.get_ref(1)?.as_blob()?;
    let payload = row.get_ref(2)?.as_blob()?;
    ensure!(
        payload.len() <= 32768 && blake3::hash(payload).as_bytes().as_slice() == digest,
        "Final JPEG decode receipt hash does not match"
    );
    let receipt: FinalDecodeReceipt = serde_json::from_slice(payload)?;
    receipt.validate(marker, key, source)?;
    ensure!(
        row.get::<_, bool>(3)?,
        "Final JPEG decode receipt has no media cleanup intent"
    );
    Ok(receipt)
}

const SELECT_EVIDENCE: &str = "SELECT d.source_rel,d.receipt_key,d.payload,EXISTS(
    SELECT 1 FROM fast_img_primary_cleanup c WHERE c.task_key=d.task_key
    AND c.source_rel=d.source_rel AND c.entry_rel=d.source_rel AND c.kind='media')
    FROM fast_img_final_jpeg_decode d WHERE d.task_key=?1";

pub(super) fn latest(
    conn: &Connection,
    key: &str,
    marker: &WorkingCopyMarker,
    source: &str,
) -> Result<Option<FinalDecodeReceipt>> {
    conn.query_row(
        &format!("{SELECT_EVIDENCE} AND d.source_rel=?2 ORDER BY d.ordinal DESC LIMIT 1"),
        params![key, source],
        |row| Ok(read_row(row, marker, key)),
    )
    .optional()?
    .transpose()
}

pub(super) fn validate_all(conn: &Connection, key: &str, marker: &WorkingCopyMarker) -> Result<()> {
    let mut statement = conn.prepare(SELECT_EVIDENCE)?;
    let mut rows = statement.query([key])?;
    while let Some(row) = rows.next()? {
        read_row(row, marker, key)?;
    }
    Ok(())
}

/// Expectations bound to a specific delivered file, never authority for deletion.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ArchiveReceipt {
    pub jpeg: Option<String>,
    pub xmp: Option<String>,
    pub rewritten: bool,
}

fn bind_rewrites(
    direct: &mut BTreeMap<String, ArchiveReceipt>,
    rewrites: BTreeMap<String, String>,
    conflicts: &BTreeSet<String>,
) {
    // Resolve against direct receipts only. Never infer A -> C from A -> B -> C.
    let mut mapped = BTreeMap::new();
    for (library, submitted) in rewrites {
        let prior = direct.get(&submitted).cloned().unwrap_or_default();
        let current = direct.get(&library).cloned().unwrap_or_default();
        let mut result = ArchiveReceipt {
            rewritten: true,
            ..ArchiveReceipt::default()
        };
        if !conflicts.contains(&submitted)
            && !conflicts.contains(&library)
            && prior
                .jpeg
                .as_ref()
                .zip(current.jpeg.as_ref())
                .is_none_or(|(a, b)| a == b)
            && prior
                .xmp
                .as_ref()
                .zip(current.xmp.as_ref())
                .is_none_or(|(a, b)| a == b)
        {
            result.jpeg = prior.jpeg.or(current.jpeg);
            result.xmp = prior.xmp.or(current.xmp);
        }
        mapped.insert(library, result);
    }
    direct.extend(mapped);
}

/// Load validated historical evidence by content hash, without opening any saved media path.
///
/// # Errors
/// Returns an error if the store, checkpoint or cleanup and decode evidence is inconsistent.
pub fn archive_receipts() -> Result<BTreeMap<String, ArchiveReceipt>> {
    let Some(conn) = super::open_readonly()? else {
        return Ok(BTreeMap::new());
    };
    super::in_snapshot(&conn, |conn| {
        if super::inspect_store_schema_version(conn)?
            != Some(crate::mfb_sqlite_store::STORE_SCHEMA_VERSION)
        {
            return Ok(BTreeMap::new());
        }
        let mut receipts = BTreeMap::<String, ArchiveReceipt>::new();
        let mut conflicts = BTreeSet::new();
        let mut rewrites = BTreeMap::new();
        let mut tasks = conn.prepare(
            "SELECT task_key FROM fast_img_final_jpeg_decode
             UNION SELECT task_key FROM fast_img_primary_cleanup WHERE kind='xmp' AND state='removed'
             UNION SELECT task_key FROM fast_img_tier2_cleanup WHERE kind='xmp' AND state='removed'
             UNION SELECT task_key FROM fast_img_photos_receipts
                WHERE receipt_kind='primary' AND library_blake3<>blake3"
        )?;
        let mut decodes = conn.prepare(SELECT_EVIDENCE)?;
        let mut packets = conn.prepare(
            "SELECT output_blake3,entry_blake3 FROM fast_img_primary_cleanup
                WHERE task_key=?1 AND kind='xmp' AND state='removed' AND ?2
             UNION ALL SELECT library_blake3,entry_blake3 FROM fast_img_tier2_cleanup
                WHERE task_key=?1 AND kind='xmp' AND state='removed'",
        )?;
        for key in tasks.query_map([], |r| r.get::<_, String>(0))? {
            let key = key?;
            // Validates the snapshot and both cleanup journals in the same transaction.
            let marker = super::read_snapshot(conn, &key)?.context("Missing archive checkpoint")?;
            let mut rows = decodes.query([&key])?;
            while let Some(row) = rows.next()? {
                let proof = read_row(row, &marker, &key)?.execution;
                let output = proof.output_blake3;
                let jpeg = &mut receipts.entry(output.clone()).or_default().jpeg;
                if jpeg.as_ref().is_some_and(|old| *old != proof.source_blake3) {
                    conflicts.insert(output);
                }
                *jpeg = Some(proof.source_blake3);
            }
            let mut rows = packets.query(params![key, marker.strategy == "jxl"])?;
            while let Some(row) = rows.next()? {
                let output: String = row.get(0)?;
                let digest: String = row.get(1)?;
                let xmp = &mut receipts.entry(output.clone()).or_default().xmp;
                if xmp.as_ref().is_some_and(|old| *old != digest) {
                    conflicts.insert(output);
                }
                *xmp = Some(digest);
            }
            for asset in marker.photos_imported_assets {
                if let Some(hash) = asset.library_blake3
                    && hash != asset.blake3
                    && super::cleanup::hash_is_valid(&hash)
                    && super::cleanup::hash_is_valid(&asset.blake3)
                {
                    if rewrites
                        .get(&hash)
                        .is_some_and(|prior| prior != &asset.blake3)
                    {
                        conflicts.insert(hash);
                    } else {
                        rewrites.insert(hash, asset.blake3);
                    }
                }
            }
        }
        receipts.retain(|hash, _| !conflicts.contains(hash));
        bind_rewrites(&mut receipts, rewrites, &conflicts);
        Ok(receipts)
    })
}

#[test]
fn archive_rewrites_bind_only_direct_unambiguous_evidence() {
    let receipt = ArchiveReceipt {
        jpeg: Some("jpeg".into()),
        xmp: Some("packet".into()),
        rewritten: false,
    };
    let mut direct = BTreeMap::from([("original".into(), receipt.clone())]);
    bind_rewrites(
        &mut direct,
        BTreeMap::from([
            ("library".into(), "original".into()),
            ("later".into(), "library".into()),
            ("ambiguous".into(), "original".into()),
        ]),
        &BTreeSet::from(["ambiguous".into()]),
    );
    assert_eq!(
        direct["library"],
        ArchiveReceipt {
            rewritten: true,
            ..receipt
        }
    );
    for key in ["later", "ambiguous"] {
        assert!(direct[key].rewritten && direct[key].jpeg.is_none() && direct[key].xmp.is_none());
    }
}
