//! Read-only history for terminal batch events. A source can appear in several runs.
//! Never infer an event identity, a cleanup permission or a missing pending count.

use super::text_audit_fields;
use Issue::{Conflict, Incomplete, Invalid, UnknownSchema};
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Issue {
    UnknownSchema,
    Incomplete,
    Invalid,
    Conflict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Counts {
    pub succeeded: usize,
    pub failed: usize,
    pub skipped: usize,
    pub ignored: usize,
    pub unprocessed: Option<usize>,
}

impl Counts {
    pub fn attempted(self) -> Option<usize> {
        self.succeeded.checked_add(self.failed)
    }

    pub fn processed(self) -> Option<usize> {
        self.attempted()?
            .checked_add(self.skipped)?
            .checked_add(self.ignored)
    }

    pub fn inventory(self) -> Option<usize> {
        self.processed()?.checked_add(self.unprocessed?)
    }

    /// Fraction of conversion attempts that succeeded. Skips and ignores are not attempts.
    pub fn success_rate(self) -> Option<f64> {
        ratio(self.succeeded, self.attempted()?)
    }

    /// Fraction of inventory with a disposition, including skips and ignores.
    pub fn coverage(self) -> Option<f64> {
        ratio(self.processed()?, self.inventory()?)
    }

    pub fn pending_rate(self) -> Option<f64> {
        ratio(self.unprocessed?, self.inventory()?)
    }

    fn merge(self, next: Self) -> Result<Self, Issue> {
        let add = |a: usize, b| a.checked_add(b).ok_or(Invalid);
        Ok(Self {
            succeeded: add(self.succeeded, next.succeeded)?,
            failed: add(self.failed, next.failed)?,
            skipped: add(self.skipped, next.skipped)?,
            ignored: add(self.ignored, next.ignored)?,
            unprocessed: self
                .unprocessed
                .zip(next.unprocessed)
                .map(|(a, b)| add(a, b))
                .transpose()?,
        })
    }
}

fn ratio(n: usize, d: usize) -> Option<f64> {
    (d != 0).then(|| foundation::Rational::from((n, d)).to_f64())
}

#[derive(Debug, Clone, Copy)]
pub struct BatchComplete {
    pub schema: usize,
    pub pipeline: &'static str,
    pub counts: Counts,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Fields {
    outcome: String,
    pipeline: String,
    mfb_audit_schema: Option<usize>,
    succeeded: Option<usize>,
    failed: Option<usize>,
    skipped: Option<usize>,
    ignored: Option<usize>,
    unprocessed: Option<usize>,
    processed: Option<usize>,
    total: Option<usize>,
    inventory_valid: Option<bool>,
}

fn terminal_fields(line: &str) -> Result<Option<Fields>, Issue> {
    if !line.contains("batch_complete") {
        return Ok(None);
    }
    let fields = if line.trim_start().starts_with('{') {
        #[derive(Deserialize)]
        struct Event {
            target: String,
            fields: Fields,
        }
        let event: Event = serde_json::from_str(line).map_err(|_| Invalid)?;
        if event.target != "mfb::audit" || event.fields.outcome != "batch_complete" {
            return Ok(None);
        }
        event.fields
    } else {
        let plain = foundation::logging::strip_ansi_str(line);
        let Some((prefix, _)) = plain.split_once("MFB_AUDIT ") else {
            return Ok(None);
        };
        if !prefix.trim().is_empty()
            && !prefix
                .split_whitespace()
                .any(|s| matches!(s, "mfb::audit" | "mfb::audit:" | "[mfb::audit]"))
        {
            return Ok(None);
        }
        let mut map = text_audit_fields(&plain).ok_or(Invalid)?;
        if map.get("outcome").map(String::as_str) != Some("batch_complete") {
            return Ok(None);
        }
        let count = |key: &str| {
            map.get(key)
                .map(|s| serde_json::from_str::<usize>(s).map_err(|_| Invalid))
                .transpose()
        };
        Fields {
            mfb_audit_schema: count("mfb_audit_schema")?,
            succeeded: count("succeeded")?,
            failed: count("failed")?,
            skipped: count("skipped")?,
            ignored: count("ignored")?,
            unprocessed: count("unprocessed")?,
            processed: count("processed")?,
            total: count("total")?,
            inventory_valid: map
                .get("inventory_valid")
                .map(|s| s.parse().map_err(|_| Invalid))
                .transpose()?,
            pipeline: map.remove("pipeline").ok_or(Incomplete)?,
            ..Fields::default()
        }
    };
    Ok(Some(fields))
}

/// Accept canonical audit text and tracing JSON. Ignore file outcomes and starts.
/// A legacy record with no pending count has a known processed count but no inventory.
pub fn normalize_batch_complete(line: &str) -> Result<Option<BatchComplete>, Issue> {
    let Some(fields) = terminal_fields(line)? else {
        return Ok(None);
    };
    let schema = fields.mfb_audit_schema.ok_or(UnknownSchema)?;
    if !matches!(schema, 1 | 2) {
        return Err(UnknownSchema);
    }
    if fields.inventory_valid == Some(false) {
        return Err(Invalid);
    }
    let pipeline = match fields.pipeline.as_str() {
        "img" => "img",
        "vid" => "vid",
        "batch" => "batch",
        "" => return Err(Incomplete),
        _ => return Err(Invalid),
    };
    let counts = Counts {
        succeeded: fields.succeeded.ok_or(Incomplete)?,
        failed: fields.failed.ok_or(Incomplete)?,
        skipped: fields.skipped.ok_or(Incomplete)?,
        ignored: fields.ignored.ok_or(Incomplete)?,
        unprocessed: fields.unprocessed,
    };
    let processed = counts.processed().ok_or(Invalid)?;
    if counts.unprocessed.is_some() && counts.inventory().is_none() {
        return Err(Invalid);
    }
    if fields.processed.is_some_and(|n| n != processed) {
        return Err(Invalid);
    }
    let expected = if schema == 1 {
        processed
    } else {
        if fields.inventory_valid.is_none() || fields.processed.is_none() {
            return Err(Incomplete);
        }
        counts.inventory().ok_or(Incomplete)?
    };
    if fields.total.ok_or(Incomplete)? != expected {
        return Err(Invalid);
    }
    Ok(Some(BatchComplete {
        schema,
        pipeline,
        counts,
    }))
}

#[derive(Debug, Default)]
pub struct History {
    /// Valid unique terminal events with a known inventory.
    pub complete: usize,
    /// Old events without a pending count, or events missing required evidence.
    pub incomplete: usize,
    pub unknown: usize,
    pub invalid: usize,
    pub ambiguous: usize,
    pub conflicts: usize,
    pub duplicates: usize,
    /// Only identified, non-conflicting events. An old record without U still contributes P.
    pub subtotal: Option<Counts>,
}

impl History {
    /// A complete unique total must not silently exclude quarantined or unidentified rows.
    pub fn totals(&self) -> Option<Counts> {
        if self.incomplete == 0
            && self.unknown == 0
            && self.invalid == 0
            && self.ambiguous == 0
            && self.conflicts == 0
        {
            self.subtotal
        } else {
            None
        }
    }
}

/// Callers supply a stable run/work-unit/terminal-event identity across archive copies.
/// An absent identity never authorizes a unique-batch total. Keep identities out of the result.
pub fn summarize_batches<'a>(
    rows: impl IntoIterator<Item = (Option<&'a str>, &'a str)>,
) -> Result<History, Issue> {
    let mut distinct = HashMap::new();
    let mut report = History::default();
    for (id, line) in rows {
        let item = match normalize_batch_complete(line) {
            Ok(None) => continue,
            Ok(Some(event)) => Ok((event.pipeline, event.counts)),
            Err(issue) => Err(issue),
        };
        let Some(key) = id.filter(|s| !s.trim().is_empty()) else {
            report.ambiguous += 1;
            continue;
        };
        let (previous, copies) = distinct.entry(key).or_insert((item, 0));
        if *previous != item {
            *previous = Err(Conflict);
        }
        *copies += 1;
    }
    let mut known_minimum = 0usize;
    for (item, copies) in distinct.into_values() {
        match item {
            Ok((_, counts)) => {
                report.duplicates += copies - 1;
                // A missing U must not hide overflow in the remaining known inventory.
                let minimum = counts
                    .inventory()
                    .or_else(|| counts.processed())
                    .ok_or(Invalid)?;
                known_minimum = known_minimum.checked_add(minimum).ok_or(Invalid)?;
                if counts.unprocessed.is_none() {
                    report.incomplete += 1;
                } else {
                    report.complete += 1;
                }
                report.subtotal = Some(match report.subtotal {
                    None => counts,
                    Some(sum) => sum.merge(counts)?,
                });
            }
            Err(UnknownSchema) => report.unknown += 1,
            Err(Conflict) => report.conflicts += 1,
            Err(Invalid) => report.invalid += 1,
            Err(Incomplete) => report.incomplete += 1,
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OLD: &str = "MFB_AUDIT mfb_audit_schema=1 outcome=batch_complete pipeline=img succeeded=3 skipped=2 ignored=4 failed=1 total=10 unprocessed=5";
    const NEW: &str = "MFB_AUDIT mfb_audit_schema=2 outcome=batch_complete pipeline=img succeeded=3 skipped=2 ignored=4 failed=1 processed=10 unprocessed=5 total=15 inventory_valid=true";

    fn row(line: &str) -> Counts {
        normalize_batch_complete(line).unwrap().unwrap().counts
    }

    #[test]
    fn old_and_new_totals_mean_different_things() {
        let c = row(OLD);
        assert_eq!(c, row(NEW));
        assert_eq!(
            (c.processed(), c.inventory(), c.attempted()),
            (Some(10), Some(15), Some(4))
        );
        assert_eq!(
            (c.success_rate(), c.coverage(), c.pending_rate()),
            (Some(0.75), Some(10. / 15.), Some(5. / 15.))
        );
        assert_eq!(
            c,
            row(&format!(
                "\u{1b}[2m[mfb::audit]\u{1b}[0m {OLD} paused_remaining=5"
            ))
        );
        assert_eq!(
            c,
            row(&format!(
                "INFO [ThreadId(1)] mfb::audit [audit.rs:10]: {NEW}"
            ))
        );
        assert_eq!(
            c,
            row(
                r#"{"target":"mfb::audit","fields":{"mfb_audit_schema":2,"outcome":"batch_complete","pipeline":"img","succeeded":3,"skipped":2,"ignored":4,"failed":1,"processed":10,"unprocessed":5,"total":15,"inventory_valid":true}}"#
            )
        );
        let pending_unknown = row(OLD.split_once(" unprocessed").unwrap().0);
        assert_eq!(pending_unknown.processed(), Some(10));
        assert_eq!(
            (
                pending_unknown.inventory(),
                pending_unknown.coverage(),
                pending_unknown.pending_rate()
            ),
            (None, None, None)
        );
        let zero = row(
            "MFB_AUDIT mfb_audit_schema=1 outcome=batch_complete pipeline=batch succeeded=0 skipped=0 ignored=0 failed=0 total=0 unprocessed=0",
        );
        assert_eq!(zero.inventory(), Some(0));
        assert_eq!(
            serde_json::json!([zero.success_rate(), zero.coverage(), zero.pending_rate()]),
            serde_json::json!([null, null, null])
        );
        let untouched = row(
            "MFB_AUDIT mfb_audit_schema=2 outcome=batch_complete pipeline=vid succeeded=0 failed=0 skipped=2 ignored=3 processed=5 unprocessed=0 total=5 inventory_valid=true",
        );
        assert_eq!(
            (
                untouched.attempted(),
                untouched.success_rate(),
                untouched.coverage()
            ),
            (Some(0), None, Some(1.))
        );
    }

    #[test]
    fn missing_unknown_contradictory_and_out_of_range_are_not_complete() {
        for (base, from, to, issue) in [
            (OLD, "schema=1", "schema=3", UnknownSchema),
            (NEW, "mfb_audit_schema=2 ", "", UnknownSchema),
            (OLD, "total=10", "total=15", Invalid),
            (NEW, "total=15", "total=10", Invalid),
            (NEW, "processed=10", "processed=9", Invalid),
            (
                NEW,
                "inventory_valid=true",
                "inventory_valid=false",
                Invalid,
            ),
            (
                NEW,
                "total=15 inventory_valid=true",
                "inventory_valid=false",
                Invalid,
            ),
            (NEW, "inventory_valid=true", "", Incomplete),
            (NEW, "processed=10 ", "", Incomplete),
            (NEW, "unprocessed=5 ", "", Incomplete),
            (NEW, "total=15 ", "", Incomplete),
            (NEW, "skipped=2 ", "", Incomplete),
            (OLD, "ignored=4", "ignored=4 ignored=0", Invalid),
            (OLD, "ignored=4", "ignored=-1", Invalid),
            (OLD, "failed=1", "failed=1.0", Invalid),
            (NEW, "failed=1", "failed=18446744073709551616", Invalid),
        ] {
            assert_eq!(
                normalize_batch_complete(&base.replace(from, to)).unwrap_err(),
                issue,
                "{from} -> {to}"
            );
        }
        for name in ["failed=1", "unprocessed=5"] {
            let field = name.split_once('=').unwrap().0;
            assert_eq!(
                normalize_batch_complete(&OLD.replace(name, &format!("{field}={}", usize::MAX)))
                    .unwrap_err(),
                Invalid
            );
        }
        let invalid_json = r#"{"target":"mfb::audit","fields":{"mfb_audit_schema":2,"outcome":"batch_complete","pipeline":"img","succeeded":3,"succeeded":2}}"#;
        assert_eq!(normalize_batch_complete(invalid_json).unwrap_err(), Invalid);
        for line in [
            "MFB_AUDIT mfb_audit_schema=1 outcome=batch_start pipeline=img file_count=20",
            "MFB_AUDIT mfb_audit_schema=1 outcome=failed pipeline=vid reason=batch_complete",
            "other-target: MFB_AUDIT mfb_audit_schema=1 outcome=batch_complete",
        ] {
            assert!(normalize_batch_complete(line).unwrap().is_none());
        }
    }

    #[test]
    fn identities_distinguish_replicas_independent_work_and_conflicts() {
        let a = Some("runA/img/terminal-1");
        let b = Some("runB/img/terminal-1");
        let independent = summarize_batches([(a, OLD), (b, NEW)]).unwrap();
        let sum = independent.totals().unwrap();
        assert_eq!(
            (independent.complete, sum.processed(), sum.inventory()),
            (2, Some(20), Some(30))
        );
        let copy = summarize_batches([(a, OLD), (a, NEW)]).unwrap();
        assert_eq!((copy.duplicates, copy.totals()), (1, Some(row(NEW))));
        let changed = NEW
            .replace("ignored=4", "ignored=3")
            .replace("skipped=2", "skipped=3");
        for lines in [[OLD, NEW, &changed], [&changed, OLD, NEW]] {
            let conflict = summarize_batches(lines.map(|s| (a, s))).unwrap();
            assert_eq!(
                (conflict.conflicts, conflict.subtotal, conflict.totals()),
                (1, None, None)
            );
        }
        let ambiguous = summarize_batches([(None, OLD), (None, NEW)]).unwrap();
        assert_eq!((ambiguous.ambiguous, ambiguous.totals()), (2, None));
        let partial =
            summarize_batches([(a, OLD.split_once(" unprocessed").unwrap().0), (b, NEW)]).unwrap();
        assert_eq!(
            (partial.complete, partial.incomplete, partial.totals()),
            (1, 1, None)
        );
        assert_eq!(partial.subtotal.unwrap().processed(), Some(20));
        assert_eq!(partial.subtotal.unwrap().inventory(), None);
    }

    #[test]
    fn aggregate_uses_weighted_denominators_and_checked_counts() {
        let extra = "MFB_AUDIT mfb_audit_schema=1 outcome=batch_complete pipeline=vid succeeded=1 skipped=0 ignored=0 failed=0 total=1 unprocessed=0";
        let combined = summarize_batches([(Some("a"), OLD), (Some("b"), extra)])
            .unwrap()
            .totals()
            .unwrap();
        assert!((combined.success_rate().unwrap() - 0.8).abs() < f64::EPSILON);
        assert_eq!(combined.coverage(), Some(11. / 16.));
        let huge = extra.replace("unprocessed=0", &format!("unprocessed={}", usize::MAX - 1));
        assert_eq!(
            summarize_batches([(Some("a"), huge.as_str()), (Some("b"), extra)]).unwrap_err(),
            Invalid
        );
        let bad = NEW.replace("total=15", "total=10");
        let unknown = OLD.replace("schema=1", "schema=4");
        let mixed = summarize_batches([(Some("a"), OLD), (Some("b"), &bad), (Some("c"), &unknown)])
            .unwrap();
        assert_eq!(
            (mixed.invalid, mixed.unknown, mixed.subtotal, mixed.totals()),
            (1, 1, Some(row(OLD)), None)
        );
        let partial = OLD.split_once(" unprocessed").unwrap().0;
        assert_eq!(
            summarize_batches([(Some("b"), partial), (Some("a"), &huge)]).unwrap_err(),
            Invalid
        );
    }
}
