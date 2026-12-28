//! Bounded, diagnostic-only observations from one planned, single-input worker.
//! No paths, encoder messages, extra encodes or metric passes.
use serde_json::{Value, json};
use std::io::Write;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

pub const PREFIX: &str = "PEMIA_CANDIDATES=";
pub const MAX_BYTES: usize = 256 * 1024;
const LIMIT: usize = 512;
static ACTIVE: OnceLock<Mutex<Trace>> = OnceLock::new();

#[derive(Default)]
struct Trace {
    count: u64,
    rows: Vec<Value>,
    source_bytes: Option<u64>,
    no_candidate: bool,
}

#[derive(Default, Copy, Clone, Debug, PartialEq, Eq)]
pub struct Id(u64);

impl Trace {
    fn record(&mut self, mut row: Value) -> Id {
        self.count += 1;
        row["n"] = self.count.into();
        if self.rows.len() == LIMIT {
            // Preserve the selected trial even when a long tail of retries fills the buffer.
            self.rows.remove(usize::from(self.rows[0]["w"] == true));
        }
        self.rows.push(row);
        Id(self.count)
    }

    fn patch(&mut self, id: Id, f: impl FnOnce(&mut Value)) {
        if let Some(row) = self.rows.iter_mut().rev().find(|r| r["n"] == id.0) {
            f(row);
        }
    }

    fn select(&mut self, id: Id, reason: &str) {
        if !self.rows.iter().any(|r| r["n"] == id.0) {
            return;
        }
        self.no_candidate = false;
        for row in &mut self.rows {
            if row["n"] == id.0 {
                row["w"] = true.into();
                row["r"] = reason.into();
            } else if row["w"] == true {
                row["w"] = false.into();
                row["r"] = "superseded".into();
            }
        }
    }

    fn payload(&self) -> Value {
        let mut value = json!({"v": 1, "rows": self.rows, "omitted": self.count - self.rows.len() as u64, "source": self.source_bytes});
        if self.no_candidate {
            value["no_candidate"] = true.into();
        }
        value
    }
}

/// Only the worker's confirmed skip can turn this observation into a history outcome.
pub fn no_candidate() {
    if let Some(mut trace) = ACTIVE.get().and_then(|m| m.lock().ok()) {
        trace.no_candidate = true;
        for row in &mut trace.rows {
            if row["w"] == true {
                row["w"] = false.into();
                row["r"] = "quality_failed".into();
            }
        }
    }
}

pub fn source_payload(bytes: u64) {
    if let Some(mut trace) = ACTIVE.get().and_then(|m| m.lock().ok()) {
        trace.source_bytes = Some(bytes);
    }
}

#[must_use]
pub struct Capture;

pub fn capture() -> Option<Capture> {
    if std::env::var_os("PEMIA_CANDIDATE_TRACE").as_deref() != Some("1".as_ref())
        || std::env::var_os("MFB_INVOCATION_ID").is_none()
    {
        return None;
    }
    ACTIVE.set(Mutex::default()).ok().map(|()| Capture)
}

impl Drop for Capture {
    fn drop(&mut self) {
        if let Some(trace) = ACTIVE.get().and_then(|m| m.lock().ok())
            && !trace.rows.is_empty()
        {
            let _ = writeln!(std::io::stdout().lock(), "{PREFIX}{}", trace.payload());
        }
    }
}

#[derive(Default)]
pub struct Scores {
    pub ssim: Option<f64>,
    pub ms_ssim: Option<f64>,
    pub vmaf: Option<f64>,
    pub psnr_u: Option<f64>,
    pub psnr_v: Option<f64>,
    pub cambi: Option<f64>,
    pub cambi_source: Option<f64>,
    pub cambi_added: Option<f64>,
    pub similarity: Option<f64>,
    pub vmaf_min: Option<f64>,
    pub psnr_u_min: Option<f64>,
    pub psnr_v_min: Option<f64>,
    pub cambi_max: Option<f64>,
    pub similarity_min: Option<f64>,
    pub luma_min: Option<f64>,
    pub pixel_changes: Option<f64>,
    pub pixel_count: Option<f64>,
    pub max_delta: Option<f64>,
    pub vmaf_harmonic: Option<f64>,
    pub peer: Option<f64>,
    pub bias_r: Option<f64>,
    pub bias_g: Option<f64>,
    pub bias_b: Option<f64>,
    pub delta_p95: Option<f64>,
    pub local_change: Option<f64>,
    pub delta_e76: Option<f64>,
    pub color_samples: Option<f64>,
    pub edge_loss: Option<f64>,
    pub ramp_breaks: Option<f64>,
    pub checked_frames: Option<f64>,
    pub worst_frame: Option<f64>,
    pub frame_p95: Option<f64>,
    pub frame_peak: Option<f64>,
    pub bias_y: Option<f64>,
    pub bias_u: Option<f64>,
    pub bias_v: Option<f64>,
    pub vid_edge_loss: Option<f64>,
    pub full_scan: Option<f64>,
    pub tile_bias: Option<f64>,
    pub tile_loss: Option<f64>,
    pub tile_steps: Option<f64>,
    pub bias_limit: Option<f64>,
    pub loss_limit: Option<f64>,
    pub steps_limit: Option<f64>,
    pub patch_bias: Option<f64>,
    pub patch_limit: Option<f64>,
    pub plane_bias: Option<f64>,
    pub detail_drop: Option<f64>,
    pub defect_frame: Option<f64>,
}

impl Scores {
    const fn fields(self) -> [(&'static str, Option<f64>); 49] {
        [
            ("ssim", self.ssim),
            ("ms_ssim", self.ms_ssim),
            ("vmaf", self.vmaf),
            ("psnr_u", self.psnr_u),
            ("psnr_v", self.psnr_v),
            ("cambi", self.cambi),
            ("cambi_source", self.cambi_source),
            ("cambi_added", self.cambi_added),
            ("similarity", self.similarity),
            ("vmaf_min", self.vmaf_min),
            ("psnr_u_min", self.psnr_u_min),
            ("psnr_v_min", self.psnr_v_min),
            ("cambi_max", self.cambi_max),
            ("similarity_min", self.similarity_min),
            ("luma_min", self.luma_min),
            ("pixel_changes", self.pixel_changes),
            ("pixel_count", self.pixel_count),
            ("max_delta", self.max_delta),
            ("vmaf_harmonic", self.vmaf_harmonic),
            ("peer", self.peer),
            ("bias_r", self.bias_r),
            ("bias_g", self.bias_g),
            ("bias_b", self.bias_b),
            ("delta_p95", self.delta_p95),
            ("local_change", self.local_change),
            ("delta_e76", self.delta_e76),
            ("color_samples", self.color_samples),
            ("edge_loss", self.edge_loss),
            ("ramp_breaks", self.ramp_breaks),
            ("checked_frames", self.checked_frames),
            ("worst_frame", self.worst_frame),
            ("frame_p95", self.frame_p95),
            ("frame_peak", self.frame_peak),
            ("bias_y", self.bias_y),
            ("bias_u", self.bias_u),
            ("bias_v", self.bias_v),
            ("vid_edge_loss", self.vid_edge_loss),
            ("full_scan", self.full_scan),
            ("tile_bias", self.tile_bias),
            ("tile_loss", self.tile_loss),
            ("tile_steps", self.tile_steps),
            ("bias_limit", self.bias_limit),
            ("loss_limit", self.loss_limit),
            ("steps_limit", self.steps_limit),
            ("patch_bias", self.patch_bias),
            ("patch_limit", self.patch_limit),
            ("plane_bias", self.plane_bias),
            ("detail_drop", self.detail_drop),
            ("defect_frame", self.defect_frame),
        ]
    }

    fn merge(self, row: &mut Value) {
        for (key, value) in self.fields() {
            if let Some(value) = value.filter(|v| v.is_finite()) {
                row[key] = value.into();
            }
        }
    }
}

#[must_use]
pub fn selected() -> Id {
    ACTIVE
        .get()
        .and_then(|m| m.lock().ok())
        .and_then(|trace| {
            trace
                .rows
                .iter()
                .find(|row| row["w"] == true)?
                .get("n")?
                .as_u64()
                .map(Id)
        })
        .unwrap_or_default()
}

impl Id {
    pub(crate) fn ordinal(self) -> Option<f64> {
        (self.0 != 0).then(|| crate::numeric_cast::u64_to_f64(self.0))
    }

    pub fn proof(self, proof: &str) {
        if let Some(mut trace) = ACTIVE.get().and_then(|m| m.lock().ok()) {
            trace.patch(self, |row| row["proof"] = proof.into());
        }
    }

    pub fn clear_scores(self) {
        if let Some(mut trace) = ACTIVE.get().and_then(|m| m.lock().ok()) {
            trace.patch(self, |row| {
                if let Some(fields) = row.as_object_mut() {
                    for (key, _) in Scores::default().fields() {
                        fields.remove(key);
                    }
                }
            });
        }
    }

    pub fn size_if_missing(self, bytes: u64, unit: &str) {
        if let Some(mut trace) = ACTIVE.get().and_then(|m| m.lock().ok()) {
            trace.patch(self, |row| {
                if row.get("b").is_none() {
                    row["b"] = bytes.into();
                    row["u"] = unit.into();
                }
            });
        }
    }

    pub fn score(self, scores: Scores) {
        if let Some(mut trace) = ACTIVE.get().and_then(|m| m.lock().ok()) {
            trace.patch(self, |row| scores.merge(row));
        }
    }

    pub fn reason(self, reason: &str) {
        if let Some(mut trace) = ACTIVE.get().and_then(|m| m.lock().ok()) {
            trace.patch(self, |row| {
                row["r"] = reason.into();
                row["w"] = false.into();
            });
        }
    }

    pub fn select(self, reason: &str) {
        if let Some(mut trace) = ACTIVE.get().and_then(|m| m.lock().ok()) {
            trace.select(self, reason);
        }
    }
}

#[must_use]
pub struct Trial(Option<(Instant, Value)>);

impl Trial {
    pub fn new(codec: &str, phase: &str) -> Self {
        Self::new_at(codec, phase, Instant::now())
    }

    pub fn new_at(codec: &str, phase: &str, started: Instant) -> Self {
        Self(
            ACTIVE
                .get()
                .map(|_| (started, json!({"c":codec, "p":phase}))),
        )
    }

    fn param(mut self, key: &str, value: impl Into<Value>) -> Self {
        if let Some((_, row)) = &mut self.0 {
            row[key] = value.into();
        }
        self
    }

    pub fn preset(self, v: &str) -> Self {
        self.param("preset", v)
    }
    pub fn effort(self, v: u8) -> Self {
        self.param("e", v)
    }
    pub fn quality(self, v: u8) -> Self {
        self.param("q", v)
    }
    pub fn speed(self, v: u8) -> Self {
        self.param("s", v)
    }
    pub fn distance(self, v: f32) -> Self {
        self.param("d", v)
    }
    pub fn crf(self, v: f32) -> Self {
        self.param("crf", v)
    }
    pub fn gpu_q(self, v: u32) -> Self {
        self.param("g", v)
    }

    #[must_use]
    pub fn finish(mut self, bytes: Option<u64>, unit: &str, reason: &str) -> Id {
        self.record(bytes, unit, reason)
    }

    fn record(&mut self, bytes: Option<u64>, unit: &str, reason: &str) -> Id {
        let Some((started, mut row)) = self.0.take() else {
            return Id::default();
        };
        row["ms"] = u64::try_from(started.elapsed().as_nanos().div_ceil(1_000_000))
            .unwrap_or(u64::MAX)
            .into();
        row["r"] = reason.into();
        row["u"] = unit.into();
        if let Some(bytes) = bytes {
            row["b"] = bytes.into();
        }
        ACTIVE
            .get()
            .and_then(|m| m.lock().ok())
            .map_or_else(Id::default, |mut t| t.record(row))
    }
}

impl Drop for Trial {
    fn drop(&mut self) {
        self.record(None, "payload", "encode_failed");
    }
}

fn valid_row(row: &Value) -> bool {
    let Some(fields) = row.as_object() else {
        return false;
    };
    ["n", "c", "p", "ms", "u", "r"]
        .iter()
        .all(|k| fields.contains_key(*k))
        && fields.iter().all(|(k, v)| match k.as_str() {
            "n" | "ms" | "b" => v.is_u64(),
            "w" => v.is_boolean(),
            "proof" => matches!(v.as_str(), Some("jpeg" | "pixels" | "frames" | "bounded")),
            "e" | "s" | "q" | "g" => v.as_u64().is_some_and(|n| n <= 255),
            "d" | "crf" => v
                .as_f64()
                .is_some_and(|n| n.is_finite() && n.abs() <= 100.0),
            "c" => matches!(v.as_str(), Some("jxl" | "avif" | "hevc" | "av1" | "h264")),
            "p" => matches!(
                v.as_str(),
                Some(
                    "jpeg"
                        | "pixel"
                        | "distance"
                        | "avif"
                        | "gpu"
                        | "probe"
                        | "final"
                        | "retry"
                        | "gradient_aq"
                        | "texture_aq"
                        | "ramp_aq"
                        | "lossless"
                        | "sample"
                        | "reuse"
                )
            ),
            "u" => matches!(v.as_str(), Some("file" | "payload")),
            "r" => matches!(
                v.as_str(),
                Some(
                    "tested"
                        | "fits"
                        | "oversize"
                        | "encode_failed"
                        | "quality_failed"
                        | "sample_limit"
                        | "color_shift"
                        | "detail_loss"
                        | "ramp_steps"
                        | "temporal_change"
                        | "banding"
                        | "verification_failed"
                        | "superseded"
                        | "highest_quality"
                        | "smallest"
                        | "lossless"
                        | "no_saving"
                        | "larger"
                        | "tie_higher_effort"
                        | "contour"
                        | "screened"
                        | "lower_quality"
                        | "vmaf_low"
                        | "chroma_low"
                        | "ssim_low"
                        | "metrics_missing"
                        | "measured_better"
                        | "measured_tie"
                        | "measured_fallback"
                        | "measured_lower"
                        | "added_banding"
                        | "vmaf_dips"
                        | "peer_low"
                        | "peer_pass"
                        | "tradeoff"
                        | "tradeoff_lower"
                )
            ),
            "preset" => matches!(
                v.as_str(),
                Some(
                    "ultrafast"
                        | "superfast"
                        | "veryfast"
                        | "faster"
                        | "fast"
                        | "medium"
                        | "slow"
                        | "slower"
                        | "veryslow"
                        | "0"
                        | "2"
                        | "4"
                        | "6"
                        | "hevc_videotoolbox"
                        | "av1_videotoolbox"
                        | "hevc_nvenc"
                        | "av1_nvenc"
                        | "hevc_qsv"
                        | "av1_qsv"
                        | "hevc_amf"
                        | "av1_amf"
                        | "hevc_vaapi"
                        | "av1_vaapi"
                        | "h264_videotoolbox"
                        | "h264_nvenc"
                        | "h264_qsv"
                        | "h264_amf"
                        | "h264_vaapi"
                )
            ),
            _ => {
                Scores::default().fields().iter().any(|(key, _)| k == key)
                    && v.as_f64().is_some_and(f64::is_finite)
            }
        })
}

/// Accept only known observations. The launcher supplies the independent processor outcome.
#[must_use]
pub fn for_history(payload: &str, route: &str) -> Option<String> {
    if payload.len() > MAX_BYTES
        || !matches!(
            route,
            "original" | "encoded" | "ignored" | "skipped" | "failed" | "unconfirmed"
        )
    {
        return None;
    }
    let mut value: Value = serde_json::from_str(payload).ok()?;
    let rejected = match value.as_object_mut()?.remove("no_candidate") {
        None => false,
        Some(Value::Bool(true)) => true,
        _ => return None,
    };
    let rows = value["rows"].as_array()?;
    let total = value["omitted"].as_u64()?.checked_add(rows.len() as u64)?;
    let source = value.get("source")?;
    if value.as_object()?.len() != 4
        || (!source.is_null() && !source.is_u64())
        || value["v"] != 1
        || rows.is_empty()
        || rows.len() > LIMIT
    {
        return None;
    }
    let mut previous = 0;
    let mut selected = false;
    for row in rows {
        let n = row["n"].as_u64()?;
        let winner = row["w"] == true;
        if n <= previous || n > total || !valid_row(row) || (winner && selected) {
            return None;
        }
        previous = n;
        selected |= winner;
    }
    if selected {
        for row in value["rows"].as_array_mut()? {
            if row["w"] != true
                && row["r"] == "fits"
                && matches!(row["c"].as_str(), Some("hevc" | "av1" | "h264"))
            {
                row["r"] = "superseded".into();
            }
        }
    }
    value["route"] = if rejected && !selected && route == "skipped" {
        "no_candidate"
    } else {
        route
    }
    .into();
    let result = value.to_string();
    (result.len() <= MAX_BYTES).then_some(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_trace_keeps_winner_and_merges_only_measured_scores() {
        let mut t = Trace::default();
        let row =
            json!({"c":"hevc","p":"probe","ms":4,"u":"payload","b":654,"r":"fits","crf":17.25});
        let first = t.record(row.clone());
        t.select(first, "highest_quality");
        for _ in 0..=LIMIT {
            t.record(row.clone());
        }
        assert_eq!(t.rows.len(), LIMIT);
        assert_eq!(t.rows[0]["w"], true);
        let last = Id(t.count);
        t.select(last, "smallest");
        t.patch(last, |r| {
            Scores {
                ssim: Some(0.982),
                cambi: Some(f64::NAN),
                ..Scores::default()
            }
            .merge(r);
            Scores {
                vmaf: Some(95.0),
                ..Scores::default()
            }
            .merge(r);
        });
        let s = for_history(&t.payload().to_string(), "skipped").unwrap();
        let v: Value = serde_json::from_str(&s).unwrap();
        assert_eq!(v["omitted"], 2);
        assert_eq!(v["route"], "skipped");
        assert_eq!(v["rows"][0]["r"], "superseded");
        let selected = &v["rows"][LIMIT - 1];
        assert_eq!(selected["ssim"], 0.982);
        assert_eq!(selected["vmaf"], 95.0);
        assert!(selected.get("cambi").is_none());
        assert_eq!(selected["w"], true);
    }

    #[test]
    fn measured_rejection_never_overrides_worker_failure_or_missing_receipt() {
        let mut t = Trace {
            no_candidate: true,
            ..Default::default()
        };
        t.record(json!({"c":"jxl","p":"distance","ms":4,"u":"payload","r":"sample_limit","max_delta":2,"bias_b":-0.9}));
        let route = |t: &Trace, outcome| {
            let record = for_history(&t.payload().to_string(), outcome).unwrap();
            serde_json::from_str::<Value>(&record).unwrap()["route"].clone()
        };
        assert_eq!(route(&t, "skipped"), "no_candidate");
        for status in ["failed", "unconfirmed", "ignored", "original", "encoded"] {
            assert_eq!(route(&t, status), status);
        }
        t.select(Id(1), "highest_quality");
        assert_eq!(route(&t, "skipped"), "skipped");
    }

    #[test]
    fn reject_private_strings_duplicates_and_conflicting_winners() {
        let mut t = Trace::default();
        let row = json!({"c":"jxl","p":"pixel","ms":1,"u":"payload","r":"tested","w":true});
        t.record(row.clone());
        t.record(row);
        assert!(for_history(&t.payload().to_string(), "encoded").is_none());
        t.rows[1]["w"] = false.into();
        t.rows[1]["n"] = 1.into();
        assert!(for_history(&t.payload().to_string(), "encoded").is_none());
        t.rows[1]["n"] = 2.into();
        for key in ["preset", "r", "path", "ms"] {
            let mut injected = t.payload();
            injected["rows"][0][key] = "/private/test".into();
            assert!(for_history(&injected.to_string(), "encoded").is_none());
        }
    }
}
