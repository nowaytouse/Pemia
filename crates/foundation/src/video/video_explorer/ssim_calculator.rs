//! MS-SSIM quality metric calculations (multi-scale, YUV channel-wise)
//!
//! Primary entry: `calculate_ms_ssim_yuv` (used by `gpu_coarse_search` Phase
//! 3). `calculate_ms_ssim` is single-channel luma with standalone-vmaf fallback
//! for other callers.

use crate::builder_base::ToolBuilder;
use std::path::Path;

mod small;
mod temporal;

pub(super) use temporal::{final_quality_pair, spatial_check};

// An empty model avoids computing the default VMAF score alongside a standalone feature.
const LIBVMAF_FEATURE_ONLY: &str = "libvmaf=model=:feature=name=";

// libvmaf opens log_path as a file. Windows has no /dev/stdout.
// Use a relative basename, just as the full-frame temporal audit does, so
// neither the drive letter nor a user path enters the FFmpeg filter graph.
#[cfg(windows)]
const METRIC_LOG: &str = "vmaf.json";
#[cfg(not(windows))]
const METRIC_LOG: &str = "/dev/stdout";

fn metric_output(command: &mut std::process::Command) -> std::io::Result<std::process::Output> {
    #[cfg(windows)]
    {
        use std::io::Read;
        let dir = crate::media_conversion_gate::private_media_tempdir("pemia-vmaf-")?;
        let mut result = command.current_dir(dir.path()).output()?;
        if result.status.success() {
            if !result.stdout.is_empty() {
                return Err(std::io::Error::other("Unexpected output from null muxer"));
            }
            let mut report =
                crate::metadata::open_without_named_streams(&dir.path().join(METRIC_LOG))?;
            report.read_to_end(&mut result.stdout)?;
        }
        Ok(result)
    }
    #[cfg(not(windows))]
    command.output()
}

fn measure_report(inputs: &[&Path], filter: &str) -> std::io::Result<std::process::Output> {
    let mut builder = crate::ffmpeg_builder::FfmpegBuilder::new();
    builder.arg("-xerror").arg("-nostats");
    for path in inputs {
        #[cfg(windows)]
        let path = std::path::absolute(path)?;
        builder.input(path);
    }
    let mut command = builder
        .arg("-filter_complex")
        .arg(filter)
        .arg("-f")
        .arg("null")
        .arg("-an")
        .output_pipe()
        .build();
    metric_output(&mut command)
}

// Only the metric branches use frame numbers. The full, unsampled interleave
// checks both frame counts and delivery verifies the original presentation clocks.
pub(super) const FRAME_INDEX: &str = "settb=1/1,setpts=N";

fn sample_by_index(rate: usize) -> String {
    if rate > 1 {
        format!("select='not(mod(n\\,{rate}))',{FRAME_INDEX}")
    } else {
        FRAME_INDEX.to_owned()
    }
}

fn common_even_metric_dimensions(
    input_width: u32,
    input_height: u32,
    output_width: u32,
    output_height: u32,
) -> Option<(u32, u32)> {
    let target_width = input_width.min(output_width);
    let target_height = input_height.min(output_height);
    let (target_width, target_height, _) =
        crate::video::ensure_even_dimensions(target_width, target_height);

    if target_width == 0 || target_height == 0 {
        return None;
    }

    Some((target_width, target_height))
}

fn resolve_common_metric_dimensions(input: &Path, output: &Path) -> anyhow::Result<(u32, u32)> {
    let (input_width, input_height) = crate::conversion::get_input_dimensions(input)
        .map_err(|err| anyhow::anyhow!("reference dimensions for quality metric: {err}"))?;
    let (output_width, output_height) = crate::conversion::get_input_dimensions(output)
        .map_err(|err| anyhow::anyhow!("distorted dimensions for quality metric: {err}"))?;

    common_even_metric_dimensions(input_width, input_height, output_width, output_height)
        .ok_or_else(|| anyhow::anyhow!("metric dimensions collapsed to zero after even rounding"))
}

/// `max_duration_min`: skip MS-SSIM when video longer than this (e.g. 5.0
/// normal, 25.0 ultimate).
///
/// Policy skips (GIF, short plane, over-duration limit) return `Ok(None)`. Probe or compute
/// failures return `Err`.
// Rationale: This function handles complex, sequential initialization or
// business logic where further fragmentation would hinder readability and
// maintainability.
pub fn calculate_ms_ssim_yuv(
    input: &Path,
    output: &Path,
    max_duration_min: f64,
) -> anyhow::Result<Option<(f64, f64, f64, f64)>> {
    use chrono::Local;

    if crate::image::format_detect::detect_true_format(input)?
        == crate::image::format_detect::FormatKind::Gif
    {
        crate::log_hint!(
            crate::infra::static_logs::messages::LABEL_MS_SSIM,
            "GIF format: skipping MS-SSIM (libvmaf incompatible), caller will use SSIM-All."
        );
        return Ok(None);
    }

    let duration = super::stream_analysis::get_video_duration(input)?;
    let duration_min = duration / 60.0_f64;

    // Caller sets max_duration_min (e.g. 5 min normal, 25 min ultimate) to control
    // skip threshold.
    let (sample_rate, should_calculate) =
        if duration_min <= crate::constants::QUALITY_ANALYSIS_SHORT_DURATION_MIN {
            (crate::constants::QUALITY_ANALYSIS_SAMPLE_RATE_SHORT, true)
        } else if duration_min <= max_duration_min {
            (crate::constants::QUALITY_ANALYSIS_SAMPLE_RATE_LONG, true)
        } else {
            (0, false)
        };

    if !should_calculate {
        crate::log_detail!(crate::infra::static_logs::messages::MSG_SSIM_FAST_MODE);
        return Ok(None);
    }

    let start_ts = Local::now().format("%Y-%m-%d %H:%M:%S");
    crate::log_detail!(crate::infra::static_logs::messages::MSG_MS_SSIM_INIT);
    crate::log_detail!(&format!("   Start time: {start_ts}"));
    crate::log_detail!(&format!(
        "   Input context: {duration:.1}s ({duration_min:.1}min) video stream"
    ));

    if sample_rate > 1 {
        let sample_rate_u32 = crate::numeric_cast::usize_to_u32_strict(sample_rate, "sample_rate")
            .ok_or_else(|| anyhow::anyhow!("sample_rate overflow for MS-SSIM"))?;
        let estimated_time = crate::numeric_cast::f64_to_u64_strict(
            duration / f64::from(sample_rate_u32) * 3.0,
            "estimated_time",
        )
        .ok_or_else(|| anyhow::anyhow!("estimated_time overflow for MS-SSIM"))?;
        crate::log_detail!(&format!(
            "   Temporal Sampling: 1/{sample_rate} frames active (Estimated forensic window: \
             {estimated_time}s)"
        ));
    } else {
        let estimated_time =
            crate::numeric_cast::f64_to_u64_strict(duration * 3.0, "estimated_time")
                .ok_or_else(|| anyhow::anyhow!("estimated_time overflow for MS-SSIM"))?;
        crate::log_detail!(&format!(
            "   Exhaustive Analysis: Processing all frames (Estimated forensic window: \
             {estimated_time}s)"
        ));
    }
    let (target_width, target_height) = resolve_common_metric_dimensions(input, output)?;

    measure_ms_ssim_planes(target_width, target_height, |channel| {
        calculate_ms_ssim_channel_sampled(
            input,
            output,
            channel,
            sample_rate,
            target_width,
            target_height,
        )
    })
}

fn measure_ms_ssim_planes(
    target_width: u32,
    target_height: u32,
    measure: impl Fn(&str) -> Option<f64> + Sync,
) -> anyhow::Result<Option<(f64, f64, f64, f64)>> {
    use chrono::Local;
    use std::thread;

    let short_side = target_width.min(target_height);
    if short_side < crate::constants::MS_SSIM_MIN_PLANE_DIM {
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_MS_SSIM,
            &format!(
                "{target_width}x{target_height} below minimum multi-scale dimensions. Using all-channel SSIM"
            )
        );
        return Ok(None);
    }

    let start_time = std::time::Instant::now();
    let (y, u_ms_ssim, v_ms_ssim) = if short_side < crate::constants::MS_SSIM_CHROMA_MIN_DIM {
        // Chroma is half resolution in 4:2:0. SSIM-All still measures all planes.
        crate::log_detail!(&format!(
            "MS-SSIM on Y only at {target_width}x{target_height}: chroma planes too small for multi-scale scoring"
        ));
        (measure("y"), None, None)
    } else {
        crate::log_detail!(&format!(
            "MS-SSIM on Y, U and V at {target_width}x{target_height}"
        ));
        thread::scope(|scope| {
            let u = scope.spawn(|| measure("u"));
            let v = scope.spawn(|| measure("v"));
            (
                measure("y"),
                u.join().ok().flatten(),
                v.join().ok().flatten(),
            )
        })
    };
    let y_ms_ssim = y.ok_or_else(|| anyhow::anyhow!("Y channel MS-SSIM calculation failed"))?;
    anyhow::ensure!(
        short_side < crate::constants::MS_SSIM_CHROMA_MIN_DIM
            || (u_ms_ssim.is_some() && v_ms_ssim.is_some()),
        "Chroma MS-SSIM calculation failed"
    );

    crate::log_stat!(
        crate::infra::static_logs::messages::LABEL_MS_SSIM_AUDIT,
        format!("Y-channel score: {:.4}", y_ms_ssim)
    );
    if let Some(u) = u_ms_ssim {
        crate::log_stat!(
            crate::infra::static_logs::messages::LABEL_CHROMA_AUDIT,
            format!("U-channel score: {:.4}", u)
        );
    }
    if let Some(v) = v_ms_ssim {
        crate::log_stat!(
            crate::infra::static_logs::messages::LABEL_CHROMA_AUDIT,
            format!("V-channel score: {:.4}", v)
        );
    }

    let elapsed = start_time.elapsed().as_secs();
    let end_time = Local::now().format("%Y-%m-%d %H:%M:%S");
    crate::log_detail!(&format!(
        "   MS-SSIM Structural Audit: Completed in {elapsed}s (End: {end_time} - Precision Level \
         3)"
    ));

    let Some(sealed) =
        crate::video_explorer::precision::seal_ms_ssim_yuv_bundle(y_ms_ssim, u_ms_ssim, v_ms_ssim)
    else {
        anyhow::bail!(
            "MS-SSIM YUV bundle rejected (Y={y_ms_ssim:.6}, U={u_ms_ssim:?}, V={v_ms_ssim:?})"
        );
    };

    Ok(Some(sealed))
}

fn calculate_ms_ssim_channel_sampled(
    input: &Path,
    output: &Path,
    channel: &str,
    sample_rate: usize,
    target_width: u32,
    target_height: u32,
) -> Option<f64> {
    let sample_filter = sample_by_index(sample_rate);

    // For HDR content, we need to convert to 8-bit for libvmaf compatibility
    // libvmaf's MS-SSIM feature may not support 10-bit input properly
    // Note: This means we lose some HDR information, but it's better than failing
    let filter = format!(
        "[0:v]{sample_filter},scale={target_width}:{target_height}:flags=bicubic,format=yuv420p,\
         extractplanes={channel}[c0];[1:v]{sample_filter},scale={target_width}:{target_height}:\
         flags=bicubic,format=yuv420p,extractplanes={channel}[c1];\
         [c1][c0]{LIBVMAF_FEATURE_ONLY}float_ms_ssim:shortest=1:log_fmt=json:log_path={METRIC_LOG}",
    );

    let result = measure_report(&[input, output], &filter);

    match result {
        Ok(out) => {
            if out.status.success() {
                return parse_ms_ssim_from_json(&String::from_utf8_lossy(&out.stdout));
            }
            let stderr = String::from_utf8_lossy(&out.stderr);
            crate::log_failure!(
                crate::infra::static_logs::messages::LABEL_MS_SSIM,
                &format!("Channel {} MS-SSIM failed!", channel.to_uppercase())
            );

            if stderr.contains("No such filter: 'libvmaf'") {
                crate::log_detail!(crate::infra::static_logs::messages::MSG_SSIM_VMAF_MISSING);
                crate::log_detail!(
                    "         Fix: brew install homebrew-ffmpeg/ffmpeg/ffmpeg --with-libvmaf"
                );
            } else if stderr.contains("Invalid pixel format")
                || stderr.contains("Discarding mismatched")
            {
                crate::log_detail!(crate::infra::static_logs::messages::MSG_SSIM_PIX_FMT_ERR);
                crate::log_detail!(
                    &crate::infra::static_logs::messages::MSG_SSIM_INPUT_DISPLAY
                        .replace("{}", &input.display().to_string())
                );
            } else {
                let error_lines: Vec<&str> = stderr
                    .lines()
                    .filter(|l| {
                        (l.contains("Error") || l.contains("error") || l.contains("failed"))
                            && !l.contains("Last message repeated")
                    })
                    .take(3)
                    .collect();
                if !error_lines.is_empty() {
                    crate::log_detail!(
                        &crate::infra::static_logs::messages::MSG_SSIM_ERR_LINES
                            .replace("{}", &error_lines.join(" | "))
                    );
                }
            }
        }
        Err(e) => {
            crate::log_failure!(
                crate::infra::static_logs::messages::LABEL_MS_SSIM,
                &format!("Channel {} command failed: {e}", channel.to_uppercase())
            );
        }
    }
    None
}

pub fn calculate_ms_ssim(input: &Path, output: &Path) -> anyhow::Result<Option<f64>> {
    match crate::ffprobe::probe_stream_properties(input) {
        Ok(info) if info.width < 64 || info.height < 64 => return Ok(None),
        Ok(_) => {}
        Err(err) => {
            crate::media_conversion_gate::explore_ssim_metric_degraded_audit(
                "explore_ssim_audit",
                format!(
                    "Failed to probe input for single-channel MS-SSIM {}: {err}",
                    input.display()
                ),
            );
            return Err(anyhow::anyhow!(
                "Failed to probe input for single-channel MS-SSIM {}: {err}",
                input.display()
            ));
        }
    }

    crate::log_detail!(
        "Initiating single-channel MS-SSIM (Multi-Scale Structural Similarity) audit..."
    );

    let (target_width, target_height) = resolve_common_metric_dimensions(input, output)?;

    // Always use 8-bit yuv420p for libvmaf compatibility
    // libvmaf's MS-SSIM feature works best with 8-bit input
    let filter = format!(
        "[0:v]{FRAME_INDEX},scale={target_width}:{target_height}:flags=bicubic,format=yuv420p[ref];\
             [1:v]{FRAME_INDEX},scale={target_width}:{target_height}:flags=bicubic,format=yuv420p[dis];\
             [dis][ref]{LIBVMAF_FEATURE_ONLY}float_ms_ssim:shortest=1:log_fmt=json:log_path={METRIC_LOG}",
    );
    let result = measure_report(&[input, output], &filter);

    match result {
        Ok(out) => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            if out.status.success()
                && let Some(ms_ssim) = parse_ms_ssim_from_json(&stdout)
            {
                crate::log_stat!(
                    crate::infra::static_logs::messages::LABEL_MS_SSIM_AUDIT,
                    format!("Composite score: {ms_ssim:.4}")
                );
                return Ok(Some(ms_ssim));
            }

            if out.status.success()
                && let Some(ms_ssim) = parse_ms_ssim_from_legacy(&stderr)
            {
                crate::log_detail!(
                    &crate::infra::static_logs::messages::MSG_SSIM_SCORE
                        .replace("{}", &format!("{ms_ssim:.4}"))
                );
                return Ok(Some(ms_ssim));
            }

            // No parseable score found
            if out.status.success() {
                crate::media_conversion_gate::explore_ssim_metric_degraded_audit(
                    "explore_ssim_audit",
                    "MS-SSIM calculated but failed to parse score",
                );
            } else {
                crate::log_failure!(
                    crate::infra::static_logs::messages::LABEL_MS_SSIM,
                    "ffmpeg libvmaf MS-SSIM failed"
                );
                crate::log_detail!(
                    "   Forensic: Primary metric failed; attempting standalone VMAF-bin \
                     structural recovery..."
                );

                if crate::vmaf_standalone::is_vmaf_available() {
                    match crate::vmaf_standalone::calculate_ms_ssim_standalone(input, output) {
                        Ok(score) => {
                            crate::log_detail!(
                                &crate::infra::static_logs::messages::MSG_SSIM_VMAF_SCORE
                                    .replace("{}", &format!("{score:.4}"))
                            );
                            return Ok(Some(score));
                        }
                        Err(e) => {
                            crate::media_conversion_gate::explore_ssim_metric_degraded_audit(
                                "explore_ssim_audit",
                                format!("Standalone vmaf also failed: {e}"),
                            );
                        }
                    }
                }
            }
        }
        Err(e) => {
            crate::log_failure!(
                crate::infra::static_logs::messages::LABEL_MS_SSIM,
                &format!("ffmpeg MS-SSIM failed: {e}")
            );
            return Err(anyhow::anyhow!(
                "failed to launch single-channel MS-SSIM for {} -> {}: {e}",
                input.display(),
                output.display()
            ));
        }
    }

    Ok(None)
}

fn pooled_metric_mean_from_json(stdout: &str, metric: &str) -> anyhow::Result<Option<f64>> {
    Ok(pooled_metric(stdout, metric, None)?.map(|(v, _)| v))
}

fn pooled_metric(
    stdout: &str,
    metric: &str,
    rate: Option<usize>,
) -> anyhow::Result<Option<(f64, Vec<f64>)>> {
    let mut samples = Vec::new();
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    let root: serde_json::Value = serde_json::from_str(trimmed)
        .map_err(|err| anyhow::anyhow!("failed to parse libvmaf JSON: {err}"))?;
    let Some(mean) = root
        .get("pooled_metrics")
        .and_then(|pooled| pooled.get(metric))
        .and_then(|metric_value| metric_value.get("mean"))
    else {
        return Ok(None);
    };
    if metric == "cambi" {
        // libvmaf can silently omit an extractor on otherwise successful frames.
        let frames = root["frames"]
            .as_array()
            .filter(|frames| !frames.is_empty())
            .ok_or_else(|| anyhow::anyhow!("CAMBI reported a mean without frame samples"))?;
        samples.reserve_exact(frames.len());
        for (index, frame) in frames.iter().enumerate() {
            if let Some(rate) = rate {
                let expected = index.checked_mul(rate).and_then(|n| u64::try_from(n).ok());
                anyhow::ensure!(
                    expected.is_some() && frame["frameNum"].as_u64() == expected,
                    "Invalid CAMBI sample position at index {index}"
                );
            }
            samples.push(
                frame["metrics"]["cambi"]
                    .as_f64()
                    .filter(|c| crate::video_explorer::precision::is_valid_cambi(*c))
                    .ok_or_else(|| {
                        anyhow::anyhow!("Missing or invalid CAMBI at sampled frame index {index}")
                    })?,
            );
        }
    }
    mean.as_f64()
        .map(|v| Some((v, samples)))
        .ok_or_else(|| anyhow::anyhow!("libvmaf pooled metric {metric}.mean must be a JSON number"))
}

fn parse_ms_ssim_from_json(stdout: &str) -> Option<f64> {
    let value = match pooled_metric_mean_from_json(stdout, "float_ms_ssim") {
        Ok(Some(value)) => value,
        Ok(None) => return None,
        Err(err) => {
            crate::media_conversion_gate::explore_ssim_metric_degraded_audit(
                "explore_ssim_audit",
                format!("Failed to parse float_ms_ssim JSON: {err}"),
            );
            return None;
        }
    };
    if let Some(sealed) = crate::video_explorer::precision::seal_ms_ssim(value) {
        return Some(sealed);
    }
    crate::media_conversion_gate::explore_metric_parse_reject_audit(
        "ms_ssim",
        format!("float_ms_ssim mean {value:.6} out of [0,1] domain"),
    );
    None
}

fn parse_ms_ssim_from_legacy(stderr: &str) -> Option<f64> {
    for line in stderr.lines() {
        if (line.contains("MS-SSIM") || line.contains("ms_ssim") || line.contains("float_ms_ssim"))
            && line.contains("score:")
            && let Some(score_pos) = line.find("score:")
        {
            let after_score = &line[score_pos + 6..].trim_start();
            let end = crate::media_conversion_gate::explore_metric_numeric_end(after_score, false);
            if end > 0 {
                match after_score[..end].parse::<f64>() {
                    Ok(f) => {
                        if let Some(sealed) = crate::video_explorer::precision::seal_ms_ssim(f) {
                            return Some(sealed);
                        }
                        crate::media_conversion_gate::explore_metric_parse_reject_audit(
                            "ms_ssim",
                            format!("legacy score {f:.6} out of [0,1] domain"),
                        );
                        return None;
                    }
                    Err(e) => {
                        crate::media_conversion_gate::explore_ssim_metric_degraded_audit(
                            "explore_ssim_audit",
                            format!(
                                "Failed to parse legacy ms_ssim value '{}': {}",
                                &after_score[..end],
                                e
                            ),
                        );
                        return None;
                    }
                }
            }
        }
    }
    None
}

// ─── Ultimate Mode: 3D Quality Metrics
// ────────────────────────────────────────

/// Calculate VMAF Y-channel score (perceptual quality, 0–100 scale).
/// `sample_rate`: 1 = every frame, 3 = every 3rd frame, etc.
/// Returns `Ok(None)` when no metric is present in successful output.
///
/// # Errors
/// Returns an error when probes, command execution, or metric parsing fails.
pub fn calculate_vmaf_y(
    input: &Path,
    output: &Path,
    sample_rate: usize,
) -> anyhow::Result<Option<f64>> {
    Ok(measure_vmaf(input, output, sample_rate, false)?.mean)
}

pub(super) type QualityPair = (Option<f64>, Option<(f64, f64)>);

#[derive(Default)]
pub(super) struct VideoMeasurements {
    pub banding: Option<Banding>,
    pub local_frames: super::LocalFrameCounts,
    pub mean: Option<f64>,
    pub harmonic: Option<f64>,
    pub chroma: Option<(f64, f64)>,
    pub checked_frames: Option<f64>,
    pub worst_frame: Option<f64>,
    pub frame_p95: Option<f64>,
    pub frame_peak: Option<f64>,
    pub bias_y: Option<f64>,
    pub bias_u: Option<f64>,
    pub bias_v: Option<f64>,
    pub vid_edge_loss: Option<f64>,
    pub full_scan: Option<f64>,
    pub bias_limit: Option<f64>,
    pub steps_limit: Option<f64>,
    pub loss_limit: Option<f64>,
    pub patch_bias: Option<f64>,
    pub patch_limit: Option<f64>,
    pub plane_bias: f64,
    pub detail_drop: f64,
    pub tile_steps: f64,
    pub defect: Option<(&'static str, usize)>,
    pub defect_frames: usize,
}

pub(super) fn quality_pair(
    input: &Path,
    output: &Path,
    sample_rate: usize,
) -> anyhow::Result<VideoMeasurements> {
    measure_vmaf(input, output, sample_rate, true)
}

fn metric_graph(
    target_width: u32,
    target_height: u32,
    sample_rate: usize,
    chroma: bool,
    temporal: bool,
) -> String {
    let sample_filter = sample_by_index(sample_rate);

    let n_threads = num_cpus_capped();
    // The final check forks before sampling. Locator probes only run the original graph.
    let (a, b, log, terminal) = if temporal {
        ("split[proxy0],", "split[proxy1],", "vmaf.json", ",nullsink")
    } else {
        ("", "", METRIC_LOG, "")
    };
    let normalize = format!(
        "{sample_filter},scale={target_width}:{target_height}:flags=bicubic,format=yuv420p"
    );
    let (dis, reference, psnr) = if chroma {
        (",split[duv]", ",split[ruv]", ";[ruv][duv]psnr=shortest=1")
    } else {
        ("", "", "")
    };
    format!(
        "[0:v]{a}{normalize}{dis}[dis];[1:v]{b}{normalize}{reference}[ref];\
         [dis][ref]libvmaf=shortest=1:\
         n_threads={n_threads}:log_fmt=json:log_path={log}{terminal}{psnr}{terminal}"
    )
}

fn measure_vmaf(
    input: &Path,
    output: &Path,
    sample_rate: usize,
    chroma: bool,
) -> anyhow::Result<VideoMeasurements> {
    let (target_width, target_height) = resolve_common_metric_dimensions(input, output)?;
    let filter = metric_graph(target_width, target_height, sample_rate, chroma, false);
    let result = measure_report(&[output, input], &filter);

    match result {
        Ok(out) => {
            if out.status.success() {
                let json = std::str::from_utf8(&out.stdout)?;
                let (mean, harmonic) = if chroma {
                    let (mean, harmonic) = vmaf_sample_means(json)?;
                    (Some(mean), Some(harmonic))
                } else {
                    (parse_vmaf_mean_from_json(json)?, None)
                };
                let uv = if chroma {
                    parse_psnr_uv(out.status, &String::from_utf8_lossy(&out.stderr))?
                } else {
                    None
                };
                return Ok(VideoMeasurements {
                    mean,
                    harmonic,
                    chroma: uv,
                    ..Default::default()
                });
            }
            let stderr = String::from_utf8_lossy(&out.stderr);
            crate::log_failure!(
                crate::infra::static_logs::messages::LABEL_VMAF_AUDIT,
                "VMAF-Y calculation failed! (Forensic Analysis Aborted)"
            );
            if stderr.contains("No such filter: 'libvmaf'") {
                crate::log_detail!("         Cause: libvmaf not available in this ffmpeg build");
                crate::log_detail!(
                    "         Fix: brew install homebrew-ffmpeg/ffmpeg/ffmpeg --with-libvmaf"
                );
            } else {
                let error_lines: Vec<&str> = stderr
                    .lines()
                    .filter(|l| {
                        (l.contains("Error") || l.contains("error") || l.contains("failed"))
                            && !l.contains("Last message repeated")
                    })
                    .take(3)
                    .collect();
                if !error_lines.is_empty() {
                    crate::log_detail!(
                        &crate::infra::static_logs::messages::MSG_SSIM_ERR_LINES
                            .replace("{}", &error_lines.join(" | "))
                    );
                }
            }
            anyhow::bail!("VMAF-Y calculation failed: {}", stderr.trim());
        }
        Err(e) => {
            crate::log_failure!(
                crate::infra::static_logs::messages::LABEL_VMAF,
                &format!("VMAF-Y command failed: {e}")
            );
            Err(e).map_err(|err| anyhow::anyhow!("VMAF-Y command failed: {err}"))
        }
    }
}

/// `libvmaf` 3.2.1 omits CAMBI when both axes are below 216 pixels.
/// Its filter can also crash at 16 pixels on the short axis. The paired
/// VMAF check rounds dimensions down to even values, so 17 is unsafe too.
#[must_use]
const fn cambi_resolution_supported(width: u32, height: u32) -> bool {
    (width >= 216 || height >= 216) && width >= 18 && height >= 18
}

/// Shared diagnostic for the encoder preflight and final product check.
#[must_use]
pub fn cambi_resolution_issue(width: u32, height: u32) -> Option<String> {
    (!cambi_resolution_supported(width, height)).then(|| {
        format!(
            "CAMBI unavailable for {width}x{height}. The quality check requires a long side of at least 216 pixels and a short side of at least 18."
        )
    })
}

/// Measure CAMBI (Contrast Aware Multiscale Banding Index) on decoded frames.
/// A lower score indicates less banding. Zero is a valid measurement.
///
/// # Errors
/// Reject unsupported dimensions, decoder errors and missing or invalid scores.
pub fn calculate_cambi(output: &Path, sample_rate: usize) -> anyhow::Result<Option<f64>> {
    let (width, height) = crate::conversion::get_input_dimensions(output)
        .map_err(|_| anyhow::anyhow!("Cannot determine frame dimensions for CAMBI"))?;
    if let Some(issue) = cambi_resolution_issue(width, height) {
        anyhow::bail!(issue);
    }

    measure_cambi(output, sample_rate, (width, height), "[0:V:0]").map(|(v, _)| Some(v))
}

/// Conservative envelope for the full-frame small SDR movie check.
#[must_use]
pub const fn small_movie_guard_supported(width: u32, height: u32) -> bool {
    width >= 32
        && height >= 32
        && width < 216
        && height < 216
        && width.is_multiple_of(2)
        && height.is_multiple_of(2)
}

/// Early rejection only. A surviving retry still needs fresh full-frame checks.
pub(super) fn retry_contour(
    input: &Path,
    output: &Path,
    probe: &crate::ffprobe::FFprobeResult,
) -> anyhow::Result<Option<usize>> {
    let Some(frames) = probe
        .frame_count
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n > 0)
    else {
        return Ok(None);
    };
    if !small_movie_guard_supported(probe.width, probe.height) {
        return Ok(None);
    }
    small::check_contours(input, output, probe.width, probe.height, frames)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Banding {
    pub source: f64,
    pub output: f64,
    pub added: f64,
    pub contour: Option<usize>,
}

fn positive_change(src: &[f64], dst: &[f64], frames: usize, rate: usize) -> anyhow::Result<f64> {
    let expected = frames.div_ceil(rate);
    anyhow::ensure!(
        expected > 0 && src.len() == expected && dst.len() == expected,
        "Incomplete CAMBI frame coverage: measured {} and {}, expected {expected}",
        src.len(),
        dst.len()
    );
    let mut sum = 0.0;
    for (&before, &after) in src.iter().zip(dst) {
        sum += (after - before).max(0.0);
    }
    Ok(sum / crate::numeric_cast::usize_to_f64(src.len()))
}

impl Banding {
    fn from_scores(
        (source, src): (f64, Vec<f64>),
        (output, dst): (f64, Vec<f64>),
        frames: usize,
        rate: usize,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            source,
            output,
            added: positive_change(&src, &dst, frames, rate)?,
            contour: None,
        })
    }

    // Keep the failing measurement visible. A second pass cannot erase a sampled failure.
    fn with_full_scan(self, full: Self, limits: super::VideoQualityLimits) -> Self {
        if self.output > limits.ceiling(self.source, false)
            || self.added > crate::constants::EXPLORATION_CAMBI_CLEAN_ALLOWED_RISE
        {
            return self;
        }
        full
    }
}

pub(super) fn movie_banding(
    input: &Path,
    output: &Path,
    size: (u32, u32),
    sample_rate: usize,
    frames: usize,
    expand: bool,
    paired: Option<Banding>,
) -> anyhow::Result<Banding> {
    let (width, height) = size;
    let small = small_movie_guard_supported(width, height);
    anyhow::ensure!(
        (small || cambi_resolution_supported(width, height))
            && crate::conversion::get_input_dimensions(output).ok() == Some(size),
        "Banding check requires matching supported native dimensions"
    );
    let filter = if small {
        small::reflected_filter(width, height)
    } else {
        "[0:V:0]".into()
    };
    let rate = if small { 1 } else { sample_rate.max(1) };
    let measure = |rate| -> anyhow::Result<Banding> {
        Banding::from_scores(
            measure_cambi(input, rate, size, &filter)?,
            measure_cambi(output, rate, size, &filter)?,
            frames,
            rate,
        )
    };
    // Coarse quantization can drive CAMBI to zero even on a visibly stepped ramp.
    let collapsed = |pair: &Banding| {
        (pair.output == 0.0 && pair.source > 0.0)
            || pair.source - pair.output >= crate::constants::EXPLORATION_CAMBI_CLEAN_ALLOWED_RISE
    };
    let mut scores = match paired {
        Some(pair) if !small => pair,
        _ => measure(rate)?,
    };
    let mut contours = small || collapsed(&scores);
    // The same unsampled outlier that expanded VMAF can be invisible to sampled CAMBI.
    if rate > 1 && (expand || contours) {
        let full = measure(1)?;
        contours |= collapsed(&full);
        scores = scores.with_full_scan(full, super::VideoQualityLimits::current()?);
    }
    if contours {
        scores.contour = small::check_contours(input, output, width, height, frames)?;
    }
    Ok(scores)
}

// Feed each native stream to its own feature instance before any scaling or frame selection.
fn cambi_filter(prefix: &str, rate: usize, threads: usize, log: &str) -> String {
    format!(
        "{prefix}split[cref][cdist];[cdist][cref]{LIBVMAF_FEATURE_ONLY}cambi:n_threads={threads}:\
         n_subsample={rate}:log_fmt=json:log_path={log}"
    )
}

fn measure_cambi(
    output: &Path,
    sample_rate: usize,
    (width, height): (u32, u32),
    prefix: &str,
) -> anyhow::Result<(f64, Vec<f64>)> {
    // CAMBI needs no reference. Split one native decode for libvmaf's two
    // inputs without resizing or quantizing high-bit-depth video to 8 bits.
    let filter_complex = cambi_filter(prefix, sample_rate.max(1), num_cpus_capped(), METRIC_LOG);

    let result = measure_report(&[output], &filter_complex);

    match result {
        Ok(out) if out.status.success() => {
            let json = std::str::from_utf8(&out.stdout)?;
            let score = parse_cambi_observation(json, Some(sample_rate.max(1)))?.ok_or_else(|| {
                anyhow::anyhow!(
                    "libvmaf returned no valid CAMBI score for {width}x{height}. Check FFmpeg CAMBI support."
                )
            })?;
            Ok(score)
        }
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            if stderr.contains("No such filter: 'libvmaf'") {
                anyhow::bail!("CAMBI requires FFmpeg with the libvmaf filter");
            }
            if stderr.contains("cambi")
                && (stderr.contains("unknown") || stderr.contains("No such"))
            {
                anyhow::bail!("The installed FFmpeg libvmaf filter does not support CAMBI");
            }
            anyhow::bail!(
                "CAMBI measurement failed for {width}x{height} ({})",
                out.status
            );
        }
        Err(e) => {
            crate::log_failure!(
                crate::infra::static_logs::messages::LABEL_CAMBI,
                &format!("CAMBI command failed: {e}")
            );
            Err(e).map_err(|err| anyhow::anyhow!("CAMBI command failed: {err}"))
        }
    }
}

/// Measure both chroma planes in a single decode of the video pair.
///
/// # Errors
/// Returns an error when probes, decoding, or metric parsing fail.
pub fn calculate_psnr_uv(
    input: &Path,
    output: &Path,
    sample_rate: usize,
) -> anyhow::Result<Option<(f64, f64)>> {
    let (width, height) = resolve_common_metric_dimensions(input, output)?;
    let sample = sample_by_index(sample_rate);
    let normalize = format!("{sample},scale={width}:{height}:flags=bicubic,format=yuv420p");
    let filter = format!("[0:v]{normalize}[ref];[1:v]{normalize}[dis];[ref][dis]psnr=shortest=1");
    let out = crate::ffmpeg_builder::FfmpegBuilder::new()
        .arg("-xerror")
        .arg("-nostats")
        .input(input)
        .input(output)
        .arg("-filter_complex")
        .arg(&filter)
        .arg("-f")
        .arg("null")
        .arg("-an")
        .output_pipe()
        .build()
        .output()
        .map_err(|err| anyhow::anyhow!("PSNR-UV command failed: {err}"))?;

    parse_psnr_uv(out.status, &String::from_utf8_lossy(&out.stderr))
}

fn parse_psnr_uv(
    status: std::process::ExitStatus,
    stderr: &str,
) -> anyhow::Result<Option<(f64, f64)>> {
    anyhow::ensure!(status.success(), "PSNR-UV measurement failed ({status})");
    // Neither luma nor the aggregate can stand in for an absent chroma plane.
    let Some(summary) = stderr.lines().rev().find(|line| {
        line.starts_with("[Parsed_psnr_") && line.contains("] PSNR ") && line.contains(" average:")
    }) else {
        return Ok(None);
    };
    let channel = |field: &str| -> anyhow::Result<Option<f64>> {
        let Some(token) = summary
            .split_once(field)
            .and_then(|(_, s)| s.split_whitespace().next())
        else {
            return Ok(None);
        };
        if token != "inf" && !token.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
            return Ok(None);
        }
        super::precision::parse_explore_psnr_metric_token(token)
            .map_err(|err| anyhow::anyhow!("Invalid PSNR-UV metric: {err}"))
    };
    Ok(channel(" u:")?.zip(channel(" v:")?))
}

fn vmaf_sample_means(stdout: &str) -> anyhow::Result<(f64, f64)> {
    vmaf_scores(stdout.as_bytes()).map(|(mean, harmonic, _)| (mean, harmonic))
}

// Decode one frame at a time, even on a full rescore of a long clip.
fn vmaf_scores(reader: impl std::io::Read) -> anyhow::Result<(f64, f64, usize)> {
    use serde::{
        Deserialize,
        de::{self, Error as _},
    };
    #[derive(Deserialize)]
    struct Frame {
        #[serde(rename = "frameNum")]
        index: usize,
        metrics: Metric<f64>,
    }
    #[derive(Deserialize)]
    struct Metric<T> {
        vmaf: T,
    }
    #[derive(Deserialize)]
    struct Pooled {
        mean: f64,
    }
    #[derive(Deserialize)]
    struct Report {
        #[serde(deserialize_with = "read_frames")]
        frames: (usize, f64, f64),
        pooled_metrics: Metric<Pooled>,
    }
    fn read_frames<'de, D: de::Deserializer<'de>>(d: D) -> Result<(usize, f64, f64), D::Error> {
        struct Frames;
        impl<'de> de::Visitor<'de> for Frames {
            type Value = (usize, f64, f64);
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("ordered VMAF frames")
            }
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let (mut count, mut sum, mut inverse) = (0, 0., 0.);
                while let Some(frame) = seq.next_element::<Frame>()? {
                    // Selection happens before libvmaf, so this is the sampled stream's index.
                    if frame.index != count {
                        return Err(A::Error::custom("Missing VMAF frame"));
                    }
                    let value = super::precision::seal_vmaf_y(frame.metrics.vmaf)
                        .ok_or_else(|| A::Error::custom("Invalid frame VMAF"))?;
                    count += 1;
                    sum += value;
                    // libvmaf uses a +1 offset to include zero-score frames.
                    inverse += (1. + value).recip();
                }
                Ok((count, sum, inverse))
            }
        }
        d.deserialize_seq(Frames)
    }
    let report: Report = serde_json::from_reader(reader)?;
    let (count, sum, inverse) = report.frames;
    anyhow::ensure!(count > 0, "No VMAF frame evidence");
    let n = crate::numeric_cast::usize_to_f64(count);
    let mean = super::precision::seal_vmaf_y(report.pooled_metrics.vmaf.mean)
        .ok_or_else(|| anyhow::anyhow!("Invalid pooled VMAF"))?;
    // JSON rounds both per-frame and pooled values to six decimal places.
    anyhow::ensure!(
        (mean - sum / n).abs() <= 1.1e-6,
        "Inconsistent VMAF sample mean"
    );
    let harmonic = ((n / inverse - 1.0) * 1e6).round() / 1e6;
    Ok((mean, harmonic.clamp(0.0, mean), count))
}

fn parse_vmaf_mean_from_json(stdout: &str) -> anyhow::Result<Option<f64>> {
    let Some(value) = pooled_metric_mean_from_json(stdout, "vmaf")? else {
        return Ok(None);
    };
    if let Some(sealed) = crate::video_explorer::precision::seal_vmaf_y(value) {
        return Ok(Some(sealed));
    }
    crate::media_conversion_gate::explore_metric_parse_reject_audit(
        "vmaf_y",
        format!("mean value {value:.6} out of [0,100] domain"),
    );
    Ok(None)
}

#[cfg(test)]
fn parse_cambi_mean_from_json(stdout: &str) -> anyhow::Result<Option<f64>> {
    Ok(parse_cambi_observation(stdout, None)?.map(|(v, _)| v))
}

fn parse_cambi_observation(
    stdout: &str,
    rate: Option<usize>,
) -> anyhow::Result<Option<(f64, Vec<f64>)>> {
    let Some((value, samples)) = pooled_metric(stdout, "cambi", rate)? else {
        return Ok(None);
    };
    if let Some(sealed) = crate::video_explorer::precision::seal_cambi(value) {
        // libvmaf rounds both per-frame scores and their mean to six decimal places.
        let mean = samples.iter().sum::<f64>() / crate::numeric_cast::usize_to_f64(samples.len());
        anyhow::ensure!(
            (sealed - mean).abs() <= 1.1e-6,
            "Inconsistent CAMBI sample mean"
        );
        return Ok(Some((sealed, samples)));
    }
    crate::media_conversion_gate::explore_metric_parse_reject_audit(
        "cambi",
        format!("mean value {value:.6} non-finite/negative"),
    );
    Ok(None)
}

/// Returns a capped thread count for libvmaf (max 8 to avoid
/// over-subscription).
fn num_cpus_capped() -> usize {
    crate::media_conversion_gate::runtime_available_parallelism_capped_or_default(
        8,
        "ssim_calculator::num_cpus_capped",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    #[ignore = "requires FFmpeg with libx264 and libvmaf"]
    fn paired_metrics_match_vfr_by_frame_index() -> anyhow::Result<()> {
        use super::super::stream_analysis::{calculate_ssim_all, calculate_ssim_enhanced};
        use std::process::Command;
        let dir = tempfile::tempdir()?;
        let encode = |name: &str, filter: &str| -> anyhow::Result<_> {
            let file = dir.path().join(name);
            let status = Command::new("ffmpeg")
                .args([
                    "-nostdin",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=256x224:r=30:d=0.5",
                    "-vf",
                    filter,
                    "-fps_mode",
                    "passthrough",
                    "-enc_time_base:v",
                    "filter",
                    "-c:v",
                    "libx264",
                    "-qp",
                    "0",
                    "-threads",
                    "1",
                    "-video_track_timescale",
                    "30000",
                ])
                .arg(&file)
                .status()?;
            anyhow::ensure!(status.success(), "Failed to encode VFR fixture");
            Ok(file)
        };
        let source = encode("source.mp4", r"setpts=PTS+2*gte(N\,6)")?;
        let remux = |name: &str, count: &str| -> anyhow::Result<_> {
            let file = dir.path().join(name);
            let status = Command::new("ffmpeg")
                .args(["-nostdin", "-v", "error", "-i"])
                .arg(&source)
                .args(["-c:v", "copy", "-frames:v", count])
                .arg(&file)
                .status()?;
            anyhow::ensure!(status.success(), "Failed to remux VFR fixture");
            Ok(file)
        };
        // Matroska rounds the 30 kHz clock to milliseconds without touching pixels.
        let rounded = remux("rounded.mkv", "15")?;
        assert_eq!(calculate_ssim_enhanced(&source, &rounded)?, Some(1.0));
        assert_eq!(calculate_ms_ssim(&source, &rounded)?, Some(1.0));
        assert_eq!(
            calculate_ssim_all(&source, &rounded)?,
            Some((1., 1., 1., 1.))
        );
        assert_eq!(
            calculate_ms_ssim_channel_sampled(&source, &rounded, "y", 1, 256, 224),
            Some(1.)
        );
        let perfect = calculate_psnr_uv(&source, &source, 1)?;
        assert!(perfect.is_some());
        for step in [1, 4] {
            let paired = final_quality_pair(&source, &rounded, step, None)?;
            assert_eq!(paired.checked_frames, Some(15.));
            assert_eq!(paired.chroma, perfect);
            assert_eq!(paired.frame_peak, Some(0.));
            assert_eq!(calculate_psnr_uv(&source, &rounded, step)?, perfect);
        }
        // Both lengths yield four sampled frames. Full coverage must still reject either tail.
        let short = remux("short.mkv", "14")?;
        for (a, b) in [(&source, &short), (&short, &source)] {
            assert!(final_quality_pair(a, b, 4, None).is_err());
            assert!(spatial_check(a, b).is_err());
        }
        // Both clocks pass preflight. Moving two ticks changes only one frame's PTS.
        let original = encode("original.mp4", r"settb=1/30000,setpts=PTS+2*gte(N\,6)")?;
        let shifted = encode("shifted.mp4", r"settb=1/30000,setpts=PTS+2*gte(N\,7)")?;
        assert_eq!(calculate_ssim_enhanced(&original, &shifted)?, Some(1.0));
        crate::ffprobe::verified_video_pair(&original, &original, false)?;
        crate::ffprobe::verified_video_pair(&shifted, &shifted, false)?;
        assert!(crate::ffprobe::verified_video_pair(&original, &shifted, false).is_err());
        Ok(())
    }

    #[test]
    fn small_planes_skip_only_unsupported_scales() -> anyhow::Result<()> {
        assert!(
            measure_ms_ssim_planes(192, 96, |_| panic!("small plane reached libvmaf"))?.is_none()
        );
        let y_only = measure_ms_ssim_planes(176, 192, |plane| {
            assert_eq!(plane, "y");
            Some(0.98)
        })?;
        assert!(y_only.is_some());
        assert!(measure_ms_ssim_planes(352, 352, |_| Some(0.98))?.is_some());
        for missing in ["y", "u", "v"] {
            assert!(
                measure_ms_ssim_planes(640, 360, |plane| (plane != missing).then_some(0.98))
                    .is_err()
            );
        }
        Ok(())
    }

    fn ok_metric(result: anyhow::Result<Option<f64>>) -> Option<f64> {
        result.unwrap_or_else(|err| panic!("metric parse failed: {err}"))
    }

    fn metric_value(result: anyhow::Result<Option<f64>>) -> f64 {
        ok_metric(result).unwrap_or_else(|| panic!("missing value"))
    }

    #[test]
    fn ms_ssim_gif_skip_uses_content_not_suffix() {
        let temp = tempfile::tempdir().expect("create temp directory");
        let input = temp.path().join("animation.mp4");
        std::fs::write(&input, b"GIF89a\x01\x00\x01\x00").expect("write GIF signature");

        let result = calculate_ms_ssim_yuv(&input, &temp.path().join("missing.mp4"), 5.0)
            .expect("GIF policy skip should not invoke video probes");
        assert!(result.is_none());
    }

    #[test]
    fn common_even_metric_dimensions_rejects_zero_target() {
        assert!(common_even_metric_dimensions(0, 720, 1280, 720).is_none());
        assert!(common_even_metric_dimensions(1280, 0, 1280, 720).is_none());
    }

    #[test]
    fn resolve_common_metric_dimensions_errors_on_missing_files() {
        let missing = Path::new("/nonexistent/mfb_phase33_ms_ssim_input.mp4");
        let err = resolve_common_metric_dimensions(missing, missing)
            .expect_err("missing media must fail closed");
        assert!(
            err.to_string().contains("dimensions"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn calculate_ms_ssim_missing_input_returns_error_not_none() {
        let missing = Path::new("/nonexistent/mfb_ms_ssim_missing_input.mp4");

        let err = calculate_ms_ssim(missing, missing)
            .expect_err("missing MS-SSIM input must be an error");

        assert!(err.to_string().contains("mfb_ms_ssim_missing_input.mp4"));
    }

    // ── parse_vmaf_mean_from_json ─────────────────────────────────────────────

    #[test]
    fn vmaf_dips_are_visible_and_samples_cannot_be_omitted() -> anyhow::Result<()> {
        let mut frames: Vec<_> = (0..10)
            .map(|i| serde_json::json!({"frameNum":i,"metrics":{"vmaf":100}}))
            .collect();
        let log = |frames: &[serde_json::Value]| {
            serde_json::json!({
                "frames":frames,"pooled_metrics":{"vmaf":{"mean":90}}
            })
            .to_string()
        };
        assert!(vmaf_sample_means(&log(&frames)).is_err());
        frames[4]["metrics"]["vmaf"] = serde_json::json!(0);
        let (mean, harmonic) = vmaf_sample_means(&log(&frames))?;
        assert!(mean >= 86.0 && harmonic < 10.0);
        frames.remove(4);
        assert!(vmaf_sample_means(&log(&frames)).is_err());
        Ok(())
    }

    #[test]
    fn test_parse_vmaf_mean_typical() {
        let json = r#"
{
  "pooled_metrics": {
    "vmaf": {
      "min": 91.234,
      "max": 97.654,
      "mean": 94.123,
      "harmonic_mean": 93.987
    }
  }
}"#;
        let result = ok_metric(parse_vmaf_mean_from_json(json));
        assert!(result.is_some(), "Should parse vmaf mean from typical JSON");
        let v = result.unwrap_or_else(|| panic!("missing value"));
        assert!((v - 94.123).abs() < 1e-6_f64, "Expected 94.123, got {v}");
    }

    #[test]
    fn test_parse_vmaf_mean_integer_value() {
        let json = r#"{"pooled_metrics": {"vmaf": {"mean": 100, "min": 99}}}"#;
        let result = ok_metric(parse_vmaf_mean_from_json(json));
        assert!(result.is_some());
        assert!(crate::float_compare::approx_eq_f64(
            result.unwrap_or_else(|| panic!("missing value")),
            100.0
        ));
    }

    #[test]
    fn test_parse_vmaf_mean_missing_pooled_metrics() {
        let json = r#"{"vmaf": {"mean": 95.0}}"#;
        assert!(ok_metric(parse_vmaf_mean_from_json(json)).is_none());
    }

    #[test]
    fn test_parse_vmaf_mean_missing_vmaf_key() {
        let json = r#"{"pooled_metrics": {"ms_ssim": {"mean": 0.97}}}"#;
        assert!(ok_metric(parse_vmaf_mean_from_json(json)).is_none());
    }

    #[test]
    fn test_parse_vmaf_mean_empty_string() {
        assert!(ok_metric(parse_vmaf_mean_from_json("")).is_none());
    }

    #[test]
    fn test_parse_vmaf_mean_near_zero() {
        let json = r#"{"pooled_metrics": {"vmaf": {"mean": 0.5}}}"#;
        let result = ok_metric(parse_vmaf_mean_from_json(json));
        assert!(result.is_some());
        assert!((result.unwrap_or_else(|| panic!("missing value")) - 0.5).abs() < 1e-6_f64);
    }

    #[test]
    fn cambi_requires_a_supported_long_and_short_axis() {
        for (width, height, supported) in [
            (160, 96, false),
            (215, 215, false),
            (216, 16, false),
            (640, 17, false),
            (216, 18, true),
            (216, 96, true),
            (640, 360, true),
        ] {
            assert_eq!(cambi_resolution_issue(width, height).is_none(), supported);
            assert_eq!(cambi_resolution_issue(height, width).is_none(), supported);
        }
    }

    #[test]
    fn cambi_requires_a_valid_score_on_every_reported_sample() {
        use serde_json::json;

        for frames in [
            json!([]),
            json!([{"metrics":{"cambi":0}},{"metrics":{"vmaf":99}}]),
            json!([{"metrics":{"cambi":-0.1}}]),
        ] {
            let log = json!({"frames":frames,"pooled_metrics":{"cambi":{"mean":0}}});
            assert!(parse_cambi_mean_from_json(&log.to_string()).is_err());
        }
    }

    // ── parse_cambi_mean_from_json ────────────────────────────────────────────

    #[test]
    fn cambi_rejects_inconsistent_pooled_scores_beyond_rounding() -> anyhow::Result<()> {
        let parse = |mean: f64| {
            let report = serde_json::json!({
                "frames": [
                    {"frameNum": 0, "metrics": {"cambi": 1.0}},
                    {"frameNum": 3, "metrics": {"cambi": 2.0}},
                    {"frameNum": 6, "metrics": {"cambi": 2.0}}
                ],
                "pooled_metrics": {"cambi": {"mean": mean}}
            });
            parse_cambi_observation(&report.to_string(), Some(3))
        };
        assert!(parse(1.666_666)?.is_some());
        assert!(parse(1.666_665).is_err());
        assert!(parse(25.0).is_err());
        Ok(())
    }

    #[test]
    fn a_failed_cambi_pass_cannot_be_averaged_away() {
        let scores = |output, added| Banding {
            source: 4.0,
            output,
            added,
            contour: None,
        };
        let limits = super::super::VideoQualityLimits::DEFAULT;
        let full = scores(0.0, 0.0).with_full_scan(scores(10.0, 22.0 / 3.0), limits);
        assert!(full.output > 6.0 && full.added > 1.0);
        let sampled = scores(4.0, 1.2).with_full_scan(scores(2.5, 0.4), limits);
        assert!(sampled.added > 1.0);
    }

    #[test]
    fn paired_cambi_does_not_cancel_or_truncate_changes() -> anyhow::Result<()> {
        assert_eq!(positive_change(&[4.0, 0.0], &[0.0, 4.0], 2, 1)?, 2.0);
        let shifted = r#"{"frames":[{"frameNum":1,"metrics":{"cambi":1}}],"pooled_metrics":{"cambi":{"mean":1}}}"#;
        assert!(parse_cambi_observation(shifted, Some(1)).is_err());
        assert!(positive_change(&[], &[], 0, 1).is_err());
        assert!(positive_change(&[0.0, 0.0], &[0.0], 2, 1).is_err());

        // Seven and eight decoded frames both give three samples at stride three.
        assert_eq!(positive_change(&[0.0; 3], &[0.0; 3], 8, 3)?, 0.0);
        assert!(positive_change(&[0.0; 2], &[0.0; 2], 8, 3).is_err());
        assert!(positive_change(&[0.0; 7], &[0.0; 7], 8, 1).is_err());
        assert_eq!(positive_change(&[0.0; 8], &[0.0; 8], 8, 1)?, 0.0);
        Ok(())
    }

    #[test]
    #[ignore = "requires FFmpeg with libvmaf CAMBI and MS-SSIM"]
    fn standalone_features_match_default_model_samples() -> anyhow::Result<()> {
        for (feature, format, rate) in
            [("cambi", "yuv420p10le", 3), ("float_ms_ssim", "yuv420p", 1)]
        {
            let measure = |filter: &str| -> anyhow::Result<serde_json::Value> {
                let mut cmd = std::process::Command::new("ffmpeg");
                cmd.args(["-nostdin", "-loglevel", "error", "-f", "lavfi", "-i"])
                    .arg(format!("testsrc2=s=320x180:r=7:d=1,format={format}"))
                    .arg("-filter_complex")
                    .arg(format!(
                        "[0:v]split[r][d];[d]boxblur=1:1[dis];[dis][r]{filter}{feature}:\
                         n_subsample={rate}:log_fmt=json:log_path={METRIC_LOG}"
                    ))
                    .args(["-f", "null", "-"]);
                let out = metric_output(&mut cmd)?;
                anyhow::ensure!(
                    out.status.success(),
                    "{}",
                    String::from_utf8_lossy(&out.stderr)
                );
                Ok(serde_json::from_slice(&out.stdout)?)
            };
            let baseline = measure("libvmaf=feature=name=")?;
            let standalone = measure(LIBVMAF_FEATURE_ONLY)?;
            assert!(baseline["pooled_metrics"]["vmaf"]["mean"].is_number());
            assert!(standalone["pooled_metrics"].get("vmaf").is_none());
            assert_eq!(
                standalone["pooled_metrics"][feature],
                baseline["pooled_metrics"][feature]
            );
            let frames = standalone["frames"]
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("Missing per-frame {feature} scores"))?;
            assert_eq!(frames.len(), 7_usize.div_ceil(rate));
            for (i, frame) in frames.iter().enumerate() {
                assert_eq!(frame["frameNum"], i * rate);
                assert!(frame["metrics"][feature].is_number());
                assert_eq!(
                    frame["metrics"][feature],
                    baseline["frames"][i]["metrics"][feature]
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires FFmpeg with libvmaf CAMBI"]
    fn synthetic_native_ramp_detects_cambi_collapse() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let src = dir.path().join("smooth.mkv");
        let dst = dir.path().join("stairs.mkv");
        let encode = |path: &Path, luma: &str| -> anyhow::Result<()> {
            let source =
                format!("nullsrc=s=640x360:r=10:d=1,geq=lum='{luma}':cb=128:cr=128,format=yuv420p");
            let status = std::process::Command::new("ffmpeg")
                .args([
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    &source,
                    "-c:v",
                    "ffv1",
                ])
                .arg(path)
                .status()?;
            anyhow::ensure!(status.success());
            Ok(())
        };
        encode(&src, "16+floor(X/3)")?;
        encode(&dst, "16+4*floor(X/3/4)")?;
        for rate in [1, 3] {
            let same = movie_banding(&src, &src, (640, 360), rate, 10, false, None)?;
            assert_eq!((same.added, same.contour), (0.0, None));
            let steps = movie_banding(&src, &dst, (640, 360), rate, 10, false, None)?;
            assert!(steps.contour == Some(0) || steps.added > 1.0);
            let joined = final_quality_pair(&src, &dst, rate, Some((640, 360)))?;
            let separate = final_quality_pair(&src, &dst, rate, None)?;
            assert_eq!(joined.mean, separate.mean);
            assert_eq!(joined.harmonic, separate.harmonic);
            assert_eq!(joined.chroma, separate.chroma);
            assert_eq!(joined.defect, separate.defect);
            assert_eq!(
                movie_banding(&src, &dst, (640, 360), rate, 10, false, joined.banding)?,
                steps
            );
        }
        // A broad staircase outside the sampled frames has only one edge per tile.
        encode(&src, "if(eq(N,5),16+floor(X/8),67)")?;
        encode(&dst, "if(eq(N,5),16+8*floor((floor(X/8)+4)/8),67)")?;
        let pair = final_quality_pair(&src, &dst, 3, Some((640, 360)))?;
        assert_eq!(pair.full_scan, Some(1.0));
        assert!(pair.defect.is_none());
        let sampled = movie_banding(&src, &dst, (640, 360), 3, 10, false, None)?;
        assert_eq!(pair.banding, Some(sampled));
        assert_eq!((sampled.added, sampled.contour), (0.0, None));
        let rescored = movie_banding(&src, &dst, (640, 360), 3, 10, true, pair.banding)?;
        assert_eq!(rescored.contour, Some(5));
        Ok(())
    }

    #[test]
    fn test_parse_cambi_mean_typical() {
        let json = r#"
{
  "frames": [{"metrics":{"cambi":7.456}}],
  "pooled_metrics": {
    "cambi": {
      "min": 0.0,
      "max": 15.234,
      "mean": 7.456,
      "harmonic_mean": 6.123
    }
  }
}"#;
        let result = ok_metric(parse_cambi_mean_from_json(json));
        assert!(result.is_some(), "Should parse cambi mean");
        let v = result.unwrap_or_else(|| panic!("missing value"));
        assert!((v - 7.456).abs() < 1e-6_f64, "Expected 7.456, got {v}");
    }

    #[test]
    fn test_parse_cambi_mean_zero_banding() {
        let json =
            r#"{"frames":[{"metrics":{"cambi":0}}],"pooled_metrics":{"cambi":{"mean":0.0}}}"#;
        assert!(crate::float_compare::approx_eq_f64(
            metric_value(parse_cambi_mean_from_json(json)),
            0.0
        ));
    }

    #[test]
    fn test_parse_cambi_mean_missing_cambi_key() {
        let json = r#"{"pooled_metrics": {"vmaf": {"mean": 95.0}}}"#;
        assert!(ok_metric(parse_cambi_mean_from_json(json)).is_none());
    }

    #[test]
    fn test_parse_cambi_mean_high_banding() {
        let json = r#"{"frames":[{"metrics":{"cambi":42.789}}],"pooled_metrics":{"cambi":{"mean":42.789}}}"#;
        let result = ok_metric(parse_cambi_mean_from_json(json));
        assert!(result.is_some());
        assert!((result.unwrap_or_else(|| panic!("missing value")) - 42.789).abs() < 1e-6_f64);
    }

    #[test]
    fn test_parse_cambi_mean_rejects_negative() {
        let json =
            r#"{"frames":[{"metrics":{"cambi":0}}],"pooled_metrics":{"cambi":{"mean":-0.5}}}"#;
        assert!(ok_metric(parse_cambi_mean_from_json(json)).is_none());
    }

    #[test]
    fn psnr_reads_both_chroma_planes_from_one_summary() -> anyhow::Result<()> {
        let stderr = "Input #0: PSNR y:50 u:60 v:70 average:65\n\
            [Parsed_psnr_4 @ 0x123] PSNR y:inf u:39.876 v:40.123 average:41.1 min:38.1 max:42.6\n\
            frame=12 fps=25\n";
        let (u, v) =
            parse_psnr_uv(std::process::ExitStatus::default(), stderr)?.expect("two chroma planes");
        assert!((u - 39.876).abs() < 1e-6 && (v - 40.123).abs() < 1e-6);
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            assert!(parse_psnr_uv(std::process::ExitStatus::from_raw(1 << 8), stderr).is_err());
        }
        Ok(())
    }

    #[test]
    fn psnr_seals_identical_chroma_planes_independently() -> anyhow::Result<()> {
        for (fields, expected_u, expected_v) in [
            ("u: inf v: inf", 100.0, 100.0),
            ("u:inf v:48.130804", 100.0, 48.130_804),
            ("u:25.5 v:inf", 25.5, 100.0),
            ("u:99.999 v:25.5", 99.999, 25.5),
        ] {
            let line = format!("[Parsed_psnr_0 @ 0x123] PSNR y:inf {fields} average:inf");
            let (u, v) = parse_psnr_uv(std::process::ExitStatus::default(), &line)?
                .expect("two chroma planes");
            assert!((u - expected_u).abs() < 1e-6 && (v - expected_v).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn psnr_never_substitutes_missing_or_invalid_chroma_scores() -> anyhow::Result<()> {
        for fields in [
            "y:50 average:48",
            "u:44 average:40",
            "v:45 average:40",
            "u:40 v:38",
            "u:-inf v:40 average:40",
            "u:infjunk v:40 average:40",
            "u:40 v:nan average:40",
            "u:42 average:40\n[Parsed_psnr_1 @ 0x123] PSNR v:42 average:40",
        ] {
            let line = format!("[Parsed_psnr_0 @ 0x123] PSNR {fields}");
            assert!(
                parse_psnr_uv(std::process::ExitStatus::default(), &line)?.is_none(),
                "{fields}"
            );
        }
        assert!(parse_psnr_uv(std::process::ExitStatus::default(), "")?.is_none());
        Ok(())
    }

    #[test]
    fn test_common_even_metric_dimensions_uses_shared_even_minimum() {
        let dims = common_even_metric_dimensions(29571, 1833, 29570, 1834);
        assert_eq!(dims, Some((29570, 1832)));
    }

    #[test]
    fn test_common_even_metric_dimensions_rejects_zero_after_even_rounding() {
        let dims = common_even_metric_dimensions(1, 2, 2, 2);
        assert_eq!(dims, None);
    }

    // ── num_cpus_capped ───────────────────────────────────────────────────────

    #[test]
    fn test_num_cpus_capped_within_bounds() {
        let n = num_cpus_capped();
        assert!(n >= 1, "Thread count must be at least 1, got {n}");
        assert!(n <= 8, "Thread count must be capped at 8, got {n}");
    }

    #[test]
    fn test_num_cpus_capped_is_deterministic() {
        // Calling twice should return the same value
        assert_eq!(num_cpus_capped(), num_cpus_capped());
    }

    // ── parse_ms_ssim_from_json ───────────────────────────────────────────

    #[test]
    fn test_parse_ms_ssim_json_typical() {
        let json =
            r#"{"pooled_metrics": {"float_ms_ssim": {"min": 0.95, "max": 0.99, "mean": 0.9712}}}"#;
        let r = parse_ms_ssim_from_json(json);
        assert!(r.is_some());
        assert!((r.unwrap_or_else(|| panic!("missing value")) - 0.9712).abs() < 1e-6_f64);
    }

    #[test]
    fn test_parse_ms_ssim_json_perfect() {
        let json = r#"{"pooled_metrics": {"float_ms_ssim": {"mean": 1.0}}}"#;
        assert!(
            (parse_ms_ssim_from_json(json).unwrap_or_else(|| panic!("missing value")) - 1.0).abs()
                < 1e-6_f64
        );
    }

    #[test]
    fn test_parse_ms_ssim_json_integer() {
        let json = r#"{"pooled_metrics": {"float_ms_ssim": {"mean": 1}}}"#;
        assert!(
            (parse_ms_ssim_from_json(json).unwrap_or_else(|| panic!("missing value")) - 1.0).abs()
                < 1e-6_f64
        );
    }

    #[test]
    fn test_parse_ms_ssim_json_missing_key() {
        assert!(
            parse_ms_ssim_from_json(r#"{"pooled_metrics": {"vmaf": {"mean": 95.0}}}"#).is_none()
        );
    }

    #[test]
    fn test_parse_ms_ssim_json_empty() {
        assert!(parse_ms_ssim_from_json("").is_none());
    }

    #[test]
    fn test_parse_ms_ssim_json_no_pooled() {
        assert!(parse_ms_ssim_from_json(r#"{"float_ms_ssim": {"mean": 0.98}}"#).is_none());
    }

    #[test]
    fn test_parse_ms_ssim_json_rejects_out_of_range() {
        let too_high = r#"{"pooled_metrics": {"float_ms_ssim": {"mean": 1.2}}}"#;
        let negative = r#"{"pooled_metrics": {"float_ms_ssim": {"mean": -0.1}}}"#;
        assert!(parse_ms_ssim_from_json(too_high).is_none());
        assert!(parse_ms_ssim_from_json(negative).is_none());
    }

    #[test]
    fn pooled_metric_parsers_do_not_borrow_a_sibling_mean() {
        let json = r#"{
            "pooled_metrics": {
                "float_ms_ssim": {"min": 0.9},
                "vmaf": {"min": 90.0},
                "cambi": {"min": 0.0},
                "other": {"mean": 0.5}
            }
        }"#;

        assert!(parse_ms_ssim_from_json(json).is_none());
        assert!(ok_metric(parse_vmaf_mean_from_json(json)).is_none());
        assert!(ok_metric(parse_cambi_mean_from_json(json)).is_none());
    }

    // ── parse_ms_ssim_from_legacy ─────────────────────────────────────────

    #[test]
    fn test_parse_ms_ssim_legacy_typical() {
        let s = "[libvmaf] MS-SSIM score: 0.9856\n";
        assert!(
            (parse_ms_ssim_from_legacy(s).unwrap_or_else(|| panic!("missing value")) - 0.9856)
                .abs()
                < 1e-4_f64
        );
    }

    #[test]
    fn test_parse_ms_ssim_legacy_ms_ssim_variant() {
        let s = "ms_ssim score: 0.9732\n";
        assert!(
            (parse_ms_ssim_from_legacy(s).unwrap_or_else(|| panic!("missing value")) - 0.9732)
                .abs()
                < 1e-4_f64
        );
    }

    #[test]
    fn test_parse_ms_ssim_legacy_float_variant() {
        let s = "float_ms_ssim score: 0.9900\n";
        assert!(
            (parse_ms_ssim_from_legacy(s).unwrap_or_else(|| panic!("missing value")) - 0.99).abs()
                < 1e-4_f64
        );
    }

    #[test]
    fn test_parse_ms_ssim_legacy_no_match() {
        assert!(parse_ms_ssim_from_legacy("frame=100 fps=25\n").is_none());
    }

    #[test]
    fn test_parse_ms_ssim_legacy_empty() {
        assert!(parse_ms_ssim_from_legacy("").is_none());
    }

    #[test]
    fn test_parse_ms_ssim_legacy_missing_score_keyword() {
        assert!(parse_ms_ssim_from_legacy("MS-SSIM mean: 0.97\n").is_none());
    }

    // ── VMAF parser hardening ─────────────────────────────────────────────

    #[test]
    fn test_parse_vmaf_mean_with_whitespace() {
        let json = r#"{  "pooled_metrics" :  {  "vmaf" :  {  "mean" :  96.5  }  }  }"#;
        let r = ok_metric(parse_vmaf_mean_from_json(json));
        assert!(r.is_some());
        assert!((r.unwrap_or_else(|| panic!("missing value")) - 96.5).abs() < 1e-6_f64);
    }

    #[test]
    fn test_parse_vmaf_mean_perfect_100() {
        let json = r#"{"pooled_metrics": {"vmaf": {"mean": 100.0}}}"#;
        assert!((metric_value(parse_vmaf_mean_from_json(json)) - 100.0).abs() < 1e-6_f64);
    }

    // ── CAMBI parser hardening ────────────────────────────────────────────

    #[test]
    fn test_parse_cambi_mean_very_small() {
        let json =
            r#"{"frames":[{"metrics":{"cambi":0.01}}],"pooled_metrics":{"cambi":{"mean":0.01}}}"#;
        let r = ok_metric(parse_cambi_mean_from_json(json));
        assert!(r.is_some());
        assert!((r.unwrap_or_else(|| panic!("missing value")) - 0.01).abs() < 1e-6_f64);
    }

    #[test]
    fn test_parse_cambi_mean_empty() {
        assert!(ok_metric(parse_cambi_mean_from_json("")).is_none());
    }

    #[test]
    fn test_parse_cambi_mean_no_pooled() {
        assert!(ok_metric(parse_cambi_mean_from_json(r#"{"cambi": {"mean": 5.0}}"#)).is_none());
    }

    // ── common_even_metric_dimensions additional ──────────────────────────

    #[test]
    fn test_common_even_dimensions_identical() {
        let dims = common_even_metric_dimensions(1920, 1080, 1920, 1080);
        assert_eq!(dims, Some((1920, 1080)));
    }

    #[test]
    fn test_common_even_dimensions_output_smaller() {
        let dims = common_even_metric_dimensions(1920, 1080, 1280, 720);
        assert_eq!(dims, Some((1280, 720)));
    }

    #[test]
    fn test_common_even_dimensions_odd_values() {
        let dims = common_even_metric_dimensions(1921, 1081, 1921, 1081);
        assert_eq!(dims, Some((1920, 1080)));
    }
}
