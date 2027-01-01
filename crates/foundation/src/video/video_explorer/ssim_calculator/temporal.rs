//! Check every frame for outliers, sharing the final native measurement's decoder.
use super::{ToolBuilder, VideoMeasurements};
use crate::numeric_cast::usize_to_f64;
use anyhow::{Context, Result, ensure};
use std::{
    io::{BufRead, BufReader},
    path::Path,
};

// Compare each observation to its own source frame's limits. Retain the
// strongest relative signal together with the exact limit used for that frame.
fn observe(peak: &mut f64, limit: &mut Option<f64>, value: f64, threshold: f64) -> bool {
    if limit.is_none_or(|old| value * old > *peak * threshold) {
        *peak = value;
        *limit = Some(threshold);
    }
    value >= threshold
}

// A small chroma patch can disappear in a frame mean. Require the entire
// 4:2:0 footprint of one 16x16 block to shift together beyond the noise budget.
// Signed run lengths test every origin in one pass with one byte per column.
fn chroma_patch(a: &[u8], b: &[u8], width: usize, limit: f64) -> Option<f64> {
    if width < 8 || a.len() / width < 8 {
        return None;
    }
    // Every 8-row window intersects one of these rows. Ordinary encoder
    // noise rarely crosses the threshold for eight adjacent samples.
    let possible = a
        .chunks_exact(width)
        .zip(b.chunks_exact(width))
        .skip(7)
        .step_by(8)
        .any(|(before, after)| {
            let mut run = 0;
            for (&x, &y) in before.iter().zip(after) {
                if f64::from(x.abs_diff(y)) < limit {
                    run = 0;
                } else {
                    run += 1;
                    if run == 8 {
                        return true;
                    }
                }
            }
            false
        });
    if !possible {
        return None;
    }
    let mut columns = vec![0_i8; width];
    for (y, (before, after)) in a.chunks_exact(width).zip(b.chunks_exact(width)).enumerate() {
        let mut run = 0_i8;
        for (x, column) in columns.iter_mut().enumerate() {
            let delta = f64::from(after[x]) - f64::from(before[x]);
            *column = if delta >= limit {
                (*column).max(0).saturating_add(1)
            } else if delta <= -limit {
                (*column).min(0).saturating_sub(1)
            } else {
                0
            };
            run = match *column {
                8.. => run.max(0) + 1,
                ..=-8 => run.min(0) - 1,
                _ => 0,
            };
            if run.abs() == 8 {
                // Only the first qualifying window needs its exact minimum.
                let mut floor = u8::MAX;
                for row in y - 7..=y {
                    let end = row * width + x;
                    for i in end - 7..=end {
                        floor = floor.min(a[i].abs_diff(b[i]));
                    }
                }
                return Some(f64::from(floor));
            }
        }
    }
    None
}

// Each partial sum is bounded by 65536 * 255. Keep the inner loop vectorizable
// even with overflow checks enabled, and widen before summing a whole plane.
fn plane_error(src: &[u8], dst: &[u8]) -> (i64, usize) {
    const BLOCK: usize = 65536;
    let (mut signed, mut absolute) = (0i64, 0usize);
    for (a, b) in src.chunks(BLOCK).zip(dst.chunks(BLOCK)) {
        let (mut bias, mut error) = (0i32, 0u32);
        for (&before, &after) in a.iter().zip(b) {
            bias = bias.wrapping_add(i32::from(after) - i32::from(before));
            error = error.wrapping_add(u32::from(before.abs_diff(after)));
        }
        signed += i64::from(bias);
        absolute += crate::numeric_cast::u32_to_usize_sat(error);
    }
    (signed, absolute)
}

// A single missing shot can have zero signed bias, the same gradients and a high VMAF.
// Compare a grossly mismatched pair with an adjacent frame where the streams agree.
// A hold across a cut or a reciprocal frame swap is evidence of changed order.
#[derive(Default)]
struct Transition {
    source: Vec<u8>,
    pending: Vec<u8>,
}

impl Transition {
    fn inspect(
        &mut self,
        src: &[u8],
        dst: &[u8],
        error: usize,
        frame: usize,
        already_rejected: bool,
    ) -> Option<(usize, usize)> {
        // These are plane totals at the same 8-bit resolution as the spatial checks.
        // Allow two levels of encoder noise. Require at least 1/8 of full scale
        // of mean absolute change, not a single bright pixel or a low frame score.
        let hold = 2 * src.len();
        let cut = 32 * src.len();
        let inconsistent = |anchor: &[u8], a: &[u8], b: &[u8]| {
            let left = plane_error(anchor, a).1;
            let right = plane_error(anchor, b).1;
            left.min(right) <= hold && left.max(right) >= cut
        };
        if error <= hold {
            // A bad first frame or the far side of a displaced shot needs its
            // following neighbor. Never vote a second time on a rejected frame.
            let previous =
                !self.pending.is_empty() && inconsistent(src, &self.source, &self.pending);
            self.pending.clear();
            self.source.clear();
            self.source.extend_from_slice(src);
            return previous.then(|| (frame - 1, 1));
        }
        let suspect = !already_rejected && error >= cut;
        // Two distinct shots between unrelated neighbors have no hold to
        // compare against. Require both cross-matches, not just a large error.
        if suspect
            && !self.pending.is_empty()
            && plane_error(&self.pending, src).1 <= hold
            && plane_error(&self.source, dst).1 <= hold
        {
            self.source.clear();
            self.pending.clear();
            return Some((frame - 1, 2));
        }
        let missing = suspect
            && self.pending.is_empty()
            && !self.source.is_empty()
            && inconsistent(&self.source, src, dst);
        self.source.clear();
        self.pending.clear();
        if suspect && !missing {
            self.source.extend_from_slice(src);
            self.pending.extend_from_slice(dst);
        }
        missing.then_some((frame, 1))
    }
}

fn scan(
    mut reader: impl BufRead,
    w: usize,
    h: usize,
    step: usize,
    rescore: Option<blake3::Hash>,
) -> Result<(VideoMeasurements, usize, Option<blake3::Hash>)> {
    let stride = w
        .checked_mul(h.checked_add(2).context("Invalid frame height")?)
        .filter(|&v| v <= 256 * 1024 * 1024 / 3 && w >= 2 && h >= 2)
        .context("Invalid or excessive frame pair dimensions")?;
    let area = w * h;
    let mut spatial = VideoMeasurements::default();
    let mut transition = Transition::default();
    let chroma_budget =
        255.0 / 10.0_f64.powf(crate::constants::EXPLORATION_PSNR_UV_SANITY_FLOOR / 20.0);
    let mut pair = vec![0u8; stride * 3];
    // The first pass already checks every pixel. Bind a rescore to the exact
    // decoded pairs so it need not repeat the gradient and patch calculations.
    let mut fingerprint = (step > 1 || rescore.is_some()).then(blake3::Hasher::new);
    let mut histogram = vec![0usize; 255 * 16 + 1];
    let mut bias = [0.0; 3];
    let mut edge_loss = 0.;
    let (mut count, mut worst) = (0usize, 0);
    let (mut peak, mut sampled) = (0usize, 0);
    let planes = [
        (0, area),
        (stride, area / 4),
        (stride + stride / 4, area / 4),
    ];
    while !reader.fill_buf()?.is_empty() {
        crate::batch_control::checkpoint()?;
        reader
            .read_exact(&mut pair)
            .context("Truncated frame pair")?;
        let (a, b) = pair.split_at(pair.len() / 2);
        // Interleave without repeating the last frame. A black/white footer marks
        // each side so even a two-frame discrepancy cannot masquerade as a pair.
        ensure!(
            a[area] < 128 && b[area] >= 128,
            "Unpaired frame at index {count}"
        );
        if let Some(hash) = &mut fingerprint {
            hash.update(&pair);
            if rescore.is_some() {
                count += 1;
                continue;
            }
        }
        let mut error = 0usize;
        let mut luma_error = 0;
        let mut shift = 0.0_f64;
        let mut chroma_changed = false;
        for (sum, (offset, n)) in bias.iter_mut().zip(planes) {
            let (src, dst) = (&a[offset..offset + n], &b[offset..offset + n]);
            if src == dst {
                continue;
            }
            chroma_changed |= offset != 0;
            let (signed, delta) = plane_error(src, dst);
            error += delta;
            if offset == 0 {
                luma_error = delta;
            }
            let signed = crate::numeric_cast::i64_to_f64(signed);
            *sum += signed;
            shift = shift.max(signed.abs() / usize_to_f64(n));
        }
        let previous_defects = spatial.defect_frames;
        if error > 0 {
            let mut local = crate::candidate_trace::Scores::default();
            // Ignore weak texture in video. One 16x16 tile must have at least
            // 512 levels of total gradient before flattening can veto a frame.
            let attenuation = crate::image::image_metrics::luma_gradients(
                &a[..area],
                &b[..area],
                w,
                true,
                &mut local,
            );
            edge_loss += crate::numeric_cast::u64_to_f64(attenuation);
            let drop = local.tile_loss.unwrap_or_default();
            let steps = local.tile_steps.unwrap_or_default();
            let bias_limit = local.bias_limit.context("Missing source color threshold")?;
            let color = observe(
                &mut spatial.plane_bias,
                &mut spatial.bias_limit,
                shift,
                bias_limit,
            );
            let ramp = observe(
                &mut spatial.tile_steps,
                &mut spatial.steps_limit,
                steps,
                local.steps_limit.context("Missing source ramp threshold")?,
            );
            let detail = observe(
                &mut spatial.detail_drop,
                &mut spatial.loss_limit,
                drop,
                local
                    .loss_limit
                    .context("Missing source detail threshold")?,
            );
            spatial.local_frames.detail += usize::from(detail);
            spatial.local_frames.steps += usize::from(ramp);
            spatial.local_frames.both += usize::from(detail && ramp);
            // Keep the first patch as evidence, but never carry it into a later frame's vote.
            let mut patch = false;
            if chroma_changed && (spatial.patch_bias.is_none() || !(color || ramp || detail)) {
                let limit = chroma_budget * (bias_limit / 2.0);
                for (start, size) in &planes[1..] {
                    let range = *start..*start + *size;
                    if let Some(floor) = chroma_patch(&a[range.clone()], &b[range], w / 2, limit) {
                        spatial.patch_bias.get_or_insert(floor);
                        spatial.patch_limit.get_or_insert(limit);
                        patch = true;
                        break;
                    }
                }
            }
            if color || patch || ramp || detail {
                spatial.defect_frames += 1;
                let reason = if color || patch {
                    "color_shift"
                } else if ramp {
                    "ramp_steps"
                } else {
                    "detail_loss"
                };
                spatial.defect.get_or_insert((reason, count + 1));
            }
        }
        if let Some((frame, affected)) = transition.inspect(
            &a[..area],
            &b[..area],
            luma_error,
            count + 1,
            spatial.defect_frames != previous_defects,
        ) {
            spatial.defect_frames += affected;
            if spatial.defect.is_none_or(|(_, earlier)| frame < earlier) {
                spatial.defect = Some(("temporal_change", frame));
            }
        }
        if count.is_multiple_of(step) {
            sampled = sampled.max(error);
        }
        count += 1;
        if error > peak || count == 1 {
            peak = error;
            worst = count;
        }
        let plane_len = area * 3 / 2;
        histogram[(error * 16 + plane_len / 2) / plane_len] += 1;
    }
    ensure!(count > 0, "Missing temporal evidence");
    if let Some(expected) = rescore {
        ensure!(
            fingerprint.is_some_and(|hash| hash.finalize() == expected),
            "Decoded frame pairs changed during quality rescore"
        );
        spatial.checked_frames = Some(usize_to_f64(count));
        return Ok((spatial, count, None));
    }
    let quantile = |percent: usize| {
        let rank = (count * percent).div_ceil(100);
        let mut seen = 0;
        let bin = histogram
            .iter()
            .position(|n| {
                seen += n;
                seen >= rank
            })
            .unwrap_or(0);
        usize_to_f64(bin) / 16.
    };
    let (q1, q3) = (quantile(25), quantile(75));
    let frames = usize_to_f64(count);
    let pixels = frames * usize_to_f64(area);
    let max_error = usize_to_f64(peak) / usize_to_f64(area * 3 / 2);
    // An extreme upper outlier outside sampled frames requests a rescore.
    let expand = peak > sampled && max_error > 1.0 && max_error > (q3 - q1).mul_add(3.0, q3);
    Ok((
        VideoMeasurements {
            checked_frames: Some(frames),
            worst_frame: Some(usize_to_f64(worst)),
            frame_peak: Some(max_error),
            frame_p95: Some(quantile(95)),
            bias_y: Some(bias[0] / pixels),
            bias_u: Some(4. * bias[1] / pixels),
            bias_v: Some(4. * bias[2] / pixels),
            vid_edge_loss: Some(edge_loss / (frames * usize_to_f64(2 * area - w - h))),
            full_scan: Some(f64::from(u8::from(expand))),
            ..spatial
        },
        count,
        fingerprint.filter(|_| expand).map(|h| h.finalize()),
    ))
}

fn measure(
    input: &Path,
    output: &Path,
    size: (u32, u32),
    scoring_step: Option<usize>,
    rescore: Option<blake3::Hash>,
    native_cambi: bool,
) -> Result<(VideoMeasurements, Option<blake3::Hash>)> {
    let (width, height) = size;
    let step = scoring_step.unwrap_or(1);
    // Feed full scoring-resolution frames through the existing paired decode.
    // A 128 px proxy can erase one-pixel texture before the gate sees it.
    let (w, h) = (width as usize, height as usize);
    let graph = if scoring_step.is_some() {
        super::metric_graph(width, height, step, true, true)
    } else {
        "[0:v:0]null[proxy0];[1:v:0]null[proxy1]".into()
    };
    let proxy = format!("scale={w}:{h}:flags=area,format=yuv420p,pad=iw:ih+2:0:0");
    let mut filter = format!(
        "{graph};\
        [proxy0]{proxy}:white,settb=1/2,setpts=2*N+1[d];\
        [proxy1]{proxy}:black,settb=1/2,setpts=2*N[r];[r][d]interleave"
    );
    if native_cambi {
        // These branches receive the streams at native depth. Never feed them the
        // padded 8-bit planes or start a third multi-threaded VMAF worker pool.
        for (stream, log) in [("[0:V:0]", "trial.json"), ("[1:V:0]", "source.json")] {
            filter.push(';');
            filter.push_str(&super::cambi_filter(stream, step, 1, log));
            filter.push_str(",nullsink");
        }
    }
    // Only numeric libvmaf evidence goes to private scratch. Frame data stays on a pipe.
    let dir = crate::media_conversion_gate::private_media_tempdir("pemia-vmaf-")?;
    let mut cmd = crate::ffmpeg_builder::FfmpegBuilder::new()
        .arg("-nostdin")
        .arg("-xerror")
        .arg("-nostats")
        .input(&std::path::absolute(output)?)
        .input(&std::path::absolute(input)?)
        .arg("-filter_complex")
        .arg(&filter)
        .arg("-c:v")
        .arg("rawvideo")
        .arg("-fps_mode")
        .arg("passthrough")
        .arg("-threads")
        .arg("1")
        .arg("-f")
        .arg("rawvideo")
        .output_pipe()
        .build();
    cmd.current_dir(dir.path());
    let (process, pipe) =
        crate::process_runner::ManagedProcess::spawn_captured_binary_stdout(&mut cmd)?;
    let (mut result, count, expand, chroma) = std::thread::scope(|scope| -> Result<_> {
        let reader = scope.spawn(move || scan(BufReader::new(pipe), w, h, step, rescore));
        let out = process.wait_timeout(
            crate::process_runner::video_process_hard_timeout(),
            "final video quality",
        )?;
        let samples = reader
            .join()
            .map_err(|_| anyhow::anyhow!("Video sample reader failed"))?;
        // A failed tool also closes the pipe. Keep its numeric status for the
        // anonymous receipt instead of letting a secondary short read hide it.
        if !out.status.success() {
            return Err(
                anyhow::Error::msg(out.status).context("Incomplete paired frame measurement")
            );
        }
        let (scores, count, expand) = samples?;
        let chroma = if scoring_step.is_some() {
            Some(super::parse_psnr_uv(out.status, &out.stderr)?.context("Missing final PSNR U/V")?)
        } else {
            None
        };
        Ok((scores, count, expand, chroma))
    })?;
    if scoring_step.is_none() {
        result.full_scan = None;
        return Ok((result, None));
    }
    let report =
        std::fs::File::open(dir.path().join("vmaf.json")).context("Missing final VMAF report")?;
    let (mean, harmonic, n) = super::vmaf_scores(BufReader::new(report))?;
    let expected = count.div_ceil(step);
    ensure!(
        expected == n,
        "Incomplete VMAF frame coverage: measured {n}, expected {expected} from {count} frame pairs at step {step}"
    );
    result.mean = Some(mean);
    result.harmonic = Some(harmonic);
    result.chroma = chroma;
    if native_cambi {
        let read = |name: &str| -> Result<_> {
            let report = std::fs::read_to_string(dir.path().join(name))
                .context("Missing paired CAMBI report")?;
            super::parse_cambi_observation(&report, Some(step))?
                .context("Incomplete paired CAMBI measurement")
        };
        result.banding = Some(super::Banding::from_scores(
            read("source.json")?,
            read("trial.json")?,
            count,
            step,
        )?);
    }
    Ok((result, expand))
}

pub(in super::super) fn spatial_check(input: &Path, output: &Path) -> Result<VideoMeasurements> {
    let size = super::resolve_common_metric_dimensions(input, output)?;
    let (pair, _) = measure(input, output, size, None, None, false)?;
    Ok(pair)
}

pub(in super::super) fn final_quality_pair(
    input: &Path,
    output: &Path,
    sample_rate: usize,
    banding_size: Option<(u32, u32)>,
) -> Result<VideoMeasurements> {
    let size = super::resolve_common_metric_dimensions(input, output)?;
    let native_cambi =
        banding_size == Some(size) && super::cambi_resolution_supported(size.0, size.1);
    let (mut pair, expand) = measure(
        input,
        output,
        size,
        Some(sample_rate.max(1)),
        None,
        native_cambi,
    )?;
    if let Some(expected) = expand {
        crate::batch_control::checkpoint()?;
        tracing::info!(
            "Unsampled video error outlier. Rechecking every frame at full measurement resolution"
        );
        let (full, _) = measure(input, output, size, Some(1), Some(expected), false)?;
        ensure!(
            pair.checked_frames == full.checked_frames,
            "Changed frame coverage during rescore"
        );
        pair.mean = pair.mean.zip(full.mean).map(|(a, b)| a.min(b));
        pair.harmonic = pair.harmonic.zip(full.harmonic).map(|(a, b)| a.min(b));
        pair.chroma = pair
            .chroma
            .zip(full.chroma)
            .map(|((u, v), (x, y))| (u.min(x), v.min(y)));
    }
    Ok(pair)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_distinct_shots_cannot_trade_places() -> Result<()> {
        const W: usize = 64;
        const PAIR: usize = W * (W + 2) * 3;
        let mut stream = vec![128; 4 * PAIR];
        for (index, pair) in stream.as_chunks_mut::<PAIR>().0.iter_mut().enumerate() {
            let (src, dst) = pair.split_at_mut(PAIR / 2);
            src[W * W] = 16;
            if index == 1 || index == 2 {
                for (x, value) in src[..W * W].iter_mut().enumerate() {
                    *value = if (x % W < W / 2) == (index == 1) {
                        64
                    } else {
                        192
                    };
                }
                dst[..W * W].copy_from_slice(&src[..W * W]);
            }
        }
        let check = |data: &[u8]| -> Result<_> {
            let proof = scan(data, W, W, 4, None)?.0;
            Ok((proof.defect, proof.defect_frames))
        };
        assert_eq!(check(&stream)?, (None, 0));
        // The surrounding gray frames match neither shot. Both cuts and the
        // per-frame means survive, but the two images are in the wrong order.
        for pair in stream[PAIR..3 * PAIR].as_chunks_mut::<PAIR>().0 {
            for value in &mut pair[PAIR / 2..PAIR / 2 + W * W] {
                *value = 255 - *value;
            }
        }
        assert_eq!(check(&stream)?, (Some(("temporal_change", 2)), 2));
        Ok(())
    }

    fn synthetic_ffv1(path: std::path::PathBuf, filter: &str) -> Result<std::path::PathBuf> {
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-nostdin", "-v", "error", "-f", "lavfi", "-i", filter, "-c:v", "ffv1", "-threads",
                "1",
            ])
            .arg(&path)
            .status()?;
        ensure!(status.success(), "Synthetic movie generation failed");
        Ok(path)
    }

    #[test]
    #[ignore = "requires FFmpeg with libvmaf"]
    fn paired_alternating_shots_keep_native_frame_order() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let movie = |name: &str, a: usize, b: usize| -> Result<_> {
            let path = dir.path().join(name);
            let filter = format!(
                "nullsrc=s=320x320:r=24:d=2,format=yuv420p,geq=lum='40+floor(if(eq(N,{a}),X,if(eq(N,{b}),319-X,Y))/2)':cb=128:cr=128"
            );
            synthetic_ffv1(path, &filter)
        };
        let src = movie("source.mkv", 5, 6)?;
        let dst = movie("swap.mkv", 6, 5)?;
        let control = final_quality_pair(&src, &src, 4, Some((320, 320)))?;
        assert_eq!(control.defect, None);
        for step in [1, 4] {
            let proof = final_quality_pair(&src, &dst, step, Some((320, 320)))?;
            assert_eq!(proof.checked_frames, Some(48.0));
            assert_eq!(
                (proof.defect, proof.defect_frames),
                (Some(("temporal_change", 6)), 2)
            );
        }
        Ok(())
    }

    #[test]
    fn adjacent_shots_match_even_when_the_frame_mean_does_not_change() -> Result<()> {
        const W: usize = 320;
        const H: usize = 32;
        let check = |shot: &[usize], output: &[usize], n: usize, step: usize| -> Result<_> {
            let mut bytes = vec![128; n * W * (H + 2) * 3];
            for (i, pair) in bytes
                .as_chunks_mut::<{ W * (H + 2) * 3 }>()
                .0
                .iter_mut()
                .enumerate()
            {
                let (a, b) = pair.split_at_mut(W * (H + 2) * 3 / 2);
                a[W * H] = 16;
                let level = |x: usize, cuts: &[usize]| {
                    let x = if cuts.contains(&i) { W - 1 - x } else { x };
                    40 + u8::try_from(x / 2).unwrap()
                };
                for j in 0..W * H {
                    a[j] = level(j % W, shot);
                    // Do not depend on bit-identical holds, lossless encodes or frame hashes.
                    b[j] = level(j % W, output) + u8::from(!i.is_multiple_of(2));
                }
            }
            let (proof, count, _) = scan(&bytes[..], W, H, step, None)?;
            assert_eq!(count, n);
            Ok((proof.defect, proof.defect_frames))
        };
        for step in [1, 4] {
            for good in [&[][..], &[5], &[0, 5, 6, 47]] {
                assert_eq!(check(good, good, 48, step)?, (None, 0));
            }
            for (source, output, first, count) in [
                (&[5][..], &[][..], 6, 1),
                (&[5], &[6], 6, 2),
                (&[], &[5], 6, 1),
                (&[0], &[], 1, 1),
                (&[47], &[], 48, 1),
            ] {
                assert_eq!(
                    check(source, output, 48, step)?,
                    (Some(("temporal_change", first)), count)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn lookahead_preserves_the_first_bad_frame_without_recounting() -> Result<()> {
        let mut stream = vec![128; 2 * 64 * 66 * 3];
        for (i, pair) in stream
            .as_chunks_mut::<{ 64 * 66 * 3 }>()
            .0
            .iter_mut()
            .enumerate()
        {
            let (src, dst) = pair.split_at_mut(64 * 66 * 3 / 2);
            src[64 * 64] = 16;
            for line in dst[..64 * 64].as_chunks_mut::<64>().0 {
                line[..32].fill(192);
                line[32..].fill(64);
            }
            src[..64 * 64].copy_from_slice(&dst[..64 * 64]);
            if i == 0 {
                src[..64 * 64].reverse();
            } else {
                dst[64 * 66..][..32 * 32].fill(136);
            }
        }
        let proof = scan(&stream[..], 64, 64, 1, None)?.0;
        assert_eq!(proof.defect, Some(("temporal_change", 1)));
        assert_eq!(proof.defect_frames, 2);
        Ok(())
    }

    #[test]
    fn wide_strip_crossing_tile_rows_preserves_the_same_veto() -> Result<()> {
        for (w, h) in [(320, 114), (114, 320)] {
            let check = |top: usize, split: bool| -> Result<_> {
                let mut pair = vec![128; w * (h + 2) * 3];
                let (a, b) = pair.split_at_mut(w * (h + 2) * 3 / 2);
                a[w * h] = 16;
                for i in 0..w * h {
                    let (x, line) = if w > h {
                        (i % w, i / w)
                    } else {
                        (i / w, i % w)
                    };
                    a[i] = 40 + u8::try_from(x / 2)?;
                    let offset = top + if split { 16 } else { 8 };
                    b[i] = if (top..top + 8).contains(&line) || (offset..offset + 8).contains(&line)
                    {
                        40 + 8 * u8::try_from((x + 8) / 16)?
                    } else {
                        a[i]
                    };
                }
                Ok(scan(&pair[..], w, h, 1, None)?.0)
            };
            assert_eq!(
                check(80, true)?.defect,
                None,
                "do not join separated strips"
            );
            for top in 80..96 {
                let proof = check(top, false)?;
                assert_eq!(
                    proof.defect,
                    Some(("ramp_steps", 1)),
                    "top={top}, peak={}",
                    proof.tile_steps
                );
                assert_eq!(proof.tile_steps, 32.0, "top={top}");
            }
        }
        Ok(())
    }

    #[test]
    fn plane_error_keeps_signed_and_absolute_totals_across_blocks() {
        let mut a = vec![0; 131_073];
        let mut b = vec![255; a.len()];
        a[65_536..].fill(255);
        b[65_536..].fill(0);
        assert_eq!(plane_error(&a, &b), (-255, 131_073 * 255));
        assert_eq!(plane_error(&b, &a), (255, 131_073 * 255));
    }

    #[test]
    fn rescore_is_bound_to_luma_and_chroma_of_every_pair() -> Result<()> {
        let mut pair = vec![128u8; 16 * 18 * 3];
        pair[16 * 16] = 16;
        let mut stream = pair.repeat(8);
        let second = &mut stream[pair.len()..2 * pair.len()];
        second[pair.len() / 2..][..256].fill(158);
        let (_, count, digest) = scan(&stream[..], 16, 16, 3, None)?;
        assert!(digest.is_some());
        assert_eq!(scan(&stream[..], 16, 16, 1, digest)?.1, count);
        for offset in [0, pair.len() / 2, 16 * 18, pair.len() - 1] {
            stream[offset] ^= 1;
            assert!(scan(&stream[..], 16, 16, 1, digest).is_err());
            stream[offset] ^= 1;
        }
        Ok(())
    }

    #[test]
    fn contours_and_flattening_need_new_local_evidence() -> Result<()> {
        let check = |reference: fn(u8, u8) -> u8, candidate: fn(u8, u8) -> u8| -> Result<_> {
            let mut pair = vec![128; 64 * 66 * 3];
            let (a, b) = pair.split_at_mut(64 * 66 * 3 / 2);
            a[64 * 64] = 16;
            for y in 0..64_u8 {
                for x in 0..64_u8 {
                    let i = usize::from(y) * 64 + usize::from(x);
                    a[i] = reference(x, y);
                    b[i] = candidate(x, y);
                }
            }
            Ok(scan(&pair[..], 64, 64, 1, None)?.0.defect.map(|d| d.0))
        };
        let ramp = |x, y| 64 + u8::midpoint(x, y);
        let steps = |x, y| 64 + (x + y) / 8 * 4;
        let lines = |x, _| 96 + 8 * (x % 2);
        let noisy = |x: u8, y: u8| 99 + (x.wrapping_mul(13) ^ y.wrapping_mul(29)) % 3;
        assert_eq!(check(ramp, ramp)?, None);
        assert_eq!(check(steps, steps)?, None);
        // Same error magnitude and histogram, but only the aligned plateaus
        // introduce sustained two-level contours.
        let flat = |_, _| 128;
        assert_eq!(check(flat, |x, y| 127 + 2 * ((x + y) % 2))?, None);
        assert_eq!(
            check(flat, |x, y| 127 + 2 * (((x + y) / 8) % 2))?,
            Some("ramp_steps")
        );
        assert_eq!(check(steps, |x, y| 65 + (x + y) / 8 * 4)?, None);
        assert_eq!(check(ramp, |x, y| 64 + u8::midpoint(x, y) + (y % 2))?, None);
        assert_eq!(check(lines, |x, y| 96 + 8 * (x % 2) + (y % 2))?, None);
        assert_eq!(
            check(noisy, |x, y| 101
                - (x.wrapping_mul(13) ^ y.wrapping_mul(29)) % 3)?,
            None
        );
        // Even a one-code change can erase fine dither. Retain this candidate veto
        // without inferring whether the missing texture was intentional.
        assert_eq!(check(noisy, |_, _| 100)?, Some("detail_loss"));
        let wide = |x: u8, _| 64 + 8 * ((x + 8) / 16);
        assert_eq!(check(|x, _| 64 + x / 2, wide)?, Some("ramp_steps"));
        assert_eq!(
            check(|_, y| 96 - y / 2, |_, y| 96 - 8 * ((y + 8) / 16))?,
            Some("ramp_steps")
        );
        assert_eq!(check(wide, wide)?, None);
        assert_eq!(check(flat, |x, _| if x < 32 { 124 } else { 132 })?, None);
        assert_eq!(check(ramp, steps)?, Some("ramp_steps"));
        assert_eq!(check(lines, |_, _| 100)?, Some("detail_loss"));
        Ok(())
    }

    #[test]
    fn local_counters_include_overlap_without_double_counting() -> Result<()> {
        let mut stream = Vec::new();
        for (texture, stairs) in [(false, false), (true, true), (true, false), (false, true)] {
            let mut pair = vec![128; 64 * 66 * 3];
            let (a, b) = pair.split_at_mut(64 * 66 * 3 / 2);
            a[64 * 64] = 16;
            for (i, (src, dst)) in a[..4096].iter_mut().zip(b.iter_mut()).enumerate() {
                let x = u8::try_from(i % 64)?;
                let y = u8::try_from(i / 64)?;
                *src = if x < 32 { 99 + (x + y) % 2 * 2 } else { 64 + x };
                *dst = match x {
                    0..32 if texture => 100,
                    32.. if stairs => 64 + x / 2 * 2,
                    _ => *src,
                };
            }
            stream.extend(pair);
        }
        let (measured, n, _) = scan(&stream[..], 64, 64, 3, None)?;
        assert_eq!((n, measured.defect_frames), (4, 3));
        let counts = measured.local_frames;
        assert_eq!((counts.detail, counts.steps, counts.both), (2, 2, 1));
        Ok(())
    }

    #[test]
    fn weak_noise_and_low_contrast_texture_have_distinct_evidence() -> Result<()> {
        let (w, h) = (64, 64);
        let mut pair = vec![128_u8; w * (h + 2) * 3];
        pair[w * h] = 16;
        let same = pair.clone();
        for contrast in [1, 2] {
            // Flatten a single 16x16 checkerboard on a frame outside the VMAF sample.
            for y in 0_usize..16 {
                for x in 0_usize..16 {
                    pair[y * w + x] = if (x + y).is_multiple_of(2) {
                        127
                    } else {
                        127 + contrast
                    };
                }
            }
            let mut stream = same.clone();
            stream.extend_from_slice(&pair);
            stream.extend_from_slice(&same);
            let (proof, count, _) = scan(&stream[..], w, h, 3, None)?;
            assert_eq!(count, 3);
            assert_eq!(proof.worst_frame, Some(2.0));
            assert!(proof.frame_peak.is_some_and(|mean| mean < 0.05));
            if contrast == 1 {
                assert_eq!(proof.defect, None);
                assert_eq!(proof.defect_frames, 0);
            } else {
                assert_eq!(proof.defect, Some(("detail_loss", 2)));
                assert_eq!(proof.defect_frames, 1);
                assert_eq!(proof.bias_y, Some(0.0));
                assert!(proof.detail_drop >= 1.0);
            }
        }
        Ok(())
    }

    #[test]
    fn chroma_patch_has_no_grid_alignment_blind_spots() -> Result<()> {
        let (w, h) = (66, 50);
        let stride = w * (h + 2);
        let mut pair = vec![128; stride * 3];
        pair[w * h] = 16;
        let half = pair.len() / 2;
        for offset in [stride, stride + stride / 4] {
            for value in [118, 138] {
                for (x, y) in [(0, 0), (1, 5), (7, 7), (w / 2 - 8, h / 2 - 8)] {
                    pair[half..].fill(128);
                    let first = half + offset + y * (w / 2) + x;
                    for row in 0..8 {
                        let start = first + row * w / 2;
                        pair[start..start + 8].fill(value);
                    }
                    let check = |frame: &[u8]| scan(frame, w, h, 4, None).map(|m| m.0);
                    let proof = check(&pair)?;
                    assert_eq!(
                        proof.defect,
                        Some(("color_shift", 1)),
                        "{offset} {value} {x} {y}"
                    );
                    assert_eq!(proof.patch_bias, Some(10.0));
                    for opposite in [128, if value == 118 { 138 } else { 118 }] {
                        pair[first + 4 * (w / 2) + 3] = opposite;
                        assert!(check(&pair)?.defect.is_none());
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn local_chroma_shift_can_hide_in_a_passing_frame_mean() -> Result<()> {
        let (w, h) = (64, 64);
        let stride = w * (h + 2);
        let mut pair = vec![128; stride * 3];
        pair[w * h] = 16;
        let first = pair.len() / 2 + stride;
        for row in pair[first..].chunks_mut(w / 2).take(8) {
            row[..8].fill(138);
        }
        let (proof, _, _) = scan(&pair[..], w, h, 1, None)?;
        assert!(proof.plane_bias < proof.bias_limit.unwrap());
        assert_eq!(proof.patch_bias, Some(10.0));
        assert_eq!(proof.defect, Some(("color_shift", 1)));
        let affected = pair.clone();
        pair[first] = 118;
        assert!(scan(&pair[..], w, h, 1, None)?.0.defect.is_none());
        let mixed = [&affected[..], &pair, &affected].concat();
        let (proof, _, _) = scan(&mixed[..], w, h, 2, None)?;
        assert_eq!(proof.defect_frames, 2);
        assert_eq!(proof.defect, Some(("color_shift", 1)));
        Ok(())
    }

    #[test]
    fn synthetic_frame_evidence_is_directional_and_complete() -> Result<()> {
        let a = [0u8, 10, 0, 10, 16, 16, 16, 16, 110, 128, 120, 128];
        let b = [5u8, 5, 5, 5, 235, 235, 235, 235, 120, 128, 110, 128];
        let bytes = [a, b].concat();
        let (evidence, n, rescore) = scan(&bytes[..], 2, 2, 3, None)?;
        assert!(rescore.is_none());
        assert_eq!(n, 1);
        assert_eq!(evidence.bias_y, Some(0.0));
        assert_eq!(evidence.bias_u, Some(10.0));
        assert_eq!(evidence.bias_v, Some(-10.0));
        assert_eq!(evidence.vid_edge_loss, Some(5.0));
        assert_eq!(evidence.frame_p95, Some(6.6875));
        assert!(scan(&bytes[..23], 2, 2, 3, None).is_err());
        assert!(scan(&[a, a].concat()[..], 2, 2, 3, None).is_err());
        assert!(scan(&[][..], 2, 2, 3, None).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires FFmpeg with libvmaf"]
    fn paired_visual_defects_and_clean_controls() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let make = |name: &str, luma: &str, chroma: u8, size: &str| -> Result<_> {
            let path = dir.path().join(name);
            let filter = format!(
                "nullsrc=s={size}:r=2:d=1,format=yuv420p,geq=lum='{luma}':cb={chroma}:cr=128"
            );
            synthetic_ffv1(path, &filter)
        };
        let fine_hd = make(
            "fine_hd.mkv",
            "if(lt(X,16)*lt(Y,16),32+16*mod(X,2),40)",
            128,
            "1920x1080",
        )?;
        let flat_hd = make("flat_hd.mkv", "40", 128, "1920x1080")?;
        assert_eq!(
            spatial_check(&fine_hd, &flat_hd)?.defect,
            Some(("detail_loss", 1))
        );
        let encode = |name: &str, luma: &str, chroma: u8| make(name, luma, chroma, "256x224");
        let ramp = encode("ramp.mkv", "32+floor(X/2)", 128)?;
        let shifted = encode("shift.mkv", "32+floor(X/2)", 131)?;
        let steps = encode("steps.mkv", "32+4*floor(X/8)", 128)?;
        let texture = encode("texture.mkv", "32+16*mod(floor(X/4),2)", 128)?;
        let fine = encode("fine.mkv", "if(lt(X,16)*lt(Y,16),32+16*mod(X,2),40)", 128)?;
        let flat = encode("flat.mkv", "40", 128)?;
        let control = encode("control.mkv", "32+floor(X/2)", 129)?;
        for (a, b, reason) in [
            (&ramp, &steps, Some("ramp_steps")),
            (&texture, &flat, Some("detail_loss")),
            (&fine, &flat, Some("detail_loss")),
            (&ramp, &shifted, Some("color_shift")),
            (&ramp, &control, None),
            (&ramp, &ramp, None),
        ] {
            let proof = spatial_check(a, b)?;
            assert_eq!(proof.defect.map(|d| d.0), reason);
            assert_eq!(proof.checked_frames, Some(2.0));
        }
        let off_grid = synthetic_ffv1(
            dir.path().join("chroma.mkv"),
            "nullsrc=s=256x224:r=2:d=1,format=yuv420p,geq=lum='32+floor(X/2)':cb='128+10*between(X,1,8)*between(Y,3,10)':cr=128",
        )?;
        let patch = final_quality_pair(&ramp, &off_grid, 1, None)?;
        assert_eq!(patch.defect, Some(("color_shift", 1)));
        assert_eq!(patch.defect_frames, 2);
        let high_score = final_quality_pair(&ramp, &shifted, 1, None)?;
        assert!(high_score.mean.is_some_and(|v| v > 86.0));
        assert!(high_score.chroma.is_some_and(|(u, v)| u > 30.0 && v > 30.0));
        assert_eq!(high_score.defect, Some(("color_shift", 1)));
        let smooth = make("smooth.mkv", "32+floor(X/2)", 128, "384x256")?;
        let wide = make("wide.mkv", "32+8*floor((X+8)/16)", 128, "384x256")?;
        let coarse = final_quality_pair(&smooth, &wide, 1, Some((384, 256)))?;
        assert!(coarse.mean.is_some_and(|v| v > 86.0));
        assert!(coarse.banding.is_some_and(|scores| scores.added <= 1.0));
        assert_eq!(
            coarse.defect,
            Some(("ramp_steps", 1)),
            "mean={:?}, banding={:?}, steps={:?}",
            coarse.mean,
            coarse.banding,
            coarse.tile_steps
        );
        let subtle = encode(
            "subtle.mkv",
            "if(lt(X,16)*lt(Y,16),39+2*mod(X+Y,2),40)",
            128,
        )?;
        let flattened = final_quality_pair(&subtle, &flat, 1, None)?;
        assert!(flattened.mean.is_some_and(|v| v > 86.0));
        assert_eq!(flattened.bias_y, Some(0.0));
        assert_eq!(flattened.defect, Some(("detail_loss", 1)));
        Ok(())
    }

    #[test]
    #[ignore = "requires FFmpeg with libvmaf"]
    fn synthetic_unsampled_outlier_requires_full_measurement() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let encode = |name: &str, filter: &str| -> Result<_> {
            let path = dir.path().join(name);
            let ok = std::process::Command::new("ffmpeg")
                .args([
                    "-nostdin",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=256x224:r=10:d=1",
                    "-vf",
                    filter,
                    "-c:v",
                    "ffv1",
                    "-threads",
                    "1",
                ])
                .arg(&path)
                .status()?;
            ensure!(ok.success(), "Synthetic movie encoding failed");
            Ok(path)
        };
        let src = encode("ref.mkv", "null")?;
        let spike = encode("spike.mkv", "negate=enable='eq(n,5)'")?;
        let short = encode("short.mkv", "trim=end_frame=8")?;
        let same = final_quality_pair(&src, &src, 3, None)?;
        assert_eq!(same.full_scan, Some(0.));
        assert_eq!(same.frame_peak, Some(0.));
        assert_eq!(same.checked_frames, Some(10.));
        let coarse = super::super::quality_pair(&src, &spike, 3)?;
        assert_eq!((same.mean, same.chroma), (coarse.mean, coarse.chroma));
        let adaptive = final_quality_pair(&src, &spike, 3, None)?;
        assert_eq!(adaptive.full_scan, Some(1.));
        assert_eq!(adaptive.worst_frame, Some(6.));
        let full = super::super::quality_pair(&src, &spike, 1)?;
        let native = final_quality_pair(&src, &spike, 1, None)?;
        assert_eq!(native.checked_frames, Some(10.0));
        assert_eq!(native.full_scan, Some(0.0));
        assert_eq!(
            (native.mean, native.harmonic, native.chroma),
            (full.mean, full.harmonic, full.chroma)
        );
        assert_eq!(
            (adaptive.mean, adaptive.harmonic, adaptive.chroma),
            (full.mean, full.harmonic, full.chroma)
        );
        assert!(adaptive.harmonic.is_some_and(|h| h < 86.));
        assert!(final_quality_pair(&src, &short, 3, None).is_err());
        assert!(final_quality_pair(&short, &src, 3, None).is_err());
        Ok(())
    }
}
