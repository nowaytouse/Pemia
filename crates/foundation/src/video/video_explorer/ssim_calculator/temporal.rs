//! Check every frame for outliers, sharing the final native measurement's decoder.
use super::{ToolBuilder, VideoMeasurements};
use crate::numeric_cast::usize_to_f64;
use anyhow::{Context, Result, ensure};
use std::{
    io::{BufRead, BufReader},
    path::Path,
};

const PREVIEW_SIDE: usize = 128;
// At small sizes, downscaling can erase exactly the fine detail we need to check.
const DIRECT_SIDE: u32 = 512;

fn scan(
    mut reader: impl BufRead,
    w: usize,
    h: usize,
    step: usize,
) -> Result<(VideoMeasurements, usize, bool)> {
    let stride = w
        .checked_mul(h.checked_add(2).context("Invalid frame height")?)
        .filter(|&v| v <= 256 * 1024 * 1024 / 3 && w >= 2 && h >= 2)
        .context("Invalid or excessive frame pair dimensions")?;
    let area = w * h;
    let mut spatial = VideoMeasurements::default();
    let mut pair = vec![0u8; stride * 3];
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
        let mut error = 0usize;
        let mut shift = 0.0_f64;
        for (sum, (offset, n)) in bias.iter_mut().zip(planes) {
            let mut signed = 0i64;
            for (&src, &dst) in a[offset..offset + n].iter().zip(&b[offset..offset + n]) {
                signed += i64::from(dst) - i64::from(src);
                error += usize::from(src.abs_diff(dst));
            }
            let signed = crate::numeric_cast::i64_to_f64(signed);
            *sum += signed;
            shift = shift.max(signed.abs() / usize_to_f64(n));
        }
        if error > 0 {
            let mut local = crate::candidate_trace::Scores::default();
            // Ignore weak texture in video. One 16x16 tile must have at least
            // 512 levels of total gradient before flattening can veto a frame.
            let attenuation = crate::image::image_metrics::luma_gradients(
                &a[..area],
                &b[..area],
                w,
                512,
                &mut local,
            );
            edge_loss += crate::numeric_cast::u64_to_f64(attenuation);
            let drop = local.tile_loss.unwrap_or_default();
            let steps = local.tile_steps.unwrap_or_default();
            spatial.plane_bias = spatial.plane_bias.max(shift);
            spatial.detail_drop = spatial.detail_drop.max(drop);
            spatial.tile_steps = spatial.tile_steps.max(steps);
            if spatial.defect.is_none() {
                spatial.defect = if shift >= 2.0 {
                    Some(("color_shift", count + 1))
                } else if steps >= 32.0 {
                    Some(("ramp_steps", count + 1))
                } else if drop >= 0.5 {
                    Some(("detail_loss", count + 1))
                } else {
                    None
                };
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
    // Proxy values alone never accept or reject a candidate.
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
        expand,
    ))
}

fn measure(
    input: &Path,
    output: &Path,
    size: (u32, u32),
    scoring_step: Option<usize>,
    native: bool,
) -> Result<(VideoMeasurements, bool)> {
    let (width, height) = size;
    let step = scoring_step.unwrap_or(1);
    let longest = width.max(height);
    let axis = |side: u32| {
        if native || longest <= DIRECT_SIDE {
            side as usize
        } else {
            ((side as usize * PREVIEW_SIDE / longest as usize) & !1).max(2)
        }
    };
    let (w, h) = (axis(width), axis(height));
    let graph = if scoring_step.is_some() {
        super::metric_graph(width, height, step, true, true)
    } else {
        "[0:v:0]null[proxy0];[1:v:0]null[proxy1]".into()
    };
    let proxy = format!("scale={w}:{h}:flags=area,format=yuv420p,pad=iw:ih+2:0:0");
    let filter = format!(
        "{graph};\
        [proxy0]{proxy}:white,settb=1/2,setpts=2*N+1[d];\
        [proxy1]{proxy}:black,settb=1/2,setpts=2*N[r];[r][d]interleave"
    );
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
        let reader = scope.spawn(move || scan(BufReader::new(pipe), w, h, step));
        let out = process.wait_timeout(
            crate::process_runner::video_process_hard_timeout(),
            "final video quality",
        )?;
        let (scores, count, expand) = reader
            .join()
            .map_err(|_| anyhow::anyhow!("Video sample reader failed"))??;
        ensure!(out.status.success(), "Incomplete paired frame measurement");
        let chroma = if scoring_step.is_some() {
            Some(super::parse_psnr_uv(out.status, &out.stderr)?.context("Missing final PSNR U/V")?)
        } else {
            None
        };
        Ok((scores, count, expand, chroma))
    })?;
    if scoring_step.is_none() {
        result.full_scan = None;
        return Ok((result, false));
    }
    let report =
        std::fs::File::open(dir.path().join("vmaf.json")).context("Missing final VMAF report")?;
    let (mean, harmonic, n) = super::vmaf_scores(BufReader::new(report))?;
    ensure!(count.div_ceil(step) == n, "Incomplete VMAF frame coverage");
    result.mean = Some(mean);
    result.harmonic = Some(harmonic);
    result.chroma = chroma;
    Ok((result, expand))
}

// A scaled alert only requests verification. Native results replace all
// spatial observations together, including a false alarm's frame number.
fn confirm_spatial(
    input: &Path,
    output: &Path,
    size: (u32, u32),
    pair: &mut VideoMeasurements,
) -> Result<()> {
    if size.0.max(size.1) > DIRECT_SIDE {
        if pair.defect.is_none() {
            return Ok(());
        }
        let (proof, _) = measure(input, output, size, None, true)?;
        ensure!(
            pair.checked_frames == proof.checked_frames,
            "Spatial verification frame count changed"
        );
        pair.plane_bias = proof.plane_bias;
        pair.detail_drop = proof.detail_drop;
        pair.tile_steps = proof.tile_steps;
        pair.defect = proof.defect;
    }
    pair.native_checked = true;
    Ok(())
}

pub(in super::super) fn spatial_check(input: &Path, output: &Path) -> Result<VideoMeasurements> {
    let size = super::resolve_common_metric_dimensions(input, output)?;
    let (mut pair, _) = measure(input, output, size, None, false)?;
    confirm_spatial(input, output, size, &mut pair)?;
    Ok(pair)
}

pub(in super::super) fn final_quality_pair(
    input: &Path,
    output: &Path,
    sample_rate: usize,
) -> Result<VideoMeasurements> {
    let size = super::resolve_common_metric_dimensions(input, output)?;
    let (mut pair, expand) = measure(input, output, size, Some(sample_rate.max(1)), false)?;
    if expand {
        crate::batch_control::checkpoint()?;
        tracing::info!(
            "Unsampled video error outlier. Rechecking every frame at full measurement resolution"
        );
        let (full, _) = measure(input, output, size, Some(1), false)?;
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
    confirm_spatial(input, output, size, &mut pair)?;
    Ok(pair)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn synthetic_frame_evidence_is_directional_and_complete() -> Result<()> {
        let a = [0u8, 10, 0, 10, 16, 16, 16, 16, 110, 128, 120, 128];
        let b = [5u8, 5, 5, 5, 235, 235, 235, 235, 120, 128, 110, 128];
        let bytes = [a, b].concat();
        let (evidence, n, rescore) = scan(&bytes[..], 2, 2, 3)?;
        assert!(!rescore);
        assert_eq!(n, 1);
        assert_eq!(evidence.bias_y, Some(0.0));
        assert_eq!(evidence.bias_u, Some(10.0));
        assert_eq!(evidence.bias_v, Some(-10.0));
        assert_eq!(evidence.vid_edge_loss, Some(5.0));
        assert_eq!(evidence.frame_p95, Some(6.6875));
        assert!(scan(&bytes[..23], 2, 2, 3).is_err());
        assert!(scan(&[a, a].concat()[..], 2, 2, 3).is_err());
        assert!(scan(&[][..], 2, 2, 3).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires FFmpeg with libvmaf"]
    fn paired_visual_defects_and_clean_controls() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let encode = |name: &str, luma: &str, chroma: u8| -> Result<_> {
            let path = dir.path().join(name);
            let filter = format!(
                "nullsrc=s=256x224:r=2:d=1,format=yuv420p,geq=lum='{luma}':cb={chroma}:cr=128"
            );
            let status = std::process::Command::new("ffmpeg")
                .args([
                    "-nostdin", "-v", "error", "-f", "lavfi", "-i", &filter, "-c:v", "ffv1",
                    "-threads", "1",
                ])
                .arg(&path)
                .status()?;
            ensure!(status.success(), "Synthetic movie generation failed");
            Ok(path)
        };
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
            assert!(proof.native_checked);
        }
        let high_score = final_quality_pair(&ramp, &shifted, 1)?;
        assert!(high_score.mean.is_some_and(|v| v > 86.0));
        assert!(high_score.chroma.is_some_and(|(u, v)| u > 30.0 && v > 30.0));
        assert_eq!(high_score.defect, Some(("color_shift", 1)));
        // A proxy alert must disappear when the native pair is identical.
        let mut false_alarm = high_score;
        confirm_spatial(&ramp, &ramp, (768, 672), &mut false_alarm)?;
        assert_eq!(false_alarm.defect, None);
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
        let same = final_quality_pair(&src, &src, 3)?;
        assert_eq!(same.full_scan, Some(0.));
        assert_eq!(same.frame_peak, Some(0.));
        assert_eq!(same.checked_frames, Some(10.));
        let coarse = super::super::quality_pair(&src, &spike, 3)?;
        assert_eq!((same.mean, same.chroma), (coarse.mean, coarse.chroma));
        let adaptive = final_quality_pair(&src, &spike, 3)?;
        assert_eq!(adaptive.full_scan, Some(1.));
        assert_eq!(adaptive.worst_frame, Some(6.));
        let full = super::super::quality_pair(&src, &spike, 1)?;
        let native = final_quality_pair(&src, &spike, 1)?;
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
        assert!(final_quality_pair(&src, &short, 3).is_err());
        assert!(final_quality_pair(&short, &src, 3).is_err());
        Ok(())
    }
}
