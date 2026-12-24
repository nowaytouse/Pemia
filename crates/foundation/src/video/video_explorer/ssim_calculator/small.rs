//! Full-reference guard for small movies. Work in native luma coordinates.
//! A mirrored CAMBI score alone can miss broad, newly quantized ramps.
use super::ToolBuilder;
use anyhow::{Context, Result, ensure};
use std::{io::Read, path::Path, process::Stdio};

pub(super) fn reflected_filter(width: u32, height: u32) -> String {
    assert!(super::small_movie_guard_supported(width, height));
    let reflect = if width >= height {
        "split[a][b];[b]hflip[m];[a][m]hstack,"
    } else {
        "split[a][b];[b]vflip[m];[a][m]vstack,"
    };
    let mut extent = width.max(height);
    let mut graph = String::from("[0:V:0]");
    while extent < 216 {
        graph.push_str(reflect);
        extent *= 2;
    }
    graph
}

// 16-bit normalized luma. Require near-flat plateaus on both sides of
// a step, in a region that was smooth before encoding.
fn new_step(sample: impl Fn(usize) -> u16, original: impl Fn(usize) -> u16) -> bool {
    let step = sample(2).abs_diff(sample(3));
    step >= 256
        && step.saturating_sub(original(2).abs_diff(original(3))) >= 128
        && (0..5).all(|i| {
            original(i).abs_diff(original(i + 1)) <= 512
                && (i == 2 || sample(i).abs_diff(sample(i + 1)) <= (step / 2).min(256))
        })
}

fn has_contour(src: &[u8], dst: &[u8], width: usize, height: usize) -> bool {
    for (across, along, stride, advance) in [(width, height, 1, width), (height, width, width, 1)] {
        // Follow edges in both orientations, including diagonals. Isolated
        // noisy samples must not be treated as an extended false contour.
        let mut last = vec![[0usize; 4]; across];
        let mut next = last.clone();
        for y in 0..along {
            let mut previous = None;
            for x in 2..across - 3 {
                let luma = |buf: &[u8], i: usize| {
                    let pos = 2 * (y * advance + (x - 2 + i) * stride);
                    u16::from_le_bytes([buf[pos], buf[pos + 1]])
                };
                next[x] = [0; 4];
                let (left, right) = (luma(dst, 2), luma(dst, 3));
                if luma(src, 2).abs_diff(luma(src, 3)) > 512 {
                    previous = None;
                }
                if !new_step(|i| luma(dst, i), |i| luma(src, i)) {
                    if left != right {
                        previous = None;
                    }
                    continue;
                }
                // A short isolated one-code edge in a flat block is not a
                // staircase. Require repetition in the same direction or extent.
                let sign = usize::from(right > left);
                let repeated = previous.is_some_and(|(pos, s)| s == sign && x - pos <= 32);
                previous = Some((x, sign));
                let extend = |i: usize| 1 + last[x - 1][i].max(last[x][i]).max(last[x + 1][i]);
                next[x][sign] = extend(sign);
                if repeated || left.abs_diff(right) >= 768 {
                    next[x][sign + 2] = extend(sign + 2);
                }
                if next[x][sign + 2] >= 6 || next[x][sign] >= along.div_ceil(4).max(12) {
                    tracing::debug!(
                        axis = if stride == 1 { "x" } else { "y" },
                        edge_after = x,
                        scan_line = y,
                        step_16bit = left.abs_diff(right),
                        source_step_16bit = luma(src, 2).abs_diff(luma(src, 3)),
                        support = next[x][sign],
                        repeated_support = next[x][sign + 2],
                        "Native luma step detected. Visibility not established"
                    );
                    return true;
                }
            }
            std::mem::swap(&mut next, &mut last);
        }
    }
    false
}

fn compare(
    mut reader: impl Read,
    width: usize,
    height: usize,
    frames: usize,
) -> Result<Option<usize>> {
    let len = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .filter(|&n| n <= 256 * 1024 * 1024)
        .context("Invalid or excessive paired luma dimensions")?;
    let mut bytes = vec![0u8; len];
    let mut first = None;
    for index in 0..frames {
        crate::batch_control::checkpoint()?;
        reader
            .read_exact(&mut bytes)
            .context("Truncated paired luma frame")?;
        let (a, b) = bytes.split_at(bytes.len() / 2);
        if first.is_none() && a != b && has_contour(a, b, width, height) {
            first = Some(index);
        }
    }
    ensure!(reader.read(&mut [0])? == 0, "Extra paired luma frames");
    Ok(first)
}

pub(super) fn check_contours(
    input: &Path,
    output: &Path,
    width: u32,
    height: u32,
    frames: usize,
) -> Result<Option<usize>> {
    // Pair by decoded index. Timeline equality is independently required at commit.
    let plane = "extractplanes=y,format=gray16le,settb=1/1,setpts=N";
    let filter = format!("[0:V:0]{plane}[s];[1:V:0]{plane}[d];[s][d]vstack=inputs=2:shortest=1");
    let mut child = crate::ffmpeg_builder::FfmpegBuilder::new()
        .arg("-nostdin")
        .arg("-v")
        .arg("error")
        .arg("-xerror")
        .input(input)
        .input(output)
        .arg("-filter_complex")
        .arg(&filter)
        .arg("-c:v")
        .arg("rawvideo")
        .arg("-fps_mode")
        .arg("passthrough")
        .arg("-f")
        .arg("rawvideo")
        .output_pipe()
        .build()
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;
    let pipe = child.stdout.take().context("Missing paired luma stream")?;
    let reader = std::thread::spawn(move || compare(pipe, width as usize, height as usize, frames));
    let status = crate::process_runner::wait_child_with_timeout(
        &mut child,
        crate::process_runner::video_process_hard_timeout(),
        "paired luma verification",
    );
    let result = reader
        .join()
        .map_err(|_| anyhow::anyhow!("Paired luma reader failed"))??;
    ensure!(status?.success(), "Incomplete paired luma decode");
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires FFmpeg with libvmaf CAMBI"]
    fn synthetic_small_ramps() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for (w, h, fmt) in [
            (160, 96, "yuv420p"),
            (96, 160, "yuv420p10le"),
            (64, 64, "yuv420p"),
        ] {
            let src = dir.path().join("smooth.mkv");
            let dst = dir.path().join("stairs.mkv");
            for (path, luma) in [(&src, "X"), (&dst, "8*floor(X/8)")] {
                let source = format!(
                    "nullsrc=s={w}x{h}:r=6:d=1,geq=lum=32+{luma}+N:cb=128:cr=128,format={fmt}"
                );
                let status = std::process::Command::new("ffmpeg")
                    .args([
                        "-v", "error", "-y", "-f", "lavfi", "-i", &source, "-c:v", "ffv1",
                    ])
                    .arg(path)
                    .status()?;
                ensure!(status.success(), "Synthetic ramp encoding failed");
            }
            assert!(super::super::calculate_cambi(&src, 1).is_err());
            let same = super::super::movie_banding(&src, &src, (w, h), 1, 6, false, None)?;
            for rate in [1, 6] {
                let pair = super::super::quality_pair(&src, &dst, rate)?;
                let vmaf = super::super::calculate_vmaf_y(&src, &dst, rate)?;
                let uv = super::super::calculate_psnr_uv(&src, &dst, rate)?;
                assert!(pair.mean.is_some() && pair.chroma.is_some());
                assert!(pair.harmonic.is_some_and(|h| Some(h) <= pair.mean));
                assert_eq!((pair.mean, pair.chroma), (vmaf, uv));
            }
            assert_eq!(
                (same.source.to_bits(), same.contour),
                (same.output.to_bits(), None)
            );
            assert_eq!(
                super::super::movie_banding(&src, &dst, (w, h), 1, 6, false, None)?.contour,
                Some(0)
            );
        }
        Ok(())
    }
    fn ramp(transpose: bool, step: u16) -> Vec<u8> {
        (0..64u16 * 64)
            .flat_map(|i| {
                let v = if transpose { i / 64 } else { i % 64 };
                ((v / step) * step * 256).to_le_bytes()
            })
            .collect()
    }
    #[test]
    fn weak_steps_require_spatial_support() {
        let flat = vec![0; 64 * 64 * 2];
        for (repeated, expected) in [(false, false), (true, true)] {
            let step: Vec<_> = (0..4096u16)
                .flat_map(|i| {
                    let value = if i / 64 >= 8 {
                        0
                    } else if repeated {
                        i % 64 / 8
                    } else {
                        u16::from(i % 64 < 8)
                    };
                    (value * 256).to_le_bytes()
                })
                .collect();
            assert_eq!(has_contour(&flat, &step, 64, 64), expected);
        }
    }
    #[test]
    fn local_quantization_step_requires_connected_support() {
        let mut src = vec![170u16 * 257; 64 * 64];
        let mut dst = src.clone();
        let plane = |samples: &[u16]| {
            samples
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        };
        for y in 0..6 {
            for (x, v) in [173, 173, 172, 171, 170, 170].into_iter().enumerate() {
                src[y * 64 + x] = v * 257;
                dst[y * 64 + x] = if x < 3 { 173 * 257 } else { 170 * 257 };
            }
            assert_eq!(has_contour(&plane(&src), &plane(&dst), 64, 64), y == 5);
        }
    }

    #[test]
    fn reference_guard_detects_new_horizontal_and_vertical_steps() -> Result<()> {
        for axis in [true, false] {
            let a = ramp(axis, 1);
            let b = ramp(axis, 8);
            assert!(!has_contour(&a, &a, 64, 64));
            assert!(!has_contour(&b, &b, 64, 64));
            assert!(!has_contour(&b, &a, 64, 64));
            let pair = [&a[..], &a, &a, &b].concat();
            assert_eq!(compare(pair.as_slice(), 64, 64, 2)?, Some(1));
            assert!(compare(pair.as_slice(), 64, 64, 1).is_err());
            assert!(compare(pair.as_slice(), 64, 64, 3).is_err());
        }
        Ok(())
    }
}
