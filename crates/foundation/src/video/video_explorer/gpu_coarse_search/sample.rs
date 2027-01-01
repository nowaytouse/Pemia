//! Bounded developer diagnostic. A fragment can never produce a delivery candidate.
use super::{
    CandidateRole, EncoderPreset, ExploreQualityVerifier, ExploreResult, ToolBuilder, TrialStage,
    VideoEncoder, rate_args, verify_svt_crf,
};
use anyhow::{Context, Result, ensure};
use std::path::Path;

pub enum SampleCheck {
    Excluded,
    Retained(&'static str),
    Measured {
        frames: usize,
        local: super::super::LocalFrameCounts,
        issue: Option<&'static str>,
    },
}

/// Decode once into a lossless reference and a trial from the same source frames.
/// The clip cannot establish size savings, timeline integrity or metadata preservation.
///
/// # Errors
/// Returns an error for incomplete probes, encoding, paired measurements or cleanup.
pub fn check_video_sample(input: &Path, av1: bool) -> Result<SampleCheck> {
    let (probe, reason, full_range) = crate::ffprobe::probe_clip(input)?;
    if let Some(reason) = reason {
        return Ok(SampleCheck::Retained(crate::ffprobe::presentation_code(
            reason,
        )));
    }
    if !matches!(
        probe.video_codec.as_str(),
        "h264" | "mpeg4" | "vp8" | "vp9" | "av1"
    ) || probe.frame_count.is_some_and(|n| n < 2)
    {
        return Ok(SampleCheck::Excluded);
    }
    let (w, h) = (probe.width, probe.height);
    if !(probe.pix_fmt == "yuv420p" || full_range && probe.pix_fmt == "yuvj420p")
        || probe.is_hdr()
        || !w.is_multiple_of(2)
        || !h.is_multiple_of(2)
        || w.min(h) < 32
        || w.max(h) > 4096
    {
        return Ok(SampleCheck::Excluded);
    }

    let dir = crate::media_conversion_gate::private_media_tempdir("pemia-sample-")?;
    let reference = dir.path().join("source.mkv");
    let output = dir.path().join(if av1 { "trial.mp4" } else { "trial.mov" });
    let (encoder, codec, crf) = if av1 {
        (
            VideoEncoder::Av1,
            crate::constants::FFMPEG_ENCODER_SVTAV1,
            crate::constants::CRF_AV1_DEFAULT,
        )
    } else {
        (
            VideoEncoder::Hevc,
            crate::constants::FFMPEG_ENCODER_X265,
            crate::constants::CRF_HEVC_DEFAULT,
        )
    };
    let args = encoder.extra_args_with_preset(
        2,
        EncoderPreset::Medium,
        None,
        !av1,
        false,
        crate::x265_params::X265MemoryProfile::Default,
    );
    let start = probe
        .duration
        .filter(|s| s.is_finite())
        .map_or(0., |s| (s - 1.).max(0.) / 2.);
    let mut clip = vec![
        "-map",
        "0:V:0",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-frames:v",
        "12",
        "-fps_mode",
        "passthrough",
        // As in whole-video trials, don't round distinct timestamps to nominal FPS.
        "-enc_time_base:v",
        "demux",
        "-pix_fmt",
        "+yuv420p",
        "-threads",
        "2",
    ];
    if full_range {
        // FFV1 expects yuv420p. Implicit conversion from yuvj420p clips full-range samples.
        clip.extend([
            "-vf",
            "scale=in_range=pc:out_range=pc,format=yuv420p",
            "-color_range",
            "pc",
        ]);
    }
    let mut cmd = crate::ffmpeg_builder::FfmpegBuilder::new()
        .hide_banner()
        .threads(2)
        .input_arg("-nostdin")
        .input_arg("-xerror")
        .input_arg("-noautorotate")
        .input_arg("-ss")
        .input_arg(format!("{start:.6}"))
        .input(input)
        .args(["-nostats", "-progress", "pipe:1"])
        .args(clip.iter().copied())
        .args(["-c:v", "ffv1"])
        .output(&reference)
        .build();
    cmd.args(clip)
        .args(["-c:v", codec])
        .args(rate_args(encoder, crf, args))
        .arg(&output);
    let run = crate::process_runner::ManagedProcess::spawn_captured_isolated(&mut cmd)
        .and_then(|p| p.wait_timeout(std::time::Duration::from_secs(60), "diagnostic encode"))
        .context(TrialStage::Encode)?;
    if !run.status.success() {
        return Err(anyhow::Error::msg(run.status).context(TrialStage::Encode));
    }
    if av1 {
        verify_svt_crf(&run.stderr, crf).context(TrialStage::Encode)?;
    }
    let frames = run
        .stdout
        .lines()
        .rev()
        .find_map(|s| s.strip_prefix("frame="))
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|n| (2..=12).contains(n))
        .context(TrialStage::Encode)?;
    ensure!(
        run.stdout.lines().last() == Some("progress=end"),
        TrialStage::Encode
    );
    let (measured, _, reference_full) =
        crate::ffprobe::probe_clip(&reference).context(TrialStage::Verify)?;
    ensure!(reference_full == full_range, TrialStage::Verify);
    if full_range {
        let (_, _, trial_full) = crate::ffprobe::probe_clip(&output).context(TrialStage::Verify)?;
        ensure!(trial_full, TrialStage::Verify);
    }
    let mut result = ExploreResult::default();
    let verifier = ExploreQualityVerifier {
        input: &reference,
        output: &output,
        probe_result: Some(&measured),
        flags: super::GpuSearchFlags::default(),
    };
    verifier
        .run_ultimate_quality_gate(
            &mut result,
            measured.duration,
            super::trace::Id::default(),
            CandidateRole::Sample(frames),
        )
        .context(TrialStage::Verify)?;
    let issue = result.quality_rejection_code;
    ensure!(
        result.complete_visual_metrics()
            && if issue.is_some() {
                result.ultimate_quality_passed.is_failed()
            } else {
                result.ultimate_quality_passed.is_passed()
            },
        TrialStage::Verify
    );
    dir.close()?;
    let local = result.local_frames.context(TrialStage::Verify)?;
    Ok(SampleCheck::Measured {
        frames,
        local,
        issue,
    })
}
