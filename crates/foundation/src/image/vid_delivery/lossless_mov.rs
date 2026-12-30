//! Ordinary VID accepts only intrinsics that prove losslessness, never a codec tag or bitrate hint.
use super::{FormatKind, MovieHash, movie_frame_hash, run, simple_movie, tool};
use crate::candidate_trace::Trial;
use crate::common_utils::{UncachedVerificationScope, calculate_blake3_hash};
use crate::conversion_types::TargetVideoFormat;
use crate::pipeline::verification::FinalInputObservation;
use crate::process_runner::{ManagedProcess, video_process_hard_timeout};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::{
    fs,
    io::Read,
    path::Path,
    time::{Duration, Instant},
};

const PRESETS: [&str; 9] = [
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
];

#[must_use]
pub fn veryslow_enabled() -> bool {
    std::env::var_os("PEMIA_VID_VERYSLOW").as_deref() == Some(std::ffi::OsStr::new("1"))
}

fn presets(veryslow: bool) -> &'static [&'static str] {
    &PRESETS[..PRESETS.len() - usize::from(!veryslow)]
}

fn supported(info: &Value) -> bool {
    simple_tracks(info, true) && crate::ffprobe::presentation_reason(info).is_none()
}

fn simple_tracks(info: &Value, require_lossless_source: bool) -> bool {
    let Some(tracks) = info["streams"].as_array() else {
        return false;
    };
    let Some(video) = tracks.iter().find(|s| s["codec_type"] == "video") else {
        return false;
    };
    (!require_lossless_source
        || matches!(
            video["codec_name"].as_str(),
            Some("ffv1" | "ffvhuff" | "utvideo" | "rawvideo")
        ))
        && matches!(video["pix_fmt"].as_str(), Some("yuv420p" | "yuv420p10le"))
        && video["disposition"]["attached_pic"] == 0
        && !matches!(
            video["color_transfer"].as_str(),
            Some("smpte2084" | "arib-std-b67")
        )
        && tracks.iter().all(|s| {
            (s["codec_type"] == "video" || s["codec_type"] == "audio")
                && s.get("side_data_list").is_none()
                && s["disposition"]
                    .as_object()
                    .is_some_and(|d| d.iter().all(|(k, v)| k == "default" || v == 0))
        })
        && tracks.iter().filter(|s| s["codec_type"] == "audio").count() <= 1
        && info["chapters"].as_array().is_some_and(Vec::is_empty)
}

pub(crate) fn source_format(path: &Path) -> Result<Option<FormatKind>> {
    let mut source = crate::io_utils::open_regular_nofollow(path)?;
    let mut prefix = [0; 12];
    if source.read(&mut prefix)? != prefix.len() {
        return Ok(None);
    }
    let (kind, container) = if prefix.starts_with(b"\x1a\x45\xdf\xa3") {
        (FormatKind::Mkv, "matroska")
    } else if prefix.starts_with(b"RIFF") && &prefix[8..] == b"AVI " {
        // AVI has no image-format enum value. Only the verified MOV is ever submitted.
        (FormatKind::Unknown, "avi")
    } else if let Some(kind @ (FormatKind::Mov | FormatKind::Mp4)) =
        crate::format_detect::movie_brand(&mut source)?
    {
        (kind, "mov")
    } else {
        return Ok(None);
    };
    let info = simple_movie(path)?;
    Ok((info["format"]["format_name"]
        .as_str()
        .is_some_and(|names| names.split(',').any(|s| s == container))
        && supported(&info))
    .then_some(kind))
}

/// Admit only an actual video timeline from a lossless-only codec.
/// # Errors
/// Reports malformed movies or incomplete decoding.
pub fn admit(path: &Path) -> Result<Option<FormatKind>> {
    let Some(kind) = source_format(path)? else {
        return Ok(None);
    };
    Ok(crate::ffprobe::lossless_movie_motion(path)?.then_some(kind))
}

fn encode(
    source: &Path,
    output: &Path,
    preset: &str,
    target: TargetVideoFormat,
    mux_metadata: &[String],
) -> Result<()> {
    let mut command = tool("ffmpeg")?;
    let hevc = format!(
        "{}:pools=1:frame-threads=1:log-level=error:info=0",
        crate::x265_params::LOSSLESS
    );
    let (encoder, flag, params, tag, mux) = match target {
        TargetVideoFormat::HevcMov | TargetVideoFormat::HevcMp4 => (
            "libx265",
            "-x265-params",
            hevc.as_str(),
            "hvc1",
            if target == TargetVideoFormat::HevcMov {
                "mov"
            } else {
                "mp4"
            },
        ),
        TargetVideoFormat::Av1Mp4 => {
            command.env("SVT_LOG", "0");
            (
                "libsvtav1",
                "-svtav1-params",
                "lossless=1:lp=1",
                "av01",
                "mp4",
            )
        }
        _ => anyhow::bail!("Unsupported exact video target {target:?}"),
    };
    command
        .args([
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-n",
            "-noautorotate",
            "-threads",
            "2",
            "-i",
        ])
        .arg(source)
        .args(mux_metadata)
        .args([
            "-map",
            "0",
            "-c",
            "copy",
            "-c:v",
            encoder,
            "-pix_fmt",
            "+",
            "-preset",
            preset,
            flag,
            params,
            "-fps_mode",
            "passthrough",
            "-tag:v",
            tag,
            "-fflags",
            "+bitexact",
            "-f",
            mux,
        ])
        .arg(output);
    let result = ManagedProcess::spawn_captured(&mut command)?.wait_liveness_timeout_cancellable(
        Duration::from_secs(120),
        video_process_hard_timeout().min(Duration::from_secs(7200)),
        "sample-exact video preset",
        crate::batch_control::is_cancelled,
    )?;
    ensure!(
        result.status.success() && result.stderr.trim().is_empty(),
        "sample-exact {target:?} preset {preset} rejected ({})",
        result.status
    );
    Ok(())
}

#[derive(Debug, Clone, Copy)]
enum PresetSize {
    CompleteFile,
    MediaPayload,
}

fn search(
    source: &Path,
    work: &Path,
    target: TargetVideoFormat,
    archive: bool,
    restore_quicktime: bool,
    basis: PresetSize,
    counts: &crate::ffprobe::SampleCounts,
) -> Result<(&'static str, std::path::PathBuf)> {
    let proof = MovieHash::VerifySamples(counts);
    let reference = movie_frame_hash(source, work, "reference.hash", proof)?;
    let mut winner = None;
    let mut best = u64::MAX;
    let av1 = [if archive {
        crate::constants::FFMPEG_SVTAV1_SLOWEST_PRESET
    } else {
        crate::constants::FFMPEG_SVTAV1_SLOWER_PRESET
    }];
    let choices = if target == TargetVideoFormat::Av1Mp4 {
        &av1[..]
    } else {
        presets(veryslow_enabled())
    };
    let codec = if target == TargetVideoFormat::Av1Mp4 {
        "av1"
    } else {
        "hevc"
    };
    let size_basis = match basis {
        PresetSize::CompleteFile => "file",
        PresetSize::MediaPayload => "payload",
    };
    let mux_metadata = if restore_quicktime {
        crate::metadata::movie_restore_mux_args(source)
    } else {
        vec!["-map_metadata:g".into(), "0".into()]
    };
    for &preset in choices {
        crate::batch_control::checkpoint()?;
        let candidate = work.join(format!("{preset}.{}", target.extension()));
        let start = Instant::now();
        let trial = Trial::new_at(codec, "lossless", start).preset(preset);
        encode(source, &candidate, preset, target, &mux_metadata)?;
        let bytes = match basis {
            PresetSize::CompleteFile => fs::metadata(&candidate)?.len(),
            PresetSize::MediaPayload => {
                crate::measure_strict_pure_media(&candidate)?.pure_media_size()
            }
        };
        ensure!(bytes > 0, "empty video candidate");
        let id = trial.finish(
            Some(bytes),
            size_basis,
            if bytes > best { "larger" } else { "superseded" },
        );
        tracing::info!(?target, preset, ?basis, bytes, elapsed_ms = %start.elapsed().as_millis(),"VID lossless video preset completed");
        if bytes < best {
            // A preset name and encoder flags never prove sample identity.
            id.reason("verification_failed");
            let hash_file = format!("{preset}.hash");
            let samples = movie_frame_hash(&candidate, work, &hash_file, proof)?;
            fs::remove_file(work.join(hash_file))?;
            if samples != reference {
                tracing::warn!(
                    preset,
                    "Rejected video candidate: decoded samples or timing changed"
                );
                fs::remove_file(candidate)?;
                continue;
            }
            if let Some((_, path, _)) = winner.take() {
                fs::remove_file(path)?;
            }
            id.proof("frames");
            id.reason("superseded");
            winner = Some((preset, candidate, id));
            best = bytes;
        } else {
            fs::remove_file(candidate)?;
        }
    }
    let (preset, path, id) =
        winner.context("No sample-exact video candidate, original retained")?;
    if restore_quicktime {
        super::restore_mov_metadata(source, &path)?;
    }
    id.select("smallest");
    Ok((preset, path))
}

/// Stage an exact copy of the decoded movie for Advanced VID. Final delivery
/// must still verify metadata, tracks and samples after metadata transfer.
/// # Errors
/// Fails on incomplete encoding, sample mismatch or a destination collision.
pub fn encode_exact_movie(
    source: &Path,
    output: &Path,
    target: TargetVideoFormat,
    archive: bool,
) -> Result<bool> {
    let info = simple_movie(source)?;
    if !simple_tracks(&info, false)
        || if target == TargetVideoFormat::HevcMov {
            crate::ffprobe::movie_presentation_reason(source, &info)?.is_some()
        } else {
            crate::ffprobe::presentation_reason(&info).is_some()
        }
    {
        return Ok(false);
    }
    let work = tempfile::tempdir_in(
        output
            .parent()
            .context("Missing video destination parent")?,
    )?;
    let quicktime = info["format"]["format_name"]
        .as_str()
        .is_some_and(|names| names.split(',').any(|name| name == "mov"));
    let (preset, winner) = search(
        source,
        work.path(),
        target,
        archive,
        quicktime,
        PresetSize::MediaPayload,
        &crate::ffprobe::movie_sample_counts(source, &info)?,
    )?;
    crate::batch_control::checkpoint()?;
    fs::hard_link(winner, output)?;
    tracing::info!(
        ?target,
        preset,
        "Advanced VID decoded sample equality verified"
    );
    Ok(true)
}

/// Stage the smallest verified lossless HEVC movie. Never substitute the original after a failed encode.
/// # Errors
/// Incomplete search, a changed source, or any failed proof blocks publication.
pub fn prepare(
    source: &Path,
    expected: &str,
    output: &Path,
    sidecar: Option<&Path>,
) -> Result<Option<String>> {
    let _fresh = UncachedVerificationScope::new()?;
    let kind = source_format(source)?.context("Lossless video eligibility changed")?;
    ensure!(
        calculate_blake3_hash(source)? == expected,
        "Lossless video source changed before encoding"
    );
    if let Some(xmp) = sidecar
        && let Some(reason) = crate::image::special_media::sidecar_reason(xmp)?
    {
        anyhow::bail!("{reason}");
    }
    ensure!(
        !output.try_exists()?,
        "MOV staging destination already exists"
    );
    let counts = crate::ffprobe::movie_sample_counts(source, &simple_movie(source)?)?;
    // Matroska can round frame starts and durations independently to milliseconds.
    // A MOV that derives durations from adjacent starts would change frame ends.
    if kind == FormatKind::Mkv && !counts.continuous_video {
        ensure!(
            calculate_blake3_hash(source)? == expected,
            "Lossless video source changed during timing checks"
        );
        tracing::warn!(
            "Matroska frame ends do not match the following timestamps. Skipping lossless MOV conversion to preserve the original timing"
        );
        return Ok(None);
    }
    let work = tempfile::tempdir_in(output.parent().context("Missing MOV destination parent")?)?;
    let (preset, path) = search(
        source,
        work.path(),
        TargetVideoFormat::HevcMov,
        false,
        matches!(kind, FormatKind::Mov | FormatKind::Mp4),
        PresetSize::CompleteFile,
        &counts,
    )?;
    let size = fs::metadata(&path)?.len();
    let original = fs::metadata(source)?.len();
    tracing::info!(
        preset,
        size,
        original,
        "VID lossless HEVC preset search complete"
    );
    if size >= original {
        return Ok(None);
    }
    verify(source, &path)?;
    preserve_filesystem(source, &path)?;
    ensure!(
        calculate_blake3_hash(source)? == expected,
        "Lossless video source changed during encoding"
    );
    crate::batch_control::checkpoint()?;
    fs::hard_link(&path, output)?;
    crate::io_utils::sync_committed_file_and_parent(output)?;
    calculate_blake3_hash(output).map(Some)
}

pub(super) fn preserve_filesystem(source: &Path, output: &Path) -> Result<()> {
    let report = crate::metadata::preserve_filesystem_for_delivery(source, output)?;
    ensure!(
        ![report.timestamps, report.xattr]
            .contains(&crate::metadata::MetadataLayerOutcome::PartialAudit),
        "Incomplete MOV filesystem metadata"
    );
    Ok(())
}

/// Prepare a private local movie, optionally embedding the exact observed XMP
/// using the same append-only format and verification as the Photos route.
pub fn prepare_local(
    source: &FinalInputObservation,
    output: &Path,
    sidecar: Option<&FinalInputObservation>,
) -> Result<Option<FinalInputObservation>> {
    let embed =
        sidecar.filter(|_| crate::runtime_config::active().is_none_or(|c| c.execution.merge_xmp));
    if let Some(xmp) = embed {
        ensure!(
            !crate::metadata::xmp_has_other_source(source.path(), xmp.path())?,
            "Ambiguous XMP ownership. Use the full video filename plus .xmp before encoding"
        );
    }
    let Some(hash) = prepare(
        source.path(),
        source.blake3(),
        output,
        sidecar.map(FinalInputObservation::path),
    )?
    else {
        return Ok(None);
    };
    let movie = FinalInputObservation::capture(output)?;
    ensure!(
        movie.blake3() == hash,
        "Lossless MOV changed before publication"
    );
    let Some(xmp) = embed else {
        return Ok(Some(movie));
    };
    let staged = output.with_extension("xmp.mov");
    let expected =
        crate::XmpMerger::write_mov_delivery(output, xmp.path(), &staged, &hash, xmp.blake3())?;
    if fs::metadata(&staged)?.len() >= fs::metadata(source.path())?.len() {
        return Ok(None);
    }
    preserve_filesystem(source.path(), &staged)?;
    let with_xmp = FinalInputObservation::capture(&staged)?;
    ensure!(
        with_xmp.blake3() == expected.to_hex().as_str(),
        "Merged lossless MOV changed before publication"
    );
    xmp.verify_unchanged()?;
    Ok(Some(with_xmp))
}

fn audio_hash(source: &Path) -> Result<String> {
    let hashes = run(
        tool("ffmpeg")?
            .args(["-nostdin", "-v", "error", "-xerror", "-i"])
            .arg(source)
            .args([
                "-map", "0:a", "-c", "copy", "-f", "hash", "-hash", "sha256", "-",
            ]),
        "lossless MOV audio packet digest",
    )?;
    ensure!(
        hashes
            .trim()
            .strip_prefix("SHA256=")
            .is_some_and(|hash| hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit())),
        "missing MOV audio digest"
    );
    Ok(hashes)
}

fn verify_tags(a: &Value, b: &Value) -> Result<()> {
    if let Some(tags) = a["tags"].as_object() {
        for (key, value) in tags {
            if matches!(
                key.as_str(),
                "major_brand" | "minor_version" | "compatible_brands" | "vendor_id" | "DURATION"
            ) || (key.eq_ignore_ascii_case("encoder")
                && value
                    .as_str()
                    .is_some_and(|v| v.starts_with("Lavc") || v.starts_with("Lavf")))
            {
                continue;
            }
            ensure!(
                b["tags"].as_object().is_some_and(|tags| tags
                    .iter()
                    .any(|(k, v)| k.eq_ignore_ascii_case(key) && v == value)),
                "MOV metadata not preserved"
            );
        }
    }
    Ok(())
}

pub(super) fn verify(source: &Path, output: &Path) -> Result<()> {
    let _fresh = UncachedVerificationScope::new()?;
    let before = simple_movie(source)?;
    let after = simple_movie(output)?;
    ensure!(
        supported(&before) && crate::ffprobe::validate_hvc1_video(output)? == Some(FormatKind::Mov),
        "Not an eligible lossless video / hvc1 MOV pair"
    );
    verify_samples(source, output, &before, &after)?;
    crate::metadata::verify_remux_metadata(source, output)?;
    Ok(())
}

pub(super) fn verify_samples(
    source: &Path,
    output: &Path,
    before: &Value,
    after: &Value,
) -> Result<()> {
    let a = before["streams"]
        .as_array()
        .context("Missing video source tracks")?;
    let b = after["streams"]
        .as_array()
        .context("Missing movie tracks")?;
    ensure!(a.len() == b.len(), "Track count changed");
    verify_tags(&before["format"], &after["format"])?;
    for (left, right) in a.iter().zip(b) {
        verify_tags(left, right)?;
        for key in [
            "codec_type",
            "pix_fmt",
            "width",
            "height",
            "color_space",
            "color_primaries",
            "color_transfer",
            "sample_fmt",
            "channels",
            "sample_rate",
            "side_data_list",
        ] {
            ensure!(left.get(key) == right.get(key), "Movie {key} changed");
        }
        for key in ["sample_aspect_ratio", "chroma_location", "color_range"] {
            if let Some(v) = left.get(key) {
                ensure!(right.get(key) == Some(v), "Movie {key} changed");
            }
        }
        if left["codec_type"] == "audio" {
            // Matroska PCM can omit the channel mask. Only the ordinary layouts
            // implied by a mono or stereo track may be supplied by the MOV muxer.
            let layout = left["channel_layout"].as_str();
            let implicit = layout.is_none()
                && matches!(
                    (left["channels"].as_u64(), right["channel_layout"].as_str()),
                    (Some(1), Some("mono")) | (Some(2), Some("stereo"))
                );
            ensure!(
                implicit || left["channel_layout"] == right["channel_layout"],
                "Movie channel layout changed"
            );
            ensure!(
                left["codec_name"] == right["codec_name"]
                    && audio_hash(source)? == audio_hash(output)?,
                "Encoded audio changed"
            );
        }
    }
    super::verify_decoded_movie(source, output, before, after)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn excludes_ambiguous_codecs_and_special_tracks() {
        assert_eq!(presets(false).last(), Some(&"slower"));
        assert_eq!(presets(true).last(), Some(&"veryslow"));
        let base = serde_json::json!({
            "streams":[{"codec_type":"video","codec_name":"ffv1","pix_fmt":"yuv420p",
                        "disposition":{"attached_pic":0}}],
            "chapters":[]
        });
        assert!(supported(&base));
        for (key, value) in [
            ("codec_name", "hevc"),
            ("codec_name", "h264"),
            ("pix_fmt", "yuva420p"),
            ("pix_fmt", "yuv420p12le"),
            ("color_transfer", "smpte2084"),
            ("field_order", "tt"),
        ] {
            let mut suspect = base.clone();
            suspect["streams"][0][key] = value.into();
            assert!(!supported(&suspect), "{key}={value}");
        }
        let mut multiple = base.clone();
        multiple["streams"]
            .as_array_mut()
            .unwrap()
            .push(base["streams"][0].clone());
        assert!(!supported(&multiple));
    }
    #[test]
    #[ignore = "requires ffmpeg with libx264, libx265, libsvtav1 lossless, ffprobe and exiftool"]
    fn small_movie_requires_exact_decoded_samples() -> Result<()> {
        let root = tempfile::tempdir()?;
        let source = root.path().join("short 合成.mp4");
        let other = root.path().join("other.mp4");
        for (path, src) in [(&source, "testsrc2"), (&other, "color")] {
            run(
                tool("ffmpeg")?
                    .args([
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        &format!("{src}=s=160x96:r=12:d=1"),
                        "-metadata",
                        "title=Sample",
                        "-c:v",
                        "libx264",
                        "-threads",
                        "1",
                    ])
                    .arg(path),
                "synthetic short movie",
            )?;
        }
        assert_eq!(admit(&source)?, None);
        for target in [TargetVideoFormat::HevcMov, TargetVideoFormat::Av1Mp4] {
            let dest = root.path().join(format!("exact.{}", target.extension()));
            assert!(encode_exact_movie(&source, &dest, target, false)?);
            let delivered = root.path().join(format!("final.{}", target.extension()));
            assert!(
                crate::conversion::commit_temp_to_output_with_metadata_checked(
                    &dest,
                    &delivered,
                    false,
                    Some(&source),
                    false,
                    false,
                    |candidate| {
                        crate::image::special_media::verify_delivery(&source, candidate, false)
                            .map_err(std::io::Error::other)?;
                        super::super::advanced::verify_lossless_samples(&source, candidate)
                            .map_err(std::io::Error::other)?;
                        Ok(true)
                    }
                )?
            );
            assert_eq!(
                simple_movie(&delivered)?["format"]["tags"]["title"],
                "Sample"
            );
            let mismatch = super::super::advanced::verify_lossless_samples(&other, &delivered)
                .expect_err("different decoded picture");
            assert!(
                mismatch.to_string().contains("Decoded samples"),
                "{mismatch:#}"
            );
            let gate = crate::UnifiedError::verification_io_error(mismatch);
            assert_eq!(gate.kind(), std::io::ErrorKind::InvalidData);
            assert!(crate::UnifiedError::processing_failure(&gate.into()).is_some());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires ffmpeg with libx265, ffprobe and exiftool"]
    fn ffv1_search_verifies_samples_and_rejects_a_different_movie() -> Result<()> {
        let root = tempfile::tempdir()?;
        let source = root.path().join("input.bin");
        let create = |color: &str| {
            run(
                tool("ffmpeg")?
                    .args([
                        "-v",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        color,
                        "-f",
                        "lavfi",
                        "-i",
                        "sine=f=440:r=8000",
                        "-c:a",
                        "pcm_s16le",
                        "-t",
                        "2",
                        "-c:v",
                        "ffv1",
                        "-pix_fmt",
                        "yuv420p",
                        "-f",
                        "matroska",
                        "-y",
                    ])
                    .arg(&source),
                "synthetic lossless test",
            )
        };
        create("testsrc2=s=192x128:r=10")?;
        assert_eq!(admit(&source)?, Some(FormatKind::Mkv));
        // A working medium preset must not conceal regressions in slower candidates.
        let counts = crate::ffprobe::movie_sample_counts(&source, &simple_movie(&source)?)?;
        assert_eq!(counts.pictures, 20);
        assert_eq!(counts.audio, [16000]);
        let proof = MovieHash::VerifySamples(&counts);
        let reference = movie_frame_hash(&source, root.path(), "source.hash", proof)?;
        for preset in ["slow", "slower", "veryslow"] {
            let movie = root.path().join(format!("{preset}.mov"));
            encode(&source, &movie, preset, TargetVideoFormat::HevcMov, &[])?;
            assert_eq!(
                movie_frame_hash(&movie, root.path(), &format!("{preset}.hash"), proof)?,
                reference,
                "{preset}"
            );
        }
        let input = FinalInputObservation::capture(&source)?;
        let sidecar = root.path().join("input.xmp");
        let packet = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/" photoshop:DateCreated="2020-10-01T01:02:03+08:00"/></rdf:RDF></x:xmpmeta>"#;
        fs::write(&sidecar, packet)?;
        let xmp = FinalInputObservation::capture(&sidecar)?;
        let output = root.path().join("test.mov");
        let sibling = root.path().join("input.jpg");
        fs::write(&sibling, [])?;
        assert!(prepare_local(&input, &output, Some(&xmp)).is_err());
        assert!(!output.try_exists()?);
        fs::remove_file(sibling)?;
        let merged = prepare_local(&input, &output, Some(&xmp))?
            .context("expected a smaller, verified HEVC movie")?;
        assert!(fs::read(merged.path())?.ends_with(packet));
        assert!(admit(&output)?.is_none());
        input.verify_unchanged()?;
        xmp.verify_unchanged()?;
        super::super::reverify_mov(&source, merged.path())?;
        super::super::advanced::verify_lossless_samples(&source, merged.path())?;
        create("color=blue:s=192x128:r=10")?;
        assert!(super::super::advanced::verify_lossless_samples(&source, merged.path()).is_err());
        assert!(verify(&source, merged.path()).is_err());

        // At 24 fps, Matroska's millisecond clock can overlap frame ends by one tick.
        create("testsrc2=s=192x128:r=24")?;
        let original = FinalInputObservation::capture(&source)?;
        let rounded = root.path().join("rounded.mov");
        assert!(prepare(&source, original.blake3(), &rounded, None)?.is_none());
        assert!(!rounded.try_exists()?);
        original.verify_unchanged()?;
        Ok(())
    }
}
