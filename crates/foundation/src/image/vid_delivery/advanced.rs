//! Advanced VID takes proven originals through the same custody checks as regular VID.
use super::{FormatKind, lossless_mov, prepare_hvc1_mov, reverify_mov};
use crate::conversion_types::{
    ConversionConfig, ConversionOutput, ConversionStrategy, TargetVideoFormat,
};
use crate::pipeline::verification::FinalInputObservation;
use anyhow::{Context, Result, ensure};
use std::{fs, path::Path};

pub const ORIGINAL: &str = "Verified VID original delivered without transcoding";
pub const REMUX: &str = "Verified hvc1 stream copy to MOV";
pub const LOSSLESS: &str = "Sample-exact lossless HEVC MOV";
const ANIMATION: &str =
    "Lossless animation repack with original color, alpha, timing and loop controls";

/// Compare decoded video samples, audio and timestamps, independent of encoder flags.
/// # Errors
/// Any difference or incomplete read rejects this candidate.
pub fn verify_lossless_samples(input: &Path, output: &Path) -> Result<()> {
    verify_candidate_samples(input, output)?;
    crate::metadata::verify_remux_metadata(input, output)?;
    Ok(())
}

// The search file has not received its final embedded metadata yet.
pub(crate) fn verify_candidate_samples(input: &Path, output: &Path) -> Result<()> {
    let before = super::simple_movie(input)?;
    let after = super::simple_movie(output)?;
    let tracks = before["streams"]
        .as_array()
        .context("Missing video tracks")?;
    ensure!(
        tracks.iter().any(|track| track["codec_type"] == "video")
            && tracks
                .iter()
                .all(|track| matches!(track["codec_type"].as_str(), Some("video" | "audio")))
            && before["chapters"].as_array().is_some_and(Vec::is_empty)
            && after["chapters"].as_array().is_some_and(Vec::is_empty),
        "Lossless movie requires matching video and audio tracks without unproven resources"
    );
    lossless_mov::verify_samples(input, output, &before, &after)
}

/// Repeat the applicable media proof from current files before deletion.
pub(crate) fn verify(source: &FinalInputObservation, output: &FinalInputObservation) -> Result<()> {
    let _uncached = crate::common_utils::UncachedVerificationScope::new()?;
    let input = source.path();
    let delivered = output.path();
    let kind = crate::format_detect::detect_true_format(delivered)?;
    let xmp = crate::metadata::standalone_delivery_xmp(input)?;
    if let Some(packet) = xmp.as_deref() {
        ensure!(
            !crate::metadata::xmp_has_other_source(input, packet)?,
            "Ambiguous VID sidecar"
        );
        crate::metadata::verify_output_embedded_metadata_with_explicit_xmp(
            input, packet, delivered,
        )?;
        let sidecar = FinalInputObservation::capture(packet)?;
        if kind == FormatKind::Gif {
            let work = tempfile::tempdir()?;
            let expected = work.path().join("check.gif");
            crate::XmpMerger::write_gif_delivery(
                input,
                packet,
                &expected,
                source.blake3(),
                sidecar.blake3(),
            )?;
            ensure!(
                FinalInputObservation::capture(&expected)?.blake3() == output.blake3(),
                "GIF differs from the verified XMP delivery"
            );
            return Ok(());
        }
        if matches!(kind, FormatKind::Mov | FormatKind::Mp4)
            && crate::ffprobe::hvc1_container(input)? == Some(kind)
        {
            let expected = crate::XmpMerger::original_mov_xmp_digest(
                input,
                packet,
                source.blake3(),
                sidecar.blake3(),
            )?;
            ensure!(
                expected.to_hex().as_str() == output.blake3(),
                "Movie differs from the verified XMP delivery"
            );
            return Ok(());
        }
    }
    match kind {
        FormatKind::Mov => reverify_mov(input, delivered),
        FormatKind::Mkv => verify_lossless_samples(input, delivered),
        _ => anyhow::bail!("No exact VID delivery proof. Source retained"),
    }
}

/// Merge the original sidecar into the exact GIF bytes being delivered.
pub(crate) fn merge_gif(
    media: &FinalInputObservation,
    packet: &FinalInputObservation,
    staged: &Path,
) -> Result<()> {
    crate::XmpMerger::write_gif_delivery(
        media.path(),
        packet.path(),
        staged,
        media.blake3(),
        packet.blake3(),
    )?;
    ensure!(
        crate::media_meta_utils::gif_has_displayed_motion(staged)?,
        "Staged GIF lacks displayed motion"
    );
    Ok(())
}

/// Publish only a verified original or an independently proven MOV. A skipped
/// candidate never becomes a Photos receipt or qualifies for source cleanup.
/// # Errors
/// Rejects changes during staging, ambiguous sidecars and output collisions.
pub fn deliver(
    input: &Path,
    config: &ConversionConfig,
    kind: FormatKind,
    lossless: bool,
) -> Result<Option<ConversionOutput>> {
    ensure!(
        !crate::delivery_codec_strategy::exclude_regular(),
        "Regular VID route excluded"
    );
    deliver_kind(input, config, kind, lossless)
}

/// Optimize the existing animation only when flat conversion cannot prove playback.
/// # Errors
/// Rejects ambiguous metadata, changed inputs and incomplete publication.
pub fn repack_animation(
    input: &Path,
    config: &ConversionConfig,
) -> Result<Option<ConversionOutput>> {
    let kind = super::detect_regular_file_format(input)?;
    if !super::is_animation(input, kind)?
        || super::super::special_media::advanced_original_only(input)?.is_some()
    {
        return Ok(None);
    }
    deliver_kind(input, config, kind, false)
}

fn deliver_kind(
    input: &Path,
    config: &ConversionConfig,
    mut kind: FormatKind,
    lossless: bool,
) -> Result<Option<ConversionOutput>> {
    let animation = matches!(kind, FormatKind::Png | FormatKind::WebP);
    let policy = crate::delivery_codec_strategy::advanced_regular_policy();
    if animation && !policy.special_media {
        return Ok(None);
    }
    let root = if let Some(root) = config.output_dir.as_deref() {
        root
    } else if config.in_place() || lossless {
        input.parent().context("Missing VID source folder")?
    } else {
        return Ok(None);
    };
    let relative = if let (Some(base), Some(_)) = (&config.base_dir, &config.output_dir) {
        input.strip_prefix(base)?
    } else {
        Path::new(input.file_name().context("Missing VID filename")?)
    };
    if !config.in_place() && !lossless && root.join(relative) == input {
        return Ok(None);
    }
    let companions = crate::metadata::find_xmp_and_aae(input)?;
    if companions.aae.is_some() || (!policy.merge_xmp && companions.xmp.is_some()) {
        return Ok(None);
    }
    let xmp = companions
        .xmp
        .as_deref()
        .map(FinalInputObservation::capture)
        .transpose()?;
    if let Some(packet) = &xmp {
        ensure!(
            !crate::metadata::xmp_has_other_source(input, packet.path())?,
            "Ambiguous VID sidecar"
        );
    }
    let source = FinalInputObservation::capture(input)?;
    let remux = config.apple_compat()
        && policy.prefer_mov
        && kind == FormatKind::Mp4
        && !root.join(relative.with_extension("mov")).try_exists()?
        && (policy.special_media || !crate::ffprobe::probe_presentation(input)?.0.is_hdr());
    let work = (animation || lossless || remux || xmp.is_some())
        .then(tempfile::tempdir)
        .transpose()?;
    let mut prepared = None;
    let mut reason = ORIGINAL;
    if let Some(work) = &work
        && animation
    {
        let path = work.path().join(if kind == FormatKind::Png {
            "candidate.png"
        } else {
            "candidate.webp"
        });
        if !super::repack::prepare(kind, input, &path, xmp.as_ref())? {
            return Ok(None);
        }
        lossless_mov::preserve_filesystem(input, &path)?;
        let candidate = FinalInputObservation::capture(&path)?;
        tracing::info!(
            ?kind,
            source_bytes = source.metadata().len(),
            output_bytes = candidate.metadata().len(),
            embedded_xmp = xmp.is_some(),
            "Verified original animation controls and lossless frame data"
        );
        prepared = Some(candidate);
        reason = ANIMATION;
    } else if let Some(work) = &work {
        let path = work.path().join("candidate.mov");
        let hash = if lossless {
            let Some(hash) =
                lossless_mov::prepare(input, source.blake3(), &path, companions.xmp.as_deref())?
            else {
                return Ok(None);
            };
            Some(hash)
        } else if remux {
            prepare_hvc1_mov(input, source.blake3(), &path, companions.xmp.as_deref())?
        } else {
            None
        };
        if let Some(hash) = hash {
            let movie = FinalInputObservation::capture(&path)?;
            ensure!(movie.blake3() == hash, "MOV changed before publication");
            kind = FormatKind::Mov;
            reason = if lossless { LOSSLESS } else { REMUX };
            prepared = Some(movie);
        }
        if let Some(packet) = &xmp {
            let media = prepared.as_ref().unwrap_or(&source);
            let staged = work.path().join(match kind {
                FormatKind::Gif => "merged.gif",
                FormatKind::Mp4 => "merged.mp4",
                _ => "merged.mov",
            });
            let expected = if kind == FormatKind::Gif {
                merge_gif(media, packet, &staged)?;
                None
            } else {
                Some(crate::XmpMerger::write_mov_delivery(
                    media.path(),
                    packet.path(),
                    &staged,
                    media.blake3(),
                    packet.blake3(),
                )?)
            };
            if lossless && fs::metadata(&staged)?.len() >= source.metadata().len() {
                return Ok(None);
            }
            lossless_mov::preserve_filesystem(input, &staged)?;
            let merged = FinalInputObservation::capture(&staged)?;
            if let Some(digest) = expected {
                ensure!(
                    merged.blake3() == digest.to_hex().as_str(),
                    "Movie changed after XMP verification"
                );
            }
            prepared = Some(merged);
        }
    }
    let (target, ext) = match kind {
        FormatKind::Png => (TargetVideoFormat::Apng, "png"),
        FormatKind::WebP => (TargetVideoFormat::AnimatedWebP, "webp"),
        FormatKind::Gif => (TargetVideoFormat::Gif, "gif"),
        FormatKind::Mov => (TargetVideoFormat::HevcMov, "mov"),
        FormatKind::Mp4 => (TargetVideoFormat::HevcMp4, "mp4"),
        _ => anyhow::bail!("Unsupported VID original"),
    };
    let name = if root.join(relative) == input
        && relative
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case(ext))
    {
        if prepared.is_none() {
            return Ok(None);
        }
        relative.with_extension(format!("pemia.{ext}"))
    } else {
        relative.with_extension(ext)
    };
    let output = root.join(&name);
    let deliverable = prepared.as_ref().unwrap_or(&source);
    source.verify_unchanged()?;
    fs::create_dir_all(root)?;
    crate::metadata::ScannedCopyRoot::open(root)?.publish(&name, deliverable)?;
    let delivered = FinalInputObservation::capture(&output)?;
    ensure!(
        delivered.blake3() == deliverable.blake3(),
        "Delivered VID file changed"
    );
    ensure!(
        crate::metadata::find_xmp_and_aae(input)? == companions,
        "VID companions changed"
    );
    if let Some(packet) = xmp {
        packet.verify_unchanged()?;
    }
    source.verify_unchanged()?;
    if config.should_delete_original() {
        if animation {
            super::super::special_media::verify_delivery(input, &output, false)?;
        } else if source.blake3() != delivered.blake3() {
            verify(&source, &delivered)?;
        }
        ensure!(
            crate::live_photo::find_live_companions(input)?.is_empty(),
            "Live Photo companion found"
        );
        crate::checkpoint::safe_delete_original_observed(input, &output, 1, &source, &delivered)?;
    }
    let input_size = source.metadata().len();
    let output_size = delivered.metadata().len();
    Ok(Some(ConversionOutput {
        input_path: input.display().to_string(),
        output_path: output.display().to_string(),
        strategy: ConversionStrategy {
            target,
            reason: reason.into(),
            command: String::new(),
            preserve_audio: !animation && kind != FormatKind::Gif,
            crf: 0.0,
            lossless: true,
        },
        input_size,
        output_size,
        size_ratio: crate::numeric_cast::u64_to_f64(output_size)
            / crate::numeric_cast::u64_to_f64(input_size.max(1)),
        success: true,
        message: reason.into(),
        final_crf: 0.0,
        exploration_attempts: 0,
        blake3: Some(delivered.blake3().to_owned()),
        ignored: false,
    }))
}
