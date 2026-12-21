//! Replace only a redundant AAC configuration sample in a separately verified movie.
use super::{MoviePass, first_aac_config_sample, parse_u64_string_field};
use crate::io_utils::open_regular_nofollow;
use crate::process_runner::{ManagedProcess, video_process_hard_timeout};
use anyhow::{Context, Result, ensure};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::Command;

// AAC-LC, 44.1 kHz, stereo. ID_END emits no PCM and leaves the packet clock intact.
const CONFIG: [u8; 2] = [0x12, 0x10];
const END: [u8; 2] = [0xe0, 0];

fn evidence(source: &Path) -> Result<(u64, u64)> {
    // A byte repair must never invalidate a provenance signature or an unbounded box.
    crate::xmp_merger::check_mov_xmp_append(source)?;
    let info =
        first_aac_config_sample(source, true).context("No redundant AAC configuration sample")?;
    let track = &info["streams"][0];
    let offset =
        parse_u64_string_field(&info["packets"][0]["pos"]).context("Missing AAC offset")?;
    let count = parse_u64_string_field(&track["nb_frames"]).context("Missing AAC packet count")?;
    let end = offset.checked_add(2).context("Invalid AAC offset")?;
    ensure!(
        track["sample_rate"] == "44100"
            && track["channels"] == 2
            && count > 1
            && super::movie::inspect(source, Some(offset..end))?.is_none()
            && first_aac_config_sample(source, false).as_ref() == Some(&info),
        "Unsupported AAC configuration or movie structure"
    );
    Ok((offset, count))
}

fn expected_digest(mut file: std::fs::File, offset: u64, trailer: &[u8]) -> Result<blake3::Hash> {
    let mut hash = blake3::Hasher::new();
    hash.update_reader(Read::by_ref(&mut file).take(offset))?;
    let mut bytes = [0; 2];
    file.read_exact(&mut bytes)?;
    ensure!(bytes == CONFIG, "Unexpected AAC configuration bytes");
    Ok(hash
        .update(&END)
        .update_reader(file)?
        .update(trailer)
        .finalize())
}

fn playback(path: &Path, decoder: &str, strict: bool, count: u64) -> Result<blake3::Hash> {
    let mut cmd = Command::new(
        crate::common_utils::resolve_tool_path("ffmpeg")
            .context("AAC verification needs FFmpeg")?,
    );
    cmd.args(["-nostdin", "-v", "error", "-copyts", "-c:a", decoder]);
    if strict {
        cmd.args(["-xerror", "-err_detect", "explode"]);
    }
    cmd.arg("-i").arg(path).args([
        "-map",
        "0:a:0",
        "-map",
        "0:v:0",
        "-c:v",
        "copy",
        "-c:a",
        "pcm_f32le",
        "-abort_on",
        "empty_output_stream",
        "-f",
        "framehash",
        "-hash",
        "sha256",
        "-",
    ]);
    let output = ManagedProcess::spawn_captured(&mut cmd)?
        .wait_timeout(video_process_hard_timeout(), "AAC playback proof")?;
    let diagnostics_ok = if strict || decoder == "aac_at" {
        output.stderr.trim().is_empty()
    } else {
        let exhausted = output
            .stderr
            .lines()
            .filter(|line| line.ends_with(super::AAC_EXHAUSTED))
            .count();
        let rejected = output
            .stderr
            .lines()
            .filter(|line| {
                line.ends_with(
                    "Error submitting packet to decoder: Invalid data found when processing input",
                )
            })
            .count();
        (1..=2).contains(&exhausted)
            && rejected == 1
            && output.stderr.lines().count() == exhausted + rejected
    };
    let frames = output
        .stdout
        .lines()
        .filter(|line| line.starts_with("0,"))
        .count();
    ensure!(
        output.status.success()
            && diagnostics_ok
            && u64::try_from(frames)? == count - 1
            && output.stdout.lines().any(|line| line.starts_with("1,")),
        "{decoder} could not verify all AAC frames and video packets"
    );
    Ok(blake3::hash(output.stdout.as_bytes()))
}

fn verify(source: &Path, copy: &Path, offset: u64, count: u64, trailer: &[u8]) -> Result<()> {
    let expected = expected_digest(open_regular_nofollow(source)?, offset, trailer)?;
    let actual = blake3::Hasher::new()
        .update_reader(open_regular_nofollow(copy)?)?
        .finalize();
    ensure!(
        expected == actual,
        "Movie bytes differ beyond the AAC correction and verified XMP"
    );
    ensure!(
        super::hvc1_container(copy)?.is_some(),
        "Expected an hvc1 movie"
    );
    let inventory = super::movie_frame_inventory(copy, MoviePass::Audiovisual)?;
    let tracks = inventory["streams"]
        .as_array()
        .context("Missing movie inventory")?;
    ensure!(
        tracks.len() == 2
            && tracks.iter().any(|s| s["codec_name"] == "aac"
                && parse_u64_string_field(&s["nb_frames"]) == Some(count)
                && parse_u64_string_field(&s["nb_read_frames"]) == Some(count - 1))
            && super::decoded_movie_frames(copy, &inventory)?,
        "Incomplete audiovisual decode after AAC correction"
    );
    for decoder in ["aac_at", "aac", "aac_fixed"] {
        crate::batch_control::checkpoint()?;
        ensure!(
            playback(source, decoder, false, count)? == playback(copy, decoder, true, count)?,
            "{decoder} changed audio samples, video packets or playback timing"
        );
    }
    Ok(())
}

/// Verify that only the redundant AAC sample changed and playback is identical.
///
/// # Errors
/// Rejects missing decoder evidence, changes to other bytes, or a different timeline.
pub fn verify_aac_config_copy(source: &Path, copy: &Path) -> Result<()> {
    verify_aac_delivery(source, copy, None)
}

/// Verify the complete playback timeline and an optional byte-exact XMP append.
///
/// # Errors
/// Refuses any other change, unreadable media, or incomplete decoder evidence.
pub fn verify_aac_delivery(
    source: &Path,
    copy: &Path,
    embedded: Option<&crate::pipeline::verification::FinalInputObservation>,
) -> Result<()> {
    let (offset, count) = evidence(source)?;
    let trailer = embedded
        .map(|packet| crate::XmpMerger::mov_xmp_atom(source, packet.path(), packet.blake3()))
        .transpose()?
        .unwrap_or_default();
    verify(source, copy, offset, count, &trailer)?;
    if let Some(packet) = embedded {
        crate::metadata::verify_output_embedded_metadata_with_explicit_xmp(
            source,
            packet.path(),
            copy,
        )?;
        packet.verify_unchanged()?;
    }
    Ok(())
}

/// Create a verified, independent copy without overwriting any existing file.
///
/// # Errors
/// Refuses an unrecognized source, incomplete playback proof, or an occupied destination.
pub fn repair_aac_config_copy(source: &Path, copy: &Path) -> Result<()> {
    let (offset, count) = evidence(source)?;
    let mut input = open_regular_nofollow(source)?;
    let mut staged = tempfile::Builder::new()
        .suffix(".mp4")
        .tempfile_in(copy.parent().context("Missing AAC destination directory")?)?;
    std::io::copy(&mut input, &mut staged)?;
    staged.seek(SeekFrom::Start(offset))?;
    staged.write_all(&END)?;
    staged.as_file().sync_all()?;
    verify(source, staged.path(), offset, count, &[])?;
    staged.persist_noclobber(copy)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aac_copy_proof_covers_every_byte_and_rejects_wrong_offsets() -> Result<()> {
        let mut source = tempfile::NamedTempFile::new()?;
        source.write_all(b"prefix\x12\x10suffix")?;
        let digest = |offset| expected_digest(source.reopen()?, offset, &[]);
        let expected = digest(6)?;
        assert_eq!(expected, blake3::hash(b"prefix\xe0\0suffix"));
        assert_ne!(expected, blake3::hash(b"prefix\xe0\0suffiX"));
        assert!(digest(5).is_err());
        assert!(digest(u64::MAX).is_err());
        assert_eq!(
            expected_digest(source.reopen()?, 6, b"packet")?,
            blake3::hash(b"prefix\xe0\0suffixpacket")
        );
        Ok(())
    }
}
