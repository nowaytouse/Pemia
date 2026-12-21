//! Verified adjacent copies of movies with a repeated AAC configuration sample.
use crate::batch::DiscoveredSource;
use crate::metadata::{self, ScannedCopyRoot};
use crate::pipeline::verification::{FinalInputObservation, validate_no_symlink_components};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

const STORAGE: &str = "aac_recovery_storage";
const COMPANION: &str = "aac_recovery_companion";
const METADATA: &str = "aac_recovery_metadata";
const COLLISION: &str = "aac_recovery_collision";
const CHANGED: &str = "aac_source_changed";
const UNVERIFIED: &str = "aac_config_unverified";

fn sidecar(movie: &Path) -> io::Result<Option<PathBuf>> {
    let packet = metadata::standalone_delivery_xmp(movie)?;
    if let Some(path) = &packet
        && metadata::xmp_has_other_source(movie, path)?
    {
        return Err(io::Error::other("ambiguous AAC movie companion"));
    }
    Ok(packet)
}

fn observe_sidecar(movie: &Path) -> io::Result<Option<FinalInputObservation>> {
    sidecar(movie)?
        .as_deref()
        .map(FinalInputObservation::capture)
        .transpose()
}

#[cfg(target_os = "macos")]
fn quarantine(path: &Path) -> io::Result<Option<Vec<u8>>> {
    metadata::quarantine::read_quarantine(&crate::io_utils::open_regular_nofollow(path)?)
}

#[cfg(target_os = "macos")]
fn prepare_original(input: &Path, file: &tempfile::NamedTempFile) -> io::Result<()> {
    crate::fast_img::preserve_gif_transport_quarantine(
        file.path(),
        file.as_file(),
        quarantine(input)?.as_deref(),
    )?;
    metadata::preserve_private_original_transport_metadata(input, file.path())?;
    check_metadata(input, file.path())
}

fn check_metadata(input: &Path, output: &Path) -> io::Result<()> {
    metadata::verify_exact_metadata_copy(input, output)?;
    #[cfg(target_os = "macos")]
    if quarantine(input)? != quarantine(output)? {
        return Err(io::Error::other("AAC recovery quarantine changed"));
    }
    Ok(())
}

fn check_sidecars(
    input: &Path,
    output: &Path,
    expected: Option<&FinalInputObservation>,
) -> io::Result<()> {
    let delivered = observe_sidecar(output)?;
    if sidecar(input)?.as_deref() != expected.map(FinalInputObservation::path)
        || expected.map(|p| (p.path().file_name(), p.blake3()))
            != delivered
                .as_ref()
                .map(|p| (p.path().file_name(), p.blake3()))
    {
        return Err(io::Error::other("AAC movie companion changed"));
    }
    if let (Some(original), Some(copy)) = (expected, delivered) {
        check_metadata(original.path(), copy.path())?;
        original.verify_unchanged()?;
        copy.verify_unchanged()?;
    }
    Ok(())
}

/// Publish a verified movie and an exact, unmerged XMP beside it. Never overwrite either source.
/// # Errors
/// Refuses linked paths, unsafe companions, changed inputs and conflicting deliveries.
pub fn recover(
    source: &DiscoveredSource,
    output: &Path,
    relative_path: &Path,
) -> Result<(PathBuf, u64), &'static str> {
    let input = source.path();
    let name = input.file_name().ok_or(STORAGE)?;
    let relative = if relative_path.as_os_str().is_empty() {
        Path::new(name)
    } else {
        relative_path
    };
    if !input.ends_with(relative) || relative.file_name() != Some(name) {
        return Err(STORAGE);
    }
    let root = std::path::absolute(output).map_err(|_| STORAGE)?;
    validate_no_symlink_components(&root, relative).map_err(|_| STORAGE)?;
    let destination = root.join(relative);
    let parent = destination.parent().ok_or(STORAGE)?;
    source.verify_discovery_metadata().map_err(|_| CHANGED)?;
    if crate::conversion::input_file_is_symlink(input).map_err(|_| CHANGED)? {
        return Err(CHANGED);
    }
    let packet = observe_sidecar(input).map_err(|_| COMPANION)?;
    let xmp = packet.as_ref().map(FinalInputObservation::path);
    if parent.try_exists().map_err(|_| STORAGE)? {
        if Some(parent.canonicalize().map_err(|_| STORAGE)?.as_path())
            == source.resolved_path().parent()
        {
            return Err(COLLISION);
        }
        if let Some(saved) = observe_sidecar(&destination).map_err(|_| COMPANION)? {
            if saved.path().file_name() != xmp.and_then(Path::file_name)
                || Some(saved.blake3()) != packet.as_ref().map(FinalInputObservation::blake3)
            {
                return Err(COLLISION);
            }
            check_metadata(xmp.ok_or(COLLISION)?, saved.path()).map_err(|_| METADATA)?;
        }
        if let Some(path) = xmp
            && metadata::xmp_has_other_source(&destination, path).map_err(|_| COMPANION)?
        {
            return Err(COMPANION);
        }
    }
    crate::media_conversion_gate::reject_suspected_apate_wrapper(input).map_err(|_| UNVERIFIED)?;
    let private =
        crate::media_conversion_gate::private_media_tempdir("pemia-aac-").map_err(|_| STORAGE)?;
    let copy = private.path().join(name);
    crate::ffprobe::repair_aac_config_copy(input, &copy).map_err(|_| UNVERIFIED)?;
    let staged = FinalInputObservation::capture(&copy).map_err(|_| STORAGE)?;
    if staged.blake3() == source.content_blake3() {
        return Err(UNVERIFIED);
    }
    source.verify_unchanged().map_err(|_| CHANGED)?;
    if sidecar(input).map_err(|_| COMPANION)?.as_deref() != xmp {
        return Err(COMPANION);
    }
    if let Some(packet) = &packet {
        packet.verify_unchanged().map_err(|_| COMPANION)?;
    }

    fs::create_dir_all(&root).map_err(|_| STORAGE)?;
    let publications = ScannedCopyRoot::open(&root).map_err(|_| STORAGE)?;
    let existing = destination.try_exists().map_err(|_| STORAGE)?;
    let mut failure = if existing { COLLISION } else { STORAGE };
    publications
        .publish_with_metadata(relative, &staged, input, |file| {
            failure = METADATA;
            #[cfg(target_os = "macos")]
            prepare_original(input, file)?;
            #[cfg(not(target_os = "macos"))]
            metadata::preserve_filesystem_for_delivery(input, file.path())?;
            failure = STORAGE;
            Ok(())
        })
        .map_err(|_| failure)?;
    if let Some(packet) = &packet {
        let companion = relative.with_file_name(packet.path().file_name().ok_or(COMPANION)?);
        // macOS can rewrite the quarantine value during a native metadata copy.
        // Stage just the bytes, then use the same original metadata path as the movie.
        #[cfg(target_os = "macos")]
        {
            let mut bytes = tempfile::NamedTempFile::new_in(private.path()).map_err(|_| STORAGE)?;
            let mut reader =
                crate::io_utils::open_regular_nofollow(packet.path()).map_err(|_| COMPANION)?;
            packet.verify_open_file(&reader).map_err(|_| COMPANION)?;
            io::copy(&mut reader, &mut bytes).map_err(|_| STORAGE)?;
            let staged = FinalInputObservation::capture(bytes.path()).map_err(|_| STORAGE)?;
            if staged.blake3() != packet.blake3() {
                return Err(COMPANION);
            }
            publications
                .publish_with_metadata(&companion, &staged, packet.path(), |file| {
                    prepare_original(packet.path(), file)
                })
                .map_err(|_| COMPANION)?;
        }
        #[cfg(not(target_os = "macos"))]
        publications
            .publish(&companion, packet)
            .map_err(|_| COMPANION)?;
    }
    validate_no_symlink_components(&root, relative).map_err(|_| STORAGE)?;
    let delivered = FinalInputObservation::capture(&destination).map_err(|_| STORAGE)?;
    if delivered.blake3() != staged.blake3() {
        return Err(STORAGE);
    }
    check_metadata(input, &destination).map_err(|_| METADATA)?;
    check_sidecars(input, &destination, packet.as_ref()).map_err(|_| COMPANION)?;
    source.verify_unchanged().map_err(|_| CHANGED)?;
    delivered.verify_unchanged().map_err(|_| STORAGE)?;
    Ok((destination, delivered.metadata().len()))
}

/// Recheck the repaired movie, filesystem metadata and both adjacent namespaces.
/// # Errors
/// Refuses byte drift, timing or packet changes, metadata loss and companion ambiguity.
pub fn verify_recovered(
    original: &FinalInputObservation,
    delivered: &FinalInputObservation,
) -> anyhow::Result<()> {
    let _fresh = crate::common_utils::UncachedVerificationScope::new()?;
    let (input, output) = (original.path(), delivered.path());
    anyhow::ensure!(
        input.file_name() == output.file_name() && original.blake3() != delivered.blake3(),
        "expected a distinct AAC recovery under the original name"
    );
    let packet = observe_sidecar(input)?;
    crate::ffprobe::verify_aac_config_copy(input, output)?;
    check_metadata(input, output)?;
    check_sidecars(input, output, packet.as_ref())?;
    original.verify_unchanged()?;
    delivered.verify_unchanged()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aac_recovery_refuses_in_place_unowned_or_changed_sources() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("clip.MOV");
        let output = dir.path().join("out");
        fs::write(&path, b"synthetic")?;
        let source = DiscoveredSource::from_metadata(&path, &fs::metadata(&path)?)?;
        let run = || recover(&source, &output, Path::new("clip.MOV"));
        assert_eq!(recover(&source, dir.path(), Path::new("")), Err(COLLISION));
        assert_eq!(
            recover(&source, &output, Path::new("other.mov")),
            Err(STORAGE)
        );
        fs::write(path.with_extension("AAE"), b"adjustments")?;
        assert_eq!(run(), Err(COMPANION));
        fs::remove_file(path.with_extension("AAE"))?;
        fs::write(path.with_extension("xmp"), b"metadata")?;
        fs::write(path.with_added_extension("XMP"), b"ambiguous")?;
        assert_eq!(run(), Err(COMPANION));
        fs::remove_file(path.with_added_extension("XMP"))?;
        fs::write(path.with_extension("HEIC"), b"possible Live Photo")?;
        assert_eq!(run(), Err(COMPANION));
        fs::remove_file(path.with_extension("HEIC"))?;
        fs::write(&path, b"changed after discovery")?;
        assert_eq!(run(), Err(CHANGED));
        assert!(!output.exists());
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires FFmpeg with libx265, aac_fixed and AudioToolbox"]
    fn aac_recovery_keeps_exact_xmp_and_rechecks_delivery() -> anyhow::Result<()> {
        use std::process::Command;
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("source");
        let output = dir.path().join("out");
        fs::create_dir(&root)?;
        let movie = root.join("clip.MP4");
        let packet = root.join("clip.MP4.XMP");
        let audio = dir.path().join("tone.aac");
        let tone = Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "sine=sample_rate=44100:duration=1",
                "-ac",
                "2",
                "-c:a",
                "aac",
                "-f",
                "adts",
                "-",
            ])
            .output()?;
        assert!(tone.status.success() && tone.stderr.is_empty());
        // One ADTS packet carries only the AAC-LC track configuration.
        let mut bytes = vec![0xff, 0xf1, 0x50, 0x80, 0x01, 0x3f, 0xfc, 0x12, 0x10];
        bytes.extend(tone.stdout);
        fs::write(&audio, bytes)?;
        let synthetic = Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=s=64x64:r=8:d=1",
                "-f",
                "aac",
                "-i",
            ])
            .arg(&audio)
            .args([
                "-c:v",
                "libx265",
                "-x265-params",
                "bframes=0:pools=1:log-level=error",
                "-tag:v",
                "hvc1",
                "-c:a",
                "copy",
                "-bsf:a",
                "aac_adtstoasc",
                "-use_editlist",
                "0",
            ])
            .arg(&movie)
            .output()?;
        assert!(synthetic.status.success());
        assert!(
            String::from_utf8_lossy(&synthetic.stderr)
                .lines()
                .all(|s| s.ends_with("Input buffer exhausted before END element found"))
        );
        fs::write(&packet, br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"/>"#)?;
        let mark = b"0081;11223344;Synthetic;12345678-0000-4000-8000-000000000001";
        xattr::set(&packet, "com.apple.quarantine", mark)?;
        let source = DiscoveredSource::from_metadata(&movie, &fs::metadata(&movie)?)?;
        let run = || recover(&source, &output, Path::new("clip.MP4"));
        let (target, size) = run().map_err(anyhow::Error::msg)?;
        assert_eq!(target, output.join("clip.MP4"));
        assert_eq!(size, source.bytes());
        let xmp = output.join("clip.MP4.XMP");
        assert_eq!(
            xattr::get(&xmp, "com.apple.quarantine")?.as_deref(),
            Some(mark.as_slice())
        );
        assert_eq!(fs::read(&xmp)?, fs::read(&packet)?);
        let original = FinalInputObservation::capture(&movie)?;
        let delivered = FinalInputObservation::capture(&target)?;
        verify_recovered(&original, &delivered)?;
        fs::write(&xmp, b"changed")?;
        assert!(verify_recovered(&original, &delivered).is_err());
        assert_eq!(run(), Err(COLLISION));
        assert_eq!(fs::read(&xmp)?, b"changed");
        fs::remove_file(&xmp)?;
        fs::write(&target, b"unrelated")?;
        assert_eq!(run(), Err(COLLISION));
        assert_eq!(fs::read(&target)?, b"unrelated");
        assert!(!xmp.exists());
        original.verify_unchanged()?;
        source.verify_unchanged()?;
        Ok(())
    }
}
