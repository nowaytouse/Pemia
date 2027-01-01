//! Verified deliveries of movies with a repeated AAC configuration sample.
use crate::batch::DiscoveredSource;
use crate::gif_recovery::Destination;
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
        && (metadata::xmp_has_other_source(movie, path)?
            || crate::image::special_media::sidecar_reason(path)
                .map_err(io::Error::other)?
                .is_some())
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

fn companion_path(input: &Path, output: &Path, packet: &Path) -> io::Result<PathBuf> {
    if output.file_name() == input.file_name() {
        Ok(output.with_file_name(
            packet
                .file_name()
                .ok_or_else(|| io::Error::other(COMPANION))?,
        ))
    } else {
        Ok(output.with_added_extension("xmp"))
    }
}

fn check_sidecars(
    input: &Path,
    output: &Path,
    expected: Option<&FinalInputObservation>,
    destination: Destination,
) -> io::Result<()> {
    let delivered = observe_sidecar(output)?;
    if sidecar(input)?.as_deref() != expected.map(FinalInputObservation::path)
        || delivered.is_some() != (expected.is_some() && matches!(destination, Destination::Local))
    {
        return Err(io::Error::other("AAC movie companion changed"));
    }
    if let Some(original) = expected {
        original.verify_unchanged()?;
        let Some(copy) = delivered else { return Ok(()) };
        if copy.path() != companion_path(input, output, original.path())?
            || copy.blake3() != original.blake3()
        {
            return Err(io::Error::other(COMPANION));
        }
        Destination::Local.check_metadata(original.path(), copy.path())?;
        copy.verify_unchanged()?;
    }
    Ok(())
}

/// Publish a verified movie. Photos needs embedded XMP, local copies keep a separate packet.
/// # Errors
/// Refuses linked paths, unsafe companions, changed inputs and conflicting deliveries.
pub fn recover(
    source: &DiscoveredSource,
    output: &Path,
    relative_path: &Path,
    delivery: Destination,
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
    let parent = root.join(relative.parent().ok_or(STORAGE)?);
    let in_place = match parent.canonicalize() {
        Ok(dir) => Some(dir.as_path()) == source.resolved_path().parent(),
        Err(e) if e.kind() == io::ErrorKind::NotFound => false,
        Err(_) => return Err(STORAGE),
    };
    let photos = matches!(delivery, Destination::Photos);
    if photos && in_place {
        return Err(COLLISION);
    }
    let relative = if in_place {
        relative.with_added_extension("repaired.mp4")
    } else {
        relative.to_path_buf()
    };
    let relative = relative.as_path();
    validate_no_symlink_components(&root, relative).map_err(|_| STORAGE)?;
    let destination = root.join(relative);
    source.verify_discovery_metadata().map_err(|_| CHANGED)?;
    if crate::conversion::input_file_is_symlink(input).map_err(|_| CHANGED)? {
        return Err(CHANGED);
    }
    let packet = observe_sidecar(input).map_err(|_| COMPANION)?;
    let xmp = packet.as_ref().map(FinalInputObservation::path);
    if photos
        && xmp.is_some()
        && !crate::delivery_codec_strategy::advanced_regular_policy().merge_xmp
    {
        return Err("aac_recovery_xmp_required");
    }
    let companion = xmp
        .filter(|_| !photos)
        .map(|path| companion_path(input, &destination, path))
        .transpose()
        .map_err(|_| COMPANION)?;
    if parent.try_exists().map_err(|_| STORAGE)? {
        if let Some(saved) = observe_sidecar(&destination).map_err(|_| COMPANION)? {
            if Some(saved.path()) != companion.as_deref()
                || Some(saved.blake3()) != packet.as_ref().map(FinalInputObservation::blake3)
            {
                return Err(COLLISION);
            }
            Destination::Local
                .check_metadata(xmp.ok_or(COLLISION)?, saved.path())
                .map_err(|_| METADATA)?;
        }
        if let Some(path) = &companion
            && metadata::xmp_has_other_source(&destination, path).map_err(|_| COMPANION)?
        {
            return Err(COMPANION);
        }
    }
    crate::media_conversion_gate::reject_suspected_apate_wrapper(input).map_err(|_| UNVERIFIED)?;
    let private =
        crate::media_conversion_gate::private_media_tempdir("pemia-aac-").map_err(|_| STORAGE)?;
    let copy = private.path().join("repaired.mp4");
    crate::ffprobe::repair_aac_config_copy(input, &copy).map_err(|_| UNVERIFIED)?;
    let staged = FinalInputObservation::capture(&copy).map_err(|_| STORAGE)?;
    if (photos || in_place)
        && (!input
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("mp4"))
            || crate::format_detect::detect_true_format(&copy).ok()
                != Some(crate::format_detect::FormatKind::Mp4))
    {
        return Err(UNVERIFIED);
    }
    let staged = if let Some(packet) = packet.as_ref().filter(|_| photos) {
        let merged = private.path().join("upload.mp4");
        let expected = crate::XmpMerger::write_mov_delivery(
            &copy,
            packet.path(),
            &merged,
            staged.blake3(),
            packet.blake3(),
        )
        .map_err(|_| COMPANION)?;
        let ready = FinalInputObservation::capture(&merged).map_err(|_| STORAGE)?;
        if ready.blake3() != expected.to_hex().as_str() {
            return Err(COMPANION);
        }
        ready
    } else {
        staged
    };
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
            delivery.preserve(input, file)?;
            failure = STORAGE;
            Ok(())
        })
        .map_err(|_| failure)?;
    if let (Some(packet), Some(path)) = (&packet, companion) {
        let companion = relative.with_file_name(path.file_name().ok_or(COMPANION)?);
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
                    Destination::Local.preserve(packet.path(), file)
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
    delivery
        .check_metadata(input, &destination)
        .map_err(|_| METADATA)?;
    check_sidecars(input, &destination, packet.as_ref(), delivery).map_err(|_| COMPANION)?;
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
    destination: Destination,
) -> anyhow::Result<()> {
    let _fresh = crate::common_utils::UncachedVerificationScope::new()?;
    let (input, output) = (original.path(), delivered.path());
    anyhow::ensure!(
        (input.file_name() == output.file_name()
            || (matches!(destination, Destination::Local)
                && output == input.with_added_extension("repaired.mp4")))
            && original.blake3() != delivered.blake3(),
        "unexpected AAC recovery path or unchanged movie"
    );
    let packet = observe_sidecar(input)?;
    let embedded = packet
        .as_ref()
        .filter(|_| matches!(destination, Destination::Photos));
    anyhow::ensure!(
        embedded.is_none() || crate::delivery_codec_strategy::advanced_regular_policy().merge_xmp,
        "AAC Photos delivery requires XMP merge permission"
    );
    crate::ffprobe::verify_aac_delivery(input, output, embedded)?;
    destination.check_metadata(input, output)?;
    check_sidecars(input, output, packet.as_ref(), destination)?;
    original.verify_unchanged()?;
    delivered.verify_unchanged()?;
    Ok(())
}

#[cfg(all(test, target_os = "macos"))]
pub(crate) fn write_test_movie(movie: &Path) -> anyhow::Result<()> {
    use std::process::Command;
    let dir = tempfile::tempdir()?;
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
        .arg(movie)
        .output()?;
    assert!(synthetic.status.success());
    assert!(
        String::from_utf8_lossy(&synthetic.stderr)
            .lines()
            .all(|s| s.ends_with("Input buffer exhausted before END element found"))
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aac_recovery_refuses_photos_in_place_unowned_or_changed_sources() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("clip.MOV");
        let output = dir.path().join("out");
        fs::write(&path, b"synthetic")?;
        let source = DiscoveredSource::from_metadata(&path, &fs::metadata(&path)?)?;
        let run = || recover(&source, &output, Path::new("clip.MOV"), Destination::Local);
        assert_eq!(
            recover(&source, dir.path(), Path::new(""), Destination::Photos),
            Err(COLLISION)
        );
        assert_eq!(
            recover(&source, &output, Path::new("other.mov"), Destination::Local),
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
        let dir = tempfile::tempdir()?;
        let root = dir.path().join("source");
        let output = dir.path().join("out");
        fs::create_dir(&root)?;
        let movie = root.join("clip.MP4");
        let packet = root.join("clip.MP4.XMP");
        write_test_movie(&movie)?;
        fs::write(&packet, br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"/>"#)?;
        let mark = b"0081;11223344;Synthetic;12345678-0000-4000-8000-000000000001";
        xattr::set(&packet, "com.apple.quarantine", mark)?;
        let source = DiscoveredSource::from_metadata(&movie, &fs::metadata(&movie)?)?;
        let run = || recover(&source, &output, Path::new("clip.MP4"), Destination::Local);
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
        verify_recovered(&original, &delivered, Destination::Local)?;
        fs::write(&xmp, b"changed")?;
        assert!(verify_recovered(&original, &delivered, Destination::Local).is_err());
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
