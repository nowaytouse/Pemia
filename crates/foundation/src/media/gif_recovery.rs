//! Deterministic GIF reconstruction. Publication alone never authorizes cleanup.
use crate::batch::DiscoveredSource;
use crate::io_utils::open_regular_nofollow;
use crate::metadata::{self, ScannedCopyRoot};
use crate::pipeline::verification::{FinalInputObservation, validate_no_symlink_components};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};

const STORAGE: &str = "gif_recovery_storage";
const COMPANION: &str = "gif_recovery_companion";
const METADATA: &str = "gif_recovery_metadata";
const COLLISION: &str = "gif_recovery_collision";
const CHANGED: &str = "gif_source_changed";

fn sidecar(path: &Path) -> io::Result<Option<PathBuf>> {
    let packet = metadata::standalone_delivery_xmp(path)?;
    if let Some(xmp) = &packet
        && (!crate::delivery_codec_strategy::advanced_regular_policy().merge_xmp
            || metadata::xmp_has_other_source(path, xmp)?)
    {
        return Err(io::Error::other("unverified GIF companion"));
    }
    Ok(packet)
}

fn check_sidecar(input: &Path, packet: Option<&FinalInputObservation>) -> Result<(), &'static str> {
    if sidecar(input).map_err(|_| COMPANION)?.as_deref() != packet.map(FinalInputObservation::path)
    {
        return Err(COMPANION);
    }
    if let Some(packet) = packet {
        packet.verify_unchanged().map_err(|_| COMPANION)?;
    }
    Ok(())
}

// Rebuild from the original bitstream even on verification. The private, repaired
// file is used for embedding only; it must never decide which XMP belongs to us.
fn stage(
    input: &Path,
    hash: &str,
    size: u64,
    work: &Path,
) -> Result<(FinalInputObservation, Option<FinalInputObservation>), &'static str> {
    if size > 64 * 1024 * 1024 {
        return Err("gif_repair_limit");
    }
    crate::media_conversion_gate::reject_suspected_apate_wrapper(input)
        .map_err(|_| "gif_invalid")?;
    let packet = sidecar(input)
        .map_err(|_| COMPANION)?
        .as_deref()
        .map(FinalInputObservation::capture)
        .transpose()
        .map_err(|_| COMPANION)?;
    let mut bytes = Vec::new();
    open_regular_nofollow(input)
        .and_then(|f| f.take(size + 1).read_to_end(&mut bytes))
        .map_err(|_| "gif_read_failed")?;
    if bytes.len() as u64 != size || blake3::hash(&bytes).to_hex().as_str() != hash {
        return Err(CHANGED);
    }
    let repaired = crate::media_meta_utils::repair_gif(&bytes)?;
    drop(bytes);
    let path = work.join("repaired.gif");
    fs::File::create_new(&path)
        .and_then(|mut f| f.write_all(&repaired))
        .map_err(|_| STORAGE)?;
    let observed = FinalInputObservation::capture(&path).map_err(|_| STORAGE)?;
    if observed.blake3() != blake3::hash(&repaired).to_hex().as_str() {
        return Err(STORAGE);
    }
    let ready = if let Some(xmp) = &packet {
        let mut embedded = false;
        crate::media_meta_utils::scan_gif_headers_from_bytes(&repaired, |_| embedded = true)
            .map_err(|_| COMPANION)?;
        drop(repaired);
        let path = work.join("merged.gif");
        crate::image::vid_delivery::advanced::merge_gif(&observed, xmp, &path)
            .map_err(|_| COMPANION)?;
        // A sidecar overlay must not mask the loss of an original embedded value.
        if embedded {
            metadata::verify_remux_metadata(observed.path(), &path).map_err(|_| COMPANION)?;
        }
        FinalInputObservation::capture(&path).map_err(|_| STORAGE)?
    } else {
        observed
    };
    Ok((ready, packet))
}

#[derive(Clone, Copy)]
pub enum Destination {
    Local,
    Photos,
}

impl Destination {
    #[must_use]
    pub const fn for_photos(photos: bool) -> Self {
        if photos { Self::Photos } else { Self::Local }
    }

    #[cfg(target_os = "macos")]
    fn expected_mark(self, input: &Path) -> io::Result<Option<Vec<u8>>> {
        // Generated Photos uploads require a clean private copy. Never clear a source mark.
        match self {
            Self::Local => metadata::quarantine::read_quarantine(&open_regular_nofollow(input)?),
            Self::Photos => Ok(None),
        }
    }

    pub(super) fn preserve(self, input: &Path, file: &tempfile::NamedTempFile) -> io::Result<()> {
        let staged = file.path();
        #[cfg(target_os = "macos")]
        {
            let mark = self.expected_mark(input)?;
            crate::fast_img::preserve_gif_transport_quarantine(
                staged,
                file.as_file(),
                mark.as_deref(),
            )?;
            metadata::preserve_private_original_transport_metadata(input, staged)?;
        }
        #[cfg(not(target_os = "macos"))]
        {
            metadata::preserve_filesystem_for_delivery(input, staged)?;
        }
        Ok(())
    }

    pub(super) fn check_metadata(self, input: &Path, output: &Path) -> io::Result<()> {
        metadata::verify_exact_metadata_copy(input, output)?;
        #[cfg(target_os = "macos")]
        if self.expected_mark(input)?
            != metadata::quarantine::read_quarantine(&open_regular_nofollow(output)?)?
        {
            return Err(io::Error::other("Video recovery quarantine changed"));
        }
        Ok(())
    }

    /// Publish a recovered GIF separately from compression and keep the original.
    ///
    /// # Errors
    /// Returns a path-free reason if source, companion, output or metadata cannot be verified.
    pub fn recover(
        self,
        source: &DiscoveredSource,
        root: &Path,
        relative: &Path,
    ) -> Result<(PathBuf, u64), &'static str> {
        let input = source.path();
        let relative = if relative.as_os_str().is_empty() {
            Path::new(input.file_name().ok_or(STORAGE)?)
        } else {
            relative
        };
        if !input.ends_with(relative)
            || relative
                .components()
                .any(|part| !matches!(part, Component::Normal(_)))
        {
            return Err(STORAGE);
        }
        let root = std::path::absolute(root).map_err(|_| STORAGE)?;
        let work = tempfile::tempdir().map_err(|_| STORAGE)?;
        let (staged, packet) = stage(input, &source.content_blake3(), source.bytes(), work.path())?;
        source.verify_discovery_metadata().map_err(|_| CHANGED)?;
        fs::create_dir_all(&root).map_err(|_| STORAGE)?;
        let parent = root.join(relative.parent().ok_or(STORAGE)?);
        let in_place = match parent.canonicalize() {
            Ok(dir) => Some(dir.as_path()) == source.resolved_path().parent(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => false,
            Err(_) => return Err(STORAGE),
        };
        let name = if in_place {
            relative.with_added_extension("repaired.gif")
        } else {
            relative.with_extension("gif")
        };
        validate_no_symlink_components(&root, &name).map_err(|_| STORAGE)?;
        let output = root.join(&name);
        let existing = output.try_exists().map_err(|_| STORAGE)?;
        check_sidecar(input, packet.as_ref())?;
        source.verify_unchanged().map_err(|_| CHANGED)?;
        // macOS fcopyfile can rewrite quarantine. Apply original metadata on the last stage.
        let mut failure = if existing { COLLISION } else { STORAGE };
        ScannedCopyRoot::open(&root)
            .map_err(|_| STORAGE)?
            .publish_with_metadata(&name, &staged, input, |file| {
                self.preserve(input, file)
                    .inspect_err(|_| failure = METADATA)
            })
            .map_err(|_| failure)?;
        validate_no_symlink_components(&root, &name).map_err(|_| STORAGE)?;
        let delivered = FinalInputObservation::capture(&output).map_err(|_| STORAGE)?;
        if delivered.blake3() != staged.blake3() {
            return Err(STORAGE);
        }
        self.check_metadata(input, &output).map_err(|_| METADATA)?;
        check_sidecar(input, packet.as_ref())?;
        source.verify_unchanged().map_err(|_| CHANGED)?;
        delivered.verify_unchanged().map_err(|_| STORAGE)?;
        Ok((output, delivered.metadata().len()))
    }

    /// Verify the exact repaired stream from current evidence, including on resume.
    ///
    /// # Errors
    /// Rejects unrecognized outputs, changed originals, and missing companion evidence.
    pub fn verify_video_repair(
        self,
        source: &FinalInputObservation,
        output: &FinalInputObservation,
    ) -> anyhow::Result<()> {
        use crate::format_detect::{FormatKind, detect_true_format};
        match detect_true_format(output.path())? {
            FormatKind::Gif => self.verify_recovered(source, output),
            FormatKind::Mp4 => crate::aac_recovery::verify_recovered(source, output, self),
            _ => anyhow::bail!("Unsupported recovered video format"),
        }
    }

    /// Independently verify that the current source and XMP reproduce this delivery.
    /// This proves the recovery result only, never what existed before corruption.
    ///
    /// # Errors
    /// Rejects changed bytes, companion ambiguity, metadata loss, or failed reconstruction.
    pub fn verify_recovered(
        self,
        source: &FinalInputObservation,
        output: &FinalInputObservation,
    ) -> anyhow::Result<()> {
        verify_reconstruction(source, output, || {
            self.check_metadata(source.path(), output.path())
        })
    }
}

// An incomplete GIF may be unreadable to the normal header parser. Only a
// byte-exact reconstruction can attest the controls of such a source. This
// content proof does not replace destination-specific custody checks.
pub(crate) fn verify_repair_content(source: &Path, output: &Path) -> anyhow::Result<()> {
    verify_reconstruction(
        &FinalInputObservation::capture(source)?,
        &FinalInputObservation::capture(output)?,
        || Ok(()),
    )
}

fn verify_reconstruction(
    source: &FinalInputObservation,
    output: &FinalInputObservation,
    check_metadata: impl FnOnce() -> io::Result<()>,
) -> anyhow::Result<()> {
    let _fresh = crate::common_utils::UncachedVerificationScope::new()?;
    let work = tempfile::tempdir()?;
    let (expected, packet) = stage(
        source.path(),
        source.blake3(),
        source.metadata().len(),
        work.path(),
    )
    .map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        expected.blake3() == output.blake3(),
        "GIF differs from its independently reconstructed delivery"
    );
    check_metadata()?;
    check_sidecar(source.path(), packet.as_ref()).map_err(anyhow::Error::msg)?;
    source.verify_unchanged()?;
    output.verify_unchanged()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Two 1x1 frames. Only the last raster lacks its LZW end code.
    const ORIGINAL: &[u8] = b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xff\xff\xff\
        ,\0\0\0\0\x01\0\x01\0\0\x02\x02\x44\x01\0\
        ,\0\0\0\0\x01\0\x01\0\0\x02\x01\x0c\0;";

    fn sample(path: &Path) -> io::Result<DiscoveredSource> {
        fs::write(path, ORIGINAL)?;
        DiscoveredSource::from_metadata(path, &fs::metadata(path)?)
    }

    #[test]
    fn truncated_gif_requires_the_exact_control_preserving_repair() -> anyhow::Result<()> {
        use crate::image::special_media::{require_replaceable, require_verified_replacement};
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("input.gif");
        let output = dir.path().join("output.gif");
        for raw in [ORIGINAL, &ORIGINAL[..ORIGINAL.len() - 1]] {
            let mut bytes = raw.to_vec();
            bytes.splice(19..19, *b"!\xf9\x04\x02\0\0\0\0");
            fs::write(&source, &bytes)?;
            assert!(require_replaceable(&source).is_err());
            let mut repaired =
                crate::media_meta_utils::repair_gif(&bytes).map_err(anyhow::Error::msg)?;
            fs::write(&output, &repaired)?;
            assert!(crate::media_meta_utils::scan_gif_headers(&output)?.waits_for_input);
            require_verified_replacement(&source, &output)?;
            repaired[22] &= !2;
            fs::write(&output, &repaired)?;
            assert!(require_verified_replacement(&source, &output).is_err());
            assert_eq!(fs::read(&source)?, bytes);
        }
        Ok(())
    }

    #[test]
    fn recovery_keeps_source_and_checks_existing_copy_even_if_larger() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("synthetic.mp4");
        let source = sample(&path)?;
        let copies = dir.path().join("copies");
        let target = copies.join("synthetic.gif");
        let expected = Ok((target.clone(), ORIGINAL.len() as u64 + 1));
        let publish = || Destination::Local.recover(&source, &copies, Path::new("synthetic.mp4"));
        assert_eq!(publish(), expected);
        assert_eq!(publish(), expected);
        assert!(crate::media_meta_utils::gif_has_displayed_motion(&target)?);
        let before = FinalInputObservation::capture(&path)?;
        Destination::Local.verify_recovered(&before, &FinalInputObservation::capture(&target)?)?;
        fs::write(&target, b"other")?;
        assert!(
            Destination::Local
                .verify_recovered(&before, &FinalInputObservation::capture(&target)?)
                .is_err()
        );
        assert_eq!(publish(), Err(COLLISION));
        assert_eq!(fs::read(&target)?, b"other");
        assert_eq!(fs::read(&path)?, ORIGINAL);
        fs::write(&path, b"changed")?;
        assert_eq!(publish(), Err(CHANGED));
        Ok(())
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn recovery_preserves_source_quarantine_and_rejects_drift() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("test.gif");
        fs::write(&path, ORIGINAL)?;
        let key = "com.apple.quarantine";
        let mark = b"0081;0;synthetic;";
        xattr::set(&path, key, mark)?;
        let source = DiscoveredSource::from_metadata(&path, &fs::metadata(&path)?)?;
        let (private, _) = Destination::Photos
            .recover(&source, &dir.path().join("private"), Path::new("test.gif"))
            .unwrap();
        assert_eq!(xattr::get(&private, key)?, None);
        let original = FinalInputObservation::capture(&path)?;
        let upload = FinalInputObservation::capture(&private)?;
        Destination::Photos.verify_recovered(&original, &upload)?;
        assert!(
            Destination::Local
                .verify_recovered(&original, &upload)
                .is_err()
        );
        let (target, _) = Destination::Local
            .recover(&source, &dir.path().join("out"), Path::new("test.gif"))
            .unwrap();
        assert_eq!(xattr::get(&target, key)?.as_deref(), Some(mark.as_slice()));
        xattr::set(&target, key, b"0082;0;changed;")?;
        assert!(
            Destination::Local
                .verify_recovered(
                    &FinalInputObservation::capture(&path)?,
                    &FinalInputObservation::capture(&target)?
                )
                .is_err()
        );
        assert_eq!(xattr::get(&path, key)?.as_deref(), Some(mark.as_slice()));
        Ok(())
    }

    #[test]
    fn recovery_keeps_subdirectories_and_avoids_in_place_aliases() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let relative = Path::new("nested/file.gif");
        fs::create_dir(dir.path().join("nested"))?;
        let input = dir.path().join(relative);
        let source = sample(&input)?;
        let copies = dir.path().join("out");
        assert_eq!(
            Destination::Local.recover(&source, &copies, Path::new("../file.gif")),
            Err(STORAGE)
        );
        #[cfg(unix)]
        {
            fs::create_dir(&copies)?;
            std::os::unix::fs::symlink(dir.path(), copies.join("nested"))?;
            assert_eq!(
                Destination::Local.recover(&source, &copies, relative),
                Err(STORAGE)
            );
            assert!(!dir.path().join("file.gif").try_exists()?);
            fs::remove_file(copies.join("nested"))?;
        }
        assert_eq!(
            Destination::Local
                .recover(&source, &copies, relative)
                .unwrap()
                .0,
            copies.join(relative)
        );
        assert_eq!(
            Destination::Local
                .recover(&source, dir.path(), relative)
                .unwrap()
                .0,
            input.with_added_extension("repaired.gif")
        );
        assert_eq!(fs::read(&input)?, ORIGINAL);
        Ok(())
    }

    #[test]
    fn recovery_refuses_unpreserved_companions_and_binds_xmp() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("source.gif");
        let source = sample(&input)?;
        let copies = dir.path().join("copies");
        let publish = || Destination::Local.recover(&source, &copies, Path::new("source.gif"));
        fs::write(input.with_extension("aae"), b"synthetic edits")?;
        assert_eq!(publish(), Err(COMPANION));
        fs::remove_file(input.with_extension("aae"))?;
        let xmp = input.with_extension("xmp");
        let xml = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="4"/></rdf:RDF></x:xmpmeta>"#;
        fs::write(&xmp, xml)?;
        fs::write(input.with_extension("png"), b"synthetic sibling")?;
        assert_eq!(publish(), Err(COMPANION));
        fs::remove_file(input.with_extension("png"))?;
        if !crate::ExiftoolBuilder::check_available() {
            return Ok(());
        }
        let (target, _) = publish().unwrap();
        let output = FinalInputObservation::capture(&target)?;
        let before = FinalInputObservation::capture(&input)?;
        Destination::Local.verify_recovered(&before, &output)?;
        fs::write(&xmp, xml.replace("Rating=\"4\"", "Rating=\"2\""))?;
        let mut conflicting = fs::read(&target)?;
        assert_eq!(conflicting.pop(), Some(b';'));
        let embedded = dir.path().join("embedded.gif");
        fs::write(&embedded, conflicting)?;
        fs::copy(&xmp, embedded.with_extension("xmp"))?;
        let observed = DiscoveredSource::from_metadata(&embedded, &fs::metadata(&embedded)?)?;
        assert_eq!(
            Destination::Local.recover(&observed, &copies, Path::new("embedded.gif")),
            Err(COMPANION)
        );
        assert!(embedded.is_file() && !copies.join("embedded.gif").exists());
        assert!(
            Destination::Local
                .verify_recovered(&before, &output)
                .is_err()
        );
        assert_eq!(fs::read(&input)?, ORIGINAL);
        Ok(())
    }
}
