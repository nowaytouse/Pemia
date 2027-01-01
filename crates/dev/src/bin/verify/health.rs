//! Read-only comparison. A filename is a lookup hint, never proof of past loss.
use super::health_photos::{self, Original};
use anyhow::{Result, ensure};
use foundation::{
    common_utils::UncachedVerificationScope,
    fast_img_store::{ArchiveReceipt, archive_receipts},
    format_detect::{self, FormatKind as Kind, detect_regular_file_format as detect},
    image::{
        jxl_utils::{self, JpegReconstructionEligibility as Reconstruction},
        live_photo::{self, LivePhotoIdentifierEvidence},
        orientation::{self, DiffTolerance, PixelDiffResult},
        special_media, vid_delivery,
    },
    metadata,
    pipeline::verification::FinalInputObservation as FileProof,
};
use serde::Serialize;
use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use walkdir::WalkDir;

const LIMIT: usize = 500;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
enum Status {
    Loss,
    Mismatch,
    Issue,
    Unavailable,
    Insufficient,
    Verified,
}
use Status::{Insufficient, Issue, Loss, Mismatch, Unavailable, Verified};

#[derive(Serialize)]
pub(super) struct Report {
    version: u8,
    total: usize,
    counts: BTreeMap<Status, usize>,
    omitted: usize,
    items: Vec<Item>,
}

#[derive(Serialize)]
struct Item {
    index: usize,
    kind: String,
    status: Status,
    reasons: Vec<&'static str>,
    label: Option<String>,
}

impl Item {
    fn note(&mut self, status: Status, reason: &'static str) {
        self.status = self.status.min(status);
        if !self.reasons.contains(&reason) {
            self.reasons.push(reason);
        }
    }
}

fn observe(path: &Path) -> std::io::Result<FileProof> {
    // Reject cloud placeholders and symlinked parents before opening the content.
    drop(health_photos::open_local(path)?);
    FileProof::capture(path)
}

fn library(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("photoslibrary"))
}

fn local_files(root: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in WalkDir::new(root)
        .follow_root_links(false)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|entry| !library(entry.path()))
    {
        let entry = entry?;
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.into_path();
        if path.file_name().is_some_and(|n| n == ".DS_Store")
            || path.extension().is_some_and(|ext| {
                ext.eq_ignore_ascii_case("xmp")
                    || ext.eq_ignore_ascii_case("aae")
                    || super::SKIP_EXTS.iter().any(|s| ext.eq_ignore_ascii_case(s))
            })
        {
            continue;
        }
        files.push(path);
    }
    Ok(files)
}

fn stem(path: &Path) -> Option<&str> {
    let stem = path.file_stem()?.to_str()?;
    Some(
        stem.strip_suffix(".repaired")
            .and_then(|s| Path::new(s).file_stem()?.to_str())
            .unwrap_or(stem),
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReferenceFamily {
    Picture,
    Movie,
}

// A conservative lookup hint for common still archives and movie containers.
// Leave ambiguous animation and unknown extensions eligible for review.
fn reference_family(path: &Path) -> Option<ReferenceFamily> {
    if [Kind::Jpeg, Kind::Heic, Kind::Heif, Kind::Jxl]
        .iter()
        .any(|kind| kind.extension_matches_path(path))
    {
        Some(ReferenceFamily::Picture)
    } else if [Kind::Mov, Kind::Mp4, Kind::Mkv, Kind::Webm]
        .iter()
        .any(|kind| kind.extension_matches_path(path))
    {
        Some(ReferenceFamily::Movie)
    } else {
        None
    }
}

#[derive(Default)]
struct References {
    by_stem: HashMap<String, Vec<PathBuf>>,
    root: PathBuf,
}

impl References {
    fn load(root: &Path) -> Result<Self> {
        let mut index = Self {
            root: root.to_owned(),
            ..Self::default()
        };
        for path in local_files(root)? {
            if let Some(key) = stem(&path) {
                index.by_stem.entry(key.to_owned()).or_default().push(path);
            }
        }
        Ok(index)
    }

    fn select(&self, name: &Path, parent: Option<&Path>) -> Result<Option<&Path>> {
        let Some(choices) = stem(name).and_then(|key| self.by_stem.get(key)) else {
            return Ok(None);
        };
        let same_directory = |p: &Path| {
            parent.is_some_and(|dir| {
                p.strip_prefix(&self.root).ok().and_then(Path::parent) == Some(dir)
            })
        };
        let restrict = choices.iter().any(|p| same_directory(p));
        let mut matches = choices.iter().filter(|p| !restrict || same_directory(p));
        let first = matches.next();
        let family = reference_family(name);
        if matches.next().is_none() {
            // A lone match may still be the other half of a camera pair.
            return Ok(first.map(PathBuf::as_path).filter(|path| {
                family
                    .zip(reference_family(path))
                    .is_none_or(|(a, b)| a == b)
            }));
        }

        // A camera can store an image and a companion movie under one stem.
        // Narrow only across known families, not between different originals
        // of the same family, and keep unknown extensions ambiguous.
        if let Some(family) = family {
            let mut compatible = choices
                .iter()
                .filter(|p| !restrict || same_directory(p))
                .filter(|p| reference_family(p).is_none_or(|kind| kind == family));
            let candidate = compatible.next();
            ensure!(
                compatible.next().is_none()
                    && candidate.is_some_and(|p| reference_family(p) == Some(family)),
                "Multiple possible originals"
            );
            return Ok(candidate.map(PathBuf::as_path));
        }
        anyhow::bail!("Multiple possible originals")
    }
}

fn observations(root: &Path, photos: bool) -> Result<Vec<Original>> {
    if photos {
        return health_photos::enumerate(root);
    }
    let files = local_files(root)?;
    let mut movies = HashMap::new();
    for path in &files {
        if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("mov"))
        {
            movies
                .entry(path.with_extension(""))
                .and_modify(|p| *p = None)
                .or_insert(Some(path.clone()));
        }
    }
    Ok(files
        .into_iter()
        .map(|path| {
            let paired = movies.get(&path.with_extension("")).filter(|_| {
                path.extension().is_some_and(|e| {
                    ["heic", "heif", "jpg", "jpeg"]
                        .iter()
                        .any(|x| e.eq_ignore_ascii_case(x))
                })
            });
            Original {
                filename: path.file_name().and_then(|n| n.to_str()).map(str::to_owned),
                live: paired.is_some(),
                paired: paired.cloned().flatten(),
                path: Some(path),
            }
        })
        .collect())
}

pub(super) fn inspect(target: &Path, reference: Option<&Path>, names: bool) -> Result<Report> {
    let _scratch = foundation::media_conversion_gate::ArchiveHealthScratch::new()?;
    let _fresh = UncachedVerificationScope::new()?;
    let root = target.canonicalize()?;
    ensure!(target.symlink_metadata()?.is_dir());
    let photos = library(&root);
    let refs = if let Some(dir) = reference {
        let path = dir.canonicalize()?;
        ensure!(
            dir.symlink_metadata()?.is_dir()
                && !library(&path)
                && !path.starts_with(&root)
                && !root.starts_with(&path)
        );
        References::load(&path)?
    } else {
        References::default()
    };
    let records = archive_receipts();
    let mut counts = BTreeMap::new();
    let mut details = BTreeMap::<Status, Vec<Item>>::new();
    let files = observations(&root, photos)?;
    let total = files.len();
    for (i, entry) in files.into_iter().enumerate() {
        let mut item = Item {
            index: i + 1,
            kind: "Media".into(),
            status: Verified,
            reasons: Vec::new(),
            label: entry
                .filename
                .as_ref()
                .filter(|_| names)
                .map(|s| s.chars().filter(|c| !c.is_control()).take(150).collect()),
        };
        let result = entry.path.as_deref().and_then(|p| observe(p).ok());
        if let Some(output) = result.as_ref() {
            let receipt = records
                .as_ref()
                .ok()
                .and_then(|all| all.get(output.blake3()));
            let parent = output
                .path()
                .strip_prefix(&root)
                .ok()
                .and_then(Path::parent)
                .filter(|_| !photos);
            let matched = entry
                .filename
                .as_deref()
                .map(Path::new)
                .map(|n| refs.select(n, parent))
                .transpose();
            let source = match matched {
                Ok(Some(Some(path))) => match observe(path) {
                    Ok(source) if independent(&source, output) => Some(source),
                    Ok(_) => {
                        item.note(Insufficient, "ambiguous_reference");
                        None
                    }
                    Err(_) => {
                        item.note(Unavailable, "inaccessible");
                        None
                    }
                },
                Err(_) => {
                    item.note(Insufficient, "ambiguous_reference");
                    None
                }
                _ => None,
            };
            if records.is_err() {
                item.note(Insufficient, "evidence_incomplete");
            }
            if source.is_none() && reference.is_some() {
                item.note(Insufficient, "no_reference");
            }
            check(&mut item, output, source.as_ref(), receipt, photos);
            if entry.live {
                let pair = entry.paired.as_deref().and_then(|p| observe(p).ok());
                let valid = pair.is_some_and(|movie| {
                    matches!(
                        live_photo::inspect_identifier_pair(
                            output.path(),
                            movie.path(),
                            Instant::now() + Duration::from_secs(8)
                        ),
                        LivePhotoIdentifierEvidence::Match
                    ) && movie.verify_unchanged().is_ok()
                });
                if valid {
                    item.note(Verified, "live_pair");
                } else {
                    item.note(Insufficient, "missing_pair");
                }
            }
            if output.verify_unchanged().is_err()
                || source.is_some_and(|s| s.verify_unchanged().is_err())
            {
                item.status = Unavailable;
                item.reasons = vec!["changed"];
            }
        } else {
            item.note(Unavailable, "inaccessible");
        }
        *counts.entry(item.status).or_default() += 1;
        let group = details.entry(item.status).or_default();
        if group.len() < LIMIT {
            group.push(item);
        }
    }
    let items: Vec<_> = details.into_values().flatten().take(LIMIT).collect();
    Ok(Report {
        version: 1,
        total,
        counts,
        omitted: total - items.len(),
        items,
    })
}

fn independent(source: &FileProof, output: &FileProof) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let (a, b) = (source.metadata(), output.metadata());
        (a.dev(), a.ino()) != (b.dev(), b.ino())
    }
    #[cfg(not(unix))]
    {
        source.path() != output.path()
    }
}

fn check(
    item: &mut Item,
    out: &FileProof,
    source: Option<&FileProof>,
    record: Option<&ArchiveReceipt>,
    photos: bool,
) {
    let path = out.path();
    let Ok(kind) = detect(path) else {
        item.note(Unavailable, "inaccessible");
        return;
    };
    if !kind.is_known_media() {
        item.note(Insufficient, "unsupported");
        return;
    }
    item.kind = format!("{kind:?}").to_ascii_uppercase();
    let same = source.is_some_and(|s| s.blake3() == out.blake3());
    if same {
        item.note(Verified, "byte_match");
    }
    if record.is_some_and(|r| r.rewritten) {
        item.note(Mismatch, "history_difference");
    }
    if let Some(digest) = record.and_then(|r| r.xmp.as_deref()) {
        if metadata::archive_xmp_matches(path, out.blake3(), digest).unwrap_or(false) {
            item.note(Verified, "xmp_exact");
        } else if kind == Kind::Jxl
            && matches!(
                foundation::image::static_payload::has_jxl_box(path, *b"xml "),
                Ok(false)
            )
        {
            item.note(Loss, "confirmed_loss");
            item.note(Loss, "missing_xmp");
        } else {
            item.note(Insufficient, "xmp_unproven");
        }
    }
    let packet = source.and_then(|s| {
        match metadata::standalone_delivery_xmp(s.path())
            .and_then(|p| p.as_deref().map(observe).transpose())
        {
            Ok(packet) => packet,
            Err(_) => {
                item.note(Insufficient, "xmp_unproven");
                None
            }
        }
    });
    let mut embedded = None;
    if let Some(ref packet) = packet {
        if metadata::has_exact_embedded_xmp(path, packet).unwrap_or(false) {
            embedded = Some(packet);
            item.note(Verified, "xmp_exact");
        } else if !photos
            && metadata::standalone_delivery_xmp(path)
                .ok()
                .flatten()
                .and_then(|p| observe(&p).ok())
                .is_some_and(|p| p.blake3() == packet.blake3() && p.verify_unchanged().is_ok())
        {
            item.note(Verified, "xmp_exact");
        } else {
            item.note(Insufficient, "xmp_unproven");
        }
    }
    let expected = record.and_then(|r| r.jpeg.as_deref());
    let original = source.filter(|_| !same);
    if kind == Kind::Jxl {
        check_jxl(item, path, original, expected);
    } else {
        if expected.is_some() {
            item.note(Insufficient, "evidence_incomplete");
        }
        let video = matches!(kind, Kind::Mov | Kind::Mp4 | Kind::Mkv | Kind::Webm);
        if video {
            match foundation::ffprobe::probe_video(path) {
                Ok(probe) if probe.is_hdr() || probe.hdr.is_dolby_vision() => {
                    item.note(Verified, "special_media")
                }
                Ok(_) => (),
                Err(_) => item.note(Insufficient, "evidence_incomplete"),
            }
        } else if kind == Kind::Gif {
            if !foundation::media_meta_utils::is_verified_gif(path).unwrap_or(false) {
                item.note(Issue, "decode_failed");
            }
        } else if let Some(tool) = format_detect::forensic_tool_for_format(kind)
            && foundation::common_utils::resolve_tool_path(tool.tool).is_some()
            && format_detect::validate_format_forensic(path, kind).is_err()
        {
            item.note(Issue, "decode_failed");
        }
        if let Some(src) = original {
            let input = src.path();
            if kind == Kind::Gif
                && foundation::gif_recovery::Destination::for_photos(photos)
                    .verify_recovered(src, out)
                    .is_ok()
                || kind == Kind::Mp4
                    && foundation::ffprobe::verify_aac_delivery(input, path, embedded).is_ok()
            {
                item.note(Verified, "repaired_match");
                item.note(Verified, "timeline_match");
            } else if kind == Kind::Gif
                && packet.as_ref().is_some_and(|xmp| {
                    foundation::XmpMerger::matches_gif_overlay(src, xmp, out).unwrap_or(false)
                })
            {
                item.note(Verified, "gif_overlay");
            } else if video {
                if kind == Kind::Mov && vid_delivery::reverify_mov(input, path).is_ok() {
                    item.note(Verified, "timeline_match");
                } else if vid_delivery::advanced::verify_lossless_samples(input, path).is_ok()
                    && special_media::verify_delivery(input, path, false).is_ok()
                {
                    item.note(Verified, "pixels_match");
                    item.note(Verified, "timeline_match");
                } else {
                    item.note(Insufficient, "lossy_review");
                    if special_media::verify_delivery(input, path, false).is_ok() {
                        item.note(Verified, "timeline_match");
                    } else {
                        item.note(Insufficient, "special_media");
                    }
                }
            } else {
                item.note(Mismatch, "byte_difference");
                if special_media::verify_delivery(input, path, false).is_err() {
                    item.note(Insufficient, "metadata_unproven");
                }
            }
        }
    }
    if source.is_none() && expected.is_none() {
        item.note(Insufficient, "no_reference");
    }
    if source.is_none() {
        match special_media::original_only(path) {
            Ok(Some(_)) => item.note(Insufficient, "special_media"),
            Err(_) => item.note(Insufficient, "evidence_incomplete"),
            Ok(None) => (),
        }
    }
    if packet.is_some_and(|p| p.verify_unchanged().is_err()) {
        item.status = Unavailable;
        item.reasons = vec!["changed"];
    }
}

fn check_jxl(item: &mut Item, path: &Path, source: Option<&FileProof>, expected: Option<&str>) {
    let (state, digest) = match jxl_utils::probe_jpeg_reconstruction_digest(path) {
        Ok(proof) => proof,
        Err(error) => {
            let reason = if error.starts_with(jxl_utils::JPEG_DECODER_DISAGREEMENT) {
                "jpeg_decoder_disagreement"
            } else {
                "evidence_incomplete"
            };
            item.note(Unavailable, reason);
            return;
        }
    };
    reconstruction(item, &state, digest.as_deref(), expected);
    let Some(src) = source else { return };
    let input = src.path();
    if detect(input).ok() == Some(Kind::Jpeg) {
        if digest.as_deref() == Some(src.blake3()) {
            item.note(Verified, "byte_match");
            if foundation::image::gain_map::verify_jpeg_gain_map(input, path).is_err()
                || !matches!(
                    orientation::verify_orientation_pixel_diff(
                        input,
                        path,
                        Kind::Jxl,
                        DiffTolerance::JxlReconstructionOrientation
                    ),
                    Ok(PixelDiffResult::Match)
                )
            {
                item.note(Insufficient, "special_media");
            }
        } else if digest.is_some() {
            item.note(Mismatch, "jpeg_difference");
        } else {
            item.note(Insufficient, "evidence_incomplete");
        }
    } else {
        if matches!(
            orientation::verify_orientation_pixel_diff(
                input,
                path,
                Kind::Jxl,
                DiffTolerance::Exact
            ),
            Ok(PixelDiffResult::Match)
        ) {
            item.note(Verified, "pixels_match");
        } else {
            item.note(Insufficient, "lossy_review");
        }
        if special_media::verify_delivery(input, path, false).is_err() {
            item.note(Insufficient, "special_media");
        }
    }
    if metadata::verify_output_embedded_metadata(
        input,
        path,
        metadata::MetadataOutputPolicy::PreserveSource,
    )
    .is_err()
    {
        item.note(Insufficient, "metadata_unproven");
    }
}

fn reconstruction(
    item: &mut Item,
    state: &Reconstruction,
    digest: Option<&str>,
    expected: Option<&str>,
) {
    match state {
        Reconstruction::Exact => item.note(Verified, "jpeg_restored"),
        Reconstruction::PixelOnly => item.note(Verified, "jxl_decoded"),
        Reconstruction::AdvertisedButRejected { .. } => item.note(Issue, "decode_failed"),
    }
    if let Some(expected) = expected {
        match digest {
            Some(actual) if actual == expected => item.note(Verified, "history_match"),
            Some(_) => item.note(Mismatch, "history_difference"),
            None if matches!(state, Reconstruction::PixelOnly) => {
                item.note(Loss, "confirmed_loss");
                item.note(Loss, "missing_jpeg");
            }
            None => item.note(Insufficient, "evidence_incomplete"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn fresh() -> Item {
        Item {
            index: 1,
            kind: "JXL".into(),
            status: Verified,
            reasons: vec![],
            label: None,
        }
    }

    #[test]
    fn archive_health_only_reports_loss_for_bound_missing_data() {
        for (state, digest, expected, result) in [
            (Reconstruction::PixelOnly, None, None, Insufficient),
            (Reconstruction::PixelOnly, None, Some("old"), Loss),
            (Reconstruction::Exact, Some("new"), Some("old"), Mismatch),
            (Reconstruction::Exact, Some("old"), Some("old"), Verified),
            (
                Reconstruction::AdvertisedButRejected {
                    diagnostic: "private".into(),
                },
                None,
                Some("old"),
                Issue,
            ),
        ] {
            let mut item = fresh();
            if expected.is_none() {
                item.note(Insufficient, "no_reference");
            }
            reconstruction(&mut item, &state, digest, expected);
            assert!(item.status == result);
            assert_eq!(item.reasons.contains(&"confirmed_loss"), result == Loss);
            assert!(!serde_json::to_string(&item).unwrap().contains("private"));
        }
    }

    #[test]
    fn archive_health_ambiguous_names_and_hardlinks_never_establish_provenance() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        for sub in ["a", "b"] {
            fs::create_dir(root.join(sub))?;
            fs::write(root.join(sub).join("untitled.mp4"), b"synthetic")?;
        }
        let refs = References::load(&root)?;
        let name = Path::new("untitled.mp4.repaired.mp4");
        assert!(refs.select(name, None).is_err());
        let original = root.join("a/untitled.mp4");
        assert_eq!(
            refs.select(name, Some(Path::new("a")))?,
            Some(original.as_path())
        );
        #[cfg(unix)]
        {
            let hard = root.join("alias.mp4");
            fs::hard_link(&original, &hard)?;
            assert!(!independent(&observe(&original)?, &observe(&hard)?));
        }
        Ok(())
    }

    #[test]
    fn archive_health_disambiguates_picture_and_movie_names() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        for sub in ["a", "b"] {
            fs::create_dir(root.join(sub))?;
            fs::write(root.join(sub).join("IMG_0001.JPG"), b"synthetic picture")?;
        }
        let picture = root.join("a/IMG_0001.JPG");
        let movie = root.join("a/IMG_0001.mov");
        fs::write(&movie, b"synthetic movie")?;
        fs::write(root.join("a/IMG_0001.xmp"), b"<xmp/>")?;
        let refs = References::load(&root)?;
        for (name, expected) in [
            ("IMG_0001.JPG", &picture),
            ("IMG_0001.jxl", &picture),
            ("IMG_0001.mov", &movie),
            ("IMG_0001.mp4", &movie),
            ("IMG_0001.mov.repaired.mp4", &movie),
        ] {
            assert_eq!(
                refs.select(Path::new(name), Some(Path::new("a")))?,
                Some(expected.as_path())
            );
        }
        assert!(refs.select(Path::new("IMG_0001.jxl"), None).is_err());
        assert_eq!(
            refs.select(Path::new("IMG_0001.JXL"), Some(Path::new("a")))?,
            Some(picture.as_path())
        );
        assert_eq!(refs.select(Path::new("img_0001.jxl"), None)?, None);
        assert_eq!(
            refs.select(Path::new("IMG_0001.jxl"), Some(Path::new("b")))?,
            Some(root.join("b/IMG_0001.JPG").as_path())
        );
        assert_eq!(fs::read(&picture)?, b"synthetic picture");
        assert_eq!(fs::read(&movie)?, b"synthetic movie");
        Ok(())
    }

    #[test]
    fn archive_health_one_known_cross_family_reference_is_not_evidence() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        for dir in ["a", "b"] {
            fs::create_dir(root.join(dir))?;
        }
        for name in [
            "a/u.mov",
            "b/u.jpg",
            "a/picture.jxl",
            "b/movie.mp4",
            "a/animation.png",
            "a/unknown.data",
        ] {
            fs::write(root.join(name), b"synthetic")?;
        }
        let refs = References::load(&root)?;
        let a = Path::new("a");
        // Do not fall through to another album when the local stem is occupied.
        for (name, parent) in [
            ("u.jpg", Some(a)),
            ("u.mov", Some(Path::new("b"))),
            ("picture.mov.repaired.mp4", None),
            ("movie.jxl", Some(a)),
        ] {
            assert_eq!(refs.select(Path::new(name), parent)?, None);
        }
        // Unknown and potentially animated formats still need content checks.
        for (name, original) in [
            ("animation.mov", "a/animation.png"),
            ("unknown.jpg", "a/unknown.data"),
            ("movie.gif", "b/movie.mp4"),
            ("picture.jpg", "a/picture.jxl"),
        ] {
            assert_eq!(
                refs.select(Path::new(name), None)?,
                Some(root.join(original).as_path())
            );
        }
        Ok(())
    }

    #[test]
    fn archive_health_never_guesses_between_same_family_or_unknown_references() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        for name in [
            "same.jpg",
            "same.heic",
            "same.mov",
            "unknown.jpg",
            "unknown.data",
            "animation.jpg",
            "animation.png",
            "opposite.mov",
            "opposite.mp4",
        ] {
            fs::write(root.join(name), b"synthetic")?;
        }
        let refs = References::load(&root)?;
        for name in [
            "same.jpg",
            "same.jxl",
            "unknown.jxl",
            "animation.jxl",
            "opposite.jxl",
        ] {
            assert!(refs.select(Path::new(name), None).is_err());
        }
        Ok(())
    }

    #[test]
    fn archive_health_without_reference_does_not_certify_a_decodable_gif() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().canonicalize()?;
        let path = root.join("private.gif");
        let data=b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xff\xff\xff,\0\0\0\0\x01\0\x01\0\0\x02\x02\x44\x01\0;";
        fs::write(&path, data)?;
        let file = observe(&path)?;
        let mut item = fresh();
        check(&mut item, &file, None, None, false);
        assert!(item.status == Insufficient);
        assert!(item.reasons.contains(&"no_reference"));
        let original = root.join("other.gif");
        fs::write(&original, data)?;
        let mut item = fresh();
        check(&mut item, &file, Some(&observe(&original)?), None, false);
        assert!(item.status == Verified);
        fs::write(original.with_extension("xmp"), b"<xmp/>")?;
        let mut item = fresh();
        check(&mut item, &file, Some(&observe(&original)?), None, false);
        assert!(item.status == Insufficient);
        assert!(item.reasons.contains(&"xmp_unproven"));
        assert_eq!(fs::read(&path)?, data);
        Ok(())
    }
}
