use crate::ExiftoolBuilder;
use crate::builder_base::ToolBuilder;
use crate::path_safety::safe_path_arg;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Duration;
use walkdir::WalkDir;

const EXCLUDED_EXTENSIONS: &[&str] = &[
    "xmp",
    "aae",
    "txt",
    "md",
    "json",
    "xml",
    "yaml",
    "c2pa",
    "yml",
    "toml",
    "ini",
    "cfg",
    "conf",
    "log",
    "rs",
    "py",
    "js",
    "ts",
    "html",
    "css",
    "sh",
    "bash",
    "zsh",
    "c",
    "cpp",
    "h",
    "hpp",
    "java",
    "zip",
    "tar",
    "gz",
    "bz2",
    "xz",
    "7z",
    "rar",
    "ds_store",
    "thumbs.db",
    "desktop.ini",
];

#[inline]
fn is_potential_media(ext: &str) -> bool {
    !EXCLUDED_EXTENSIONS.contains(&ext.to_lowercase().as_str())
}

#[derive(Debug, Clone)]
pub struct XmpFile {
    pub path: PathBuf,
    pub document_id: Option<String>,
    pub derived_from: Option<String>,
    pub source: Option<String>,
}

#[derive(Debug)]
pub struct MergeResult {
    pub xmp_path: PathBuf,
    pub media_path: Option<PathBuf>,
    pub success: bool,
    pub message: String,
    pub match_strategy: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub delete_xmp_after_merge: bool,
    pub overwrite_mode: OverwriteMode,
    pub preserve_timestamps: bool,
    pub log_level: LogLevel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverwriteMode {
    Original, // Corresponds to overwrite_original: true
    Never,    // Corresponds to overwrite_original: false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Quiet,   // Corresponds to verbose: false
    Verbose, // Corresponds to verbose: true
}

impl Default for Config {
    fn default() -> Self {
        Self {
            delete_xmp_after_merge: false,
            overwrite_mode: OverwriteMode::Original,
            preserve_timestamps: true,
            log_level: LogLevel::Quiet,
        }
    }
}

pub struct XmpMerger {
    config: Config,
}

fn is_jxl_container(path: &Path) -> Result<bool> {
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("failed to open JXL container candidate {}", path.display()))?;
    let mut magic = [0_u8; 12];
    match file.read_exact(&mut magic) {
        Ok(()) => Ok(magic == *crate::constants::JXL_CONTAINER_MAGIC),
        Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
        Err(error) => Err(error)
            .with_context(|| format!("failed to read JXL container signature {}", path.display())),
    }
}

// Shared by dry-run and execution so an available pairing is not
// mistaken for an available writer (notably for GIF and PSD).
enum XmpWriter {
    JxlOverlay,
    Native(crate::format_detect::FormatKind),
    Generic,
}

/// Formats whose archival structure cannot be proved intact after a generic
/// metadata writer rewrites the container.
///
/// JXL has its dedicated append-only overlay path. JPEG and the other formats
/// use a staged native writer only when payload and archival-feature proofs can
/// establish that auxiliary images, HDR relationships, provenance data,
/// unknown properties/chunks, and codec bytes survived unchanged.
#[must_use]
pub(crate) const fn xmp_rewrite_requires_immutable_container(
    format: crate::image::format_detect::FormatKind,
) -> bool {
    use crate::image::format_detect::FormatKind;
    matches!(
        format,
        FormatKind::Jpeg
            | FormatKind::Jxl
            | FormatKind::Avif
            | FormatKind::Heic
            | FormatKind::Heif
            | FormatKind::WebP
            | FormatKind::Jp2
            | FormatKind::Psd
            | FormatKind::Gif
            | FormatKind::Unknown
    )
}

// Only a definite pre-write refusal can end this file without stopping the batch.
fn rejected_xmp_rewrite(reason: impl Into<String>) -> anyhow::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        crate::UnifiedError::analysis_error(reason),
    )
    .into()
}

// A file can carry linked Apple Reference Image data without being a DNG.
// Only the native API identifies this relationship. A positive result is
// sufficient to refuse transformation, never to certify authenticity.
#[cfg(pemia_reference_image)]
pub(crate) fn reference_image_reason(path: &Path) -> Result<Option<&'static str>> {
    use std::os::unix::ffi::OsStrExt;
    unsafe extern "C" {
        fn pemia_reference_image_present(filename: *const std::ffi::c_char) -> i32;
    }
    let before = source_file_identity(path)?;
    let source = std::path::absolute(path)?;
    let filename = std::ffi::CString::new(source.as_os_str().as_bytes())?;
    // SAFETY: the NUL-terminated file name lives for the entire synchronous
    // call. The Swift bridge creates a file URL and never stores the pointer.
    let present = unsafe { pemia_reference_image_present(filename.as_ptr()) };
    ensure!(
        before == source_file_identity(path)?,
        "Image changed during reference inspection"
    );
    match present {
        1 => Ok(Some(
            "Apple Reference Image data requires the original file and linked resources. Original retained",
        )),
        // Older macOS lacks the API. As with a pre-27 SDK, the ordinary
        // container and companion checks still run without a native verdict.
        0 | 2 => Ok(None),
        _ => bail!("Apple Reference Image inspection unavailable. Original retained"),
    }
}

#[cfg(not(pemia_reference_image))]
pub(crate) fn reference_image_reason(_path: &Path) -> Result<Option<&'static str>> {
    // Other platforms cannot infer presence or absence. Keep all existing
    // container, RAW, provenance and companion checks on those builds.
    Ok(None)
}

fn jpeg_has_protected_metadata(path: &Path, rewriting_xmp: bool) -> Result<bool> {
    use std::io::BufRead;

    let source = crate::io_utils::open_regular_nofollow(path)?;
    let total_len = source.metadata()?.len();
    let mut file = std::io::BufReader::new(source.take(total_len));
    let mut xmp = crate::image_jpeg_analysis::JpegXmp::default();
    let mut has_mpf = false;
    let mut has_packet = false;
    let mut in_scan = false;
    let mut soi = [0_u8; 2];
    file.read_exact(&mut soi)?;
    if soi != [0xFF, 0xD8] {
        bail!("invalid JPEG signature while probing protected APP11 structure");
    }

    loop {
        let mut byte = [0_u8; 1];
        if in_scan {
            // Scan bytes are opaque except for escaping and restart markers.
            ensure!(file.skip_until(0xFF)? != 0, "Truncated JPEG scan");
        } else {
            file.read_exact(&mut byte)?;
            ensure!(byte[0] == 0xFF, "Invalid JPEG marker before metadata");
        }
        let marker = loop {
            file.read_exact(&mut byte)?;
            if byte[0] != 0xFF {
                break byte[0];
            }
        };
        if in_scan && matches!(marker, 0x00 | 0x01 | 0xD0..=0xD7) {
            continue;
        }
        if marker == 0xD9 {
            let extended = xmp.extended_packet()?;
            // The native JPEG writer requires primary XMP gain-map parameters
            // to prove an MPF rewrite. ISO 21496-1 APP2 alone cannot supply
            // that proof. Keep the normal byte-preserving archive route.
            if rewriting_xmp && has_mpf && !has_packet && extended.is_none() {
                return Err(rejected_xmp_rewrite(
                    "MPF JPEG lacks primary XMP gain-map parameters for a verified rewrite. Media and sidecar retained",
                ));
            }
            return Ok(extended.is_some_and(crate::metadata::xmp_references_manifest));
        }
        in_scan = matches!(marker, 0xDA | 0xDC);
        if marker == 0x00 || marker == 0xD8 {
            bail!("invalid JPEG marker while probing protected APP11 structure");
        }
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }

        let mut length = [0_u8; 2];
        file.read_exact(&mut length)?;
        let segment_len = u64::from(u16::from_be_bytes(length));
        if segment_len < 2 {
            bail!("invalid JPEG segment length while probing protected provenance");
        }
        let payload_len = segment_len - 2;
        if marker == 0xEB {
            return Ok(true);
        }
        if matches!(marker, 0xE1 | 0xE2) {
            // JPEG segments have a 16-bit size. Inspect only declared XMP,
            // never marker-like strings inside compressed image data.
            let mut payload = vec![0; usize::try_from(payload_len)?];
            file.read_exact(&mut payload)?;
            if marker == 0xE2
                && crate::image_jpeg_analysis::strip_mpf_identifier(&payload).is_some()
            {
                has_mpf = true;
            }
            if let Some(packet) = xmp.standard_packet(&payload) {
                has_packet = true;
                if crate::metadata::xmp_references_manifest(packet) {
                    return Ok(true);
                }
            }
        } else {
            let copied = std::io::copy(&mut file.by_ref().take(payload_len), &mut std::io::sink())?;
            ensure!(copied == payload_len, "Truncated JPEG segment");
        }
    }
}

fn png_has_c2pa_chunk(path: &Path) -> Result<bool> {
    Ok(crate::image::png_validation::has_matching_chunk(
        path,
        |kind| kind == b"caBX",
    )?)
}

pub(crate) const C2PA_BMFF_UUID: [u8; 16] = [
    0xD8, 0xFE, 0xC3, 0xD6, 0x1B, 0x0E, 0x48, 0x3C, 0x92, 0x97, 0x58, 0x28, 0x87, 0x7E, 0xC4, 0x81,
];

pub(crate) fn isobmff_has_top_level_marker(
    path: &Path,
    mut matches_marker: impl FnMut([u8; 4], Option<[u8; 16]>, bool, std::ops::Range<u64>) -> bool,
) -> Result<bool> {
    let mut file = crate::io_utils::open_regular_nofollow(path)?;
    let total_len = file.metadata()?.len();
    let mut pos = 0_u64;
    while pos < total_len {
        let remaining = total_len - pos;
        if remaining < 8 {
            bail!("truncated ISO BMFF box header while probing protected provenance");
        }
        file.seek(SeekFrom::Start(pos))?;
        let mut header = [0_u8; 8];
        file.read_exact(&mut header)?;
        let size32 = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        let box_type = [header[4], header[5], header[6], header[7]];
        let mut header_len = 8_u64;
        let box_len = match size32 {
            0 => remaining,
            1 => {
                let mut extended = [0_u8; 8];
                file.read_exact(&mut extended)?;
                header_len = 16;
                u64::from_be_bytes(extended)
            }
            size => u64::from(size),
        };
        let user_type = if box_type == *b"uuid" {
            header_len = header_len.checked_add(16).ok_or_else(|| {
                anyhow::anyhow!("ISO BMFF UUID header overflow while probing provenance")
            })?;
            let mut uuid = [0_u8; 16];
            file.read_exact(&mut uuid)?;
            Some(uuid)
        } else {
            None
        };
        if box_len < header_len {
            bail!("invalid ISO BMFF box size while probing protected provenance");
        }
        let next = pos
            .checked_add(box_len)
            .filter(|next| *next <= total_len)
            .ok_or_else(|| {
                anyhow::anyhow!("truncated ISO BMFF box while probing protected provenance")
            })?;
        if matches_marker(box_type, user_type, size32 == 0, pos + header_len..next) {
            return Ok(true);
        }
        pos = next;
    }
    Ok(false)
}

/// Append only after a closed movie. A size-zero box extends to EOF, and
/// existing UUID boxes may already carry XMP or signed provenance.
pub(crate) fn check_mov_xmp_append(path: &Path) -> Result<()> {
    if isobmff_has_top_level_marker(path, |kind, _, open, _| {
        open || matches!(
            &kind,
            b"uuid" | b"jumb" | b"XMP_" | b"moof" | b"mfra" | b"sidx" | b"styp"
        )
    })? {
        return Err(rejected_xmp_rewrite(
            "MOV has an open-ended, fragmented or protected container; original and XMP retained",
        ));
    }
    Ok(())
}

fn jxl_has_jumb(path: &Path) -> Result<bool> {
    // A plain JUMBF marker is enough to refuse even a metadata-only
    // fragment. Only ask the codestream walker about compressed boxes.
    let mut compressed = false;
    let plain = isobmff_has_top_level_marker(path, |kind, _, _, _| {
        compressed |= kind == *b"brob";
        kind == *b"jumb"
    })?;
    Ok(plain || (compressed && crate::image::static_payload::has_jxl_box(path, *b"jumb")?))
}

pub(crate) fn protected_container_reason(
    path: &Path,
    format: crate::image::format_detect::FormatKind,
) -> Result<Option<&'static str>> {
    container_protection(path, format, false)
}

fn container_protection(
    path: &Path,
    format: crate::image::format_detect::FormatKind,
    rewriting_xmp: bool,
) -> Result<Option<&'static str>> {
    use crate::image::format_detect::FormatKind;
    if matches!(
        format,
        FormatKind::Jpeg | FormatKind::Heic | FormatKind::Heif | FormatKind::Tiff
    ) && let Some(reason) = reference_image_reason(path)?
    {
        return Ok(Some(reason));
    }
    match format {
        FormatKind::Jpeg if jpeg_has_protected_metadata(path, rewriting_xmp)? => Ok(Some(
            "JPEG APP11 (JPEG XT/JUMBF-capable) segment or XMP provenance reference",
        )),
        FormatKind::Png if png_has_c2pa_chunk(path)? => Ok(Some("PNG caBX provenance chunk")),
        FormatKind::Jxl if is_jxl_container(path)? && jxl_has_jumb(path)? => {
            Ok(Some("JPEG XL JUMBF provenance-capable box"))
        }
        FormatKind::Avif | FormatKind::Heic | FormatKind::Heif
            if isobmff_has_top_level_marker(path, |_, id, _, _| id == Some(C2PA_BMFF_UUID))? =>
        {
            Ok(Some("C2PA ISO BMFF provenance UUID box"))
        }
        FormatKind::WebP => {
            let mut data = Vec::new();
            crate::io_utils::open_regular_nofollow(path)?.read_to_end(&mut data)?;
            Ok(
                (crate::image_formats::webp::contains_top_level_chunk(&data, *b"C2PA")?
                    || crate::image_formats::webp::has_xmp_provenance(&data)?)
                .then_some("WebP C2PA chunk or XMP provenance"),
            )
        }
        FormatKind::Tiff if crate::image_formats::tiff_family::is_dng_container(path)? => {
            Ok(Some("DNG camera original"))
        }
        FormatKind::Tiff if crate::image_formats::tiff_family::contains_ifd_tag(path, 0xCD41)? => {
            Ok(Some("TIFF C2PA provenance tag"))
        }
        FormatKind::Gif
            if crate::image_formats::gif::has_c2pa_application_extension(&std::fs::read(
                path,
            )?)? =>
        {
            Ok(Some("GIF C2PA provenance extension"))
        }
        _ => Ok(None),
    }
}

fn reconstruct_jpeg_to_temp(jxl: &Path) -> Result<tempfile::NamedTempFile> {
    let temp = crate::media_conversion_gate::delivery_named_tempfile_in_scratch_or_err(
        "xmp_jbrd_baseline",
        None,
        Some(".jpg"),
    )?;
    crate::image::jxl_utils::run_exact_jpeg_reconstruction(
        jxl,
        temp.path(),
        "XMP JBRD baseline reconstruction",
    )
    .map_err(anyhow::Error::msg)?;
    Ok(temp)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SourceFileIdentity {
    len: u64,
    modified: std::time::SystemTime,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
}

fn source_file_identity(path: &Path) -> Result<SourceFileIdentity> {
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::symlink_metadata(path)
        .with_context(|| format!("failed to inspect XMP merge target {}", path.display()))?;
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        bail!(
            "XMP merge target must be a regular non-symlink file: {}",
            path.display()
        );
    }
    Ok(SourceFileIdentity {
        len: metadata.len(),
        modified: metadata
            .modified()
            .with_context(|| format!("failed to read XMP merge target mtime {}", path.display()))?,
        #[cfg(unix)]
        device: metadata.dev(),
        #[cfg(unix)]
        inode: metadata.ino(),
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SidecarDeleteProof {
    identity: SourceFileIdentity,
    blake3: String,
}

fn sidecar_delete_proof(path: &Path) -> Result<SidecarDeleteProof> {
    Ok(SidecarDeleteProof {
        identity: source_file_identity(path)?,
        blake3: crate::common_utils::calculate_blake3_hash(path)
            .with_context(|| format!("failed to hash XMP sidecar {}", path.display()))?,
    })
}

fn delete_unchanged_sidecar(path: &Path, expected: &SidecarDeleteProof) -> Result<()> {
    let current = sidecar_delete_proof(path).with_context(|| {
        format!(
            "XMP merge succeeded but the sidecar cannot be revalidated for deletion; retained {}",
            path.display()
        )
    })?;
    if &current != expected {
        bail!(
            "XMP merge succeeded but the sidecar changed concurrently; retained {}",
            path.display()
        );
    }
    crate::io_utils::safe_remove_file(path).with_context(|| {
        format!(
            "XMP merge succeeded but the verified sidecar could not be deleted: {}",
            path.display()
        )
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ModernContainerProof {
    format: crate::image::format_detect::FormatKind,
    image_data_hash: String,
    payload_size: Option<u64>,
    width: Option<String>,
    height: Option<String>,
    frame_count: Option<String>,
    stable_metadata_hash: String,
    codec_feature_hash: Option<String>,
    has_xmp: bool,
}

fn proof_tag<'a>(record: &'a Map<String, Value>, suffix: &str) -> Option<&'a Value> {
    let suffix = suffix.to_ascii_lowercase();
    record.iter().find_map(|(key, value)| {
        let normalized = key.to_ascii_lowercase();
        (normalized == suffix || normalized.ends_with(&format!(":{suffix}"))).then_some(value)
    })
}

fn proof_value_text(value: &Value) -> Option<String> {
    let text = match value {
        Value::Null => return None,
        Value::String(text) => text.clone(),
        _ => canonical_proof_value(value),
    };
    let text = text.trim().to_string();
    (!text.is_empty()).then_some(text)
}

fn proof_has_xmp(record: &Map<String, Value>) -> bool {
    if let Some(value) = proof_tag(record, "hasxmp")
        && proof_value_text(value).is_some_and(|text| {
            text == "1" || text.eq_ignore_ascii_case("true") || text.eq_ignore_ascii_case("yes")
        })
    {
        return true;
    }
    record.iter().any(|(key, value)| {
        let normalized = key.to_ascii_lowercase();
        (normalized == "xmp"
            || normalized.starts_with("xmp:")
            || normalized.starts_with("xmp-")
            || normalized.contains(":xmp:")
            || normalized.contains(":xmp-"))
            && proof_value_text(value).is_some()
    })
}

fn modern_proof_key_ignored(key: &str) -> bool {
    let normalized = key.to_ascii_lowercase();
    normalized == "sourcefile"
        || normalized.starts_with("system:")
        || normalized.starts_with("macos:")
        || normalized.starts_with("exiftool:")
        || normalized.starts_with("composite:")
        || normalized.ends_with(":sourcefile")
        || normalized.ends_with(":filename")
        || normalized.ends_with(":filepath")
        || normalized.ends_with(":directory")
        || normalized.ends_with(":filesize")
        || normalized.contains("filemodifydate")
        || normalized.contains("fileaccessdate")
        || normalized.contains("filecreatedate")
        || normalized.contains("fileinodechangedate")
        || normalized.contains("processingtime")
        || normalized.contains("mediadataoffset")
        || normalized.contains("mediadatasize")
        || normalized.ends_with(":mediadata")
        // The explicit metadata audit compares thumbnail bytes, not their relocated file offset.
        || normalized == "ifd1:thumbnailoffset"
        || normalized == "imagedatahash"
        || normalized.ends_with(":imagedatahash")
        || normalized == "hasxmp"
        || normalized.ends_with(":hasxmp")
        || normalized == "xmp"
        || normalized.starts_with("xmp:")
        || normalized.starts_with("xmp-")
        || normalized.contains(":xmp:")
        || normalized.contains(":xmp-")
        || normalized.contains("xmlpacket")
}

fn canonical_proof_value(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(value) => value.to_string(),
        Value::Number(value) => value.to_string(),
        Value::String(value) => {
            serde_json::to_string(value).unwrap_or_else(|_| format!("{value:?}"))
        }
        Value::Array(values) => format!(
            "[{}]",
            values
                .iter()
                .map(canonical_proof_value)
                .collect::<Vec<_>>()
                .join(",")
        ),
        Value::Object(values) => {
            let mut keys = values.keys().collect::<Vec<_>>();
            keys.sort_unstable();
            format!(
                "{{{}}}",
                keys.into_iter()
                    .map(|key| {
                        let encoded_key =
                            serde_json::to_string(key).unwrap_or_else(|_| format!("{key:?}"));
                        format!("{encoded_key}:{}", canonical_proof_value(&values[key]))
                    })
                    .collect::<Vec<_>>()
                    .join(",")
            )
        }
    }
}

fn canonical_modern_proof_value(key: &str, value: &Value) -> Option<String> {
    let normalized = key.to_ascii_lowercase();
    if normalized == "file:filetype"
        && let Some(text) = proof_value_text(value)
    {
        if let Some(suffix) = text.strip_prefix("Extended WEBP") {
            return Some(format!("WEBP{suffix}"));
        }
        if text.starts_with("WEBP") {
            return Some(text);
        }
    }
    if normalized == "riff:webp_flags"
        && let Some(text) = proof_value_text(value)
    {
        let mut flags = text
            .split(',')
            .map(str::trim)
            .filter(|flag| !flag.eq_ignore_ascii_case("XMP") && !flag.is_empty())
            .collect::<Vec<_>>();
        flags.sort_unstable();
        return (!flags.is_empty()).then(|| flags.join(","));
    }
    Some(canonical_proof_value(value))
}

fn heif_archival_feature_hash_from_bytes(data: &[u8]) -> Result<String> {
    const CODEC_BOXES: [[u8; 4]; 3] = [*b"hvcC", *b"av1C", *b"vvcC"];
    const FEATURE_BOXES: [[u8; 4]; 15] = [
        *b"hvcC", *b"av1C", *b"vvcC", *b"colr", *b"pixi", *b"auxC", *b"dvcC", *b"dvvC", *b"mdcv",
        *b"clli", *b"clap", *b"pasp", *b"irot", *b"imir", *b"jumb",
    ];

    let mut hasher = blake3::Hasher::new();
    let mut has_codec = false;
    for box_type in FEATURE_BOXES {
        let payloads = crate::common_utils::find_all_box_data_recursive(data, box_type);
        has_codec |= CODEC_BOXES.contains(&box_type) && !payloads.is_empty();
        hasher.update(&box_type);
        hasher.update(
            &u64::try_from(payloads.len())
                .context("HEIF feature-box count does not fit u64")?
                .to_be_bytes(),
        );
        for payload in payloads {
            hasher.update(
                &u64::try_from(payload.len())
                    .context("HEIF feature-box length does not fit u64")?
                    .to_be_bytes(),
            );
            hasher.update(payload);
        }
    }
    anyhow::ensure!(
        has_codec,
        "HEIF archival proof found no supported codec configuration box"
    );
    Ok(hasher.finalize().to_hex().to_string())
}

fn heif_archival_feature_hash(path: &Path) -> Result<String> {
    let data = std::fs::read(path)
        .with_context(|| format!("failed to read HEIF archival proof {}", path.display()))?;
    heif_archival_feature_hash_from_bytes(&data)
}

fn jpeg_archival_feature_hash_from_bytes(data: &[u8]) -> Result<Option<String>> {
    let is_ultrahdr = crate::image_jpeg_analysis::is_ultra_hdr_jpeg(data);
    let has_mpf = crate::image_jpeg_analysis::find_mpf_segment(data).is_ok();
    if !is_ultrahdr {
        anyhow::ensure!(
            !has_mpf,
            "JPEG contains an MPF-linked secondary image that is not a proven UltraHDR gain map"
        );
        return Ok(None);
    }

    let payload = crate::image_jpeg_analysis::extract_ultrahdr_jpeg_payload(data)
        .map_err(anyhow::Error::msg)?;
    let params = crate::hdr::parse_gainmap_params_from_jpeg_xmp(data)?
        .ok_or_else(|| anyhow::anyhow!("UltraHDR JPEG has no readable gain-map parameters"))?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(&payload.base_image.width().to_be_bytes());
    hasher.update(&payload.base_image.height().to_be_bytes());
    hasher.update(&payload.gainmap_image.width().to_be_bytes());
    hasher.update(&payload.gainmap_image.height().to_be_bytes());
    hasher.update(&payload.gainmap_jpeg);
    for value in [
        params.gain_map_max,
        params.gain_map_min,
        params.gamma,
        params.offset_sdr,
        params.offset_hdr,
    ] {
        hasher.update(&value.to_bits().to_be_bytes());
    }
    hasher.update(&[
        u8::from(params.use_base_color_space),
        u8::from(params.base_rendition_is_hdr),
    ]);
    Ok(Some(hasher.finalize().to_hex().to_string()))
}

fn jpeg_archival_feature_hash(path: &Path) -> Result<Option<String>> {
    let data = std::fs::read(path)
        .with_context(|| format!("failed to read JPEG archival proof {}", path.display()))?;
    jpeg_archival_feature_hash_from_bytes(&data)
}

const JP2_XMP_UUID: [u8; 16] = [
    0xbe, 0x7a, 0xcf, 0xcb, 0x97, 0xa9, 0x42, 0xe8, 0x9c, 0x71, 0x99, 0x94, 0x91, 0xe3, 0xaf, 0xac,
];

fn jp2_archival_feature_hash_from_bytes(data: &[u8]) -> Result<String> {
    let mut hasher = blake3::Hasher::new();
    let mut pos = 0_usize;
    let mut saw_signature = false;
    let mut saw_codestream = false;
    while pos < data.len() {
        anyhow::ensure!(data.len() - pos >= 8, "truncated JP2 box header");
        let size32 = u32::from_be_bytes(data[pos..pos + 4].try_into()?);
        let box_type: [u8; 4] = data[pos + 4..pos + 8].try_into()?;
        let (header_size, box_size) = match size32 {
            0 => (8_usize, data.len() - pos),
            1 => {
                anyhow::ensure!(data.len() - pos >= 16, "truncated JP2 extended box header");
                let size = usize::try_from(u64::from_be_bytes(data[pos + 8..pos + 16].try_into()?))
                    .context("JP2 extended box size does not fit usize")?;
                (16, size)
            }
            size => (
                8,
                usize::try_from(size).context("JP2 box size does not fit usize")?,
            ),
        };
        anyhow::ensure!(box_size >= header_size, "invalid JP2 box size");
        let next = pos
            .checked_add(box_size)
            .context("JP2 box boundary overflow")?;
        anyhow::ensure!(next <= data.len(), "JP2 box exceeds file boundary");
        let payload = &data[pos + header_size..next];
        let is_xmp = box_type == *b"uuid" && payload.starts_with(&JP2_XMP_UUID);
        if !is_xmp {
            hasher.update(&data[pos..next]);
        }
        saw_signature |= box_type == *b"jP  ";
        saw_codestream |= box_type == *b"jp2c";
        pos = next;
    }
    anyhow::ensure!(saw_signature, "JP2 archival proof found no signature box");
    anyhow::ensure!(saw_codestream, "JP2 archival proof found no codestream box");
    Ok(hasher.finalize().to_hex().to_string())
}

fn jp2_archival_feature_hash(path: &Path) -> Result<String> {
    let data = std::fs::read(path)
        .with_context(|| format!("failed to read JP2 archival proof {}", path.display()))?;
    jp2_archival_feature_hash_from_bytes(&data)
}

impl XmpMerger {
    #[must_use]
    pub const fn new(config: Config) -> Self {
        Self { config }
    }

    /// Check if exiftool is available on the system.
    ///
    /// # Errors
    /// Returns an error if exiftool is not found.
    pub fn check_exiftool() -> Result<()> {
        if !ExiftoolBuilder::check_available() {
            bail!("ExifTool not found. Install with: brew install exiftool");
        }
        Ok(())
    }

    /// Find all XMP files in a directory.
    ///
    /// # Errors
    /// Returns an error if directory traversal fails.
    pub fn find_xmp_files(&self, dir: &Path) -> Result<Vec<PathBuf>> {
        let mut xmp_files = Vec::new();

        for entry in WalkDir::new(dir).follow_links(false) {
            let entry = match entry {
                Ok(entry) => entry,
                Err(err) => {
                    crate::media_conversion_gate::delivery_metadata_batch_audit(
                        "delivery_metadata_xmp",
                        crate::infra::static_logs::messages::MSG_XMP_UNREADABLE
                            .replace("{}", &err.to_string()),
                    );
                    continue;
                }
            };

            let path = entry.path();
            if entry.file_type().is_file()
                && path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("xmp"))
            {
                xmp_files.push(path.to_path_buf());
            }
        }

        Ok(xmp_files)
    }

    /// Resolve in both directions. Never treat a path in an XMP packet as authorization.
    ///
    /// # Errors
    /// Incomplete directory reads, aliases and ambiguous matches retain both originals.
    pub fn find_media_file(&self, xmp_path: &Path) -> Result<(Option<PathBuf>, String)> {
        use crate::metadata::{find_xmp_sidecar, xmp_candidate_key, xmp_source_names};
        let key = xmp_candidate_key(xmp_path).context("invalid XMP name")?;
        let mut selected = None;
        for entry in std::fs::read_dir(crate::media_conversion_gate::path_parent_or_dot(xmp_path))?
        {
            let entry = entry?;
            let path = entry.path();
            if path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| !is_potential_media(ext))
            {
                continue;
            }
            let Ok((stem, full)) = xmp_source_names(&path) else {
                continue;
            };
            if key != stem && key != full {
                continue;
            }
            let kind = entry.file_type()?;
            if kind.is_dir() {
                continue;
            }
            ensure!(
                kind.is_file() && selected.is_none(),
                "ambiguous or unsafe XMP media candidate"
            );
            selected = Some((
                path,
                if key == full {
                    "direct_match"
                } else {
                    "same_name"
                },
            ));
        }
        let Some((media, strategy)) = selected else {
            return Ok((None, "no_match".into()));
        };
        ensure!(
            find_xmp_sidecar(&media)?
                .as_deref()
                .and_then(Path::file_name)
                == xmp_path.file_name(),
            "XMP selection changed"
        );
        Ok((Some(media), strategy.into()))
    }

    /// Capture the semantic state of a modern container before or after a
    /// metadata-only write. The proof deliberately excludes only fields that
    /// `ExifTool` is expected to change when a box/chunk is inserted (file paths,
    /// timestamps, offsets and XMP itself); codec payload, dimensions, frame
    /// count and all other reported container properties remain covered.
    fn capture_modern_container_proof(
        path: &Path,
        format: crate::image::format_detect::FormatKind,
    ) -> Result<ModernContainerProof> {
        let mut builder = crate::ExiftoolBuilder::new();
        builder
            .arg("-j")
            .arg("-G1")
            .arg("-a")
            .arg("-s")
            .arg("-u")
            .arg("-U")
            .arg("-api")
            .arg("RequestAll=3")
            .arg("-api")
            .arg("ImageHashType=SHA256")
            .arg("-all")
            .arg("-ImageDataHash")
            .arg("-ImageWidth")
            .arg("-ImageHeight")
            .arg("-FrameCount")
            .arg("-HasXMP")
            .arg(safe_path_arg(path).as_ref());
        let mut command = builder.build();
        let output = crate::convert::process_runner::ManagedProcess::spawn_captured(&mut command)?
            .wait_liveness_timeout(
                Duration::from_secs(120),
                Duration::from_secs(300),
                "modern container metadata proof",
            )?;
        crate::infra::logging::log_captured_process_output(
            &output.command_line,
            output.status,
            &output.stdout,
            &output.stderr,
        );
        if !output.status.success() {
            let diagnostic =
                crate::infra::logging::combined_tool_output(&output.stdout, &output.stderr);
            bail!(
                "ExifTool modern-container proof failed with {}: {}",
                output.status,
                if diagnostic.is_empty() {
                    "no diagnostic output"
                } else {
                    diagnostic.as_str()
                }
            );
        }

        let document: Value = serde_json::from_str(&output.stdout)
            .context("ExifTool modern-container proof returned invalid JSON")?;
        let record = document
            .as_array()
            .and_then(|items| items.first())
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow::anyhow!("ExifTool modern-container proof returned no record"))?;
        let image_data_hash = proof_tag(record, "imagedatahash")
            .and_then(proof_value_text)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| anyhow::anyhow!("ExifTool proof did not report ImageDataHash"))?;
        anyhow::ensure!(
            image_data_hash.len() == 64
                && image_data_hash.bytes().all(|byte| byte.is_ascii_hexdigit()),
            "ExifTool proof returned an invalid SHA-256 ImageDataHash: {image_data_hash:?}"
        );
        let image_data_hash = image_data_hash.to_ascii_lowercase();
        let width = proof_tag(record, "imagewidth").and_then(proof_value_text);
        let height = proof_tag(record, "imageheight").and_then(proof_value_text);
        let frame_count = proof_tag(record, "framecount").and_then(proof_value_text);
        let has_xmp = proof_has_xmp(record);
        let mut stable = Vec::new();
        for (key, value) in record {
            if !modern_proof_key_ignored(key)
                && let Some(value) = canonical_modern_proof_value(key, value)
            {
                stable.push((key.as_str(), value));
            }
        }
        stable.sort_by(|left, right| left.0.cmp(right.0));
        let mut stable_bytes = Vec::new();
        for (key, value) in stable {
            stable_bytes.extend_from_slice(key.as_bytes());
            stable_bytes.push(0);
            stable_bytes.extend_from_slice(value.as_bytes());
            stable_bytes.push(0xff);
        }
        let stable_metadata_hash = blake3::hash(&stable_bytes).to_hex().to_string();
        let codec_feature_hash = match format {
            crate::image::format_detect::FormatKind::Jpeg => jpeg_archival_feature_hash(path)?,
            crate::image::format_detect::FormatKind::Avif => Some(
                crate::image::fast_img::avif_codec_feature_hash(path)
                    .map_err(|error| anyhow::anyhow!(error.to_string()))?,
            ),
            crate::image::format_detect::FormatKind::Heic
            | crate::image::format_detect::FormatKind::Heif => {
                Some(heif_archival_feature_hash(path)?)
            }
            crate::image::format_detect::FormatKind::WebP => {
                Some(crate::image_formats::webp::archival_feature_hash(path)?)
            }
            crate::image::format_detect::FormatKind::Jp2 => Some(jp2_archival_feature_hash(path)?),
            _ => None,
        };
        // ISOBMFF stores XMP as an item in `mdat`; its aggregate mdat size must grow.
        // ImageDataHash is the exact primary-image payload proof for these formats.
        let payload_size = match format {
            crate::image::format_detect::FormatKind::Avif
            | crate::image::format_detect::FormatKind::Heic
            | crate::image::format_detect::FormatKind::Heif => None,
            _ => Some(
                crate::image::static_payload::measure_as(path, format)
                    .context("failed to measure immutable modern-container payload")?,
            ),
        };

        Ok(ModernContainerProof {
            format,
            image_data_hash,
            payload_size,
            width,
            height,
            frame_count,
            stable_metadata_hash,
            codec_feature_hash,
            has_xmp,
        })
    }

    pub(crate) fn combined_xmp_packet(
        xmp_path: &Path,
        media_path: &Path,
        xmp_hash: &str,
    ) -> Result<tempfile::TempPath> {
        let packet = crate::media_conversion_gate::delivery_named_tempfile_in_scratch_or_err(
            "modern_xmp_packet",
            Some(".mfb-modern-xmp-"),
            Some(".xmp"),
        )?
        .into_temp_path();
        std::fs::copy(xmp_path, &packet).context("failed to stage XMP sidecar")?;
        anyhow::ensure!(
            crate::common_utils::calculate_blake3_hash(&packet)? == xmp_hash,
            "XMP sidecar changed while staging native merge"
        );
        // ExifTool leaves Pantry fields untyped. History must remain a sequence of events.
        let mut schema = tempfile::NamedTempFile::new()?;
        std::io::Write::write_all(
            schema.as_file_mut(),
            br"require Image::ExifTool::XMP;
my $mm = \%Image::ExifTool::XMP::xmpMM;
$mm->{Pantry}{Struct}{History} //= { %{$mm->{History}}, Namespace => 'xmpMM' };
1;
",
        )?;
        let mut builder = ExiftoolBuilder::new();
        builder.schema = Some(schema);
        // Create only missing tags; rewriting sidecar GPS rationals loses precision.
        let mut command = builder
            .tags_from_file(media_path)
            .arg("-struct")
            // Copy to the original namespace. A bare Format can otherwise
            // turn GDepth:Format into dc:format and lose the depth model.
            .arg("-XMP:all>All:all")
            .arg("-n")
            .arg("-wm")
            .arg("cg")
            .overwrite_original()
            .input(&packet)
            .build();
        let output = crate::process_runner::run_command_with_liveness_timeout(
            &mut command,
            Duration::from_secs(120),
            crate::process_runner::image_process_hard_timeout(),
            "modern container XMP packet overlay",
        )?;
        anyhow::ensure!(
            output.status.success(),
            "failed to preserve existing XMP fields in staged sidecar: {}",
            crate::infra::logging::combined_tool_output(
                &String::from_utf8_lossy(&output.stdout),
                &String::from_utf8_lossy(&output.stderr)
            )
        );
        Ok(packet)
    }

    /// Merge a sidecar into AVIF/HEIC/WebP/JP2 using the format-aware `ExifTool`
    /// writer, then commit only after a before/after proof succeeds. This keeps
    /// the positive native path for modern containers while retaining a strict
    /// fail-closed outcome for writers that drop auxiliary or unknown data.
    fn merge_modern_xmp_with_proof(
        xmp_path: &Path,
        media_path: &Path,
        format: crate::image::format_detect::FormatKind,
    ) -> Result<()> {
        Self::check_exiftool()?;
        crate::metadata::validate_xmp_sidecar(xmp_path).with_context(|| {
            format!(
                "refusing native modern-container XMP merge with an invalid sidecar: {}",
                xmp_path.display()
            )
        })?;
        let source_identity = source_file_identity(media_path)?;
        let source_hash = crate::common_utils::calculate_blake3_hash(media_path)
            .context("failed to hash modern container before XMP merge")?;
        let xmp_hash = crate::common_utils::calculate_blake3_hash(xmp_path)
            .context("failed to hash XMP sidecar before modern merge")?;
        let before = Self::capture_modern_container_proof(media_path, format)?;
        let merged_packet = if before.has_xmp {
            Some(Self::combined_xmp_packet(xmp_path, media_path, &xmp_hash)?)
        } else {
            None
        };
        let parent = crate::media_conversion_gate::output_parent_or_dot(media_path);
        let staged = crate::media_conversion_gate::delivery_named_tempfile_in_parent_or_err(
            "modern_xmp_native_merge",
            parent,
            ".mfb-modern-xmp-",
            ".tmp",
        )?;
        let copied = crate::metadata::stage_payload(media_path, &staged)
            .context("failed to stage modern container for native XMP merge")?;
        let staged_path = staged.into_temp_path();
        if copied != source_identity.len {
            bail!(
                "modern container staging length mismatch: expected={} actual={}",
                source_identity.len,
                copied
            );
        }
        let staged_hash = crate::common_utils::calculate_blake3_hash(&staged_path)
            .context("failed to hash staged modern container")?;
        if staged_hash != source_hash {
            bail!("modern container changed while staging native XMP merge");
        }

        let mut builder = crate::ExiftoolBuilder::new();
        builder
            .tags_from_file(merged_packet.as_deref().unwrap_or(xmp_path))
            .arg("-XMP")
            .arg("-n")
            .preserve_date()
            .overwrite_original()
            .arg(safe_path_arg(&staged_path).as_ref());
        let mut command = builder.build();
        let output = crate::convert::process_runner::ManagedProcess::spawn_captured(&mut command)?
            .wait_liveness_timeout(
                Duration::from_secs(120),
                Duration::from_secs(300),
                "modern container native XMP merge",
            )?;
        crate::infra::logging::log_captured_process_output(
            &output.command_line,
            output.status,
            &output.stdout,
            &output.stderr,
        );
        if !output.status.success() {
            let diagnostic =
                crate::infra::logging::combined_tool_output(&output.stdout, &output.stderr);
            bail!(
                "native modern-container XMP merge failed with {}: {}",
                output.status,
                if diagnostic.is_empty() {
                    "no diagnostic output"
                } else {
                    diagnostic.as_str()
                }
            );
        }

        let after = Self::capture_modern_container_proof(&staged_path, format)?;
        if after.format != before.format
            || after.image_data_hash != before.image_data_hash
            || after.width != before.width
            || after.height != before.height
            || after.frame_count != before.frame_count
            || after.stable_metadata_hash != before.stable_metadata_hash
            || after.codec_feature_hash != before.codec_feature_hash
            || !after.has_xmp
            || before.payload_size != after.payload_size
        {
            bail!(
                "native modern-container XMP merge failed archival proof; original media and sidecar retained; before={before:?}; after={after:?}"
            );
        }
        crate::metadata::verify_output_embedded_metadata_with_explicit_xmp(
            media_path,
            xmp_path,
            &staged_path,
        )
        .map_err(|error| {
            anyhow::anyhow!(
                "native modern-container XMP merge failed metadata preservation proof for {}: {error}; original media and sidecar retained",
                media_path.display()
            )
        })?;
        let current_hash = crate::common_utils::calculate_blake3_hash(media_path)
            .context("failed to re-hash modern container before commit")?;
        let current_identity = source_file_identity(media_path)?;
        let current_xmp_hash = crate::common_utils::calculate_blake3_hash(xmp_path)
            .context("failed to re-hash XMP sidecar before commit")?;
        if current_hash != source_hash || current_identity != source_identity {
            bail!("modern container changed concurrently during native XMP merge");
        }
        if current_xmp_hash != xmp_hash {
            bail!("XMP sidecar changed concurrently during native modern merge");
        }
        let metadata_report =
            crate::metadata::preserve_filesystem_for_delivery(media_path, &staged_path)?;
        if matches!(
            metadata_report.xattr,
            crate::metadata::MetadataLayerOutcome::PartialAudit
        ) || matches!(
            metadata_report.timestamps,
            crate::metadata::MetadataLayerOutcome::PartialAudit
        ) {
            bail!("modern-container filesystem metadata proof was partial");
        }
        crate::io_utils::sync_committed_file_and_parent(&staged_path)?;
        // Recheck adjacent manifests after potentially expensive native work.
        crate::metadata::find_xmp_sidecar(media_path)?;
        staged_path.persist(media_path).map_err(|error| {
            anyhow::anyhow!(
                "failed to atomically commit native modern-container XMP merge: {}",
                error.error
            )
        })?;
        crate::io_utils::sync_committed_file_and_parent(media_path)
            .context("failed to flush native modern-container XMP merge")?;
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_XMP,
            &format!(
                "Native XMP merge committed with payload and container proof: {}",
                media_path.display()
            )
        );
        Ok(())
    }

    /// Resolve the local pair and reject protected inputs without starting a writer.
    /// A successful plan never authorizes later publication or deletion.
    ///
    /// # Errors
    /// Returns an error if the input is ambiguous, invalid or protected.
    pub fn plan_xmp(&self, xmp_path: &Path) -> Result<(Option<PathBuf>, String)> {
        let plan = self.find_media_file(xmp_path)?;
        if let Some(media) = &plan.0 {
            Self::inspect_destination(media)?;
            crate::metadata::validate_xmp_sidecar(xmp_path)?;
        }
        Ok(plan)
    }

    fn inspect_destination(media_path: &Path) -> Result<XmpWriter> {
        use crate::format_detect::FormatKind;
        // Direct callers may bypass find_media_file. Never infer that a
        // detached manifest or ambiguous sidecar can be overwritten.
        crate::metadata::find_xmp_sidecar(media_path)?;
        let format = crate::image::format_detect::detect_true_format(media_path).map_err(|error| {
            anyhow::anyhow!(
                "refusing XMP merge because destination format cannot be proved for {}: {error}",
                media_path.display()
            )
        })?;
        if let Some(reason) = container_protection(media_path, format, true)? {
            return Err(rejected_xmp_rewrite(format!(
                "Refusing XMP rewrite of protected {reason}. Media and sidecar retained"
            )));
        }
        let writer = match format {
            FormatKind::Jxl if !is_jxl_container(media_path)? => {
                return Err(rejected_xmp_rewrite(
                    "Refusing XMP merge for raw JPEG XL codestream. Append-only metadata overlays require a JPEG XL container",
                ));
            }
            FormatKind::Jxl => XmpWriter::JxlOverlay,
            FormatKind::Jpeg
            | FormatKind::Avif
            | FormatKind::Heic
            | FormatKind::Heif
            | FormatKind::WebP
            | FormatKind::Jp2 => XmpWriter::Native(format),
            FormatKind::Unknown => bail!("XMP destination format could not be proved"),
            _ if xmp_rewrite_requires_immutable_container(format) => {
                return Err(rejected_xmp_rewrite(format!(
                    "No verified XMP writer for {format:?}. Media and sidecar retained"
                )));
            }
            _ => XmpWriter::Generic,
        };
        if crate::metadata::rewrite_references_manifest(media_path, format)? {
            return Err(rejected_xmp_rewrite(
                "Embedded XMP refers to provenance. Media and sidecar retained",
            ));
        }
        Ok(writer)
    }

    /// Merge XMP metadata into a media file.
    ///
    /// # Errors
    /// Returns an error if merging fails.
    pub fn merge_xmp(&self, xmp_path: &Path, media_path: &Path) -> Result<()> {
        match Self::inspect_destination(media_path)? {
            XmpWriter::JxlOverlay => return Self::merge_jxl_xmp_overlay(xmp_path, media_path),
            XmpWriter::Native(format) => {
                return Self::merge_modern_xmp_with_proof(xmp_path, media_path, format);
            }
            XmpWriter::Generic => {}
        }
        crate::metadata::validate_xmp_sidecar(xmp_path)?;
        Self::check_exiftool()?;
        match self.merge_xmp_core(xmp_path, media_path) {
            Ok(()) => Ok(()),
            Err(e) => {
                let err_str = e.to_string();
                let hint = crate::extract_suggested_extension(&err_str);

                if let Some(ref h) = hint {
                    crate::log_info!(
                        crate::infra::static_logs::messages::LABEL_XMP,
                        &format!("ExifTool suggests content is: {h}")
                    );
                }

                self.merge_xmp_fallback(xmp_path, media_path, hint.as_deref())
            }
        }
    }

    fn merge_jxl_xmp_overlay(xmp_path: &Path, media_path: &Path) -> Result<()> {
        use crate::image::jxl_utils::JpegReconstructionEligibility;
        use crate::metadata::MetadataLayerOutcome;

        let eligibility = crate::image::jxl_utils::probe_jpeg_reconstruction_eligibility(
            media_path,
        )
        .map_err(|error| {
            anyhow::anyhow!(
                "refusing JXL XMP merge without a reconstruction-state proof for {}: {error}",
                media_path.display()
            )
        })?;
        let baseline_jpeg = if matches!(&eligibility, JpegReconstructionEligibility::Exact) {
            Some(reconstruct_jpeg_to_temp(media_path)?)
        } else {
            None
        };
        let source_identity = source_file_identity(media_path)?;
        let source_hash =
            crate::common_utils::calculate_blake3_hash(media_path).with_context(|| {
                format!(
                    "failed to hash JXL before XMP merge: {}",
                    media_path.display()
                )
            })?;
        let source_size = source_identity.len;
        let parent = crate::media_conversion_gate::output_parent_or_dot(media_path);
        let staged = crate::media_conversion_gate::delivery_named_tempfile_in_parent_or_err(
            "jxl_xmp_overlay",
            parent,
            ".mfb-jxl-xmp-",
            ".tmp",
        )?;
        let copied = crate::metadata::stage_payload(media_path, &staged)?;
        let staged_path = staged.into_temp_path();
        if copied != source_size {
            bail!(
                "JXL staging copy changed length before XMP merge for {}: expected={source_size} actual={copied}",
                media_path.display()
            );
        }

        if !crate::metadata::append_xmp_overlay_to_jxl(xmp_path, &staged_path)? {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_XMP,
                &format!(
                    "JXL XMP overlay already current; no container rewrite: {}",
                    media_path.display()
                )
            );
            return Ok(());
        }

        if let Some(baseline_jpeg) = baseline_jpeg.as_ref() {
            crate::image::fast_img::verify_jxl_roundtrip_integrity(
                baseline_jpeg.path(),
                &staged_path,
            )
            .map_err(|error| {
                anyhow::anyhow!(
                    "refusing XMP overlay because exact JPEG reconstruction changed for {}: {error}",
                    media_path.display()
                )
            })?;
        } else {
            let staged_eligibility =
                crate::image::jxl_utils::probe_jpeg_reconstruction_eligibility(&staged_path)
                    .map_err(|error| {
                        anyhow::anyhow!(
                            "JXL became unreadable while staging XMP overlay for {}: {error}",
                            media_path.display()
                        )
                    })?;
            let classification_preserved = matches!(
                (&eligibility, &staged_eligibility),
                (
                    JpegReconstructionEligibility::PixelOnly,
                    JpegReconstructionEligibility::PixelOnly
                ) | (
                    JpegReconstructionEligibility::AdvertisedButRejected { .. },
                    JpegReconstructionEligibility::AdvertisedButRejected { .. }
                )
            );
            if !classification_preserved {
                bail!(
                    "JXL reconstruction state changed while staging XMP overlay for {}",
                    media_path.display()
                );
            }
        }

        let metadata_report =
            crate::metadata::preserve_filesystem_for_delivery(media_path, &staged_path)?;
        if matches!(metadata_report.xattr, MetadataLayerOutcome::PartialAudit)
            || matches!(
                metadata_report.timestamps,
                MetadataLayerOutcome::PartialAudit
            )
        {
            bail!(
                "filesystem metadata preservation was partial while staging XMP overlay for {}",
                media_path.display()
            );
        }
        let current_hash =
            crate::common_utils::calculate_blake3_hash(media_path).with_context(|| {
                format!(
                    "failed to re-hash JXL before committing XMP overlay: {}",
                    media_path.display()
                )
            })?;
        if current_hash != source_hash {
            bail!(
                "JXL changed concurrently during XMP merge; original retained: {}",
                media_path.display()
            );
        }
        let current_identity = source_file_identity(media_path)?;
        if current_identity != source_identity {
            bail!(
                "JXL file identity changed concurrently during XMP merge; original retained: {}",
                media_path.display()
            );
        }
        std::fs::File::open(&staged_path)
            .with_context(|| format!("failed to open staged JXL {}", staged_path.display()))?
            .sync_all()
            .with_context(|| format!("failed to flush staged JXL {}", staged_path.display()))?;
        // Recheck adjacent manifests after potentially expensive native work.
        crate::metadata::find_xmp_sidecar(media_path)?;
        staged_path.persist(media_path).map_err(|error| {
            anyhow::anyhow!(
                "failed to atomically commit XMP overlay to {}: {}",
                media_path.display(),
                error.error
            )
        })?;
        crate::io_utils::sync_committed_file_and_parent(media_path).with_context(|| {
            format!(
                "failed to durably commit XMP overlay to {}",
                media_path.display()
            )
        })?;
        let reconstructed_jpeg_hash = baseline_jpeg
            .as_ref()
            .map(|jpeg| crate::common_utils::calculate_blake3_hash(jpeg.path()))
            .transpose()
            .context("failed to hash exact JPEG reconstruction for XMP audit")?;
        crate::metadata::audit_jxl_overlay_reconstruction_proof(
            media_path,
            reconstructed_jpeg_hash.as_deref(),
        )?;
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_XMP,
            &format!(
                "JXL XMP overlay committed without rewriting codec/JBRD bytes; reconstruction state verified: {}",
                media_path.display()
            )
        );
        Ok(())
    }

    fn merge_xmp_core(&self, xmp_path: &Path, media_path: &Path) -> Result<()> {
        let original_timestamps = Self::get_file_timestamps(media_path);
        let xmp_timestamps = Self::get_file_timestamps(xmp_path);

        let xmp_file = std::fs::File::open(xmp_path)
            .with_context(|| format!("Failed to open XMP file: {}", xmp_path.display()))?;

        let mut builder = crate::ExiftoolBuilder::new();
        builder
            .use_stdin()
            .preserve_date()
            .arg("-charset")
            .arg("filename=utf8")
            .arg("-api")
            .arg("windowsunicode=1")
            .arg("-api")
            .arg("LargeFileSupport=1")
            .tags_from_file("-")
            .arg("-all:all")
            .unsafe_tags()
            .arg("-FileModifyDate<FileModifyDate")
            .arg(safe_path_arg(media_path).as_ref());

        if matches!(self.config.overwrite_mode, OverwriteMode::Original) {
            builder.overwrite_original();
        }

        let mut cmd = builder.build();
        cmd.stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());

        let mut child = cmd
            .spawn()
            .context("Failed to spawn exiftool merge process")?;

        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow::anyhow!("Failed to open stdin for exiftool"))?;

        let mut reader = std::io::BufReader::new(xmp_file);
        std::io::copy(&mut reader, &mut stdin).context("Failed to stream XMP to exiftool stdin")?;
        drop(stdin); // Close stdin to signal EOF

        let output = child
            .wait_with_output()
            .context("Failed to wait for exiftool merge")?;

        let command_line = crate::common_utils::format_command_for_audit(&cmd);
        crate::infra::logging::log_captured_process_output(
            &command_line,
            output.status,
            &String::from_utf8_lossy(&output.stdout),
            &String::from_utf8_lossy(&output.stderr),
        );

        if !output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            let diagnostic = crate::infra::logging::combined_tool_output(&stdout, &stderr);
            bail!(
                "ExifTool merge failed with {}: {}",
                output.status,
                if diagnostic.is_empty() {
                    "no diagnostic output"
                } else {
                    diagnostic.as_str()
                }
            );
        }

        if self.config.preserve_timestamps {
            Self::restore_timestamps(media_path, original_timestamps, xmp_timestamps);
        }

        Ok(())
    }

    fn merge_xmp_fallback(
        &self,
        xmp_path: &Path,
        media_path: &Path,
        hint_ext: Option<&str>,
    ) -> Result<()> {
        let xmp_filename =
            crate::media_conversion_gate::path_file_name_or_empty(xmp_path, "xmp_merger:fallback");

        let detected_ext = match hint_ext {
            None => crate::common_utils::detect_real_extension(media_path)
                .map(std::string::ToString::to_string),
            Some(hint) => Some(hint.to_string()),
        };

        let implied_ext = if xmp_filename.to_lowercase().ends_with(".xmp") {
            let stem = &xmp_filename[..xmp_filename.len() - 4];
            Path::new(stem).extension().and_then(|e| e.to_str())
        } else {
            None
        };

        let target_ext = match detected_ext {
            Some(v) => Some(v),
            None => implied_ext.map(std::string::ToString::to_string),
        };

        let Some(original_ext) = target_ext else {
            return self.merge_xmp_core(xmp_path, media_path);
        };

        let current_ext =
            crate::media_conversion_gate::path_extension_lowercase_or_empty_unchecked(media_path);

        if original_ext.eq_ignore_ascii_case(&current_ext) {
            return self.merge_xmp_core(xmp_path, media_path);
        }

        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_XMP,
            &format!(
                "Merge failed, attempting fallback: Temporary rename to .{original_ext} for \
                 merge..."
            )
        );

        let temp_path = media_path.with_extension(&original_ext);

        if temp_path.exists() {
            crate::media_conversion_gate::delivery_metadata_batch_audit(
                "delivery_metadata_xmp",
                format!(
                    "Fallback aborted: Temporary target {path} already exists",
                    path = temp_path.display()
                ),
            );
            return self.merge_xmp_core(xmp_path, media_path);
        }

        std::fs::rename(media_path, &temp_path)
            .context("Fallback: Failed to rename for temporary merge")?;

        let merge_result = self.merge_xmp_core(xmp_path, &temp_path);

        if let Err(e) = std::fs::rename(&temp_path, media_path) {
            crate::media_conversion_gate::delivery_metadata_path_audit(
                "delivery_metadata_xmp",
                media_path,
                format!(
                    "CRITICAL: Failed to restore filename from {src} to {dst}: {e}",
                    src = temp_path.display(),
                    dst = media_path.display()
                ),
            );
            bail!("Critical: Failed to restore filename after fallback merge");
        }

        match merge_result {
            Ok(()) => {
                crate::log_info!(
                    crate::infra::static_logs::messages::LABEL_XMP,
                    "Fallback merge successful"
                );
                Ok(())
            }
            Err(e) => {
                crate::media_conversion_gate::delivery_metadata_batch_audit(
                    "delivery_metadata_xmp",
                    format!("Fallback merge failed: {e}"),
                );
                Err(e)
            }
        }
    }

    fn get_file_timestamps(path: &Path) -> Option<(filetime::FileTime, filetime::FileTime)> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            match std::fs::metadata(path) {
                Ok(meta) => {
                    let atime = filetime::FileTime::from_unix_time(meta.atime(), 0);
                    let mtime = filetime::FileTime::from_unix_time(meta.mtime(), 0);
                    return Some((atime, mtime));
                }
                Err(err) => {
                    crate::media_conversion_gate::delivery_metadata_path_audit(
                        "xmp_timestamp_probe",
                        path,
                        format!("failed to read source timestamps before XMP merge: {err}"),
                    );
                }
            }
        }
        #[cfg(not(unix))]
        {
            match std::fs::metadata(path) {
                Ok(meta) => match meta.modified() {
                    Ok(modified) => {
                        let mtime = filetime::FileTime::from_system_time(modified);
                        return Some((mtime, mtime));
                    }
                    Err(err) => {
                        crate::media_conversion_gate::delivery_metadata_path_audit(
                            "xmp_timestamp_probe",
                            path,
                            format!("failed to read source modified time before XMP merge: {err}"),
                        );
                    }
                },
                Err(err) => {
                    crate::media_conversion_gate::delivery_metadata_path_audit(
                        "xmp_timestamp_probe",
                        path,
                        format!("failed to read source timestamps before XMP merge: {err}"),
                    );
                }
            }
        }
        None
    }

    fn restore_timestamps(
        media_path: &Path,
        original: Option<(filetime::FileTime, filetime::FileTime)>,
        _xmp: Option<(filetime::FileTime, filetime::FileTime)>,
    ) {
        if let Some((atime, mtime)) = original
            && let Err(e) = std::fs::set_times(
                media_path,
                std::fs::FileTimes::new()
                    .set_accessed(atime.into())
                    .set_modified(mtime.into()),
            )
        {
            crate::media_conversion_gate::delivery_metadata_path_audit(
                "delivery_metadata_xmp",
                media_path,
                format!(
                    "Failed to restore timestamp for {asset}: {e}",
                    asset = media_path.display()
                ),
            );
        }
    }

    #[must_use]
    pub fn process_xmp(&self, xmp_path: &Path) -> MergeResult {
        let (media_path, strategy) = match self.find_media_file(xmp_path) {
            Ok((path, strat)) => (path, strat),
            Err(e) => {
                return MergeResult {
                    xmp_path: xmp_path.to_path_buf(),
                    media_path: None,
                    success: false,
                    message: format!("Error finding media: {e}"),
                    match_strategy: None,
                };
            }
        };

        let Some(media) = media_path else {
            return MergeResult {
                xmp_path: xmp_path.to_path_buf(),
                media_path: None,
                success: false,
                message: "No matching media file found".to_string(),
                match_strategy: Some(strategy),
            };
        };

        let delete_proof = if self.config.delete_xmp_after_merge {
            match sidecar_delete_proof(xmp_path) {
                Ok(proof) => Some(proof),
                Err(error) => {
                    return MergeResult {
                        xmp_path: xmp_path.to_path_buf(),
                        media_path: Some(media),
                        success: false,
                        message: format!(
                            "Refusing merge with requested sidecar cleanup because its preflight proof failed: {error:#}"
                        ),
                        match_strategy: Some(strategy),
                    };
                }
            }
        } else {
            None
        };

        match self.merge_xmp(xmp_path, &media) {
            Ok(()) => {
                if let Some(proof) = delete_proof.as_ref()
                    && let Err(error) = self.find_media_file(xmp_path).and_then(|(selected, _)| {
                        ensure!(
                            selected.as_ref() == Some(&media),
                            "Sidecar ownership changed after merge"
                        );
                        delete_unchanged_sidecar(xmp_path, proof)
                    })
                {
                    return MergeResult {
                        xmp_path: xmp_path.to_path_buf(),
                        media_path: Some(media),
                        success: false,
                        message: format!(
                            "Merge committed, but verified sidecar cleanup was refused: {error:#}"
                        ),
                        match_strategy: Some(strategy),
                    };
                }

                MergeResult {
                    xmp_path: xmp_path.to_path_buf(),
                    media_path: Some(media),
                    success: true,
                    message: "Merged successfully".to_string(),
                    match_strategy: Some(strategy),
                }
            }
            Err(e) => MergeResult {
                xmp_path: xmp_path.to_path_buf(),
                media_path: Some(media),
                success: false,
                message: format!("Merge failed: {e}"),
                match_strategy: Some(strategy),
            },
        }
    }

    /// Process a directory for XMP merging.
    ///
    /// # Errors
    /// Returns an error if processing fails.
    pub fn process_directory(&self, dir: &Path) -> Result<Vec<MergeResult>> {
        let xmp_files = self.find_xmp_files(dir)?;
        let mut results = Vec::with_capacity(xmp_files.len());

        for xmp_path in xmp_files {
            let result = self.process_xmp(&xmp_path);
            results.push(result);
        }

        Ok(results)
    }
}

#[derive(Debug, Default)]
pub struct MergeSummary {
    pub total: usize,
    pub success: usize,
    pub failed: usize,
    pub skipped: usize,
    pub strategies: HashMap<String, usize>,
}

impl MergeSummary {
    #[must_use]
    pub fn from_results(results: &[MergeResult]) -> Self {
        let mut summary = Self {
            total: results.len(),
            ..Default::default()
        };

        for result in results {
            if result.success {
                summary.success += 1;
            } else if result.media_path.is_none() {
                summary.skipped += 1;
            } else {
                summary.failed += 1;
            }

            if let Some(ref strategy) = result.match_strategy {
                *summary.strategies.entry(strategy.clone()).or_insert(0) += 1;
            }
        }

        summary
    }
}

/// Merge XMP for a copied file (input relative).
///
/// # Errors
/// Returns an error if merging fails.
pub fn merge_xmp_for_copied_file(input: &Path, dest: &Path) -> Result<bool> {
    let Some(xmp_path) = crate::metadata::find_xmp_sidecar(input)? else {
        return Ok(false);
    };
    merge_selected_xmp(input, dest, &xmp_path)
}

pub(crate) fn merge_selected_xmp(input: &Path, dest: &Path, xmp_path: &Path) -> Result<bool> {
    use crate::format_detect::FormatKind;
    crate::metadata::validate_xmp_sidecar(xmp_path)?;
    ensure!(
        !crate::checkpoint::files_alias_same_inode(input, dest)?,
        "refusing copied-file XMP merge into its source or an alias: {}",
        dest.display()
    );
    // The writer already refuses Unknown containers. Check that same admission
    // before hashing/copying a possibly large passthrough file into staging.
    let format = crate::format_detect::detect_regular_file_format(dest)?;
    ensure!(
        format != crate::format_detect::FormatKind::Unknown,
        "copied-file XMP embedding requires a proved container; preserve the valid packet as a sidecar instead"
    );
    let input_identity = source_file_identity(input)?;
    let input_hash = crate::common_utils::calculate_blake3_hash(input)?;
    let destination_identity = source_file_identity(dest)?;
    let destination_hash = crate::common_utils::calculate_blake3_hash(dest)?;
    let xmp_hash = crate::common_utils::calculate_blake3_hash(xmp_path)?;
    if crate::progress_mode::is_verbose_mode() {
        crate::log_info!(
            crate::infra::static_logs::messages::LABEL_XMP,
            &format!("Found XMP sidecar: {}", xmp_path.display())
        );
    }
    let merger = XmpMerger::new(Config {
        delete_xmp_after_merge: false,
        overwrite_mode: OverwriteMode::Original,
        // file_copier applies timestamps once after merge via apply_file_timestamps.
        preserve_timestamps: false,
        log_level: LogLevel::Quiet,
    });
    crate::progress_mode::xmp_merge_attempt();
    let publication_result = (|| -> Result<()> {
        // This copied-file wrapper adds pairing/selection proof beyond the
        // writer's own container proof. Keep those checks before publication,
        // including for generic writers which may modify their target in place.
        let parent = crate::media_conversion_gate::path_parent_or_dot(dest);
        let suffix = match dest.extension() {
            Some(extension) => format!(".{}", extension.to_string_lossy()),
            None => String::new(),
        };
        let staged = crate::media_conversion_gate::delivery_named_tempfile_in_parent_or_err(
            "copied_file_xmp",
            parent,
            ".mfb-copy-xmp-",
            &suffix,
        )?;
        if matches!(format, FormatKind::Gif | FormatKind::Mov | FormatKind::Mp4)
            && crate::metadata::xmp_has_other_source(input, xmp_path)?
        {
            return Err(rejected_xmp_rewrite("Ambiguous XMP. Original retained"));
        }
        let staged = if format == FormatKind::Gif {
            if crate::image::special_media::sidecar_reason(xmp_path)?.is_some()
                || crate::image::special_media::original_only(dest)?.is_some()
            {
                return Err(rejected_xmp_rewrite(
                    "Protected GIF or XMP. Original retained",
                ));
            }
            XmpMerger::write_gif_overlay(
                dest,
                xmp_path,
                staged.path(),
                &destination_hash,
                &xmp_hash,
                || staged.reopen(),
            )?;
            staged.into_temp_path()
        } else if matches!(format, FormatKind::Mov | FormatKind::Mp4) {
            let expected = XmpMerger::write_mov_overlay(
                input,
                dest,
                xmp_path,
                staged.path(),
                &destination_hash,
                &xmp_hash,
                || staged.reopen(),
            )?;
            ensure!(
                crate::common_utils::calculate_blake3_hash(staged.path())?
                    == expected.to_hex().as_str(),
                "MOV changed while embedding the original XMP packet"
            );
            staged.into_temp_path()
        } else {
            crate::metadata::stage_payload(dest, &staged)?;
            let staged = staged.into_temp_path();
            ensure!(
                crate::common_utils::calculate_blake3_hash(&staged)? == destination_hash,
                "copied-file destination changed while staging XMP merge"
            );
            merger.merge_xmp(xmp_path, &staged)?;
            staged
        };
        crate::metadata::verify_output_embedded_metadata_with_explicit_xmp(
            input, xmp_path, &staged,
        )?;
        let report = crate::metadata::preserve_filesystem_for_delivery(dest, &staged)?;
        ensure!(
            ![report.xattr, report.timestamps]
                .contains(&crate::metadata::MetadataLayerOutcome::PartialAudit),
            "copied-file XMP filesystem metadata proof was partial"
        );
        crate::metadata::verify_exact_metadata_copy(dest, &staged)?;
        ensure!(
            crate::metadata::find_xmp_sidecar(input)?.as_deref() == Some(xmp_path)
                && crate::common_utils::calculate_blake3_hash(xmp_path)? == xmp_hash,
            "source XMP changed during copied-file merge"
        );
        ensure!(
            source_file_identity(input)? == input_identity
                && crate::common_utils::calculate_blake3_hash(input)? == input_hash,
            "copied-file source changed during XMP merge"
        );
        ensure!(
            source_file_identity(dest)? == destination_identity
                && crate::common_utils::calculate_blake3_hash(dest)? == destination_hash,
            "copied-file destination changed before XMP publication"
        );
        crate::io_utils::sync_committed_file_and_parent(&staged)?;
        crate::metadata::find_xmp_sidecar(input)?;
        crate::metadata::find_xmp_sidecar(dest)?;
        staged.persist(dest).map_err(|error| error.error)?;
        crate::io_utils::sync_committed_file_and_parent(dest)?;
        Ok(())
    })();
    match publication_result {
        Ok(()) => {
            crate::progress_mode::xmp_merge_success();
            Ok(true)
        }
        Err(error) => {
            crate::progress_mode::xmp_merge_failure(&error.to_string());
            Err(error)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    use tempfile::TempDir;

    fn write_synthetic_hdr_gain_map_avif(root: &Path, output: &Path) -> Result<()> {
        let base = root.join("gain-map-base.png");
        let alternate = root.join("gain-map-hdr.png");
        image::RgbImage::from_fn(32, 24, |x, y| {
            image::Rgb([
                (x * 5 + y * 3 + 24).to_le_bytes()[0],
                (x * 3 + y * 7 + 32).to_le_bytes()[0],
                (x * 7 + y * 5 + 40).to_le_bytes()[0],
            ])
        })
        .save(&base)?;
        image::RgbImage::from_fn(32, 24, |x, y| {
            image::Rgb([
                (x * 7 + y * 5 + 96).to_le_bytes()[0],
                (x * 5 + y * 9 + 112).to_le_bytes()[0],
                (x * 9 + y * 7 + 128).to_le_bytes()[0],
            ])
        })
        .save(&alternate)?;

        let tool = crate::common_utils::resolve_tool_path("avifgainmaputil")
            .ok_or_else(|| anyhow::anyhow!("avifgainmaputil is unavailable"))?;
        let result = std::process::Command::new(tool)
            .arg("combine")
            .arg(&base)
            .arg(&alternate)
            .arg(output)
            .args([
                "--qcolor",
                "90",
                "--qgain-map",
                "90",
                "--speed",
                "8",
                "--cicp-base",
                "1/13/6",
                "--cicp-alternate",
                "9/16/9",
                "--clli-alternate",
                "1000,400",
            ])
            .output()?;
        anyhow::ensure!(
            result.status.success(),
            "synthetic HDR gain-map AVIF failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        Ok(())
    }

    fn gain_map_metadata(path: &Path) -> Result<String> {
        let tool = crate::common_utils::resolve_tool_path("avifgainmaputil")
            .ok_or_else(|| anyhow::anyhow!("avifgainmaputil is unavailable"))?;
        let result = std::process::Command::new(tool)
            .arg("printmetadata")
            .arg(path)
            .output()?;
        anyhow::ensure!(
            result.status.success(),
            "gain-map metadata probe failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        Ok(String::from_utf8(result.stdout)?)
    }

    #[test]
    fn generic_xmp_rewrite_is_blocked_for_archival_modern_containers() {
        use crate::image::format_detect::FormatKind;

        for format in [
            FormatKind::Jpeg,
            FormatKind::Jxl,
            FormatKind::Avif,
            FormatKind::Heic,
            FormatKind::Heif,
            FormatKind::WebP,
            FormatKind::Jp2,
            FormatKind::Unknown,
        ] {
            assert!(xmp_rewrite_requires_immutable_container(format));
        }
        for format in [FormatKind::Png, FormatKind::Tiff] {
            assert!(!xmp_rewrite_requires_immutable_container(format));
        }
    }

    #[test]
    fn jpeg_xmp_merge_preserves_primary_payload_and_rejects_unproven_mpf() -> Result<()> {
        let unproven_mpf = [
            0xff, 0xd8, 0xff, 0xe2, 0x00, 0x06, b'M', b'P', b'F', 0x00, 0xff, 0xd9,
        ];
        let error = jpeg_archival_feature_hash_from_bytes(&unproven_mpf)
            .expect_err("unclassified MPF JPEG must be retained rather than rewritten");
        assert!(error.to_string().contains("not a proven UltraHDR gain map"));

        let temp = TempDir::new()?;
        let media = temp.path().join("archive.jpg");
        fs::write(&media, unproven_mpf)?;
        assert!(!jpeg_has_protected_metadata(&media, false)?);
        assert!(jpeg_has_protected_metadata(&media, true).is_err());

        if !ExiftoolBuilder::check_available() {
            return Ok(());
        }
        let sidecar = temp.path().join("archive.xmp");
        image::RgbImage::from_fn(24, 16, |x, y| {
            image::Rgb([
                (x * 7 + y * 3).to_le_bytes()[0],
                (x * 5 + y * 11).to_le_bytes()[0],
                (x * 13 + y * 2).to_le_bytes()[0],
            ])
        })
        .save(&media)?;
        fs::write(
            &sidecar,
            br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:description><rdf:Alt><rdf:li xml:lang="x-default">JPEG archive proof</rdf:li></rdf:Alt></dc:description></rdf:Description></rdf:RDF></x:xmpmeta>"#,
        )?;
        let before = XmpMerger::capture_modern_container_proof(
            &media,
            crate::image::format_detect::FormatKind::Jpeg,
        )?;
        XmpMerger::new(Config::default()).merge_xmp(&sidecar, &media)?;
        let after = XmpMerger::capture_modern_container_proof(
            &media,
            crate::image::format_detect::FormatKind::Jpeg,
        )?;
        assert_eq!(after.image_data_hash, before.image_data_hash);
        assert_eq!(after.payload_size, before.payload_size);
        assert_eq!(after.codec_feature_hash, before.codec_feature_hash);
        assert!(after.has_xmp);
        Ok(())
    }

    #[test]
    fn modern_container_feature_hashes_cover_heif_auxiliary_and_jp2_non_xmp_boxes() {
        fn boxed(kind: [u8; 4], payload: &[u8]) -> Vec<u8> {
            let mut bytes = u32::try_from(payload.len() + 8)
                .expect("test box size fits u32")
                .to_be_bytes()
                .to_vec();
            bytes.extend_from_slice(&kind);
            bytes.extend_from_slice(payload);
            bytes
        }

        let mut heif = boxed(*b"hvcC", b"codec-config");
        heif.extend(boxed(*b"colr", b"nclx\0\t\0\x10\0\t"));
        heif.extend(boxed(*b"auxC", b"urn:com:apple:photo:2020:aux:hdrgainmap"));
        let heif_hash = heif_archival_feature_hash_from_bytes(&heif).unwrap();
        heif.extend(boxed(*b"xml ", b"mutable XMP overlay"));
        assert_eq!(
            heif_archival_feature_hash_from_bytes(&heif).unwrap(),
            heif_hash,
            "XMP metadata must not alter the HEIF codec/auxiliary feature proof"
        );
        let mut changed_heif = boxed(*b"hvcC", b"codec-config");
        changed_heif.extend(boxed(*b"colr", b"nclx\0\t\0\x10\0\t"));
        changed_heif.extend(boxed(*b"auxC", b"changed-auxiliary-role"));
        assert_ne!(
            heif_archival_feature_hash_from_bytes(&changed_heif).unwrap(),
            heif_hash
        );

        let mut jp2 = boxed(*b"jP  ", &[0x0d, 0x0a, 0x87, 0x0a]);
        jp2.extend(boxed(*b"jp2c", b"codestream"));
        let jp2_hash = jp2_archival_feature_hash_from_bytes(&jp2).unwrap();
        let mut xmp_payload = JP2_XMP_UUID.to_vec();
        xmp_payload.extend_from_slice(b"sidecar XMP");
        jp2.extend(boxed(*b"uuid", &xmp_payload));
        assert_eq!(
            jp2_archival_feature_hash_from_bytes(&jp2).unwrap(),
            jp2_hash,
            "JP2 XMP UUID boxes are mutable overlays"
        );
        let mut changed_jp2 = boxed(*b"jP  ", &[0x0d, 0x0a, 0x87, 0x0a]);
        changed_jp2.extend(boxed(*b"jp2c", b"changed-codestream"));
        assert_ne!(
            jp2_archival_feature_hash_from_bytes(&changed_jp2).unwrap(),
            jp2_hash
        );
    }

    #[test]
    fn modern_avif_xmp_merge_uses_native_writer_and_proof() -> Result<()> {
        if !ExiftoolBuilder::check_available() {
            return Ok(());
        }
        let temp_dir = TempDir::new().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let media = temp_dir.path().join("fixture.avif");
        let sidecar_dir = temp_dir.path().join("sidecars");
        fs::create_dir(&sidecar_dir)
            .unwrap_or_else(|error| panic!("create sidecar directory: {error}"));
        let xmp = sidecar_dir.join("fixture.xmp");
        let thumbnail = temp_dir.path().join("thumbnail.jpg");
        image::RgbImage::from_pixel(8, 8, image::Rgb([37, 61, 83])).save(&thumbnail)?;
        fs::copy(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/metadata_clear_baseline.avif.fixture"),
            &media,
        )
        .unwrap_or_else(|error| panic!("copy AVIF fixture: {error}"));
        let seeded = crate::ExiftoolBuilder::new()
            .arg("-XMP-dc:Title=existing embedded")
            .arg(format!("-ThumbnailImage<={}", thumbnail.display()))
            .overwrite_original()
            .input(&media)
            .build()
            .output()?;
        anyhow::ensure!(
            seeded.status.success(),
            "failed to seed existing AVIF XMP: {}",
            String::from_utf8_lossy(&seeded.stderr)
        );
        fs::write(
            &xmp,
            br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:description><rdf:Alt><rdf:li xml:lang="x-default">native proof</rdf:li></rdf:Alt></dc:description></rdf:Description></rdf:RDF></x:xmpmeta>"#,
        )
        .unwrap_or_else(|error| panic!("write XMP fixture: {error}"));

        let merger = XmpMerger::new(Config::default());
        let before_hash = crate::common_utils::calculate_blake3_hash(&media)?;
        merger.merge_xmp(&xmp, &media)?;
        let after_hash = crate::common_utils::calculate_blake3_hash(&media)?;
        assert_ne!(before_hash, after_hash, "native merge must add XMP bytes");
        let sidecar = crate::pipeline::verification::FinalInputObservation::capture(&xmp)?;
        assert!(!crate::metadata::has_exact_embedded_xmp(&media, &sidecar)?);
        let clean = temp_dir.path().join("clean.avif");
        fs::copy(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/metadata_clear_baseline.avif.fixture"),
            &clean,
        )?;
        merger.merge_xmp(&xmp, &clean)?;
        assert!(crate::metadata::has_exact_embedded_xmp(&clean, &sidecar)?);

        let mut builder = ExiftoolBuilder::new();
        builder.arg("-j").arg("-XMP-dc:Description").input(&media);
        let output = builder.build().output()?;
        assert!(
            output.status.success(),
            "ExifTool readback failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let readback = String::from_utf8_lossy(&output.stdout);
        assert!(
            readback.contains("native proof"),
            "native XMP value was not readable: {readback}"
        );
        let mut title_builder = ExiftoolBuilder::new();
        title_builder.arg("-s3").arg("-XMP-dc:Title").input(&media);
        let title = title_builder.build().output()?;
        anyhow::ensure!(
            title.status.success(),
            "ExifTool title readback failed: {}",
            String::from_utf8_lossy(&title.stderr)
        );
        assert_eq!(
            String::from_utf8(title.stdout)?.trim(),
            "existing embedded",
            "existing embedded XMP value was not preserved"
        );
        let embedded_thumbnail = ExiftoolBuilder::new()
            .arg("-b")
            .arg("-ThumbnailImage")
            .input(&media)
            .build()
            .output()?;
        anyhow::ensure!(
            embedded_thumbnail.status.success(),
            "thumbnail readback failed"
        );
        assert_eq!(embedded_thumbnail.stdout, fs::read(&thumbnail)?);
        assert!(modern_proof_key_ignored("IFD1:ThumbnailOffset"));
        assert!(!modern_proof_key_ignored("IFD1:ThumbnailImage"));
        assert!(!modern_proof_key_ignored("MakerNotes:ThumbnailOffset"));

        let idempotent_hash = crate::common_utils::calculate_blake3_hash(&media)?;
        merger.merge_xmp(&xmp, &media)?;
        assert_eq!(
            idempotent_hash,
            crate::common_utils::calculate_blake3_hash(&media)?,
            "reapplying the same native XMP must be an idempotent no-op"
        );
        Ok(())
    }

    #[test]
    fn modern_webp_xmp_merge_preserves_archival_chunks() -> Result<()> {
        if !ExiftoolBuilder::check_available() {
            return Ok(());
        }
        let temp_dir = TempDir::new().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let media = temp_dir.path().join("fixture.webp");
        let xmp = temp_dir.path().join("fixture.xmp");
        image::RgbImage::from_fn(24, 16, |x, y| {
            image::Rgb([
                (x * 7 + y * 3).to_le_bytes()[0],
                (x * 5 + y * 11).to_le_bytes()[0],
                (x * 13 + y * 2).to_le_bytes()[0],
            ])
        })
        .save(&media)?;
        fs::write(
            &xmp,
            br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:exif="http://ns.adobe.com/exif/1.0/" xmlns:mfb="https://example.invalid/synthetic/"><dc:description><rdf:Alt><rdf:li xml:lang="x-default">WebP archive proof</rdf:li></rdf:Alt></dc:description><exif:GPSAltitude>123456789/1234567</exif:GPSAltitude><exif:GPSSpeed>0.0</exif:GPSSpeed><exif:GPSImgDirection>123456789/1234567</exif:GPSImgDirection><exif:GPSLatitude>0,0.123456789N</exif:GPSLatitude><exif:GPSLatitudeRef>N</exif:GPSLatitudeRef><exif:GPSLongitude>0,0.123456789E</exif:GPSLongitude><exif:GPSLongitudeRef>E</exif:GPSLongitudeRef><mfb:OpaqueValue>123456789/1234567</mfb:OpaqueValue></rdf:Description></rdf:RDF></x:xmpmeta>"#,
        )?;

        let before = crate::image_formats::webp::archival_feature_hash(&media)?;
        XmpMerger::new(Config::default()).merge_xmp(&xmp, &media)?;
        assert_eq!(
            crate::image_formats::webp::archival_feature_hash(&media)?,
            before,
            "native WebP XMP merge changed a non-XMP archival chunk"
        );
        let packet = ExiftoolBuilder::new()
            .arg("-b")
            .arg("-a")
            .arg("-XMP")
            .input(&media)
            .build()
            .output()?;
        anyhow::ensure!(packet.status.success(), "XMP packet readback failed");
        let xml = fs::read(&xmp)?;
        assert_eq!(
            packet
                .stdout
                .windows(xml.len())
                .filter(|bytes| *bytes == xml)
                .count(),
            1,
            "the original XML must survive the standard xpacket wrapper verbatim"
        );
        let committed = fs::read(&media)?;
        XmpMerger::new(Config::default()).merge_xmp(&xmp, &media)?;
        assert_eq!(
            fs::read(&media)?,
            committed,
            "exact packet reuse must be idempotent"
        );
        let seeded = ExiftoolBuilder::new()
            .arg("-XMP-dc:Title=existing embedded")
            .overwrite_original()
            .input(&media)
            .build()
            .output()?;
        anyhow::ensure!(seeded.status.success(), "failed to seed existing XMP");
        XmpMerger::new(Config::default()).merge_xmp(&xmp, &media)?;
        let title = ExiftoolBuilder::new()
            .arg("-s3")
            .arg("-XMP-dc:Title")
            .input(&media)
            .build()
            .output()?;
        anyhow::ensure!(title.status.success(), "existing XMP readback failed");
        assert_eq!(String::from_utf8(title.stdout)?.trim(), "existing embedded");
        let committed = fs::read(&media)?;
        XmpMerger::new(Config::default()).merge_xmp(&xmp, &media)?;
        assert_eq!(
            fs::read(&media)?,
            committed,
            "partial XMP overlay must be idempotent"
        );
        Ok(())
    }

    #[test]
    fn modern_heic_xmp_merge_preserves_relocated_thumbnail() -> Result<()> {
        let Some(encoder) = crate::common_utils::resolve_tool_path("heif-enc") else {
            eprintln!("heif-enc unavailable for synthetic HEIC thumbnail regression");
            return Ok(());
        };
        if !ExiftoolBuilder::check_available() {
            return Ok(());
        }
        let temp_dir = TempDir::new()?;
        let png = temp_dir.path().join("fixture.png");
        let media = temp_dir.path().join("fixture.heic");
        let original = temp_dir.path().join("original.heic");
        let thumbnail = temp_dir.path().join("thumbnail.jpg");
        let xmp = temp_dir.path().join("fixture.xmp");
        image::RgbImage::from_pixel(24, 16, image::Rgb([37, 61, 83])).save(&png)?;
        image::RgbImage::from_pixel(8, 8, image::Rgb([19, 41, 73])).save(&thumbnail)?;
        let encoding_result = std::process::Command::new(encoder)
            .args(["-q", "80", "-o"])
            .arg(&media)
            .arg(&png)
            .output()?;
        anyhow::ensure!(
            encoding_result.status.success(),
            "synthetic HEIC encoding failed"
        );
        let seeded = ExiftoolBuilder::new()
            .arg(format!("-ThumbnailImage<={}", thumbnail.display()))
            .overwrite_original()
            .input(&media)
            .build()
            .output()?;
        anyhow::ensure!(seeded.status.success(), "HEIC thumbnail seeding failed");
        fs::copy(&media, &original)?;
        fs::write(
            &xmp,
            br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/" dc:description="synthetic HEIC thumbnail proof"/></rdf:RDF></x:xmpmeta>"#,
        )?;
        XmpMerger::new(Config::default()).merge_xmp(&xmp, &media)?;
        crate::metadata::verify_output_embedded_metadata_with_explicit_xmp(
            &original, &xmp, &media,
        )?;
        image::RgbImage::from_pixel(8, 8, image::Rgb([83, 61, 37])).save(&thumbnail)?;
        let altered = ExiftoolBuilder::new()
            .arg(format!("-ThumbnailImage<={}", thumbnail.display()))
            .overwrite_original()
            .input(&media)
            .build()
            .output()?;
        anyhow::ensure!(altered.status.success(), "thumbnail mutation setup failed");
        assert!(
            crate::metadata::verify_output_embedded_metadata_with_explicit_xmp(
                &original, &xmp, &media,
            )
            .is_err(),
            "changed thumbnail bytes must not pass as an offset-only relocation"
        );
        Ok(())
    }

    #[test]
    fn hdr_gain_map_survives_xmp_merge_and_meme_metadata_clear() -> Result<()> {
        for tool in ["avifgainmaputil", "avifdec", "exiftool"] {
            if crate::common_utils::resolve_tool_path(tool).is_none() {
                eprintln!("Skipping AVIF HDR archive matrix: {tool} is unavailable");
                return Ok(());
            }
        }

        let temp = TempDir::new()?;
        let media = temp.path().join("synthetic-hdr-gain-map.avif");
        let sidecar = temp.path().join("synthetic-hdr-gain-map.xmp");
        write_synthetic_hdr_gain_map_avif(temp.path(), &media)?;

        let gain_map_before = gain_map_metadata(&media)?;
        anyhow::ensure!(
            gain_map_before.contains("Alternate headroom: 4"),
            "fixture is not an HDR gain-map AVIF: {gain_map_before}"
        );
        let feature_hash_before = crate::image::fast_img::avif_codec_feature_hash(&media)?;
        let image_hash_before = crate::image::fast_img::image_data_sha256(&media)?;

        let initial_metadata = crate::ExiftoolBuilder::new()
            .arg("-XMP-dc:Title=MFB synthetic HDR original")
            .arg("-EXIF:ImageDescription=MFB synthetic HDR EXIF")
            .overwrite_original()
            .input(&media)
            .build()
            .output()?;
        anyhow::ensure!(
            initial_metadata.status.success(),
            "failed to seed synthetic AVIF metadata: {}",
            String::from_utf8_lossy(&initial_metadata.stderr)
        );
        assert_eq!(
            crate::image::fast_img::image_data_sha256(&media)?,
            image_hash_before,
            "seeding description metadata changed the AV1 primary image"
        );
        assert_eq!(
            crate::image::fast_img::avif_codec_feature_hash(&media)?,
            feature_hash_before,
            "seeding description metadata changed HDR/gain-map features"
        );

        fs::write(
            &sidecar,
            br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:description><rdf:Alt><rdf:li xml:lang="x-default">MFB synthetic HDR sidecar</rdf:li></rdf:Alt></dc:description></rdf:Description></rdf:RDF></x:xmpmeta>"#,
        )?;
        let before = XmpMerger::capture_modern_container_proof(
            &media,
            crate::image::format_detect::FormatKind::Avif,
        )?;
        XmpMerger::new(Config::default()).merge_xmp(&sidecar, &media)?;
        let after = XmpMerger::capture_modern_container_proof(
            &media,
            crate::image::format_detect::FormatKind::Avif,
        )?;

        assert_eq!(after.image_data_hash, before.image_data_hash);
        assert_eq!(after.codec_feature_hash, before.codec_feature_hash);
        assert_eq!(after.stable_metadata_hash, before.stable_metadata_hash);
        assert_eq!(gain_map_metadata(&media)?, gain_map_before);
        assert!(
            sidecar.is_file(),
            "archive merge must retain the source sidecar"
        );

        let readback = crate::ExiftoolBuilder::new()
            .arg("-s3")
            .arg("-XMP-dc:Title")
            .arg("-XMP-dc:Description")
            .arg("-EXIF:ImageDescription")
            .input(&media)
            .build()
            .output()?;
        anyhow::ensure!(
            readback.status.success(),
            "AVIF metadata readback failed: {}",
            String::from_utf8_lossy(&readback.stderr)
        );
        let readback = String::from_utf8(readback.stdout)?;
        for expected in [
            "MFB synthetic HDR original",
            "MFB synthetic HDR sidecar",
            "MFB synthetic HDR EXIF",
        ] {
            assert!(
                readback.contains(expected),
                "AVIF archive merge lost {expected:?}: {readback}"
            );
        }

        let source_hash = crate::common_utils::calculate_blake3_hash(&media)?;
        let sanitized = temp.path().join("synthetic-hdr-sanitized.avif");
        crate::image::fast_img::prepare_existing_avif_meme_candidate(
            &media,
            &sanitized,
            crate::infra::runtime_config::AvifMetadataPolicy::Clear,
        )?;
        assert_eq!(
            crate::common_utils::calculate_blake3_hash(&media)?,
            source_hash,
            "Meme Mode staging changed the source AVIF"
        );
        assert_eq!(
            crate::image::fast_img::image_data_sha256(&sanitized)?,
            image_hash_before,
            "Meme Mode metadata clear changed the AV1 primary image"
        );
        assert_eq!(
            crate::image::fast_img::avif_codec_feature_hash(&sanitized)?,
            after
                .codec_feature_hash
                .ok_or_else(|| anyhow::anyhow!("missing AVIF codec feature proof"))?,
            "Meme Mode metadata clear changed HDR/gain-map features"
        );
        assert_eq!(gain_map_metadata(&sanitized)?, gain_map_before);
        crate::metadata::verify_output_embedded_metadata(
            &media,
            &sanitized,
            crate::metadata::MetadataOutputPolicy::Clear,
        )?;
        Ok(())
    }

    #[test]
    fn embedded_provenance_blocks_rewrite_without_matching_a_title() -> Result<()> {
        use crate::format_detect::FormatKind;
        use crate::metadata::rewrite_references_manifest;
        use std::io::Write;
        let root = TempDir::new()?;
        let png = root.path().join("scan.png");
        let webp = root.path().join("scan.webp");
        let declaration = br#"<x xmlns:p="http://purl.org/dc/terms/" p:provenance="ref"/>"#;
        let title = br#"<x title="provenance"/>"#;
        for (packet, expected) in [(title.as_slice(), false), (declaration.as_slice(), true)] {
            let mut stream =
                flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
            stream.write_all(packet)?;
            let mut text = b"iTXtXML:com.adobe.xmp\0\x01\0\0\0".to_vec();
            text.extend(stream.finish()?);
            let mut data = b"\x89PNG\r\n\x1a\n".to_vec();
            for chunk in [b"sTER\x00".as_slice(), &text, b"IEND"] {
                data.extend(u32::try_from(chunk.len() - 4)?.to_be_bytes());
                data.extend(chunk);
                data.extend(crc32fast::hash(chunk).to_be_bytes());
            }
            fs::write(&png, data)?;
            assert_eq!(
                rewrite_references_manifest(&png, FormatKind::Png)?,
                expected
            );

            let mut data = crate::image_formats::webp::synthetic_two_frame_animated_webp_for_test();
            data.extend(b"XMP ");
            data.extend(u32::try_from(packet.len())?.to_le_bytes());
            data.extend(packet);
            if packet.len() % 2 == 1 {
                data.push(0);
            }
            let size = u32::try_from(data.len() - 8)?;
            data[4..8].copy_from_slice(&size.to_le_bytes());
            fs::write(&webp, data)?;
            assert_eq!(
                protected_container_reason(&webp, FormatKind::WebP)?.is_some(),
                expected
            );
        }
        Ok(())
    }

    #[test]
    fn embedded_provenance_cannot_hide_under_later_jxl_overlays() -> Result<()> {
        use crate::format_detect::FormatKind;
        use crate::metadata::rewrite_references_manifest;
        let root = TempDir::new()?;
        let path = root.path().join("scan.jxl");
        let xml = br#"<x xmlns:p="http://purl.org/dc/terms/" p:provenance="ref"/>"#;
        // A complete Brotli uncompressed meta-block and final empty block.
        let compressed = [b"brobxml \x0f\x1d\x80".as_slice(), xml, b"\x03"].concat();
        let plain = [b"xml ".as_slice(), xml].concat();
        for first in [plain.as_slice(), &compressed, b"xml <x/>", b"brobjumb\x00"] {
            let mut bytes = crate::constants::JXL_CONTAINER_MAGIC.to_vec();
            for body in [
                b"jxlc\xff\x0a".as_slice(),
                first,
                b"xml <x title='provenance'/>",
            ] {
                bytes.extend(u32::try_from(body.len() + 4)?.to_be_bytes());
                bytes.extend(body);
            }
            fs::write(&path, &bytes)?;
            let probe = rewrite_references_manifest(&path, FormatKind::Jxl);
            if first == b"xml <x/>" {
                assert!(!probe?);
            } else if first == b"brobjumb\x00" {
                assert!(protected_container_reason(&path, FormatKind::Jxl)?.is_some());
                assert!(probe.is_err());
            } else {
                assert!(probe.is_err_and(|e| e.to_string().contains("provenance")));
            }
            assert_eq!(fs::read(&path)?, bytes);
        }
        Ok(())
    }

    #[test]
    fn xmp_protection_follows_real_inter_scan_jpeg_markers() -> Result<()> {
        let root = TempDir::new()?;
        let file = root.path().join("progressive.jpg");
        // Stuffed bytes, a restart and marker fill must not end the scan.
        let scan = b"\xff\xd8\xff\xda\0\x02\x22\xff\0\xeb\xff\xd0\x11\xff";
        let packet = br#"<x xmlns:p="http://purl.org/dc/terms/" p:provenance="ref"/>"#;
        let payload = [b"http://ns.adobe.com/xap/1.0/\0".as_slice(), packet].concat();
        for (tag, protected) in [(0xE1, true), (0xEB, true), (0xFE, false)] {
            let mut data = scan.to_vec();
            data.extend([0xFF, tag]);
            data.extend(u16::try_from(payload.len() + 2)?.to_be_bytes());
            data.extend(&payload);
            data.extend([0xFF, 0xDA, 0, 2, 0x21, 0xFF, 0xD9]);
            fs::write(&file, data)?;
            assert_eq!(jpeg_has_protected_metadata(&file, false)?, protected);
        }
        fs::write(&file, scan)?;
        assert!(jpeg_has_protected_metadata(&file, false).is_err());
        Ok(())
    }

    #[test]
    fn protected_container_markers_block_generic_metadata_rewrite() {
        use crate::image::format_detect::FormatKind;

        let temp_dir = TempDir::new().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let jpeg = temp_dir.path().join("signed.jpg");
        let png = temp_dir.path().join("signed.png");
        let jxl = temp_dir.path().join("signed.jxl");
        let avif = temp_dir.path().join("signed.avif");
        let webp = temp_dir.path().join("signed.webp");
        let tiff = temp_dir.path().join("signed.tiff");
        let big_tiff = temp_dir.path().join("signed-bigtiff.tiff");
        let gif = temp_dir.path().join("signed.gif");
        fs::write(&jpeg, [0xFF, 0xD8, 0xFF, 0xEB, 0x00, 0x02, 0xFF, 0xD9])
            .unwrap_or_else(|error| panic!("JPEG fixture: {error}"));
        let mut png_bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        png_bytes.extend_from_slice(&0_u32.to_be_bytes());
        png_bytes.extend_from_slice(b"caBX");
        png_bytes.extend_from_slice(&0_u32.to_be_bytes());
        fs::write(&png, png_bytes).unwrap_or_else(|error| panic!("PNG fixture: {error}"));

        let mut jxl_bytes = crate::constants::JXL_CONTAINER_MAGIC.to_vec();
        jxl_bytes.extend_from_slice(&8_u32.to_be_bytes());
        jxl_bytes.extend_from_slice(b"jumb");
        fs::write(&jxl, jxl_bytes).unwrap_or_else(|error| panic!("JXL fixture: {error}"));

        let mut avif_bytes = 20_u32.to_be_bytes().to_vec();
        avif_bytes.extend_from_slice(b"ftypavif\0\0\0\0avif");
        avif_bytes.extend_from_slice(&24_u32.to_be_bytes());
        avif_bytes.extend_from_slice(b"uuid");
        avif_bytes.extend_from_slice(&C2PA_BMFF_UUID);
        fs::write(&avif, avif_bytes).unwrap_or_else(|error| panic!("AVIF fixture: {error}"));

        let mut webp_bytes = b"RIFF".to_vec();
        webp_bytes.extend_from_slice(&12_u32.to_le_bytes());
        webp_bytes.extend_from_slice(b"WEBPC2PA\0\0\0\0");
        fs::write(&webp, webp_bytes).unwrap_or_else(|error| panic!("WebP fixture: {error}"));

        let mut tiff_bytes = b"II*\0\x08\0\0\0\x01\0".to_vec();
        tiff_bytes.extend_from_slice(&0xCD41_u16.to_le_bytes());
        tiff_bytes.extend_from_slice(&7_u16.to_le_bytes());
        tiff_bytes.extend_from_slice(&0_u32.to_le_bytes());
        tiff_bytes.extend_from_slice(&0_u32.to_le_bytes());
        tiff_bytes.extend_from_slice(&0_u32.to_le_bytes());
        fs::write(&tiff, tiff_bytes).unwrap_or_else(|error| panic!("TIFF fixture: {error}"));

        let mut big_tiff_bytes = b"II+\0\x08\0\0\0\x10\0\0\0\0\0\0\0".to_vec();
        big_tiff_bytes.extend_from_slice(&1_u64.to_le_bytes());
        big_tiff_bytes.extend_from_slice(&0xCD41_u16.to_le_bytes());
        big_tiff_bytes.extend_from_slice(&7_u16.to_le_bytes());
        big_tiff_bytes.extend_from_slice(&0_u64.to_le_bytes());
        big_tiff_bytes.extend_from_slice(&0_u64.to_le_bytes());
        big_tiff_bytes.extend_from_slice(&0_u64.to_le_bytes());
        fs::write(&big_tiff, big_tiff_bytes)
            .unwrap_or_else(|error| panic!("BigTIFF fixture: {error}"));

        fs::write(&gif, b"GIF89a\x21\xFF\x0BC2PA_GIF\x01\x00\x00")
            .unwrap_or_else(|error| panic!("GIF fixture: {error}"));

        assert!(jpeg_has_protected_metadata(&jpeg, false).unwrap_or(false));
        assert!(png_has_c2pa_chunk(&png).unwrap_or(false));
        for (path, format) in [
            (&jxl, FormatKind::Jxl),
            (&avif, FormatKind::Avif),
            (&webp, FormatKind::WebP),
            (&tiff, FormatKind::Tiff),
            (&big_tiff, FormatKind::Tiff),
            (&gif, FormatKind::Gif),
        ] {
            assert!(
                protected_container_reason(path, format)
                    .unwrap_or_else(|error| panic!("protected marker probe: {error}"))
                    .is_some(),
                "{format:?} C2PA/JUMBF marker must block metadata rewriting"
            );
        }
    }

    #[test]
    fn xmp_policy_refusal_is_file_local_but_io_and_unverified_probes_stay_fatal() -> Result<()> {
        use crate::{BatchErrorMode, UnifiedError, metadata::merge_xmp_sidecar_into_dest};
        let dir = TempDir::new()?;
        let source = dir.path().join("source.jpg");
        let sidecar = source.with_extension("xmp");
        let staged = dir.path().join("candidate.jpg");
        let protected = [0xff, 0xd8, 0xff, 0xeb, 0, 2, 0xff, 0xd9];
        fs::write(&source, protected)?;
        fs::write(&sidecar, b"<x:xmpmeta xmlns:x='adobe:ns:meta/'/>")?;
        let refusal = || -> anyhow::Error {
            let error = merge_xmp_sidecar_into_dest(&source, &staged)
                .expect_err("unsafe rewrite must not proceed");
            UnifiedError::from(error).into()
        };
        assert!(BatchErrorMode::LogAndContinue.should_abort_error(&refusal()));
        fs::write(&staged, [0xff, 0xd8, 0xff, 0xeb, 0, 1])?;
        assert!(BatchErrorMode::LogAndContinue.should_abort_error(&refusal()));
        fs::write(&staged, protected)?;
        let err = refusal();
        assert!(!BatchErrorMode::LogAndContinue.should_abort_error(&err));
        assert!(BatchErrorMode::FailFast.should_abort_error(&err));
        assert_eq!(fs::read(staged)?, protected);
        assert_eq!(fs::read(source)?, protected);
        assert!(sidecar.is_file());
        Ok(())
    }

    #[test]
    fn test_find_xmp_files() {
        let temp_dir = TempDir::new().unwrap_or_else(|_| panic!("error"));
        let xmp1 = temp_dir.path().join("photo1.xmp");
        let xmp2 = temp_dir.path().join("photo2.jpg.xmp");
        let jpg = temp_dir.path().join("photo1.jpg");

        fs::write(&xmp1, "").unwrap_or_else(|_| panic!("error"));
        fs::write(&xmp2, "").unwrap_or_else(|_| panic!("error"));
        fs::write(&jpg, "").unwrap_or_else(|_| panic!("error"));

        let merger = XmpMerger::new(Config::default());
        let xmp_files = merger
            .find_xmp_files(temp_dir.path())
            .unwrap_or_else(|_| panic!("error"));

        assert_eq!(xmp_files.len(), 2);
    }

    #[test]
    fn xmp_match_requires_one_adjacent_owner_in_both_directions() -> Result<()> {
        let dir = TempDir::new()?;
        let root = dir.path();
        let media = root.join("Café.01 original.jpg");
        let stem = root.join("CAFE\u{301}.01 Original.XmP");
        let compound = root.join("café.01 ORIGINAL.JPG.xmp");
        let merger = XmpMerger::new(Config::default());
        fs::write(&media, [])?;
        for sidecar in [&compound, &stem] {
            fs::write(sidecar, [])?;
            assert_eq!(merger.find_media_file(sidecar)?.0.as_ref(), Some(&media));
            fs::remove_file(sidecar)?;
        }
        fs::write(&stem, [])?;
        fs::write(&compound, [])?;
        assert!(merger.find_media_file(&stem).is_err());
        fs::remove_file(compound)?;
        fs::write(root.join("café.01 original.NEF"), [])?;
        assert!(merger.find_media_file(&stem).is_err());
        let unrelated = root.join("Café01original.xmp");
        fs::write(&unrelated, [])?;
        assert!(merger.find_media_file(&unrelated)?.0.is_none());
        Ok(())
    }

    #[test]
    fn test_raw_format_match() {
        let temp_dir = TempDir::new().unwrap_or_else(|_| panic!("error"));
        let raw = temp_dir.path().join("DSC_0001.NEF");
        let xmp = temp_dir.path().join("DSC_0001.xmp");

        fs::write(&raw, "fake raw").unwrap_or_else(|_| panic!("error"));
        fs::write(&xmp, "fake xmp").unwrap_or_else(|_| panic!("error"));

        let merger = XmpMerger::new(Config::default());
        let (result, strategy) = merger
            .find_media_file(&xmp)
            .unwrap_or_else(|_| panic!("error"));

        assert!(result.is_some());
        assert!(strategy == "same_name" || strategy == "case_insensitive");
    }

    #[test]
    fn test_merge_xmp_mismatch_fallback() {
        if !crate::test_ci_contract::exiftool_available_or_ci_panic() {
            return;
        }

        let temp_dir = TempDir::new().unwrap_or_else(|_| panic!("error"));
        let jpg_path = temp_dir.path().join("mismatch.jpg");
        let xmp_path = temp_dir.path().join("mismatch.xmp");

        let png_data = [
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00,
            0x00, 0x90, 0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08,
            0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D,
            0xB0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        fs::write(&jpg_path, png_data).unwrap_or_else(|_| panic!("error"));

        let xmp_content = r"<?xpacket begin='﻿' id='W5M0MpCehiHzreSzNTczkc9d'?>
<x:xmpmeta xmlns:x='adobe:ns:meta/' x:xmptk='Image::ExifTool 12.00'>
<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>
 <rdf:Description rdf:about=''
  xmlns:dc='http://purl.org/dc/elements/1.1/'>
  <dc:Description>
   <rdf:Alt>
    <rdf:li xml:lang='x-default'>Test Description</rdf:li>
   </rdf:Alt>
  </dc:Description>
 </rdf:Description>
</rdf:RDF>
</x:xmpmeta>
<?xpacket end='w'?>";
        fs::write(&xmp_path, xmp_content).unwrap_or_else(|_| panic!("error"));

        let config = Config {
            log_level: LogLevel::Verbose,
            ..Default::default()
        };
        let merger = XmpMerger::new(config);

        let result = merger.merge_xmp(&xmp_path, &jpg_path);

        if let Err(e) = &result {
            crate::media_conversion_gate::delivery_metadata_batch_audit(
                "delivery_metadata_xmp",
                format!("Merge failed with error: {e}"),
            );
        }
        assert!(result.is_ok(), "XMP merge failed for mismatched extension");

        assert!(jpg_path.exists());
        assert!(!jpg_path.with_extension("png").exists());
    }

    #[test]
    fn xmp_lookup_ignores_directory_candidate() {
        let temp_dir = TempDir::new().unwrap_or_else(|_| panic!("error"));
        let xmp_path = temp_dir.path().join("photo.xmp");
        let dir_candidate = temp_dir.path().join("photo.jpg");

        fs::write(&xmp_path, "fake xmp").unwrap_or_else(|_| panic!("error"));
        fs::create_dir(&dir_candidate).unwrap_or_else(|_| panic!("error"));

        let merger = XmpMerger::new(Config::default());
        assert!(
            merger
                .find_media_file(&xmp_path)
                .expect("safe scan")
                .0
                .is_none()
        );
    }

    #[test]
    fn copied_file_xmp_refuses_invalid_or_ambiguous_candidates_without_mutation() {
        for ambiguous in [false, true] {
            let temp_dir = TempDir::new().expect("candidate root");
            let input = temp_dir.path().join("photo.jpg");
            let dest = temp_dir.path().join("copy.jpg");
            let sidecar = temp_dir.path().join("photo.xmp");
            let compound = temp_dir.path().join("photo.jpg.xmp");
            fs::write(&input, b"original source").expect("source bytes");
            fs::write(&dest, b"previous destination").expect("destination bytes");
            if ambiguous {
                fs::write(&sidecar, b"first sidecar").expect("first candidate");
                fs::write(&compound, b"conflicting sidecar").expect("second candidate");
            } else {
                fs::create_dir(&sidecar).expect("non-regular candidate");
            }

            let error = merge_xmp_for_copied_file(&input, &dest)
                .expect_err("uncertain XMP discovery must be refused before merging");
            assert!(
                error.to_string().contains(if ambiguous {
                    "ambiguous XMP"
                } else {
                    "regular"
                }),
                "{error}"
            );
            assert_eq!(fs::read(&input).unwrap(), b"original source");
            assert_eq!(fs::read(&dest).unwrap(), b"previous destination");
            if ambiguous {
                assert_eq!(fs::read(&sidecar).unwrap(), b"first sidecar");
                assert_eq!(fs::read(&compound).unwrap(), b"conflicting sidecar");
            } else {
                assert!(sidecar.is_dir());
            }
        }
    }

    #[test]
    fn copied_file_xmp_keeps_unique_sidecar_merge_and_payload_proof() -> Result<()> {
        if !crate::test_ci_contract::exiftool_available_or_ci_panic() {
            return Ok(());
        }
        let root = TempDir::new()?;
        let input = root.path().join("photo.jpg");
        let dest = root.path().join("copy.jpg");
        let sidecar = root.path().join("photo.jpg.xmp");
        image::RgbImage::from_pixel(4, 3, image::Rgb([18, 52, 86])).save(&input)?;
        fs::copy(&input, &dest)?;
        let original = fs::read(&input)?;
        let xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:description><rdf:Alt><rdf:li xml:lang="x-default">unique copied sidecar</rdf:li></rdf:Alt></dc:description></rdf:Description></rdf:RDF></x:xmpmeta>"#;
        fs::write(&sidecar, xmp)?;
        let before = XmpMerger::capture_modern_container_proof(
            &dest,
            crate::image::format_detect::FormatKind::Jpeg,
        )?;

        assert!(merge_xmp_for_copied_file(&input, &dest)?);

        let after = XmpMerger::capture_modern_container_proof(
            &dest,
            crate::image::format_detect::FormatKind::Jpeg,
        )?;
        assert_eq!(after.image_data_hash, before.image_data_hash);
        assert_eq!(after.payload_size, before.payload_size);
        assert_eq!(after.codec_feature_hash, before.codec_feature_hash);
        assert!(after.has_xmp);
        crate::metadata::verify_output_embedded_metadata_with_explicit_xmp(
            &input, &sidecar, &dest,
        )?;
        assert_eq!(fs::read(&input)?, original);
        assert_eq!(fs::read(&sidecar)?, xmp);
        Ok(())
    }

    #[test]
    fn copied_file_xmp_pairing_proof_fails_before_publication() -> Result<()> {
        if !crate::test_ci_contract::exiftool_available_or_ci_panic() {
            return Ok(());
        }
        let root = TempDir::new()?;
        let input = root.path().join("photo.jpg");
        let dest = root.path().join("copy.jpg");
        let sidecar = root.path().join("photo.jpg.xmp");
        image::RgbImage::from_pixel(4, 3, image::Rgb([18, 52, 86])).save(&input)?;
        fs::copy(&input, &dest)?;
        let result = ExiftoolBuilder::new()
            .overwrite_original()
            .arg("-IFD0:Artist=required paired-source artist")
            .input(&input)
            .build()
            .output()?;
        ensure!(
            result.status.success(),
            "failed to prepare synthetic Artist tag"
        );
        let xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:description><rdf:Alt><rdf:li xml:lang="x-default">valid overlay</rdf:li></rdf:Alt></dc:description></rdf:Description></rdf:RDF></x:xmpmeta>"#;
        fs::write(&sidecar, xmp)?;
        let input_before = fs::read(&input)?;
        let destination_before = fs::read(&dest)?;
        let names = || -> std::io::Result<Vec<std::ffi::OsString>> {
            let mut entries = fs::read_dir(root.path())?
                .map(|entry| entry.map(|entry| entry.file_name()))
                .collect::<std::io::Result<Vec<_>>>()?;
            entries.sort();
            Ok(entries)
        };
        let names_before = names()?;

        let error = merge_xmp_for_copied_file(&input, &dest)
            .expect_err("the valid overlay cannot substitute for missing paired-source metadata");

        assert!(error.to_string().contains("Artist"), "{error}");
        assert_eq!(fs::read(&dest)?, destination_before);
        assert_eq!(fs::read(&input)?, input_before);
        assert_eq!(fs::read(&sidecar)?, xmp);
        assert_eq!(
            names()?,
            names_before,
            "failed staging must leave no residue"
        );
        Ok(())
    }

    #[test]
    fn malformed_or_empty_sidecars_fail_before_external_writes() -> Result<()> {
        let temp_dir = TempDir::new()?;
        let path = temp_dir.path().join("malformed.xmp");
        for data in ["", "<x:xmpmeta><rdf:Description></x:xmpmeta>"] {
            fs::write(&path, data)?;
            assert!(crate::metadata::validate_xmp_sidecar(&path).is_err());
        }
        Ok(())
    }

    #[test]
    fn raw_jxl_xmp_merge_is_rejected_without_mutating_bytes() {
        let temp_dir = TempDir::new().unwrap_or_else(|_| panic!("error"));
        let jxl_path = temp_dir.path().join("raw.jxl");
        let xmp_path = temp_dir.path().join("raw.xmp");
        let original = vec![0xFF, 0x0A, 0x01, 0x02, 0x03];
        fs::write(&jxl_path, &original).unwrap_or_else(|_| panic!("error"));
        fs::write(&xmp_path, b"<x:xmpmeta xmlns:x='adobe:ns:meta/'/>")
            .unwrap_or_else(|_| panic!("error"));

        let error = XmpMerger::new(Config::default())
            .merge_xmp(&xmp_path, &jxl_path)
            .expect_err("raw JXL must not enter a rewriting metadata path");
        assert!(error.to_string().contains("raw JPEG XL codestream"));
        assert_eq!(
            fs::read(&jxl_path).unwrap_or_else(|_| panic!("error")),
            original
        );
    }
}

#[cfg(test)]
mod xmp_jxl_apple_compat_contract {
    include!("../../tests/internal/xmp_jxl_apple_compat_contract.rs");
}
