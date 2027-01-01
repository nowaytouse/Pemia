//! `ExifTool` wrapper for internal metadata preservation
//!
//! Performance optimizations:
//! - Cached exiftool availability check
//! - Minimal argument set for common cases
//! - Fast path for same-format conversions
//!
//! Special handling for video metadata:
//! - `QuickTime` Create Date / Modify Date needs to be inferred from source
//!   file dates.
//! - When converting image formats like GIF/PNG to video, source files lack
//!   `QuickTime` metadata.
//! - `QuickTime` dates need to be set from XMP:DateCreated or file modification
//!   time.

use crate::builder_base::ToolBuilder;
use std::io;
use std::path::Path;
use std::process::Output;
use std::sync::OnceLock;

static EXIFTOOL_AVAILABLE: OnceLock<bool> = OnceLock::new();

const QUICKTIME_CONTAINER_DATE_TAGS: &[&str] = &[
    "QuickTime:CreateDate",
    "QuickTime:ModifyDate",
    "QuickTime:TrackCreateDate",
    "QuickTime:TrackModifyDate",
    "QuickTime:MediaCreateDate",
    "QuickTime:MediaModifyDate",
];

fn is_exiftool_available() -> bool {
    *EXIFTOOL_AVAILABLE.get_or_init(crate::ExiftoolBuilder::check_available)
}

fn audit_exiftool_output(context: &str, output: &Output) {
    crate::infra::logging::log_captured_process_output(
        context,
        output.status,
        &String::from_utf8_lossy(&output.stdout),
        &String::from_utf8_lossy(&output.stderr),
    );
}

fn exiftool_failure(context: &str, output: &Output) -> io::Error {
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let diagnostic = crate::infra::logging::combined_tool_output(&stdout, &stderr);
    io::Error::other(format!(
        "{context} failed with {}: {}",
        output.status,
        if diagnostic.is_empty() {
            "no diagnostic output"
        } else {
            diagnostic.as_str()
        }
    ))
}

// Deleted redundant and bug-prone local magick_path implementation.
// Use crate::path_safety::magick_safe_path instead.

fn is_video_file(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        let ext = e.to_lowercase();
        crate::SUPPORTED_VIDEO_EXTENSIONS.contains(&ext.as_str())
            && !crate::SUPPORTED_IMAGE_EXTENSIONS.contains(&ext.as_str())
    })
}

fn get_best_date_from_source(src: &Path) -> io::Result<Option<String>> {
    let mut builder = crate::ExiftoolBuilder::new();
    builder
        .arg("-s3")
        .arg("-d")
        .arg("%Y:%m:%d %H:%M:%S")
        .arg("-XMP-photoshop:DateCreated")
        .arg("-XMP-xmp:CreateDate")
        .arg("-EXIF:DateTimeOriginal")
        .arg("-EXIF:CreateDate")
        .input(src);

    let output = match builder.file_command()?.output() {
        Ok(out) => out,
        Err(e) => {
            crate::media_conversion_gate::delivery_metadata_path_audit(
                "delivery_metadata",
                src,
                format!(
                    "Metadata Audit: Failed to extract or normalize date tags from {src_display}: \
                     {e}",
                    src_display = src.display(),
                ),
            );
            return Err(io::Error::new(
                e.kind(),
                format!(
                    "Failed to extract or normalize date tags from {}: {e}",
                    src.display()
                ),
            ));
        }
    };

    audit_exiftool_output("exiftool metadata date probe", &output);
    if !output.status.success()
        && !super::delivery_policy::exiftool_output_indicates_no_source_tags(&output)
    {
        return Err(exiftool_failure("ExifTool metadata date probe", &output));
    }

    let stdout = String::from_utf8_lossy(&output.stdout);

    for line in stdout.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() && !trimmed.contains("0000:00:00") {
            return Ok(Some(trimmed.to_string()));
        }
    }

    match std::fs::metadata(src) {
        Ok(metadata) => match metadata.modified() {
            Ok(mtime) => {
                let datetime: chrono::DateTime<chrono::Local> = mtime.into();
                Ok(Some(datetime.format("%Y:%m:%d %H:%M:%S").to_string()))
            }
            Err(e) => {
                crate::media_conversion_gate::delivery_metadata_path_audit(
                    "delivery_metadata",
                    src,
                    format!(
                        "Metadata Audit: Failed to read source modification time for date \
                         fallback from {src_display}: {e}",
                        src_display = src.display(),
                    ),
                );
                Err(io::Error::new(
                    e.kind(),
                    format!(
                        "Failed to read source modification time for date fallback from {}: {e}",
                        src.display()
                    ),
                ))
            }
        },
        Err(e) => {
            crate::media_conversion_gate::delivery_metadata_path_audit(
                "delivery_metadata",
                src,
                format!(
                    "Metadata Audit: Failed to read source metadata for date fallback from \
                     {src_display}: {e}",
                    src_display = src.display(),
                ),
            );
            Err(io::Error::new(
                e.kind(),
                format!(
                    "Failed to read source metadata for date fallback from {}: {e}",
                    src.display()
                ),
            ))
        }
    }
}

/// Preserve internal metadata from source to destination.
///
/// # Errors
/// Returns an `io::Result` if preservation fails.
pub fn preserve_internal(src: &Path, dst: &Path) -> io::Result<()> {
    match preserve_internal_core(src, dst) {
        Ok(()) => Ok(()),
        Err(e) => {
            let err_str = e.to_string();
            if stderr_triggers_extension_fallback(&err_str) {
                crate::media_conversion_gate::delivery_metadata_batch_audit(
                    "delivery_metadata",
                    crate::infra::static_logs::messages::MSG_METADATA_FAIL.replace("{}", &err_str),
                );
                log_detail!(crate::infra::static_logs::messages::MSG_METADATA_FALLBACK_START);

                let hint = crate::extract_suggested_extension(&err_str);
                if let Some(ref h) = hint {
                    log_detail!(
                        crate::infra::static_logs::messages::MSG_METADATA_HINT.replace("{}", h)
                    );
                }

                match preserve_internal_fallback(src, dst, hint.as_deref()) {
                    Ok(()) => {
                        log_stat!(
                            crate::infra::static_logs::messages::LABEL_METADATA,
                            format!(
                                "Metadata Audit: Fallback strategy applied successfully for \
                                 {dst_display}",
                                dst_display = dst.display(),
                            )
                        );
                        return Ok(());
                    }
                    Err(fallback_err) => {
                        crate::media_conversion_gate::delivery_metadata_batch_audit(
                            "delivery_metadata",
                            crate::infra::static_logs::messages::MSG_METADATA_FALLBACK_FAIL
                                .replace("{}", &fallback_err.to_string()),
                        );
                    }
                }
            }
            Err(e)
        }
    }
}

pub(super) fn rehydrate_jxl_internal_metadata_without_orientation(
    src: &Path,
    dst: &Path,
) -> io::Result<()> {
    if !is_exiftool_available() {
        crate::media_conversion_gate::delivery_metadata_path_audit(
            "delivery_metadata_jxl_exif_rehydrate",
            dst,
            "ExifTool unavailable; cannot rehydrate JXL metadata after EXIF repair",
        );
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "ExifTool unavailable; JXL metadata rehydration was not performed",
        ));
    }

    let jxl_already_has_icc = crate::jxl_utils::verify_jxl_has_icc(dst).map_err(|err| {
        io::Error::other(format!(
            "JXL ICC probe failed before metadata rehydrate: {err}"
        ))
    })?;
    let mut builder = crate::ExiftoolBuilder::new();
    append_jxl_metadata_rehydrate_without_orientation_args(
        &mut builder,
        src,
        !jxl_already_has_icc,
    )?;
    builder.input(dst);

    let output = builder.file_command()?.output()?;
    audit_exiftool_output("exiftool JXL metadata rehydrate", &output);
    if output.status.success() {
        return Ok(());
    }
    if super::delivery_policy::exiftool_output_indicates_no_source_tags(&output) {
        crate::media_conversion_gate::delivery_metadata_batch_audit(
            "delivery_metadata_jxl_exif_rehydrate",
            crate::infra::static_logs::messages::MSG_METADATA_DELIVERY_SKIP_NO_SOURCE_EXIF,
        );
        return Ok(());
    }
    Err(exiftool_failure("JXL metadata rehydrate", &output))
}

// Neither a known suffix nor a dangling link establishes ownership.
fn require_free_metadata_path(path: &Path) -> io::Result<()> {
    match std::fs::symlink_metadata(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "Metadata work path is occupied. Check for an unfinished write before retrying.",
        )),
    }
}

fn preserve_internal_fallback(src: &Path, dst: &Path, hint_ext: Option<&str>) -> io::Result<()> {
    let detected_ext = if let Some(hint) = hint_ext {
        hint.to_string()
    } else {
        crate::common_utils::detect_real_extension(dst)
            .ok_or_else(|| {
                crate::media_conversion_gate::delivery_metadata_path_audit(
                    "delivery_metadata",
                    dst,
                    crate::infra::static_logs::messages::MSG_METADATA_FALLBACK_DETECT_FAIL
                        .replace("{}", &dst.display().to_string()),
                );
                io::Error::new(io::ErrorKind::InvalidData, "Cannot detect file content")
            })?
            .to_string()
    };

    let current_ext = crate::common_utils::get_extension_lowercase(dst);

    if detected_ext.eq_ignore_ascii_case(&current_ext) {
        return Err(io::Error::other(format!(
            "Extension matches content ({detected_ext}), fallback skipped"
        )));
    }

    log_detail!(format!(
        "Metadata Audit: Initiating forensic retagging ({label}) -> .{detected_ext}",
        label = crate::infra::static_logs::messages::LABEL_METADATA,
    ));

    let temp_path = dst.with_extension(&detected_ext);
    require_free_metadata_path(&temp_path)?;
    std::fs::rename(dst, &temp_path)?;

    let result = preserve_internal_core(src, &temp_path);

    require_free_metadata_path(dst)?;
    if let Err(e) = std::fs::rename(&temp_path, dst) {
        crate::media_conversion_gate::delivery_metadata_path_audit(
            "delivery_metadata",
            dst,
            format!(
                "Metadata Audit: Failed to restore original filename during recovery (from \
                 {temp_display} to {dst_display}): {e}",
                temp_display = temp_path.display(),
                dst_display = dst.display(),
            ),
        );
        if temp_path.exists() && require_free_metadata_path(dst).is_ok() {
            crate::log_info!(
                crate::infra::static_logs::messages::LABEL_METADATA,
                crate::infra::static_logs::messages::MSG_METADATA_EMERGENCY_RECOVERY
            );
            if matches!(std::fs::copy(&temp_path, dst).map(|_| ()), Ok(())) {
                crate::media_conversion_gate::delivery_remove_file_or_audit(
                    "metadata_emergency_temp",
                    &temp_path,
                );
                log_stat!(
                    crate::infra::static_logs::messages::LABEL_METADATA,
                    crate::infra::static_logs::messages::MSG_METADATA_EMERGENCY_SUCCESS
                );
            } else {
                crate::media_conversion_gate::delivery_metadata_path_audit(
                    "delivery_metadata",
                    &temp_path,
                    crate::infra::static_logs::messages::MSG_METADATA_EMERGENCY_FAIL
                        .replace("{}", &temp_path.display().to_string()),
                );
            }
        }
        return Err(e);
    }

    result
}

/// CONTRACT (iCloud / Apple compat on-demand nuclear repair, v8.2.2):
/// Output extensions eligible for `ImageMagick` + `exiftool -all=` structural
/// rebuild.
#[must_use]
fn is_nuclear_format_extension(ext: &str) -> bool {
    ext == "jxl" || ext == "jpg" || ext == "jpeg" || ext == "webp"
}

/// CONTRACT: `exiftool` stderr patterns that may trigger structural repair
/// after a failed first pass.
#[must_use]
fn stderr_triggers_structural_repair(stderr: &str) -> bool {
    stderr.contains("Error")
        || stderr.contains("corrupt")
        || stderr.contains("invalid")
        || stderr.contains("truncated")
        || stderr.contains("Not a valid")
}

/// CONTRACT: `preserve_internal` forensic extension fallback (lighter than
/// nuclear repair).
#[must_use]
fn stderr_triggers_extension_fallback(err: &str) -> bool {
    err.contains("Not a valid") || err.contains("looks more like")
}

/// CONTRACT: on-demand gate — nuclear repair runs only when every condition
/// holds.
#[must_use]
fn should_run_structural_repair(
    apple_compat: bool,
    dst_ext: &str,
    exiftool_success: bool,
    stderr: &str,
) -> bool {
    apple_compat
        && is_nuclear_format_extension(dst_ext)
        && !exiftool_success
        && stderr_triggers_structural_repair(stderr)
}

// Register literal PNG fields as strings so ExifTool also reads date-like values verbatim.
pub(super) fn png_text_schema(extra: &[(String, String)]) -> io::Result<tempfile::NamedTempFile> {
    use std::io::Write;
    let file = tempfile::NamedTempFile::new()?;
    let mut config = io::BufWriter::new(file.as_file());
    config.write_all(
        br"%Image::ExifTool::UserDefined = (
    'Image::ExifTool::XMP::Main' => {
        pemiaPNG => { SubDirectory => { TagTable => 'Image::ExifTool::UserDefined::PngText' } },
    },
);
%Image::ExifTool::UserDefined::PngText = (
    GROUPS => { 0 => 'XMP', 1 => 'XMP-pemiaPNG', 2 => 'Image' },
    NAMESPACE => { pemiaPNG => 'https://github.com/nowaytouse/Pemia/ns/png-text/1.0/' },
    WRITABLE => 'string',
    map { $_ => {} } qw(",
    )?;
    for png in super::PNG_TO_XMP
        .iter()
        .map(|&(png, _)| png)
        .chain(extra.iter().map(|(png, _)| png.as_str()))
    {
        write!(config, " Text{}Value", png.trim_start_matches("PNG:"))?;
    }
    config.write_all(b"));\n1;\n")?;
    config.flush()?;
    drop(config);
    Ok(file)
}

fn append_source_metadata_copy_args(
    builder: &mut crate::ExiftoolBuilder,
    src: &Path,
    dst_ext: &str,
) -> io::Result<()> {
    builder.tags_from_file(src);
    let is_jxl_output = dst_ext.eq_ignore_ascii_case("jxl");
    if is_jxl_output || dst_ext.eq_ignore_ascii_case("gif") {
        use crate::image::format_detect::{FormatKind, detect_true_format};
        if let Ok(
            format @ (FormatKind::Png
            | FormatKind::WebP
            | FormatKind::Avif
            | FormatKind::Bmp
            | FormatKind::Tiff),
        ) = detect_true_format(src)
            && (is_jxl_output || format == FormatKind::Png)
        {
            // Rebuilding a sparse ExifIFD must not invent version, components or color tags.
            builder.arg("-api").arg("NoMandatory=1");
            if format == FormatKind::Bmp
                && let Some([x, y]) = crate::image::legacy_raster::bmp_resolution_cm(src)?
            {
                builder
                    .arg("-IFD0:ResolutionUnit#=3")
                    .arg(format!("-IFD0:XResolution={x}"))
                    .arg(format!("-IFD0:YResolution={y}"));
            }
            if format == FormatKind::Png {
                // Preserve IPTC artwork structures even when the pixel encoder received
                // a PAM and the destination has no original XMP packet to fall back on.
                builder.arg("-struct");
                let extra = super::additional_png_text_fields(src)?;
                builder.schema = Some(png_text_schema(&extra)?);
                for (png, xmp) in extra {
                    builder.arg(format!("-{xmp}<{png}"));
                }
                // Copy first so an existing source XMP value takes precedence.
                for (png, xmp) in super::PNG_TO_XMP {
                    builder.arg(format!("-{xmp}<{png}"));
                    if !xmp.starts_with("XMP-pemiaPNG:") {
                        // If the standard XMP field already belongs to the source, keep its PNG text independently.
                        let tag = png.trim_start_matches("PNG:");
                        builder.arg(format!(r#"-XMP-pemiaPNG:Text{tag}Value<${{{png}; $_ = undef unless defined $self->GetValue("{xmp}")}}"#));
                    }
                }
            }
        }
    }
    builder
        .arg("-all:all")
        .arg(crate::constants::EXIFTOOL_ARG_UNSAFE);
    if is_jxl_output {
        builder.arg("--Orientation");
        crate::image::orientation::append_strip_residual_orientation_args(builder);
    }
    Ok(())
}

fn append_jxl_metadata_rehydrate_without_orientation_args(
    builder: &mut crate::ExiftoolBuilder,
    src: &Path,
    copy_icc_profile: bool,
) -> io::Result<()> {
    builder
        .arg("-charset")
        .arg("filename=utf8")
        .arg("-api")
        .arg("windowsunicode=1")
        .arg("-api")
        .arg("LargeFileSupport=1")
        .overwrite_original();
    append_source_metadata_copy_args(builder, src, "jxl")?;
    if copy_icc_profile {
        builder.arg("-ICC_Profile<ICC_Profile");
    }
    // Loading MWG makes `-all:all` copy writable composite tags and synthesize
    // XMP fields that were absent from the source; rehydrate physical tags only.
    builder.arg("-api").arg("LargeFileSupport=1");
    Ok(())
}

/// CONTRACT: argv fragment for the nuclear rebuild pass (`-all=` then restore
/// from `@` + source).
fn append_nuclear_repair_exiftool(
    builder: &mut crate::ExiftoolBuilder,
    src: &Path,
    dst_ext: &str,
) -> io::Result<()> {
    builder
        .arg("-charset")
        .arg("filename=utf8")
        .arg("-api")
        .arg("windowsunicode=1")
        .arg("-api")
        .arg("LargeFileSupport=1")
        .overwrite_original()
        .arg(crate::constants::EXIFTOOL_ARG_ALL)
        .arg("-tagsfromfile")
        .arg("@")
        .arg("-all:all")
        .arg(crate::constants::EXIFTOOL_ARG_UNSAFE)
        .arg(crate::constants::EXIFTOOL_ARG_ICC_PROFILE);
    append_source_metadata_copy_args(builder, src, dst_ext)?;
    builder.arg(crate::constants::EXIFTOOL_ARG_ICC_PROFILE);
    Ok(())
}

// Only an existing mapping or a bounded, plain identifier can enter an XML name.
// ExifTool normalizes punctuation in known PNG keywords (e.g. Thumb::URI).
fn png_overlay_field(keyword: &[u8]) -> Option<(String, String)> {
    if !(1..=79).contains(&keyword.len()) || !keyword.is_ascii() {
        return None;
    }
    let identifier: String = keyword
        .iter()
        .copied()
        .filter(|b| b.is_ascii_alphanumeric() || *b == b'_')
        .map(char::from)
        .collect();
    if let Some((png, xmp)) = super::PNG_TO_XMP
        .iter()
        .find(|(key, _)| key[4..].eq_ignore_ascii_case(super::png_text_tag(&identifier)))
    {
        let mut name = xmp.strip_prefix("XMP-")?.to_owned();
        if let Some(dc) = name.strip_prefix("dc:") {
            // Dublin Core property names start with a lowercase letter.
            let lower = dc.get(..1)?.to_ascii_lowercase();
            name.replace_range(3..4, &lower);
        }
        return Some((name, png[4..].to_owned()));
    }
    (identifier.len() == keyword.len())
        .then(|| (format!("pemiaPNG:Text{identifier}Value"), identifier))
}

// PNG text may be empty or date-only. A timestamp inferred from it is not equivalent.
pub(super) fn png_date_is_literal(value: &str) -> bool {
    value
        .get(10..)
        .is_none_or(|s| !s.starts_with(['T', ' ']) || !s.contains(':'))
        && chrono::DateTime::parse_from_rfc2822(value).is_err()
}

// Match the namespace and local property just as the delivery audit does. An
// RDF prefix is arbitrary, and comments and captions are not field names.
fn png_xmp_conflicts(
    src: &Path,
    packet: &[u8],
    text: &std::collections::BTreeMap<String, (String, String)>,
) -> io::Result<std::collections::BTreeSet<String>> {
    use quick_xml::name::ResolveResult;
    let mut found = std::collections::BTreeSet::new();
    let mut property = |ns: ResolveResult<'_>, local: &str| -> io::Result<()> {
        let ResolveResult::Bound(uri) = ns else {
            return Ok(());
        };
        let prefix = match quick_xml::escape::unescape(uri.as_ref())
            .map_err(io::Error::other)?
            .as_ref()
        {
            "http://purl.org/dc/elements/1.1/" => "dc",
            "http://ns.adobe.com/xap/1.0/" => "xmp",
            "http://ns.adobe.com/exif/1.0/" => "exif",
            _ => return Ok(()),
        };
        if let Some(key) = text
            .keys()
            .find(|key| key.split_once(':') == Some((prefix, local)))
        {
            found.insert(key.clone());
        }
        Ok(())
    };
    super::visit_xmp_elements(packet, src, None, |reader, element| {
        let (ns, name) = reader.resolver().resolve_element(element.name());
        property(ns, name.as_ref())?;
        for attr in element.attributes() {
            let attr = attr.map_err(io::Error::other)?;
            let (ns, name) = reader.resolver().resolve_attribute(attr.key);
            property(ns, name.as_ref())?;
        }
        Ok(())
    })?;
    Ok(found)
}

type PngText = std::collections::BTreeMap<String, (String, String)>;

pub(super) fn png_overlay_fields(src: &Path) -> io::Result<Option<(Option<Vec<u8>>, PngText)>> {
    use std::io::Read;
    let mut packet = None;
    let mut text = std::collections::BTreeMap::new();
    let mut budget = crate::constants::PNG_TEXT_CHUNK_SIZE_LIMIT;
    let mixed = crate::image::png_validation::inspect_chunks(src, |kind, len, reader| {
        if kind == b"sBIT" && (1..=4).contains(&len) {
            let mut bits = vec![0u8; len as usize];
            reader.read_exact(&mut bits)?;
            reader.seek_relative(-i64::from(len))?;
            let value = bits.iter().map(u8::to_string).collect::<Vec<_>>().join(" ");
            return Ok(text
                .insert(
                    "pemiaPNG:TextSignificantBitsValue".to_owned(),
                    ("SignificantBits".to_owned(), value),
                )
                .is_some());
        }
        if !matches!(kind, b"iTXt" | b"zTXt" | b"tEXt") {
            return Ok(false);
        }
        if len as usize > budget {
            return Ok(true);
        }
        let mut data = vec![0; len as usize];
        reader.read_exact(&mut data)?;
        reader.seek_relative(-i64::from(len))?;
        let Some(end) = data.iter().position(|&b| b == 0) else {
            return Ok(true);
        };
        let (keyword, payload) = (&data[..end], &data[end + 1..]);
        // A separate binary copy preserves the Photoshop resources in TIFF tag 34377.
        if kind == b"zTXt" && data.starts_with(crate::image::png_validation::PNG_IPTC) {
            return Ok(false);
        }
        if keyword != b"XML:com.adobe.xmp" {
            // Keep the original XMP verbatim, even when text was compressed or
            // the camera and a later editor supplied different values.
            let Some((tag, literal)) = png_overlay_field(keyword) else {
                return Ok(true);
            };
            let Some(value) = crate::image::png_validation::plain_text(kind, payload, &mut budget)?
            else {
                return Ok(true);
            };
            if text.len() >= super::PNG_TO_XMP.len() + super::MAX_ADDITIONAL_PNG_FIELDS {
                return Ok(true);
            }
            return Ok(text.insert(tag, (literal, value)).is_some());
        }
        if packet.is_some() {
            return Ok(true);
        }
        let raw = crate::image::png_validation::xmp_payload(kind, payload, &mut budget)?;
        if raw.is_empty() || raw.contains(&0) {
            return Ok(true);
        }
        if raw
            .windows(11)
            .any(|w| w.eq_ignore_ascii_case(b"orientation"))
        {
            // A conflicting XMP-only rotation cannot be silently stripped.
            crate::image::orientation::verify_pixel_jxl_orientation_metadata(src)?;
        }
        packet = Some(raw.into_owned());
        Ok(false)
    })
    .map_err(io::Error::other)?;
    Ok((!mixed).then_some((packet, text)))
}

// Keep the complete packet, including unknown namespaces and long lists.
// Preserve simple companion text in a separate, independently reproducible packet.
pub(super) fn png_xmp_packets(src: &Path) -> io::Result<Vec<Vec<u8>>> {
    use std::fmt::Write as _;
    let Some((packet, text)) = png_overlay_fields(src)? else {
        return Ok(Vec::new());
    };
    let literal_date = text
        .get("xmp:CreateDate")
        .is_some_and(|(_, v)| png_date_is_literal(v));
    if packet.is_none() && !literal_date {
        return Ok(Vec::new());
    }
    let mut packets = Vec::new();
    if let Some(raw) = packet {
        packets.push(raw);
    }
    if text.is_empty() {
        return Ok(packets);
    }
    let occupied = packets
        .first()
        .map(|raw| png_xmp_conflicts(src, raw, &text))
        .transpose()?;
    let mut overlay = String::from(
        r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:exif="http://ns.adobe.com/exif/1.0/" xmlns:pemiaPNG="https://github.com/nowaytouse/Pemia/ns/png-text/1.0/">"#,
    );
    for (tag, (literal, value)) in text {
        let tag = if (tag == "xmp:CreateDate" && literal_date)
            || occupied
                .as_ref()
                .is_some_and(|fields| fields.contains(&tag))
        {
            format!("pemiaPNG:Text{literal}Value")
        } else {
            tag
        };
        let value = if tag == "xmp:CreateDate"
            && let Ok(date) = chrono::DateTime::parse_from_rfc2822(&value)
        {
            date.to_rfc3339()
        } else {
            value
        };
        let escaped = quick_xml::escape::escape(&value);
        match tag.as_str() {
            "dc:creator" => write!(overlay, "<dc:creator><rdf:Seq><rdf:li>{escaped}</rdf:li></rdf:Seq></dc:creator>"),
            "dc:rights" => write!(overlay, r#"<dc:rights><rdf:Alt><rdf:li xml:lang="x-default">{escaped}</rdf:li></rdf:Alt></dc:rights>"#),
            _ => write!(overlay, "<{tag}>{escaped}</{tag}>"),
        }.map_err(io::Error::other)?;
    }
    overlay.push_str("</rdf:Description></rdf:RDF></x:xmpmeta>");
    packets.push(overlay.into_bytes());
    Ok(packets)
}

pub(super) fn png_trailer_packet(tail: &[u8]) -> Vec<u8> {
    use base64::Engine;
    let data = base64::engine::general_purpose::STANDARD.encode(tail);
    format!(r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:pemiaPNG="https://github.com/nowaytouse/Pemia/ns/png-text/1.0/" pemiaPNG:TrailerBase64="{data}"/></rdf:RDF></x:xmpmeta>"#).into_bytes()
}

fn preserve_internal_core(src: &Path, dst: &Path) -> io::Result<()> {
    if !is_exiftool_available() {
        static WARNED: OnceLock<()> = OnceLock::new();
        WARNED.get_or_init(|| {
            crate::media_conversion_gate::delivery_metadata_batch_audit(
                "delivery_metadata_exif",
                crate::infra::static_logs::messages::MSG_METADATA_EXIFTOOL_NOT_FOUND,
            );
        });
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "ExifTool unavailable; internal metadata preservation was not performed",
        ));
    }

    let mut work = dst.as_os_str().to_owned();
    work.push("_exiftool_tmp");
    require_free_metadata_path(Path::new(&work))?;

    let ext = match dst.extension() {
        None => String::new(),
        Some(e) => e.to_string_lossy().to_lowercase(),
    };
    let apple_compat = std::env::var(crate::constants::ENV_APPLE_COMPAT).is_ok();

    // ICC priority: cjxl/native tool embeds ICC from container (colr box, iCCP
    // chunk, APP2) which is more authoritative than ExifTool re-extraction. For
    // JXL output, exclude -ICC_Profile<ICC_Profile so ExifTool doesn't
    // overwrite the tool-embedded ICC. For other formats, include it as those
    // tools may not handle ICC natively.
    let is_jxl_output = ext == "jxl";

    // For JXL output: skip ICC copy if cjxl already embedded it (authoritative
    // source). Fallback: if JXL has no ICC (source had no container ICC, only
    // EXIF ColorSpace tag), allow exiftool to inject it as a safety net so the
    // output is never ICC-less.
    let jxl_already_has_icc = is_jxl_output
        && crate::jxl_utils::verify_jxl_has_icc(dst).map_err(|err| {
            io::Error::other(format!(
                "JXL ICC probe failed before metadata preservation: {err}"
            ))
        })?;
    if jxl_already_has_icc {
        log_detail!(&format!(
            "{} JXL already has authoritative embedded ICC — skipping ExifTool injection (path={})",
            crate::infra::static_logs::messages::LABEL_METADATA,
            dst.display()
        ));
    } else if is_jxl_output {
        log_detail!(&format!(
            "{} JXL has no embedded ICC — ExifTool fallback will inject profile (path={})",
            crate::infra::static_logs::messages::LABEL_METADATA,
            dst.display()
        ));
    }

    let mut builder = crate::ExiftoolBuilder::new();
    builder
        .arg("-charset")
        .arg("filename=utf8")
        .arg("-api")
        .arg("windowsunicode=1")
        .arg("-api")
        .arg("LargeFileSupport=1")
        .overwrite_original();
    let png_to_jxl = is_jxl_output
        && matches!(
            crate::format_detect::detect_true_format(src),
            Ok(crate::format_detect::FormatKind::Png)
        );
    let canonical = if png_to_jxl {
        crate::image::png_validation::single_exif_copy(src).map_err(io::Error::other)?
    } else {
        None
    };
    let src = canonical
        .as_ref()
        .map_or(src, tempfile::NamedTempFile::path);
    let mut packets = if png_to_jxl
        && super::validate_appendable_jxl_container(dst)
            .is_ok_and(|c| c.jbrd.is_none() && c.xml_box_count <= 1)
    {
        png_xmp_packets(src)?
    } else {
        Vec::new()
    };
    let mut copyright = super::MovieCopyright::default();
    if packets.is_empty() {
        if matches!(ext.as_str(), "mp4" | "mov") {
            copyright = super::MovieCopyright::prepare(src)?;
            builder.schema = copyright.schema.take();
            builder.args(copyright.clear_mirror());
        }
        append_source_metadata_copy_args(&mut builder, src, &ext)?;
        if matches!(ext.as_str(), "mp4" | "mov") {
            // ftyp is owned by the destination muxer. Copying it as text also
            // creates three synthetic Keys tags unrelated to the real brand.
            builder
                .arg("--1QuickTime:MajorBrand")
                .arg("--1QuickTime:MinorVersion")
                .arg("--1QuickTime:CompatibleBrands");
            builder
                .args(super::QUICKTIME_TEXT_COPY)
                .args(&copyright.args);
        }
    } else {
        builder
            .tags_from_file(src)
            .arg("-api")
            .arg("NoMandatory=1")
            .arg("-all:all")
            .arg(crate::constants::EXIFTOOL_ARG_UNSAFE)
            .arg("--Orientation")
            .arg("--XMP:all")
            .arg("-XMP=");
        crate::image::orientation::append_strip_residual_orientation_args(&mut builder);
    }

    // Copy TIFF as a block to retain nested tag 700 XMP. A block copy can
    // restore the original orientation even when the command also clears it.
    let (png_exif, iptc) = if png_to_jxl {
        crate::image::png_validation::exif_and_iptc(src).map_err(io::Error::other)?
    } else {
        (false, None)
    };
    let mut iptc_file;
    if let Some(bytes) = iptc {
        iptc_file = tempfile::NamedTempFile::new()?;
        std::io::Write::write_all(&mut iptc_file, &bytes)?;
        let mut argument = std::ffi::OsString::from("-IFD0:PhotoshopSettings<=");
        argument.push(iptc_file.path());
        builder.arg(argument);
    }
    let strip_png_orientation =
        png_exif && crate::image::orientation::verify_pixel_jxl_orientation_metadata(src).is_err();
    if png_exif {
        if strip_png_orientation {
            crate::image::orientation::read_exif_orientation(src).map_err(io::Error::other)?;
        }
        // The TIFF block already carries tag 700. Rewriting its fields separately rounds rationals.
        builder
            .arg("-api")
            .arg("SavePath=1")
            .arg("--5PNG-EXIF-IFD0-XMP:all")
            .arg("-EXIF");
    }

    if !jxl_already_has_icc {
        // Non-JXL OR JXL without embedded ICC: inject via ExifTool as fallback
        builder.arg("-ICC_Profile<ICC_Profile");
    }

    // Copy physical source tags only. Loading MWG makes `-all:all` include
    // writable composite tags and synthesizes metadata absent from the source.
    // JXL with already-embedded ICC: skip to preserve cjxl's authoritative profile.
    builder.arg("-api").arg("LargeFileSupport=1").input(dst);

    let mut output = builder.file_command()?.output()?;

    audit_exiftool_output("exiftool metadata copy", &output);

    let stderr_lossy = String::from_utf8_lossy(&output.stderr);
    let needs_repair =
        should_run_structural_repair(apple_compat, &ext, output.status.success(), &stderr_lossy);
    if needs_repair {
        crate::media_conversion_gate::delivery_metadata_path_audit(
            "delivery_metadata",
            dst,
            format!(
                "Structural Repair: {path} detected metadata corruption: {err}",
                path = dst.display(),
                err = crate::media_conversion_gate::encode_stderr_last_line_or_unknown(
                    &stderr_lossy,
                    "exif_repair",
                    "metadata exif structural repair",
                )
            ),
        );
    }

    if needs_repair {
        log_stat!(
            crate::infra::static_logs::messages::LABEL_METADATA,
            crate::infra::static_logs::messages::MSG_METADATA_REPAIR_START
        );

        let mut magick_builder = crate::MagickBuilder::new();
        // ImageMagick repair requires proper protocol shielding for input
        magick_builder
            .arg(crate::path_safety::magick_safe_path(dst))
            .arg(crate::path_safety::property_safe_path(dst));

        let magick_result = magick_builder.build().output();

        match magick_result {
            Ok(out) => {
                if out.status.success() {
                    log_stat!(
                        crate::infra::static_logs::messages::LABEL_METADATA,
                        crate::infra::static_logs::messages::MSG_METADATA_REPAIR_SUCCESS
                            .replace("{}", &dst.display().to_string())
                    );

                    let mut repair_builder = crate::ExiftoolBuilder::new();
                    append_nuclear_repair_exiftool(&mut repair_builder, src, &ext)?;
                    repair_builder.input(dst);

                    output = repair_builder.file_command()?.output()?;
                } else {
                    crate::media_conversion_gate::delivery_metadata_batch_audit(
                        "delivery_metadata",
                        crate::infra::static_logs::messages::MSG_METADATA_REPAIR_MAGICK_FAIL
                            .replace("{}", &String::from_utf8_lossy(&out.stderr)),
                    );
                    return Err(io::Error::other(format!(
                        "ImageMagick structural metadata repair failed: {}",
                        crate::infra::logging::combined_tool_output(
                            &String::from_utf8_lossy(&out.stdout),
                            &String::from_utf8_lossy(&out.stderr),
                        )
                    )));
                }
            }
            Err(e) => {
                crate::media_conversion_gate::delivery_metadata_batch_audit(
                    "delivery_metadata",
                    crate::infra::static_logs::messages::MSG_METADATA_REPAIR_MAGICK_UNAVAILABLE
                        .replace("{}", &e.to_string()),
                );
                return Err(io::Error::other(format!(
                    "ImageMagick structural metadata repair unavailable: {e}"
                )));
            }
        }
    }

    if needs_repair {
        audit_exiftool_output("exiftool metadata repair", &output);
    }

    if strip_png_orientation && output.status.success() {
        crate::image::orientation::strip_residual_orientation_tag(dst).map_err(io::Error::other)?;
        crate::image::orientation::verify_pixel_jxl_orientation_metadata(dst)
            .map_err(io::Error::other)?;
    }
    if png_to_jxl
        && let Some(tail) =
            crate::image::png_validation::archive_trailer(src).map_err(io::Error::other)?
    {
        packets.push(png_trailer_packet(&tail));
    }
    for packet in packets.into_iter().filter(|_| {
        output.status.success()
            || super::delivery_policy::exiftool_output_indicates_no_source_tags(&output)
    }) {
        let mut temp = tempfile::Builder::new().suffix(".xmp").tempfile()?;
        std::io::Write::write_all(&mut temp, &packet)?;
        super::append_effort_xmp_overlay(temp.path(), dst, &blake3::hash(&packet).to_hex())?;
    }
    if !output.status.success() {
        if super::delivery_policy::exiftool_output_indicates_no_source_tags(&output) {
            crate::media_conversion_gate::delivery_metadata_batch_audit(
                "delivery_metadata_exif",
                crate::infra::static_logs::messages::MSG_METADATA_DELIVERY_SKIP_NO_SOURCE_EXIF,
            );
            return Ok(());
        }
        return Err(exiftool_failure("ExifTool metadata preservation", &output));
    }

    // All copy and repair commands use -overwrite_original. A neighboring
    // _original file may be the user's only backup and is never ours to remove.
    if is_video_file(dst) {
        fix_quicktime_dates(src, dst)?;
    }

    Ok(())
}

fn fix_quicktime_dates(src: &Path, dst: &Path) -> io::Result<()> {
    // Always sync all QuickTime date fields from source — don't skip if dst already
    // has a date, because the date may have been reset to encode time rather
    // than original capture time.
    let Some(best_date) = get_best_date_from_source(src)? else {
        crate::media_conversion_gate::delivery_metadata_batch_audit(
            "delivery_metadata",
            crate::infra::static_logs::messages::MSG_METADATA_QT_DATE_FAIL,
        );
        return Ok(());
    };

    let mut builder = crate::ExiftoolBuilder::new();
    builder
        .arg("-charset")
        .arg("filename=utf8")
        .arg("-api")
        .arg("windowsunicode=1")
        .arg("-api")
        .arg("LargeFileSupport=1")
        .overwrite_original();
    for tag in QUICKTIME_CONTAINER_DATE_TAGS {
        builder.arg(format!("-{tag}={best_date}"));
    }
    builder.input(dst);

    let output = builder.file_command()?.output()?;
    audit_exiftool_output("exiftool QuickTime date update", &output);

    if !output.status.success() {
        if super::delivery_policy::exiftool_output_indicates_no_source_tags(&output) {
            crate::media_conversion_gate::delivery_metadata_batch_audit(
                "delivery_metadata",
                crate::infra::static_logs::messages::MSG_METADATA_QT_SET_FAIL
                    .replace("{}", "no writable QuickTime date tags"),
            );
            return Ok(());
        }
        return Err(exiftool_failure("ExifTool QuickTime date update", &output));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::process::Command;
    use tempfile::TempDir;

    fn generated_jxl_metadata_toolchain_available_or_skip(contract_label: &str) -> bool {
        crate::test_ci_contract::require_imagemagick_in_ci(contract_label);
        crate::test_ci_contract::require_tool_on_path(crate::constants::TOOL_CJXL, contract_label);
        if !crate::test_ci_contract::exiftool_available_or_ci_panic() {
            return false;
        }
        crate::MagickBuilder::check_available() && which::which(crate::constants::TOOL_CJXL).is_ok()
    }

    fn command_status_success(command: &mut Command, label: &str) {
        let output = command
            .output()
            .unwrap_or_else(|err| panic!("{label} failed to launch: {err}"));
        assert!(
            output.status.success(),
            "{label} failed: stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn exiftool_tag_value(path: &Path, tag: &str) -> String {
        let output = Command::new(crate::constants::TOOL_EXIFTOOL)
            .args(["-s3", tag])
            .arg(path)
            .output()
            .unwrap_or_else(|err| panic!("exiftool {tag} failed to launch: {err}"));
        assert!(
            output.status.success(),
            "exiftool {tag} failed: stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout).trim().to_string()
    }

    /// Tests for path safety conversions that prevent hijacking of tool
    /// commands.
    ///
    /// ! WARNING FOR FUTURE MAINTAINERS:
    /// Do NOT "simplify" these tests. Filenames starting with '-' or '@' are
    /// intentionally prefixed with './' to block tools like `ExifTool` and
    /// `ImageMagick` from interpreting them as flags or argfiles.
    /// Breaking these tests WILL cause file-not-found errors for user files.
    #[test]
    fn test_safe_path_arg_prefixes() {
        use crate::path_safety::{exiftool_path_arg, property_safe_path};
        for prefix in ["-", "@"] {
            let path = format!("{prefix}photo%03d.jpg");
            assert_eq!(
                &*exiftool_path_arg(Path::new(&path)),
                std::ffi::OsStr::new(&format!("./{path}"))
            );
            assert_eq!(
                &*property_safe_path(Path::new(&path)),
                std::ffi::OsStr::new(&format!("./{prefix}photo%%03d.jpg"))
            );
        }
    }

    fn metadata_copy_fixture(
        root: &Path,
    ) -> anyhow::Result<(std::path::PathBuf, std::path::PathBuf)> {
        let src = root.join("input.jpg");
        let dst = root.join("photo 1.jpg");
        ::image::RgbImage::new(2, 2).save(&src)?;
        fs::copy(&src, &dst)?;
        command_status_success(
            Command::new(crate::constants::TOOL_EXIFTOOL)
                .args(["-overwrite_original", "-Comment=synthetic"])
                .arg(&src),
            "seed comment",
        );
        Ok((src, dst))
    }

    #[test]
    fn metadata_copy_never_removes_an_occupied_exiftool_path() -> anyhow::Result<()> {
        if !crate::test_ci_contract::exiftool_available_or_ci_panic() {
            return Ok(());
        }
        let temp = TempDir::new()?;
        let (src, dst) = metadata_copy_fixture(temp.path())?;
        let occupied = temp.path().join("photo 1.jpg_exiftool_tmp");
        let original = fs::read(&dst)?;
        let untouched = b"unrelated or in progress";
        fs::write(&occupied, untouched)?;
        let result = preserve_internal(&src, &dst);
        assert_eq!(
            fs::read(&occupied).as_deref().ok(),
            Some(untouched.as_slice())
        );
        assert_eq!(fs::read(&dst)?, original);
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::AlreadyExists);

        fs::rename(&occupied, temp.path().join("kept"))?;
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("missing", &occupied)?;
            let err = preserve_internal(&src, &dst).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
            assert_eq!(fs::read_link(&occupied)?, Path::new("missing"));
            assert_eq!(fs::read(&dst)?, original);
        }
        Ok(())
    }

    #[test]
    fn metadata_copy_never_removes_an_existing_original_backup() -> anyhow::Result<()> {
        if !crate::test_ci_contract::exiftool_available_or_ci_panic() {
            return Ok(());
        }
        let temp = TempDir::new()?;
        let (src, dst) = metadata_copy_fixture(temp.path())?;
        let occupied = temp.path().join("photo 1.jpg_original");
        let untouched = b"independent backup";
        fs::write(&occupied, untouched)?;
        preserve_internal(&src, &dst)?;
        assert_eq!(exiftool_tag_value(&dst, "-Comment"), "synthetic");
        assert_eq!(
            fs::read(&occupied).as_deref().ok(),
            Some(untouched.as_slice())
        );
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn metadata_fallback_does_not_claim_a_dangling_symlink() -> anyhow::Result<()> {
        let temp = TempDir::new()?;
        let dst = temp.path().join("candidate.tmp");
        let occupied = dst.with_extension("jpg");
        let untouched = b"candidate bytes";
        fs::write(&dst, untouched)?;
        std::os::unix::fs::symlink("missing", &occupied)?;
        let result = preserve_internal_fallback(&dst, &dst, Some("jpg"));
        assert_eq!(fs::read_link(&occupied)?, Path::new("missing"));
        assert_eq!(fs::read(&dst)?, untouched);
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::AlreadyExists);
        Ok(())
    }

    #[test]
    fn test_preserve_mismatch() {
        if !crate::test_ci_contract::exiftool_available_or_ci_panic() {
            return;
        }
        let temp = TempDir::new().unwrap_or_else(|e| panic!("error: {e:?}"));
        let complex_dir = temp.path().join("test dir/source/xiaohongshu");
        fs::create_dir_all(&complex_dir).unwrap_or_else(|e| panic!("error: {e:?}"));

        let src_path = complex_dir.join("src_image.png");
        let png_data = [
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00,
            0x00, 0x90, 0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08,
            0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D,
            0xB0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        fs::write(&src_path, png_data).unwrap_or_else(|e| panic!("error: {e:?}"));

        let dst_path = complex_dir.join("dst_image.jpeg");
        fs::write(&dst_path, png_data).unwrap_or_else(|e| panic!("error: {e:?}"));

        let result = preserve_internal(&src_path, &dst_path);

        if let Err(e) = &result {
            crate::media_conversion_gate::delivery_metadata_batch_audit(
                "delivery_metadata",
                format!("Test failed with error: {e}"),
            );
        }
        assert!(
            result.is_ok(),
            "Metadata preservation failed for mismatched extension with complex path"
        );
    }

    #[test]
    fn test_preserve_with_percent_in_path() {
        if !crate::test_ci_contract::exiftool_available_or_ci_panic() {
            return;
        }
        let temp = TempDir::new().unwrap_or_else(|e| panic!("error: {e:?}"));
        // Filename with % character that triggers interpolation if not escaped
        let src_path = temp.path().join("http%3A%2F%2Fimg.png");
        let png_data = [
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00,
            0x00, 0x90, 0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08,
            0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D,
            0xB0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        fs::write(&src_path, png_data).unwrap_or_else(|e| panic!("error: {e:?}"));

        let dst_path = temp.path().join("output.png");
        fs::write(&dst_path, png_data).unwrap_or_else(|e| panic!("error: {e:?}"));

        let result = preserve_internal(&src_path, &dst_path);

        assert!(
            result.is_ok(),
            "Metadata preservation failed for filename with % character: {:?}",
            result.err()
        );
    }

    /// Stress test for 'evil' filenames that combine multiple edge cases.
    ///
    /// RATIONALE:
    /// This test explicitly uses a filename containing URL-encoded sequences
    /// (`%3A%2F`), `ExifTool` format codes (`%d%f%e`), and suspicious
    /// command-line prefixes (`-@`).
    ///
    /// This ensures that our `STDIN` piping strategy and path prefixing work
    /// correctly even under absolute "worst-case" filename conditions.
    ///
    /// ! DO NOT ALTER the `evil_name` string without extreme caution.
    #[test]
    fn test_preservation_evil_path() {
        if !crate::test_ci_contract::exiftool_available_or_ci_panic() {
            return;
        }
        let temp = TempDir::new().unwrap_or_else(|e| panic!("error: {e:?}"));
        // Filename containing: URL encoded chars (%3A), Format strings (%d%f), and
        // Shell-suspicious prefixes
        let evil_name = "http%3A%2F%2Ftest%d%f%e-@evil.jpg";
        let src_path = temp.path().join(evil_name);

        // Create an actual image file with these characters
        fs::write(&src_path, [0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x00])
            .unwrap_or_else(|e| panic!("error: {e:?}"));

        let dst_path = temp.path().join("output.jpg");
        fs::write(&dst_path, [0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x00])
            .unwrap_or_else(|e| panic!("error: {e:?}"));

        let result = preserve_internal(&src_path, &dst_path);

        assert!(
            result.is_ok(),
            "Failed metadata preservation on evil path: {:?}",
            result.err()
        );
    }

    #[test]
    #[serial_test::serial]
    fn test_preserve_structural_repair() {
        if !crate::test_ci_contract::exiftool_available_or_ci_panic() {
            return;
        }
        // This test verifies that the 'Structural Repair' path is reachable and handles
        // environment variables correctly. We simulate a repair condition by
        // enabling APPLE_COMPAT.
        let _guard = crate::common_utils::EnvGuard::set("MODERN_FORMAT_BOOST_APPLE_COMPAT", "1");

        let temp = TempDir::new().unwrap_or_else(|e| panic!("error: {e:?}"));
        let src_path = temp.path().join("src.jpg");
        let dst_path = temp.path().join("dst.jpg");

        // Create valid JPEGs
        let jpeg_data = [0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x00, 0xFF, 0xD9];
        fs::write(&src_path, jpeg_data).unwrap();
        fs::write(&dst_path, jpeg_data).unwrap();

        let result = preserve_internal(&src_path, &dst_path);

        // Since the files are NOT corrupt, it should succeed without needing repair,
        // but it verifies the apple_compat branch doesn't break basic preservation.
        assert!(result.is_ok());
    }

    #[test]
    fn test_is_nuclear_format() {
        let cases = [
            ("test.jxl", true),
            ("test.jpg", true),
            ("test.JPEG", true),
            ("test.webp", true),
            ("test.png", false),
            ("test.mp4", false),
        ];

        for (name, expected) in cases {
            let path = Path::new(name);
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .expect("test path should have UTF-8 extension")
                .to_lowercase();
            assert_eq!(
                is_nuclear_format_extension(&ext),
                expected,
                "Failed for {name}"
            );
        }
    }

    #[test]
    #[serial_test::serial]
    fn test_structural_repair_nuclear() {
        if !crate::test_ci_contract::exiftool_available_or_ci_panic() {
            return;
        }
        crate::test_ci_contract::require_imagemagick_in_ci("iCloud structural-repair");

        let temp = TempDir::new().unwrap_or_else(|e| panic!("error: {e:?}"));
        let src_path = temp.path().join("source.jpg");
        let dst_path = temp.path().join("corrupt.jpg");

        // 1. Create a perfectly valid source image using ImageMagick
        let mut create_src_builder = crate::MagickBuilder::new();
        create_src_builder
            .arg("-size")
            .arg("1x1")
            .arg("canvas:white")
            .arg(src_path.to_str().unwrap());
        let status = create_src_builder.build().status().unwrap();
        assert!(
            status.success(),
            "Failed to create source image with Magick"
        );

        let mut builder = crate::ExiftoolBuilder::new();
        let status = builder
            .overwrite_original()
            .arg("-Comment=NuclearSource")
            .input(&src_path)
            .build()
            .status()
            .unwrap();
        assert!(status.success(), "Failed to write comment to source image");

        // Verify the comment is in src_path
        let mut check_src = crate::ExiftoolBuilder::new();
        let src_out = check_src
            .arg("-s3")
            .arg("-Comment")
            .input(&src_path)
            .build()
            .output()
            .unwrap();
        let src_comment = String::from_utf8_lossy(&src_out.stdout).trim().to_string();
        assert_eq!(
            src_comment, "NuclearSource",
            "Comment was not written to source image"
        );

        // 2. Create a "damaged" destination image (Valid PNG disguised as a JPG)
        // ExifTool strictly fails because the extension doesn't match the magic bytes.
        // ImageMagick forgivingly reads the PNG and outputs a real JPEG because of the
        // .jpg extension.
        let png_data = [
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00,
            0x00, 0x90, 0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08,
            0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D,
            0xB0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        fs::write(&dst_path, png_data).unwrap();

        // 3. Set Apple Compat mode to enable repair
        unsafe {
            std::env::set_var("MODERN_FORMAT_BOOST_APPLE_COMPAT", "1");
        }

        // 4. Perform preservation by calling the core function directly to bypass
        //    content-aware fallback
        // This forces the "nuclear" ImageMagick structural repair to activate.
        let result = preserve_internal_core(&src_path, &dst_path);

        // Cleanup env var immediately
        unsafe {
            std::env::remove_var("MODERN_FORMAT_BOOST_APPLE_COMPAT");
        }

        if let Err(e) = &result {
            crate::media_conversion_gate::delivery_metadata_batch_audit(
                "delivery_metadata_xmp",
                format!("Metadata preservation with repair failed: {e}"),
            );
        }
        assert!(
            result.is_ok(),
            "Metadata preservation with repair failed: {:?}",
            result.err()
        );

        // 5. Verify the destination was repaired and metadata was re-injected
        let mut check_builder = crate::ExiftoolBuilder::new();
        let output = check_builder
            .arg("-s3")
            .arg("-Comment")
            .input(&dst_path)
            .build()
            .output()
            .unwrap();

        // Removed debug prints for cleaner test output

        let comment = String::from_utf8_lossy(&output.stdout).trim().to_string();
        assert_eq!(
            comment, "NuclearSource",
            "Metadata was not correctly re-injected after repair"
        );

        // Verify it's now a valid JPEG (ExifTool doesn't complain)
        let verify_output = crate::ExiftoolBuilder::new()
            .arg("-validate")
            .arg("-error")
            .input(&dst_path)
            .build()
            .output()
            .unwrap();
        assert!(
            verify_output.status.success(),
            "Repaired file is still invalid"
        );
    }

    #[test]
    fn test_structural_repair_skipped_without_compat() {
        if !crate::test_ci_contract::exiftool_available_or_ci_panic() {
            return;
        }

        let temp = TempDir::new().unwrap_or_else(|e| panic!("error: {e:?}"));
        let src_path = temp.path().join("source.jpg");
        let dst_path = temp.path().join("damaged.jpg");

        let src_img_data = [
            0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x01,
            0x00, 0x60, 0x00, 0x60, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x08, 0x06, 0x06,
            0x07, 0x06, 0x05, 0x08, 0x07, 0x07, 0x07, 0x09, 0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D,
            0x0C, 0x0B, 0x0B, 0x0C, 0x19, 0x12, 0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F, 0x1E, 0x1D,
            0x1A, 0x1C, 0x1C, 0x20, 0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C, 0x23, 0x1C, 0x1C, 0x28,
            0x37, 0x29, 0x2C, 0x30, 0x31, 0x34, 0x34, 0x34, 0x1F, 0x27, 0x39, 0x3D, 0x38, 0x32,
            0x3C, 0x2E, 0x33, 0x34, 0x32, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x01, 0x00, 0x01,
            0x01, 0x01, 0x11, 0x00, 0xFF, 0xC4, 0x00, 0x14, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x09, 0xFF, 0xDA,
            0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0x50, 0xFF, 0xD9,
        ];
        fs::write(&src_path, src_img_data).unwrap();

        let png_data = [
            0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48,
            0x44, 0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00,
            0x00, 0x90, 0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08,
            0xD7, 0x63, 0xF8, 0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D,
            0xB0, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
        ];
        fs::write(&dst_path, png_data).unwrap();

        // Ensure env var is NOT set
        unsafe {
            std::env::remove_var("MODERN_FORMAT_BOOST_APPLE_COMPAT");
        }

        let result = preserve_internal(&src_path, &dst_path);
        // Because ExifTool returns "Not a valid JPG (looks more like a PNG)",
        // the outer function triggers preserve_internal_fallback which successfully
        // preserves it by temporarily renaming it to .png. Thus, it doesn't
        // fail, but it completely bypasses the structural repair block.

        // Wait, if it successfully preserves via fallback, result is Ok(()).
        // Let's ensure it does NOT invoke ImageMagick.
        assert!(result.is_ok());

        // We can verify it is STILL a PNG, because fallback just renames, runs
        // exiftool, renames back. It does not use ImageMagick to convert it to
        // JPEG.
        let output_bytes = fs::read(&dst_path).unwrap();
        assert_eq!(
            &output_bytes[0..4],
            b"\x89PNG",
            "File was structurally repaired despite compat mode being off"
        );
    }

    #[test]
    fn preserve_internal_jxl_excludes_orientation_but_keeps_source_exif() {
        let contract_label = "JXL metadata copy excludes Orientation";
        if !generated_jxl_metadata_toolchain_available_or_skip(contract_label) {
            return;
        }

        let temp = TempDir::new().unwrap_or_else(|e| panic!("error: {e:?}"));
        let src_path = temp.path().join("source.jpg");
        let dst_path = temp.path().join("output.jxl");

        command_status_success(
            Command::new(crate::media_conversion_gate::delivery_imagemagick_cli_path_or_default())
                .arg("-size")
                .arg("2x2")
                .arg("canvas:red")
                .arg(&src_path),
            "create source JPEG",
        );
        command_status_success(
            Command::new(crate::constants::TOOL_EXIFTOOL)
                .arg("-overwrite_original")
                .arg("-Orientation=Rotate 90 CW")
                .arg("-Make=MFBTestMake")
                .arg("-Model=MFBTestModel")
                .arg("-EXIF:DateTimeOriginal=2020:01:02 03:04:05")
                .arg(&src_path),
            "write source EXIF",
        );
        command_status_success(
            Command::new(crate::constants::TOOL_CJXL)
                .arg(&src_path)
                .arg(&dst_path)
                // The fixture edits EXIF. A JPEG reconstruction stream forbids that edit.
                .arg("--lossless_jpeg=0")
                .arg("--distance=0")
                .arg("--effort=1"),
            "encode source JXL",
        );
        command_status_success(
            Command::new(crate::constants::TOOL_EXIFTOOL)
                .arg("-overwrite_original")
                .arg("-IFD1:Orientation#=1")
                .arg(&dst_path),
            "write stale destination thumbnail orientation",
        );

        let codestream_orientation = exiftool_tag_value(&dst_path, "-JXL:Orientation");
        preserve_internal(&src_path, &dst_path)
            .unwrap_or_else(|err| panic!("preserve JXL metadata: {err}"));

        for tag in ["-EXIF:Orientation", "-XMP:Orientation"] {
            assert_eq!(
                exiftool_tag_value(&dst_path, tag),
                "",
                "JXL delivery metadata copy must not import {tag}"
            );
        }
        assert_eq!(
            exiftool_tag_value(&dst_path, "-JXL:Orientation"),
            codestream_orientation,
            "JXL delivery metadata copy must preserve codestream Orientation"
        );
        assert_eq!(exiftool_tag_value(&dst_path, "-Make"), "MFBTestMake");
        assert_eq!(exiftool_tag_value(&dst_path, "-Model"), "MFBTestModel");
        assert_eq!(
            exiftool_tag_value(&dst_path, "-DateTimeOriginal"),
            "2020:01:02 03:04:05"
        );
    }

    #[test]
    fn test_fix_quicktime_dates() {
        crate::test_ci_contract::require_ffmpeg_toolchain_in_ci("preserve_internal video dates");
        if !crate::test_ci_contract::exiftool_available_or_ci_panic() {
            return;
        }
        if which::which("ffmpeg").is_err() {
            return;
        }

        let temp = TempDir::new().unwrap_or_else(|e| panic!("error: {e:?}"));
        let src_path = temp.path().join("source.jpg");
        let dst_path = temp.path().join("output.mp4"); // Must have a video extension for logic to trigger

        // 1. Create a dummy source file
        let src_img_data = [
            0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x01,
            0x00, 0x60, 0x00, 0x60, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x08, 0x06, 0x06,
            0x07, 0x06, 0x05, 0x08, 0x07, 0x07, 0x07, 0x09, 0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D,
            0x0C, 0x0B, 0x0B, 0x0C, 0x19, 0x12, 0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F, 0x1E, 0x1D,
            0x1A, 0x1C, 0x1C, 0x20, 0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C, 0x23, 0x1C, 0x1C, 0x28,
            0x37, 0x29, 0x2C, 0x30, 0x31, 0x34, 0x34, 0x34, 0x1F, 0x27, 0x39, 0x3D, 0x38, 0x32,
            0x3C, 0x2E, 0x33, 0x34, 0x32, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x01, 0x00, 0x01,
            0x01, 0x01, 0x11, 0x00, 0xFF, 0xC4, 0x00, 0x14, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x09, 0xFF, 0xDA,
            0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0x50, 0xFF, 0xD9,
        ];
        fs::write(&src_path, src_img_data).unwrap();

        // Write a specific creation date to the source using ExifTool
        let test_date = "2023:01:01 12:00:00";
        let mut builder = crate::ExiftoolBuilder::new();
        builder
            .overwrite_original()
            .arg(format!("-EXIF:DateTimeOriginal={test_date}"))
            .input(&src_path)
            .build()
            .status()
            .unwrap();

        // 2. Create a valid destination MP4 using FFmpeg
        let ffmpeg = crate::common_utils::resolve_tool_path("ffmpeg")
            .expect("ffmpeg must pass the shared runtime health check for this test");
        let status = std::process::Command::new(ffmpeg)
            .arg("-y")
            .arg("-f")
            .arg("lavfi")
            .arg("-i")
            .arg("color=c=black:s=2x2")
            .arg("-frames:v")
            .arg("1")
            .arg("-c:v")
            .arg("libx264")
            .arg(&dst_path)
            .status()
            .unwrap();
        assert!(status.success(), "Failed to generate dummy MP4 for test");

        // 3. Call preserve_internal (which calls fix_quicktime_dates for video files)
        let result = preserve_internal(&src_path, &dst_path);
        if let Err(e) = &result {
            crate::media_conversion_gate::delivery_metadata_batch_audit(
                "delivery_metadata_xmp",
                format!("preserve_internal (video) failed: {e}"),
            );
        }
        assert!(
            result.is_ok(),
            "preserve_internal failed for video: {:?}",
            result.err()
        );

        // 4. Verify the dates were written to the destination MP4
        let mut check_builder = crate::ExiftoolBuilder::new();
        let output = check_builder
            .arg("-s3")
            .arg("-QuickTime:CreateDate")
            .input(&dst_path)
            .build()
            .output()
            .unwrap();

        let out_date = String::from_utf8_lossy(&output.stdout).trim().to_string();
        assert!(
            out_date.starts_with("2023:01:01 12:00:00"),
            "QuickTime:CreateDate was not synced correctly. Got: {out_date}"
        );
        assert!(
            exiftool_tag_value(&dst_path, "-XMP-photoshop:DateCreated").is_empty(),
            "QuickTime compatibility sync must not synthesize XMP DateCreated"
        );
        assert!(
            exiftool_tag_value(&dst_path, "-XMP-xmp:CreateDate").is_empty(),
            "QuickTime compatibility sync must not synthesize XMP CreateDate"
        );
    }

    #[test]
    fn test_get_best_date_from_source() {
        if !crate::test_ci_contract::exiftool_available_or_ci_panic() {
            return;
        }
        let temp = TempDir::new().unwrap();
        let src_path = temp.path().join("source_date.jpg");

        let src_img_data = [
            0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x01,
            0x00, 0x60, 0x00, 0x60, 0x00, 0x00, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x08, 0x06, 0x06,
            0x07, 0x06, 0x05, 0x08, 0x07, 0x07, 0x07, 0x09, 0x09, 0x08, 0x0A, 0x0C, 0x14, 0x0D,
            0x0C, 0x0B, 0x0B, 0x0C, 0x19, 0x12, 0x13, 0x0F, 0x14, 0x1D, 0x1A, 0x1F, 0x1E, 0x1D,
            0x1A, 0x1C, 0x1C, 0x20, 0x24, 0x2E, 0x27, 0x20, 0x22, 0x2C, 0x23, 0x1C, 0x1C, 0x28,
            0x37, 0x29, 0x2C, 0x30, 0x31, 0x34, 0x34, 0x34, 0x1F, 0x27, 0x39, 0x3D, 0x38, 0x32,
            0x3C, 0x2E, 0x33, 0x34, 0x32, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x01, 0x00, 0x01,
            0x01, 0x01, 0x11, 0x00, 0xFF, 0xC4, 0x00, 0x14, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x09, 0xFF, 0xDA,
            0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00, 0x50, 0xFF, 0xD9,
        ];
        fs::write(&src_path, src_img_data).unwrap();

        let test_date = "2023:01:01 12:00:00";
        let mut builder = crate::ExiftoolBuilder::new();
        builder
            .overwrite_original()
            .arg(format!("-EXIF:DateTimeOriginal={test_date}"))
            .input(&src_path)
            .build()
            .status()
            .unwrap();

        let best_date = get_best_date_from_source(&src_path).expect("date probe should succeed");
        assert_eq!(best_date.as_deref(), Some(test_date));
    }

    #[test]
    fn quicktime_date_sync_excludes_image_containers() {
        for image in [
            "image.jxl",
            "image.avif",
            "image.heic",
            "image.png",
            "image.webp",
        ] {
            assert!(
                !is_video_file(Path::new(image)),
                "image container must not receive fabricated QuickTime/EXIF dates: {image}"
            );
        }
        for video in ["video.mp4", "video.mov", "video.mkv"] {
            assert!(
                is_video_file(Path::new(video)),
                "video must remain classified: {video}"
            );
        }
    }
}

#[cfg(test)]
mod structural_repair_contract {
    include!("../../tests/internal/exif_structural_repair_contract.rs");
}
