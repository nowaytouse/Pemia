//! PNG genuineness validation and heuristic policy.
//!
//! Genuine PNGs are treated as lossless regardless of file size.
//! The retired environment flag cannot override structural PNG validation.

use crate::unified_error::{ImgQualityError, Result};
use std::io::BufReader;
use std::path::Path;

use super::format_detect::{FormatKind, detect_true_format, validate_format_forensic};

pub use crate::png_heuristic_enabled;

/// Legacy key retained for callers that recognize old settings. It has no effect.
pub const ENV_ENABLE_PNG_HEURISTIC: &str = "MFB_ENABLE_PNG_HEURISTIC";

/// Default effort for genuine PNG → lossless JXL encoding.
pub const PNG_LOSSLESS_JXL_EFFORT: u8 = 10;

/// Unaccounted bytes cannot be silently discarded when archiving a PNG.
pub const PNG_TRAILING_DATA: &str = "PNG has trailing data after IEND";
pub const PNG_EDIT_DATA: &str = "PNG has trailing data after IEND (Samsung SEF edit history cannot be preserved in a static image)";
pub const PNG_EXTRA_IEND: &str =
    "PNG has trailing data after IEND (additional data around a second PNG end marker)";
pub const PNG_RANGE_HINTS: &str =
    "PNG has trailing data after IEND (offset and length labels may refer to byte ranges)";

// Bound the additional scan for proven NUL padding on static inputs.
const MAX_ZERO_PADDING: usize = 1024 * 1024;
const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

/// Inspect physical PNG chunk headers without reading compressed pixels.
/// # Errors
/// Returns an error for invalid signatures, truncated chunks or file access failures.
pub fn has_matching_chunk(path: &Path, mut matches: impl FnMut(&[u8]) -> bool) -> Result<bool> {
    inspect_chunks(path, |kind, _, _| Ok(matches(kind)))
}

// A few writers omit the entire Adler-32 footer. Never accept a partial
// DEFLATE stream or discard bytes from an existing checksum.
fn icc_without_adler(payload: &[u8]) -> Option<Vec<u8>> {
    rgb_profile(payload, false)
}

fn rgb_profile(payload: &[u8], with_adler: bool) -> Option<Vec<u8>> {
    use flate2::{Decompress, FlushDecompress, Status};
    let name = payload.iter().position(|&b| b == 0)?;
    if !(1..=79).contains(&name) {
        return None;
    }
    let [0, 0, cmf, flg, raw @ ..] = &payload[name..] else {
        return None;
    };
    if cmf & 15 != 8
        || cmf >> 4 > 7
        || flg & 32 != 0
        || !u16::from_be_bytes([*cmf, *flg]).is_multiple_of(31)
    {
        return None;
    }
    let mut profile = vec![0; crate::constants::ICC_SEARCH_LIMIT_BYTES + 1];
    let stream = if with_adler {
        &payload[name + 2..]
    } else {
        raw
    };
    let mut decoder = Decompress::new(with_adler);
    let status = decoder
        .decompress(stream, &mut profile, FlushDecompress::Finish)
        .ok()?;
    let size = usize::try_from(decoder.total_out()).ok()?;
    if status != Status::StreamEnd
        || usize::try_from(decoder.total_in()).ok()? != stream.len()
        || !(132..profile.len()).contains(&size)
        || profile[..4] != u32::try_from(size).ok()?.to_be_bytes()
        || &profile[16..20] != b"RGB "
        || &profile[36..40] != b"acsp"
    {
        return None;
    }
    profile.truncate(size);
    Some(profile)
}

/// Recover an intact RGB profile only from a single CRC-verified PNG iCCP
/// before PLTE and IDAT. The caller still has to prove the JXL profile.
/// # Errors
/// Returns an error when the PNG chunks cannot be read.
pub fn icc_without_zlib_checksum(path: &Path) -> Result<Option<Vec<u8>>> {
    use std::io::Read;
    let mut profile = None;
    let mut late = false;
    let blocked = inspect_chunks(path, |kind, len, reader| {
        late |= matches!(kind, b"PLTE" | b"IDAT");
        if kind != b"iCCP" {
            return Ok(false);
        }
        if late || profile.is_some() || len as usize > crate::constants::ICC_SEARCH_LIMIT_BYTES {
            return Ok(true);
        }
        let mut payload = vec![0; len as usize];
        let mut crc = [0; 4];
        reader.read_exact(&mut payload)?;
        reader.read_exact(&mut crc)?;
        reader.seek_relative(-i64::from(len) - 4)?;
        let mut hash = crc32fast::Hasher::new();
        hash.update(kind);
        hash.update(&payload);
        if hash.finalize().to_be_bytes() != crc {
            return Ok(true);
        }
        profile = icc_without_adler(&payload);
        Ok(profile.is_none())
    })?;
    Ok(if blocked { None } else { profile })
}

/// Restrict HDR replacement to a single explicit full-range Rec.2100 RGB declaration.
/// Competing profiles, mastering data and auxiliary chunks need independent proofs.
/// # Errors
/// Returns an error if the PNG chunk inventory cannot be read.
pub fn archival_hdr(path: &Path) -> Result<Option<[u8; 4]>> {
    use std::io::Read;
    let mut transfer = None;
    let mut pixels = false;
    let blocked = inspect_chunks(path, |kind, len, file| {
        Ok(match kind {
            b"IHDR" if len == 13 => {
                let mut header = [0; 13];
                file.read_exact(&mut header)?;
                file.seek_relative(-13)?;
                header[8] != 16 || !matches!(header[9], 2 | 6)
            }
            b"cICP" if len == 4 && transfer.is_none() && !pixels => {
                let mut cicp = [0; 4];
                file.read_exact(&mut cicp)?;
                file.seek_relative(-4)?;
                transfer = Some(cicp);
                !matches!(cicp, [9, 16 | 18, 0, 1])
            }
            b"IDAT" => {
                pixels = true;
                false
            }
            b"IEND" | b"tIME" => false,
            _ => true,
        })
    })?;
    Ok(if blocked || !pixels { None } else { transfer })
}

/// Decode simple PNG text after the keyword. Language-tagged text requires
/// separate handling so that an overlay cannot silently discard its language.
pub(crate) fn plain_text(
    kind: &[u8],
    payload: &[u8],
    remaining: &mut usize,
) -> Result<Option<String>> {
    let latin1 = |bytes: &[u8]| bytes.iter().copied().map(char::from).collect::<String>();
    let value = match (kind, payload) {
        (b"tEXt", bytes) => {
            *remaining = remaining
                .checked_sub(bytes.len())
                .ok_or_else(|| invalid_png("PNG text exceeds remaining budget"))?;
            latin1(bytes)
        }
        (b"zTXt", [0, encoded @ ..]) => latin1(
            &super::image_detection::decompress_png_text_bounded(encoded, remaining)?,
        ),
        (b"iTXt", [0 | 1, 0, 0, 0, ..]) => {
            let bytes = xmp_text(payload, remaining)?;
            let Ok(value) = std::str::from_utf8(&bytes) else {
                return Ok(None);
            };
            value.to_owned()
        }
        _ => return Ok(None),
    };
    // Multiline parameters and empty strings are meaningful PNG fields.
    // Keep CR out of this path because XML readers normalize it to LF.
    Ok((!value
        .chars()
        .any(|c| c.is_control() && !matches!(c, '\n' | '\t')))
    .then_some(value))
}

pub(crate) fn xmp_text<'a>(
    data: &'a [u8],
    remaining: &mut usize,
) -> Result<std::borrow::Cow<'a, [u8]>> {
    let [compressed @ (0 | 1), 0, text @ ..] = data else {
        return Err(invalid_png("invalid XMP compression fields"));
    };
    let text = text
        .splitn(3, |&b| b == 0)
        .nth(2)
        .ok_or_else(|| invalid_png("invalid XMP iTXt header"))?;
    if *compressed == 1 {
        Ok(super::image_detection::decompress_png_text_bounded(text, remaining)?.into())
    } else {
        *remaining = remaining
            .checked_sub(text.len())
            .ok_or_else(|| invalid_png("XMP text exceeds remaining budget"))?;
        Ok(text.into())
    }
}

// Preserve the original XML bytes regardless of the text carrier.
pub(crate) fn xmp_payload<'a>(
    kind: &[u8],
    data: &'a [u8],
    remaining: &mut usize,
) -> Result<std::borrow::Cow<'a, [u8]>> {
    match (kind, data) {
        (b"iTXt", _) => xmp_text(data, remaining),
        (b"tEXt", _) => {
            *remaining = remaining
                .checked_sub(data.len())
                .ok_or_else(|| invalid_png("XMP text exceeds remaining budget"))?;
            Ok(data.into())
        }
        (b"zTXt", [0, compressed @ ..]) => {
            Ok(super::image_detection::decompress_png_text_bounded(compressed, remaining)?.into())
        }
        _ => Err(invalid_png("Invalid PNG XMP text carrier")),
    }
}

/// Inspect bounded declarations without inflating IDAT, including for APNG.
pub(crate) fn presentation_reason(path: &Path, pixel_jxl: bool) -> Result<Option<&'static str>> {
    // The JXL pixel route cannot prove the declared density or aspect ratio.
    // Exact PNG/APNG delivery still has its own container verification.
    if pixel_jxl && has_matching_chunk(path, |kind| kind == b"pHYs")? {
        return Ok(Some(
            "PNG pHYs density or pixel aspect ratio is unverified in JXL. Original retained",
        ));
    }
    inspect_declarations(path, false)
}

pub(crate) fn has_xmp_provenance(path: &Path) -> Result<bool> {
    Ok(inspect_declarations(path, true)?.is_some())
}

fn inspect_declarations(path: &Path, provenance_only: bool) -> Result<Option<&'static str>> {
    use super::special_media::{HDR, SPATIAL, xmp_reason};
    use std::io::Read;
    let mut reason = None;
    let mut remaining = crate::constants::PNG_TEXT_CHUNK_SIZE_LIMIT;
    inspect_chunks(path, |kind, len, file| {
        reason = match kind {
            b"sTER" | b"mDCV" | b"cLLI" | b"cICP" if provenance_only => None,
            b"sTER" => Some(SPATIAL),
            b"mDCV" | b"cLLI" => Some(HDR),
            b"cICP" => {
                if len != 4 {
                    return Err(invalid_png("invalid PNG cICP length"));
                }
                let mut cicp = [0; 4];
                file.read_exact(&mut cicp)?;
                file.seek_relative(-4)?;
                matches!(cicp[1], 16 | 18).then_some(HDR)
            }
            b"iTXt" | b"tEXt" | b"zTXt" if len >= 18 => {
                let mut keyword = [0; 18];
                file.read_exact(&mut keyword)?;
                file.seek_relative(-18)?;
                if &keyword != b"XML:com.adobe.xmp\0" {
                    return Ok(false);
                }
                if len as usize > crate::constants::PNG_TEXT_CHUNK_SIZE_LIMIT {
                    reason = Some("PNG XMP exceeds the inspection limit. Original retained");
                    return Ok(true);
                }
                let mut data = vec![0; len as usize];
                file.read_exact(&mut data)?;
                file.seek_relative(-i64::from(len))?;
                let packet = xmp_payload(kind, &data[18..], &mut remaining)?;
                if provenance_only {
                    crate::metadata::xmp_references_manifest(&packet)
                        .then_some("PNG XMP provenance")
                } else {
                    xmp_reason(&packet)
                }
            }
            _ => None,
        };
        Ok(reason.is_some())
    })?;
    Ok(reason)
}

pub(crate) const PNG_IPTC: &[u8] = b"Raw profile type iptc\0";

// ImageMagick stores Photoshop resources as a length and hex lines. Only
// relocate self-contained IPTC records (0x0404) and their digests (0x0425).
fn iptc_resources(text: &[u8]) -> Option<Vec<u8>> {
    let mut fields = std::str::from_utf8(text).ok()?.split_ascii_whitespace();
    match fields.next()? {
        "iptc" => {}
        "IPTC" if fields.next()? == "profile" => {}
        _ => return None,
    }
    let size = fields.next()?.parse::<usize>().ok()?;
    let hex: String = fields.collect();
    if size.checked_mul(2)? != hex.len() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let bytes = hex
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok())
        .collect::<Option<Vec<_>>>()?;
    let mut rest = bytes.as_slice();
    let mut has_iptc = false;
    while !rest.is_empty() {
        rest = rest.strip_prefix(b"8BIM")?;
        let [4, id @ (4 | 0x25), name_len, ..] = rest else {
            return None;
        };
        let start = 2 + (usize::from(*name_len) + 1).next_multiple_of(2);
        let len = usize::try_from(u32::from_be_bytes(
            rest.get(start..start + 4)?.try_into().ok()?,
        ))
        .ok()?;
        if len == 0 || (*id == 0x25 && len != 16) {
            return None;
        }
        has_iptc |= *id == 4;
        rest = rest.get((start + 4).checked_add(len)?.checked_add(len % 2)?..)?;
    }
    has_iptc.then_some(bytes)
}

pub(crate) fn exif_and_iptc(path: &Path) -> Result<(bool, Option<Vec<u8>>)> {
    use std::io::Read;
    let mut exif = false;
    let mut resources = None;
    inspect_chunks(path, |kind, len, reader| {
        exif |= kind == b"eXIf";
        if kind != b"zTXt" || (len as usize) < PNG_IPTC.len() {
            return Ok(false);
        }
        let mut name = [0; PNG_IPTC.len()];
        reader.read_exact(&mut name)?;
        reader.seek_relative(
            -i64::try_from(PNG_IPTC.len()).map_err(|_| invalid_png("IPTC keyword too long"))?,
        )?;
        if name != PNG_IPTC {
            return Ok(false);
        }
        let budget = crate::constants::PNG_TEXT_CHUNK_SIZE_LIMIT;
        if resources.is_some() || len as usize > budget {
            return Err(invalid_png("Duplicate or oversized PNG IPTC profile"));
        }
        let mut chunk = vec![0; len as usize];
        reader.read_exact(&mut chunk)?;
        reader.seek_relative(-i64::from(len))?;
        let Some((&0, compressed)) = chunk[PNG_IPTC.len()..].split_first() else {
            return Err(invalid_png("Invalid PNG IPTC compression method"));
        };
        let mut decoder = flate2::Decompress::new(true);
        let mut text = Vec::with_capacity(budget + 1);
        if !matches!(
            decoder.decompress_vec(compressed, &mut text, flate2::FlushDecompress::Finish),
            Ok(flate2::Status::StreamEnd)
        ) || decoder.total_in() != compressed.len() as u64
            || text.len() > budget
        {
            return Err(invalid_png(
                "Invalid or oversized compressed PNG IPTC profile",
            ));
        }
        resources = Some(
            iptc_resources(&text)
                .ok_or_else(|| invalid_png("Unsupported PNG IPTC resource layout"))?,
        );
        Ok(false)
    })?;
    if exif && resources.is_some() {
        return Err(invalid_png(
            "PNG has both EXIF and a separate Photoshop profile; cannot safely combine them",
        ));
    }
    Ok((exif, resources))
}

pub(crate) fn inspect_chunks(
    path: &Path,
    mut matches: impl FnMut(&[u8], u32, &mut BufReader<std::fs::File>) -> Result<bool>,
) -> Result<bool> {
    use std::io::Read;
    let mut file = BufReader::new(crate::io_utils::open_regular_nofollow(path)?);
    let total_len = file.get_ref().metadata()?.len();
    let mut signature = [0_u8; 8];
    file.read_exact(&mut signature)?;
    if &signature != PNG_SIGNATURE {
        return Err(invalid_png("invalid PNG signature while inspecting chunks"));
    }

    let mut consumed = 8u64;
    loop {
        let mut header = [0_u8; 8];
        file.read_exact(&mut header)?;
        let payload_len = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        let chunk_type = &header[4..8];
        consumed = consumed
            .checked_add(12 + u64::from(payload_len))
            .filter(|end| *end <= total_len)
            .ok_or_else(|| invalid_png("truncated PNG chunk"))?;
        if matches(chunk_type, payload_len, &mut file)? {
            return Ok(true);
        }
        if chunk_type == b"IEND" {
            return Ok(false);
        }
        file.seek_relative(i64::from(payload_len) + 4)?;
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ApngAnimationInfo {
    /// Number of `fcTL` frames validated against `acTL`.
    pub frame_count: u32,
    /// Declared play count; zero means infinite looping.
    pub num_plays: u32,
    /// Sum of validated `fcTL` frame delays.
    pub duration_secs: f64,
    /// True only if the first fcTL precedes IDAT. Otherwise the full default
    /// image is an independent presentation, outside all timed frames.
    pub first_frame_uses_idat: bool,
}

fn invalid_png(message: impl Into<String>) -> ImgQualityError {
    ImgQualityError::AnalysisError(message.into())
}

/// Validate APNG control structure, CRCs, sequence numbers and frame timing.
/// A valid static PNG returns `Ok(None)`.
///
/// # Errors
/// Returns an error when PNG or APNG structure is malformed.
pub fn parse_apng_animation(data: &[u8]) -> Result<Option<ApngAnimationInfo>> {
    Ok(inspect_png(data, None)?.map(|p| p.info))
}

pub(super) fn confirmed_static_only(path: &Path) -> Result<bool> {
    let data = super::modern_lossy_static::read_static_probe_input(path)?;
    Ok(parse_apng_animation(&data)?.is_none_or(|a| a.frame_count == 1 && a.first_frame_uses_idat))
}

pub(super) const SEPARATE_DEFAULT: &str =
    "APNG has a separate default image outside playback. Preserve the original container";

pub(super) struct ApngPresentation {
    pub info: ApngAnimationInfo,
    pub flat_limit: Option<&'static str>,
}

impl ApngPresentation {
    // A single participating image uses the regular static PNG checks.
    pub(super) const fn archive_limit(&self) -> Option<&'static str> {
        if self.info.frame_count == 1 && self.info.first_frame_uses_idat {
            None
        } else {
            self.flat_limit
        }
    }
}

pub(super) fn apng_presentation(path: &Path) -> Result<Option<ApngPresentation>> {
    let mut declared = false;
    has_matching_chunk(path, |kind| {
        declared = kind == b"acTL";
        declared || kind == b"IDAT"
    })?;
    if !declared {
        return Ok(None);
    }
    inspect_png(
        &super::modern_lossy_static::read_static_probe_input(path)?,
        None,
    )
}

// Only small, self-contained metadata records qualify. Preserve every
// byte, including framing, in an independently verified JXL XML box.
const MAX_ARCHIVE_TRAILER: usize = 4096;

// Only accept a self-contained SEF directory. Each reverse offset must point
// to the next record with no gaps, aliases or unaccounted bytes.
pub(crate) fn visit_samsung_records<'a>(
    tail: &'a [u8],
    mut visit: impl FnMut(&[u8], &[u8], &'a [u8]) -> Option<()>,
) -> Option<()> {
    let word = |bytes: &[u8]| usize::try_from(u32::from_le_bytes(bytes.try_into().ok()?)).ok();
    let (body, footer) = tail.split_at_checked(tail.len().checked_sub(8)?)?;
    let size = word(&footer[..4])?;
    if &footer[4..] != b"SEFT" || !matches!(size, 24 | 36 | 48) {
        return None;
    }
    let (mut records, dir) = body.split_at_checked(body.len().checked_sub(size)?)?;
    if &dir[..4] != b"SEFH"
        || !matches!(&dir[4..8], [100..=109, 0, 0, 0])
        || word(&dir[8..12])? != (size - 12) / 12
    {
        return None;
    }
    for entry in dir[12..].as_chunks::<12>().0 {
        if word(&entry[4..8])? != records.len() {
            return None;
        }
        let (record, rest) = records.split_at_checked(word(&entry[8..])?)?;
        records = rest;
        if record.get(..4)? != &entry[..4] {
            return None;
        }
        let (name, value) = record
            .get(8..)?
            .split_at_checked(word(record.get(4..8)?)?)?;
        visit(&entry[..4], name, value)?;
    }
    records.is_empty().then_some(())
}

pub(crate) fn samsung_capture_info(tail: &[u8]) -> Option<&[u8]> {
    if tail.len() > MAX_ARCHIVE_TRAILER {
        return None;
    }
    // A repeated IEND may precede the entire SEF block. Keep it in the archive packet.
    let tail = tail.strip_prefix(EMPTY_IEND).unwrap_or(tail);
    let mut capture = None;
    let mut app = false;
    let mut mode = false;
    visit_samsung_records(tail, |tag, name, value| {
        match (tag, name) {
            (b"\0\0\x51\x0c", b"Samsung_Capture_Info")
                if capture.is_none()
                    && (1..=64).contains(&value.len())
                    && value.iter().all(|b| matches!(b, 32..=126)) =>
            {
                capture = Some(value);
            }
            (b"\0\0\x61\x0c", b"Camera_Capture_Mode_Info")
                if !mode
                    && (1..=10).contains(&value.len())
                    && value.iter().all(u8::is_ascii_digit) =>
            {
                mode = true;
            }
            (b"\0\0\xa1\x0d", b"Captured_App_Info") if !app && is_capture_json(value, true) => {
                app = true;
            }
            _ => return None,
        }
        Some(())
    })?;
    capture
}

fn is_capture_metadata(tail: &[u8]) -> bool {
    if samsung_capture_info(tail).is_some() {
        return true;
    }
    // Framed, length-delimited metadata only. Do not accept a JSON prefix
    // followed by binary content, nested attachments or presentation hints.
    if !(21..=MAX_ARCHIVE_TRAILER).contains(&tail.len()) {
        return false;
    }
    let end = tail.len() - 15;
    let json = &tail[4..end];
    if !tail[..4].iter().all(u8::is_ascii_alphabetic)
        || !tail[end + 4..].iter().all(|b| matches!(b, 32..=126))
        || tail[end..end + 4] != u32::try_from(json.len()).unwrap_or_default().to_be_bytes()
        || !json.starts_with(b"{\"")
        || !json.ends_with(b"}")
    {
        return false;
    }
    is_capture_json(json, false)
}

fn is_capture_json(json: &[u8], app_record: bool) -> bool {
    if crate::common_utils::validate_unique_json_members(json).is_err() {
        return false;
    }
    let Ok(serde_json::Value::Object(fields)) = serde_json::from_slice(json) else {
        return false;
    };
    if app_record {
        return fields
            .get("packageName")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|name| {
                name.contains('.')
                    && name.split('.').all(|part| {
                        !part.is_empty()
                            && part.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    })
            })
            && fields
                .keys()
                .all(|k| matches!(k.as_str(), "packageName" | "version"))
            && fields
                .get("version")
                .is_none_or(|v| v.is_string() || v.is_u64());
    }
    (1..=32).contains(&fields.len())
        && fields.iter().all(|(key, value)| {
            let mut key = key.to_ascii_lowercase();
            key.retain(|c| c.is_ascii_alphanumeric());
            !key.is_empty()
                && ![
                    "video",
                    "motion",
                    "livephoto",
                    "microimage",
                    "audio",
                    "thumbnail",
                    "previewimage",
                    "hdr",
                    "depth",
                    "stereo",
                    "spatial",
                    "orientation",
                    "rotation",
                    "projection",
                    "gainmap",
                    "offset",
                    "byterange",
                    "attachment",
                    "photoeditorreeditdata",
                    "originalpathhashkey",
                ]
                .iter()
                .any(|tag| key.contains(tag))
                && !matches!(
                    value,
                    serde_json::Value::Array(_) | serde_json::Value::Object(_)
                )
        })
}

const EMPTY_IEND: &[u8] = b"\0\0\0\0IEND\xaeB\x60\x82";

// A partially filled 1 KiB output block can repeat bytes from the same
// positions in the previous block. Archive them only if they came from a
// complete, checksummed pixel stream, never from another chunk or attachment.
fn repeated_idat_padding(data: &[u8], first_idat: usize, tail: &[u8]) -> bool {
    use flate2::{Decompress, FlushDecompress, Status};

    const BLOCK: usize = 1024;
    // The previous block must contain the entire copy inside the final
    // IDAT payload, excluding its Adler-32, chunk CRC and the IEND.
    const BEFORE_END: usize = 4 + 4 + EMPTY_IEND.len();
    if !(128..=BLOCK - BEFORE_END).contains(&tail.len())
        || !data.len().is_multiple_of(BLOCK)
        || data.len() < 2 * BLOCK
        || !data[data.len() - 2 * BLOCK..data.len() - BLOCK].ends_with(tail)
        || tail.iter().all(|&b| b == 0)
        || tail.windows(6).any(|v| v.eq_ignore_ascii_case(b"offset"))
        || tail.windows(4).any(|v| {
            matches!(
                v,
                b"\x89PNG"
                    | b"IEND"
                    | b"IDAT"
                    | b"SEFH"
                    | b"SEFT"
                    | b"ftyp"
                    | b"RIFF"
                    | b"PK\x03\x04"
            )
        })
        || tail.windows(2).any(|v| matches!(v, b"\xff\xd8" | b"{\""))
    {
        return false;
    }

    // This proof covers only non-interlaced 8-bit RGB(A) scanlines.
    let [8, color @ (2 | 6), 0, 0, 0] = data[24..29] else {
        return false;
    };
    let word = |s: &[u8]| u32::from_be_bytes([s[0], s[1], s[2], s[3]]);
    let stride = u64::from(word(&data[16..])) * if color == 2 { 3 } else { 4 } + 1;
    let Some(size) = stride.checked_mul(u64::from(word(&data[20..]))) else {
        return false;
    };
    if size > crate::constants::MAX_IMAGE_ANALYSIS_FILE_SIZE {
        return false;
    }
    // inspect_png has already checked these chunk bounds and CRCs.
    let mut chunks = &data[first_idat..data.len() - tail.len() - EMPTY_IEND.len()];
    let mut zlib = Decompress::new(true);
    let mut buffer = [0; 8192];
    while !chunks.is_empty() {
        if &chunks[4..8] != b"IDAT" {
            return false;
        }
        let len = word(chunks) as usize;
        let mut input = &chunks[8..8 + len];
        chunks = &chunks[12 + len..];
        if chunks.is_empty() && len < BLOCK - EMPTY_IEND.len() - 4 {
            return false;
        }
        loop {
            let before = (zlib.total_in(), zlib.total_out());
            let Ok(status) = zlib.decompress(input, &mut buffer, FlushDecompress::None) else {
                return false;
            };
            if zlib.total_out() > size {
                return false;
            }
            let Ok(consumed) = usize::try_from(zlib.total_in() - before.0) else {
                return false;
            };
            input = &input[consumed..];
            if status == Status::StreamEnd {
                return input.is_empty() && chunks.is_empty() && zlib.total_out() == size;
            }
            if input.is_empty() && zlib.total_out() - before.1 < buffer.len() as u64 {
                break;
            }
            if consumed == 0 && zlib.total_out() == before.1 {
                return false;
            }
        }
    }
    false
}

// Admission and delivery must agree, including when no tool warning is emitted.
fn needs_trailer_packet(tail: &[u8]) -> Result<bool> {
    if tail == EMPTY_IEND || (tail.len() <= MAX_ZERO_PADDING && tail.iter().all(|&b| b == 0)) {
        return Ok(false);
    }
    if is_capture_metadata(tail) {
        return Ok(true);
    }
    let reason = if tail.starts_with(PNG_SIGNATURE) {
        format!("{PNG_TRAILING_DATA} (additional PNG signature)")
    } else if tail.len() > MAX_ZERO_PADDING {
        format!("{PNG_TRAILING_DATA} (trailer exceeds padding scan limit)")
    } else if tail.ends_with(b"SEFT") && tail.windows(4).any(|v| v == b"SEFH") {
        // An edit record may refer to the original by hash. Never treat it as capture metadata.
        const EDIT: &[u8] = b"\0\0\xa1\x0b\x18\0\0\0PhotoEditor_Re_Edit_Data";
        if tail.windows(EDIT.len()).any(|v| v == EDIT) {
            PNG_EDIT_DATA.to_owned()
        } else {
            format!(
                "{PNG_TRAILING_DATA} (SEF directory contains invalid, unsupported or non-static records)"
            )
        }
    } else if tail.windows(EMPTY_IEND.len()).any(|v| v == EMPTY_IEND) {
        PNG_EXTRA_IEND.to_owned()
    } else if tail
        .windows(8)
        .any(|v| v.eq_ignore_ascii_case(b"\"offset\""))
        && tail
            .windows(8)
            .any(|v| v.eq_ignore_ascii_case(b"\"length\""))
    {
        PNG_RANGE_HINTS.to_owned()
    } else {
        format!("{PNG_TRAILING_DATA} (unrecognized nonzero trailer)")
    };
    tracing::debug!(
        trailer_bytes = tail.len(),
        reason,
        "Retaining PNG with trailing data"
    );
    Err(invalid_png(reason))
}

pub(crate) fn archive_trailer(path: &Path) -> Result<Option<Vec<u8>>> {
    use std::io::{BufRead, Read, Seek};
    let mut tail = None;
    inspect_chunks(path, |kind, len, reader| {
        if kind != b"IEND" {
            return Ok(false);
        }
        if len != 0 {
            return Err(invalid_png("Nonempty PNG end marker"));
        }
        let mut crc = [0; 4];
        reader.read_exact(&mut crc)?;
        if crc != EMPTY_IEND[8..] {
            return Err(invalid_png("Invalid PNG end marker CRC"));
        }
        // Keep the no-trailer path header-only. For a trailer, validate the PNG
        // and its tail together on the original no-follow file handle.
        if !reader.fill_buf()?.is_empty() {
            let limit = crate::constants::MAX_IMAGE_ANALYSIS_FILE_SIZE;
            let size = reader.get_ref().metadata()?.len();
            if size > limit
                || size.saturating_sub(reader.stream_position()?) > MAX_ZERO_PADDING as u64
            {
                return Err(invalid_png("PNG exceeds the static trailer analysis limit"));
            }
            reader.rewind()?;
            let mut data = Vec::new();
            reader.take(size + 1).read_to_end(&mut data)?;
            let mut layout = StaticLayout::default();
            if data.len() as u64 != size
                || inspect_png(&data, Some(&mut layout))?.is_some()
                || layout.trailer_len == 0
            {
                return Err(invalid_png(
                    "PNG trailer requires an unchanged static image",
                ));
            }
            if layout.metadata_trailer {
                tail = Some(data.split_off(data.len() - layout.trailer_len));
            }
        }
        Ok(true)
    })?;
    Ok(tail)
}

#[derive(Default)]
struct StaticLayout {
    profile_crc: Option<(usize, [u8; 4])>,
    first_idat: Option<usize>,
    exif: Option<std::ops::Range<usize>>,
    trailer_len: usize,
    metadata_trailer: bool,
    duplicate_exif: Option<std::ops::Range<usize>>,
}

// Only the static pixel encoder can consume a corrected copy. Other callers
// (including APNG and decoder output verification) retain strict parsing.
#[allow(clippy::similar_names)]
fn inspect_png(
    data: &[u8],
    mut layout: Option<&mut StaticLayout>,
) -> Result<Option<ApngPresentation>> {
    if data.get(..8) != Some(PNG_SIGNATURE) {
        return Err(invalid_png("Invalid PNG signature"));
    }

    let mut pos = 8usize;
    let mut canvas = None;
    let mut animation = None;
    let mut frame_count = 0u32;
    let mut next_sequence = 0u32;
    let mut duration_secs = 0.0f64;
    let mut saw_idat = false;
    let mut idat_section_closed = false;
    let mut saw_fdat = false;
    let mut frame_has_data = false;
    let mut first_frame_uses_idat = false;
    let mut flat_limit = None;
    let mut saw_iend = false;
    let mut competing_profile = false;

    while pos < data.len() {
        let header = data
            .get(
                pos..pos
                    .checked_add(8)
                    .ok_or_else(|| invalid_png("PNG offset overflow"))?,
            )
            .ok_or_else(|| invalid_png("PNG chunk header is truncated"))?;
        let length_u32 = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        if length_u32 > 0x7fff_ffff {
            return Err(invalid_png(
                "PNG chunk length exceeds the specification limit",
            ));
        }
        let length = usize::try_from(length_u32)
            .map_err(|_| invalid_png("PNG chunk length does not fit this platform"))?;
        let chunk_type = [header[4], header[5], header[6], header[7]];
        if !chunk_type.iter().all(u8::is_ascii_alphabetic) || !chunk_type[2].is_ascii_uppercase() {
            return Err(invalid_png(
                "PNG chunk type contains invalid bytes or reserved bit",
            ));
        }
        let payload_start = pos
            .checked_add(8)
            .ok_or_else(|| invalid_png("PNG payload offset overflow"))?;
        let crc_start = payload_start
            .checked_add(length)
            .ok_or_else(|| invalid_png("PNG payload length overflow"))?;
        let next = crc_start
            .checked_add(4)
            .ok_or_else(|| invalid_png("PNG CRC offset overflow"))?;
        let payload = data
            .get(payload_start..crc_start)
            .ok_or_else(|| invalid_png("PNG chunk payload is truncated"))?;
        let crc = data
            .get(crc_start..next)
            .ok_or_else(|| invalid_png("PNG chunk CRC is truncated"))?;
        let expected_crc = u32::from_be_bytes([crc[0], crc[1], crc[2], crc[3]]);
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(&chunk_type);
        hasher.update(payload);
        let actual_crc = hasher.finalize();
        if actual_crc != expected_crc
            && let Some(info) = layout.as_deref_mut()
            && chunk_type == *b"iCCP"
            && !saw_idat
            && !competing_profile
            && matches!(data.get(25), Some(2 | 6))
            && length <= crate::constants::ICC_SEARCH_LIMIT_BYTES
            && crc32fast::hash(payload) == expected_crc
            && rgb_profile(payload, true).is_some()
        {
            // A writer hashed the payload alone. The independent zlib checksum must also match.
            info.profile_crc = Some((crc_start, actual_crc.to_be_bytes()));
        } else if actual_crc != expected_crc {
            return Err(invalid_png(format!(
                "PNG {} chunk CRC mismatch",
                String::from_utf8_lossy(&chunk_type)
            )));
        }
        if matches!(
            &chunk_type,
            b"iCCP" | b"sRGB" | b"cICP" | b"gAMA" | b"cHRM" | b"PLTE" | b"acTL"
        ) {
            if layout.as_ref().is_some_and(|l| l.profile_crc.is_some())
                && (competing_profile || chunk_type != *b"iCCP")
            {
                return Err(invalid_png(
                    "Conflicting color or animation data in damaged PNG",
                ));
            }
            competing_profile = true;
        }

        if canvas.is_none() {
            if chunk_type != *b"IHDR" || payload.len() != 13 {
                return Err(invalid_png("PNG must begin with a 13-byte IHDR chunk"));
            }
            let width = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
            let height = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let bit_depth = payload[8];
            let color_type = payload[9];
            let valid_depth = match color_type {
                0 => [1, 2, 4, 8, 16].contains(&bit_depth),
                2 | 4 | 6 => [8, 16].contains(&bit_depth),
                3 => [1, 2, 4, 8].contains(&bit_depth),
                _ => false,
            };
            if width == 0
                || height == 0
                || width > 0x7fff_ffff
                || height > 0x7fff_ffff
                || !valid_depth
                || payload[10] != 0
                || payload[11] != 0
                || payload[12] > 1
            {
                return Err(invalid_png(
                    "PNG IHDR contains invalid dimensions or format fields",
                ));
            }
            canvas = Some((width, height));
            pos = next;
            continue;
        }
        if chunk_type == *b"IHDR" {
            return Err(invalid_png("PNG contains more than one IHDR chunk"));
        }

        // Keep the declaration with the same CRC-checked snapshot as the frame
        // controls. RGBA8 playback cannot prove the physical display or color intent.
        match &chunk_type {
            b"pHYs" => flat_limit = Some("APNG pixel aspect or density requires exact repacking"),
            b"cICP" | b"gAMA" | b"cHRM" | b"iCCP" | b"cLLI" | b"mDCV" | b"sRGB" | b"sBIT"
            | b"bKGD" => {
                flat_limit
                    .get_or_insert("APNG color or background declarations require exact repacking");
            }
            _ => (),
        }
        if saw_idat && chunk_type != *b"IDAT" {
            idat_section_closed = true;
        }
        if let Some(info) = layout.as_deref_mut() {
            if chunk_type == *b"IDAT" {
                info.first_idat.get_or_insert(pos);
            } else if chunk_type == *b"eXIf" {
                if let Some(first) = &info.exif {
                    // Only a byte-identical second copy straddling IDAT is redundant.
                    if info.first_idat.is_none_or(|idat| first.end > idat)
                        || info.duplicate_exif.is_some()
                        || data[first.clone()] != data[pos..next]
                    {
                        return Err(invalid_png("conflicting or ambiguous PNG eXIf chunks"));
                    }
                    info.duplicate_exif = Some(pos..next);
                } else {
                    info.exif = Some(pos..next);
                }
            }
        }
        match &chunk_type {
            b"acTL" => {
                if animation.is_some() || saw_idat || payload.len() != 8 {
                    return Err(invalid_png(
                        "APNG acTL must be unique, 8 bytes long, and precede IDAT",
                    ));
                }
                let declared_frames =
                    u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                if declared_frames == 0 {
                    return Err(invalid_png("APNG acTL declares zero frames"));
                }
                let num_plays =
                    u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                animation = Some((declared_frames, num_plays));
            }
            b"fcTL" => {
                if animation.is_none()
                    || payload.len() != 26
                    || (!frame_has_data && frame_count > 0)
                {
                    return Err(invalid_png("APNG contains an invalid fcTL frame boundary"));
                }
                let sequence = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                if sequence != next_sequence {
                    return Err(invalid_png("APNG fcTL sequence has a gap or duplicate"));
                }
                next_sequence = next_sequence
                    .checked_add(1)
                    .ok_or_else(|| invalid_png("APNG sequence number overflow"))?;
                let width = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
                let height = u32::from_be_bytes([payload[8], payload[9], payload[10], payload[11]]);
                let x = u32::from_be_bytes([payload[12], payload[13], payload[14], payload[15]]);
                let y = u32::from_be_bytes([payload[16], payload[17], payload[18], payload[19]]);
                let Some((canvas_width, canvas_height)) = canvas else {
                    return Err(invalid_png(
                        "APNG frame appeared before PNG canvas metadata",
                    ));
                };
                if width == 0
                    || height == 0
                    || x.checked_add(width)
                        .is_none_or(|right| right > canvas_width)
                    || y.checked_add(height)
                        .is_none_or(|bottom| bottom > canvas_height)
                    || payload[24] > 2
                    || payload[25] > 1
                {
                    return Err(invalid_png(
                        "APNG fcTL contains invalid frame geometry or mode",
                    ));
                }
                // IDAT describes the full IHDR canvas. The first fdAT frame
                // following a separate default image may use a subrect.
                if !saw_idat && (width, height, x, y) != (canvas_width, canvas_height, 0, 0) {
                    return Err(invalid_png(
                        "APNG fcTL before IDAT must cover the full canvas",
                    ));
                }
                let delay_num = u16::from_be_bytes([payload[20], payload[21]]);
                let delay_den = u16::from_be_bytes([payload[22], payload[23]]);
                duration_secs +=
                    f64::from(delay_num) / f64::from(if delay_den == 0 { 100 } else { delay_den });
                frame_count = frame_count
                    .checked_add(1)
                    .ok_or_else(|| invalid_png("APNG frame count overflow"))?;
                if frame_count == 1 {
                    first_frame_uses_idat = !saw_idat;
                }
                frame_has_data = false;
            }
            b"fdAT" => {
                if animation.is_none()
                    || payload.len() < 4
                    || frame_count == 0
                    || (first_frame_uses_idat && frame_count == 1)
                {
                    return Err(invalid_png("APNG contains fdAT outside a valid frame"));
                }
                let sequence = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
                if sequence != next_sequence {
                    return Err(invalid_png("APNG fdAT sequence has a gap or duplicate"));
                }
                next_sequence = next_sequence
                    .checked_add(1)
                    .ok_or_else(|| invalid_png("APNG sequence number overflow"))?;
                saw_fdat = true;
                frame_has_data = true;
            }
            b"IDAT" => {
                if idat_section_closed || saw_fdat {
                    return Err(invalid_png("PNG IDAT chunks are not consecutive"));
                }
                saw_idat = true;
                if first_frame_uses_idat && frame_count == 1 {
                    frame_has_data = true;
                }
            }
            b"IEND" => {
                if !payload.is_empty() {
                    return Err(invalid_png("PNG IEND chunk must be empty"));
                }
                if !saw_idat {
                    return Err(invalid_png("PNG IEND appeared before any IDAT chunk"));
                }
                if next != data.len() {
                    let tail = &data[next..];
                    let Some(info) = layout.as_deref_mut() else {
                        return Err(invalid_png(PNG_TRAILING_DATA));
                    };
                    if animation.is_some() {
                        return Err(invalid_png(PNG_TRAILING_DATA));
                    }
                    info.metadata_trailer = info
                        .first_idat
                        .is_some_and(|first| repeated_idat_padding(data, first, tail))
                        || needs_trailer_packet(tail)?;
                    info.trailer_len = tail.len();
                }
                saw_iend = true;
            }
            _ => {
                if chunk_type[0].is_ascii_uppercase()
                    && !matches!(&chunk_type, b"PLTE" | b"IDAT" | b"IEND")
                {
                    return Err(invalid_png("PNG contains an unknown critical chunk"));
                }
            }
        }

        pos = next;
        if saw_iend {
            break;
        }
    }

    if !saw_iend {
        return Err(invalid_png("PNG ended before IEND"));
    }
    if layout.as_ref().is_some_and(|info| {
        info.profile_crc.is_some()
            && (info.trailer_len != 0
                || info.duplicate_exif.is_some()
                || info
                    .exif
                    .as_ref()
                    .is_some_and(|r| info.first_idat.is_some_and(|p| r.start > p)))
    }) {
        return Err(invalid_png(
            "PNG profile repair requires an otherwise intact layout",
        ));
    }
    let Some((declared_frames, num_plays)) = animation else {
        return Ok(None);
    };
    if frame_count != declared_frames || !frame_has_data {
        return Err(invalid_png(
            "APNG acTL frame count or final frame data does not match the stream",
        ));
    }
    if !first_frame_uses_idat {
        flat_limit = Some(SEPARATE_DEFAULT);
    } else if data[24] > 8 {
        flat_limit = Some("APNG bit depth requires exact repacking");
    }
    Ok(Some(ApngPresentation {
        info: ApngAnimationInfo {
            frame_count,
            num_plays,
            duration_secs,
            first_frame_uses_idat,
        },
        flat_limit,
    }))
}

pub(crate) const TRAILER_WARNING: &str = "[minor] Trailer data after PNG IEND chunk";

pub(crate) fn verified_source_warning(path: &Path, warning: &str) -> bool {
    match crate::metadata::exiftool_warning_text(warning) {
        TRAILER_WARNING => has_verified_static_trailer(path),
        "Error inflating iCCP" => matches!(icc_without_zlib_checksum(path), Ok(Some(_))),
        _ => false,
    }
}

/// Recheck the actual bytes whenever `ExifTool` reports a trailer. Never infer
/// a supported trailer from a diagnostic alone. Metadata requires separate custody proof.
pub(crate) fn has_verified_static_trailer(path: &Path) -> bool {
    let mut layout = StaticLayout::default();
    super::modern_lossy_static::read_static_probe_input(path)
        .and_then(|data| inspect_png(&data, Some(&mut layout)))
        .is_ok_and(|animation| animation.is_none() && layout.trailer_len > 0)
}

// ExifTool reports each tag twice even when the whole late EXIF block
// duplicates the first. Re-prove equality from the original for each audit.
pub(crate) fn single_exif_copy(path: &Path) -> Result<Option<tempfile::NamedTempFile>> {
    let mut seen = false;
    if !inspect_chunks(path, |kind, _, _| {
        Ok(kind == b"eXIf" && std::mem::replace(&mut seen, true))
    })? {
        return Ok(None);
    }
    match static_png_input(path, true, false)? {
        Some(super::modern_lossy_static::PixelInput::NormalizedPng(copy)) => Ok(Some(copy)),
        _ => Err(invalid_png("could not verify duplicate static PNG EXIF")),
    }
}

pub(super) fn prepare_static_png(
    path: &Path,
) -> Result<Option<super::modern_lossy_static::PixelInput>> {
    static_png_input(path, false, false)
}

pub(crate) const PROFILE_CRC_REPAIR: &str =
    "PNG iCCP payload-only checksum requires lossless media repair";

/// Rebuild only the CRC of a complete profile using a proven payload-only checksum.
/// # Errors
/// Refuses unrelated corruption, conflicting profiles and non-static inputs.
pub fn repair_profile_crc(path: &Path) -> Result<tempfile::NamedTempFile> {
    match static_png_input(path, false, true)? {
        Some(super::modern_lossy_static::PixelInput::NormalizedPng(copy)) => Ok(copy),
        _ => Err(invalid_png("No repairable PNG profile checksum")),
    }
}

fn static_png_input(
    path: &Path,
    for_metadata: bool,
    repair_profile: bool,
) -> Result<Option<super::modern_lossy_static::PixelInput>> {
    use super::modern_lossy_static::PixelInput;
    use std::io::Write;
    let mut data = super::modern_lossy_static::read_static_probe_input(path)?;
    let mut layout = StaticLayout::default();
    if inspect_png(&data, Some(&mut layout))?.is_some() {
        return Ok(None);
    }
    if let Some((offset, crc)) = layout.profile_crc {
        if !repair_profile {
            return Err(invalid_png(PROFILE_CRC_REPAIR));
        }
        data[offset..offset + 4].copy_from_slice(&crc);
    } else if repair_profile {
        return Err(invalid_png("No repairable PNG profile checksum"));
    }
    let idat = layout
        .first_idat
        .ok_or_else(|| invalid_png("missing PNG IDAT"))?;
    let late_exif = layout.exif.filter(|range| range.start > idat);
    if !repair_profile
        && late_exif.is_none()
        && layout.trailer_len == 0
        && layout.duplicate_exif.is_none()
    {
        drop(data);
        validate_png_content(path)?;
        return Ok(Some(PixelInput::Original));
    }

    // Rotate the complete CRC-checked chunk. Never decode/re-encode the IDAT
    // stream or write back to the source. Preserve all other chunk ordering.
    // Metadata readers must see the same trailer even when they need a single EXIF copy.
    let end = data.len() - layout.trailer_len;
    let trailer = (for_metadata && layout.metadata_trailer).then(|| data.split_off(end));
    data.truncate(end);
    if let Some(range) = &layout.duplicate_exif {
        data.drain(range.clone());
    }
    if let Some(range) = &late_exif {
        data[idat..range.end].rotate_right(range.len());
    }
    let mut copy = crate::media_conversion_gate::delivery_named_tempfile_in_scratch_or_err(
        "static_png",
        None,
        Some(".png"),
    )?;
    copy.write_all(&data)?;
    copy.flush()?;
    drop(data);
    validate_png_content(copy.path())?;
    if let Some(bytes) = trailer {
        copy.write_all(&bytes)?;
        copy.flush()?;
    }
    tracing::info!(
        repaired_profile_crc = repair_profile,
        late_exif = late_exif.is_some(),
        duplicate_exif = layout.duplicate_exif.is_some(),
        trailer_bytes = layout.trailer_len,
        archive_metadata_trailer = layout.metadata_trailer,
        "Validated temporary PNG for lossless encoding; original retained for verification"
    );
    Ok(Some(PixelInput::NormalizedPng(copy)))
}

/// Ask the installed PNG decoder whether a file declares APNG animation.
///
/// # Errors
/// Returns an error when the file cannot be read or its PNG header is invalid.
pub fn is_apng_file(path: &Path) -> Result<bool> {
    is_apng_on_open_file(path, &mut std::fs::File::open(path)?)
}

pub(crate) fn is_apng_on_open_file(path: &Path, file: &mut std::fs::File) -> Result<bool> {
    use std::io::Seek;
    file.rewind()?;
    let mut decoder = image::codecs::png::PngDecoder::new(BufReader::new(file));
    decoder.is_apng().map_err(|error| {
        invalid_png(format!(
            "PNG animation validation failed for {}: {error}",
            path.display()
        ))
    })
}

#[derive(Debug)]
enum PngValidationOutcome {
    Confirmed,
    Rejected(ImgQualityError),
    ToolUnavailable,
}

/// Hierarchical PNG validation: pngcheck → libpng/image decode.
///
/// Returns `false` when magic indicates PNG but authoritative validation
/// rejects the file. Returns `true` only for structurally valid PNG media.
/// Magic bytes alone never admit a PNG whose decode/structure check failed.
pub fn is_true_png(path: &Path) -> Result<bool> {
    if detect_true_format(path)? != FormatKind::Png {
        return Ok(false);
    }

    Ok(validate_png_content(path).is_ok())
}

/// Preserve the validator's diagnostic for callers that need to report why a
/// magic-identified PNG was rejected. Never admit a failed decode by signature.
pub(crate) fn validate_png_content(path: &Path) -> Result<()> {
    match try_pngcheck_validation(path) {
        PngValidationOutcome::Confirmed => Ok(()),
        PngValidationOutcome::Rejected(err) => Err(err),
        PngValidationOutcome::ToolUnavailable => png_libpng_decode_probe(path).inspect_err(|err| {
            tracing::debug!(
                target: "png_validation",
                path = %path.display(),
                error = %err,
                "PNG decode probe failed; rejecting magic-only admission (fail-closed)"
            );
        }),
    }
}

/// Validate a magic-identified PNG with the shared PNG audit tool (`pngcheck`).
pub fn validate_png_forensic(path: &Path) -> Result<super::format_detect::ForensicFormatCheck> {
    validate_format_forensic(path, FormatKind::Png)
}

fn try_pngcheck_validation(path: &Path) -> PngValidationOutcome {
    if super::format_detect::forensic_tool_for_format(FormatKind::Png).is_none() {
        return PngValidationOutcome::ToolUnavailable;
    }
    if crate::common_utils::resolve_tool_path(crate::constants::TOOL_PNGCHECK).is_none() {
        return PngValidationOutcome::ToolUnavailable;
    }
    match validate_format_forensic(path, FormatKind::Png) {
        Ok(check) => {
            tracing::debug!(
                target: "png_validation",
                path = %path.display(),
                tool = %check.tool,
                "PNG confirmed via authoritative validator"
            );
            PngValidationOutcome::Confirmed
        }
        Err(err) => {
            let message = err.to_string();
            if message.contains("requires '") && message.contains("' on PATH") {
                PngValidationOutcome::ToolUnavailable
            } else {
                tracing::debug!(
                    target: "png_validation",
                    path = %path.display(),
                    error = %message,
                    "PNG rejected by authoritative validator"
                );
                PngValidationOutcome::Rejected(err)
            }
        }
    }
}

/// Structural decode probe: `Ok(())` when the PNG decodes, `Err` with the
/// decoder failure otherwise. There is no "decoded but invalid" middle state.
fn png_libpng_decode_probe(path: &Path) -> Result<()> {
    super::image_detection::open_image_with_limits(path)
        .map(|_| ())
        .map_err(|err| {
            ImgQualityError::AnalysisError(format!(
                "PNG decode probe failed for {}: {err}",
                path.display()
            ))
        })
}

#[cfg(test)]
pub(crate) fn png_with_repeated_block() -> (Vec<u8>, Vec<u8>) {
    use image::ImageEncoder;
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    let pixels: Vec<u8> = (0..=255).cycle().take(32 * 27 * 3).collect();
    let mut png = Vec::new();
    PngEncoder::new_with_quality(
        &mut png,
        CompressionType::Uncompressed,
        FilterType::NoFilter,
    )
    .write_image(&pixels, 32, 27, image::ExtendedColorType::Rgb8)
    .unwrap();
    let next = png.len().next_multiple_of(1024);
    let tail = png[png.len() - 1024..next - 1024].to_vec();
    (png, tail)
}

#[cfg(test)]
pub(crate) fn sef(records: &[&[u8]]) -> Vec<u8> {
    let le = |n| u32::try_from(n).unwrap().to_le_bytes();
    let mut bytes = records.concat();
    let mut remaining = bytes.len();
    bytes.extend(b"SEFH\x65\0\0\0");
    bytes.extend(le(records.len()));
    for record in records {
        bytes.extend(&record[..4]);
        bytes.extend(le(remaining));
        bytes.extend(le(record.len()));
        remaining -= record.len();
    }
    bytes.extend(le(12 + 12 * records.len()));
    bytes.extend(b"SEFT");
    bytes
}

#[cfg(test)]
pub(crate) const SCREEN: &[u8] = b"\0\0\x51\x0c\x14\0\0\0Samsung_Capture_InfoScreenshot";

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;
    use std::io::Write;
    use tempfile::NamedTempFile;

    const ONE_BY_ONE_RGBA_PNG: &[u8] = &[
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F,
        0x15, 0xC4, 0x89, 0x00, 0x00, 0x00, 0x0A, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x00,
        0x01, 0x00, 0x00, 0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00, 0x49,
        0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
    ];

    fn chunk(chunk_type: [u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut bytes = u32::try_from(payload.len())
            .expect("test payload fits u32")
            .to_be_bytes()
            .to_vec();
        bytes.extend_from_slice(&chunk_type);
        bytes.extend_from_slice(payload);
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(&chunk_type);
        hasher.update(payload);
        bytes.extend_from_slice(&hasher.finalize().to_be_bytes());
        bytes
    }

    #[test]
    fn png_iptc_resource_rejects_truncation_and_unrelated_blocks() {
        let valid = b"\niptc\n18\n3842494d04040000000000061c026e000141\n";
        assert_eq!(
            iptc_resources(valid).unwrap(),
            b"8BIM\x04\x04\0\0\0\0\0\x06\x1c\x02n\0\x01A"
        );
        for (from, to) in [
            ("iptc", "IPTC"),
            ("iptc", "IPTC unrelated"),
            ("iptc", "other profile"),
            ("18", "17"),
            ("0404", "0405"),
            ("0404", "0425"),
            ("061c", "081c"),
            ("41\n", "zz\n"),
        ] {
            let broken = std::str::from_utf8(valid).unwrap().replace(from, to);
            assert!(
                iptc_resources(broken.as_bytes()).is_none(),
                "{from} to {to}"
            );
        }
    }

    #[test]
    fn png_iccp_recovery_requires_crc_and_exact_deflate_end() -> Result<()> {
        let file = NamedTempFile::new()?;
        let mut profile = [0; 160];
        profile[..4].copy_from_slice(&160_u32.to_be_bytes());
        profile[16..20].copy_from_slice(b"RGB ");
        profile[36..40].copy_from_slice(b"acsp");
        let mut zlib =
            flate2::write::ZlibEncoder::new(b"test\0\0".to_vec(), flate2::Compression::fast());
        zlib.write_all(&profile)?;
        let bytes = zlib.finish()?;
        let n = bytes.len() - 4;
        let read = |chunks: &[u8]| -> Result<_> {
            let (header, pixels) = ONE_BY_ONE_RGBA_PNG.split_at(33);
            std::fs::write(file.path(), [header, chunks, pixels].concat())?;
            icc_without_zlib_checksum(file.path())
        };
        let mut record = chunk(*b"iCCP", &bytes[..n]);
        assert_eq!(read(&record)?.as_deref(), Some(profile.as_slice()));
        assert!(read(&record.repeat(2))?.is_none());
        let mut small_window = bytes[..n].to_vec();
        small_window[6..8].copy_from_slice(&[0x28, 0x15]);
        assert_eq!(
            icc_without_adler(&small_window).as_deref(),
            Some(profile.as_slice())
        );
        small_window[7] ^= 1;
        assert!(icc_without_adler(&small_window).is_none());
        for len in [n - 1, n + 1, bytes.len()] {
            assert!(read(&chunk(*b"iCCP", &bytes[..len]))?.is_none());
        }
        record[8] ^= 1;
        assert!(read(&record)?.is_none());
        Ok(())
    }

    #[test]
    fn png_profile_crc_repair_needs_both_checksums_and_opt_in() -> anyhow::Result<()> {
        use crate::common_utils::EnvGuard;
        use crate::image::modern_lossy_static::{PixelInput, StaticProbe, inspect_regular_static};
        if crate::common_utils::isolated_test_process() {
            return Ok(());
        }
        let _disabled = EnvGuard::set("PEMIA_LOSSLESS_REPAIR", "0");
        let _shared = EnvGuard::set("PEMIA_ADVANCED_EXCLUDE_REGULAR", "0");
        let file = NamedTempFile::with_suffix(".png")?;
        let path = file.path();
        let (header, pixels) = ONE_BY_ONE_RGBA_PNG.split_at(33);
        let mut profile = [0; 160];
        profile[..4].copy_from_slice(&160_u32.to_be_bytes());
        profile[16..20].copy_from_slice(b"RGB ");
        profile[36..40].copy_from_slice(b"acsp");
        let mut zlib =
            flate2::write::ZlibEncoder::new(b"test\0\0".to_vec(), flate2::Compression::fast());
        zlib.write_all(&profile)?;
        let mut bytes = zlib.finish()?;
        let good = chunk(*b"iCCP", &bytes);
        let payload_only = |payload: &[u8]| {
            let mut body = chunk(*b"iCCP", payload);
            body[8 + payload.len()..].copy_from_slice(&crc32fast::hash(payload).to_be_bytes());
            body
        };
        let mut damaged = payload_only(&bytes);
        let data = [header, &damaged, pixels].concat();
        std::fs::write(path, &data)?;
        assert!(parse_apng_animation(&data).is_err());
        assert!(crate::probe_fast_img_lossless_static(path).is_err());
        assert!(!crate::delivery_codec_strategy::covered_by_regular(path)?);
        assert!(matches!(
            inspect_regular_static(path, FormatKind::Png)?,
            StaticProbe::ProfileRepair(_)
        ));
        let _enabled = EnvGuard::set("PEMIA_LOSSLESS_REPAIR", "1");
        assert!(crate::probe_fast_img_lossless_static(path)?);
        let StaticProbe::Admitted(candidate, Some(PixelInput::PngProfileCrc)) =
            inspect_regular_static(path, FormatKind::Png)?
        else {
            anyhow::bail!("PNG did not enter the lossless repair route");
        };
        let scan =
            crate::scan_fast_img_static_candidates(path.parent().unwrap(), &[path.to_owned()])?;
        assert_eq!(scan.lossless_sources.get(path), Some(&candidate.blake3));
        assert!(scan.probe_failures.is_empty() && scan.candidates.is_empty());
        {
            let _excluded = EnvGuard::set("PEMIA_ADVANCED_EXCLUDE_REGULAR", "1");
            let _lossy = EnvGuard::set("PEMIA_ADVANCED_ALLOW_LOSSY", "1");
            assert!(crate::delivery_codec_strategy::covered_by_regular(path)?);
            assert!(crate::probe_fast_img_lossless_static(path).is_err());
        }
        let copy = repair_profile_crc(path)?;
        assert_eq!(
            std::fs::read(copy.path())?,
            [header, &good, pixels].concat()
        );
        assert_eq!(std::fs::read(path)?, data);
        *bytes.last_mut().unwrap() ^= 1;
        for invalid in [
            payload_only(&bytes),
            [damaged.as_slice(), &good].concat(),
            [damaged.as_slice(), &chunk(*b"sRGB", &[0])].concat(),
            [
                damaged.as_slice(),
                &chunk(*b"acTL", &[0, 0, 0, 1, 0, 0, 0, 0]),
            ]
            .concat(),
            {
                *damaged.last_mut().unwrap() ^= 1;
                damaged
            },
        ] {
            std::fs::write(path, [header, &invalid, pixels].concat())?;
            assert!(repair_profile_crc(path).is_err());
            assert!(crate::delivery_codec_strategy::covered_by_regular(path).is_err());
        }
        Ok(())
    }

    #[test]
    fn png_xmp_has_one_budget_for_both_compression_modes() -> Result<()> {
        let raw = b"<x>saved</x>";
        let mut writer =
            flate2::write::ZlibEncoder::new(vec![1, 0, 0, 0], flate2::Compression::fast());
        writer.write_all(raw)?;
        let compressed = writer.finish()?;
        let mut budget = 2 * raw.len();
        assert_eq!(xmp_text(&compressed, &mut budget)?.as_ref(), raw);
        assert_eq!(
            xmp_text(&[b"\0\0en\0name\0".as_slice(), raw].concat(), &mut budget)?.as_ref(),
            raw
        );
        assert_eq!(budget, 0);
        assert!(xmp_text(&compressed, &mut budget).is_err());
        assert!(xmp_text(b"\0\0\0\0X", &mut budget).is_err());
        assert!(xmp_text(b"\x01\x02\0\0", &mut budget).is_err());
        Ok(())
    }

    #[test]
    fn static_png_repairs_only_proven_layout_issues_on_a_private_copy() -> Result<()> {
        use super::super::modern_lossy_static::PixelInput;
        let source = NamedTempFile::new()?;
        let path = source.path();
        let exif = chunk(
            *b"eXIf",
            b"II*\0\x08\0\0\0\x01\0\x0f\x01\x02\0\x04\0\0\0ABC\0\0\0\0\0",
        );
        let png = ONE_BY_ONE_RGBA_PNG;
        let iend = png.len() - 12;
        let expected = [&png[..33], &exif, &png[33..]].concat();
        std::fs::write(path, &expected)?;
        assert!(matches!(
            prepare_static_png(path)?,
            Some(PixelInput::Original)
        ));
        let late = [&png[..iend], &exif, &png[iend..]].concat();
        let duplicate = [&late[..33], &exif, &late[33..]].concat();
        std::fs::write(path, &duplicate)?;
        assert_eq!(
            std::fs::read(single_exif_copy(path)?.unwrap().path())?,
            expected
        );
        assert_eq!(std::fs::read(path)?, duplicate);
        let tail = sef(&[SCREEN, APP]);
        std::fs::write(path, [&duplicate[..], &tail].concat())?;
        let canonical = single_exif_copy(path)?.unwrap();
        assert_eq!(
            std::fs::read(canonical.path())?,
            [&expected[..], &tail].concat()
        );
        assert_eq!(archive_trailer(path)?, Some(tail));
        for bytes in [late.clone(), [&late[..], &[0; 32]].concat()] {
            std::fs::write(path, &bytes)?;
            let Some(PixelInput::NormalizedPng(copy)) = prepare_static_png(path)? else {
                panic!("expected an independently validated working copy");
            };
            assert_eq!(std::fs::read(copy.path())?, expected);
            assert_eq!(std::fs::read(path)?, bytes);
            assert_eq!(has_verified_static_trailer(path), bytes.len() > late.len());
        }
        let mut corrupt = late.clone();
        corrupt[42] ^= 1;
        for rejected in [
            [png, &[0, 0, 1]].concat(),
            [png, &vec![0; MAX_ZERO_PADDING + 1]].concat(),
            [&late[..33], &chunk(*b"eXIf", b"different"), &late[33..]].concat(),
            [&late[..33], &exif, &exif, &late[33..]].concat(),
            corrupt,
        ] {
            std::fs::write(path, &rejected)?;
            assert!(prepare_static_png(path).is_err());
            assert!(!has_verified_static_trailer(path));
            assert_eq!(std::fs::read(path)?, rejected);
        }
        Ok(())
    }

    const APP: &[u8] =
        b"\0\0\xa1\x0d\x11\0\0\0Captured_App_Info{\"packageName\":\"org.example.synthetic\"}";
    const MODE: &[u8] = b"\0\0\x61\x0c\x18\0\0\0Camera_Capture_Mode_Info1";

    #[test]
    fn png_sef_requires_an_exact_static_capture_directory() {
        let edits = sef(&[SCREEN, b"\0\0\xa1\x0b\x18\0\0\0PhotoEditor_Re_Edit_Data{}"]);
        assert!(
            matches!(needs_trailer_packet(&edits), Err(ImgQualityError::AnalysisError(reason)) if reason == PNG_EDIT_DATA)
        );
        let pair = sef(&[APP, SCREEN]);
        for n in 0..pair.len() {
            assert!(samsung_capture_info(&pair[..n]).is_none());
        }
        for pos in [
            0,
            4,
            pair.len() - 36,
            pair.len() - 28,
            pair.len() - 16,
            pair.len() - 12,
        ] {
            let mut corrupted = pair.clone();
            corrupted[pos] ^= 1;
            assert!(samsung_capture_info(&corrupted).is_none());
        }
        for invalid in [
            sef(&[APP]),
            sef(&[SCREEN, SCREEN]),
            sef(&[SCREEN, APP, APP]),
            sef(&[SCREEN, MODE, MODE]),
            sef(&[SCREEN, b"\0\0\x30\x0a\x10\0\0\0MotionPhoto_Dataclip"]),
            sef(&[
                SCREEN,
                b"\0\0\xa1\x0d\x11\0\0\0Captured_App_Info{\"offset\":42}",
            ]),
            [b"x".as_slice(), &pair].concat(),
            [EMPTY_IEND, EMPTY_IEND, &pair].concat(),
            [EMPTY_IEND, b"x", &pair].concat(),
        ] {
            assert!(needs_trailer_packet(&invalid).is_err());
        }
    }

    #[test]
    fn png_metadata_trailer_requires_exact_framing_and_static_content() -> Result<()> {
        let source = NamedTempFile::new()?;
        let frame = |body: &[u8]| {
            [
                b"TEST".as_slice(),
                body,
                &u32::try_from(body.len()).unwrap().to_be_bytes(),
                b"MetaFooter!",
            ]
            .concat()
        };
        let capture = b"\0\0\x51\x0c\x14\0\0\0Samsung_Capture_InfoCapture testSEFH\x6a\0\0\0\x01\0\0\0\0\0\x51\x0c\x28\0\0\0\x28\0\0\0\x18\0\0\0SEFT";
        for (tail, detail) in [
            (b"SEFHotherSEFT".as_slice(), "SEF directory"),
            (&[b"data".as_slice(), EMPTY_IEND].concat(), PNG_EXTRA_IEND),
            (br#"[{"Offset":0,"Length":1}]"#, PNG_RANGE_HINTS),
        ] {
            let error = needs_trailer_packet(tail).unwrap_err().to_string();
            assert!(error.contains(PNG_TRAILING_DATA) && error.contains(detail));
        }
        let json = frame(br#"{"editor":"fixture"}"#);
        for tail in [
            capture.as_slice(),
            &json,
            &sef(&[SCREEN]),
            &sef(&[APP, SCREEN]),
            &sef(&[SCREEN, APP, MODE]),
            &[EMPTY_IEND, &sef(&[APP, SCREEN])].concat(),
        ] {
            let input = [ONE_BY_ONE_RGBA_PNG, tail].concat();
            std::fs::write(source.path(), &input)?;
            assert!(prepare_static_png(source.path())?.is_some());
            assert_eq!(archive_trailer(source.path())?.as_deref(), Some(tail));
            assert_eq!(std::fs::read(source.path())?, input);
            assert!(parse_apng_animation(&input).is_err());
            let mut corrupt = tail.to_vec();
            let index = corrupt.len() - 12;
            corrupt[index] ^= 1;
            assert!(!is_capture_metadata(&corrupt));
            std::fs::write(source.path(), [ONE_BY_ONE_RGBA_PNG, &corrupt].concat())?;
            assert!(archive_trailer(source.path()).is_err());
        }
        let apng = crate::image_detection::synthetic_two_frame_apng_for_test();
        let mut damaged = ONE_BY_ONE_RGBA_PNG.to_vec();
        damaged[42] ^= 1;
        for bytes in [apng.as_slice(), &damaged] {
            std::fs::write(source.path(), [bytes, &json].concat())?;
            assert!(archive_trailer(source.path()).is_err());
        }
        for tail in [
            frame(br#"{"VideoOffset":12}"#),
            frame(br#"{"off-set":1,"length":44}"#),
            frame(br#"{"gain_map":true}"#),
            frame(br#"{"live.Photo":true}"#),
            frame(br#"{"byte\u005frange":12}"#),
            frame(br#"{"PhotoEditor_Re_Edit_Data":"history"}"#),
            frame(br#"{"original.path\u005fhash-key":"reference"}"#),
            frame(br#"{"a":{}}"#),
            frame(br#"{"a":{"video":1},"\u0061":"ok"}"#),
            frame(b"{}"),
            frame(b"{bad}"),
        ] {
            assert!(!is_capture_metadata(&tail));
        }
        Ok(())
    }

    #[test]
    fn repeated_idat_padding_requires_exact_blocks_and_a_complete_zlib_stream() -> Result<()> {
        let file = NamedTempFile::with_suffix(".png")?;
        let path = file.path();
        let (png, tail) = png_with_repeated_block();
        let input = [png.as_slice(), &tail].concat();
        std::fs::write(path, &input)?;
        let Some(super::super::modern_lossy_static::PixelInput::NormalizedPng(copy)) =
            prepare_static_png(path)?
        else {
            panic!("expected a validated private copy");
        };
        assert_eq!(std::fs::read(copy.path())?, png);
        assert_eq!(std::fs::read(path)?, input);
        assert_eq!(archive_trailer(path)?.as_ref(), Some(&tail));
        assert!(has_verified_static_trailer(path));
        assert!(parse_apng_animation(&input).is_err());
        assert!(repair_profile_crc(path).is_err());

        let mut changed = input.clone();
        changed[png.len()] ^= 1;
        let mut crc_error = input.clone();
        crc_error[png.len() - 13] ^= 1;
        let start = png.windows(4).position(|k| k == b"IDAT").unwrap() + 4;
        let end = png.len() - 16;
        let mut bad_adler = png[start..end].to_vec();
        *bad_adler.last_mut().unwrap() ^= 1;
        let padded = |payload: &[u8]| {
            let mut bytes = [&png[..start - 8], &chunk(*b"IDAT", payload), EMPTY_IEND].concat();
            let next = bytes.len().next_multiple_of(1024);
            bytes.extend_from_within(bytes.len() - 1024..next - 1024);
            bytes
        };
        for rejected in [
            changed,
            crc_error,
            input[..input.len() - 1].to_vec(),
            padded(&bad_adler),
            padded(&[&png[start..end], &[7]].concat()),
        ] {
            std::fs::write(path, &rejected)?;
            assert!(prepare_static_png(path).is_err());
            assert!(archive_trailer(path).is_err());
            assert!(!has_verified_static_trailer(path));
            assert_eq!(std::fs::read(path)?, rejected);
        }
        Ok(())
    }

    #[test]
    fn static_trailer_repair_requires_a_complete_proof_on_the_original() -> Result<()> {
        use super::super::modern_lossy_static::PixelInput;
        let source = NamedTempFile::new()?;
        let path = source.path();
        let png = ONE_BY_ONE_RGBA_PNG;
        let iend = &png[png.len() - 12..];
        for tail in [iend.to_vec(), vec![0; MAX_ZERO_PADDING]] {
            let bytes = [png, tail.as_slice()].concat();
            std::fs::write(path, &bytes)?;
            assert!(parse_apng_animation(&bytes).is_err());
            let Some(PixelInput::NormalizedPng(copy)) = prepare_static_png(path)? else {
                panic!("expected a validated private copy");
            };
            assert_eq!(std::fs::read(copy.path())?, png);
            assert!(has_verified_static_trailer(path));
            assert_eq!(std::fs::read(path)?, bytes);
        }

        let mut damaged_iend = iend.to_vec();
        damaged_iend[11] ^= 1;
        let mut late_payload = vec![0; MAX_ZERO_PADDING];
        late_payload[MAX_ZERO_PADDING - 1] = 1;
        let apng = crate::image_detection::synthetic_two_frame_apng_for_test();
        for bytes in [
            [png, &damaged_iend].concat(),
            [png, &late_payload].concat(),
            [png, iend, &[0]].concat(),
            [png, iend, iend].concat(),
            [png, png].concat(),
            [png, &chunk(*b"tEXt", b"Title\0Synthetic")].concat(),
            [&apng[..], iend].concat(),
        ] {
            std::fs::write(path, &bytes)?;
            assert!(prepare_static_png(path).is_err());
            assert!(!has_verified_static_trailer(path));
            assert_eq!(std::fs::read(path)?, bytes);
        }
        Ok(())
    }

    #[test]
    fn one_apng_frame_is_static_only_when_it_uses_the_default_image() -> anyhow::Result<()> {
        use crate::image_detection::{DetectedFormat, animatable_format_confirmed_static_only};

        for separate in [false, true] {
            let mut bytes = ONE_BY_ONE_RGBA_PNG[..33].to_vec();
            bytes.extend(chunk(*b"acTL", &[0, 0, 0, 1, 0, 0, 0, 1]));
            let mut control = [0_u8; 26];
            control[7] = 1;
            control[11] = 1;
            control[21] = 1;
            control[23] = 10;
            let default = &ONE_BY_ONE_RGBA_PNG[33..55]; // transparent IDAT
            if separate {
                bytes.extend_from_slice(default);
            }
            bytes.extend(chunk(*b"fcTL", &control));
            if separate {
                let mut frame = flate2::write::ZlibEncoder::new(
                    1_u32.to_be_bytes().to_vec(),
                    flate2::Compression::fast(),
                );
                frame.write_all(&[0, 0, 0, 255, 255])?; // filter 0, opaque blue
                bytes.extend(chunk(*b"fdAT", &frame.finish()?));
            } else {
                bytes.extend_from_slice(default);
            }
            bytes.extend(chunk(*b"IEND", &[]));
            let info = parse_apng_animation(&bytes)?
                .ok_or_else(|| anyhow::anyhow!("missing playback frame"))?;
            assert_eq!(info.frame_count, 1);
            assert_eq!(info.first_frame_uses_idat, !separate);
            for suffix in [".png", ".jpg"] {
                let mut file = NamedTempFile::with_suffix(suffix)?;
                file.write_all(&bytes)?;
                let path = file.path();
                let format = &DetectedFormat::PNG;
                assert_eq!(
                    animatable_format_confirmed_static_only(path, format, false, Some(1))?,
                    !separate
                );
                let reason = crate::image_formats::original_archive_reason(path)?;
                assert_eq!(reason.is_some(), separate);
                assert_eq!(
                    super::super::special_media::advanced_jxl_retention(path)?,
                    reason
                );
                assert_eq!(super::super::special_media::original_only(path)?, reason);
            }
        }
        Ok(())
    }

    #[test]
    fn apng_parser_uses_validated_chunks_and_sequence_numbers() {
        let valid = crate::image_detection::synthetic_two_frame_apng_for_test();
        let info = parse_apng_animation(&valid)
            .expect("valid APNG structure")
            .expect("animation info");
        assert_eq!(info.frame_count, 2);
        assert!((info.duration_secs - 0.03).abs() < f64::EPSILON);

        let mut marker_in_payload = PNG_SIGNATURE.to_vec();
        marker_in_payload.extend(chunk(*b"IHDR", &[0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0]));
        marker_in_payload.extend(chunk(*b"IDAT", b"acTLfcTL"));
        marker_in_payload.extend(chunk(*b"IEND", &[]));
        assert_eq!(parse_apng_animation(&marker_in_payload).unwrap(), None);

        let mut sequence_gap = valid;
        let second_fctl = sequence_gap
            .windows(4)
            .enumerate()
            .filter(|(_, bytes)| *bytes == b"fcTL")
            .nth(1)
            .map(|(pos, _)| pos)
            .expect("second fcTL");
        let payload_start = second_fctl + 4;
        sequence_gap[payload_start..payload_start + 4].copy_from_slice(&3u32.to_be_bytes());
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(b"fcTL");
        hasher.update(&sequence_gap[payload_start..payload_start + 26]);
        sequence_gap[payload_start + 26..payload_start + 30]
            .copy_from_slice(&hasher.finalize().to_be_bytes());
        assert!(parse_apng_animation(&sequence_gap).is_err());

        let mut trailing = ONE_BY_ONE_RGBA_PNG.to_vec();
        trailing.push(0);
        assert!(
            parse_apng_animation(&trailing)
                .unwrap_err()
                .to_string()
                .contains("trailing data after IEND")
        );

        let mut missing_idat = ONE_BY_ONE_RGBA_PNG.to_vec();
        missing_idat.drain(33..55);
        assert!(
            parse_apng_animation(&missing_idat)
                .unwrap_err()
                .to_string()
                .contains("before any IDAT")
        );

        let mut nonempty_iend = ONE_BY_ONE_RGBA_PNG[..ONE_BY_ONE_RGBA_PNG.len() - 12].to_vec();
        nonempty_iend.extend(chunk(*b"IEND", b"x"));
        assert!(
            parse_apng_animation(&nonempty_iend)
                .unwrap_err()
                .to_string()
                .contains("IEND chunk must be empty")
        );
    }

    #[test]
    fn png_heuristic_disabled_by_default() {
        assert!(!crate::png_heuristic_enabled());
    }

    #[test]
    #[serial]
    fn retired_png_opt_in_cannot_override_format_proof() -> Result<()> {
        use crate::image::image_detection::{CompressionType, DetectedFormat, detect_compression};

        let _guard = crate::common_utils::EnvGuard::set(ENV_ENABLE_PNG_HEURISTIC, "1");
        assert!(!png_heuristic_enabled());
        let mut file = NamedTempFile::new()?;
        file.write_all(ONE_BY_ONE_RGBA_PNG)?;
        assert_eq!(
            detect_compression(&DetectedFormat::PNG, file.path())?,
            CompressionType::Lossless
        );
        assert_eq!(
            crate::image::image_detection::open_image_with_limits(file.path())?
                .to_rgba8()
                .as_raw(),
            &[0, 0, 0, 0]
        );
        Ok(())
    }

    #[test]
    fn true_png_accepts_structurally_valid_bytes() -> Result<()> {
        let mut file = NamedTempFile::new().expect("temp png");
        file.write_all(ONE_BY_ONE_RGBA_PNG).expect("write png");
        assert!(is_true_png(file.path())?);
        Ok(())
    }

    #[test]
    fn true_png_rejects_non_png_magic() -> Result<()> {
        let mut file = NamedTempFile::new().expect("temp fake png");
        file.write_all(b"not a png file").expect("write junk");
        assert!(!is_true_png(file.path())?);
        Ok(())
    }

    #[test]
    fn true_png_fails_closed_on_broken_idat() -> Result<()> {
        // Corrupt the IDAT payload: pngcheck rejects (CRC/data) when present,
        // and the decoder probe fails otherwise — both must reject. The old
        // fail-open path re-admitted decode failures via magic bytes.
        let mut bytes = ONE_BY_ONE_RGBA_PNG.to_vec();
        let idat = bytes
            .windows(4)
            .position(|window| window == b"IDAT")
            .expect("fixture has an IDAT chunk");
        bytes[idat + 8] ^= 0xFF;

        let mut file = NamedTempFile::new().expect("temp broken png");
        file.write_all(&bytes).expect("write broken png");
        assert!(
            !is_true_png(file.path())?,
            "broken IDAT must be rejected regardless of validator availability"
        );
        Ok(())
    }

    #[test]
    fn true_png_fails_closed_on_png_magic_over_garbage() -> Result<()> {
        // Valid PNG signature followed by undecodable garbage: never a valid
        // PNG just because the magic bytes match.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
        bytes.extend_from_slice(&[0xA5; 64]);

        let mut file = NamedTempFile::new().expect("temp garbage png");
        file.write_all(&bytes).expect("write garbage png");
        assert!(
            !is_true_png(file.path())?,
            "magic bytes over garbage must not be admitted as valid PNG"
        );
        Ok(())
    }
}
