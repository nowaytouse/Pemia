//! HEIC/HEIF Format Analysis Module
//!
//! Uses libheif-rs to decode and analyze HEIC/HEIF images

use crate::common_utils::{find_any_box_recursive, find_box_data_recursive};
use crate::unified_error::{ImgQualityError, Result};
use image::DynamicImage;
use libheif_rs::{ColorSpace, HeifContext, LibHeif, RgbChroma};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct HeicHdrInfo {
    pub is_hdr: bool,
    pub is_dolby_vision: bool,
    pub has_gainmap: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct HeicAuxInfo {
    pub has_auxiliary: bool,
    pub has_vendor_metadata: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeicAnalysis {
    pub bit_depth: Option<u8>,
    pub codec: String,
    pub is_lossless: bool,
    pub has_alpha: bool,
    pub image_count: usize,
    pub hdr: HeicHdrInfo,
    pub aux: HeicAuxInfo,
}

/// Extract bit depths from hvcC configuration record.
///
/// # Errors
/// Returns an error if the hvcC configuration record is truncated.
pub fn extract_hevc_bit_depths(hvcc_data: &[u8]) -> Result<(u8, u8)> {
    let Some(byte_17) = hvcc_data.get(17) else {
        return Err(ImgQualityError::AnalysisError(
            "hvcC bit_depth_luma truncated".to_string(),
        ));
    };
    let bit_depth_luma = (byte_17 & 0x07) + 8;

    let Some(byte_18) = hvcc_data.get(18) else {
        return Err(ImgQualityError::AnalysisError(
            "hvcC bit_depth_chroma truncated".to_string(),
        ));
    };
    let bit_depth_chroma = (byte_18 & 0x07) + 8;

    Ok((bit_depth_luma, bit_depth_chroma))
}

/// Classify the primary HEIC image, including all contributing grid tiles.
///
/// Chroma subsampling needs matching sequence parameters. A complete PPS
/// can rule out bypass, but enabling it does not prove every CU used it.
///
/// # Errors
/// Returns an error for a malformed configuration record or failed native validation.
pub fn classify_heic_compression(
    data: &[u8],
    path: &Path,
) -> Result<crate::image_detection::CompressionType> {
    use crate::constants::{
        HEIC_CHROMA_420, HEIC_CHROMA_422, HEIC_PROFILE_MAIN, HEIC_PROFILE_MAIN_STILL,
        HEIC_PROFILE_MAIN10, HEIC_PROFILE_REXT, HEIC_PROFILE_SCC,
    };
    use crate::image_detection::CompressionType;

    let Some(config) = super::image_formats::heif_items::primary_codec_property(data, *b"hvcC")
    else {
        if !find_any_box_recursive(data, *b"hvcC") {
            return Err(ImgQualityError::analysis_error(
                "HEIC: no hvcC configuration box found; cannot determine compression",
            ));
        }
        // An unassociated thumbnail or unused property cannot classify the primary.
        return Ok(CompressionType::Unknown);
    };
    if config.len() < 23 {
        return Err(ImgQualityError::AnalysisError(format!(
            "HEIC: hvcC box is {} bytes (minimum 23 required)",
            config.len()
        )));
    }
    if config[0] != 1 {
        return Err(ImgQualityError::analysis_error(
            "HEIC: invalid hvcC configuration version",
        ));
    }
    let profile = config[1] & 0x1f;
    let chroma = config[16] & 3;
    let Some(evidence) = parameter_evidence(config).filter(|parsed| parsed.has_sps) else {
        return Ok(CompressionType::Unknown);
    };
    crate::log_debug!(
        crate::infra::static_logs::messages::LABEL_HEIC_AUDIT,
        &format!(
            "HEIC primary hvcC and SPS agree: profile={profile} chroma={chroma} complete_pps={:?}",
            evidence.pps
        )
    );
    match profile {
        HEIC_PROFILE_MAIN | HEIC_PROFILE_MAIN10 | HEIC_PROFILE_MAIN_STILL
            if chroma == HEIC_CHROMA_420 =>
        {
            Ok(CompressionType::Lossy)
        }
        HEIC_PROFILE_REXT | HEIC_PROFILE_SCC => {
            if matches!(chroma, HEIC_CHROMA_420 | HEIC_CHROMA_422) {
                return Ok(CompressionType::Lossy);
            }
            match evidence.pps {
                Some((false, _)) => Ok(CompressionType::Lossy),
                Some((true, _)) if try_heif_info_validation(path) == Some(false) => {
                    Err(ImgQualityError::analysis_error(
                        "HEIC: heif-info rejected file with PPS bypass enabled",
                    ))
                }
                _ => Ok(CompressionType::Unknown),
            }
        }
        _ => Ok(CompressionType::Unknown),
    }
}

/// Try to validate HEIC file using heif-info tool (authoritative libheif-based validator).
/// Returns Some(true) if validation passes, Some(false) if fails, None if tool unavailable.
fn try_heif_info_validation(path: &Path) -> Option<bool> {
    let tool_path = crate::common_utils::resolve_tool_path(crate::constants::TOOL_HEIF_INFO)?;

    let output = match std::process::Command::new(&tool_path)
        .arg(crate::safe_path_arg(path))
        .output()
    {
        Ok(out) => out,
        _ => return None,
    };

    if output.status.success() {
        // heif-info succeeded - file is structurally valid
        Some(true)
    } else {
        // heif-info failed - file may be corrupted or not truly HEIF compliant
        crate::log_debug!(
            crate::infra::static_logs::messages::LABEL_HEIC_AUDIT,
            &format!(
                "heif-info validation failed for '{}': exit_code={:?}, stderr={}",
                path.display(),
                output.status.code(),
                String::from_utf8_lossy(&output.stderr).trim()
            )
        );
        Some(false)
    }
}

#[derive(Default)]
struct ParameterEvidence {
    has_sps: bool,
    pps: Option<(bool, bool)>,
}

fn parameter_evidence(config: &[u8]) -> Option<ParameterEvidence> {
    use crate::constants::{HEIC_NAL_UNIT_TYPE_PPS, HEIC_NAL_UNIT_TYPE_SPS};
    let (array_count, mut arrays) = config.get(22..)?.split_first()?;
    let mut evidence = ParameterEvidence::default();
    let mut incomplete_pps = false;
    for _ in 0..*array_count {
        let header = arrays.split_off(..3)?;
        let array_type = header[0] & 0x3f;
        let nal_count = u16::from_be_bytes([header[1], header[2]]);
        if nal_count == 0 {
            return None;
        }
        for _ in 0..nal_count {
            let length = u16::from_be_bytes(arrays.split_off(..2)?.try_into().ok()?);
            let payload = arrays.split_off(..usize::from(length))?;
            let nal_header = payload.get(..2)?;
            if nal_header[0] >> 1 != array_type || nal_header[1].trailing_zeros() >= 3 {
                return None;
            }
            match array_type {
                HEIC_NAL_UNIT_TYPE_SPS => {
                    if !sps_agrees(payload, config)? {
                        return None;
                    }
                    evidence.has_sps = true;
                }
                HEIC_NAL_UNIT_TYPE_PPS if header[0] & 0x80 != 0 => {
                    let flags = parse_pps_rbsp_for_transquant_bypass(payload)?;
                    if evidence
                        .pps
                        .replace(flags)
                        .is_some_and(|prior| prior != flags)
                    {
                        return None;
                    }
                }
                HEIC_NAL_UNIT_TYPE_PPS => incomplete_pps = true,
                _ => {}
            }
        }
    }
    if incomplete_pps {
        evidence.pps = None;
    }
    arrays.is_empty().then_some(evidence)
}

fn sps_agrees(payload: &[u8], config: &[u8]) -> Option<bool> {
    let bytes = nal_rbsp(payload)?;
    let mut reader = BitReader::new(&bytes);
    reader.skip_bits(4)?;
    let layers = reader.read_bits(3)?;
    reader.skip_bits(1)?;
    reader.skip_profile_tier_level(true, layers)?;
    if reader.read_ue()? > 15 {
        // sps_seq_parameter_set_id
        return None;
    }
    let chroma = reader.read_ue()?;
    if chroma == 3 {
        reader.skip_bits(1)?;
    }
    if reader.read_ue()? == 0 || reader.read_ue()? == 0 {
        return None;
    }
    if reader.read_bits(1)? != 0 {
        for _ in 0..4 {
            reader.read_ue()?; // conformance window offsets
        }
    }
    Some(
        chroma == u32::from(config[16] & 3)
            && reader.read_ue()? == u32::from(config[17] & 7)
            && reader.read_ue()? == u32::from(config[18] & 7),
    )
}

pub struct BitReader<'a> {
    pub data: &'a [u8],
    pub bit_pos: usize,
}
impl<'a> BitReader<'a> {
    #[must_use]
    pub const fn new(data: &'a [u8]) -> Self {
        BitReader { data, bit_pos: 0 }
    }

    pub fn read_bits(&mut self, n: usize) -> Option<u32> {
        if n > 32 || self.bit_pos.checked_add(n)? > self.data.len().checked_mul(8)? {
            return None;
        }
        let mut value = 0u32;
        for i in 0..n {
            let byte_pos = (self.bit_pos + i) / 8;
            let bit_offset = 7 - ((self.bit_pos + i) % 8);
            let bit = (self.data[byte_pos] >> bit_offset) & 1;
            value = (value << 1) | u32::from(bit);
        }
        self.bit_pos += n;
        Some(value)
    }

    pub const fn skip_bits(&mut self, n: usize) -> Option<()> {
        let Some(next) = self.bit_pos.checked_add(n) else {
            return None;
        };
        if next > self.data.len().saturating_mul(8) {
            return None;
        }
        self.bit_pos = next;
        Some(())
    }

    pub fn read_ue(&mut self) -> Option<u32> {
        let mut leading_zeros = 0u32;
        while self.read_bits(1)? == 0 {
            leading_zeros += 1;
            if leading_zeros >= 32 {
                return None;
            }
        }
        let info = self.read_bits(usize::try_from(leading_zeros).ok()?)?;
        Some((1u32 << leading_zeros) - 1 + info)
    }

    pub fn skip_profile_tier_level(
        &mut self,
        profile_present_flag: bool,
        max_num_sub_layers_minus1: u32,
    ) -> Option<()> {
        // HEVC has at most seven temporal sublayers. Every profile record is
        // 88 bits including compatibility and constraint flags, then level_idc.
        if max_num_sub_layers_minus1 > 6 {
            return None;
        }
        self.skip_bits(if profile_present_flag { 96 } else { 8 })?;
        let layers = usize::try_from(max_num_sub_layers_minus1).ok()?;
        if layers > 0 {
            let mut extra = 0;
            for _ in 0..layers {
                if self.read_bits(1)? != 0 {
                    extra += 88;
                }
                if self.read_bits(1)? != 0 {
                    extra += 8;
                }
            }
            self.skip_bits((8 - layers) * 2 + extra)?;
        }
        Some(())
    }
}

fn nal_rbsp(payload: &[u8]) -> Option<Vec<u8>> {
    // Skip NAL unit header (2 bytes) to reach RBSP payload
    let raw_rbsp = payload.get(2..)?;

    // Remove Emulation Prevention Bytes (0x03)
    let mut rbsp = Vec::with_capacity(raw_rbsp.len());
    let mut i = 0;
    while i < raw_rbsp.len() {
        if i + 2 < raw_rbsp.len()
            && raw_rbsp[i] == 0x00
            && raw_rbsp[i + 1] == 0x00
            && raw_rbsp[i + 2] == 0x03
        {
            if *raw_rbsp.get(i + 3)? > 3 {
                return None;
            }
            rbsp.push(0x00);
            rbsp.push(0x00);
            i += 3;
        } else {
            rbsp.push(raw_rbsp[i]);
            i += 1;
        }
    }

    Some(rbsp)
}

fn parse_pps_rbsp_for_transquant_bypass(pps_payload: &[u8]) -> Option<(bool, bool)> {
    let rbsp = nal_rbsp(pps_payload)?;
    let mut reader = BitReader::new(&rbsp);

    // H.265 §7.3.2.3 pic_parameter_set_rbsp() — fields in spec order:
    reader.read_ue()?; // pps_pic_parameter_set_id  ue(v)
    reader.read_ue()?; // pps_seq_parameter_set_id  ue(v)
    reader.read_bits(1)?; // dependent_slice_segments_enabled_flag  u(1)
    reader.read_bits(1)?; // output_flag_present_flag  u(1)
    reader.read_bits(3)?; // num_extra_slice_header_bits  u(3)
    let sign_data_hiding_enabled_flag = reader.read_bits(1)?; // u(1) — must be 0 for lossless
    reader.read_bits(1)?; // cabac_init_present_flag  u(1)
    reader.read_ue()?; // num_ref_idx_l0_default_active_minus1  ue(v)
    reader.read_ue()?; // num_ref_idx_l1_default_active_minus1  ue(v)
    // SE fields: SE uses identical Exp-Golomb bit encoding as UE (H.265 §9.1);
    // only the value interpretation differs — safe to read_ue() to advance the bit pointer.
    reader.read_ue()?; // init_qp_minus26  se(v) — skip
    reader.read_bits(1)?; // constrained_intra_pred_flag  u(1)
    reader.read_bits(1)?; // transform_skip_enabled_flag  u(1)
    let cu_qp_delta_enabled_flag = reader.read_bits(1)? == 1;
    if cu_qp_delta_enabled_flag {
        reader.read_ue()?; // diff_cu_qp_delta_depth  ue(v)
    }
    reader.read_ue()?; // pps_cb_qp_offset  se(v) — skip
    reader.read_ue()?; // pps_cr_qp_offset  se(v) — skip
    reader.read_bits(1)?; // pps_slice_chroma_qp_offsets_present_flag  u(1)
    reader.read_bits(1)?; // weighted_pred_flag  u(1)
    reader.read_bits(1)?; // weighted_bipred_flag  u(1)
    let transquant_bypass_enabled_flag = reader.read_bits(1)?; // u(1)

    Some((
        transquant_bypass_enabled_flag == 1,
        sign_data_hiding_enabled_flag == 1,
    ))
}

#[cfg(feature = "v1_21")]
fn project_heif_security_limits() -> libheif_rs::SecurityLimits {
    let mut limits = libheif_rs::SecurityLimits::default();
    limits.set_max_total_memory(crate::constants::HEIC_MAX_MEMORY_LIMIT);
    limits.set_max_children_per_box(crate::constants::HEIC_MAX_CHILDREN_PER_BOX);
    limits.set_max_items(crate::constants::HEIC_MAX_ITEMS);
    limits.set_max_components(crate::constants::HEIC_MAX_COMPONENTS);
    limits.set_max_iloc_extents_per_item(crate::constants::HEIC_MAX_EXTENTS);
    limits
}

/// Parse HEIF bytes with the same explicit limits used by the full HEIC decoder.
///
/// # Errors
/// Returns an error when the context cannot be created, configured, or parsed.
pub(crate) fn read_heif_context_with_project_limits(data: &[u8]) -> Result<HeifContext<'_>> {
    let mut ctx = HeifContext::new().map_err(|error| {
        ImgQualityError::ImageReadError(format!("Failed to create HEIF context: {error}"))
    })?;

    #[cfg(feature = "v1_21")]
    ctx.set_security_limits(&project_heif_security_limits())
        .map_err(|error| {
            ImgQualityError::ImageReadError(format!(
                "Failed to configure HEIF project security limits: {error}"
            ))
        })?;

    ctx.read_bytes(data).map_err(|error| {
        ImgQualityError::ImageReadError(format!(
            "Failed to parse HEIF with project security limits: {error}"
        ))
    })?;
    Ok(ctx)
}

/// Multi-dimensional HEIC analysis (using both libheif and metadata
/// inspection).
///
/// # Errors
/// Returns an error if the file is corrupted or analysis fails.
// Rationale: This function handles complex, sequential initialization or
// business logic where further fragmentation would hinder readability and
// maintainability.
pub fn analyze_heic_file_v4(path: &Path) -> Result<(DynamicImage, HeicAnalysis)> {
    let lib_heif = LibHeif::new();

    #[cfg(feature = "v1_21")]
    let limits = project_heif_security_limits();

    let data = std::fs::read(path)?;

    // Create empty context first
    let mut ctx = HeifContext::new().map_err(|e| {
        crate::media_conversion_gate::probe_image_format_batch_audit(
            "probe_heic",
            format!("Context initialization failed | Forensic: {e}"),
        );
        ImgQualityError::ImageReadError(format!("Failed to create HEIC context: {e}"))
    })?;

    // Set security limits BEFORE reading data
    #[cfg(feature = "v1_21")]
    {
        ctx.set_security_limits(&limits).map_err(|e| {
            crate::media_conversion_gate::probe_image_format_batch_audit(
                "probe_heic",
                format!(
                    "HEIC AUDIT: Failed to set security limits | Forensic: {e} (Constraint \
                     Violation)"
                ),
            );
            ImgQualityError::ImageReadError(format!("Failed to set security limits: {e}"))
        })?;
    }

    // Now read the data with security limits applied
    let read_res = match ctx.read_bytes(&data) {
        Ok(()) => Ok(()),
        Err(e) => {
            // `final_err` is only reassigned under the v1_21 feature (security-limit
            // retry).
            #[cfg_attr(not(feature = "v1_21"), expect(unused_mut))]
            let mut final_err = e;
            let error_msg = format!("{final_err}");
            let mut recovered = false;
            if error_msg.contains("NoFtypBox") || error_msg.contains("No 'ftyp' box") {
                // File-based reading may use libheif's native I/O path, but never
                // reinterpret an embedded `ftyp` byte sequence as a new file root.
                if let Some(path_str) = path.to_str() {
                    // Create a new context for file-based reading
                    match HeifContext::new() {
                        Ok(mut file_ctx) => {
                            // Set security limits on the new context.
                            // Only reassigned under the v1_21 feature below.
                            #[cfg_attr(not(feature = "v1_21"), expect(unused_mut))]
                            let mut security_limits_ok = true;
                            #[cfg(feature = "v1_21")]
                            {
                                if let Err(set_err) = file_ctx.set_security_limits(&limits) {
                                    final_err = set_err;
                                    security_limits_ok = false;
                                }
                            }

                            // Try to read from file path
                            if security_limits_ok && matches!(file_ctx.read_file(path_str), Ok(()))
                            {
                                // Replace ctx with the successfully loaded file_ctx
                                ctx = file_ctx;
                                recovered = true;
                            }
                        }
                        Err(ctx_err) => {
                            crate::media_conversion_gate::probe_image_format_audit(
                                "probe_heic_context_new_failed",
                                path,
                                format!(
                                    "failed to create fallback HEIF context during ftyp recovery: \
                                     {ctx_err}"
                                ),
                            );
                        }
                    }
                }
            }

            if recovered { Ok(()) } else { Err(final_err) }
        }
    };

    read_res.map_err(|e| {
        let error_msg = format!("{e}");
        crate::media_conversion_gate::probe_image_format_audit(
            "probe_heic",
            path,
            format!(
                "High-level read failed for '{}' | Forensic: {error_msg}",
                path.display()
            ),
        );
        if error_msg.contains("SecurityLimitExceeded") || error_msg.contains("ipco") {
            ImgQualityError::ImageReadError(format!(
                "HEIC security limit exceeded (ipco box limit): {e}"
            ))
        } else {
            ImgQualityError::ImageReadError(format!("[CRITICAL-HEIC-V4-FAIL] {e}"))
        }
    })?;

    let handle = ctx.primary_image_handle().map_err(|e| {
        crate::media_conversion_gate::probe_image_format_batch_audit(
            "probe_heic",
            format!("Failed to get primary image handle | Forensic: {e}"),
        );
        ImgQualityError::ImageReadError(format!("Failed to get primary image: {e}"))
    })?;

    let width = handle.width();
    let height = handle.height();
    let has_alpha = handle.has_alpha_channel();
    let bit_depth = handle.luma_bits_per_pixel();

    let compression_result = classify_heic_compression(&data, path);
    if std::env::var(crate::constants::ENV_VERBOSE).is_ok() {
        crate::log_debug!(
            crate::infra::static_logs::messages::LABEL_HEIC_AUDIT,
            &format!("classify_heic_compression result: {compression_result:?}")
        );
    }
    let compression = compression_result?;
    let is_lossless = compression == crate::image_detection::CompressionType::Lossless;

    // Detect HDR and Dolby Vision
    let mut is_hdr = false;
    let mut is_dolby_vision = false;

    // Quick scan for HDR/DV boxes in the already read data
    if let Some(colr_data) = find_box_data_recursive(&data, *b"colr")
        && colr_data.len() >= 11
        && colr_data.get(0..4) == Some(b"nclx")
    {
        let primaries = u16::from_be_bytes([colr_data[4], colr_data[5]]);
        let transfer = u16::from_be_bytes([colr_data[6], colr_data[7]]);
        if primaries == 9 && (transfer == 16 || transfer == 18) {
            is_hdr = true;
        }
    }
    if find_box_data_recursive(&data, *b"dvcC").is_some()
        || find_box_data_recursive(&data, *b"dvvC").is_some()
    {
        is_dolby_vision = true;
        is_hdr = true;
    }

    let image_count = ctx.image_ids().len();
    let has_auxiliary = handle.number_of_depth_images() > 0_i32;

    // Detect gainmap and vendor-specific metadata from XMP in raw HEIC data
    let xmp_str = extract_xmp_from_heic_data(&data);
    let has_gainmap = xmp_str.as_deref().is_some_and(|xmp: &str| {
        xmp.contains("hdrgm:")
            || xmp.contains("GainMap")
            || xmp.contains("gainmap")
            || (xmp.contains("GCamera:") && xmp.contains("HDR"))
    });
    let has_vendor_metadata = xmp_str.as_deref().is_some_and(|xmp: &str| {
        xmp.contains("urn:samsung:image:")
            || xmp.contains("GCamera:")
            || xmp.contains("com.google.android.camera")
    });

    let decoded_image = lib_heif
        .decode(&handle, ColorSpace::Rgb(RgbChroma::Rgb), None)
        .map_err(|e| {
            crate::media_conversion_gate::probe_image_format_batch_audit(
                "probe_heic",
                format!("Decoding failed | Forensic: {e}"),
            );
            ImgQualityError::ImageReadError(format!("Failed to decode HEIC: {e}"))
        })?;

    let planes = decoded_image.planes();
    let plane = planes.interleaved.ok_or_else(|| {
        crate::media_conversion_gate::probe_image_format_batch_audit(
            "probe_heic",
            "HEIC AUDIT: Missing RGB plane | Forensic: planes.interleaved is None after decoding \
             (Format Incompatibility)",
        );
        ImgQualityError::ImageReadError("No RGB plane found".to_string())
    })?;

    let img = heic_rgb8_from_plane(width, height, plane.stride, plane.data)
        .map(DynamicImage::ImageRgb8)
        .ok_or_else(|| {
            crate::media_conversion_gate::probe_image_format_batch_audit(
                "probe_heic",
                format!(
                    "HEIC AUDIT: Pixel data integrity failure | Forensic: RgbImage::from_raw \
                     failed for {width}x{height} buffer (Corruption Detected)"
                ),
            );
            ImgQualityError::ImageReadError("Failed to create RGB image".to_string())
        })?;

    let codec = "HEVC".to_string();

    let analysis = HeicAnalysis {
        bit_depth: Some(bit_depth),
        codec,
        is_lossless,
        has_alpha,
        image_count,
        hdr: HeicHdrInfo {
            is_hdr,
            is_dolby_vision,
            has_gainmap,
        },
        aux: HeicAuxInfo {
            has_auxiliary,
            has_vendor_metadata,
        },
    };

    crate::log_debug!(
        crate::infra::static_logs::messages::LABEL_HEIC_AUDIT,
        &format!(
            "Analysis complete for '{}' | Forensic: {}x{}, bit_depth={}, lossless={}, hdr={}, \
             dv={}",
            path.display(),
            width,
            height,
            bit_depth,
            is_lossless,
            is_hdr,
            is_dolby_vision
        )
    );

    Ok((img, analysis))
}

// libheif aligns rows. RgbImage expects tightly packed, interleaved RGB8.
fn heic_rgb8_from_plane(
    width: u32,
    height: u32,
    stride: usize,
    data: &[u8],
) -> Option<image::RgbImage> {
    let row = usize::try_from(width).ok()?.checked_mul(3)?;
    let rows = usize::try_from(height).ok()?;
    if row == 0 || rows == 0 || stride < row {
        return None;
    }
    let span = (rows - 1).checked_mul(stride)?.checked_add(row)?;
    let plane = data.get(..span)?;
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(row.checked_mul(rows)?).ok()?;
    for line in plane.chunks(stride) {
        pixels.extend_from_slice(line.get(..row)?);
    }
    image::RgbImage::from_raw(width, height, pixels)
}

pub fn is_heic_file(path: &Path) -> std::io::Result<bool> {
    // Rely strictly on magic bytes, NOT extensions, to avoid deep analysis failures
    // (e.g. NoFtypBox) on files that just happen to have a .heic extension but
    // contain different format data.
    use std::io::Read;
    let mut file = std::fs::File::open(path).map_err(|err| {
        std::io::Error::new(
            err.kind(),
            format!(
                "failed to open HEIC magic probe target {}: {err}",
                path.display()
            ),
        )
    })?;
    let mut buffer = [0u8; 12];
    let n = file.read(&mut buffer).map_err(|err| {
        std::io::Error::new(
            err.kind(),
            format!(
                "failed to read HEIC magic probe target {}: {err}",
                path.display()
            ),
        )
    })?;
    if n >= 12 && &buffer[4..8] == b"ftyp" {
        let brand = &buffer[8..12];
        if matches!(
            brand,
            b"heic" | b"heix" | b"heim" | b"heis" | b"hevc" | b"hevx" | b"hev1" | b"mif1" | b"msf1"
        ) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Extract XMP packet string from raw HEIC/HEIF binary data.
///
/// HEIC files store XMP in an `xml ` item. This scanner looks for the canonical
/// XMP packet header (`<?xpacket begin`) or the `<x:xmpmeta` root element
/// directly in the raw bytes (they are always UTF-8 / ASCII-compatible).
///
/// Returns `None` if no XMP data is found.
/// # Panics
/// Panics if the HEIC data is corrupted and XMP markers are found but the
/// following data is inaccessible.
#[must_use]
pub fn extract_xmp_from_heic_data(data: &[u8]) -> Option<String> {
    // 🛡️ Security: Limit total data size to 100MB for XMP scanning to prevent
    // timeouts
    if crate::numeric_cast::usize_to_u64(data.len()) > crate::constants::HEIC_MAX_XMP_SCAN_BYTES {
        return None;
    }

    // XMP packet starts with <?xpacket begin or <x:xmpmeta or <rdf:RDF
    let markers: &[&[u8]] = &[b"<?xpacket begin", b"<x:xmpmeta", b"<rdf:RDF"];
    for marker in markers {
        if let Some(start) = data.windows(marker.len()).position(|w| w == *marker) {
            // XMP is always UTF-8; grab up to 64 KB from the start marker
            let end = (start + crate::constants::HEIC_XMP_GRAB_BYTES).min(data.len());
            return String::from_utf8_lossy(data.get(start..end)?)
                .into_owned()
                .into();
        }
    }
    None
}

/// Find a box payload through the shared boundary-checked ISOBMFF walker.
#[must_use]
pub fn find_box_payload_by_magic(data: &[u8], box_type: [u8; 4]) -> Option<&[u8]> {
    crate::common_utils::find_box_data_recursive(data, box_type)
}

#[cfg(test)]
mod tests {
    include!("../../tests/internal/heic_analysis.rs");
}
