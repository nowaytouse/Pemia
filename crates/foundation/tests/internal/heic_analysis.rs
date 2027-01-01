// SMOKE TESTS: Basic sanity checks for HEIC analysis.
// These tests verify basic control flow and magic byte detection but do not
// perform deep forensic validation on real media assets.
use super::*;

#[test]
fn linked_libheif_includes_the_security_release() {
    let version = LibHeif::new().version();
    assert!(
        version >= [1, 23, 5],
        "linked libheif is insecure: {version:?}"
    );
}

#[test]
fn smoke_is_heic_file() {
    use std::io::Write;
    use tempfile::Builder;

    let mut heic_test_builder = Builder::new()
        .suffix(".heic")
        .tempfile()
        .unwrap_or_else(|_| panic!("create temp heic"));
    heic_test_builder
        .write_all(&[0, 0, 0, 12, b'f', b't', b'y', b'p', b'h', b'e', b'i', b'c'])
        .unwrap_or_else(|_| panic!("write heic header"));

    let mut heif_sample_builder = Builder::new()
        .suffix(".HEIF")
        .tempfile()
        .unwrap_or_else(|_| panic!("create temp heif"));
    heif_sample_builder
        .write_all(&[0, 0, 0, 12, b'f', b't', b'y', b'p', b'm', b'i', b'f', b'1'])
        .unwrap_or_else(|_| panic!("write heif header"));

    assert!(is_heic_file(heic_test_builder.path()).expect("HEIC magic probe"));
    assert!(is_heic_file(heif_sample_builder.path()).expect("HEIF magic probe"));

    let mut jpeg_builder = Builder::new().suffix(".jpg").tempfile().unwrap();
    jpeg_builder.write_all(&[0xFF, 0xD8, 0xFF]).unwrap();
    assert!(!is_heic_file(jpeg_builder.path()).expect("JPEG magic probe"));
}

#[test]
fn is_heic_file_missing_file_returns_error_not_false() {
    let dir = tempfile::tempdir().expect("tempdir");
    let missing = dir.path().join("missing.heic");

    let err = is_heic_file(&missing).expect_err("missing HEIC probe target must be an error");

    assert!(err.to_string().contains("missing.heic"));
}

#[cfg(feature = "v1_21")]
mod hvc_tests {
    use super::*;

    #[test]
    fn smoke_heic_bit_depth_parsing_honest() {
        let mut hvcc = vec![0u8; 20];
        // Byte 17: bit_depth_luma_minus8 (bits 0-2)
        // Byte 18: bit_depth_chroma_minus8 (bits 0-2)
        hvcc[17] = 0b0000_0010; // 10-bit luma (2 + 8)
        hvcc[18] = 0b0000_0100; // 12-bit chroma (4 + 8)

        let (luma, chroma) = extract_hevc_bit_depths(&hvcc).expect("Production function failed");
        assert_eq!(
            luma, 10,
            "Failed to extract correct luma depth from Byte 17"
        );
        assert_eq!(
            chroma, 12,
            "Failed to extract correct chroma depth from Byte 18"
        );

        // Verify it doesn't cross-contaminate
        hvcc[17] = 0b1110_0010; // High bits set, low bits = 2
        let (luma_only, _) = extract_hevc_bit_depths(&hvcc).unwrap();
        assert_eq!(
            luma_only, 10,
            "Luma depth extraction was polluted by high bits"
        );
    }

    #[test]
    fn smoke_hevc_sps_parser_sync_simple_no_profile() {
        // VPS=0, Layers=1 (max_sub_layers_minus1), Nesting=1
        let mut rbsp = vec![0u8; 32];
        rbsp[0] = 0b0000_0011;

        // Header ends at bit 8 (Byte 1).
        // General PTL + Level: 96 bits. Ends at bit 104 (Byte 13).
        // Bits 104 to 120 (Byte 15): Reserved + sub-layer loop.

        // Byte 13: [0][0][000000] -> sub_layer_profile_present=0, sub_layer_level_present=0
        rbsp[13] = 0b0000_0000;

        // Target ue(0) starts at bit 120 (Byte 15)
        // 0b1000_0000
        rbsp[15] = 0b1000_0000;

        let mut reader = BitReader::new(&rbsp);
        reader.read_bits(4).unwrap();
        let layers = reader.read_bits(3).unwrap();
        let _ = reader.read_bits(1).unwrap();

        reader
            .skip_profile_tier_level(true, layers)
            .expect("Failed to skip simple PTL");

        let pos_after = reader.bit_pos;
        let sps_id = reader.read_ue();
        assert_eq!(
            sps_id,
            Some(0),
            "Bitstream desync at bit {pos_after} (expected 120)"
        );
    }

    #[test]
    fn smoke_hevc_sps_parser_sync_complex() {
        // VPS=0, Layers=1 (max_sub_layers_minus1), Nesting=1
        let mut rbsp = vec![0u8; 64];
        rbsp[0] = 0b0000_0011;

        // Byte 13: [1][0][000000] -> sub_layer_profile_present=1, sub_layer_level_present=0
        rbsp[13] = 0b1000_0000;

        // Bits 106 to 120: Reserved 2bits for i=1 to 7 (14 bits).

        // Sub-layer details start at bit 120.
        // sub_layer_profile_present[0]=1 -> skip 88 bits.
        // Ends at bit 120 + 88 = 208 (Byte 26).

        // Byte 26: Target ue(0) -> 0b1000_0000
        rbsp[26] = 0b1000_0000;

        let mut reader = BitReader::new(&rbsp);
        reader.read_bits(4).unwrap();
        let layers = reader.read_bits(3).unwrap();
        let _ = reader.read_bits(1).unwrap();

        reader
            .skip_profile_tier_level(true, layers)
            .expect("Failed to skip complex PTL");

        let pos_after = reader.bit_pos;
        let sps_id = reader.read_ue();
        assert_eq!(
            sps_id,
            Some(0),
            "Bitstream desync at bit {pos_after} (expected 208)"
        );
    }
}

#[test]
fn smoke_extract_xmp_from_heic_data() {
    let mut data = vec![0u8; 100];
    let xmp_content = "<x:xmpmeta>test</x:xmpmeta>";
    let start_pos = 20;
    data[start_pos..start_pos + xmp_content.len()].copy_from_slice(xmp_content.as_bytes());

    let extracted = extract_xmp_from_heic_data(&data).unwrap();
    assert!(extracted.starts_with(xmp_content));
}

#[test]
fn smoke_find_box_payload_by_magic() {
    let magic = *b"test";
    let payload = b"hello";
    let mut data = 13u32.to_be_bytes().to_vec();
    data.extend_from_slice(&magic);
    data.extend_from_slice(payload);

    let result = find_box_payload_by_magic(&data, magic).unwrap();
    assert_eq!(result, payload);

    // Test truncated box
    let truncated_data = &data[..10];
    assert!(find_box_payload_by_magic(truncated_data, magic).is_none());
}

fn synthetic_isobmff_with_hvccs(payloads: &[&[u8]]) -> Vec<u8> {
    synthetic_heic(payloads, None)
}

fn synthetic_heic(payloads: &[&[u8]], grid_associations: Option<&[u8]>) -> Vec<u8> {
    fn push_box(out: &mut Vec<u8>, box_type: [u8; 4], payload: &[u8]) {
        let size = u32::try_from(payload.len() + 8).expect("box size fits u32");
        out.extend_from_slice(&size.to_be_bytes());
        out.extend_from_slice(&box_type);
        out.extend_from_slice(payload);
    }

    let mut data = Vec::new();
    push_box(&mut data, *b"ftyp", &[0, 0, 0, 0, b'h', b'e', b'i', b'c']);
    let mut meta = vec![0; 4];
    push_box(&mut meta, *b"pitm", &[0, 0, 0, 0, 0, 1]);
    let count = if grid_associations.is_some() { 3 } else { 1 };
    let mut iinf = vec![0, 0, 0, 0, 0, count];
    for id in 1..=count {
        let mut item = vec![2, 0, 0, 0, 0, id, 0, 0];
        item.extend_from_slice(if count == 3 && id == 1 {
            b"grid"
        } else {
            b"hvc1"
        });
        item.push(0);
        push_box(&mut iinf, *b"infe", &item);
    }
    push_box(&mut meta, *b"iinf", &iinf);
    let mut ipco = Vec::new();
    for payload in payloads {
        push_box(&mut ipco, *b"hvcC", payload);
    }
    let mut iprp = Vec::new();
    push_box(&mut iprp, *b"ipco", &ipco);
    if let Some(rows) = grid_associations {
        let mut refs = vec![0; 4];
        push_box(&mut refs, *b"dimg", &[0, 1, 0, 2, 0, 2, 0, 3]);
        push_box(&mut meta, *b"iref", &refs);
        let mut ipma = vec![0, 0, 0, 0, 0, 0, 0, 2];
        ipma.extend_from_slice(rows);
        push_box(&mut iprp, *b"ipma", &ipma);
    } else {
        // Only the first property belongs to primary item 1.
        push_box(&mut iprp, *b"ipma", &[0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1]);
    }
    push_box(&mut meta, *b"iprp", &iprp);
    push_box(&mut data, *b"meta", &meta);
    data
}

fn synthetic_isobmff_with_hvcc(payload: &[u8]) -> Vec<u8> {
    synthetic_isobmff_with_hvccs(&[payload])
}

fn synthetic_420_hvcc() -> Vec<u8> {
    // One SPS from a synthetic solid-color 64x64 HEIC tile. No picture payload.
    let mut record = vec![0; 23];
    record[0] = 1;
    record[1] = 3;
    record[16] = 1;
    record[22] = 1;
    record.extend_from_slice(&[
        0x61, 0, 1, 0, 43, 0x42, 1, 1, 3, 0x70, 0, 0, 3, 0, 0x90, 0, 0, 3, 0, 0, 3, 0, 0x1e, 0xa0,
        0x20, 0x81, 5, 0x96, 0xea, 0x49, 0x29, 0xae, 0x6e, 2, 0x1a, 0x0c, 8, 0, 0, 3, 0, 0xc8, 0,
        0, 3, 0, 8, 0x40,
    ]);
    record
}

#[test]
fn heic_subsampling_requires_agreeing_sequence_and_configuration() {
    let hvcc_payload = synthetic_420_hvcc();
    let data = synthetic_isobmff_with_hvcc(&hvcc_payload);
    let path = std::path::Path::new("test.heic");
    assert_eq!(
        classify_heic_compression(&data, path).unwrap(),
        crate::image_detection::CompressionType::Lossy
    );
    for offset in [16, 17, 18] {
        let mut conflicting = hvcc_payload.clone();
        conflicting[offset] ^= 1;
        assert_eq!(
            classify_heic_compression(&synthetic_isobmff_with_hvcc(&conflicting), path).unwrap(),
            crate::image_detection::CompressionType::Unknown
        );
    }
    assert_eq!(
        classify_heic_compression(&synthetic_isobmff_with_hvcc(&hvcc_payload[..28]), path).unwrap(),
        crate::image_detection::CompressionType::Unknown
    );
    assert!(BitReader::new(&[]).read_ue().is_none());
}

#[test]
fn classify_heic_compression_reserved_profile_is_unknown_not_lossy() {
    // profile_idc 5 is reserved by the HEVC spec: no evidence ladder applies.
    // Must classify Unknown — never a fabricated "safe default lossy".
    let mut hvcc_payload = vec![0u8; 23];
    hvcc_payload[0] = 1;
    hvcc_payload[1] = 5; // reserved profile_idc
    hvcc_payload[16] = 3; // chroma_format_idc = 4:4:4

    let data = synthetic_isobmff_with_hvcc(&hvcc_payload);
    assert_eq!(
        classify_heic_compression(&data, std::path::Path::new("reserved.heic")).unwrap(),
        crate::image_detection::CompressionType::Unknown
    );
}

#[test]
fn heic_pps_evidence_requires_complete_agreeing_records() {
    // Minimal fields through transquant_bypass_enabled_flag.
    const BYPASS_DISABLED: [u8; 5] = [0x44, 0x01, 0xc0, 0x71, 0x84];
    const BYPASS_ENABLED: [u8; 5] = [0x44, 0x01, 0xc0, 0x71, 0x8c];

    let mut config = vec![0; 23];
    config[22] = 1;
    config.extend_from_slice(&[0xa2, 0, 2]);
    for pps in [BYPASS_DISABLED, BYPASS_DISABLED] {
        config.extend_from_slice(&[0, 5]);
        config.extend_from_slice(&pps);
    }
    assert_eq!(
        parameter_evidence(&config).and_then(|ev| ev.pps),
        Some((false, false))
    );

    let end = config.len();
    config[end - 5..].copy_from_slice(&BYPASS_ENABLED);
    assert!(parameter_evidence(&config).is_none());
    config.pop();
    assert!(parameter_evidence(&config).is_none());
}

#[test]
fn classify_heic_compression_rext_444_without_pps_is_unknown() {
    // RExt + 4:4:4 but no parsable PPS arrays inside hvcC: insufficient
    // evidence — Unknown, previously an error/lossy fabrication.
    let mut hvcc_payload = vec![0u8; 23];
    hvcc_payload[0] = 1;
    hvcc_payload[1] = 4; // profile_idc = RExt
    hvcc_payload[16] = 3; // chroma_format_idc = 4:4:4
    hvcc_payload[22] = 0; // num_nalu_arrays = 0 (no PPS evidence)

    let data = synthetic_isobmff_with_hvcc(&hvcc_payload);
    assert_eq!(
        classify_heic_compression(&data, std::path::Path::new("nopps.heic")).unwrap(),
        crate::image_detection::CompressionType::Unknown
    );
}

#[test]
fn classify_heic_compression_uses_primary_codec_configuration() {
    let lossy_420 = synthetic_420_hvcc();
    let mut ambiguous_444 = vec![0u8; 23];
    ambiguous_444[0] = 1;
    ambiguous_444[1] = 4;
    ambiguous_444[16] = 3;

    let mixed = synthetic_isobmff_with_hvccs(&[&ambiguous_444, &lossy_420]);
    assert_eq!(
        classify_heic_compression(&mixed, std::path::Path::new("mixed.heic")).unwrap(),
        crate::image_detection::CompressionType::Unknown,
        "a lossy thumbnail/auxiliary hvcC must not classify an ambiguous primary item"
    );

    let mut unassociated = synthetic_isobmff_with_hvcc(&lossy_420);
    *unassociated.last_mut().unwrap() = 0;
    assert_eq!(
        classify_heic_compression(&unassociated, std::path::Path::new("unassociated.heic"))
            .unwrap(),
        crate::image_detection::CompressionType::Unknown,
        "an unused codec property cannot establish the primary item's compression"
    );

    let mixed_primary_lossy = synthetic_isobmff_with_hvccs(&[&lossy_420, &ambiguous_444]);
    assert_eq!(
        classify_heic_compression(
            &mixed_primary_lossy,
            std::path::Path::new("primary-lossy.heic")
        )
        .unwrap(),
        crate::image_detection::CompressionType::Lossy
    );
    let mut wrong_type = synthetic_isobmff_with_hvcc(&lossy_420);
    let offset = wrong_type.windows(4).position(|w| w == b"hvc1").unwrap();
    wrong_type[offset..offset + 4].copy_from_slice(b"unci");
    assert_eq!(
        classify_heic_compression(&wrong_type, std::path::Path::new("uncompressed.heif")).unwrap(),
        crate::image_detection::CompressionType::Unknown
    );

    let all_lossy = synthetic_isobmff_with_hvccs(&[&lossy_420, &lossy_420]);
    assert_eq!(
        classify_heic_compression(&all_lossy, std::path::Path::new("all-lossy.heic")).unwrap(),
        crate::image_detection::CompressionType::Lossy
    );
}

#[test]
fn heic_grid_binds_tile_payloads_and_rejects_conflicting_codecs() {
    use crate::image_detection::CompressionType::{Lossy, Unknown};
    let config = synthetic_420_hvcc();
    let inspect = |data: &[u8]| classify_heic_compression(data, Path::new("grid.heic")).unwrap();
    let rows = Some([0, 2, 1, 1, 0, 3, 1, 2].as_slice());
    let tiles = synthetic_heic(&[&config, &config], rows);
    assert_eq!(inspect(&tiles), Lossy);
    let mut other = config.clone();
    other[17] ^= 1;
    assert_eq!(inspect(&synthetic_heic(&[&config, &other], rows)), Unknown);

    let mut mixed = synthetic_heic(&[&config, &config], Some(&[0, 2, 2, 1, 2, 0, 3, 1, 1]));
    let last = mixed.windows(4).rposition(|w| w == b"hvcC").unwrap();
    mixed[last..last + 4].copy_from_slice(b"av1C");
    assert_eq!(inspect(&mixed), Unknown);
}

#[test]
fn generated_heic_grid_uses_coded_tile_properties() {
    let encoder = crate::common_utils::resolve_tool_path("heif-enc")
        .expect("HEIC grid regression requires heif-enc with --cut-tiles");
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("input.png");
    let output = dir.path().join("grid.heic");
    image::RgbImage::from_pixel(128, 128, image::Rgb([24, 48, 96]))
        .save(&input)
        .unwrap();
    let status = std::process::Command::new(encoder)
        .args(["--cut-tiles", "64", "--no-alpha", "-o"])
        .arg(&output)
        .arg(&input)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .unwrap();
    assert!(status.success(), "heif-enc failed: {status}");
    let data = std::fs::read(&output).unwrap();
    read_heif_context_with_project_limits(&data).expect("valid generated grid");
    let (_, tiles) = crate::image::image_formats::heif_items::primary_codec(&data, *b"hvcC")
        .expect("HEIC primary codec");
    assert_eq!(tiles.len(), 4, "expected four coded tiles on a 2×2 grid");
    assert_eq!(
        classify_heic_compression(&data, &output).unwrap(),
        crate::image_detection::CompressionType::Lossy
    );
    let mut mismatched = data;
    let tile = mismatched.windows(4).position(|w| w == b"hvc1").unwrap();
    mismatched[tile..tile + 4].copy_from_slice(b"unci");
    assert_eq!(
        classify_heic_compression(&mismatched, &output).unwrap(),
        crate::image_detection::CompressionType::Unknown
    );
}

#[test]
fn classify_heic_monochrome_is_not_subsampling_evidence() {
    let mut hvcc_payload = vec![0u8; 23];
    hvcc_payload[0] = 1;
    hvcc_payload[1] = 4; // RExt
    hvcc_payload[16] = 0; // monochrome: no chroma samples to discard
    hvcc_payload[22] = 0; // no PPS proof

    let data = synthetic_isobmff_with_hvcc(&hvcc_payload);
    assert_eq!(
        classify_heic_compression(&data, std::path::Path::new("mono.heic")).unwrap(),
        crate::image_detection::CompressionType::Unknown
    );
}

#[test]
fn classify_heic_compression_fails_closed_without_hvcc() {
    let data = vec![0u8; 64]; // ISOBMFF-ish bytes with no hvcC box
    let error = classify_heic_compression(&data, std::path::Path::new("no-hvcc.heic"))
        .expect_err("missing hvcC must not fabricate a compression verdict");
    assert!(
        error.to_string().contains("no hvcC"),
        "error should name the missing hvcC box: {error}"
    );
}

#[test]
fn classify_heic_compression_fails_closed_on_truncated_hvcc() {
    // Structurally valid boxes, but the hvcC payload (12 bytes) is shorter
    // than the 23 fixed HEVCDecoderConfigurationRecord bytes.
    let data = synthetic_isobmff_with_hvcc(&[0u8; 12]);

    let error = classify_heic_compression(&data, std::path::Path::new("short-hvcc.heic"))
        .expect_err("truncated hvcC must not fabricate a compression verdict");
    assert!(
        error.to_string().contains("hvcC box is"),
        "error should state the truncated hvcC length: {error}"
    );
}

#[test]
fn heic_preview_skips_padding_between_rgb8_rows() {
    let padded = [1, 2, 3, 0xde, 0xad, 4, 5, 6, 0xbe, 0xef];
    let expected = [1, 2, 3, 4, 5, 6];
    for (stride, data) in [(5, &padded[..]), (5, &padded[..8]), (3, &expected[..])] {
        let image = heic_rgb8_from_plane(1, 2, stride, data).expect("two complete RGB8 rows");
        assert_eq!(
            image.pixels().iter().flat_map(|p| p.0).collect::<Vec<_>>(),
            expected
        );
    }
}

#[test]
fn heic_preview_rejects_short_and_overflowing_planes() {
    let data = [0; 8];
    for (w, h, stride) in [
        (0, 1, 0),
        (1, 0, 3),
        (1, 2, 2),
        (1, 2, 6),
        (1, 2, usize::MAX),
        (u32::MAX, u32::MAX, usize::MAX),
    ] {
        assert!(heic_rgb8_from_plane(w, h, stride, &data).is_none());
    }
}
