//! Advanced IMG shares regular admission, encoding and staging. The advanced
//! worker retains its own settings and binds each delivery to `SourceSnapshot`.
#![expect(
    clippy::redundant_pub_crate,
    reason = "only the IMG binary calls these helpers"
)]
use super::{
    AutoConvertConfig, ConversionOutput, FormatKind, auto_convert_build_options,
    convert_result_to_output, copy_original_if_adjacent_mode, publish_lossless_pixels,
};
use anyhow::{Context, Result, ensure};
use foundation::common_utils::calculate_blake3_hash;
use foundation::image::modern_lossy_static::{
    ModernLossyStaticCandidate, PixelInput, StaticProbe, inspect_advanced_static,
    inspect_regular_static, supports_original_delivery, supports_pixel_encoding,
};
use img::lossless_converter::{get_output_path, verify_advanced_lossless_output};
use std::path::Path;

pub(super) const ORIGINAL: &str = "Verified original format staged for Photos";

pub(super) fn photos_enabled() -> bool {
    !super::exclude_regular()
        && std::env::var_os("PEMIA_ADVANCED_PHOTOS").as_deref() == Some(std::ffi::OsStr::new("1"))
}

pub(super) fn photos_original(
    input: &Path,
    config: &AutoConvertConfig,
) -> Result<Option<ConversionOutput>> {
    let format = foundation::format_detect::detect_true_format(input)?;
    if !supports_original_delivery(format)
        || foundation::metadata::find_aae_sidecar(input)?.is_some()
    {
        return Ok(None);
    }
    let StaticProbe::Admitted(candidate, None) = inspect_regular_static(input, format)? else {
        return Ok(None);
    };
    stage_original(&candidate, config).map(Some)
}

/// Called only after the full JPEG effort search and exact JXL integrity check.
pub(super) fn verified_existing_jxl(
    input: &Path,
    source_hash: String,
    config: &AutoConvertConfig,
) -> Result<ConversionOutput> {
    stage_original(
        &ModernLossyStaticCandidate {
            path: input.to_path_buf(),
            rel_path: String::new(),
            format: FormatKind::Jxl,
            blake3: source_hash,
        },
        config,
    )
}

fn stage_original(
    candidate: &ModernLossyStaticCandidate,
    config: &AutoConvertConfig,
) -> Result<ConversionOutput> {
    let input = candidate.path.as_path();
    let format = candidate.format;
    ensure!(
        config.output_dir.is_some() && !config.in_place() && !config.delete_original(),
        "Photos original delivery requires private staging and a retained source"
    );
    let extension = format
        .canonical_extension()
        .context("No original delivery extension")?;
    let options = auto_convert_build_options(config, extension.into(), "original format".into());
    let output = get_output_path(input, extension, &options)?;
    let staging = foundation::media_conversion_gate::private_media_tempdir("advanced-static-")?;
    let staged = staging.path().join(format!("original.{extension}"));
    foundation::fast_img::stage_advanced_static_original(candidate, &staged)?;
    let expected = calculate_blake3_hash(&staged)?;
    let committed = foundation::conversion::commit_temp_to_output_preserving_exact_payload_checked(
        &staged,
        &output,
        false,
        Some(input),
        |file| {
            if expected != candidate.blake3 {
                verify_advanced_lossless_output(input, file)
                    .map_err(foundation::UnifiedError::verification_io_error)?;
            }
            if calculate_blake3_hash(file).map_err(std::io::Error::other)? != expected
                || calculate_blake3_hash(input).map_err(std::io::Error::other)? != candidate.blake3
            {
                return Err(std::io::Error::other("Original or staged delivery changed"));
            }
            Ok(true)
        },
    )?;
    ensure!(
        committed,
        "Original destination already exists; source retained"
    );
    foundation::log_detail!(&format!(
        "Advanced IMG: verified regular {extension} original staged for Photos; no encoding"
    ));
    Ok(ConversionOutput {
        original_path: input.display().to_string(),
        output_path: output.display().to_string(),
        message: ORIGINAL.into(),
        skipped: false,
        ignored: false,
        original_size: input.metadata()?.len(),
        output_size: Some(output.metadata()?.len()),
        size_reduction: None,
        blake3: Some(expected),
    })
}

pub(super) fn lossless_pixels(
    input: &Path,
    config: &AutoConvertConfig,
) -> Result<Option<ConversionOutput>> {
    let format = foundation::format_detect::detect_true_format(input)?;
    let exclusive = super::exclude_regular();
    if !supports_pixel_encoding(format)
        || (exclusive && !matches!(format, FormatKind::Png | FormatKind::Bmp))
    {
        return Ok(None);
    }
    let candidate = match inspect_advanced_static(input, format)? {
        StaticProbe::Admitted(candidate, Some(PixelInput::BmpBgrx)) => candidate,
        StaticProbe::Admitted(candidate, Some(_)) if !exclusive => candidate,
        StaticProbe::ProfileRepair(candidate) => {
            if !img::lossless_converter::image_repair_allowed() {
                // Repair is disabled. Preserve even the original checksum and
                // keep the XMP separate, without invoking a metadata rewriter.
                foundation::copy_original_on_skip(
                    input,
                    config.output_dir.as_deref(),
                    config.base_dir.as_deref(),
                )?;
                return Ok(Some(convert_result_to_output(
                    foundation::TaskResult::skipped_custom(
                        input,
                        input.metadata()?.len(),
                        "PNG iCCP payload is intact. Enable Advanced IMG repair to correct its checksum.",
                        "source_proof_unavailable",
                    ),
                )?));
            }
            foundation::log_detail!(
                "Advanced IMG: verifying payload-only PNG iCCP checksum for private repair"
            );
            candidate
        }
        _ => return Ok(None),
    };
    if !config.force() && img::lossless_converter::is_already_processed(input) {
        return Ok(Some(convert_result_to_output(
            foundation::TaskResult::skipped_duplicate(input)?,
        )?));
    }
    let options =
        auto_convert_build_options(config, format!("{format:?}"), "lossless pixels".into());
    let output = get_output_path(input, "JXL", &options)?;
    if output.exists() && !config.force() {
        return Ok(Some(convert_result_to_output(
            foundation::TaskResult::skipped_exists(input, &output)?,
        )?));
    }
    foundation::log_detail!(&format!(
        "Advanced IMG: regular {format:?} pixel route, JXL d=0; preserve color, orientation and hidden RGB"
    ));
    let task = publish_lossless_pixels(input, &candidate.blake3, &output, &options)?;
    if task.skipped {
        copy_original_if_adjacent_mode(input, config)?;
    } else {
        foundation::metadata::handle_aae_sidecar(input, &output)?;
        if config.delete_original() {
            img::lossless_converter::delete_verified_lossless_source(
                input,
                &output,
                Some(&candidate.blake3),
            )?;
        }
        foundation::conversion::mark_as_processed(input);
        foundation::progress_mode::jxl_success();
    }
    Ok(Some(convert_result_to_output(task)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn advanced_photos_stages_an_intact_disguised_psd_but_not_an_edit_pair() -> Result<()> {
        let _env = super::super::FAST_IMG_TEST_ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let root = tempfile::tempdir()?;
        let input = root.path().join("still.jpg");
        let mut bytes = b"8BPS\0\x01\0\0\0\0\0\0\0\x03\0\0\0\x01\0\0\0\x01\0\x08\0\x03".to_vec();
        bytes.extend([0; 14]);
        bytes.extend([11, 22, 33]);
        std::fs::write(&input, &bytes)?;
        let output_dir = root.path().join("staged");
        std::fs::create_dir(&output_dir)?;
        let config = AutoConvertConfig {
            output_dir: Some(output_dir.clone()),
            base_dir: Some(root.path().to_owned()),
            flags: img::ConfigFlags::empty(),
            size_tolerance_bytes: 0,
            child_threads: 1,
            cache: None,
            tool_preflight: std::sync::Arc::default(),
            error_mode: foundation::BatchErrorMode::FailFast,
        };
        let result = photos_original(&input, &config)?.context("PSD staging skipped")?;
        let staged = Path::new(&result.output_path);
        assert!(staged.starts_with(&output_dir));
        assert!(
            staged
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("psd"))
        );
        assert_eq!(result.message, ORIGINAL);
        assert_eq!(std::fs::read(staged)?, bytes);
        std::fs::write(input.with_extension("psd"), &bytes)?;
        std::fs::write(
            input.with_extension("xmp"),
            br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about=""/></rdf:RDF></x:xmpmeta>"#,
        )?;
        let error = photos_original(&input, &config)
            .err()
            .context("Shared XMP accepted")?;
        assert!(
            error.to_string().contains("Ambiguous IMG sidecar"),
            "{error}"
        );
        std::fs::write(input.with_extension("AAE"), b"opaque edits")?;
        assert!(photos_original(&input, &config)?.is_none());
        assert_eq!(std::fs::read(&input)?, bytes);
        Ok(())
    }
}
