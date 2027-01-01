//! An actual synthetic ISO-only HDR JPEG and its successfully encoded,
//! gain-map-absent AVIF are kept to prevent silent source replacement.

use anyhow::{Context, Result};
use foundation::image::{
    format_detect::{FormatKind, detect_true_format},
    special_media::{original_only, require_replaceable, require_verified_replacement},
};
use std::fs;

#[test]
fn iso_only_ultrahdr_rejects_silently_flattened_avif() -> Result<()> {
    let source_bytes = include_bytes!("fixtures/iso_only_ultrahdr.jpg.fixture");
    let candidate_bytes = include_bytes!("fixtures/iso_only_flattened.avif.fixture");
    let root = tempfile::tempdir()?;
    let source = root.path().join("source.jpg");
    let candidate = root.path().join("candidate.avif");
    fs::write(&source, source_bytes)?;
    fs::write(&candidate, candidate_bytes)?;
    assert_eq!(detect_true_format(&source)?, FormatKind::Jpeg);
    assert_eq!(detect_true_format(&candidate)?, FormatKind::Avif);
    assert!(foundation::image_jpeg_analysis::is_ultra_hdr_jpeg(
        source_bytes
    ));
    let reason = original_only(&source)?.context("HDR source must be retained")?;
    assert!(reason.contains("Ultra HDR JPEG gain map"), "{reason}");
    assert!(require_replaceable(&source).is_err());
    assert!(require_verified_replacement(&source, &candidate).is_err());
    assert_eq!(fs::read(&source)?, source_bytes);
    assert_eq!(fs::read(&candidate)?, candidate_bytes);
    Ok(())
}
