use std::{fs, process::Command};

#[test]
fn jpeg_contract_preserves_source_and_rejects_replacement() -> Result<(), Box<dyn std::error::Error>>
{
    let self_test = Command::new(env!("CARGO_BIN_EXE_pemia-media-router"))
        .arg("--self-test")
        .output()?;
    assert!(self_test.status.success());
    assert_eq!(self_test.stdout, b"pemia-media-router 1 ok\n");
    let dir = tempfile::tempdir()?;
    let input = dir.path().join("input.jpg");
    let output = dir.path().join("output.jxl");
    image::RgbImage::from_pixel(32, 24, image::Rgb([17, 23, 51])).save(&input)?;
    let original = fs::read(&input)?;
    let run = |operation: &str| {
        Command::new(env!("CARGO_BIN_EXE_pemia-media-router"))
            .arg(operation)
            .arg(&input)
            .arg(&output)
            .output()
    };
    for op in ["jpeg-optimize", "animation-optimize"] {
        let frozen = run(op)?;
        assert_eq!(frozen.status.code(), Some(2));
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&frozen.stderr)?["error"],
            "realtime_frozen"
        );
        assert!(!output.exists());
    }
    let converted = run("jpeg-convert")?;
    assert!(converted.status.success());
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&converted.stdout)?,
        serde_json::Value::Null
    );
    assert!(run("jpeg-verify")?.status.success());
    assert!(!run("jpeg-convert")?.status.success());
    assert_eq!(fs::read(&input)?, original);
    fs::write(&input, b"invalid")?;
    assert!(!run("jpeg-verify")?.status.success());
    Ok(())
}
