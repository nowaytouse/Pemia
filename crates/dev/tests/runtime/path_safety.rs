use foundation::path_safety::{exiftool_path_arg, magick_safe_path};
use std::path::Path;

#[test]
fn path_safety_suite() {
    test_sers_truncation_defense();
    test_exiftool_argument_injection_defense();
}

fn test_sers_truncation_defense() {
    // Poison Pill: absolute path that triggers V7 pointer offset bug
    let path = Path::new("crates/dev/tests/edge/images/poison_pill_grayscale_icc.jpg");
    let arg = magick_safe_path(path);
    let safe_path = arg.as_encoded_bytes();

    // With Relativization Shield, it should be a safe relative path
    assert!(
        safe_path.ends_with(b"poison_pill_grayscale_icc.jpg"),
        "Incorrect path: {arg:?}"
    );
    assert!(
        safe_path.starts_with(b"./"),
        "Path should be relative: {arg:?}"
    );
}

fn test_exiftool_argument_injection_defense() {
    // Poison Pill: Filename that looks like an exiftool argument
    let path = Path::new("crates/dev/tests/edge/images/poison_pill_exiftool_-execute.jpg");
    let arg = exiftool_path_arg(path);
    let safe_path = arg.as_encoded_bytes();

    // Should prepend ./ to prevent exiftool from executing the command
    assert!(
        safe_path.starts_with(b"./"),
        "ExifTool path failed to prepend ./ for injection safety: {arg:?}"
    );
    assert!(
        safe_path
            .windows(b"-execute".len())
            .any(|part| part == b"-execute"),
        "Lost injection payload: {arg:?}"
    );
}
