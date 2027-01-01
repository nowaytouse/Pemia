# Synthetic media regression suite

Run from the repository root on macOS with a built Pemia.app. All media is generated in temporary directories. These tests take no library or media paths. They are outside the app build inputs.

```sh
# Quick integration checks using the installed app
python3 -B -m unittest discover -s crates/dev/tests/synthetic -p '*.py' -v

# Include the Rust recovery, custody, timing and quality checks
PEMIA_SYNTHETIC_RUST=1 python3 -B -m unittest discover -s crates/dev/tests/synthetic -p '*.py' -v
```

To check a signed candidate, set `PEMIA_TEST_RESOURCES` to its `Contents/Resources` directory. For a focused run use `python3 -B crates/dev/tests/synthetic/rehearsal.py -v` or replace the file name with `images.py` or `video.py`. The Python runner uses the standard library. Provide the project media tools on PATH, including FFmpeg with x264, x265, SVT-AV1, libvpx, libvmaf and AudioToolbox, FFprobe, ImageMagick, ExifTool, the JPEG XL tools and WebP tools. The image corpus requires avifenc, avifdec, heif-enc, heif-convert, ultrahdr_app and an ImageMagick build with OpenJPEG. Missing codecs or substitutes in the wrong format fail the selected checks. The Rust HDR metadata test also requires avifgainmaputil. Review skips for platform-specific and optional product checks separately.

The regular video repair test runs the launcher's database health check. It needs PostgreSQL server tools (`initdb`, `postgres`, `pg_isready` and `psql`) on PATH and the matching pgvector extension. It starts an empty cluster in a private temporary directory with a Unix socket and TCP disabled. It stops the server after the test. No running database or account configuration is needed.

| Priority | Boundary | Expected evidence |
| --- | --- | --- |
| P0 | Restorable JPEG, PNG precision, HDR and alpha | Exact JPEG reconstruction, decoded sample controls and separate metadata verdicts. Unknown HDR equivalence cannot establish preservation. |
| P0 | GIF, WebP and APNG | Match display frames, rational delays and loop controls. A separate APNG default image requires exact same-container repacking or original retention, even when it matches the first displayed frame. Refuse ambiguous repairs, signatures or unexpected trailing data. |
| P0 | Photos, recovery and deletion | Simulated library, unique receipts, rechecked bytes, interruption, stale or shared XMP, AAE, quarantine and changes before deletion. Never connect to a real Photos library. |
| P0 | Audio and timing | Flash and pulse alignment, AAC padding, HE-AAC playback, track offsets, one-frame shift, variable frame duration and a sparse long clock. Native HE-AAC self-match counts are diagnostics. Any inconsistency prevents an equivalence claim. |
| P0 | Advanced VID Quick check | Compare up to three actual encoder CRFs with the anonymous receipt, including the AV1 quarter-step grid. Count a simultaneous size and quality rejection once. Preserve both earlier rejections if a third encode fails. Catch late color changes and decoder errors before encoding. A proven offset should skip a long movie's full recount. Reject import and deletion, preserve sources and continue after errors. A zero exit without an output must fail. |
| P0 | Advanced VID clip check | Test HEVC and AV1 on at most 12 frames, reject empty or failed encodes, check strict limits and privacy, and keep sample results separate from whole-video candidates. |
| P1 | Format, metadata and presentation | Probe disguised and malformed inputs, ambiguous sidecars, VP8 declarations, non-square pixels, rotation, multi-view and VR. |
| P1 | Visual gates | Pair clean and damaged controls for short-lived detail, chroma shifts and banding. A retry discarded before CAMBI can never qualify. Full search still tests finalists independently. |

The generators exercise specific failure conditions. Neither an accepted diagnostic candidate nor a synthetic pass certifies a whole collection. Keep new cases small, add a clean control and assert the observable outcome. Never check in source media, private metadata, application logs or decoder dumps.
