<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/pemia-dark.png">
    <img src="docs/assets/pemia-light.png" alt="Pemia" width="560">
  </picture>
</h1>

Pemia is a native macOS app for optimizing photos, animations and videos. You can save a local copy or deliver eligible media to Apple Photos. The interface supports English, 简体中文 and 日本語.

[简体中文快速上手](docs/README_ZH.md) · [Releases](https://github.com/nowaytouse/Pemia/releases) · [Changelog](docs/CHANGELOG.md) · [Build on macOS](#build-on-macos)

![Pemia on macOS with no input selected, ready to choose a file or folder](assets/runtime.png)

## First run

1. Open **Pemia.app** and drop in a small folder. Keep sidecars with their originals and previous outputs outside the selection.
2. Choose **IMG** for stills or **VID** for moving media. Run these separately on mixed collections.
3. Choose **New sibling folder** and check the destination shown below it. Leave **Delete source after verification** off. In advanced mode, also leave **Allow lossy re-encoding** off for this comparison.

**Save beside source** writes a separate file in the source folder. **Import into Apple Photos** targets the selected library. Choosing a destination never requests deletion.

| Mode | What it handles |
| --- | --- |
| IMG | Reversible JPEG to JXL, lossless JXL from eligible stills and original PSD imports into Photos. |
| VID | Animated GIF and HEVC tagged `hvc1` in MOV or MP4. Apple Archive also supports selected lossless video. |
| Advanced IMG | Regular IMG plus additional still formats, optional retries and controlled repair. |
| Advanced VID | Regular VID plus additional video and animation routes. Eligible videos can use HEVC for Apple Archive or AV1 for Local Distribution. |

Keep signed originals, linked DNGs, and companion files together. Pemia checks
for adjacent `.c2pa` files and XMP provenance references before merging metadata.
On macOS 27 with an eligible build, it also checks files for Apple Reference
Image data. These checks cannot establish authenticity. Leave source deletion
off for material that needs a signed original. AV2 sources have no verified
delivery route, including in Apple compatibility mode. VID also keeps the
original when it detects multiple VVC layers or lacks a layer-aware probe.
A playable first layer can hide a second view.

Already processed a collection? In Advanced mode, **Skip files covered by regular processing** excludes files by content, even those never processed or previously failed. To retry regular failures, select those files separately and clear the exclusion. Start a new task when changing scope.

**Lossless repair** is optional and off by default. Regular IMG can verify a short JPEG orientation record, a PNG profile checksum with independent evidence, or the unused bytes in a BGRX bitmap. It still requires exact JPEG reconstruction or lossless pixel verification. Regular Apple VID and Advanced VID can repair eligible animated GIFs and MP4 audio samples. GIF recovery checks every displayed frame and its timing. AAC recovery checks decoded audio, video packets and timing. Repairs follow the selected destination and require strict verification before optional source deletion. Keep a backup if you need the damaged bytes.

Keep the same repair setting to resume. VID repair uses a separate delivery record. **Skip files covered by regular processing** disables lossless repair. Allowing lossy encoding is a separate choice and always keeps the source.

With special media enabled, Advanced VID can shrink APNG and animated WebP in their original formats when flattening would change timing, loops, color or transparency. It keeps lossy WebP frames intact and checks lossless frame data and any merged XMP before delivery. Frame delays are compared as exact fractions. For non-square video pixels, the container, display dimensions and every frame must agree. Preserving the display shape alone never authorizes source deletion.

On macOS, Advanced VID can copy certain HE-AAC tracks with audio starting before the first picture into HEVC MOV. For these tracks, supported AAC-LC end padding and variable timing with a single AAC-LC track, Pemia checks compressed packets, sample timing and decoded sound. It also checks the playback timeline in AVFoundation and reads audio sequentially at its native output rate. Both files must yield identical sample counts and PCM bytes. The source is kept if any check fails. These audio checks do not make a lossy video encode lossless.

For short, silent VP8 WebM clips, Pemia can recover missing color declarations from consistent decoded frames when the entire packet count, frame boundaries and movie duration agree. A partial probe cannot supply this evidence. When embedding a companion XMP in a MOV or MP4 without existing XMP, Pemia now reads back the original packet and checks its bytes.

History keeps repair size changes separate from compression savings. A repair can add bytes. With **Delete source after verification** enabled, Pemia rebuilds the GIF from the current source and checks the delivered bytes, metadata and companions before removing the source. Photos also requires a fresh match against the original in the selected library. Failed checks keep the source. A field merge alone never authorizes removal of an XMP sidecar.

When a GIF already has XMP, Pemia merges the visible fields and stores the two original packets in a GIF application extension when needed. Archive Health can compare the embedded sidecar with a separate reference. Older field-only merges cannot recover missing bytes. Other editors may discard the extension when resaving a GIF.

**Meme mode (AVIF)** creates stills for sharing and clears removable EXIF, XMP and IPTC metadata. Keep the originals for archiving.

## Check the result

For a diagnostic run, enable developer mode and choose **Advanced VID → New sibling folder**. Allow lossy re-encoding, leave preview and source deletion off and choose **Quick check**. **Clip check** compares up to 12 frames near the middle. A clean clip can miss defects elsewhere. **Whole video** tests up to three settings on a temporary copy with the same quality requirements. A full search can still find a candidate when these trials fail.

The report separates quality and size rejections from errors such as incomplete measurements. The app saves a private, anonymous record for each error so diagnostics survive temporary file cleanup. Quick check never publishes media, writes to Photos or authorizes source deletion.

For an independent check, enable **Developer window** in **Settings → General** with developer mode on. Choose **Window → Show Developer Window** to open it or retrieve a hidden report. Select a video or folder there, allow lossy re-encoding and choose **Quick check**. A foreground job waits for the current trial file, then gets priority. The diagnostic resumes on its next pending file. Hiding keeps it running. Disabling the feature stops it after the current file.

Press **⌘?** in the app for the selected mode. **Try Advanced** walks through a first run. **How the Searches Work** covers the settings, trial sizes and quality checks. **Verification and Delivery** describes the separate checks for local output and Photos.

- **Run settings** shows what the worker received. Lossy re-encoding is opt-in and can change pixels. Source deletion disables it.
- **Processing History → Compare Candidates** shows which trials were measured and why they were selected or rejected. Advanced search targets the best quality among tested candidates that save at least one byte of media. Separate metadata and container overhead can still increase disk size. The size allowance applies at delivery only.
- In eligible advanced lossy searches, evidence of color shifts, weakened edges or new banding can disqualify a candidate. Every candidate can be rejected. Exact JPEG reconstruction and lossless pixel checks still apply to their respective routes. Pixel equality alone cannot recover the source container.
- A measured rejection with the original retained counts as **skipped**. A decoding error, missing required evidence or failed retention counts as **failed**. Check the delivery and cleanup results separately from the candidate decision.
- With **Log and continue**, a new advanced batch can deliver the other files after a confirmed single-file failure. The failed item stays in the failure count. Local folder verification also checks that its source is unchanged and has no conflicting output. Inconsistent receipts, changed inputs and storage errors can still stop delivery.

For Photos, Gate 1 checks readiness before import. Gate 2 independently checks delivery before cleanup. A quick or deferred final check retains the source. Resume the same task with strict verification and the original Photos library. Clearing `~/.pemia` removes checkpoints and import receipts. Local history lives in `~/.pemia/logs`.

Use **Krokiet → Organize Files → Media recovery** to extract original JPEGs from reversible JXL files. The Photos recovery audit in Pemia only reports recoverability.

Choose **Pemia → Archive Health Check…** to inspect a folder or the local originals in a Photos library. You can select a separate reference folder for comparison. The check reads local files and available receipts without importing, repairing or deleting anything. It never requests iCloud downloads. A matching name alone cannot establish loss. The report separates confirmed missing data, differences, current errors, inaccessible items, limited evidence and successful checks. It hides names by default and lists up to 500 items, with problems first.

## Build on macOS

Install Rust, the macOS development tools and required media libraries including x264, vvenc, vvdec and libheif. Media operations use tools such as cjxl, djxl, [FFmpeg](docs/FFMPEG_SETUP.md) and ExifTool. The optional Photos helper can live at `~/.local/share/pemia/tools/bin/osxphotos`, outside the task data directory.

Run these commands from the project root. The [build recipe](SmartBuild.toml) requires [Smart Build](https://github.com/nowaytouse/smart-build) 0.12.1 or newer.

```sh
cargo install --locked --git https://github.com/nowaytouse/smart-build.git smart-build
smart-build
smart-build --check --installed "$PWD/Pemia.app"
```

Use `smart-build --stage` to inspect a signed candidate before installation. If the checkout already has a trusted legacy app, use `smart-build --adopt` for the first build and keep the receipt in `.smart-build/`. Changing the signer can affect Photos permissions. Set `CODESIGN_IDENTITY=-` only for an ad hoc test build.

## For contributors

The [synthetic regression suite](crates/dev/tests/synthetic/) recreates damaged media, timing, quality and sidecar cases on demand. It runs separately from Smart Build.

- [CI and releases](docs/dev/CI.md) · [Runtime configuration](docs/dev/config/RUNTIME_CONFIG.md) · [Training commands](docs/PYTHON_RUST_MIGRATION.md)
- [Verification contracts](docs/hardening/) · [Media Router integration](integrations/media-router/) · [Standalone static2jxl snapshot](integrations/static2jxl/)
- [License](LICENSE) · [Distribution and third-party notices](docs/LICENSING.md)
