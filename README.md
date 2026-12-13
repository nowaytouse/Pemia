# Pemia

<img src="docs/assets/pemia-logo.png" alt="Pemia" width="128" height="128">

Pemia is a native macOS app for optimizing image, animation and video collections. Its desktop interface is available in English, 简体中文 and 日本語.

[简体中文](docs/README_ZH.md) · [Release notes](docs/CHANGELOG.md) · [Documentation](docs/README.md)

## Using the app

Open **Pemia.app**, click the source picker or drop files and folders, then choose a media operation. Multiple selections run in order. **IMG** handles stills. **VID** handles animation and video. Advanced IMG and Advanced VID expose additional processing for inputs that require it.

Regular VID accepts verified animated GIF and HEVC video in a QuickTime MOV container. Eligible originals can go directly to Apple Photos. A filename extension alone cannot qualify a file. Choose Advanced VID for other supported moving media. The delivery profile selects the destination and applicable conversion policy. The FluxDown real-time optimization profile is frozen. Its [worker](integrations/media-router/) still supports explicit export and restoration.

Choose **Meme mode (AVIF)** directly from the operation menu to make static images for sharing. It clears removable EXIF, XMP and IPTC metadata. Select the destination on the home screen. Photos, an adjacent output folder and in-place delivery share the same source removal control. It starts off and remembers your choice. Advanced conversions retain originals when the delivered file cannot be proven a safe replacement.

When several checkpoints match the source and operation, select a task by start time. Compare its settings, Photos library, receipts, deletion choice and output location before continuing. Missing historical values are marked as unrecorded. Choosing a task does not change your current preferences or grant permission to delete files.

When a regular IMG task or a VID Photos import has a saved checkpoint with recorded failures, **Start over and skip all previous failures** starts a new task. Files matching both the relative path and full content hash of a failure in the selected task count as ignored. They remain in place without import or deletion. Changed files are evaluated again. Continuing the new task rechecks the exclusions. Use **Start over** to reconsider every file, or retry only the failed files from the selected task.

For staged Photos delivery, Gate 1 checks readiness for import. Gate 2 independently verifies the delivery before cleanup. A quick check or a skipped final check leaves the source and recovery evidence in place. Resume with strict verification to complete the outstanding checks. Local IMG delivery runs its final verification against local files. Processing history reports import, verification and cleanup separately.

## Logs and settings

GUI diagnostics default to warnings. File logging defaults to debug. Both thresholds can be changed independently. Archive settings group Photos library binding, final verification and external tool policy. Resumed imports check the saved library before submission. Selecting a different library stops the import and preserves the checkpoint. Performance settings offer a responsiveness preference. Developer mode exposes processing timeouts and diagnostic controls. Pemia uses `~/.pemia` for runtime data and `~/.pemia/logs` for history. It does not import or resume tasks from older directories. Keep any recovery copies you may still need.

## Building on macOS

From the checkout, use the project’s Smart Build command. It builds the workers, assembles the native app, signs it, verifies the bundle and publishes it in the project directory.

```sh
cargo run --locked --release -p dev --bin smart_build -- --gui
```

The macOS build uses Homebrew codec libraries, including x264, vvenc, vvdec and libheif. Media operations also use external tools such as cjxl, djxl, ffmpeg and ExifTool. Install the required tools and libraries before opening the app. A local build requires a code-signing identity. See the [documentation map](docs/README.md) and [license](LICENSE).
