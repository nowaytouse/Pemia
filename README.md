# Pemia

<img src="docs/assets/pemia-logo.png" alt="Pemia" width="128" height="128">

Pemia is a native macOS app for optimizing image, animation and video collections. Its desktop interface is available in English, 简体中文 and 日本語.

[简体中文](docs/README_ZH.md) · [Release notes](docs/CHANGELOG.md) · [Documentation](docs/README.md)

## Using the app

Open **Pemia.app**, select a file or folder and choose a media operation. **IMG** handles stills. **VID** handles animation and video. Advanced IMG and Advanced VID expose additional processing for inputs that require it.

Regular VID accepts verified animated GIF and HEVC video in a QuickTime MOV container. Eligible originals can go directly to Apple Photos. A filename extension alone cannot qualify a file. Choose Advanced VID for other supported moving media. The delivery profile selects the destination and applicable conversion policy. FluxDown uses a separate [real-time worker](integrations/media-router/).

Choose **Meme mode (AVIF)** directly from the operation menu to make static images for sharing. It clears removable EXIF, XMP and IPTC metadata. The Photos checkbox selects the destination independently of the default delivery profile. After successful delivery verification, Pemia removes the corresponding local source.

For staged Photos delivery, Gate 1 checks readiness for import. Gate 2 independently verifies the delivery before cleanup. A quick check or a skipped final check leaves the source and recovery evidence in place. Resume with strict verification to complete the outstanding checks. Local IMG delivery runs its final verification against local files. Processing history reports import, verification and cleanup separately.

## Logs and settings

GUI diagnostics default to warnings. File logging defaults to debug. Both thresholds can be changed independently. Performance settings also expose low-memory mode and time limits for FFmpeg and FFprobe, and an idle timeout for reversible JPEG transcoding. New installations keep runtime data in `~/.pemia`. An existing installation can continue using its original state root so its saved jobs can resume.

## Building on macOS

From the checkout, use the project’s Smart Build command. It builds the workers, assembles the native app, signs it, verifies the bundle and publishes it in the project directory.

```sh
cargo run --locked --release -p dev --bin smart_build -- --gui
```

The macOS build uses Homebrew codec libraries, including x264, vvenc, vvdec and libheif. Media operations also use external tools such as cjxl, djxl, ffmpeg and ExifTool. Install the required tools and libraries before opening the app. A local build requires a code-signing identity. See the [documentation map](docs/README.md) and [license](LICENSE).
