# FFmpeg setup on macOS

Pemia uses FFmpeg and FFprobe for media inspection, encoding and quality checks. Check the executables selected in **Settings → Archive**. If you pinned a tool, substitute that absolute path in the commands below. A package name alone cannot tell you which filters are available.

## Check an existing installation

```sh
command -v ffmpeg ffprobe
ffmpeg -version
ffprobe -version
ffprobe -hide_banner -h decoder=vvc
ffmpeg -hide_banner -encoders | grep -E 'libx265|libsvtav1'
ffmpeg -hide_banner -filters | grep -E 'libvmaf|psnr|ssim'
```

For VVC, look for both `target_ols` and `output_layer` in the selected FFprobe decoder's help.
Pemia keeps the original if it cannot check the layer selection. This applies to
video encoding, single-frame IMG admission and final delivery checks. A frame tagged
`vvc_layer_id=0` also stops conversion. FFmpeg can select a single output
from a multilayer stream, so even a correct frame count and timestamps can cover only one view.

Advanced VID uses `libx265` for HEVC and `libsvtav1` for AV1 on the corresponding software routes. Extended quality scoring also needs the `libvmaf` filter with CAMBI support. Test that combination on a generated frame without opening a personal file.

```sh
ffmpeg -nostdin -hide_banner -v error -f lavfi -i 'testsrc2=s=320x240:r=1:d=1' \
  -filter_complex '[0:v]split[ref][dist];[dist][ref]libvmaf=feature=name=cambi:log_fmt=json:log_path=/dev/stdout' \
  -f null -
```

Check for numeric `cambi` and `vmaf` results in the JSON. A missing metric prevents verification on routes that require it. The app guide under **⌘? → How the Searches Work** explains the effect on delivery.

## Install or change providers

If FFmpeg is absent, the project installer uses `brew install ffmpeg`. Check the features above before changing an existing installation. Additional codecs and filters may be available from the optional third-party Homebrew tap.

```sh
brew tap homebrew-ffmpeg/ffmpeg
brew options homebrew-ffmpeg/ffmpeg/ffmpeg
```

Review the formula and options before installation. If Homebrew asks for trust, limit it to the formula you reviewed. Select the features you need and add their flags to `brew install homebrew-ffmpeg/ffmpeg/ffmpeg`. For a broad build, the following command lists candidate flags for review.

```sh
brew options homebrew-ffmpeg/ffmpeg/ffmpeg --compact \
  | tr ' ' '\n' \
  | grep -vE '^(--with-alt-name|--with-decklink|--with-openapv|--HEAD)$'
```

- Alternate names change how Pemia finds the tools. DeckLink requires a separate SDK.
- Earlier FFmpeg 9.0.2 builds failed against OpenAPV 1.1.1.0 in `liboapvenc.c`. Include OpenAPV only after checking the chosen versions together.
- Choose `--HEAD` independently if you intend to use a development build. Adding optional filters does not require a channel change.

## After dependency updates

Run `brew linkage --test` with your installed formula name if FFmpeg no longer launches. Check the report for missing libraries. Rebuild the same provider with the previously selected options when necessary, then repeat the checks above.

Other packages such as mpv can depend on the core FFmpeg formula. Inspect `brew deps mpv` before changing providers. Avoid forced links, deleting dependencies or creating substitute library symlinks. Check both tools after any change.

[Build Pemia](../README.md#build-on-macos) · [Distribution notices](LICENSING.md)
