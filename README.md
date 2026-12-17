# Pemia

<img src="docs/assets/pemia-logo.png" alt="Pemia" width="128" height="128">

Pemia is a native macOS app for optimizing image, animation and video collections. Its desktop interface is available in English, 简体中文 and 日本語.

[简体中文](docs/README_ZH.md) · [Release notes](docs/CHANGELOG.md) · [Documentation](docs/README.md)

## Using the app

Open **Pemia.app**, click the source picker or drop files and folders, then choose a media operation. Multiple selections run in order. **IMG** handles stills. **VID** handles animation and video. Press **⌘?** to open the guide for the selected mode. Switching between regular and advanced processing keeps the media type and destination when available. When Photos is unavailable in regular processing, the destination returns to **Output folder**.

| Mode | When to use it |
| --- | --- |
| IMG | Start here for stills, reversible JPEG packaging and lossless JXL. Choose Photos for eligible original imports such as static PSD. |
| Advanced IMG | Use the regular still-image routes first, including small PNGs and eligible PSD originals for Photos. Archive settings also offer retries and controlled repair. |
| VID | Start here for animated GIF and hvc1 originals. Apple Archive also supports selected lossless video. |
| Advanced VID | Use regular GIF, hvc1 and Apple lossless MOV delivery first. Additional video routes can use HEVC for Apple Archive and AV1 for Local Distribution. Lossless MKV is local only. |

**Allow lossy re-encoding** is off by default in advanced processing. Selecting it permits eligible additional routes to change pixels. It resets on media or mode changes. Selecting source deletion turns it off. JPEG reconstruction and mandatory lossless checks still apply.

Press **⌘? → How the Searches Work** for controls, quality checks and examples. **Run settings** reports the limits received by the worker. An encoder launch may be a rejected trial. Check delivery records for the result. **Extended search** changes video checks and presets. Turning it off still compares candidates.

Select an advanced run in **Processing History → Compare Candidates**. Enter a queue number or step between files with trials. Compare sizes on the same basis and within the same stage. A larger stream can spend extra bytes on more keyframes without improving fidelity. The selected row shows the search decision. Check the task summary separately for delivery and cleanup.

The table reuses existing measurements. A sizing probe may have no score. A JPEG reconstruction check compares bytes, and a lossless pixel check compares decoded data. Neither needs an invented similarity score. For eligible lossy movies, the extended final check uses luma VMAF, chroma PSNR and CAMBI to catch different defects. The table shows measured scores with the limits applied at that step. Passing these checks cannot guarantee perceptual equivalence.

In Advanced VID, Settings → Video can tighten lossy delivery checks. Extended search requires both mean VMAF and harmonic VMAF to reach 86 by default. The latter gives more weight to low-scoring frames. Chroma PSNR starts at 30 dB per channel. The CAMBI limit is the lower of the configured cap (default 6) and the source score plus 1. Mean positive change across matched frames must stay at or below 1. Identical scores above 6 require independent proof of identical decoded samples and timing. A lower user cap always applies. A sudden drop to zero or a large drop in CAMBI triggers a native luma contour check. With extended search off, the similarity floor starts at 0.95 and may rise with the trial baseline. Lossy animation conversions use all-channel SSIM with the same minimum.

When available, one additional full-length trial with the same preset is verified without re-encoding. This costs scratch space and verification time. When both pass the base checks, extended search compares the lower VMAF score of each trial and requires both to stay within 2 points of the better result. The U and V channels each allow up to 1.5 dB below the better score for that channel. These limits apply to this clip only and respect any stricter settings. If neither qualifies, the source stays. If both qualify, a measured improvement wins only without regressions elsewhere. Equal scores favor the smaller payload. Mixed scores keep the preferred parameters.

For eligible 8-bit lossy JXL results, history shows changed pixels, the largest channel difference, and mean and lowest local luma SSIM from already decoded pixels. Equal luma can hide changes in color. Each visible color channel may differ by at most 1 level out of 255. Alpha and colors under full transparency must match exactly. Supported single-raster 8-bit JPEG-compressed TIFFs use the same decoder for independent source reads before encoding and during verification. D=0 still requires exact samples.

Select a trial to see RGB bias, the 95th percentile of per-pixel peak errors, the most affected 16×16 tile, edge attenuation, gradient steps and multiscale luma SSIM where available. Mean ΔE76 estimates color differences on up to 4,096 samples assuming sRGB and D65. It does not apply embedded profiles. These diagnostics cannot override exact or bounded pixel checks.

Extended video search also inspects every frame at reduced resolution during final scoring. An extreme error peak outside the sample triggers full-frame VMAF and chroma PSNR scoring at the original measurement resolution. The lower result for each metric applies. Small local defects can escape the reduced view. A measured size or quality rejection with confirmed retention is a skip. A missing required measurement, decoding error or failed retention is an error.

New runs store one compact record per searched file in local history, up to 512 rows and 256 KiB. The panel reports omitted trials. No extra media pass is run for the table. The records contain no media paths, command lines or thumbnails, and are removed with their run. Older histories cannot reconstruct missing trials.

For eligible previously lossy stills, JXL distance search starts at D=0. If that already saves media bytes, the search stops. Below 1 MiB of image data only D=0.001 may be added. Padding cannot unlock the wider search or AVIF fallback. Setting the distance limit to zero keeps this route lossless.

**Advanced size and quality search.** Pemia looks for the highest quality among tested candidates that save at least one byte of media. IMG compares encoded image data. VID compares video and audio packets, excluding attached covers and thumbnails. Container overhead and separate metadata do not count. A file can therefore grow on disk while its media shrinks. An optional size allowance applies only at delivery. Pemia checks metadata and integrity separately.

The encoder can produce a smaller stream at a higher quality setting. Pemia checks nearby values after narrowing the range. Advanced IMG refines the local JPEG XL distance down to adjacent floating-point values and checks neighboring integer AVIF settings. Advanced VID uses 0.01 CRF steps for x265 and 0.25 steps for SVT-AV1. The search is bounded and can miss a better result outside the tested range.

**Small videos.** If the native frame is too small for CAMBI, Advanced VID can still search lossy HEVC or AV1 for eligible 8-bit or 10-bit SDR 4:2:0 clips. Both dimensions must be even and at least 32 but below 216 pixels. Keep the original, enable **Allow lossy re-encoding** and leave **Extended search** on.

For measurement only, Pemia mirrors each frame without scaling and runs CAMBI on both source and candidate. It also checks the original dimensions for new continuous brightness steps. If banding alone rules out a smaller movie, Pemia tries nearby settings and checks each new fitting candidate against the same thresholds. Missing evidence blocks lossy delivery. These checks cannot prove equal viewer ratings. Other eligible small clips can still use sample-exact encoding with the original retained.

Advanced Photos delivery includes verified originals and conversions. When resuming, Pemia checks the saved scope, processing settings, source, companions and output before reuse. A checkpoint without matching evidence cannot authorize cleanup.

With **Import to Photos**, regular IMG delivers static PSD documents without flattening their layers. It never converts them to JXL. A matched XMP can be added to a private copy without changing the layer or composite bytes. A byte-identical embedded XMP packet needs no rewrite. Conflicting XMP, animation timelines and unsupported layouts keep the originals. Single-raster BMP, binary PBM/PGM/PPM and simple 8- or 16-bit lossless TIFF can use the same JXL distance 0 search as PNG (E1 through E10). Supported bitmaps include full 8-bit palettes, opaque 32-bit RGB and standard sRGB V5 layouts with explicit channel masks. Indexed colors, color intent and alpha must be unambiguous. A pixel match does not reconstruct the original container bytes.

Regular IMG can encode a GIF as lossless JXL if the entire stream decodes to one unchanging canvas and no container features require the original. A GIF with visible frame changes belongs in VID. When importing an hvc1 MOV or MP4 with a matching XMP sidecar into Photos, VID appends the packet to a working copy and verifies the entire movie and packet. Existing XMP, ambiguous companions or unsupported movie structures block this merge and leave both files intact.

In Settings > Archive, **Merge XMP sidecars** defaults to on for IMG archiving and VID Photos imports, including the shared advanced routes. Turning it off leaves both members of each pair untouched. Regular local VID retains the sidecar separately even when it also embeds XMP in a new lossless MOV. Matching uses a unique adjacent stem or full filename, case-insensitive and Unicode-normalized. Use a compound name such as photo.jpg.xmp to distinguish photo.jpg from photo.nef. Unmatched sidecars are never treated as proof of a completed merge.

With **Apple Archive**, both VID modes can also compress confirmed FFV1, FFVHuff, Ut Video and raw video in MKV, AVI, MOV or MP4. This requires a single ordinary 8- or 10-bit 4:2:0 video track with at most one compatible audio track. Pemia tries the eight x265 lossless presets from ultrafast through slower with temporal filtering explicitly off. Each VID mode offers veryslow as an optional ninth pass. It runs a full extra encode and can produce a larger file. Placebo stays excluded. A new hvc1 MOV must be smaller and match decoded samples, timing, audio and required metadata. HDR, auxiliary tracks and uncertain sources stay in their original formats.

In two local x265 4.4 trials on 24 frames of 1080p FFV1 testsrc2, the extra veryslow pass averaged 13.84 seconds at 8 bits and saved 192 bytes over slower. At 10 bits it averaged 19.32 seconds and added 30,365 bytes. Results depend on content and hardware.

**Try Advanced on a folder you already processed.** Press ⌘? and select **Try Advanced** in the sidebar. Start with a source subfolder, keeping companion files together and old outputs out of the selection. Run Advanced IMG and VID separately. Choose **Output folder**, turn off **Delete source after verification** and **Allow lossy re-encoding**, then select **Skip files covered by regular processing**. To try lossy HEVC or AV1 later, keep the originals and opt in separately. The picture may change.

Start a new task when switching to Advanced or changing scope. Resume only the same interrupted task. Even under Local Distribution, Pemia checks content and counts regular IMG and Apple Archive VID matches as ignored, including unprocessed files, previous failures and originals eligible only for Photos. To retry regular failures, select those files separately, clear the exclusion and start a new task.

If a GIF has an invalid frame stream or unrecognized data after its trailer, neither Advanced mode can safely tell whether it moves. By default, the scan counts that file as failed, keeps all its bytes and continues with the other files. Processing History shows the reason. Fail-fast still stops the scan.

Open **Run settings** to check scope, permitted tools and repair permissions. Advanced IMG reports retry and repair attempts, which can include several actions on one file. Check Processing History for skipped files and failed or incomplete checks. Keep originals and outputs until you confirm delivery.

Regular VID accepts verified animated GIF and MOV or MP4 with HEVC tagged `hvc1` on every non-cover video track. In Archive settings, **Prefer MOV** is on by default for both VID modes in Apple Archive. Existing MOVs keep their container. Eligible MP4s are remuxed without re-encoding for local delivery or Photos. Pemia compares compressed packets, timing, track properties and metadata before accepting a MOV. If it cannot verify the change, it keeps the MP4 container and reports why. Turn this off to retain MP4. No option changes an `hev1` label to `hvc1`. A filename extension alone cannot qualify a file. Choose Advanced VID for other supported moving media. With **Local Distribution**, regular VID keeps the original GIF, MOV or MP4 container and skips the lossless video encoder. The FluxDown real-time optimization profile is frozen. Its [worker](integrations/media-router/) still supports explicit export and Ugoira restoration.

Use **Krokiet > Organize Files > Media recovery** to reconstruct original JPEGs from reversible JXL files. Pemia can still check recoverability in Photos. That audit creates reports and album references without exporting JPEGs.

**Special media.** Archive settings enable **Process special media** by default for IMG (JXL) and Apple VID in both modes. Turn it off to retain the original formats for these HDR inputs. The choice is saved with the task.

- IMG can archive a verified two-image Ultra HDR JPEG as a reversible JXL with a native gain map. It verifies both the original JPEG bytes and the gain map. Eligible 16-bit Rec.2100 PNGs with one full-range PQ or HLG declaration use lossless JXL with exact sample and color checks. A viewer without the corresponding HDR support may display SDR.
- With **Prefer MOV** on, VID can rewrap eligible 10-bit PQ or HLG hvc1 MP4 without re-encoding. It checks packets, the full timeline, color and metadata. More complex presentations such as Dolby Vision, HDR10+, spatial media or conflicting declarations retain the original container in regular mode. Advanced VID independently verifies required dynamic metadata when transcoding.
- Processing diagnostics use English regardless of the interface language. Original filenames, metadata and third-party messages can use other languages.

**Precision and spatial media.** Depth is per channel. A 64-bit RGBA pixel has four 16-bit samples. Eligible 16-bit SDR PNGs use lossless JXL with decoded sample and alpha checks. Floating-point TIFF/JXL and EXR stay native. The video encoder targets at most 10-bit 4:2:0, so higher precision, floating-point or unsupported high-depth layouts stay native. Recognized panoramic projections, stereo pairs and multiview streams are kept intact. A wide frame alone does not establish a VR projection.

**Compound assets and tracks.** Local IMG runs never send original-format candidates to Photos, including when source removal is enabled. IMG protects recognized embedded motion, companion XMP declarations, independent HEIF images and special JPEG color channels. Advanced VID retains originals with unsupported chroma sampling, field order, non-square pixels, subtitles, chapters, attachments, timed metadata or specialized audio. The first 300 packets provide an early screen. Before a video replacement is published or used to authorize cleanup, Pemia decodes the source and result to the end, compares presentation times frame by frame and checks for changes to frame geometry, color, scan type and audio timing. Complex edits, fragmented movies and unsupported offsets keep the original. The finished video must retain explicit color primaries, transfer, matrix and range declarations even for 8-bit SDR. A timing match does not establish pixel equality for a lossy encode. Eligible multi-track AAC and timecode remuxes require matching track metadata and content hashes before publication and source removal.

Choose **Meme mode (AVIF)** directly from the operation menu to make static images for sharing. It clears removable EXIF, XMP and IPTC metadata. Select the destination on the home screen. Photos, an adjacent output folder and in-place delivery share the same source removal control. It starts off and remembers your choice. Advanced conversions retain originals when the delivered file cannot be proven a safe replacement.

When several checkpoints match the source and operation, select a task by start time. Compare its settings, Photos library, receipts, deletion choice and output location before continuing. Missing historical values are marked as unrecorded. Choosing a task does not change your current preferences or grant permission to delete files.

When a regular IMG task or a VID Photos import has a saved checkpoint with recorded failures, **Start over and skip all previous failures** starts a new task. Files matching both the relative path and full content hash of a failure in the selected task count as ignored. They remain in place without import or deletion. Changed files are evaluated again. Continuing the new task rechecks the exclusions. Use **Start over** to reconsider every file, or retry only the failed files from the selected task.

For staged Photos delivery, Gate 1 checks readiness for import. Gate 2 independently verifies the delivery before cleanup. A quick check or a skipped final check leaves the source and recovery evidence in place. Resume with strict verification to complete the outstanding checks. Local IMG delivery runs its final verification against local files. Processing history reports import, verification and cleanup separately.

## Logs and settings

GUI diagnostics default to warnings. File logging defaults to debug. Both thresholds can be changed independently. Archive settings group Photos library binding, final verification and external tool policy. Resumed imports check the saved library before submission. Selecting a different library stops the import and preserves the checkpoint. Performance settings offer a responsiveness preference. Developer mode exposes processing timeouts and diagnostic controls. Pemia uses `~/.pemia` for runtime data and `~/.pemia/logs` for history. It does not import or resume tasks from older directories. Keep any recovery copies you may still need.

On macOS, install the optional Photos helper at `~/.local/share/pemia/tools/bin/osxphotos` to keep it independent of task data. Explicit tool paths take priority. Pemia then checks this location, the previous installation under `~/.pemia/tools/bin`, and finally the system search paths. Clearing task data removes checkpoints and import receipts.

## Building on macOS

The [recipe](SmartBuild.toml) requires stable [Smart Build](https://github.com/nowaytouse/smart-build) 0.10.0 or newer. Run the first line to install or update the CLI with the latest compatible dependencies. Build from the project root with the command on PATH. Release jobs separately install the tested revision in `.github/smart-build-revision`.

```sh
cargo install --git https://github.com/nowaytouse/smart-build.git smart-build
smart-build
smart-build --check --installed "$PWD/Pemia.app"
```

The app and Photos helper record the Git revision in `PemiaBuildRevision` at packaging time. A documentation commit alone no longer invalidates all Rust workers. An IMG or VID `--version` query identifies the executable on disk with `0.13.0+blake3.<digest>`. Signing can change that digest, so compare against the corresponding raw or bundled file.

The macOS build uses Homebrew codec libraries, including x264, vvenc, vvdec and libheif. Media operations also use external tools such as cjxl, djxl, ffmpeg and ExifTool. Install the required tools and libraries before opening the app. Local builds default to the configured certificate. Set `CODESIGN_IDENTITY` for a different certificate, or explicitly use `CODESIGN_IDENTITY=-` for an ad hoc test build. Changing the signer may affect Photos permissions.

Use `smart-build --stage` to inspect a signed candidate without installing it. `smart-build --stage --from-installed` can rebuild the candidate from the verified installed app after clearing `target` if the revision and all declared inputs still match.

Run `smart-build --plan` to see which inputs affect each product. After clearing Cargo outputs, `smart-build --stage --from-installed=rust` can reuse verified independent components even when an edited module has several known consumers. Repackaging requires both host and Photos helper self-tests. `smart-build --status` shows their timings. Some checks overlap.

Use `smart-build --versions` to compare installations and `smart-build --cache` to inspect local build state. If installation was deferred after self-test, rerun the same build within an hour to retry with the verified candidate.

If this checkout already contains your trusted legacy Pemia.app, use `smart-build --adopt` once in place of the first build. It checks the identity and signature, keeps the previous app under `.smart-build/` and prints its path. Keep that directory for the build receipt. See the [documentation map](docs/README.md), [training commands](docs/PYTHON_RUST_MIGRATION.md) and [license](LICENSE).
