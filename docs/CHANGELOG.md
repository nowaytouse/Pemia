# Changelog

## Unreleased

- HEVC search disables temporal prefiltering by default on slow x265 presets to prevent intermittent near-black frames observed with x265 4.4. Extended search can retry an otherwise rejected SDR gradient at the same CRF with finer adaptive quantization.
- Advanced VID clip checks report how many of up to 12 sampled frames lost local contrast, gained luma steps or showed both. Whole-video diagnostics can try a third setting when a flat first encode distorts the size estimate.
- Eligible VID finalists now measure both CAMBI traces during the paired decode. IMG and VID skip redundant gradient calculations without changing acceptance limits.

- On macOS, conversions from read-only sources now finish writing metadata on a private candidate before restoring source permissions and checking the result. Quick check follows the same order.
- JXL metadata checks distinguish native fields from those ExifTool can read only by reconstructing the original JPEG. The audit uses a temporary copy without the reconstruction box and verifies recovery against the unmodified candidate.
- Advanced VID now finishes refining the measured size boundary even after a long search for a smaller candidate. Quick check can try up to three settings when earlier trials reduce the payload but fail quality. It reports additional passes separately, works on temporary copies and never authorizes source cleanup.
- Advanced VID checks timestamps, color declarations and frame layout before encoding. When the opening video sample is incomplete, it also checks the full timeline for changes, conflicting track ends and audio drift. Quick check distinguishes edits that hide intact frames from incomplete decodes and reports tool failures separately.
- Queries for dimensions, codec or duration avoid full frame recounts. Frame counting preserves the input clock so closely spaced frames do not trigger a false timing warning. IMG and VID check gradients and fine detail in rows while keeping the same pixels, thresholds and full delivery checks.
- An optional developer window can run Quick check visibly or in the background. It yields between files to keep foreground processing exclusive.
- Full searches can stop measuring an extra retry after a decisive local visual rejection. Finalists still require complete evidence. Preflight now counts decoded frames when the header omits the count. VP8 reports distinguish odd dimensions, inconsistent color and a missing final frame duration.

- IMG and VID archive cleanup now checks the full XMP packet. A verified Photos original can replace a unique source sidecar. A private staging file, a field-only merge or a shared sidecar cannot authorize removal.
- Advanced VID can repair a duplicated two-byte AAC configuration sample in an eligible MP4. Like recovered GIFs, repaired MP4s follow the home screen destination and deletion choice. Beside source writes a separate `.repaired.mp4`. Deletion requires fresh proof of decoded audio, timing, video packets and the delivered copy. Photos also requires a byte match with the library original. If a sidecar exists, Photos requires XMP merging. Local delivery checks a separate XMP copy. Repairs do not count as compression savings.
- Advanced IMG can import one matching HEIC and MOV together as a Live Photo from a folder through the native Photos importer. It checks album membership and reads back both resources from the same asset. Both originals and any shared XMP stay on disk. Resume checks the saved transaction before another submission.
- PNG archiving recognizes a repeated block after the end marker only when the bytes match the final compressed pixel stream. The archive must preserve those bytes. Vendor editing data and unresolved references still block conversion.

- Regular VID recognizes validated Samsung GIF trailers and nested checksum records. Advanced VID can correct an unambiguous final comment length while preserving all frame data and timing.
- Advanced IMG can repair a PNG profile checksum calculated over the payload alone. This requires repair permission, intact profile data, and a verified lossless JPEG XL round trip.
- Identify broken AVIF grids and misplaced AAC configuration packets. On fresh in-place, exclusive lossless runs, keep matched Live Photo pairs with shared XMP together and report them as protected.

- Advanced VID can recover a missing GIF end code after a full zero pad byte when every pixel is accounted for. It compares the rendered frames and timing before delivery. Advanced IMG excludes damaged GIFs with proven motion.
- In-place repair writes a separate sibling copy. Source removal follows the home screen selection after fresh verification. Photos cleanup requires an independent original inside the bound library. Resumed runs distinguish cumulative verification from this run’s removals.
- Routine skip summaries are informational. The audit retains the reason for each skip, and separate warnings and failures keep their severity.
- Distinguish movie container, AAC packet and HEVC decoding errors. Review ambiguous XMP candidates in Finder from the inspector.

- Advanced batches show attempted tasks, elapsed time and an estimate for the worker stage. An exclusive, lossless-only video run warns before starting.
- Compare every video frame at scoring resolution. Source texture can tighten color, detail and contour limits. History shows the measured limits, including local chroma drift. Keep unsupported ICC presentations and preserve silent audio tracks.
- Preserve transparent GIF palette colors on supported single-frame JXL paths. Keep protected GIF containers and continue to verify APNG metadata after benign chunk-order warnings.
- Suppress PostgreSQL driver debug parameters for every log level. Previously saved logs can still contain sensitive data.

- Advanced IMG and VID can reject eligible lossy candidates with color shifts, weakened edges or new banding. Compare Candidates shows measured rejections separately from processing errors. A skipped image in a separate output folder keeps a copy of the original.
- Show worker-confirmed run settings, scope counts and actual repair attempts. The built-in guide explains how to use Advanced processing on a previously processed folder.
- Confirm source deletion and output replacement before an Advanced batch. Hidden developer controls cannot authorize replacement. Resuming a Photos import checks pending files against the current selection.
- Read packet sizes and stream roles together. Advanced VID shares decoded frames for VMAF and chroma PSNR. Retries with a new native luma step can be rejected before measuring packet size. Surviving candidates still need full verification.
- Avoid new QuickTime text aliases during MOV and MP4 delivery. Preserve the original tag groups, including distinct comments. Reuse byte-identical compressed JPEG XL XMP when merging a sidecar.
- Refine quality boundaries on the encoder's parameter grid and check nearby points for size reversals. Advanced VID checks the active SVT-AV1 CRF and retries smaller movie candidates rejected solely for measured banding.

- Advanced IMG and VID target at least one byte of media savings during quality search. Image data or audio and video packets determine the size comparison. Separate metadata, attached covers and container overhead no longer affect it. Size tolerance affects delivery only, leaving CRF, JXL distance and AVIF quality search targets unchanged. Rejected outputs do not seed the next video search.
- Eligible small SDR clips can use lossy HEVC or AV1 with Extended search, explicit consent and retained originals. Advanced VID measures CAMBI on mirrored frames without scaling and checks for new contours at native resolution. Missing evidence blocks lossy delivery. The sample-exact route remains available for other eligible small clips.
- Loop prediction is disabled. Short silent movies stay on the video route. Animated GIFs and other confirmed animations keep their existing routes.
- Advanced IMG avoids repeating JXL checks at higher distances once a verified candidate fits. Screening, effort selection and refinement are unchanged.
- VID measures U and V chroma PSNR together, decoding the source and candidate once per comparison.
- Short MOV and MP4 tracks with a confirmed frame count can pass exact millisecond edit rounding. Each decoded frame still has to match its counterpart.

- Help opens the guide for the selected IMG or VID mode with ⌘?. The guide explains quality, exclusions and which outputs reach Photos.
- The visible destination controls delivery across mode switches. Switching back to regular processing retains the media type. Advanced Photos tasks exclude folder watching.
- Advanced IMG uses the regular lossless JXL path without a minimum PNG size and can stage verified originals such as PSD for Photos.
- Advanced VID shares animated GIF, hvc1 remux and lossless MOV delivery. It uses the actual target codec in output names and recognizes supported AVI by content.
- Lossy re-encoding requires explicit consent and retained originals. The option to skip regular coverage remains independent.
- Re-encoded videos must meet the media size limit when rechecked after metadata is written.
- Advanced resume checks saved settings and revalidates individual outputs. Verified reuse can complete pending cleanup without another encode. Conflicting XMP blocks cleanup before Photos import.

- Smart Build 0.10 reports per-component build decisions and self-test timings. Packaging now runs the Photos helper’s synthetic tests alongside the required host checks. Local builds use the current CLI on PATH. Release automation installs a separately verified revision.
- The native self-test runs six read-only configuration checks alongside history tests and waits for cancelled readers to finish before checking the UI. It prints timings for each group. Live diagnostics and history scans reuse the classification of repeated log text while still counting and validating each record.

- Packaging stamps the app and Photos helper with the Git revision. Documentation commits no longer trigger a full Rust rebuild. IMG and VID report their own binary fingerprints on explicit version queries.
- Regular IMG checks the saved Photos library even when a failed-only retry names a specific task. History distinguishes conflicting PSD sidecars from unreadable XMP and explains how to retry.
- Regular VID uses one admission check for local and Photos delivery. Local Distribution keeps animated GIF and hvc1 originals in their original containers. Only Apple Archive runs the lossless MOV search.

- Regular IMG imports eligible layered PSD originals into Photos. Supported BMP, binary Netpbm and single-image TIFF now use the PNG lossless JXL search and verification path.
- Regular VID disables x265 temporal filtering to keep the original samples at slow and slower. The optional veryslow pass defaults off. The preset choice is part of the resume contract.
- Advanced IMG and VID can exclude inputs covered by regular processing. Preview, scheduling, verification and resume use the same scope. Sources with inconclusive inspection are retained.
- Regular IMG accepts additional sRGB V5, fully opaque 32-bit RGB and full-palette bitmaps. PSD import recognizes byte-identical embedded and companion XMP without rewriting layers.
- Regular VID searches eight lossless x265 presets by default for eligible lossless video. The smaller MOV must preserve decoded samples, timing, audio and metadata. Adjacent output restores folder metadata before source cleanup.
- GIF motion checks follow actual palette use and displayed frames. WebP frame geometry, AVIF quantization and HEIC primary codec checks now reject contradictory evidence.
- XMP pairing recognizes canonically equivalent Unicode names. Ambiguous original imports stop before submission. The fallback writer no longer borrows a neighboring XMP filename.

- IMG and VID report files retained before import separately from blocked cleanup, including batches with both scan and metadata failures. History explains incomplete JPEG structures, missing EXIF evidence and unverified PNG color information.
- On macOS, IMG accepts a different ICC creator identifier when matching an otherwise equivalent system color profile. The original profile must still survive both readbacks byte for byte.

- VID checks audio during full hvc1 playback verification. History distinguishes audio errors, video errors, incomplete GIFs and unrecognized GIF blocks. IMG distinguishes extra PNG end markers from possible references to other bytes in the file.
- Photos history shows verified original imports alongside retained failures even when no files were encoded. Rejected originals with verified retention no longer imply a failed output cleanup.

- VID recognizes an exact GIF checksum suffix and verifies it again after XMP merging. Resume distinguishes files outside the saved task from unsupported formats.
- IMG includes admission failures in the final count when no output was produced. A verified retention report cannot authorize cleanup. History identifies damaged GIF metadata, Samsung PNG edits and PNG checksum failures.

- VID resumes partial Photos cleanup against the recorded original and XMP removals. A fresh batch check still covers all eligible receipts. Each pending deletion gets another independent check, including a remaining sidecar.
- Direct original imports can bind an anonymous source quarantine placeholder to a verified Photos provenance mark. Both marks are rechecked without modifying either file. Starting fresh with previous Photos receipts now asks for confirmation.
- VID preserves the MP4 video clock when making MOV files. Expected differences retain the original MP4 with a specific reason. GIF metadata merging rejects repacked XMP with damaged XML before changing any fields.

- VID checks a movie with an appended XMP atom against the complete original and the bound sidecar before cleanup. MOV stream copies still require fresh timeline and track checks. Cleanup resumes against the saved file list even when some originals have recorded preparation failures.
- VID preserves the original description tag when remuxing and merges identical repeated GIF XMP packets without removing any copies.
- VID accepts shorter playback only when discard flags account for every hidden frame and all stored frames decode. IMG recognizes matching ColorSync profiles with different creation dates while verifying the full source ICC in the output.

- Regular IMG can archive verified Samsung screenshot records together with capture mode or app metadata. JXL delivery checks the complete PNG trailer, including when identical EXIF chunks are consolidated. Unknown payloads, extra images and byte references retain the source.

- Regular IMG uses primary encoders without repair or quality database lookups, even with old preferences or custom configuration. Advanced IMG keeps separate recovery and tool choices. JPEG orientation failures now identify when controlled repair is available.

- IMG accepts both `iptc` and ExifTool's `IPTC profile` in supported PNG resources. Verify resource bytes and sidecar metadata before cleanup.
- Advanced IMG with Repair can recover display orientation from a JPEG whose single orientation entry is missing only the next-directory pointer. Verify the original JPEG byte for byte. Regular IMG keeps the source on an orientation mismatch.
- Check multipart JPEG ICC numbering and length before encoding. Verify macOS sRGB and Display P3 color transforms against retained ICC profiles when decoded PNG lacks explicit color codes. Keep originals on missing or conflicting color evidence.

- Preserve the PNG `Warning` keyword alongside literal dates and independent XMP. Verify embedded Photoshop IPTC resources byte for byte in eligible PNG to JXL conversions. Report delivery I/O failures once per diagnostic.
- Preserve literal percent signs when copying metadata in IMG and VID. Keep nested EXIF XMP, original PNG XMP precision and empty creation times through JXL delivery.
- Verify identical EXIF blocks on opposite sides of PNG image data. Recover a missing zlib checksum only for a complete, CRC-verified RGB profile whose original bytes survive JXL and decoded PNG readback.
- Distinguish JPEG decode rejection from an unsuccessful effort search. Explain why unsupported PNG trailers require source retention. Include actual Finder metadata removals in the source directory timestamp check.

- Check native metadata on the accepted JPEG reconstruction candidate before publication, including refreshed deliveries. Preserve earlier output when the check fails.
- Keep mixed PNG text and original XMP together, preserve eligible EXIF dates, and encode full samples for PNGs with significant-bit declarations. Verify the stored precision and the declaration independently.
- Accept up to 1 MiB of zero padding or one exact duplicate IEND on a private PNG encoding copy. Archive supported capture metadata after IEND in a separate JXL XML box and verify it before delivery. Keep the source for unidentified trailers.
- Recognize Display P3 profiles with matching color transforms on macOS and still verify the original ICC bytes. Allow a single verified JFIF or EXIF padding byte in reversible JPEG conversion. Report a rejected candidate once.
- Avoid JPEG reconstruction attempts on proven pixel-only JXL files. Report invalid AVIF grids once and distinguish truncated JPEG main scans from thumbnail markers.

- Use English for processing diagnostics across interface languages.
- Add **Process special media** in Archive settings, on by default. Regular IMG can verify native HDR gain maps and lossless 16-bit PQ/HLG JXL. Regular VID can verify PQ/HLG hvc1 MOV stream copies. Resume checks the saved choice.
- Preserve compressed PNG XMP and identity orientation without truncating long history lists. Require matching original EXIF when maker-note offsets are suspect.

- Regular VID accepts animated GIFs and MOV or MP4 files with HEVC `hvc1` on every non-cover video track. Files tagged `hev1` stay untouched.
- Archive settings now control XMP merging for regular JXL processing and VID Photos imports. Merging is on by default. Turning it off keeps paired originals and sidecars together and is recorded for resume.
- Preserve nested XMP history in GIFs and verify the original movie bytes when appending a sidecar. Distinguish track hints from XMP packets, and empty PNG fields from missing ones.
- Regular IMG can encode a verified still GIF as lossless JXL. Equivalent Display P3 profile IDs no longer prevent encoding, and the original ICC bytes are still verified.
- Local app and Media Router builds accept stable Smart Build 0.6.0 or newer. Nightly and release workflows use a reviewed commit.
- Show the build revision alongside the base version in Pemia and both media workers. A new Git commit refreshes the bundle even when its source tree is unchanged.
- Move JPEG extraction from reversible JXL files to Krokiet. Remove local export from the app, launcher, image command and media router. Keep Photos recoverability audits and internal verification.

## [0.13.0] — Pemia

The hosted desktop build targets Apple Silicon on macOS 15 or later and uses Homebrew codecs. The app is ad-hoc signed on the hosted runner. The FluxDown integration is published as a separate worker.

- Use all-channel SSIM on clips too small for multiscale measurements. Reject partial scores from failed runs and stop delivery when required quality measurements are missing.
- Compare decoded video timing and frame properties through the last frame, including on resumed deliveries. Keep originals with unsupported edits, spatial or cinematic information and detached Live Photo identifiers.
- Protect embedded motion, HEIF collections, print JPEGs, non-square pixels, field order, higher chroma sampling and unsupported auxiliary tracks. Check multi-track AAC and timecode payloads again before replacing originals.
- IMG retains recognized HDR gain maps and auxiliary images when conversion could change how they display. VID protects animation timing, transparency and layered video, and verifies required Dolby Vision and HDR10+ payloads before publishing a transcode.
- Keep declared panoramas, stereo pairs, floating-point originals and videos beyond the encoder’s precision. Recheck high-depth video candidates before publication and cleanup.
- On macOS, new recovery and cleanup records bind to the volume UUID across remounts. New Photos tasks also check the library package directory before reusing a saved binding.
- Restarting regular IMG or a VID Photos import can exclude unchanged failures from the selected checkpoint. The exclusions carry no import or deletion permission.
- PNG metadata checks now read compressed and international text alongside plain text. JXL delivery preserves additional render, color profile and date keywords.
- The native macOS app adopts the Pemia name and separate artwork for image and video operations.
- IMG and VID are the primary still and moving-media operations. Advanced modes remain available. Apple Archive and Distribution are desktop delivery profiles. FluxDown has a dedicated real-time worker.
- File and GUI diagnostics have independent thresholds. Structured logs preserve complete events across rotation. Fresh installations use the Pemia state directory.
- Regular VID admits verified animated GIF and HEVC MOV originals. Other supported moving formats belong to Advanced VID.
- Photos import readiness and strict final verification have distinct receipts. Deferring final verification retains the working copy and source for strict resume. Processing history records effective settings and recognized encoder parameters.
- Regular checkpoint previews now let you compare runs for the same source and operation. The launcher rechecks the selected task before continuing.
- On macOS, new and repaired Core databases use the volume UUID, canonical path and file number for identification across restarts. Existing device-based receipts still require their exact original identity or verified repair.
- Database Settings can create a private snapshot and repair a changed Core file identity after verifying the snapshot. The managed Photos helper and training environment use the selected Python 3.15 runtime.
- Image delivery checks distinguish container-specific metadata from portable metadata and retain the source when a required verification fails.
- For lossless PNG to JXL encoding, IMG can validate a temporary copy with one late EXIF chunk moved before the pixel data and up to 64 KiB of trailing zero padding removed. It checks the result against the original. Other trailers, duplicate EXIF chunks and CRC failures still stop conversion for that file.
- PNG text preservation now includes additional camera fields and the literal Unknown keyword. IMG also copies structured XMP artwork metadata when the encoder receives pixels alone.

## [0.12.0] — Desktop delivery and recovery

- Added the native macOS application, Apple Photos import receipts, resumable processing, staged publication and fresh verification before source cleanup.
- Expanded JPEG reconstruction, still-image losslessness detection, effort exploration and sidecar handling. Animated GIF and HEVC MOV originals gained dedicated admission checks.
- Smart Build assembles and verifies the macOS bundle and its workers.

## 0.11 series — Media integrity

Image and video pipelines added stronger conversion, metadata and output-size checks. Later desktop releases build on these verification contracts.

## 0.10 and earlier — Media pipeline

Introduced the image and video processing tools, codec integrations and developer tooling. Published builds retain their version tags and release notes on GitHub.
