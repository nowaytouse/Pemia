"""Exercise the disposable single-file VID diagnostic, separately from daily builds.

Run python3 -B crates/dev/tests/synthetic/rehearsal.py -v with the installed
app or set PEMIA_TEST_RESOURCES to a directory containing a freshly built vid.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .images import XMP, png
    from .video import delayed_movie, movie
else:
    from images import XMP, png
    from video import delayed_movie, movie

RESOURCES = Path(
    os.environ.get(
        "PEMIA_TEST_RESOURCES",
        Path(__file__).resolve().parents[4] / "Pemia.app/Contents/Resources",
    )
).resolve()

# Capture only encoder names and numeric CRFs, never paths or child diagnostics.
FFMPEG_TRACE = """#!/bin/sh
if [ -n "$MFB_PRODUCTION_TASK_LEASE_FD" ]; then echo inherited >> "$TRACE"; fi
encoder=
crf=
prev=
for arg in "$@"; do
    if [ "$prev" = "-crf" ]; then crf="$arg"; fi
    case "$arg" in
        */source.mkv) reference="$arg" ;;
        *libvmaf=*)
            if [ -n "$FAIL_METRIC" ]; then
                echo "canary $TOOL_NOTICE" >&2
                exit "$FAIL_METRIC"
            fi
            ;;
        -progress)
            if [ -n "$CHECK_FRAME_COUNT" ]; then echo count >> "$TRACE"; fi
            ;;
        libx265|libsvtav1|libaom-av1|hevc_videotoolbox)
            encoder="$arg"
            ;;
        *:crf=*)
            if [ "$prev" = "-svtav1-params" ]; then crf="${arg##*:crf=}"; fi
            ;;
    esac
    prev="$arg"
done
if [ -n "$encoder" ]; then
    case "$crf" in *[!0-9.]*|'') crf=invalid;; esac
    fail=
    if [ -s "$TRACE" ]; then fail="$FAIL_SECOND"; fi
    if [ -n "$FAIL_THIRD" ] && [ "$(wc -l < "$TRACE")" -eq 2 ]; then fail="$FAIL_THIRD"; fi
    if [ -n "$TOOL_NOTICE" ]; then echo "$TOOL_NOTICE" >&2; fi
    echo "$encoder $crf${TOOL_NOTICE:+ notice}" >> "$TRACE"
    if [ -n "$FAIL_SAMPLE" ]; then echo "canary encode" >&2; exit "$FAIL_SAMPLE"; fi
    if [ -n "$fail" ]; then echo "canary failed encode" >&2; exit "$fail"; fi
    if [ -n "$SAVE_REFERENCE" ]; then
        "$REAL_FFMPEG" "$@" || exit $?
        exec cp "$reference" "$SAVE_REFERENCE"
    fi
fi
exec "$REAL_FFMPEG" "$@"
"""
STRICT_QUALITY = '{"vmaf":100,"psnr":60,"cambi":0,"ssim":1}'
QUALITY_REASONS = {
    "vmaf_low", "vmaf_dips", "chroma_low", "contour", "banding",
    "added_banding", "detail_loss", "color_shift", "ramp_steps", "temporal_change",
}
FORBIDDEN_TOOL = """#!/bin/sh
echo forbidden >> "$TRACE"
exit 1
"""


def snapshot(folder):
    def content(path):
        stat = path.stat()
        return (
            stat.st_ino,
            stat.st_mtime_ns,
            stat.st_mode,
            path.read_bytes() if path.is_file() else None,
        )

    return {path: content(path) for path in (folder, *folder.rglob("*"))}


@unittest.skipUnless(os.name == "posix", "Requires POSIX shell tracing")
class VideoRehearsal(unittest.TestCase):
    def setUp(self):
        binary = RESOURCES / "vid"
        self.assertTrue(
            binary.is_file(), "Build vid before running the rehearsal suite"
        )
        ffmpeg = shutil.which("ffmpeg")
        self.assertTrue(
            ffmpeg and shutil.which("ffprobe"), "FFmpeg and ffprobe required"
        )
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.media = self.root / "media"
        self.trace = self.root / "trace"
        tools = self.root / "tools"
        home = self.root / "home"
        scratch = self.root / "scratch"
        for folder in (self.media, tools, home, scratch):
            folder.mkdir()
        for name in ("ffmpeg", "osascript", "osxphotos", "mfb-photos-import", "psql"):
            tool = tools / name
            tool.write_text(FFMPEG_TRACE if name == "ffmpeg" else FORBIDDEN_TOOL)
            tool.chmod(0o700)
        self.env = {
            "HOME": str(home),
            "TMPDIR": str(scratch),
            "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
            "REAL_FFMPEG": ffmpeg,
            "TRACE": str(self.trace),
            "FROM_APP": "1",
            "MFB_INVOKER": "test-harness",
            "PEMIA_DELIVERY_INTENT": "local",
            "PEMIA_ADVANCED_ALLOW_LOSSY": "1",
            "PEMIA_ADVANCED_EXCLUDE_REGULAR": "1",
            "PEMIA_GPU_SEARCH": "cpu",
        }

    def source(self, name, pattern, settings, *, duration=1):
        return movie(
            self.media / f"canary {name}.mp4",
            "-f",
            "lavfi",
            "-i",
            f"{pattern}:r=24:d={duration}",
            "-c:v",
            "libx264",
            *settings.split(),
            "-colorspace",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_primaries",
            "bt709",
        )

    def check_probe(
        self, source, expected, encoder=None, *, reasons=None, comparison=False,
        tool_exit=None, third=False, no_saving=False, sample=False, markers=(), expected_media=None, **settings
    ):
        self.trace.write_bytes(b"")
        before = snapshot(self.media)
        result = subprocess.run(
            [RESOURCES / "vid", "--vid-rehearsal", *(["--sample"] if sample else []), source],
            env=self.env | settings,
            cwd=self.root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=120,
            check=False,
        )
        self.assertTrue(
            snapshot(self.media) == before, "Source or sibling content changed"
        )
        allowed = {"home", "scratch", "media", "tools", "trace"}
        self.assertTrue(
            all(p.name in allowed for p in self.root.iterdir()), "Unexpected output"
        )
        for folder in ("home", "scratch"):
            self.assertFalse(
                any(
                    p.is_file() or p.is_symlink()
                    for p in (self.root / folder).rglob("*")
                ),
                "Unexpected media, receipt, or cache file",
            )
        for token in (os.fsencode(self.root), b"canary", *map(os.fsencode, markers)):
            self.assertFalse(
                token in result.stdout + result.stderr, "Source identity exposed"
            )
        calls = [line.split() for line in self.trace.read_text().splitlines()]
        expected_calls = [encoder] * (1 + int(comparison) + int(third)) if encoder else []
        self.assertEqual([c[0] for c in calls], expected_calls)
        if markers:
            self.assertEqual([c[2:] for c in calls], [["notice"]])
        if encoder == "libsvtav1":
            for _, crf in calls:
                self.assertTrue((4 * float(crf)).is_integer(), "Off-grid AV1 trial")
        self.assertEqual(result.returncode, int(expected == "error"))
        lines = result.stdout.splitlines()
        measured_clip = expected in {"sample_clear", "sample_quality"}
        evidence = measured_clip or no_saving or comparison or (expected == "error" and reasons != {"coordination"})
        self.assertEqual(len(lines), 1 + (reasons is not None) + evidence)
        self.assertTrue(lines[0] == f"PEMIA_REHEARSAL={expected}".encode())
        if reasons is not None:
            self.assertTrue(lines[1] in {f"PEMIA_REHEARSAL_REASON={r}".encode() for r in reasons})
        if not evidence:
            return
        prefix = b"PEMIA_REHEARSAL_EVIDENCE="
        self.assertTrue(lines[-1].startswith(prefix))
        receipt = json.loads(lines[-1][len(prefix):])
        if measured_clip:
            self.assertEqual(receipt.keys(), {"sampleFrames", "local"})
            self.assertEqual(receipt["sampleFrames"], 12)
            local = receipt["local"]
            self.assertEqual(local.keys(), {"detail", "steps", "both"})
            self.assertTrue(all(type(n) is int and 0 <= n <= 12 for n in local.values()))
            self.assertLessEqual(local["both"], min(local["detail"], local["steps"]))
            affected = local["detail"] + local["steps"] - local["both"]
            self.assertLessEqual(affected, 12)
            if expected == "sample_clear":
                self.assertEqual(affected, 0)
            elif lines[1].endswith((b"=detail_loss", b"=ramp_steps")):
                self.assertGreater(affected, 0)
            return
        if no_saving:
            self.assertEqual(receipt, {"noSaving": True, "comparison": None})
            return
        self.assertTrue(receipt.keys() == {"comparison", "media", "toolExit"})
        self.assertEqual(receipt["toolExit"], tool_exit)
        if not comparison:
            self.assertIsNone(receipt["comparison"])
            if reasons == {"presentation_check"}:
                self.assertEqual(receipt["media"]["codec"], "H.264")
            else:
                self.assertEqual(receipt["media"], expected_media)
            return
        media = receipt["media"]
        self.assertTrue(media == {
            "codec": "H.264", "width": 384, "height": 288, "depth": 8,
            "frames": 24, "audio": False, "hdr": False,
        })
        pair = receipt["comparison"]
        extra = pair.pop("extra", None)
        self.assertEqual(extra is not None, third)
        if third:
            self.assertEqual(extra.keys(), {"reason", "crf"})
            self.assertIn(extra["reason"], QUALITY_REASONS)
            self.assertTrue(0 < extra["crf"] < pair["second"])
            self.assertAlmostEqual(float(calls.pop()[1]), extra["crf"], places=4)
        self.assertTrue(pair.keys() == {"reason", "first", "second"})
        self.assertTrue(pair["reason"] in QUALITY_REASONS)
        self.assertTrue(0 < pair["second"] < pair["first"] <= pair["second"] + 6.01)
        for call, key in zip(calls, ("first", "second"), strict=True):
            # JSON may expand a Rust f32 while FFmpeg receives two decimals.
            self.assertAlmostEqual(float(call[1]), pair[key], places=4)

    def test_diagnostic_receipts_never_copy_identity_or_tool_output(self):
        name, title, stderr = (os.urandom(12).hex() for _ in range(3))
        point = "+12.3456-098.7654/"
        path = movie(
            self.media / f"{name}.mp4",
            "-f", "lavfi", "-i", "color=black:s=320x240:r=24:d=1",
            "-c:v", "libx264", "-g", "1", "-preset", "ultrafast", "-crf", "1",
            "-metadata", f"title={title}", "-metadata", f"location={point}",
        )
        tags = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "format_tags=title,location",
            "-of", "json", path,
        ]))["format"]["tags"]
        self.assertEqual(tags["title"], title)
        self.assertIn(tags["location"], {point, point[:-1] + "+000.000/"})
        markers = (name, title, "12.3456", "98.7654", stderr)
        self.check_probe(path, "candidate", "libx265", markers=markers, TOOL_NOTICE=stderr)
        for reason, fault, code in [
            ("encode", {"FAIL_SAMPLE": "73"}, 73),
            ("quality_check", {"FAIL_METRIC": "43"}, 43),
            ("quality_check", {"FAIL_METRIC": "0"}, None),  # empty success is still an error
        ]:
            with self.subTest(reason=reason, code=code):
                self.check_probe(
                    path, "error", "libx265", reasons={reason}, tool_exit=code,
                    markers=markers, TOOL_NOTICE=stderr, **fault,
                    expected_media={
                        "codec": "H.264", "width": 320, "height": 240, "depth": 8,
                        "frames": 24, "audio": False, "hdr": False,
                    },
                )

    def test_single_frame_exclusion_keeps_staging_path_private(self):
        source = self.source("single", "testsrc2=s=320x240", "-frames:v 1 -crf 10")
        self.check_probe(source, "excluded")
        self.check_probe(source, "excluded", sample=True)

    def test_clip_is_bounded_private_and_cannot_produce_a_candidate(self):
        source = self.source("clip", "color=black:s=320x240", "-g 1 -crf 1", duration=8)
        source.with_suffix(".xmp").write_text(XMP, encoding="utf-8")
        source.chmod(0o400)
        self.check_probe(source, "sample_clear", "libx265", sample=True)
        self.check_probe(source, "error", "libx265", sample=True, reasons={"encode"}, FAIL_SAMPLE="73", tool_exit=73)
        self.check_probe(source, "error", "libx265", sample=True, reasons={"encode"}, FAIL_SAMPLE="0")
        self.check_probe(source, "error", sample=True, reasons={"settings"}, PEMIA_ADVANCED_PHOTOS="1")
        self.check_probe(source, "error", sample=True, reasons={"settings"}, PEMIA_ADVANCED_DELETE_SOURCE="1")

    def test_clip_keeps_strict_av1_quality_no_retry_or_full_file_claim(self):
        source = self.source("detail", "testsrc2=s=384x288", "-g 1 -crf 8")
        self.check_probe(
            source, "sample_quality", "libsvtav1", sample=True, reasons=QUALITY_REASONS,
            PEMIA_ADVANCED_AV1="1", PEMIA_ADVANCED_VIDEO_QUALITY=STRICT_QUALITY,
        )

    def test_clip_preserves_full_range_reference_samples(self):
        source = self.source(
            "full", "testsrc2=s=384x288", "-pix_fmt yuvj420p -color_range pc -g 1 -crf 1"
        )
        reference = self.root / "tools" / "reference.mkv"
        self.check_probe(
            source, "sample_quality", "libx265", sample=True, reasons=QUALITY_REASONS,
            PEMIA_ADVANCED_VIDEO_QUALITY=STRICT_QUALITY, SAVE_REFERENCE=str(reference),
        )

        def samples(path):
            return subprocess.check_output([
                self.env["REAL_FFMPEG"], "-nostdin", "-v", "error", "-xerror",
                "-i", path, "-frames:v", "12", "-c:v", "rawvideo", "-threads", "1",
                "-f", "rawvideo", "pipe:1",
            ], timeout=30)

        decoded = samples(source)
        self.assertEqual(len(decoded), 12 * 384 * 288 * 3 // 2)
        self.assertTrue(decoded == samples(reference), "Reference range changed")
        self.check_probe(
            source, "sample_quality", "libsvtav1", sample=True, reasons=QUALITY_REASONS,
            PEMIA_ADVANCED_AV1="1", PEMIA_ADVANCED_VIDEO_QUALITY=STRICT_QUALITY,
        )

    def test_clip_keeps_distinct_timestamps_inside_one_nominal_frame(self):
        # Frame 17 is late, but still precedes frame 18 on the original clock.
        source = self.source(
            "irregular", "testsrc2=s=384x288",
            r"-vf settb=1/16000,setpts=round(N*1000/24)*16+500*eq(N\,17) "
            "-fps_mode passthrough -enc_time_base:v 1/16000 -video_track_timescale 16000 "
            "-g 1 -bf 0 -crf 8", duration=2,
        )
        self.check_probe(
            source, "sample_quality", "libx265", sample=True, reasons=QUALITY_REASONS,
            PEMIA_ADVANCED_VIDEO_QUALITY=STRICT_QUALITY,
        )

    def test_busy_rehearsal_yields_without_consuming_the_file(self):
        import fcntl
        import pwd

        # A tiny excluded input lets us check admission before any format work.
        source = self.media / "canary busy.png"
        source.write_bytes(png([b"\0\0\0\xff"]))
        # The probe creates the account locks even with an isolated HOME.
        self.check_probe(source, "excluded")
        account = Path(pwd.getpwuid(os.getuid()).pw_dir)
        state = (
            "Library/Application Support/Modern Format Boost"
            if sys.platform == "darwin"
            else ".local/state/modern_format_boost"
        )
        for name, lock in (
            ("rehearsal-turn.lock", fcntl.flock),
            ("production-task.lock", fcntl.flock),
            ("native-photos.lock", fcntl.lockf),
        ):
            with self.subTest(lock=name):
                path = account / state / "locks" / name
                with os.fdopen(os.open(path, os.O_RDWR | os.O_NOFOLLOW), "r+b") as held:
                    lock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.check_probe(source, "busy")
                    self.check_probe(source, "busy", sample=True)
                self.check_probe(source, "excluded")
        self.check_probe(
            source, "error", reasons={"coordination"}, MFB_PRODUCTION_TASK_LEASE_FD="999999"
        )

    def test_decode_error_with_zero_exit_never_reaches_encoder(self):
        source = self.source("probe", "testsrc2=s=320x240", "-crf 10")
        wrapper = self.root / "tools" / "ffprobe"
        wrapper.write_text(
            '#!/bin/sh\nfor arg in "$@"; do\n'
            '  if [ "$arg" = "-show_frames" ]; then\n'
            '    echo "[h264 @ 0x0] canary corrupt frame" >&2\n'
            '  fi\ndone\nexec "$REAL_FFPROBE" "$@"\n'
        )
        wrapper.chmod(0o700)
        self.check_probe(
            source, "error", reasons={"movie_container"}, REAL_FFPROBE=shutil.which("ffprobe")
        )

    def test_offset_movie_above_count_limit_skips_full_count(self):
        source = delayed_movie(
            self.media / "canary offset.mp4", 1000,
            "-f", "lavfi", "-i", "color=s=32x32:r=30", "-frames:v", "50001",
            "-c:v", "libx264", "-preset", "ultrafast",
        )
        self.check_probe(
            source, "retained", reasons={"video_offset"}, CHECK_FRAME_COUNT="1"
        )

    @unittest.skipUnless(sys.platform == "darwin", "Requires the native AAC timing path")
    def test_late_aac_drift_never_reaches_encoder(self):
        # Two delayed discontinuities add up to exactly one missing AAC frame.
        # The bounded inventory can contain the whole picture track but only part of the audio.
        for seconds in (1, 13):
            with self.subTest(seconds=seconds):
                source = movie(
                    self.media / f"canary drift {seconds}.mp4",
                    "-f", "lavfi", "-i", f"testsrc2=s=128x128:r=30:d={seconds}",
                    "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo:d=13",
                    "-c:v", "libx264", "-preset", "ultrafast", "-crf", "11",
                    "-c:a", "aac", "-bsf:a", r"setts=ts=TS+1024-1023*gte(N\,310)-gte(N\,327)",
                    "-use_editlist", "0",
                )
                self.check_probe(source, "retained", reasons={"audio_drift"})

    def test_color_change_beyond_probe_budget_never_reaches_encoder(self):
        for name, count, color in (("first", 325, "unknown"), ("last", 36, "bt709")):
            movie(
                self.media / f"{name}.mp4",
                "-f", "lavfi", "-i", "testsrc2=s=320x240:r=30",
                "-frames:v", str(count), "-c:v", "libx264", "-preset", "ultrafast",
                "-crf", "10", "-colorspace", color, "-color_trc", color,
                "-color_primaries", color,
            )
        parts = self.media / "segments.txt"
        parts.write_text("file first.mp4\nfile last.mp4\n")
        source = movie(
            self.media / "canary switch.mp4", "-f", "concat", "-i", parts, "-c", "copy"
        )
        self.check_probe(source, "retained", reasons={"frame_color"})
        # A real tool failure after reporting conflicting frames must still win.
        wrapper = self.root / "tools" / "ffprobe"
        wrapper.write_text(
            '#!/bin/sh\n"$REAL_FFPROBE" "$@" || exit $?\n'
            'case " $* " in *" -show_frames "*" default "*) echo canary >&2; exit 73;; esac\n'
        )
        wrapper.chmod(0o700)
        self.check_probe(
            source, "error", reasons={"presentation_check"}, tool_exit=73,
            REAL_FFPROBE=shutil.which("ffprobe"),
        )

    def test_bad_inputs_then_hevc_candidate_without_publication(self):
        broken = self.media / "canary damaged.mp4"
        broken.write_bytes(b"not a video")
        source = self.source(
            "plain", "color=black:s=320x240", "-g 1 -preset ultrafast -crf 1"
        )
        source.with_suffix(".xmp").write_text(
            XMP.replace("合成", "canary-sidecar"), encoding="utf-8"
        )
        self.check_probe(broken, "error", reasons={"probe_execution"})
        self.check_probe(self.media / "canary missing.mp4", "error", reasons={"input"})
        self.check_probe(source, "candidate", "libx265")

    @unittest.skipUnless(sys.platform == "darwin", "macOS staged permissions and xattrs")
    def test_readonly_source_with_sidecar_can_finish_delivery_checks(self):
        source = self.source(
            "locked", "color=black:s=320x240", "-g 1 -preset ultrafast -crf 1"
        )
        sidecar = source.with_suffix(".xmp")
        sidecar.write_text(XMP, encoding="utf-8")
        source.chmod(0o400)
        sidecar.chmod(0o400)
        self.check_probe(source, "candidate", "libx265")

    def test_av1_quality_rejection_is_not_a_candidate(self):
        source = self.source("detail", "testsrc2=s=384x288", "-g 1 -crf 8")
        self.check_probe(
            source,
            "quality",
            "libsvtav1",
            reasons=QUALITY_REASONS,
            comparison=True,
            third=True,
            PEMIA_ADVANCED_AV1="1",
            PEMIA_ADVANCED_VIDEO_QUALITY=STRICT_QUALITY,
        )

    def test_diagonal_gradient_can_pass_with_a_higher_quality_trial(self):
        source = self.source(
            "slope", "nullsrc=s=384x288",
            "-vf geq=lum=40+(X+Y)/4:cb=128:cr=128 -g 1 -crf 5",
        )
        self.check_probe(source, "candidate", "libx265", comparison=True)

    def test_oversize_and_quality_rejection_are_counted_once(self):
        source = self.source("small", "testsrc2=s=384x288", "-crf 42")
        self.check_probe(
            source, "quality", "libx265", reasons=QUALITY_REASONS, no_saving=True,
            PEMIA_ADVANCED_VIDEO_QUALITY=STRICT_QUALITY,
        )

    def test_failed_hevc_comparison_keeps_first_rejection(self):
        source = self.source("comparison", "testsrc2=s=384x288", "-g 1 -crf 8")
        # Even a zero exit without a new file must not reuse the rejected first output.
        for code in ("73", "0"):
            with self.subTest(code=code):
                self.check_probe(
                    source, "error", "libx265", reasons={"encode"}, comparison=True,
                    tool_exit=73 if code == "73" else None,
                    FAIL_SECOND=code, PEMIA_ADVANCED_VIDEO_QUALITY=STRICT_QUALITY,
                )

    def test_third_trial_can_recover_detail_without_publishing(self):
        source = self.source("texture", "testsrc2=s=384x288", "-g 1 -crf 5")
        self.check_probe(source, "candidate", "libx265", comparison=True, third=True)

    def test_third_trial_requires_a_new_encode_and_keeps_both_rejections(self):
        source = self.source("room", "testsrc2=s=384x288", "-g 1 -crf 5")
        self.check_probe(
            source, "error", "libx265", reasons={"encode"}, comparison=True,
            third=True, tool_exit=73, FAIL_THIRD="73",
            PEMIA_ADVANCED_VIDEO_QUALITY=STRICT_QUALITY,
        )

    def test_incompatible_delivery_options_never_encode(self):
        source = self.source("locked", "testsrc2=s=320x240", "-crf 10")
        for key, value in {
            "PEMIA_ADVANCED_DELETE_SOURCE": "1",
            "PEMIA_VERIFY_IN_PLACE_REMOVAL": "1",
            "PEMIA_ADVANCED_PHOTOS": "1",
            "PEMIA_DELIVERY_INTENT": "photos",
            "PEMIA_ADVANCED_ALLOW_LOSSY": "0",
        }.items():
            with self.subTest(option=key):
                self.check_probe(source, "error", reasons={"settings"}, **{key: value})


if __name__ == "__main__":
    unittest.main()
