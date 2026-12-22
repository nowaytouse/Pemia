"""Exercise the disposable single-file VID diagnostic, separately from daily builds.

Run python3 -B crates/dev/tests/synthetic/rehearsal.py -v with the installed
app or set PEMIA_TEST_RESOURCES to a directory containing a freshly built vid.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .images import XMP, png
    from .video import movie
else:
    from images import XMP, png
    from video import movie

RESOURCES = Path(
    os.environ.get(
        "PEMIA_TEST_RESOURCES",
        Path(__file__).resolve().parents[4] / "Pemia.app/Contents/Resources",
    )
).resolve()

# Capture only encoder names. Never persist process arguments or child diagnostics.
FFMPEG_TRACE = """#!/bin/sh
if [ -n "$MFB_PRODUCTION_TASK_LEASE_FD" ]; then echo inherited >> "$TRACE"; fi
for arg in "$@"; do
    case "$arg" in
        libx265|libsvtav1|libaom-av1|hevc_videotoolbox)
            echo "$arg" >> "$TRACE"
            ;;
    esac
done
exec "$REAL_FFMPEG" "$@"
"""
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

    def source(self, name, pattern, settings):
        return movie(
            self.media / f"canary {name}.mp4",
            "-f",
            "lavfi",
            "-i",
            f"{pattern}:r=24:d=1",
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

    def check_probe(self, source, expected, encoder=None, *, reasons=None, **settings):
        self.trace.write_bytes(b"")
        before = snapshot(self.media)
        result = subprocess.run(
            [RESOURCES / "vid", "--vid-rehearsal", source],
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
        for token in (os.fsencode(self.root), b"canary"):
            self.assertFalse(
                token in result.stdout + result.stderr, "Source identity exposed"
            )
        self.assertEqual(
            self.trace.read_text().splitlines(), [encoder] if encoder else []
        )
        self.assertEqual(result.returncode, int(expected == "error"))
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 1 if reasons is None else 2)
        self.assertTrue(lines[0] == f"PEMIA_REHEARSAL={expected}".encode())
        if reasons is not None:
            self.assertTrue(lines[1] in {f"PEMIA_REHEARSAL_REASON={r}".encode() for r in reasons})

    def test_single_frame_exclusion_keeps_staging_path_private(self):
        source = self.source("single", "testsrc2=s=320x240", "-frames:v 1 -crf 10")
        self.check_probe(source, "excluded")

    def test_busy_rehearsal_yields_without_consuming_the_file(self):
        import fcntl
        import pwd
        import sys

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
                self.check_probe(source, "excluded")
        self.check_probe(source, "error", MFB_PRODUCTION_TASK_LEASE_FD="999999")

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
        self.check_probe(source, "error", REAL_FFPROBE=shutil.which("ffprobe"))

    def test_bad_inputs_then_hevc_candidate_without_publication(self):
        broken = self.media / "canary damaged.mp4"
        broken.write_bytes(b"not a video")
        source = self.source(
            "plain", "color=black:s=320x240", "-g 1 -preset ultrafast -crf 1"
        )
        source.with_suffix(".xmp").write_text(
            XMP.replace("合成", "canary-sidecar"), encoding="utf-8"
        )
        self.check_probe(broken, "error")
        self.check_probe(self.media / "canary missing.mp4", "error")
        self.check_probe(source, "candidate", "libx265")

    def test_av1_quality_rejection_is_not_a_candidate(self):
        source = self.source("detail", "testsrc2=s=320x240", "-crf 10")
        self.check_probe(
            source,
            "quality",
            "libsvtav1",
            reasons={"vmaf_low", "vmaf_dips", "chroma_low", "contour", "banding", "added_banding"},
            PEMIA_ADVANCED_AV1="1",
            PEMIA_ADVANCED_VIDEO_QUALITY='{"vmaf":100,"psnr":60,"cambi":0,"ssim":1}',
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
                self.check_probe(source, "error", **{key: value})


if __name__ == "__main__":
    unittest.main()
