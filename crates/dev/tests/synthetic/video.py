"""Opt-in video fixtures. Run with python3 -B crates/dev/tests/synthetic/video.py -v.

The fixtures exercise real muxers and decoders in disposable local storage. The
native playback tests invoke only Pemia's read-only AAC comparison entry point.
"""

import itertools
import json
import os
import random
import shutil
import struct
import subprocess
import tempfile
import unittest
from array import array
from fractions import Fraction
from pathlib import Path

RESOURCES = Path(
    os.environ.get(
        "PEMIA_TEST_RESOURCES",
        Path(__file__).resolve().parents[4] / "Pemia.app/Contents/Resources",
    )
).resolve()
HELPER = (
    RESOURCES.parent / "Helpers/MFB Photos Import.app/Contents/MacOS/mfb-photos-import"
)
AAC = {
    "LC": ["-c:a", "aac", "-b:a", "128k"],
    "HE-AAC": ["-c:a", "aac_at", "-profile:a", "4", "-b:a", "56k"],
    "HE-AACv2": ["-c:a", "aac_at", "-profile:a", "28", "-b:a", "32k"],
}


def run(directory, *args, data=b"", check=True):
    return subprocess.run(
        args,
        cwd=directory,
        env={
            "PATH": os.environ["PATH"],
            "HOME": str(directory),
            "TMPDIR": str(directory),
        },
        capture_output=True,
        input=data,
        timeout=30,
        check=check,
    )


def movie(destination, *args, data=b""):
    run(
        destination.parent,
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-filter_threads",
        "1",
        *args,
        "-threads",
        "1",
        destination,
        data=data,
    )
    return destination


def delayed_movie(destination, delay_ms, *args):
    """Add a leading empty edit. MOV muxers may remove a shared timestamp offset."""
    movie(destination, *args, "-movie_timescale", "90000", "-use_editlist", "1")
    data = bytearray(destination.read_bytes())

    def box(start, key):
        while start + 8 <= len(data):
            size, name = struct.unpack_from(">I4s", data, start)
            if size < 8 or start + size > len(data):
                break
            if name == key:
                return start
            start += size
        raise ValueError(f"missing fixture box {key!r}")

    moov = box(0, b"moov")
    mvhd = box(moov + 8, b"mvhd")
    trak = box(moov + 8, b"trak")
    tkhd = box(trak + 8, b"tkhd")
    edts = box(trak + 8, b"edts")
    elst = box(edts + 8, b"elst")
    if (box(0, b"mdat") >= moov or data[mvhd + 8] or data[tkhd + 8]
            or struct.unpack_from(">Q", data, elst + 8)[0] != 1):
        raise ValueError("expected a trailing version-0 movie with one edit")
    delay = delay_ms * 90
    for pos, delta in [(moov, 12), (trak, 12), (edts, 12), (elst, 12),
                       (mvhd + 24, delay), (tkhd + 28, delay), (elst + 12, 1)]:
        struct.pack_into(">I", data, pos, struct.unpack_from(">I", data, pos)[0] + delta)
    data[elst + 16:elst + 16] = struct.pack(">IiI", delay, -1, 1 << 16)
    destination.write_bytes(data)
    stream = probe(destination, "v", "stream=time_base,start_pts")["streams"][0]
    if stream["start_pts"] * Fraction(stream["time_base"]) != Fraction(delay_ms, 1000):
        raise ValueError("video offset was not represented exactly")
    return destination


def probe(path, stream, entries):
    result = run(
        path.parent,
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        stream,
        "-show_entries",
        entries,
        "-of",
        "json",
        path,
    )
    return json.loads(result.stdout)


def decoded(path, *args):
    return run(
        path.parent,
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "1",
        "-i",
        path,
        *args,
        "-threads",
        "1",
        "-",
    ).stdout


def flash_movie(path, delay=0, profile="LC"):
    """Three white flashes at 0.2, 1.2, 2.2 seconds against 10 ms audio bursts."""
    start = 9600 + delay
    pulse = f"if(between(mod(n,48000),{start},{start + 479}),0.6*sin(2*PI*n/48),0)"
    return movie(
        path,
        "-f",
        "lavfi",
        "-i",
        "color=black:s=64x48:r=25:d=3,drawbox=color=white:t=fill:enable='eq(mod(n,25),5)'",
        "-f",
        "lavfi",
        "-i",
        f"aevalsrc='{pulse}':s=48000:d=3",
        "-c:v",
        "libx264",
        "-bf",
        "2",
        "-g",
        "25",
        "-x264-params",
        "b-adapt=0",
        "-ac",
        "2",
        *AAC[profile],
    )


def av_offsets(path):
    # Decode the signal independently of the declared packet timestamps.
    pixels = decoded(path, "-an", "-pix_fmt", "gray", "-f", "rawvideo")
    flashes = [i for i, y in enumerate(pixels[:: 64 * 48]) if y > 200]
    pcm = array("h", decoded(path, "-vn", "-ac", "1", "-f", "s16le"))
    pulses = []
    for index, value in enumerate(pcm):
        if abs(value) > 3000 and (not pulses or index - pulses[-1] > 24000):
            pulses.append(index)
    if flashes != [5, 30, 55] or len(pulses) != len(flashes):
        raise AssertionError("Missing or misplaced flash / audio pulse")
    return [p - f * 1920 for p, f in zip(pulses, flashes, strict=True)]


def native_match(left, right):
    request = json.dumps([str(left), str(right)]) + "\n"
    response = run(
        left.parent, HELPER, "--verify-aac-playback", data=request.encode(), check=False
    )
    if response.returncode == 2 and not response.stdout:
        return False
    if response.returncode != 0 or response.stdout.strip() != b"aac-playback-ok":
        raise AssertionError(f"Native playback probe failed ({response.returncode})")
    return True


def quality_movies(root):
    """Lossless reference and controls with known defects in one plane of one frame."""
    width, height = 160, 96
    area = width * height
    rng = random.Random(42)
    clip = bytearray()
    for n in range(6):
        for y in range(height):
            if y < 48:
                # Dark diagonal ramp and one-pixel texture on a moving background.
                clip.extend(16 + (x + y + n) // 3 for x in range(width))
            elif y < 80:
                clip.extend(64 + ((x + y + n) % 2) * 128 for x in range(width))
            else:
                clip.extend(128 + rng.randint(-12, 12) for _ in range(width))
        clip.extend(bytes([32, 224]) * (area // 2))
        clip.extend(bytes([128]) * area)
    for name, plane, start, length, replacement in (
        ("reference", 0, 0, 0, lambda x: x),
        ("banding", 0, 0, 48 * width, lambda x: x & 240),
        ("blur", 0, 48 * width, 32 * width, lambda _: 128),
        ("lost-grain", 0, 80 * width, 16 * width, lambda _: 128),
        ("lost-chroma", 1, 0, area, lambda _: 128),
        ("tint", 2, 0, area, lambda _: 144),
        ("corner", 0, area - 8, 8, lambda _: 235),
    ):
        raw = clip.copy()
        begin = 15 * area + plane * area + start  # Sixth frame only.
        raw[begin : begin + length] = bytes(
            replacement(x) for x in raw[begin : begin + length]
        )
        path = movie(
            root / f"{name}.mkv",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv444p",
            "-s",
            f"{width}x{height}",
            "-i",
            "-",
            "-c:v",
            "ffv1",
            data=raw,
        )
        yield path, raw, plane


@unittest.skipUnless(
    shutil.which("ffmpeg") and shutil.which("ffprobe"), "Requires FFmpeg"
)
class VideoFixtures(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def test_flash_sync_and_aac_tail(self):
        for delay in (0, -1920, 1920):
            clip = flash_movie(self.root / f"flash-{delay}.mp4", delay)
            for offset in av_offsets(clip):
                self.assertAlmostEqual(offset, delay, delta=48)
            audio = probe(
                clip,
                "a:0",
                "stream=duration_ts,time_base,profile:packet=pts,dts,duration"
                ":packet_side_data=skip_samples,discard_padding",
            )
            packets = audio["packets"]
            stream = audio["streams"][0]
            self.assertEqual(stream["profile"], "LC")
            self.assertEqual(Fraction(stream["time_base"]), Fraction(1, 48000))
            self.assertEqual(stream["duration_ts"], 144000)
            self.assertEqual(packets[0]["pts"], -1024)
            for a, b in itertools.pairwise(packets):
                self.assertEqual(a["pts"] + a["duration"], b["pts"])
                self.assertEqual(a["dts"], a["pts"])
            # FFmpeg versions signal the short tail via duration or discard padding.
            last = packets[-1]
            padding = sum(
                x.get("discard_padding", 0) for x in last.get("side_data_list", [])
            )
            self.assertEqual(last["pts"] + last["duration"] - padding, 144000)
            self.assertLess(last["duration"] - padding, 1024)

    @unittest.skipUnless(HELPER.is_file(), "Requires the macOS Pemia helper")
    def test_apple_aac_byte_copy_and_one_frame_shift(self):
        source = flash_movie(self.root / "source.mp4")
        identical = shutil.copyfile(source, self.root / "copy.mp4")
        self.assertTrue(native_match(source, identical))
        shifted = flash_movie(self.root / "shifted.mp4", delay=1920)
        self.assertFalse(native_match(source, shifted))

    @unittest.skipUnless(HELPER.is_file(), "Requires the macOS Pemia helper")
    def test_he_aac_repeatability_and_changed_signal(self):
        if (
            b"aac_at"
            not in run(self.root, "ffmpeg", "-hide_banner", "-encoders").stdout
        ):
            self.skipTest("Requires AudioToolbox encoder")
        for profile in ("HE-AAC", "HE-AACv2"):
            with self.subTest(profile=profile):
                pulse = flash_movie(self.root / f"{profile}.mp4", profile=profile)
                self.assertEqual(
                    probe(pulse, "a", "stream=profile")["streams"][0]["profile"],
                    profile,
                )
                shifted = flash_movie(
                    self.root / f"shifted-{profile}.mp4", 1920, profile
                )
                for clip, delay in ((pulse, 0), (shifted, 1920)):
                    for offset in av_offsets(clip):
                        self.assertAlmostEqual(offset, delay, delta=48)
                pcm = ("-vn", "-f", "f32le")
                reference = decoded(pulse, *pcm)
                self.assertTrue(reference and reference == decoded(pulse, *pcm))
                self.assertNotEqual(reference, decoded(shifted, *pcm))
                self.assertFalse(native_match(pulse, shifted))
                self.assertTrue(native_match(pulse, pulse))

                def tone(rate, hz):
                    return movie(
                        self.root / f"tone-{profile}-{rate}-{hz}.mp4",
                        "-f",
                        "lavfi",
                        "-i",
                        "testsrc2=s=64x48:r=25:d=1.3",
                        "-f",
                        "lavfi",
                        "-i",
                        f"sine=frequency={hz}:duration=1.3:sample_rate={rate}",
                        "-c:v",
                        "libx264",
                        "-ac",
                        "2",
                        *AAC[profile],
                    )

                # Keep waveform, duration and channels identical across sample rates.
                for rate in (44100, 48000):
                    with self.subTest(rate=rate):
                        audio = tone(rate, 2000)
                        copy = shutil.copyfile(audio, audio.with_suffix(".copy.mp4"))
                        stream = probe(audio, "a", "stream=sample_rate,profile")["streams"][0]
                        self.assertEqual(
                            (stream["profile"], int(stream["sample_rate"])), (profile, rate)
                        )
                        self.assertTrue(native_match(audio, audio))
                        for _ in range(3):
                            self.assertTrue(native_match(audio, copy))
                        self.assertFalse(native_match(audio, tone(rate, 1950)))

    def test_local_quality_controls_survive_real_encoding(self):
        reference = None
        for path, expected, plane in quality_movies(self.root):
            with self.subTest(case=path.stem):
                raw = decoded(path, "-pix_fmt", "yuv444p", "-f", "rawvideo")
                self.assertTrue(raw == expected, f"Damaged {path.stem} fixture")
                if path.stem == "reference":
                    reference = raw
                    continue
                area = 160 * 96
                changed = {
                    i // area
                    for i, (a, b) in enumerate(zip(raw, reference, strict=True))
                    if a != b
                }
                self.assertEqual(changed, {15 + plane})

    def test_vfr_late_gap_nonzero_start_and_b_frames(self):
        clip = delayed_movie(
            self.root / "vfr.mov",
            250,
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=64x48:r=30000/1001:d=1.3",
            "-vf",
            "setpts='PTS+if(gte(N,30),1,0)'",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "libx264",
            "-bf",
            "2",
            "-x264-params",
            "b-adapt=0",
            "-video_track_timescale",
            "90000",
        )
        stream = probe(clip, "v", "stream=time_base:frame=pts,duration")
        self.assertEqual(
            Fraction(stream["streams"][0]["time_base"]), Fraction(1, 90000)
        )
        frames = stream["frames"]
        self.assertEqual(
            [f["pts"] for f in frames],
            [22500 + 3003 * (i + (i >= 30)) for i in range(39)],
        )
        packets = probe(clip, "v", "packet=pts,dts")["packets"]
        self.assertTrue(
            any(a["pts"] > b["pts"] for a, b in itertools.pairwise(packets))
        )
        self.assertTrue(
            all(a["dts"] < b["dts"] for a, b in itertools.pairwise(packets))
        )

    def test_sparse_hour_clock(self):
        # A single long display interval exercises hour-scale PTS without encoding an hour.
        for rate in (24000, 30000, 60000):
            clip = movie(
                self.root / f"clock-{rate}.mp4",
                "-f",
                "lavfi",
                "-i",
                f"color=red:s=32x32:r={rate}/1001",
                "-frames:v",
                "4",
                "-vf",
                f"setpts='if(eq(N,3),{rate * 36 // 10},PTS)'",
                "-fps_mode",
                "passthrough",
                "-video_track_timescale",
                "120000",
                "-bf",
                "0",
                "-c:v",
                "libx264",
            )
            info = probe(clip, "v", "stream=time_base:frame=pts")
            base = Fraction(info["streams"][0]["time_base"])
            step = Fraction(1001, rate)
            self.assertEqual(
                [f["pts"] * base for f in info["frames"]],
                [0, step, step * 2, Fraction(18018, 5)],
            )

    def test_anamorphic_rotation(self):
        source = movie(
            self.root / "sar.mp4",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=64x48:r=2:d=1",
            "-vf",
            "setsar=8/9",
            "-c:v",
            "libx264",
        )
        rotated = movie(
            self.root / "portrait.mov",
            "-display_rotation:v:0",
            "90",
            "-i",
            source,
            "-c",
            "copy",
        )
        track = probe(
            rotated,
            "v",
            "stream=sample_aspect_ratio,display_aspect_ratio:stream_side_data=rotation",
        )["streams"][0]
        self.assertEqual(track["sample_aspect_ratio"], "8:9")
        self.assertEqual(track["display_aspect_ratio"], "32:27")
        self.assertEqual(track["side_data_list"][0]["rotation"], 90)

    def test_vp8_track_missing_color_and_frame_count(self):
        for width, height in ((64, 48), (63, 47)):
            path = movie(
                self.root / f"{width}.webm",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=s=64x48:r=25:d=0.4,crop={width}:{height}:exact=1",
                "-c:v",
                "libvpx",
                "-speed",
                "6",
                "-deadline",
                "realtime",
            )
            info = probe(
                path,
                "v",
                "stream=nb_frames,color_space:frame=width,height,color_range,color_space,pts",
            )
            self.assertNotIn("nb_frames", info["streams"][0])
            self.assertNotIn("color_space", info["streams"][0])
            frames = info["frames"]
            self.assertEqual([f["pts"] for f in frames], list(range(0, 400, 40)))
            self.assertEqual(
                {
                    (f["width"], f["height"], f["color_space"], f["color_range"])
                    for f in frames
                },
                {(width, height, "bt470bg", "tv")},
            )


if __name__ == "__main__":
    unittest.main()
