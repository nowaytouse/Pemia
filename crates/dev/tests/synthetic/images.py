"""Opt-in image corpus. Run python3 -B crates/dev/tests/synthetic/images.py -v.

build(empty_directory) makes fresh media for local QA, never from a user file.
Product checks cover routing, archive health and advanced metadata delivery.
Codec checks independently validate fixtures without importing or deleting media.
"""

import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET
import zlib
from base64 import b64encode
from contextlib import contextmanager
from pathlib import Path
from struct import pack


def run(*args, env=None, expect=0):
    with tempfile.TemporaryDirectory() as cwd:
        if os.name == "nt" and env is not None:
            home = Path(env["HOME"])
            env = {
                **{name: os.environ[name] for name in ("SystemRoot", "WINDIR", "PATHEXT", "COMSPEC")
                   if name in os.environ},
                "USERPROFILE": str(home), "HOMEDRIVE": home.drive,
                "HOMEPATH": str(home)[len(home.drive):],
                "APPDATA": str(home), "LOCALAPPDATA": str(home),
                "TEMP": env["TMPDIR"], "TMP": env["TMPDIR"],
                "MFB_PG_CONNSTR": "host=127.0.0.1 port=0 dbname=unavailable user=synthetic connect_timeout=1",
                **env,
            }
        result = subprocess.run(
            args,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=45,
            cwd=cwd,
            env=env
            or {
                "PATH": os.environ["PATH"],
                **(
                    {"MAGICK_CODER_MODULE_PATH": os.environ["MAGICK_CODER_MODULE_PATH"]}
                    if os.name == "nt"
                    and Path(args[0]).stem.casefold() == "magick"
                    and os.environ.get("MAGICK_CODER_MODULE_PATH")
                    else {}
                ),
                "HOME": cwd,
                "TMPDIR": cwd,
                "MAGICK_THREAD_LIMIT": "1",
            },
        )
    if result.returncode != expect:
        raise AssertionError(
            f"{Path(args[0]).name} returned {result.returncode}, expected {expect}: "
            + result.stderr.decode(errors="replace")[-500:]
        )
    return result.stdout


@contextmanager
def repair_database():
    """Never fall back to an existing server for a launcher test."""
    if os.name == "nt":
        from windows_postgres import repair_database as windows_database

        with windows_database() as connection:
            yield connection
        return
    with tempfile.TemporaryDirectory() as private, tempfile.TemporaryFile() as log:
        if "," in private or not os.path.isabs(private):
            raise ValueError("PostgreSQL needs one absolute socket directory")
        cluster = Path(private) / "data"
        env = dict(PATH=os.environ["PATH"], HOME=private, TMPDIR=private, LC_ALL="C")
        run(
            "initdb", "-D", cluster, "--no-sync", "--locale=C", "--encoding=UTF8",
            "--auth-local=trust", "--auth-host=reject", "--username=synthetic", env=env,
        )
        # No TCP listener. The socket and the data directory are private to this test.
        directory = private.replace('"', '""')
        server = subprocess.Popen(
            ["postgres", "-D", cluster, "-F", "-p", "5432", "-c", "listen_addresses=",
             "-c", f'unix_socket_directories="{directory}"', "-c", "unix_socket_permissions=0700",
             "-c", "shared_buffers=16MB", "-c", "max_connections=16"],
            cwd=private, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
        )
        try:
            deadline = time.monotonic() + 15
            socket = Path(private) / ".s.PGSQL.5432"
            while server.poll() is None and time.monotonic() < deadline:
                if socket.is_socket() and subprocess.run(
                    ["pg_isready", "-q", "-h", private, "-p", "5432", "-U", "synthetic", "-d", "postgres"],
                    cwd=private, env=env, timeout=4, check=False,
                ).returncode == 0:
                    break
                time.sleep(0.05)
            else:
                log.seek(0)
                detail = log.read(1024).decode(errors="replace").replace(private, "<test>")
                raise AssertionError(f"Disposable PostgreSQL did not start. {detail}")
            run(
                "psql", "-X", "-w", "-h", private, "-p", "5432", "-U", "synthetic", "-d", "postgres",
                "-v", "ON_ERROR_STOP=1", "-c", "CREATE EXTENSION vector", env=env,
            )
            host = private.replace("\\", "\\\\").replace("'", "\\'")
            yield f"host='{host}' port=5432 user=synthetic dbname=postgres connect_timeout=3"
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGINT)
                try:
                    server.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    server.send_signal(signal.SIGQUIT)
                    server.wait(timeout=10)


def chunk(tag, data=b""):
    return pack(">I", len(data)) + tag + data + pack(">I", zlib.crc32(tag + data))


def header(width, height, depth=8, color=6):
    return b"\x89PNG\r\n\x1a\n" + chunk(
        b"IHDR", pack(">IIBBBBB", width, height, depth, color, 0, 0, 0)
    )


def png(rows, depth=8, color=6, metadata=b""):
    samples = {0: 1, 2: 3, 6: 4}[color]
    width = len(rows[0]) // (samples * (depth // 8))
    raw = zlib.compress(b"".join(b"\0" + row for row in rows))
    return (
        header(width, len(rows), depth, color)
        + metadata
        + chunk(b"IDAT", raw)
        + chunk(b"IEND")
    )


def sef(name, tag, value):
    record = tag + pack("<I", len(name)) + name + value
    directory = (
        b"SEFH" + pack("<II", 106, 1) + tag + pack("<II", len(record), len(record))
    )
    return record + directory + pack("<I", len(directory)) + b"SEFT"


def png_cases(root):
    # Nonzero low bytes and hidden RGB reveal 8-bit truncation and alpha cleanup.
    row = b"".join(pack(">4H", 0x1234, 0x4567, 0x789A, x * 4369) for x in range(16))
    plain = png([row] * 16, depth=16)
    (root / "rgba16.png").write_bytes(plain)
    (root / "gray16.png").write_bytes(png([row] * 4, depth=16, color=0))
    hdr = (
        chunk(b"cICP", bytes([9, 16, 0, 1]))
        + chunk(
            b"mDCv",
            pack(
                ">8H2I",
                35400,
                14600,
                8500,
                39850,
                6550,
                2300,
                15635,
                16450,
                10000000,
                50,
            ),
        )
        + chunk(b"cLLi", pack(">2I", 10000000, 4000000))
    )
    (root / "pq.png").write_bytes(png([row] * 16, 16, metadata=hdr))
    (root / "invalid-profile.png").write_bytes(
        png([row], 16, metadata=chunk(b"iCCP", b"broken\0\0" + zlib.compress(b"bad")))
    )
    (root / "bad-crc.png").write_bytes(plain[:-1] + bytes([plain[-1] ^ 1]))
    tails = {
        "capture": sef(b"Samsung_Capture_Info", b"\0\0\x51\x0c", b"Screenshot"),
        "edit": sef(b"PhotoEditor_Re_Edit_Data", b"\0\0\xa1\x0b", b"test"),
        "range": b'{"offset":123,"length":456}',
        "duplicate-end": chunk(b"IEND") + b"more",
        "unknown": b"extra",
        "extra-image": plain,
        "zero-padding": bytes(64),
    }
    for name, tail in tails.items():
        (root / f"{name}.png").write_bytes(plain + tail)


def quality_pair(damaged):
    rows = []
    for y in range(96):
        pixels = bytearray()
        for x in range(256):
            level = (x + y) // 6  # dark diagonal gradient
            if damaged:
                level &= ~7
            rgb = (level,) * 3
            if y >= 64:
                rgb = (255, 0, 0) if x % 2 else (0, 0, 255)
                if damaged and x >= 248:
                    rgb = (128, 0, 128)
            pixels.extend(rgb)
        rows.append(bytes(pixels))
    return png(rows, color=2)


def segment(marker, data):
    return b"\xff" + marker + pack(">H", len(data) + 2) + data


def jpeg_cases(root, plain):
    for n in range(9):
        tiff = b"II*\0" + pack("<IHHHIII", 8, 1, 0x112, 3, 1, n, 0)
        app1 = segment(b"\xe1", b"Exif\0\0" + tiff)
        (root / f"orient-{n}.jpg").write_bytes(plain[:2] + app1 + plain[2:])
    bad = segment(b"\xe2", b"ICC_PROFILE\0\x01\x01bad")
    (root / "bad-icc.jpg").write_bytes(plain[:2] + bad + plain[2:])
    (root / "appended.jpg").write_bytes(plain * 2)
    (root / "truncated.jpg").write_bytes(plain[:-2])


def apng(poster):
    stream = header(4, 4) + chunk(b"acTL", pack(">II", 3, 2))
    seq = 0
    if poster:
        stream += chunk(b"IDAT", zlib.compress((b"\0" + b"\xff" * 16) * 4))
    for i, (den, disposal, blend) in enumerate([(24, 0, 0), (0, 2, 1), (7, 1, 0)]):
        size = 4 if i == 0 else 2
        controls = pack(">5IHHBB", seq, size, size, i, i, i + 1, den, disposal, blend)
        stream += chunk(b"fcTL", controls)
        seq += 1
        color = (b"\xff\0\0\xff", b"\0\xff\0\x80", b"\0\0\xff\xff")[i]
        data = zlib.compress((b"\0" + color * size) * size)
        if i == 0 and not poster:
            stream += chunk(b"IDAT", data)
        else:
            stream += chunk(b"fdAT", pack(">I", seq) + data)
            seq += 1
    return stream + chunk(b"IEND")


def gif(indices, loops=None):
    stream = b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xff\xff\xff"
    if loops is not None:
        stream += b"\x21\xff\x0bNETSCAPE2.0\x03\x01" + pack("<H", loops) + b"\0"
    for i, index in enumerate(indices):
        stream += b"!\xf9\x04" + pack("<BHBB", i << 2, i, 0, 0)
        stream += b",\0\0\0\0\x01\0\x01\0\0\x02\x02" + bytes(
            [0x44 | (index << 3), 1, 0]
        )
    return stream + b";"


def animations(root):
    (root / "fraction.png").write_bytes(apng(False))
    (root / "poster.png").write_bytes(apng(True))
    (root / "single.gif").write_bytes(gif([0]))
    (root / "identical.gif").write_bytes(gif([0, 0], 0))
    animated = gif([0, 1, 0, 1], 3)
    (root / "motion.mp4").write_bytes(animated)
    (root / "no-trailer.gif").write_bytes(animated[:-1])
    (root / "short-lzw.gif").write_bytes(animated[:-4])
    with tempfile.TemporaryDirectory() as scratch:
        a, b = Path(scratch) / "a.webp", Path(scratch) / "b.webp"
        for frame, sample in [(a, b"\xff\0\0\xff"), (b, b"\0\xff\0\x80")]:
            source = frame.with_suffix(".png")
            source.write_bytes(png([sample * 16] * 16))
            run("cwebp", "-quiet", "-lossless", source, "-o", frame)
        run(
            "avifenc",
            "-j",
            "1",
            "-s",
            "10",
            "-l",
            "--timescale",
            "1000",
            "--duration",
            "42",
            a.with_suffix(".png"),
            "--duration",
            "137",
            b.with_suffix(".png"),
            root / "alpha.avif",
        )
        for name in ["lossless", "mixed"]:
            if name == "mixed":
                run("cwebp", "-quiet", "-q", "75", a.with_suffix(".png"), "-o", a)
            run(
                "webpmux",
                "-frame",
                a,
                "+42+0+0+0-b",
                "-frame",
                b,
                "+137+0+0+1+b",
                "-loop",
                "3",
                "-o",
                root / f"{name}.webp",
            )


XMP = """<x:xmpmeta xmlns:x="adobe:ns:meta/">
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"
 xmlns:qa="urn:pemia:test" xmp:Rating="4" qa:Tag="合成"/>
</rdf:RDF></x:xmpmeta>"""


def metadata(root, jpeg):
    for name, encoding in [
        ("plain", "utf-8"),
        ("compound.jpg", "utf-8-sig"),
        ("wide", "utf-16"),
        ("wide-be", "utf-16-be"),
    ]:
        packet = (XMP.replace("\n", "\r\n") + " " * 257).encode(encoding)
        if name == "wide-be":
            packet = b"\xfe\xff" + packet
        (root / f"{name}.xmp").write_bytes(packet)
        (root / name).with_suffix(".jpg").write_bytes(jpeg)
    (root / "plain.AAE").write_bytes(b"<plist><dict/></plist>")
    (root / "plain.json").write_bytes(b"{}")
    for name, embedded in [
        ("same", XMP),
        ("equivalent", XMP + " "),
        ("conflict", XMP.replace('"4"', '"3"')),
    ]:
        app1 = segment(b"\xe1", b"http://ns.adobe.com/xap/1.0/\0" + embedded.encode())
        (root / f"{name}.jpg").write_bytes(jpeg[:2] + app1 + jpeg[2:])
        (root / f"{name}.xmp").write_bytes(XMP.encode())
    (root / "broken.xmp").write_bytes(b"<x:xmpmeta")
    (root / "ambiguous.xmp").write_bytes(XMP.encode())
    (root / "ambiguous.jpg").write_bytes(jpeg)
    (root / "ambiguous.png").write_bytes(quality_pair(False))


def build(root: Path):
    """Generate the corpus in an empty private folder."""
    if root.is_symlink() or any(root.iterdir()):
        raise ValueError("A new empty folder is required")
    missing = [
        tool
        for tool in (
            "magick", "cwebp", "webpmux", "ffmpeg", "cjxl", "avifenc", "avifdec",
            "heif-enc", "heif-convert", "ultrahdr_app",
        )
        if not shutil.which(tool)
    ]
    if missing:
        raise RuntimeError(f"Image corpus requires {', '.join(missing)}")
    root = root.resolve()
    png_cases(root)
    for problem in [False, True]:
        (root / ("loss.png" if problem else "control.png")).write_bytes(
            quality_pair(problem)
        )
    jpeg = run("magick", root / "control.png", "-strip", "jpeg:-")
    jpeg_cases(root, jpeg)
    run(
        "magick",
        root / "control.png",
        "-colorspace",
        "CMYK",
        "-strip",
        root / "cmyk.jpg",
    )
    run("magick", root / "control.png", root / "loss.png", "-strip", root / "two.tif")
    run(
        "magick",
        root / "control.png",
        "-strip",
        "-define",
        "quantum:format=floating-point",
        "-depth",
        "32",
        root / "float.tif",
    )
    run(
        "magick", root / "control.png", root / "loss.png", "-strip", root / "layers.psd"
    )
    run(
        "avifenc",
        "-j",
        "1",
        "-s",
        "10",
        "-l",
        root / "control.png",
        root / "static.avif",
    )
    run(
        "heif-enc", "-q", "60", root / "control.png", "-o", root / "compressed.heic"
    )
    with tempfile.TemporaryDirectory() as tmp:
        hdr = Path(tmp) / "hdr.raw"
        hdr.write_bytes(
            b"".join(pack("<I", (3 << 30) | (x * 16 * 0x100401)) for x in range(64))
            * 64
        )
        run(
            "ultrahdr_app",
            "-m",
            "0",
            "-p",
            hdr,
            "-w",
            "64",
            "-h",
            "64",
            "-a",
            "5",
            "-C",
            "2",
            "-t",
            "2",
            "-z",
            root / "gainmap.jpg",
        )
    animations(root)
    metadata(root, jpeg)
    run(
        "cjxl",
        root / "fraction.png",
        root / "timing.jxl",
        "-d",
        "0",
        "-e",
        "1",
        "--num_threads=1",
    )


RESOURCES = Path(
    os.environ.get(
        "PEMIA_TEST_RESOURCES",
        Path(__file__).resolve().parents[4] / "Pemia.app/Contents/Resources",
    )
).resolve()


def resource(name):
    return RESOURCES / (name + ".exe" if os.name == "nt" else name)


def decode(path, fmt):
    return run(
        "ffmpeg",
        "-v",
        "error",
        "-threads",
        "1",
        "-i",
        path,
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        fmt,
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-",
    )


@unittest.skipUnless(
    resource("drag_and_drop_processor").is_file() and shutil.which("exiftool"),
    "Staged launcher and ExifTool required",
)
class AdvancedPng(unittest.TestCase):
    def test_advanced_apng_repack_keeps_default_image_outside_playback(self):
        # An animation decoder only returns the two timed frames. Check the native
        # streams separately so 16-bit low bits and RGB at zero alpha are covered.
        def fixture(depth, poster, inset):
            def raster(pixel, size):
                return zlib.compress((b"\0" + pixel * size) * size, 0)

            data = header(64, 64, depth) + chunk(b"acTL", pack(">II", 2, 0))
            data += chunk(b"IDAT", raster(poster, 64))
            for i, pixel in enumerate([b"\xff\0\0\xff", b"\0\xff\0\xff"]):
                offset = inset if not i else 0
                size = 64 - offset
                if depth == 16:
                    pixel = b"".join(bytes([v, v]) for v in pixel)
                data += chunk(b"fcTL", pack(">5IHHBB", i * 2, size, size, offset, offset, 7, 100, 0, 0))
                data += chunk(b"fdAT", pack(">I", i * 2 + 1) + raster(pixel, size))
            return data + chunk(b"IEND")

        def streams(data):
            self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
            data = data[8:]
            result = []
            while data:
                n = int.from_bytes(data[:4], "big")
                tag, value = data[4:8], data[8:8 + n]
                self.assertEqual(data[:12 + n], chunk(tag, value))
                if tag in (b"IDAT", b"fdAT"):
                    prefix = 4 if tag == b"fdAT" else 0
                    value = value[:prefix] + zlib.decompress(value[prefix:])
                result.append((tag, value))
                data = data[12 + n:]
            return result

        inputs = {
            "same.png": fixture(8, b"\xff\0\0\xff", 0),
            "hidden.png": fixture(8, b"\x17\x44\xaa\0", 0),
            "sixteen.png": fixture(16, bytes.fromhex("fffe 0102 0203 ffff"), 0),
            "inset.png": fixture(8, b"\0\0\xff\xff", 5),
        }
        with tempfile.TemporaryDirectory() as temp, repair_database() as database:
            root = Path(temp)
            source, output = root / "input", root / "delivery"
            source.mkdir()
            for name, data in inputs.items():
                (source / name).write_bytes(data)
            run(
                resource("drag_and_drop_processor"), "--videos-only", "--gui-exploration=true",
                "--output", output, source,
                env=dict(PATH=os.environ["PATH"], HOME=temp, TMPDIR=temp, FROM_APP="1",
                         MFB_HOME_ROOT=str(root / "state"), MFB_LOG_DIR=str(root / "logs"),
                         MFB_PG_CONNSTR=database, PEMIA_DELIVERY_INTENT="local",
                         PEMIA_ADVANCED_ALLOW_LOSSY="1", PEMIA_ADVANCED_SPECIAL_MEDIA="1",
                         PEMIA_GPU_SEARCH="cpu", PEMIA_ADVANCED_EXCLUDE_REGULAR="1",
                         MODERN_FORMAT_ENABLE_IMAGE_QUALITY_HEURISTIC="false",
                         MODERN_FORMAT_DISABLE_QUALITY_DB="1"),
            )
            self.assertEqual({p.name for p in output.iterdir()}, set(inputs))
            for name, data in inputs.items():
                with self.subTest(name=name):
                    self.assertEqual((source / name).read_bytes(), data)
                    delivered = (output / name).read_bytes()
                    self.assertLess(len(delivered), len(data))
                    self.assertEqual(streams(delivered), streams(data))

    def test_advanced_png_keeps_independent_text_and_packet_fields(self):
        # Use literal rows without compression so the size gate can be proved independently.
        row = bytes([34, 52, 86]) * 192
        data = chunk(b"IDAT", zlib.compress((b"\0" + row) * 128, 0)) + chunk(b"IEND")
        cases = (
            ("caption", "<d:description>see dc:title</d:description>", "Title", "Card", "Title"),
            ("alias", "<d:title>Camera</d:title>", "Title", "Card", "TextTitleValue"),
            ("alias-reversed", "<d:title>Camera</d:title>", "Title", "Card", "TextTitleValue"),
            ("filetype", "<d:description>test</d:description>", "FileType", "sample", "TextFileTypeValue"),
        )
        with tempfile.TemporaryDirectory() as work, repair_database() as database:
            root = Path(work)
            src, out = root / "input", root / "delivery"
            src.mkdir()
            env = {
                "PATH": os.environ["PATH"], "HOME": work, "TMPDIR": work,
                "MFB_HOME_ROOT": str(root / "state"), "MFB_LOG_DIR": str(root / "logs"),
                "MFB_PG_CONNSTR": database, "FROM_APP": "1", "PEMIA_DELIVERY_INTENT": "local",
                "PEMIA_ADVANCED_ALLOW_LOSSY": "0", "PEMIA_ADVANCED_MERGE_XMP": "1",
            }
            for name, field, key, value, tag in cases:
                with self.subTest(case=name):
                    packet = (
                        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
                        'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
                        '<rdf:Description rdf:about="" xmlns:d="http://purl.org/dc/elements/1.1/">'
                        f'{field}</rdf:Description></rdf:RDF></x:xmpmeta>'
                    ).encode()
                    xmp = chunk(b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + packet)
                    text = chunk(b"tEXt", f"{key}\0{value}".encode())
                    fields = text + xmp if name == "alias-reversed" else xmp + text
                    png_bytes = header(192, 128, color=2) + fields + data
                    path = src / f"{name}.png"
                    path.write_bytes(png_bytes)
                    run(
                        resource("drag_and_drop_processor"), "--images-only",
                        "--gui-exploration=true", "--img-allow-database=false",
                        "--img-quality-heuristic=false", "--img-jxl-distance", "0",
                        "--output", out, path, env=env,
                    )
                    self.assertEqual(path.read_bytes(), png_bytes)
                    (delivery,) = [p for p in out.rglob("*") if p.stem == name and p.suffix.lower() == ".jxl"]
                    self.assertEqual(decode(delivery, "rgb24"), row * 128)
                    self.assertEqual(run("exiftool", "-s3", "-u", f"-{tag}", delivery).strip(), value.encode())
                    if name.startswith("alias"):
                        self.assertEqual(run("exiftool", "-s3", "-XMP-dc:Title", delivery).strip(), b"Camera")


class ImageCorpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name) / "cases"
        cls.root.mkdir()
        build(cls.root)
        cls.env = {
            "PATH": os.environ["PATH"],
            "HOME": tmp.name,
            "TMPDIR": tmp.name,
            "MFB_HOME_ROOT": str(Path(tmp.name) / "state"),
            "MFB_LOG_DIR": str(Path(tmp.name) / "logs"),
            "FROM_APP": "1",
        }

    def test_jpeg_reconstruction(self):
        for src in [
            *self.root.glob("orient-*.jpg"),
            self.root / "appended.jpg",
            self.root / "gainmap.jpg",
        ]:
            with self.subTest(name=src.name), tempfile.TemporaryDirectory() as tmp:
                jxl, dst = Path(tmp) / "encoded.jxl", Path(tmp) / "decoded.jpg"
                if src.stem.startswith("orient-"):
                    tag = run("exiftool", "-s3", "-n", "-Orientation", src)
                    self.assertEqual(tag.strip(), src.stem[-1].encode())
                run("cjxl", src, jxl, "--lossless_jpeg=1", "-e", "1", "--num_threads=1")
                run("djxl", jxl, dst, "--num_threads=1")
                self.assertEqual(src.read_bytes(), dst.read_bytes())

    def test_precision_and_patterns(self):
        for name, fmt, top_left in [
            ("rgba16.png", "rgba64be", "12344567789a0000"),
            ("gray16.png", "gray16be", "1234"),
            ("pq.png", "rgba64be", "12344567789a0000"),
        ]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                src = self.root / name
                jxl, dst = Path(tmp) / "encoded.jxl", Path(tmp) / name
                reference = decode(src, fmt)
                self.assertTrue(reference.startswith(bytes.fromhex(top_left)))
                run("cjxl", src, jxl, "-d", "0", "-e", "1", "--num_threads=1")
                run("djxl", jxl, dst, "--num_threads=1")
                self.assertEqual(reference, decode(dst, fmt))
                if name == "pq.png":
                    profile = run("jxlinfo", jxl)
                    self.assertIn(b"Rec.2100", profile)
                    self.assertIn(b"PQ", profile)
        for name in [
            "capture",
            "edit",
            "unknown",
            "duplicate-end",
            "range",
            "extra-image",
        ]:
            with self.subTest(name=name):
                original = (self.root / "rgba16.png").read_bytes()
                tailed = (self.root / f"{name}.png").read_bytes()
                self.assertTrue(
                    tailed.startswith(original) and any(tailed[len(original) :])
                )
        before = decode(self.root / "control.png", "rgb24")
        after = decode(self.root / "loss.png", "rgb24")
        self.assertGreater(len(set(before[:768])), len(set(after[:768])))
        self.assertEqual(before[-768:-24], after[-768:-24])
        self.assertNotEqual(before[-24:], after[-24:])
        self.assertEqual(
            run("magick", "identify", "-format", "%n", self.root / "two.tif"), b"22"
        )
        self.assertIn(
            b"32", run("exiftool", "-s3", "-BitsPerSample", self.root / "float.tif")
        )
        self.assertEqual(
            run("exiftool", "-s3", "-ColorComponents", self.root / "cmyk.jpg").strip(),
            b"4",
        )

    def test_hdr(self):
        info = json.loads(
            run(
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-of",
                "json",
                self.root / "pq.png",
            )
        )
        stream = info["streams"][0]
        self.assertEqual(stream["color_primaries"], "bt2020")
        self.assertEqual(stream["color_transfer"], "smpte2084")

    def test_static_codecs_produce_the_requested_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = self.root / "control.png"
            expected = decode(reference, "rgb24")
            self.assertEqual(len(expected), 256 * 96 * 3)
            for name, decoder, brand in [
                ("compressed.heic", "heif-convert", b"ftypheic"),
                ("static.avif", "avifdec", b"ftypavif"),
            ]:
                with self.subTest(name=name):
                    encoded = self.root / name
                    self.assertEqual(encoded.read_bytes()[4:12], brand)
                    decoded = Path(tmp) / (name + ".png")
                    run(decoder, encoded, decoded)
                    result = decoded.read_bytes()
                    self.assertTrue(result.startswith(b"\x89PNG\r\n\x1a\n"))
                    self.assertEqual(result[16:24], reference.read_bytes()[16:24])
                    if name == "static.avif":  # avifenc -l
                        self.assertEqual(decode(decoded, "rgb24"), expected)
            # A missing JP2 delegate can return zero and write PNG or PPM instead.
            jp2 = Path(tmp) / "sample.jp2"
            run("magick", reference, "-depth", "8", "-quality", "100", jp2)
            self.assertEqual(jp2.read_bytes()[:12], b"\0\0\0\x0cjP  \r\n\x87\n")
            self.assertEqual(decode(jp2, "rgb24"), expected)

    def test_gainmap(self):
        profile = run("ultrahdr_app", "-m", "1", "-P", "-j", self.root / "gainmap.jpg")
        self.assertIn(b"Ultra HDR Image: Yes", profile)

    def test_avif_alpha_and_delays(self):
        info = run("avifdec", "-j", "1", "--info", self.root / "alpha.avif").decode()
        self.assertRegex(info, r"Alpha\s*:\s*Not premultiplied")
        self.assertIn("1000 timescales per second", info)
        self.assertIn("2 frames", info)
        for delay in (42, 137):
            self.assertIn(f"({delay} timescales)", info)

    def test_animation_playback(self):
        for name in [
            "fraction.png",
            "poster.png",
            "motion.mp4",
            "identical.gif",
            "lossless.webp",
            "mixed.webp",
        ]:
            with self.subTest(name=name):
                file = self.root / name
                frames = (
                    decode(file, "rgba")
                    if name.endswith("png")
                    else run("magick", file, "-coalesce", "-depth", "8", "rgba:-")
                )
                if name.endswith("webp"):
                    self.assertEqual(len(frames), 2 * 16 * 16 * 4)
                    self.assertEqual(frames[:2], b"\xff\0")
                    self.assertEqual(frames[-4:-2], b"\x7f\x80")
                    self.assertEqual(frames[-1], 255)
                    info = run("webpmux", "-info", file).decode()
                    self.assertRegex(info, r"Loop Count\s*:\s*3")
                    self.assertRegex(info, r"42\s+none")
                    self.assertRegex(info, r"137\s+background")
                    self.assertEqual(b"VP8 " in file.read_bytes(), name == "mixed.webp")
                elif name.endswith("png"):
                    info = json.loads(
                        run(
                            "ffprobe",
                            "-v",
                            "error",
                            "-show_frames",
                            "-of",
                            "json",
                            file,
                        )
                    )
                    self.assertEqual(len(info["frames"]), 3)
                    # The first frame is red even with a white fallback poster. The
                    # second overlays green. Its disposal restores red before frame 3.
                    self.assertEqual(len(frames), 3 * 64)
                    self.assertEqual(frames[:4], b"\xff\0\0\xff")
                    self.assertEqual(frames[84:88], b"\x7f\x80\0\xff")
                    self.assertEqual(frames[148:152], frames[:4])
                    self.assertEqual(frames[-4:], b"\0\0\xff\xff")
                    self.assertAlmostEqual(
                        float(info["frames"][1]["pts_time"]), 1 / 24, places=4
                    )
                    self.assertAlmostEqual(
                        float(info["frames"][2]["pts_time"]), 1 / 24 + 0.02, places=4
                    )
                elif name == "identical.gif":
                    self.assertEqual(len(frames), 8)
                    self.assertEqual(frames[:4], frames[4:])
                else:
                    self.assertEqual(len(frames), 16)
                    self.assertNotEqual(frames[:4], frames[4:8])
                    self.assertEqual(
                        (self.root / "no-trailer.gif").read_bytes() + b";",
                        file.read_bytes(),
                    )

    def test_metadata_controls(self):
        for name in ["plain", "compound.jpg", "wide", "wide-be"]:
            packet = (self.root / f"{name}.xmp").read_bytes()
            self.assertEqual(
                ET.tostring(ET.fromstring(packet)), ET.tostring(ET.fromstring(XMP))
            )
        for name in ["same", "equivalent", "conflict"]:
            packet = run("exiftool", "-b", "-XMP", self.root / f"{name}.jpg")
            self.assertEqual(packet == XMP.encode(), name == "same")
            self.assertEqual(
                ET.tostring(ET.fromstring(packet)) == ET.tostring(ET.fromstring(XMP)),
                name != "conflict",
            )

    @unittest.skipUnless(resource("verify").is_file(), "Pemia verifier unavailable")
    def test_archive_health_never_pairs_a_still_with_a_same_named_movie(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "source", Path(tmp) / "target"
            (target / "a").mkdir(parents=True)
            (source / "a").mkdir(parents=True)
            (source / "b").mkdir()
            photo = target / "a/u.jpg"
            movie = source / "a/u.mov"
            photo.write_bytes((self.root / "orient-6.jpg").read_bytes())
            run(
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x48:r=4",
                "-frames:v", "4", "-c:v", "libx264", "-threads", "1", movie,
            )
            # The related album has a local stem match. Never search a different
            # album for a convenient byte match when the local file is incompatible.
            (source / "b/u.jpg").write_bytes(photo.read_bytes())
            (target / "a/v.mov").write_bytes(movie.read_bytes())
            (source / "a/v.jpg").write_bytes(photo.read_bytes())
            report = json.loads(run(
                resource("verify"), "--archive-health", target,
                "--archive-reference", source, env=self.env,
            ))
            self.assertEqual(report["counts"], {"insufficient": 2})
            for item in report["items"]:
                self.assertIn("no_reference", item["reasons"])
                self.assertIsNone(item["label"])

    @unittest.skipUnless(resource("verify").is_file(), "Pemia verifier unavailable")
    def test_product_archive_health(self):
        # Only the reference name changes between the first two JPEGs. The last
        # XMP packet is semantically equal but cannot be recovered byte-for-byte.
        cases = {
            "orient-6": ("orient-6.jpg", "verified", "byte_match"),
            "orient-2": ("orient-6.jpg", "mismatch", "jpeg_difference"),
            "gray16": ("gray16.png", "verified", "pixels_match"),
            "capture": ("rgba16.png", "insufficient", "metadata_unproven"),
            "control": ("loss.png", "insufficient", "lossy_review"),
            "ambiguous": ("ambiguous.jpg", "insufficient", "ambiguous_reference"),
            "same": ("same.jpg", "verified", "xmp_exact"),
            "conflict": ("conflict.jpg", "insufficient", "xmp_unproven"),
            "equivalent": ("equivalent.jpg", "insufficient", "xmp_unproven"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, (src, _, _) in cases.items():
                out = Path(tmp) / f"{name}.jxl"
                run(
                    "cjxl",
                    self.root / src,
                    out,
                    "-d",
                    "0",
                    "-e",
                    "1",
                    "--num_threads=1",
                )
            report = json.loads(
                run(
                    resource("verify"),
                    "--archive-health",
                    tmp,
                    "--archive-reference",
                    self.root,
                    env=self.env,
                )
            )
        items = sorted(report["items"], key=lambda row: row["index"])
        self.assertEqual(report["total"], len(cases))
        self.assertEqual(report["omitted"], 0)
        for name, item in zip(sorted(cases), items, strict=True):
            with self.subTest(name=name):
                _, status, reason = cases[name]
                self.assertIsNone(item["label"])
                self.assertEqual(item["status"], status)
                self.assertIn(reason, item["reasons"])

    @unittest.skipUnless(
        resource("merge_xmp").exists(), "Pemia XMP worker unavailable"
    )
    def test_product_sidecar_ownership(self):
        for name in ["plain", "compound.jpg", "ambiguous", "broken"]:
            with self.subTest(name=name):
                matches = int(name in ["plain", "compound.jpg"])
                result = run(
                    resource("merge_xmp"),
                    "--dry-run",
                    self.root / f"{name}.xmp",
                    env=self.env,
                    expect=1 - matches,
                )
                self.assertIn(f"planned: {matches}".encode(), result)
                self.assertIn(b"merged : 0", result)

    @unittest.skipUnless(
        resource("merge_xmp").exists() and shutil.which("exiftool"),
        "Pemia XMP worker and ExifTool required",
    )
    def test_xmp_keeps_depth_plane_and_distinct_format_namespaces(self):
        pixels = png([bytes(range(16)), bytes(reversed(range(16)))], color=0)
        depth = XMP.replace(
            'qa:Tag="合成"',
            'xmlns:GDepth="http://ns.google.com/photos/1.0/depthmap/" '
            'GDepth:Format="RangeInverse" GDepth:Near="0.1" GDepth:Far="18" '
            f'GDepth:Mime="image/png" GDepth:Data="{b64encode(pixels).decode()}"',
        )
        jpg = (self.root / "plain.jpg").read_bytes()
        app1 = segment(b"\xe1", b"http://ns.adobe.com/xap/1.0/\0" + depth.encode())
        for dc in ["", "image/jpeg"]:
            with self.subTest(dc=dc), tempfile.TemporaryDirectory() as tmp:
                media = Path(tmp) / "input.jpg"
                xmp = media.with_suffix(".xmp")
                media.write_bytes(jpg[:2] + app1 + jpg[2:])
                packet = XMP.replace('xmp:Rating="4"', 'xmp:Rating="2"')
                if dc:
                    packet = packet.replace(
                        'qa:Tag="合成"',
                        f'xmlns:dc="http://purl.org/dc/elements/1.1/" dc:format="{dc}"',
                    )
                xmp.write_text(packet)
                run(resource("merge_xmp"), xmp, env=self.env)
                self.assertFalse(xmp.exists())
                self.assertEqual(run("exiftool", "-b", "-XMP-GDepth:DepthImage", media), pixels)
                tags = json.loads(run("exiftool", "-j", "-G1", "-a", "-Format", "-Rating", media))[0]
                self.assertEqual(tags["XMP-GDepth:Format"], "RangeInverse")
                self.assertEqual(tags.get("XMP-dc:Format", ""), dc)
                self.assertEqual(tags["XMP-xmp:Rating"], 2)

                # A sidecar must not rewrite the meaning of the original depth plane.
                xmp.write_text(depth.replace("RangeInverse", "RangeLinear"))
                pair = media.read_bytes(), xmp.read_bytes()
                run(resource("merge_xmp"), xmp, env=self.env, expect=1)
                self.assertEqual((media.read_bytes(), xmp.read_bytes()), pair)

    @unittest.skipUnless(
        resource("drag_and_drop_processor").exists(), "Pemia launcher unavailable"
    )
    def test_regular_vid_repair_stays_in_scope(self):
        with tempfile.TemporaryDirectory() as work, repair_database() as database:
            source = Path(work) / "source"
            source.mkdir()
            valid = gif([0, 1], 3)
            (source / "partial.mp4").write_bytes(valid[:-1])
            (source / "normal.gif").write_bytes(valid)
            (source / "notes.txt").write_bytes(b"unrelated")
            run(
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=8:d=1",
                "-c:v", "libx264", source / "other.mp4",
            )
            output = Path(work) / "delivered"
            result = run(
                resource("drag_and_drop_processor"), "--videos-only", "--gui-exploration=false",
                "--output", output, source,
                env=dict(self.env, MFB_PG_CONNSTR=database,
                         PEMIA_REGULAR_VID_ONLY="1", PEMIA_ADVANCED_VID_REPAIR="1",
                         PEMIA_ADVANCED_ALLOW_LOSSY="0", PEMIA_DELIVERY_INTENT="local"),
            )
            self.assertIn(b'"regular_vid_only":true', result)
            self.assertEqual((output / "partial.gif").read_bytes(), valid)
            self.assertEqual((output / "normal.gif").read_bytes(), valid)
            self.assertEqual((source / "partial.mp4").read_bytes(), valid[:-1])
            self.assertFalse((output / "notes.txt").exists())
            self.assertFalse((output / "other.mp4").exists())

    @unittest.skipUnless(
        resource("drag_and_drop_processor").exists(), "Pemia launcher unavailable"
    )
    def test_advanced_vid_retains_readonly_pair_without_second_merge(self):
        with tempfile.TemporaryDirectory() as work, repair_database() as database:
            source, output = Path(work) / "input", Path(work) / "delivery"
            source.mkdir()
            movie = source / "clip.mp4"
            run(
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x240:r=8:d=1",
                "-c:v", "libx264", "-threads", "1", movie,
            )
            movie.with_suffix(".xmp").write_bytes(XMP.encode())
            originals = {p.name: p.read_bytes() for p in source.iterdir()}
            for p in source.iterdir():
                p.chmod(0o400)
            command = (
                resource("drag_and_drop_processor"), "--videos-only", "--gui-exploration=true",
                "--output",
            )
            env = dict(self.env, MFB_PG_CONNSTR=database, PEMIA_DELIVERY_INTENT="local",
                       PEMIA_ADVANCED_MERGE_XMP="1", PEMIA_ADVANCED_ALLOW_LOSSY="0",
                       PEMIA_ADVANCED_EXCLUDE_REGULAR="1", MFB_ERROR_MODE="log-and-continue")
            run(*command, output, source, env=env)
            for directory in (source, output):
                for name, data in originals.items():
                    self.assertEqual((directory / name).read_bytes(), data)
                    info = (directory / name).stat()
                    if os.name == "nt":
                        # chmod maps read-only files to 0444 on Windows.
                        import stat
                        self.assertTrue(info.st_file_attributes & stat.FILE_ATTRIBUTE_READONLY)
                        self.assertEqual(info.st_mode & 0o777, 0o444)
                    else:
                        self.assertEqual(info.st_mode & 0o777, 0o400)

            # An ambiguous first item must not suppress the next verified pair.
            mixed = Path(work) / "mixed"
            (source / "a.mp4").write_bytes(originals["clip.mp4"])
            (source / "a.xmp").write_bytes(XMP.encode())
            (source / "a.other").write_bytes(b"another possible owner")
            before = {p.name: p.read_bytes() for p in source.iterdir()}
            report = run(*command, mixed, source, env=env, expect=1)
            self.assertIn(b"[Summary] succeeded=0 failed=1 skipped=1", report)
            self.assertEqual(before, {p.name: p.read_bytes() for p in source.iterdir()})
            self.assertFalse((mixed / "a.mp4").exists())
            for name, data in originals.items():
                self.assertEqual((mixed / name).read_bytes(), data)

    @unittest.skipUnless(
        resource("drag_and_drop_processor").exists(), "Pemia launcher unavailable"
    )
    def test_product_image_and_video_ownership(self):
        def snapshot():
            return {f.name: f.read_bytes() for f in self.root.iterdir()}

        before = snapshot()
        report = json.loads(
            run(
                resource("drag_and_drop_processor"),
                "--plan-json",
                "--mode",
                "auto",
                self.root,
                env=self.env,
            )
        )
        self.assertTrue(report["read_only"])
        self.assertFalse(report["execution_started"])
        entries = {e["relative_path"]: e for e in report["plans"][0]["entries"]}
        self.assertEqual(before, snapshot())
        self.assertEqual(before.keys(), entries.keys())
        animated = {
            "motion.mp4",
            "fraction.png",
            "poster.png",
            "lossless.webp",
            "mixed.webp",
            "alpha.avif",
            "timing.jxl",
        }
        for name, entry in entries.items():
            with self.subTest(name=name):
                if name.endswith(".xmp"):
                    self.assertEqual(entry["route"], "sidecar")
                    self.assertEqual(
                        entry["xmp_xml"],
                        "rejected" if name == "broken.xmp" else "checked",
                    )
                elif name in {"short-lzw.gif", "no-trailer.gif"}:
                    self.assertEqual(entry["action"], "retain")
                    self.assertEqual(entry["reason"], "gif_incomplete")
                elif name in {"plain.AAE", "plain.json"}:
                    self.assertEqual(entry["route"], "copy_only")
                else:
                    self.assertEqual(
                        entry["route"], "video" if name in animated else "image"
                    )


if __name__ == "__main__":
    unittest.main()
