# Synthetic JPEG Reconstruction Fixtures

The three `synthetic_progressive_*.jpg.fixture` files contain only a generated
19-by-21 solid-color image (`#4a7fbc`), not user media or external image content.

They were created with libjpeg-turbo `cjpeg` 3.2.1, quality 90, progressive scans,
and the following explicit sampling factors:

| Fixture | Sampling factors |
| --- | --- |
| `synthetic_progressive_420.jpg.fixture` | `2x2,1x1,1x1` |
| `synthetic_progressive_422.jpg.fixture` | `2x1,1x1,1x1` |
| `synthetic_progressive_440.jpg.fixture` | `1x2,1x1,1x1` |

The non-aligned dimensions exercise partial edge MCUs. Tests encode each known
JPEG into reversible JXL using the existing native encoder, then require the
independent reconstruction to match every original JPEG byte. No external
encoder executable is required when running these tests.

The 4:2:0 fixture reproduces the pre-fix `jxl-jbr` coefficient-subgrid panic in
the production restoration preflight. The horizontal-only and vertical-only
subsampling fixtures cover both sampling denominators without private pixels.

## ISO-only Ultra HDR / flattened AVIF

`iso_only_ultrahdr.jpg.fixture` is a 16×16 synthetic two-image MPF JPEG,
generated with libultrahdr 2.0.2 on arm64 macOS. It has ISO 21496-1 gain-map
metadata with distinct RGB gain parameters and no Adobe XMP metadata.
`iso_only_flattened.avif.fixture` was generated from that source by libavif
1.4.2 (`avifenc -q 100 --qgain-map 100`). The encoder exited successfully,
but `avifdec --info` independently reported `Gain map : Absent`. These
fixtures require no optional external tool or network in the Rust regression.

The synthetic inputs can be regenerated in an empty directory with Python 3:

```python
import struct
for path, fmt, sample in [
    ("hdr.raw", "<4e", lambda x, y: (0.2+x/8, 0.25+y/10, 0.35+(x+y)/16, 1)),
    ("sdr.raw", "4B", lambda x, y: (32+x*7, 45+y*6, 60+(x+y)*3, 255)),
]:
    with open(path, "wb") as out:
        for y in range(16):
            for x in range(16):
                out.write(struct.pack(fmt, *sample(x, y)))
```

```sh
ultrahdr_app -m 0 -p hdr.raw -y sdr.raw -w 16 -h 16 -a 4 -t 0 -C 0 -c 0 -M 1 -z iso_only_ultrahdr.jpg
avifenc -q 100 --qgain-map 100 iso_only_ultrahdr.jpg iso_only_flattened.avif
```

SHA-256 of the checked fixtures:

- JPEG: `ae833a75c39a66f340f295dab5fe50f9b703a78bc6195b3196abb1da460c6acc`
- AVIF: `0ce9dee9315300a9b4b9e9e3734edb73ed6445b2ea4550917d4d4d10e29f5bc8`

A future upstream encoder may support this source correctly; do not replace
the flattened regression fixture with a gain-map-bearing candidate.
