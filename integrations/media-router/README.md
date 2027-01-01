# Media Router integration

This isolated AGPL-3.0-or-later component contains the Media Router JPEG and animation implementations and their tests, copied from Media Router commit 9a0732e0120e149e67fb24edce06bb88635608ef. The original project copyright and license are retained in LICENSE.

Use the [same Smart Build installation as Pemia](../../README.md#building-on-macos). From the repository root, run `"$SB" integrations/media-router`. For a macOS worker use `PATH="$(dirname "$SB"):$PATH" ARCHS=arm64 bash integrations/media-router/build-macos.sh <destination>`. The executable is an internal, version-coupled host interface, not a general user CLI. Invoke it as `pemia-media-router OPERATION INPUT [OUTPUT]`; success returns JSON on stdout and exit code 0, and failure returns a nonzero exit status. Operations: `jpeg-convert`, `jpeg-verify`, `inspect-ugoira`, `has-ugoira`, `gif`, `exact-gif`, `apng`, `pack-ugoira`, `restore-ugoira`. It never deletes the input. Outputs use the existing no-clobber and validation contracts.

Real-time optimization is frozen. Requests to `jpeg-optimize` and `animation-optimize` return exit code 2 and `{"error":"realtime_frozen"}` before opening the media. Explicit conversion, verification and Ugoira restoration remain available. JPEG reconstruction is internal to verification. The worker rejects `jpeg-restore`.
