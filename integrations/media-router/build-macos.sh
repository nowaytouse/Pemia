#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:?Pass the destination binary path}
ARCHS=${ARCHS:-"arm64 x86_64"}
if [[ "$OUT" != /* ]]; then OUT="$PWD/$OUT"; fi
if [[ -L "$OUT" || ( -e "$OUT" && ! -f "$OUT" ) ]]; then
  echo "Expected a regular file destination" >&2
  exit 2
fi
inputs=()
targets=()
read -r -a architectures <<< "${ARCHS//$'\n'/ }"
for arch in "${architectures[@]}"; do
  case "$arch" in
    arm64) triple=aarch64-apple-darwin; minimum=11.0 ;;
    x86_64) triple=x86_64-apple-darwin; minimum=10.15.7 ;;
    *) echo "unsupported architecture: $arch" >&2; exit 2 ;;
  esac
  MACOSX_DEPLOYMENT_TARGET=$minimum CARGO_TARGET_DIR="$HERE/target" \
    smart-build "$HERE" --config "$HERE/SmartBuild.toml" --target "$triple"
  inputs+=("$HERE/target/$triple/release/pemia-media-router")
  targets+=("$triple")
done
candidate=$(mktemp "$OUT.XXXXXXXX")
trap 'rm -f "$candidate"' EXIT
if [ ${#inputs[@]} -gt 1 ]; then
  lipo -create "${inputs[@]}" -output "$candidate"
else
  install -m 755 "${inputs[0]}" "$candidate"
fi
chmod 755 "$candidate"
for triple in "${targets[@]}"; do
  smart-build "$HERE" --verify-binary "$candidate" --target "$triple"
done
mv -f "$candidate" "$OUT"
shasum -a 256 "$OUT"
