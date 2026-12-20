"""Check the release version contract without building native artifacts."""

import plistlib
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
VERSION = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"]["package"][
    "version"
]
PACKAGES = {
    "foundation": ROOT / "crates/foundation/Cargo.toml",
    "img": ROOT / "crates/img/Cargo.toml",
    "vid": ROOT / "crates/vid/Cargo.toml",
    "dev": ROOT / "crates/dev/Cargo.toml",
}

for name, path in PACKAGES.items():
    package = tomllib.loads(path.read_text())["package"]
    assert package.get("version") == {"workspace": True}, (
        f"{name} must inherit workspace version"
    )

lock_packages = tomllib.loads((ROOT / "Cargo.lock").read_text())["package"]
for name in PACKAGES:
    locked = [package for package in lock_packages if package["name"] == name]
    assert len(locked) == 1 and locked[0]["version"] == VERSION, (
        f"{name} lock version differs from {VERSION}"
    )

revision = (ROOT / ".github" / "smart-build-revision").read_text().strip()
assert re.fullmatch(r"[0-9a-f]{40}", revision), (
    "The release builder must specify a full Git commit"
)
recipe = tomllib.loads((ROOT / "SmartBuild.toml").read_text())
assert re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", recipe["minimum_smart_build"])
app = recipe["app"]
mac = app["macos"]
host = plistlib.loads((ROOT / mac["plist"]).read_bytes())
assert host["CFBundleIdentifier"] == app["identifier"]
assert host["CFBundleExecutable"] == app["name"]
assert set(host["CFBundleLocalizations"]) == set(mac["catalogs"])
assert mac["cargo_version"] and mac["require_localized_info"]
assert (
    mac["minimum_system"]
    == tomllib.loads((ROOT / ".cargo/config.toml").read_text())["env"][
        "MACOSX_DEPLOYMENT_TARGET"
    ]
)
assert mac["helpers"], "Photos import helper missing from app recipe"

for target in [mac, *mac["helpers"]]:
    path = ROOT / target["plist"]
    plist = plistlib.loads(path.read_bytes())
    assert plist.get("NSPhotoLibraryUsageDescription"), (
        f"Missing Photos usage description in {path.name}"
    )
    assert mac["revision_key"] in plist, f"Missing build revision field in {path.name}"
    for key in ("CFBundleShortVersionString", "CFBundleVersion"):
        assert plist.get(key) == "$(MFB_VERSION)", (
            f"{path.name} {key} must be stamped by smart-build"
        )

print(f"Version contract OK: {VERSION}")
