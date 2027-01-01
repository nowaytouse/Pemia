

## MFB native AppKit design verification

For macOS Swift/AppKit GUI changes, use `$mfb-appkit-design-qa` when available. Otherwise consult `$apple-design` if available. Prefer Apple's native controls and accessibility behavior. With or without these skills, verify the actual AppKit interface, keyboard navigation, and accessibility, and inspect real screenshots in light and dark appearances. Browser previews cannot replace native checks.

## Private code index and QA

A private index may be available at `${XDG_STATE_HOME:-~/.local/state}/project-indexes/<checkout-basename>/latest.json`. Verify its full Git HEAD and timestamp before use; rebuild from current committed source when stale. Keep index output private and uncommitted. Use synthetic fixtures for privacy and QA; exclude vaults, logs, and real dumps.

## macOS App builds

Use the current `smart-build` on PATH for local App builds, subject to `minimum_smart_build` in SmartBuild.toml. Only release automation installs the exact revision in `.github/smart-build-revision`. Run from the Pemia root and verify the installed bundle with the same executable using `--check --installed "$PWD/Pemia.app"`. Keep bundle assembly, signing, verification, and publication in Smart Build. A direct Cargo build verifies Rust compilation only.

## Commit attribution

When Codex contributes to a change, include `Co-authored-by: Codex <267193182+codex@users.noreply.github.com>` once in the commit trailers. Omit it for changes made without Codex. Preserve existing authors and co-authors.
