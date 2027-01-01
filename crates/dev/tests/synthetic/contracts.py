"""Opt-in product checks that share the Rust suite's private synthetic fixtures."""

import os
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
# Each selector must reach at least one Rust test. Renames must not silently
# drop coverage. Use only fixtures with local storage and simulated Photos.
CUSTODY = [
    "png_profile_crc_repair_needs_both_checksums",
    "gif_repair_",
    "gif_recovery_submits",
    "aac_recovery_submits",
    "aac_recovery_keeps_exact",
    "aac_recovery_refuses",
    "gif_xmp_cleanup_",
    "photos_resume_query_errors",
    "photos_resume_reconciles_uncheckpointed",
    "photos_resume_reverifies_persisted",
    "photos_import_normal_mode_continues",
    "photos_album_match_rejects",
    "observed_xmp_cleanup_rejects",
    "tier2_cleanup_uses_the_submitted",
    "tier2_delete_gate_",
    "delete_gate_preserves_xmp_changed",
    "delete_gate_requires_a_fresh",
    "delete_gate_rejects_aliased",
    "checkpointed_import_preflight_rejects",
    "photos_import_preflight_rejects",
    "photos_import_result_rejects",
    "tier2_applescript_checkpoints",
    "tier2_submission_write_failure",
]

PLAYBACK = [
    "spatial_retry",
    "ssim_calculator::temporal::tests",
    "video_explorer::precheck::tests",
    "vp8_needs_the_entire_track",
    "measured_finalists",
    "oversize_probe_does_not_force",
    "standalone_features_match_default",
    "apng_repack_",
    "vp8_decoded_color_survives",
    "synthetic_native_ramp",
    "paired_cambi_does",
    "paired_metrics_match_vfr_by_frame_index",
    "cambi_rejects_inconsistent_pooled_scores_beyond_rounding",
    "gif_transport_",
    "gif_motion_cleanup",
    "mov_transport_keeps",
    "photos_quarantine_native_probe",
    "special_media_multiview",
    "special_media_flat_video",
    "special_media_video_timing",
    "contract_hdr10_plus",
    "live_metadata_outside",
    "parse_video_stream_fields_gif_native",
    "parse_video_stream_fields_apng_native",
    "parse_video_stream_fields_webp_zero",
    "psd_original_and_xmp",
    "true_jpeg_",
]


@unittest.skipUnless(
    os.environ.get("PEMIA_SYNTHETIC_RUST") == "1",
    "Set PEMIA_SYNTHETIC_RUST=1 on the macOS QA host to include Rust media tests",
)
class ProductContracts(unittest.TestCase):
    def check_group(self, selectors):
        result = subprocess.run(
            [
                "cargo",
                "test",
                "--locked",
                "-p",
                "foundation",
                "--lib",
                "--",
                "--include-ignored",
                "--test-threads=1",
                "--format=pretty",
                *selectors,
            ],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            text=True,
            errors="replace",
            check=False,
        )
        names = re.findall(r"^test ([\w:]+) \.\.\. ", result.stdout, re.MULTILINE)
        summary = re.search(r"^test result: .*", result.stdout, re.MULTILINE)
        if summary:
            print(summary[0])
        if result.returncode:
            failed = re.findall(r"^    ([\w:]+)$", result.stdout, re.MULTILINE)
            self.fail(
                f"Rust tests failed ({result.returncode}). Check {failed or selectors}"
            )
        self.assertIsNotNone(summary)
        for selector in selectors:
            self.assertTrue(any(selector in name for name in names), selector)

    def test_recovery_and_custody(self):
        self.check_group(CUSTODY)

    def test_timing_and_quality(self):
        self.check_group(PLAYBACK)


if __name__ == "__main__":
    unittest.main()
