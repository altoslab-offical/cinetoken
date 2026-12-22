"""Unit tests for Astra 6.3 V5.4d acceptance guardrails in gates.py and delivery.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vidclean.cli import build_parser
from vidclean.probe import VideoInfo
from vidclean.v4 import delivery, gates


def _fake_info(w: int = 160, h: int = 120, n: int = 10) -> VideoInfo:
    return VideoInfo(
        path=Path("fake.mp4"),
        width=w,
        height=h,
        fps=24.0,
        r_frame_rate="24/1",
        duration=n / 24.0,
        codec_name="h264",
        pix_fmt="yuv420p",
        bit_rate=1_000_000,
        has_audio=False,
        audio_codec=None,
        color_space="smpte170m",
        color_primaries=None,
        color_transfer=None,
        color_range="tv",
    )


class TestAstraGates(unittest.TestCase):
    def test_ocr_positive_control_fails_closed_on_empty(self) -> None:
        with patch("vidclean.brand_ocr.ocr_frame", return_value=[]):
            ctrl = gates.verify_ocr_positive_control()
            self.assertFalse(ctrl["passed"])
            self.assertEqual(ctrl["error"], "OCR_POSITIVE_CONTROL_EMPTY")

            rep = gates.gate_ocr(Path("dummy.mp4"), _fake_info(), Path("out.jpg"))
            self.assertFalse(rep["passed"])
            self.assertEqual(rep["error"], "OCR_POSITIVE_CONTROL_EMPTY")

    def test_ocr_positive_control_passes_on_detected_text(self) -> None:
        with patch("vidclean.brand_ocr.ocr_frame", return_value=[("TEST 2026 HELLO", 0.9, (10, 10, 200, 40))]):
            ctrl = gates.verify_ocr_positive_control()
            self.assertTrue(ctrl["passed"])
            self.assertIsNone(ctrl["error"])

    def test_audit_temporal_seams_catches_boundary_jump_and_pingpong(self) -> None:
        info = _fake_info(64, 48, 8)
        smooth = {t: np.full((48, 64, 3), 100, np.uint8) for t in range(8)}
        bad = {t: np.full((48, 64, 3), 100, np.uint8) for t in range(8)}
        # Boundary jump right at span start=2 (100 -> 40)
        bad[2] = np.full((48, 64, 3), 40, np.uint8)
        # 3-frame ping-pong inside span at t=4 (40 -> 130 -> 40)
        bad[3] = np.full((48, 64, 3), 100, np.uint8)
        bad[4] = np.full((48, 64, 3), 150, np.uint8)
        bad[5] = np.full((48, 64, 3), 90, np.uint8)

        plan = [{"start": 2, "end": 6, "box": [0, 0, 64, 48]}]
        with patch("vidclean.v4.delivery.read_frames", side_effect=[smooth, bad]):
            res = delivery.audit_temporal_seams(Path("src.mp4"), Path("dst.mp4"), info, plan)
        self.assertFalse(res["passed"])
        kinds = {f["kind"] for f in res["flags"]}
        self.assertIn("boundary_jump", kinds)
        self.assertIn("pingpong_flicker", kinds)

    def test_audit_temporal_seams_passes_smooth_frames(self) -> None:
        info = _fake_info(64, 48, 6)
        src = {t: np.full((48, 64, 3), 100 + t * 2, np.uint8) for t in range(6)}
        dst = {t: np.full((48, 64, 3), 100 + t * 2, np.uint8) for t in range(6)}
        plan = [{"start": 1, "end": 4, "box": [0, 0, 64, 48]}]
        with patch("vidclean.v4.delivery.read_frames", side_effect=[src, dst]):
            res = delivery.audit_temporal_seams(Path("src.mp4"), Path("dst.mp4"), info, plan)
        self.assertTrue(res["passed"])
        self.assertEqual(res["flags"], [])

    def test_export_native_1to1_strip_preserves_exact_dimensions(self) -> None:
        import cv2

        info = _fake_info(120, 80, 4)
        src = {t: np.full((80, 120, 3), 80, np.uint8) for t in (1, 2, 3)}
        dst = {t: np.full((80, 120, 3), 120, np.uint8) for t in (1, 2, 3)}
        with tempfile.TemporaryDirectory() as td:
            out_jpg = Path(td) / "strip_1to1.jpg"
            with patch("vidclean.v4.delivery.read_frames", side_effect=[src, dst]):
                meta = delivery.export_native_1to1_strip(
                    Path("s.mp4"), Path("d.mp4"), info, [1, 2, 3], (10, 10, 70, 50), out_jpg
                )
            self.assertTrue(meta["native_1to1"])
            # Box width=60 x 2 panels = 120, box height=40 x 3 frames = 120
            self.assertEqual(meta["size"], [120, 120])
            img = cv2.imread(str(out_jpg))
            self.assertEqual(img.shape[:2], (120, 120))

    def test_cli_parses_verify_delivery(self) -> None:
        parser = build_parser()
        args = parser.parse_args(
            ["verify-delivery", "in.mp4", "out.mp4", "--out-dir", "qa", "--plan", "plan.json", "--json"]
        )
        self.assertEqual(args.cmd, "verify-delivery")
        self.assertEqual(args.ocr_step, 3)
        self.assertTrue(args.json)


if __name__ == "__main__":
    unittest.main()
