"""Unit tests for v3 zero-API Antigravity-native watermark removal modules."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vidclean.agent_bridge import (  # noqa: E402
    draw_norm_grid,
    generate_sheets,
    parse_detection_item,
    parse_frame_list,
    parse_roi_xywh,
    parse_shots_spec,
)
from vidclean.bumper import _yg_mask, plan_outside_in_chunks  # noqa: E402
from vidclean.vlm_audit import AuditDefect  # noqa: E402
from vidclean.vlm_detect import BrandDetection  # noqa: E402


def _make_synthetic_video(path: Path, frames: int = 32, w: int = 320, h: int = 180, fps: int = 16) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
    for i in range(frames):
        img = np.full((h, w, 3), 40 + (i * 4) % 120, dtype=np.uint8)
        # Draw bright yellow circle simulating a moving logo
        cx = 60 + (i * 6) % (w - 120)
        cv2.circle(img, (cx, h // 2), 18, (0, 235, 255), -1)
        vw.write(img)
    vw.release()
    return path


class TestV3ZeroApi(unittest.TestCase):
    def test_parse_specs(self) -> None:
        self.assertEqual(parse_shots_spec("100:200, 10:50"), [(10, 50), (100, 200)])
        self.assertEqual(parse_frame_list("5, 12,5, 99"), [5, 12, 99])
        self.assertEqual(parse_roi_xywh("10,20,100,50"), (10, 20, 110, 70))
        with self.assertRaises(ValueError):
            parse_shots_spec("200:100")

    def test_parse_detection_box_norm_and_px(self) -> None:
        d1 = parse_detection_item(
            {"box_2d": [250, 500, 750, 1000], "category": "door", "has_foreground_hand_or_head": True, "label": "logo"},
            w=1920,
            h=1080,
        )
        self.assertEqual(d1.box_px, (960, 270, 1920, 810))
        self.assertEqual(d1.category, "door")
        self.assertTrue(d1.has_foreground_hand_or_head)

        d2 = parse_detection_item({"box_px": [-5, 10, 2500, 500], "category": "unknown_cat"}, w=1920, h=1080)
        self.assertEqual(d2.box_px, (0, 10, 1920, 500))
        self.assertEqual(d2.category, "floating")

    def test_draw_norm_grid_preserves_shape_and_marks_image(self) -> None:
        blank = np.zeros((360, 640, 3), dtype=np.uint8)
        gridded = draw_norm_grid(blank, step=100)
        self.assertEqual(gridded.shape, blank.shape)
        self.assertGreater(int(gridded.sum()), 0)

    def test_generate_sheets_all_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vid = _make_synthetic_video(root / "synth.mp4", frames=32)

            disc = generate_sheets(vid, root / "disc", mode="discover", shots=[(0, 16), (16, 32)], cols=2)
            self.assertEqual(disc["mode"], "discover")
            self.assertTrue(Path(disc["manifest_path"]).exists())
            self.assertGreaterEqual(len(disc["sheets"]), 1)
            self.assertTrue(Path(disc["sheets"][0]["path"]).exists())

            anch = generate_sheets(vid, root / "anch", mode="anchors", shots=[(0, 16)], stride=8, grid=True)
            self.assertEqual(anch["mode"], "anchors")
            self.assertGreaterEqual(len(anch["anchors"]), 3)
            self.assertTrue(Path(anch["anchors"][0]["path"]).exists())

            aud = generate_sheets(vid, root / "aud", mode="audit", fps_sample=2.0, cols=2, extra_frames=[7])
            self.assertEqual(aud["mode"], "audit")
            frames_seen = {t["frame"] for sh in aud["sheets"] for t in sh["tiles"]}
            self.assertIn(7, frames_seen)
            mdata = json.loads(Path(aud["manifest_path"]).read_text(encoding="utf-8"))
            self.assertEqual(mdata["total_frames"], 32)

    def test_bumper_helpers_and_dataclasses(self) -> None:
        chunks = plan_outside_in_chunks(list(range(4, 24)), total_len=30, max_chunk=12)
        self.assertTrue(chunks)
        covered = set()
        for a, b in chunks:
            self.assertLessEqual(b - a, 12)
            covered.update(range(a, b))
        self.assertTrue(set(range(4, 24)).issubset(covered))

        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[20:50, 20:50] = (0, 235, 255)  # yellow BGR
        self.assertGreater(int(cv2.countNonZero(_yg_mask(img))), 500)

        bd = BrandDetection(box_px=(1, 2, 30, 40), category="wall", has_foreground_hand_or_head=False, label="halo")
        ad = AuditDefect(frame=12, time_s=0.4, box_px=bd.box_px, category=bd.category, label=bd.label)
        self.assertEqual(ad.frame, 12)


if __name__ == "__main__":
    unittest.main()
