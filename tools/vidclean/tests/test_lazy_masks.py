from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from vidclean.probe import VideoInfo
from vidclean.v4.pill_v4 import LazyFrameMasks, _SideAwareLazyMasks, _cache_signature


class LazyFrameMasksTests(unittest.TestCase):
    def test_compact_template_is_clipped_and_mapping_compatible(self) -> None:
        template = np.full((5, 6), 255, np.uint8)
        masks = LazyFrameMasks(10, 12, {4: (-2, -3), 9: (10, 8)}, template)
        self.assertEqual(len(masks), 2)
        self.assertEqual(set(masks), {4, 9})
        self.assertEqual(int(masks[4].sum()), 2 * 4 * 255)
        self.assertEqual(int(masks[9].sum()), 2 * 2 * 255)
        self.assertEqual(masks.resident_bytes, template.nbytes)

    def test_side_templates_are_selected_lazily(self) -> None:
        masks = _SideAwareLazyMasks(
            8,
            10,
            {"pill_side": ["L", "R", "L"]},
            {"L": np.ones((2, 3), np.uint8), "R": np.ones((1, 4), np.uint8)},
            {0: (0, 0), 1: (1, 2), 2: (9, 7)},
        )
        self.assertEqual(int(masks[0].sum()), 6)
        self.assertEqual(int(masks[1].sum()), 4)
        self.assertEqual(int(masks[2].sum()), 1)
        self.assertLess(masks.resident_bytes, 8 * 10 * 3)

    def test_cache_signature_changes_when_source_changes(self) -> None:
        info = VideoInfo(
            path=Path("input.mp4"),
            codec_name="h264",
            width=12,
            height=8,
            fps=24.0,
            r_frame_rate="24/1",
            duration=1.0,
            bit_rate=None,
            pix_fmt="bgr24",
            color_space="bt709",
            color_transfer=None,
            color_primaries=None,
            color_range="tv",
            has_audio=False,
            audio_codec=None,
        )
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "input.mp4"
            path.write_bytes(b"a")
            first = _cache_signature(path, info)
            path.write_bytes(b"changed")
            self.assertNotEqual(first, _cache_signature(path, info))


if __name__ == "__main__":
    unittest.main()
