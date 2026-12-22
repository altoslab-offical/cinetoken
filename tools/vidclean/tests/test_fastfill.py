import unittest

import cv2
import numpy as np

from vidclean.v4.fill import fill_masked


class _CountPP:
    def __init__(self):
        self.calls = 0

    def inpaint_clip(self, crops, masks, **_kwargs):
        self.calls += 1
        return [np.full_like(c, 200) for c in crops]


def _fixed_frames(n=12, moving=False):
    base = np.zeros((80, 120, 3), dtype=np.uint8)
    base[:, :, 0] = np.arange(120, dtype=np.uint8)[None, :]
    base[:, :, 1] = 80
    frames = {}
    masks = {}
    for t in range(n):
        fr = np.roll(base, t * 6 if moving else 0, axis=1)
        mask = np.zeros((80, 120), dtype=np.uint8)
        mask[28:48, 48:72] = 255
        # The source watermark is present in every frame, so no clean donor
        # exists. The test exercises one ProPainter seed plus cache reuse.
        fr[mask > 0] = (0, 255, 255)
        frames[t] = fr
        masks[t] = mask
    return frames, masks, base


class FastFillTests(unittest.TestCase):
    def test_static_fixed_overlay_reuses_one_temporal_seed(self):
        frames, masks, _ = _fixed_frames()
        pp = _CountPP()
        stats = {}
        fill_masked(pp, frames, masks, set(), chunk=3, ctx=2, feather=1.0, stats=stats)
        self.assertEqual(pp.calls, 1)
        self.assertGreaterEqual(stats["static_reuse_chunks"], 3)
        self.assertEqual(stats["static_reuse_seeds"], 1)
        self.assertEqual(stats["propainter_chunks"], 1)

    def test_motion_rejects_static_reuse(self):
        frames, masks, _ = _fixed_frames(moving=True)
        pp = _CountPP()
        stats = {}
        fill_masked(pp, frames, masks, set(), chunk=3, ctx=2, feather=1.0, stats=stats)
        self.assertEqual(stats["static_reuse_chunks"], 0)

    def test_cut_does_not_share_cached_patch(self):
        frames, masks, _ = _fixed_frames()
        pp = _CountPP()
        stats = {}
        fill_masked(pp, frames, masks, {6}, chunk=3, ctx=2, feather=1.0, stats=stats)
        self.assertGreaterEqual(pp.calls, 2)
        self.assertGreaterEqual(stats["static_reuse_seeds"], 2)

    def test_fast_path_keeps_pixels_outside_mask_unchanged(self):
        frames, masks, base = _fixed_frames()
        before = {t: fr.copy() for t, fr in frames.items()}
        fill_masked(_CountPP(), frames, masks, set(), chunk=4, ctx=2, feather=1.0)
        outside = cv2.erode((masks[0] == 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for t, fr in frames.items():
            self.assertTrue(np.array_equal(fr[outside], before[t][outside]))


if __name__ == "__main__":
    unittest.main()
