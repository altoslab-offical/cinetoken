import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vidclean.probe import VideoInfo
from vidclean.v4.repair import RepairError, repair_windows, validate_patches


class _FakePP:
    def __init__(self):
        self.calls = 0

    def inpaint_clip(self, crops, masks, **_kwargs):
        self.calls += 1
        return [np.full_like(c, 180) for c in crops]


def _make_stage(path: Path, n=12, w=32, h=24):
    frames = []
    for t in range(n):
        fr = np.full((h, w, 3), 40 + t, dtype=np.uint8)
        fr[:, :, 1] = 80
        frames.append(fr)
    raw = b"".join(x.tobytes() for x in frames)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        "24",
        "-i",
        "pipe:0",
        "-c:v",
        "ffv1",
        "-g",
        "1",
        "-pix_fmt",
        "bgr0",
        str(path),
    ]
    subprocess.run(cmd, input=raw, check=True)
    info = VideoInfo(path, "ffv1", w, h, 24.0, "24/1", n / 24.0, None, "bgr0", None, None, None, None, False, None)
    return info


class RepairTests(unittest.TestCase):
    def _masks(self, n=12, w=32, h=24, x=10):
        m = np.zeros((h, w), np.uint8)
        m[8:14, x : x + 6] = 255
        return {t: m.copy() for t in range(n)}

    def test_reads_windows_and_hits_cache(self):
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td) / "stage.mkv"
            info = _make_stage(stage)
            masks = self._masks()
            pp = _FakePP()
            first = repair_windows(pp, stage, info, masks, set(), Path(td) / "cache", context=2, chunk=4)
            calls = pp.calls
            second = repair_windows(pp, stage, info, masks, set(), Path(td) / "cache", context=2, chunk=4)
            self.assertEqual(set(first), set(masks))
            self.assertEqual(first.keys(), second.keys())
            self.assertEqual(pp.calls, calls)

    def test_mask_change_invalidates_cache_and_validation_reports(self):
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td) / "stage.mkv"
            info = _make_stage(stage)
            pp = _FakePP()
            masks = self._masks()
            patches = repair_windows(pp, stage, info, masks, set(), Path(td) / "cache", context=2, chunk=6)
            changed = self._masks(x=14)
            repair_windows(pp, stage, info, changed, set(), Path(td) / "cache", context=2, chunk=6)
            self.assertGreater(pp.calls, 2)
            result = validate_patches({t: np.zeros((24, 32, 3), np.uint8) for t in masks}, patches, masks)
            self.assertTrue(result["passed"])
            self.assertEqual(result["failed_frames"], [])

    def test_cut_windows_are_independent(self):
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td) / "stage.mkv"
            info = _make_stage(stage)
            pp = _FakePP()
            patches = repair_windows(pp, stage, info, self._masks(), {6}, Path(td) / "cache", context=2, chunk=6)
            self.assertEqual(set(patches), set(range(12)))
            self.assertGreaterEqual(pp.calls, 2)

    def test_non_cfr_fails_safe(self):
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td) / "bad.mkv"
            stage.write_bytes(b"not video")
            info = SimpleNamespace(width=32, height=24)
            with self.assertRaises(RepairError):
                repair_windows(_FakePP(), stage, info, self._masks(), set(), Path(td) / "cache")


if __name__ == "__main__":
    unittest.main()
