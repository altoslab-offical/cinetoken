import unittest

import cv2
import numpy as np

from vidclean.v4.artifacts import audit_encoded_video, grid_artifact_score


class ArtifactScoreTests(unittest.TestCase):
    def test_smooth_gradient_is_not_grid(self):
        x = np.linspace(20, 100, 320, dtype=np.uint8)[None, :]
        frame = np.repeat(x, 180, axis=0)
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        self.assertFalse(grid_artifact_score(frame)["grid"])

    def test_persistent_checker_texture_is_candidate(self):
        yy, xx = np.indices((180, 320))
        g = np.where(((xx // 8 + yy // 8) % 2) == 0, 30, 180).astype(np.uint8)
        frame = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        d = grid_artifact_score(frame)
        self.assertTrue(d["grid"])
        self.assertGreaterEqual(d["score"], 0.55)

    def test_constant_projection_has_no_numpy_warning(self):
        frame = np.full((180, 320, 3), 80, dtype=np.uint8)
        self.assertFalse(grid_artifact_score(frame)["grid"])

    def test_empty_decode_is_not_pass(self):
        with self.assertRaises(FileNotFoundError):
            audit_encoded_video("/tmp/vidclean-artifacts-no-such-file.mp4")


if __name__ == "__main__":
    unittest.main()
