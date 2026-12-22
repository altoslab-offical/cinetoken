import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from vidclean.v4.delivery import render_plan, validate_paths
from vidclean.v4.plates import Plates
from vidclean.v4.pill_v4 import _save_track, _read_track
from vidclean.engines.pill_dual import PillTemplate
from vidclean.v4.run import _build_probes


class DeliveryTests(unittest.TestCase):
    def test_donor_ground_truth_and_cache(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            src = d / "input.avi"
            writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"FFV1"), 24, (320, 180))
            base = np.full((180, 320, 3), 90, np.uint8)
            for t in range(36):
                frame = base.copy()
                frame[124:144, 40 + t : 60 + t] = 150
                if 5 <= t <= 24:
                    frame[26:38, 28:66] = 224
                writer.write(frame)
            writer.release()
            manifest = [dict(start=5, end=24, box=[16, 14, 80, 52], donor=2, feather=8)]
            p = Plates(src, manifest, d / "cache")
            fr = base.copy()
            fr[26:38, 28:66] = 224
            self.assertTrue(np.array_equal(p.apply(10, fr.copy()), base))
            self.assertTrue(np.array_equal(p.apply(25, fr.copy()), fr))
            p.close()
            p = Plates(src, manifest, d / "cache")
            p.prepare()
            self.assertEqual((p.hits, p.generated), (1, 0))
            p.close()
            protected = dict(manifest[0], protect=[[25, 25], [43, 25], [43, 40], [25, 40]])
            p = Plates(src, [protected], d / "cache")
            self.assertTrue(np.array_equal(p.apply(10, fr.copy())[28:36, 32:40], fr[28:36, 32:40]))
            p.close()
            report = render_plan(src, d / "out.mp4", d, manifest)
            self.assertEqual(report["verdict"], "REVIEW")
            self.assertEqual(report["grid_review"]["n_decoded"], 36)
            c = cv2.VideoCapture(str(d / "out.mp4"))
            c.set(1, 16)
            ok, fr = c.read()
            c.release()
            self.assertTrue(ok)
            self.assertLess(np.abs(fr[26:38, 28:66].astype(float) - 90).mean(), 4)
            with self.assertRaises(ValueError):
                validate_paths(src, src)

    def test_track_serialization_probes(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            z = np.ones((6, 9), np.uint8)
            pill = PillTemplate("L", 9, 6, z, z, z, z, z)
            traj = {"x": np.array([20]), "y": np.array([12]), "pill_side": np.array(["L"])}
            path = d / "pill_track.npz"
            _save_track(path, "sig", {}, {"L": pill}, traj)
            with self.assertRaises(ValueError):
                _read_track(path, "different")
            probes, masks = _build_probes(d, "pill_reused", {}, None, [])
            self.assertEqual(probes[0].positions[0], (20, 12))
            self.assertEqual(masks["pill_L"].shape, (6, 9))
