"""Unit & integration tests for vidclean v3.1 non-destructive patch layer and color fidelity."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vidclean.encode import (  # noqa: E402
    build_decode_vf,
    build_encode_vf,
    build_video_encode_args,
    verify_fidelity,
)
from vidclean.patch_layer import (  # noqa: E402
    _group_disjoint_spans,
    audit_patches,
    finalize_video,
    render_patches,
)
from vidclean.probe import probe_video  # noqa: E402
from vidclean.sam2_tracker import _build_shirt_anomaly_mask, _strict_non_pink_hand_mask  # noqa: E402


def _write_bt709_video(path: Path, frames: list[np.ndarray], fps: int = 15) -> Path:
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
        "-vf", "scale=flags=accurate_rnd+full_chroma_int:in_range=full:out_color_matrix=bt709:out_range=tv",
        "-c:v", "libx264", "-crf", "14", "-preset", "ultrafast",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg synthetic encode failed ({proc.returncode})")
    return path


class TestV31PatchLayer(unittest.TestCase):
    def test_exact_bt709_roundtrip_fidelity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rng = np.random.default_rng(7)
            frames: list[np.ndarray] = []
            for i in range(12):
                grad_x = np.linspace(40, 210, 1280, dtype=np.float32)[None, :, None]
                grad_y = np.linspace(30, 170, 720, dtype=np.float32)[:, None, None]
                img = np.zeros((720, 1280, 3), dtype=np.float32)
                img[:, :, 0] = 0.5 * grad_x[:, :, 0] + 0.3 * grad_y[:, :, 0]
                img[:, :, 1] = 0.4 * grad_x[:, :, 0] + 0.5 * grad_y[:, :, 0]
                img[:, :, 2] = 0.6 * grad_x[:, :, 0] + 0.2 * grad_y[:, :, 0] + i
                noise = rng.normal(0, 2.0, img.shape).astype(np.float32)
                frames.append(np.clip(img + noise, 0, 255).astype(np.uint8))

            raw = _write_bt709_video(root / "raw.mp4", frames)
            info = probe_video(raw)
            out = root / "rt.mp4"
            dec = subprocess.Popen(
                ["ffmpeg", "-v", "error", "-i", str(raw), *build_decode_vf(info), "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
                stdout=subprocess.PIPE,
            )
            enc = subprocess.Popen(
                [
                    "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{info.width}x{info.height}", "-r", info.r_frame_rate, "-i", "pipe:0",
                    *build_encode_vf(info), *build_video_encode_args(info, hw=False), str(out),
                ],
                stdin=subprocess.PIPE,
            )
            assert dec.stdout is not None and enc.stdin is not None
            fb = info.width * info.height * 3
            while True:
                buf = dec.stdout.read(fb)
                if len(buf) < fb:
                    break
                enc.stdin.write(buf)
            enc.stdin.close()
            dec.wait()
            enc.wait()
            self.assertEqual(dec.returncode, 0)
            self.assertEqual(enc.returncode, 0)

            fid = verify_fidelity(
                raw, out, sample_frames=[0, 5, 10], roi_frac=None,
                min_ssim=0.980, min_psnr=40.0, max_bgr_drift=1.5,
            )
            self.assertTrue(fid["passed"], msg=f"Fidelity failed: {fid}")
            self.assertGreaterEqual(fid["avg_psnr"], 40.0)
            self.assertLessEqual(fid["max_bgr_drift"], 1.5)

    def test_shirt_anomaly_mask_captures_gray_tail(self) -> None:
        img = np.full((300, 500, 3), 235, dtype=np.uint8)  # uniform white shirt
        # Yellow mango badge on chest (x=120..180, y=120..180)
        cv2.circle(img, (150, 150), 28, (0, 215, 255), -1)
        # Gray metallic brand text tail extending rightward ~1.1x badge height (x=190..260)
        cv2.rectangle(img, (190, 140), (260, 165), (155, 155, 155), -1)
        core = np.zeros((300, 500), dtype=np.uint8)
        cv2.circle(core, (150, 150), 26, 255, -1)

        out = _build_shirt_anomaly_mask(img, core, extra_dilate=0)
        tail_cov = float(np.mean(out[140:165, 190:260] > 0))
        self.assertGreaterEqual(tail_cov, 0.95, msg=f"Gray tail missed: coverage={tail_cov:.2f}")

    def test_shirt_anomaly_mask_no_dark_flood(self) -> None:
        img = np.full((300, 500, 3), 230, dtype=np.uint8)  # uniform white shirt
        # Dark background / black bra strap right next to the badge (must NEVER be flooded!)
        img[:, 290:] = (20, 20, 20)
        img[240:, :] = (18, 18, 18)  # dark shadow / subtitle area below
        cv2.circle(img, (150, 150), 24, (0, 215, 255), -1)
        cv2.rectangle(img, (182, 142), (240, 162), (160, 160, 160), -1)
        core = np.zeros((300, 500), dtype=np.uint8)
        cv2.circle(core, (150, 150), 22, 255, -1)

        out = _build_shirt_anomaly_mask(img, core, extra_dilate=0)
        self.assertGreaterEqual(float(np.mean(out[142:162, 182:240] > 0)), 0.90)
        self.assertEqual(int(cv2.countNonZero(out[:, 310:])), 0, "Flooded into dark strap/background!")
        self.assertEqual(int(cv2.countNonZero(out[255:, :])), 0, "Flooded into bottom dark region!")

    def test_strict_non_pink_hand_mask(self) -> None:
        img = np.zeros((120, 180, 3), dtype=np.uint8)
        # Pink door region (H ~ 170)
        img[:, :60] = (145, 120, 215)
        # Warm-tan hand skin region (H ~ 14, S ~ 95, Cr ~ 148)
        img[:, 60:120] = (125, 160, 200)
        # Bright yellow logo core (H ~ 28, S ~ 255)
        img[:, 120:] = (0, 230, 255)
        pm = np.full((120, 180), 255, dtype=np.uint8)

        hm = _strict_non_pink_hand_mask(img, pm)
        self.assertEqual(int(cv2.countNonZero(hm[:, :60])), 0, "Pink door leaked into hand mask")
        self.assertEqual(int(cv2.countNonZero(hm[:, 120:])), 0, "Yellow logo leaked into hand mask")
        self.assertGreater(int(cv2.countNonZero(hm[:, 60:120])), 3000, "Warm-tan hand was not protected")

    def test_group_disjoint_spans_orders_by_layer(self) -> None:
        shots = [
            {"id": "ui", "start": 100, "end": 140, "mode": "ref_transplant"},
            {"id": "bump", "start": 90, "end": 150, "mode": "bumper_propainter"},
            {"id": "solo", "start": 200, "end": 220, "mode": "sam2"},
        ]
        spans = _group_disjoint_spans(shots)
        self.assertEqual(len(spans), 2)
        self.assertEqual((spans[0][0], spans[0][1]), (90, 150))
        self.assertEqual([s["id"] for s in spans[0][2]], ["bump", "ui"])
        self.assertEqual((spans[1][0], spans[1][1]), (200, 220))

    def test_patch_audit_finalize_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            frames = []
            for i in range(24):
                fr = np.full((240, 426, 3), 85 + (i % 5) * 3, dtype=np.uint8)
                # Put bright fake logo in right half only for frames 4..14
                if 4 <= i < 14:
                    cv2.rectangle(fr, (260, 80), (340, 150), (0, 220, 255), -1)
                frames.append(fr)
            base = _write_bt709_video(root / "base.mp4", frames)
            mtime_before = base.stat().st_mtime_ns
            plan = root / "plan.json"
            plan.write_text(json.dumps({
                "base_video": str(base),
                "shots": [
                    {"id": "clean_ref", "start": 4, "end": 14, "mode": "ref_transplant", "roi_px": [250, 70, 350, 160], "ref_frame": 16, "blend_mode": "full_roi"},
                    {"id": "clean_ref_hi", "start": 6, "end": 10, "mode": "ref_transplant", "roi_px": [260, 80, 340, 150], "ref_frame": 18, "blend_mode": "full_roi", "layer": 12},
                ],
            }), encoding="utf-8")

            pdir = root / "patches"
            res_r = render_patches(base, plan, pdir)
            self.assertEqual(res_r["spans_rendered"], 1)
            self.assertEqual(base.stat().st_mtime_ns, mtime_before, "base.mp4 must never be modified")

            adir = root / "audit"
            res_a = audit_patches(base, pdir, adir, fps=2.0, cols=2)
            self.assertGreaterEqual(len(res_a["zoom_sheets"]), 1)
            self.assertGreaterEqual(len(res_a["audit_sheets"]), 1)
            zimg = cv2.imread(res_a["zoom_sheets"][0])
            self.assertIsNotNone(zimg)
            self.assertEqual(zimg.shape[1], 960, "Suite A BEFORE|AFTER zoom sheet must be 960px wide (1:1)")

            final_mp4 = root / "final.mp4"
            res_f = finalize_video(
                base, pdir, final_mp4, raw_ref=base,
                min_ssim=0.980, min_psnr=40.0, max_bgr_drift=1.5,
            )
            self.assertTrue(res_f["fidelity"]["passed"], msg=str(res_f["fidelity"]))
            self.assertTrue(final_mp4.exists())


if __name__ == "__main__":
    unittest.main()
