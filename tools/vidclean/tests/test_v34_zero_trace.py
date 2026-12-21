"""Unit tests for vidclean v3.4 zero-trace VFX primitives & 1-pass upfront localizer."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from vidclean.upfront_localize import localize_video_upfront, match_gradient_orientation_mango
from vidclean.vfx_clean import (
    aligned_plate_composite,
    inpaint_biharmonic_grain,
    solve_multiframe_matte,
    unblend_floating_patch,
)


def _write_test_mp4(path: Path, frames: list[np.ndarray], fps: int = 30) -> Path:
    h, w = frames[0].shape[:2]
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
            "-c:v", "libx264", "-crf", "16", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()
    return path


class TestV34ZeroTrace(unittest.TestCase):
    def test_solve_multiframe_matte_recovers_red_logo_on_pink(self) -> None:
        rng = np.random.default_rng(7)
        h, w, n = 48, 80, 28
        stroke = np.zeros((h, w), dtype=np.uint8)
        cv2.putText(stroke, "HG", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 4)
        alpha = (stroke > 0).astype(np.float32)[:, :, None] * 0.45
        # Red-tinted semi-transparent watermark (high R, low B/G!)
        w_col = np.array([30.0, 25.0, 235.0], dtype=np.float32)[None, None, :]
        bgs = np.stack([
            np.full((h, w, 3), rng.uniform(35.0, 220.0, size=(3,)), dtype=np.float32)
            for _ in range(n)
        ], axis=0)
        patches = bgs * (1.0 - alpha[None]) + alpha[None] * w_col[None]
        t_map, m_map = solve_multiframe_matte(patches, bgs, stroke)

        # Test recovery on a pink door frame!
        pink_clean = np.full((h, w, 3), (145, 130, 225), dtype=np.uint8)
        pink_wm = np.clip(pink_clean.astype(np.float32) * (1.0 - alpha) + alpha * w_col, 0, 255).astype(np.uint8)
        recovered = unblend_floating_patch(pink_wm, 0, 0, t_map, m_map, stroke, auto_gain=False)
        mse = float(np.mean((recovered.astype(np.float32) - pink_clean.astype(np.float32)) ** 2))
        psnr = 10.0 * np.log10(255.0 ** 2 / max(mse, 1e-6))
        self.assertGreater(psnr, 35.0, f"Expected PSNR > 35 dB on red-on-pink unblend, got {psnr:.2f}")

    def test_inpaint_biharmonic_grain_smooth_pink_gradient(self) -> None:
        h, w = 120, 160
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        base = np.zeros((h, w, 3), dtype=np.float32)
        base[:, :, 0] = 135.0 + 0.12 * xx + 0.08 * yy
        base[:, :, 1] = 125.0 + 0.10 * xx + 0.06 * yy
        base[:, :, 2] = 215.0 + 0.08 * xx + 0.05 * yy
        base_u8 = np.clip(base, 0, 255).astype(np.uint8)
        corrupted = base_u8.copy()
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (80, 60), 16, 255, -1)
        corrupted[mask > 0] = (10, 200, 250)
        # Put a bronze hinge strip just outside to ensure it doesn't bleed in
        corrupted[:, 0:18] = (35, 55, 85)
        out = inpaint_biharmonic_grain(corrupted, mask, downsample=2, grain_sigma=2.0)
        err = float(np.mean(np.abs(out[mask > 0].astype(np.float32) - base_u8[mask > 0].astype(np.float32))))
        self.assertLess(err, 4.5, f"Expected biharmonic gradient MAE < 4.5, got {err:.2f}")
        out_zero = inpaint_biharmonic_grain(corrupted, mask, downsample=2, grain_sigma=0.0)
        self.assertEqual(out_zero.shape, corrupted.shape)
        from vidclean.patch_layer import _build_solid_mask
        po = _build_solid_mask(corrupted[30:90, 50:110], "planar_outlier", dilate_px=5)
        self.assertGreater(int(np.count_nonzero(po)), 100)

    def test_aligned_plate_composite_handles_pan_and_protects_fg(self) -> None:
        h, w = 180, 240
        rng = np.random.default_rng(11)
        marble = rng.normal(175.0, 12.0, size=(h, w, 3)).astype(np.float32)
        marble = cv2.GaussianBlur(marble, (5, 5), 1.0)
        cv2.rectangle(marble, (20, 20), (45, 110), (70, 90, 110), -1)  # static lamp anchor
        ref_clean = np.clip(marble, 0, 255).astype(np.uint8)
        ref_raw = ref_clean.copy()
        cv2.circle(ref_raw, (130, 90), 22, (40, 75, 105), -1)  # carved brown icon

        # Pan by (+3, -2) px and brighten slightly, then draw dark foreground nose touching left side
        m_shift = np.float32([[1, 0, 3], [0, 1, -2]])
        cur_raw = cv2.warpAffine(ref_raw, m_shift, (w, h), borderMode=cv2.BORDER_REPLICATE)
        cur_raw = np.clip(cur_raw.astype(np.float32) * 1.05 + 4.0, 0, 255).astype(np.uint8)
        fg_coarse = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(fg_coarse, (60, 40), (118, 150), 255, -1)
        cur_raw[60:140, 65:115] = (20, 20, 25)  # actor head/hair

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (133, 88), 24, 255, -1)
        out = aligned_plate_composite(cur_raw, ref_raw, ref_clean, mask, fg_coarse_u8=fg_coarse, ecc_exclude_u8=mask | fg_coarse)
        # Background icon area must be restored near marble (~185), NOT dark brown (~75)
        self.assertGreater(float(np.mean(out[80:98, 128:148])), 155.0)
        # Actor head pixels must stay dark (~22)
        self.assertLess(float(np.mean(out[80:120, 80:105])), 40.0)

    def test_gradient_orientation_mango_polarity_invariant(self) -> None:
        tmpl = np.full((60, 60), 128, dtype=np.uint8)
        cv2.circle(tmpl, (30, 34), 16, 230, 2)
        cv2.ellipse(tmpl, (38, 14), (8, 4), -35, 0, 360, 230, 2)
        # Embed as a LOW-contrast DARK-on-gray carved icon
        scene = np.full((180, 240), 170, dtype=np.uint8)
        cv2.circle(scene, (120, 94), 16, 130, 2)
        cv2.ellipse(scene, (128, 74), (8, 4), -35, 0, 360, 130, 2)
        hits = match_gradient_orientation_mango(scene, tmpl, scales=(1.0,), thresh=0.35)
        self.assertTrue(len(hits) >= 1, f"Expected dark carved icon hit, got {hits}")

    def test_upfront_localize_catches_cut_and_3f_bouncing_mango(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            frames = []
            for i in range(60):
                bg = (40, 45, 55) if i < 30 else (90, 80, 70)
                fr = np.full((180, 320, 3), bg, dtype=np.uint8)
                if 15 <= i < 18:
                    # 3-frame bouncing mango
                    cv2.circle(fr, (160, 80), 14, (0, 230, 255), -1)
                    cv2.ellipse(fr, (172, 62), (8, 4), -30, 0, 360, (40, 210, 45), -1)
                frames.append(fr)
            vid = _write_test_mp4(root / "syn.mp4", frames, fps=30)
            rep = localize_video_upfront(vid, root / "loc", max_clusters=8)
            self.assertGreaterEqual(rep["shots_count"], 2)
            self.assertTrue(any(sp["start"] <= 16 <= sp["end"] for sp in rep["yg_spans"]), f"Expected 3f mango hit: {rep}")
            self.assertTrue(Path(rep["scene_overview"]).exists())

    def test_temporal_popin_orb_mask_catches_pure_yellow_zero_green_and_ignores_static(self) -> None:
        from vidclean.bumper import temporal_popin_orb_mask

        frames = []
        for i in range(16):
            fr = np.full((180, 320, 3), (45, 50, 60), dtype=np.uint8)
            # Static yellow prop on the left (must NEVER be masked)
            cv2.circle(fr, (52, 90), 16, (0, 225, 250), -1)
            if i in (7, 8):
                # 2-frame pure-yellow bouncing orb in center (0 green pixels!)
                cv2.circle(fr, (190, 90), 14, (0, 230, 255), -1)
            frames.append(fr)
        masks = temporal_popin_orb_mask(frames, (0, 0, 320, 180))
        self.assertGreater(int(np.count_nonzero(masks[7][:, 140:])), 100)
        self.assertGreater(int(np.count_nonzero(masks[8][:, 140:])), 100)
        self.assertEqual(int(np.count_nonzero(masks[7][:, :110])), 0)
        self.assertEqual(int(np.count_nonzero(masks[8][:, :110])), 0)
        self.assertEqual(int(np.count_nonzero(masks[2])), 0)

    def test_scan_video_leaks_catches_flicker_and_yellow_popin(self) -> None:
        from vidclean.patch_layer import scan_video_leaks

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            frames = []
            for i in range(30):
                fr = np.full((180, 320, 3), (42, 46, 54), dtype=np.uint8)
                if i in (14, 15):
                    cv2.circle(fr, (160, 75), 14, (0, 230, 255), -1)
                frames.append(fr)
            vid = _write_test_mp4(root / "flk.mp4", frames, fps=30)
            rep = scan_video_leaks(vid, root / "leaks")
            self.assertTrue(any(sp["start"] <= 14 and sp["end"] >= 15 for sp in rep["yellow_popin_spans"]), f"Expected yellow pop-in span: {rep}")
            self.assertTrue(any(sp["start"] <= 15 and sp["end"] >= 14 for sp in rep["flicker_spans"]), f"Expected flicker span: {rep}")
            self.assertTrue(rep["proof_sheet"] and Path(rep["proof_sheet"]).exists())

    def test_brand_ocr_recognizes_manju_and_capsule_mask(self) -> None:
        from vidclean.brand_ocr import is_brand
        from vidclean.engines.pill_dual import _build_capsule_mask, _merge_row_ocr_boxes

        self.assertTrue(is_brand("黄果漫剧"))
        self.assertTrue(is_brand("永久域名 huangguoac.com"))
        self.assertTrue(is_brand("最新中转域名 hgac13.com"))
        hits = [
            ("黄果漫剧", 0.99, (148, 16, 316, 66)),
            ("永久域名", 0.95, (612, 162, 708, 190)),
            ("huangguoac.com", 0.95, (720, 162, 934, 190)),
        ]
        merged = _merge_row_ocr_boxes(hits, min_y=100)
        self.assertEqual(merged, [(612, 162, 934, 190)])
        cap = _build_capsule_mask(360, 50)
        self.assertEqual(cap.shape, (50, 360))
        self.assertEqual(int(cap[0, 0]), 0)
        self.assertEqual(int(cap[25, 180]), 255)

    def test_pill_static_detector_and_exact_donor_plate(self) -> None:
        from vidclean.engines.pill_dual import _inpaint_static_pill_hybrid, _is_roi_static

        h, w = 96, 160
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        bg = np.stack([55.0 + 0.3 * xx, 80.0 + 0.4 * yy, 130.0 + 0.1 * xx], axis=2).astype(np.uint8)
        crops: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        for i in range(16):
            fr = bg.copy()
            m = np.zeros((h, w), dtype=np.uint8)
            y0 = 10 + i * 4
            m[y0 : y0 + 18, 40:120] = 255
            fr[m > 0] = (15, 220, 240)
            crops.append(fr)
            masks.append(m)
        is_stat, border = _is_roi_static(crops, masks)
        self.assertTrue(is_stat)
        out = _inpaint_static_pill_hybrid(None, crops, masks, border)
        mae = float(np.mean(np.abs(out[0][masks[0] > 0].astype(np.float32) - bg[masks[0] > 0].astype(np.float32))))
        self.assertLess(mae, 1.0, f"Expected Tier-1 exact donor MAE < 1.0, got {mae:.3f}")

        # Panning clip must NOT classify as static
        pan_crops = [np.roll(bg, i * 4, axis=1) for i in range(16)]
        pan_stat, _ = _is_roi_static(pan_crops, masks)
        self.assertFalse(pan_stat)


if __name__ == "__main__":
    unittest.main()
