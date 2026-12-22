"""Synthetic regression tests for v3.5 two-stage pill alpha-unblend and ROI blob/blur QA gate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from vidclean.engines.pill_dual import _build_capsule_mask
from vidclean.verify import roi_blob_blur_audit
from vidclean.vfx_clean import solve_multiframe_matte


def _make_textured_frame(seed: int, h: int = 240, w: int = 420) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 135.0 + 45.0 * np.sin((xx + seed * 3) / 14.0) * np.cos((yy - seed * 2) / 12.0)
    # High-contrast face-like elliptical features & stripes
    img = np.stack([
        np.clip(base + rng.normal(0, 6, (h, w)), 0, 255),
        np.clip(base * 0.92 + rng.normal(0, 6, (h, w)), 0, 255),
        np.clip(base * 1.05 + rng.normal(0, 6, (h, w)), 0, 255),
    ], axis=2).astype(np.uint8)
    cv2.line(img, (0, 60 + (seed % 40)), (w, 180 - (seed % 40)), (230, 180, 120), 3)
    cv2.circle(img, (180 + (seed * 5) % 90, 120), 32, (210, 175, 165), -1)
    cv2.circle(img, (170 + (seed * 5) % 90, 114), 5, (30, 30, 30), -1)
    cv2.circle(img, (192 + (seed * 5) % 90, 114), 5, (30, 30, 30), -1)
    return img


def _write_mp4(path: Path, frames: list[np.ndarray], fps: float = 24.0) -> None:
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    for fr in frames:
        vw.write(fr)
    vw.release()


class TestPillUnblendAndBlobQA(unittest.TestCase):
    def test_glass_pill_matte_recovers_sharp_texture(self) -> None:
        pw, ph = 220, 48
        cap_mask = _build_capsule_mask(pw, ph)
        t_true = np.ones((ph, pw, 3), dtype=np.float32)
        m_true = np.zeros((ph, pw, 3), dtype=np.float32)
        glass = cap_mask > 0
        # Semi-transparent dark glass (alpha=0.40) + thin white text stroke (alpha=0.92)
        t_true[glass] = 0.60
        m_true[glass] = 10.0
        txt_mask = np.zeros((ph, pw), dtype=np.uint8)
        cv2.putText(txt_mask, "HGAC TEST", (26, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 255, 2)
        text_px = txt_mask > 0
        t_true[text_px] = 0.08
        m_true[text_px] = 235.0

        bgs = [_make_textured_frame(i, h=ph, w=pw).astype(np.float32) for i in range(28)]
        patches = [np.clip(t_true * bg + m_true, 0, 255) for bg in bgs]
        t_est, m_est = solve_multiframe_matte(
            np.stack(patches[:24], axis=0),
            np.stack(bgs[:24], axis=0),
            cap_mask,
            iters=6, reg_var=120.0, t_min=0.12, t_max=1.02, m_min=-60.0, m_max=255.0,
        )
        # Held-out glass body recovery must exceed 32 dB PSNR (no gray blob!)
        glass_only = glass & (~text_px)
        mses = []
        for idx in range(24, 28):
            b_hat = np.clip((patches[idx] - m_est) / np.maximum(t_est, 0.35), 0.0, 255.0)
            mses.append(float(np.mean((b_hat[glass_only] - bgs[idx][glass_only]) ** 2)))
        psnr = 10.0 * np.log10((255.0 ** 2) / max(float(np.mean(mses)), 1e-6))
        self.assertGreater(psnr, 32.0, f"Expected glass PSNR > 32 dB, got {psnr:.2f}")

    def test_roi_blob_blur_audit_catches_flat_gray_blob(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            raw_frames = [_make_textured_frame(i) for i in range(12)]
            blob_frames = []
            clean_frames = []
            roi = (100, 96, 220, 48)
            cap_mask = _build_capsule_mask(220, 48) > 0
            for fr in raw_frames:
                bf = fr.copy()
                patch = bf[96:144, 100:320]
                patch[cap_mask] = (90, 90, 95)
                blob_frames.append(bf)
                clean_frames.append(fr.copy())
            raw_p = td_p / "raw.mp4"
            blob_p = td_p / "blob.mp4"
            cln_p = td_p / "clean.mp4"
            _write_mp4(raw_p, raw_frames)
            _write_mp4(blob_p, blob_frames)
            _write_mp4(cln_p, clean_frames)

            roi_map = {i: roi for i in range(12)}
            rep_bad = roi_blob_blur_audit(raw_p, blob_p, roi_map, max_samples=12)
            self.assertFalse(rep_bad["passed"])
            self.assertEqual(rep_bad["reason"], "BLOB_OR_SMUDGE_DETECTED")
            self.assertGreater(rep_bad["max_flat_blob_frac"], 0.50)

            rep_ok = roi_blob_blur_audit(raw_p, cln_p, roi_map, max_samples=12)
            self.assertTrue(rep_ok["passed"])


if __name__ == "__main__":
    unittest.main()
