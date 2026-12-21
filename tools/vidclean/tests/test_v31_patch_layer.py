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

from vidclean.bumper import clean_bumper_entry_swirls, yg_bouncing_mango_mask  # noqa: E402
from vidclean.encode import (  # noqa: E402
    build_decode_vf,
    build_encode_vf,
    build_video_encode_args,
    verify_fidelity,
)
from vidclean.engines.tracked_dual import _match_sobel_bipolar  # noqa: E402
from vidclean.patch_layer import (  # noqa: E402
    _extract_shot_rois_px,
    _group_disjoint_spans,
    audit_patches,
    finalize_video,
    render_patches,
    scan_video_leaks,
    validate_edit_plan,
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

    def test_validate_edit_plan_catches_bad_boxes_and_accepts_roi_2d(self) -> None:
        valid_plan = {
            "shots": [
                {"id": "s_norm", "start": 2, "end": 10, "mode": "solid_lama", "roi_2d": [100, 200, 500, 800]},
                {
                    "id": "s_sam",
                    "start": 10,
                    "end": 20,
                    "mode": "sam2",
                    "anchors": [{"frame": 12, "detections": [{"box_2d": [200, 300, 400, 600], "category": "door"}]}],
                },
            ]
        }
        res = validate_edit_plan(valid_plan, 1000, 500, 30)
        self.assertTrue(res["ok"])
        self.assertEqual(res["shots"], 2)
        self.assertEqual(_extract_shot_rois_px(valid_plan["shots"][0], 1000, 500), [(200, 50, 800, 250)])

        bad_cases = [
            {"shots": [{"id": "inv", "start": 0, "end": 10, "mode": "solid_lama", "roi_px": [300, 100, 100, 200]}]},
            {"shots": [{"id": "mode", "start": 0, "end": 10, "mode": "magic_ai", "roi_px": [10, 10, 50, 50]}]},
            {"shots": [{"id": "ref", "start": 0, "end": 10, "mode": "ref_transplant", "roi_px": [10, 10, 50, 50]}]},
        ]
        for bp in bad_cases:
            with self.assertRaises(ValueError):
                validate_edit_plan(bp, 1000, 500, 30)

    def test_render_patches_incremental_cache_and_stale_pruning(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            frames = [np.full((180, 320, 3), 90 + (i % 4) * 2, dtype=np.uint8) for i in range(32)]
            base = _write_bt709_video(root / "base.mp4", frames)
            plan = root / "plan.json"
            pdir = root / "patches"

            plan.write_text(json.dumps({
                "shots": [
                    {"id": "a", "start": 2, "end": 8, "mode": "ref_transplant", "roi_px": [40, 40, 120, 100], "ref_frame": 0, "blend_mode": "full_roi"},
                    {"id": "b", "start": 16, "end": 24, "mode": "ref_transplant", "roi_px": [160, 40, 240, 100], "ref_frame": 0, "blend_mode": "full_roi"},
                ]
            }), encoding="utf-8")
            r1 = render_patches(base, plan, pdir)
            self.assertEqual((r1["spans_rendered"], r1["spans_cached"], r1["spans_pruned"]), (2, 0, 0))
            stale_chunk = pdir / "chunks" / "span_000016_000024.mp4"
            self.assertTrue(stale_chunk.exists())

            r2 = render_patches(base, plan, pdir)
            self.assertEqual((r2["spans_rendered"], r2["spans_cached"], r2["spans_pruned"]), (0, 2, 0))

            plan.write_text(json.dumps({
                "shots": [
                    {"id": "a", "start": 2, "end": 8, "mode": "ref_transplant", "roi_px": [40, 40, 130, 105], "ref_frame": 1, "blend_mode": "full_roi"},
                ]
            }), encoding="utf-8")
            r3 = render_patches(base, plan, pdir)
            self.assertEqual((r3["spans_rendered"], r3["spans_cached"], r3["spans_pruned"]), (1, 0, 1))
            self.assertFalse(stale_chunk.exists(), "Stale chunk must be pruned from disk")

    def test_audit_patches_extra_frames_and_suspicious_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            frames = []
            for i in range(20):
                fr = np.full((240, 426, 3), 50, dtype=np.uint8)
                if i == 7:
                    # Bright yellow + green cluster in top-left corner
                    fr[6:28, 10:42] = (0, 235, 255)
                    fr[4:16, 42:56] = (40, 210, 40)
                frames.append(fr)
            base = _write_bt709_video(root / "base.mp4", frames, fps=15)
            plan = root / "plan.json"
            plan.write_text(json.dumps({
                "shots": [
                    {"id": "dummy", "start": 10, "end": 14, "mode": "ref_transplant", "roi_px": [100, 100, 160, 140], "ref_frame": 0, "blend_mode": "full_roi"},
                ]
            }), encoding="utf-8")
            pdir = root / "patches"
            render_patches(base, plan, pdir)
            res_a = audit_patches(base, pdir, root / "audit", fps=1.0, cols=2, extra_frames=[7])
            self.assertTrue(res_a["audit_sheets"])
            susp_frames = [h["frame"] for h in res_a["suspicious_frames"]]
            self.assertIn(7, susp_frames, f"Expected frame 7 flagged suspicious, got {res_a['suspicious_frames']}")

    def test_bumper_entry_swirls_respects_touched_out_and_area_cap(self) -> None:
        class _DummyPP:
            def inpaint_clip(self, frames: list[np.ndarray], masks: list[np.ndarray], **kwargs) -> list[np.ndarray]:
                _ = masks, kwargs
                return [fr.copy() for fr in frames]

        frames = [np.full((120, 160, 3), 40, dtype=np.uint8) for _ in range(16)]
        # Frame 4: small yellow dot (should be touched)
        cv2.circle(frames[4], (80, 60), 8, (0, 235, 255), -1)
        # Frame 5: full bright white background (must be skipped by max_area_px)
        frames[5][:] = (240, 240, 240)
        touched: set[int] = set()
        roi = (0, 0, 160, 120)
        n_act = clean_bumper_entry_swirls(
            _DummyPP(), frames, roi, start_off=2, end_off=8, dilate_px=9, max_area_px=6000, touched_out=touched
        )
        self.assertEqual(n_act, 1)
        self.assertEqual(touched, {4})

    def test_match_sobel_bipolar_catches_negative_polarity(self) -> None:
        img = np.full((120, 200), 100.0, dtype=np.float32)
        tmpl = np.zeros((40, 60), dtype=np.float32)
        cv2.rectangle(tmpl, (12, 10), (48, 30), 255.0, -1)
        # Draw INVERTED (dark-on-gray) logo into scene
        img[35:75, 70:130] = 100.0 - 0.5 * tmpl
        gx_i, gy_i = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        gx_t, gy_t = cv2.Sobel(tmpl, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(tmpl, cv2.CV_32F, 0, 1, ksize=3)
        score, loc = _match_sobel_bipolar(gx_i, gy_i, gx_t, gy_t)
        self.assertGreater(score, 0.90)
        self.assertEqual(loc, (70, 35))

    def test_yg_bouncing_mango_mask_and_scan_video_leaks(self) -> None:
        # Pure yellow without green must NOT trigger; yellow+adjacent green MUST trigger
        only_y = np.full((180, 320, 3), 50, dtype=np.uint8)
        cv2.circle(only_y, (160, 80), 14, (0, 230, 255), -1)
        self.assertEqual(int(cv2.countNonZero(yg_bouncing_mango_mask(only_y))), 0)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            frames = [np.full((180, 320, 3), 45, dtype=np.uint8) for _ in range(18)]
            # Frame 5: 1-frame bouncing mango (yellow + green leaf)
            cv2.circle(frames[5], (160, 75), 14, (0, 230, 255), -1)
            cv2.ellipse(frames[5], (172, 58), (8, 5), -30, 0, 360, (40, 210, 45), -1)
            self.assertGreater(int(cv2.countNonZero(yg_bouncing_mango_mask(frames[5]))), 500)
            # Frame 12: dark inverted rectangle logo for bipolar template test
            tmpl = np.full((40, 80, 3), 45, dtype=np.uint8)
            cv2.rectangle(tmpl, (12, 8), (68, 32), (18, 18, 18), -1)
            frames[12][60:100, 100:180] = tmpl
            tmpl_path = root / "tmpl.png"
            cv2.imwrite(str(tmpl_path), tmpl)

            vid = _write_bt709_video(root / "leak.mp4", frames, fps=15)
            rep = scan_video_leaks(vid, root / "scan", template_path=tmpl_path, float_step=2, float_thresh=0.50)
            self.assertEqual(len(rep["yg_spans"]), 1)
            self.assertEqual(rep["yg_spans"][0]["peak_frame"], 5)
            self.assertTrue(any(sp["start"] <= 12 <= sp["end"] for sp in rep["floating_spans"]))

    def test_flow_interp_smooths_moving_square(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            frames = []
            for i in range(12):
                fr = np.full((120, 160, 3), 30, dtype=np.uint8)
                x = 20 + i * 4
                cv2.rectangle(fr, (x, 40), (x + 24, 64), (200, 180, 160), -1)
                if 4 <= i < 8:
                    # Inject bright yellow corruption over the frame
                    fr[20:100, 10:150] = (0, 240, 255)
                frames.append(fr)
            base = _write_bt709_video(root / "mv.mp4", frames, fps=15)
            plan = root / "plan.json"
            plan.write_text(json.dumps({
                "shots": [{"id": "fi", "mode": "flow_interp", "start": 4, "end": 8}]
            }), encoding="utf-8")
            pdir = root / "patches"
            res = render_patches(base, plan, pdir)
            self.assertEqual(res["spans_rendered"], 1)
            out_frames = []
            cap = cv2.VideoCapture(str(Path(pdir) / "chunks" / "span_000004_000008.mp4"))
            while True:
                ok, im = cap.read()
                if not ok:
                    break
                out_frames.append(im)
            cap.release()
            self.assertEqual(len(out_frames), 4)
            # Corrupted yellow slab must be completely gone on middle interpolated frame
            self.assertLess(float(np.mean(out_frames[2][:, :, 2])), 90.0)

    def test_ref_transplant_with_ref_video_and_fg_protect_person(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_frames = [np.full((120, 160, 3), 60, dtype=np.uint8) for _ in range(12)]
            ref_frames = [np.full((120, 160, 3), 180, dtype=np.uint8) for _ in range(12)]
            base = _write_bt709_video(root / "base.mp4", base_frames, fps=15)
            refv = _write_bt709_video(root / "ref.mp4", ref_frames, fps=15)
            fake_pm = np.zeros((120, 160), dtype=np.uint8)
            fake_pm[30:90, 40:80] = 255
            plan = root / "plan.json"
            plan.write_text(json.dumps({
                "shots": [{
                    "id": "rt_rv", "mode": "ref_transplant", "start": 2, "end": 6,
                    "roi_px": [20, 20, 120, 100], "ref_video": str(refv),
                    "ref_frame_mode": "same_index", "blend_mode": "full_roi",
                    "fg_protect": "person", "feather_px": 3,
                }]
            }), encoding="utf-8")
            pdir = root / "patches"
            with patch("vidclean.patch_layer._compute_shot_person_masks", return_value=[fake_pm] * 4):
                render_patches(base, plan, pdir)
            cap = cv2.VideoCapture(str(Path(pdir) / "chunks" / "span_000002_000006.mp4"))
            ok, im = cap.read()
            cap.release()
            self.assertTrue(ok)
            # Protected person region stays near 60; background region becomes near 180
            self.assertLess(float(np.mean(im[50:70, 50:70])), 85.0)
            self.assertGreater(float(np.mean(im[50:70, 95:110])), 155.0)


if __name__ == "__main__":
    unittest.main()
