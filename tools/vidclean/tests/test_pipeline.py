"""Synthetic FFmpeg pipeline smoke tests for vidclean."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2

from vidclean.brand_ocr import brand_span_box, detect_mango_leaf_icons, is_brand
from vidclean.detect import detect_watermarks
from vidclean.engines.ffmpeg_fast import run_ffmpeg_delogo
from vidclean.engines.passthrough import run_passthrough
from vidclean.engines.tracked_dual import compute_propainter_windows
from vidclean.engines.unblend import run_unblend
from vidclean.probe import probe_video


def _make_synthetic_video(dst: Path) -> Path:
    """Generate a 3s 640x360 video with moving background, bottom subtitle, and top-right watermark."""
    vf = (
        "scroll=horizontal=0.06:vertical=0.04,"
        "drawbox=x=460:y=24:w=150:h=44:color=white@0.55:t=fill,"
        "drawbox=x=180:y=295:w=280:h=34:color=yellow@0.95:t=fill:"
        "enable='between(t,0.4,1.3)+between(t,1.8,2.7)'"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=640x360:rate=24:duration=3",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=3",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(dst),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return dst


class PipelineSmokeTest(unittest.TestCase):
    def test_is_brand_filter(self) -> None:
        for pos in ("黄果短剧", "崛豉果黄", "茂黑短剧", "huangguoai.com", "hgai53.com", "moo.isougensud"):
            self.assertTrue(is_brand(pos), f"Expected brand match for {pos!r}")
        for neg in ("如果你愿意", "结果呢", "It all started with a trip"):
            self.assertFalse(is_brand(neg), f"Expected non-brand for {neg!r}")

    def test_brand_span_box_long_subtitle(self) -> None:
        box = (300, 860, 1260, 940)  # 960px wide, 16 chars
        sp = brand_span_box("黄果这周边做的真像动画片里的任意门", box)
        self.assertIsNotNone(sp)
        sx1, sy1, sx2, sy2 = sp
        # "黄果" is first 2 of 16 chars (~120px + 15% pad); must NOT cover rest of subtitle
        self.assertEqual(sx1, 300)
        self.assertLess(sx2 - sx1, 200)
        self.assertEqual((sy1, sy2), (858, 942))

    def test_probe_detect_and_engines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = _make_synthetic_video(tmp_dir / "synthetic.mp4")

            info = probe_video(src)
            self.assertEqual(info.width, 640)
            self.assertEqual(info.height, 360)
            self.assertTrue(info.has_audio)
            self.assertGreater(info.duration, 2.5)

            det = detect_watermarks(src, work_dir=tmp_dir, exclude_subtitles=True, sample_count=24)
            self.assertTrue(det.has_watermark)
            self.assertIsNotNone(det.contact_sheet_path)
            self.assertTrue(det.contact_sheet_path.exists())

            # Verify top-right watermark is detected and bottom-center subtitle zone is NOT flagged
            top_right_hits = [r for r in det.rois if r.x > 400 and r.y < 100]
            subtitle_hits = [r for r in det.rois if r.y > 250 and 120 <= r.x <= 500]
            self.assertTrue(len(top_right_hits) >= 1, f"Expected top-right ROI, got {det.rois}")
            self.assertEqual(len(subtitle_hits), 0, f"Subtitle band should be excluded: {det.rois}")

            # Test L0 passthrough
            pass_out = run_passthrough(src, tmp_dir / "pass.mp4")
            pass_info = probe_video(pass_out)
            self.assertEqual((pass_info.width, pass_info.height), (640, 360))
            self.assertTrue(pass_info.has_audio)

            # Test L1a unblend
            unblend_out, _ = run_unblend(src, tmp_dir / "unblend.mp4", info, top_right_hits)
            ub_info = probe_video(unblend_out)
            self.assertEqual((ub_info.width, ub_info.height), (640, 360))
            self.assertEqual(ub_info.pix_fmt, "yuv420p")
            self.assertTrue(ub_info.has_audio)

            # Test L2 delogo
            delogo_out = run_ffmpeg_delogo(src, tmp_dir / "delogo.mp4", info, top_right_hits)
            dl_info = probe_video(delogo_out)
            self.assertEqual((dl_info.width, dl_info.height), (640, 360))
            self.assertTrue(dl_info.has_audio)

    def test_detect_mango_leaf_icons_real_frames(self) -> None:
        v19111 = Path.home() / "Downloads" / "vidclean" / "_work" / "荒岛猎人_raw.mp4"
        v10586 = Path.home() / "Downloads" / "vidclean" / "_work" / "10586_renyimen_raw.mp4"
        v12 = Path.home() / "Downloads" / "vidclean" / "_work" / "12_shentongjuexing_raw.mp4"
        if not v19111.exists() or not v10586.exists() or not v12.exists():
            self.skipTest("Optional local reference videos not present")

        def _grab_at(video: Path, sec: float):
            cap = cv2.VideoCapture(str(video))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(sec * fps)))
                ok, frame = cap.read()
                self.assertTrue(ok and frame is not None, f"Failed to read {video} at {sec}s")
                return frame
            finally:
                cap.release()

        # Positives: vest/wall mango badge in 19111 t=25.5s (y>250), shirt badge in 10586 t=210.4s (y>300)
        f19_pos = _grab_at(v19111, 25.5)
        pos1 = [b for b in detect_mango_leaf_icons(f19_pos) if b[1] > 250]
        self.assertGreaterEqual(len(pos1), 1, "Expected >=1 mango leaf icon at y>250 in 19111 t=25.5s")

        f10_pos = _grab_at(v10586, 210.4)
        pos2 = [b for b in detect_mango_leaf_icons(f10_pos) if b[1] > 300]
        self.assertGreaterEqual(len(pos2), 1, "Expected >=1 mango leaf icon at y>300 in 10586 t=210.4s")

        # Negatives: pool water + skin at 19111 t=22.1s, campfire+skin at 22.4s, face at 24.6s, and video 12 samples at y>250
        for neg_sec in (22.1, 22.4, 24.6):
            f_neg = _grab_at(v19111, neg_sec)
            neg_hits = [b for b in detect_mango_leaf_icons(f_neg) if b[1] > 250]
            self.assertEqual(len(neg_hits), 0, f"Unexpected FP in 19111 at {neg_sec}s: {neg_hits}")

        for neg_sec in (30.0, 60.0, 90.0, 120.0, 150.0):
            f12_neg = _grab_at(v12, neg_sec)
            neg12 = [b for b in detect_mango_leaf_icons(f12_neg) if b[1] > 250]
            self.assertEqual(len(neg12), 0, f"Unexpected FP in video 12 at {neg_sec}s: {neg12}")

    def test_compute_propainter_windows_full_coverage(self) -> None:
        for t_len in range(2, 70):
            for n_len, n_stride in ((10, 5), (8, 6), (8, 7)):
                covered: set[int] = set()
                for _, nids in compute_propainter_windows(t_len, neighbor_len=n_len, neighbor_stride=n_stride):
                    self.assertGreaterEqual(len(nids), 2)
                    covered.update(nids)
                self.assertEqual(
                    covered,
                    set(range(t_len)),
                    f"Uncovered indices for t_len={t_len}, n_len={n_len}, n_stride={n_stride}",
                )

    def test_choose_dual_logo_mode_and_harmonize(self) -> None:
        import numpy as np
        from vidclean.engines.roi_inpaint import harmonize_inpaint_patch
        from vidclean.pipeline import choose_dual_logo_mode

        # Video-12 v3.6 parity: all invisible-quality floating logos route to temporal ProPainter
        self.assertEqual(choose_dual_logo_mode(0.68, "invisible"), "propainter")
        self.assertEqual(choose_dual_logo_mode(0.45, "invisible"), "propainter")
        self.assertEqual(choose_dual_logo_mode(0.35, "invisible"), "propainter")
        self.assertEqual(choose_dual_logo_mode(0.85, "invisible"), "propainter")
        self.assertEqual(choose_dual_logo_mode(0.85, "fast"), "inpaint")

        orig = np.full((120, 120, 3), 180.0, dtype=np.float32)
        rep = np.full((120, 120, 3), 160.0, dtype=np.float32)
        mask = np.zeros((120, 120), dtype=np.uint8)
        mask[40:80, 40:80] = 255
        out = harmonize_inpaint_patch(orig, rep, mask)
        self.assertAlmostEqual(float(out[60, 60, 0]), 180.0, delta=2.0)

    def test_strict_mango_and_flicker_jump_gate(self) -> None:
        import numpy as np
        from vidclean.brand_ocr import detect_strict_mango_emblems
        from vidclean.prop_clean import decide_prop_protect_mask
        from vidclean.verify import compute_flicker_metrics

        # Warm beige wall + blurry green bokeh must produce 0 strict mango emblem hits
        syn = np.full((360, 640, 3), (120, 170, 210), dtype=np.uint8)
        cv2.circle(syn, (200, 180), 40, (60, 140, 70), -1)
        syn = cv2.GaussianBlur(syn, (15, 15), 5.0)
        self.assertEqual(detect_strict_mango_emblems(syn), [])

        # Background vs clothing protection rule
        pm_bg = np.zeros((360, 640), dtype=np.uint8)
        pm_bg[120:200, 100:150] = 255
        _, rule_bg = decide_prop_protect_mask(syn, (100, 100, 300, 280), pm_bg)
        self.assertEqual(rule_bg, "background")
        pm_cl = np.full((360, 640), 255, dtype=np.uint8)
        _, rule_cl = decide_prop_protect_mask(syn, (280, 160, 360, 210), pm_cl)
        self.assertEqual(rule_cl, "clothing")

        # Synthetic 15Hz stale-frame oval paste regression test (like old 10586 f=151,153) MUST fail jump gate
        base = np.full((160, 240, 3), 120, dtype=np.uint8)
        crops = [base.copy() for _ in range(6)]
        # Add subtle background motion so border isn't completely static noise
        for i in range(6):
            crops[i][:20, :] = np.clip(120 + i * 2, 0, 255)
        crops[1][50:110, 80:160] = 235
        crops[3][50:110, 80:160] = 25
        masks = [np.zeros((160, 240), dtype=np.uint8) for _ in range(6)]
        for m in masks:
            m[50:110, 80:160] = 255
        fl_ratio, max_jump = compute_flicker_metrics(crops, masks)
        self.assertGreater(fl_ratio, 1.15)
        self.assertGreater(max_jump, 2.2)

    def test_bumper_fadein_dot_calibration(self) -> None:
        import numpy as np
        from vidclean.bumper import calibrate_bumper_masks_multi

        # Build 4 synthetic occurrences with different backgrounds + a moving warm yellow fade-in dot at dt=4
        bgs = [(40, 50, 60), (90, 80, 70), (140, 130, 120), (30, 90, 150)]
        raw_occ = []
        for col in bgs:
            occ = {}
            for dt in range(10):
                fr = np.full((240, 320, 3), col, dtype=np.uint8)
                if dt == 4:
                    cv2.circle(fr, (80, 60), 10, (0, 215, 255), -1)  # moving yellow fade-in dot outside midpoint
                if dt >= 6:
                    cv2.rectangle(fr, (130, 100), (210, 140), (0, 220, 255), -1)
                occ[dt] = fr
            raw_occ.append(occ)
        masks = calibrate_bumper_masks_multi(raw_occ, 10, (0, 0, 320, 240))
        self.assertGreater(int((masks[4] > 0).sum()), 100, "Fade-in dot at dt=4 must be masked")
        self.assertGreater(int((masks[8] > 0).sum()), 1000, "Static bumper at dt=8 must be masked")

    def test_cli_clean_help(self) -> None:
        import sys
        res = subprocess.run(
            [sys.executable, "-m", "vidclean.cli", "clean", "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--quality", res.stdout)
        self.assertIn("--json", res.stdout)
        self.assertIn("--work-dir", res.stdout)

    def test_bumper_detect_and_outside_in_chunks(self) -> None:
        import numpy as np
        from vidclean.bumper import detect_center_bumpers, plan_outside_in_chunks

        # Outside-in chunk planner covers every masked frame with chunk length <= 24
        masked = list(range(10, 78))
        chunks = plan_outside_in_chunks(masked, total_len=90, max_chunk=24)
        covered: set[int] = set()
        for a, b in chunks:
            self.assertLessEqual(b - a, 24)
            self.assertGreaterEqual(b - a, 2)
            covered.update(range(a, b))
        self.assertTrue(set(masked).issubset(covered))

        # Synthetic negative vs positive yellow+green center bumper video
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            neg_vid = tdir / "neg.mp4"
            pos_vid = tdir / "pos.mp4"
            _make_synthetic_video(neg_vid)
            self.assertEqual(detect_center_bumpers(neg_vid, 24.0, 72, sample_step=6), [])

            cmd = [
                "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=gray:s=640x360:r=24:d=4",
                "-vf", (
                    "drawbox=x=240:y=120:w=140:h=100:color=yellow@1:t=fill:enable='between(t,1.0,2.5)',"
                    "drawbox=x=290:y=95:w=40:h=35:color=green@1:t=fill:enable='between(t,1.0,2.5)'"
                ),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(pos_vid),
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            wins = detect_center_bumpers(pos_vid, 24.0, 96, sample_step=6)
            self.assertGreaterEqual(len(wins), 1, f"Expected center bumper window, got {wins}")
            self.assertLessEqual(wins[0][0], 30)
            self.assertGreaterEqual(wins[0][1], 54)

    def test_pink_door_protection_rule(self) -> None:
        import numpy as np
        from vidclean.prop_clean import decide_prop_protect_mask

        # Pink door panel (BGR pink ~ (160, 120, 210)) fully covered by person_mask must use pink_door rule
        # and NOT protect the pink panel itself.
        img = np.full((360, 640, 3), (160, 120, 210), dtype=np.uint8)
        pm = np.full((360, 640), 255, dtype=np.uint8)
        prot, rule = decide_prop_protect_mask(img, (180, 80, 440, 300), pm)
        self.assertEqual(rule, "pink_door")
        self.assertEqual(int((prot[120:260, 220:400] > 0).sum()), 0)

    def test_mirrored_mango_and_plant_immunity(self) -> None:
        import numpy as np
        from vidclean.brand_ocr import detect_strict_mango_emblems

        # Synthetic mirrored (left-pointing) play triangle inside yellow mango with green leaf on top
        img = np.full((360, 640, 3), (170, 180, 190), dtype=np.uint8)
        cv2.circle(img, (320, 180), 48, (0, 195, 245), -1)
        # Left-pointing gray desaturated play triangle
        tri = np.array([[338, 158], [338, 202], [298, 180]], dtype=np.int32)
        cv2.fillConvexPoly(img, tri, (130, 130, 130))
        # Green leaf above mango
        cv2.ellipse(img, (328, 122), (16, 10), -30, 0, 360, (40, 145, 55), -1)
        hits = detect_strict_mango_emblems(img)
        self.assertGreaterEqual(len(hits), 1, f"Expected mirrored mango hit, got {hits}")

        # Same mango surrounded by dense green foliage MUST be ignored (plant immunity)
        plant = np.full((360, 640, 3), (45, 130, 55), dtype=np.uint8)
        cv2.circle(plant, (320, 180), 48, (0, 195, 245), -1)
        cv2.fillConvexPoly(plant, tri, (130, 130, 130))
        self.assertEqual(detect_strict_mango_emblems(plant), [])

    def test_corner_banner_sunlit_leaf_immunity(self) -> None:
        import numpy as np
        from vidclean.engines.tracked_dual import BannerSpec
        from vidclean.verify import corner_banner_audit

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            raw_v = tdir / "raw.mp4"
            cln_v = tdir / "cln.mp4"
            # Sunlit yellow-green foliage (HSV H~34) must NOT trigger corner_banner_audit
            bgr_leaf = np.full((120, 200, 3), (40, 190, 165), dtype=np.uint8)  # yellow-green ~ H=34
            raw_b = np.full((120, 200, 3), (0, 200, 250), dtype=np.uint8)
            for p, arr in ((raw_v, raw_b), (cln_v, bgr_leaf)):
                vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (200, 120))
                for _ in range(3):
                    vw.write(arr)
                vw.release()
            spec = BannerSpec(
                side="R", x=0, y=0, w=200, h=120,
                feather=np.ones((120, 200), dtype=np.float32),
                bin_mask=np.ones((120, 200), dtype=np.float32),
            )
            res = corner_banner_audit(cln_v, {"R": spec}, raw_path=raw_v)
            self.assertEqual(res["corner_hits"], 0)
            self.assertTrue(res["passed"])

    def test_compute_present_mask_expands_lead_in_within_segment(self) -> None:
        import numpy as np
        from vidclean.engines.tracked_dual import _compute_present_mask

        n = 260
        valid = np.ones(n, dtype=bool)
        valid[40] = False  # hard boundary before side=1 active run
        side = np.zeros(n, dtype=np.int32)
        side[41:200] = 1
        side[200:] = 2  # side flip boundary at 200
        # Gap > 30f between frame 70 (low) and frame 140 (high); lead-in frames 105..139 must be covered
        traj = {
            "valid": valid,
            "side": side,
            "anchor_frames": np.array([60, 70, 140, 150, 160, 175], dtype=np.int32),
            "anchor_scores": np.array([0.05, 0.05, 0.50, 0.55, 0.60, 0.50], dtype=np.float32),
        }
        pres = _compute_present_mask(traj)
        # Split between 70 and 140 is at 105 -> active [105, 200) expands -30f to [75, 200)
        self.assertTrue(bool(pres[75]))
        self.assertTrue(bool(pres[100]))
        self.assertTrue(bool(pres[140]))
        self.assertFalse(bool(pres[74]))
        self.assertFalse(bool(pres[40]))
        # Must NOT bleed across side flip at 200
        self.assertFalse(bool(pres[200]))


if __name__ == "__main__":
    unittest.main()
