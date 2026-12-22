"""Unit tests for the V4 quality-first pipeline building blocks (no MPS / no real video needed)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from vidclean import encode as enc
from vidclean.v4.orb import OrbDet, OrbTrack, link_tracks, track_masks
from vidclean.v4.sprite_lock import SpriteSeg, _fit_segments


class _FakePP:
    """Stand-in for ProPainter: fills masked pixels with a constant so compositing can be checked."""

    def inpaint_clip(self, crops, masks, **_):
        out = []
        for c, m in zip(crops, masks):
            r = c.copy()
            r[m > 127] = (10, 200, 30)
            out.append(r)
        return out


class LosslessIntermediateTest(unittest.TestCase):
    def test_flag_routes_to_ffv1_and_restores(self):
        from types import SimpleNamespace

        info = SimpleNamespace(codec_name="hevc", pix_fmt="yuv420p", color_space="bt709", color_primaries="bt709",
                               color_transfer="bt709", color_range="tv", width=1280, height=720, bit_rate=None)
        self.assertNotIn("ffv1", enc.build_video_encode_args(info))
        with enc.lossless_intermediates():
            self.assertIn("ffv1", enc.build_video_encode_args(info))
            self.assertEqual(enc.build_encode_vf(info), [])
        self.assertNotIn("ffv1", enc.build_video_encode_args(info))

    def test_ffv1_bgr0_roundtrip_is_exact(self):
        rng = np.random.default_rng(1)
        frames = [rng.integers(0, 256, (48, 64, 3), dtype=np.uint8) for _ in range(5)]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "s.mp4"
            p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "64x48",
                                  "-r", "30", "-i", "pipe:0", *enc._FFV1_ARGS, str(out)], stdin=subprocess.PIPE)
            for f in frames:
                p.stdin.write(f.tobytes())
            p.stdin.close()
            p.wait()
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
                                 capture_output=True, check=True).stdout
            dec = np.frombuffer(raw, np.uint8).reshape(-1, 48, 64, 3)
            self.assertEqual(len(dec), 5)
            for a, b in zip(frames, dec):
                self.assertTrue(np.array_equal(a, b))


class OrbTrackTest(unittest.TestCase):
    def test_link_fast_orb_and_reject_far_jumps(self):
        dets = [OrbDet(t, 100 + 60 * t, 300 - 40 * t, 14, 80) for t in range(6)]
        dets.append(OrbDet(3, 1200, 50, 14, 80))  # unrelated blob
        tracks = link_tracks(dets)
        longest = max(tracks, key=lambda tr: len(tr.dets))
        self.assertEqual([d.t for d in longest.dets], list(range(6)))

    def test_masks_cover_motion_swept_orb(self):
        tr = OrbTrack([OrbDet(0, 100, 100, 12, 80), OrbDet(1, 180, 100, 12, 80)])
        m = track_masks(tr, 240, 320)
        self.assertGreater(m[0][100, 100], 0)
        self.assertGreater(m[0][100, 135], 0)  # half-way towards next position (motion blur)
        self.assertEqual(m[0][100, 300], 0)


class SpriteSegmentTest(unittest.TestCase):
    def test_linear_drift_extends_over_whole_pass(self):
        anchors = [(t, 0.9, int(round(293 + 1.5625 * (t - 2968))), int(round(172 + 0.875 * (t - 2968)))) for t in range(2968, 3070, 3)]
        shot_of = {t: (0 if t < 3020 else 1) for t in range(4082)}
        segs = _fit_segments(anchors, shot_of, 1280, 720, 130, 64, 4082)
        self.assertEqual(len(segs), 1)
        s = segs[0]
        self.assertAlmostEqual(s.vx, 1.5625, places=2)
        self.assertAlmostEqual(s.vy, 0.875, places=2)
        self.assertLess(s.t0, 2968 - 150)  # extended back towards the entry corner
        self.assertGreater(s.t1, 3400)
        self.assertEqual(s.n_shots, 2)
        self.assertFalse(s.flipped)

    def test_pos_model(self):
        s = SpriteSeg(0, 10, 5.0, 7.0, 1.0, -0.5, 6, 2, flipped=True)
        self.assertEqual(s.pos(4), (9.0, 5.0))
        self.assertTrue(s.flipped)

    def test_dual_orientation_sprite_mask_flips(self):
        from vidclean.v4.sprite_lock import LockedSprite, sprite_masks_for_frame

        mask = np.zeros((10, 20), dtype=np.uint8)
        mask[2:6, 1:5] = 255  # left side only
        sp = LockedSprite("tp", np.zeros((10, 20), dtype=np.uint8), mask, [SpriteSeg(0, 10, 10, 10, 0, 0, 10, 2, flipped=True)], [])
        m = sprite_masks_for_frame(sp, 5, 40, 60)
        self.assertIsNotNone(m)
        self.assertEqual(int(m[13, 12]), 0)
        self.assertEqual(int(m[13, 27]), 255)  # mirrored to right side

    def test_velocity_locked_passes_finds_flipped_pass(self):
        from vidclean.v4.sprite_lock import _velocity_locked_passes

        vx, vy = 1.5, 0.8
        base = SpriteSeg(2700, 3500, -4000.0, -2100.0, vx, vy, 80, 3, flipped=True)
        scan_fwd = [(t, 0.25 if 3800 <= t <= 3860 and t % 4 == 0 else 0.05, int(round(-5700 + vx * t)), int(round(-3040 + vy * t))) for t in range(4082)]
        scan_mir = [(t, 0.05, 0, 0) for t in range(4082)]
        extra = _velocity_locked_passes(scan_fwd, scan_mir, [base], {t: t // 200 for t in range(4082)}, 1280, 720, 130, 64, 4082)
        self.assertEqual(len(extra), 1)
        self.assertFalse(extra[0].flipped)
        self.assertLessEqual(extra[0].t0, 3800)
        self.assertGreaterEqual(extra[0].t1, 3860)


class PillBannerTest(unittest.TestCase):
    def test_complete_banner_box_extends_right_marquee_to_edge(self):
        from types import SimpleNamespace
        from vidclean.v4.pill_v4 import _complete_banner_box

        bn_mask = np.zeros((160, 400), dtype=np.uint8)
        bn_mask[10:90, 20:360] = 255
        bn = SimpleNamespace(side="R", x=880, y=0, w=400, h=160, mask=bn_mask)
        out = _complete_banner_box(bn, 1280, 720, banner_grow=4)
        self.assertGreater(int(out[40, 1278]), 0)  # reaches frame right edge
        self.assertEqual(int(out[40, 100]), 0)


class GatesCutAndIconTest(unittest.TestCase):
    def test_gate_detail_temporal_skips_cut_frame(self):
        from vidclean.v4 import gates

        # Build two tiny synthetic lossless clips with a hard cut at frame 3
        with tempfile.TemporaryDirectory() as td:
            p_raw, p_out = Path(td) / "raw.mp4", Path(td) / "out.mp4"
            rng = np.random.default_rng(9)
            a = rng.integers(0, 60, (120, 160, 3), dtype=np.uint8)
            b = rng.integers(180, 255, (120, 160, 3), dtype=np.uint8)
            frs_r = [a, a, a, b, b, b]
            frs_o = [f.copy() for f in frs_r]
            for i in range(6):
                frs_o[i][30:60, 50:90] = 128  # changed patch so component is evaluated
            for path, frs in ((p_raw, frs_r), (p_out, frs_o)):
                p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "160x120", "-r", "30", "-i", "pipe:0", *enc._FFV1_ARGS, str(path)], stdin=subprocess.PIPE)
                for f in frs:
                    p.stdin.write(f.tobytes())
                p.stdin.close()
                p.wait()
            from types import SimpleNamespace
            info = SimpleNamespace(width=160, height=120, fps=30.0, r_frame_rate="30/1", color_space="bt709", color_range="tv", color_primaries="bt709", color_transfer="bt709", codec_name="ffv1", pix_fmt="bgr0")
            rep_cut = gates.gate_detail_temporal(p_raw, p_out, info, cuts={3})
            self.assertEqual(rep_cut["temporal"]["n_flags"], 0)

    def test_gate_ocr_fails_on_icon_hits(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from vidclean.v4 import gates

        info = SimpleNamespace(width=160, height=120, fps=30.0, r_frame_rate="30/1", color_space="bt709", color_range="tv", color_primaries="bt709", color_transfer="bt709")
        fake_fr = np.zeros((120, 160, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as td, \
             patch("vidclean.v4.gates.iter_frames", return_value=iter([(0, fake_fr)])), \
             patch("vidclean.v4.gates._ocr_both", return_value=(0, [], [(10, 10, 40, 40)])):
            rep = gates.gate_ocr(Path(td) / "x.mp4", info, Path(td) / "o.jpg", step=1, workers=1)
        self.assertFalse(rep["passed"])
        self.assertEqual(rep["icon_hits"], 1)


class FillCompositeTest(unittest.TestCase):
    def test_pixels_outside_mask_are_byte_identical(self):
        from vidclean.v4.fill import fill_masked

        rng = np.random.default_rng(3)
        frames = {t: rng.integers(0, 256, (120, 160, 3), dtype=np.uint8) for t in range(10)}
        orig = {t: f.copy() for t, f in frames.items()}
        masks = {}
        for t in range(3, 7):
            m = np.zeros((120, 160), np.uint8)
            m[50:60, 70:90] = 255
            masks[t] = m
        patches = fill_masked(_FakePP(), frames, masks, set(), chunk=8, ctx=2, feather=1.0)
        self.assertEqual(sorted(patches), [3, 4, 5, 6])
        for t in range(10):
            far = np.ones((120, 160), bool)
            far[44:66, 64:96] = False
            self.assertTrue(np.array_equal(frames[t][far], orig[t][far]))
        self.assertTrue(np.all(frames[4][55, 80] == (10, 200, 30)))

    def test_cut_splits_clip(self):
        from vidclean.v4.fill import _shot_ids

        sid = _shot_ids(list(range(10)), {5})
        self.assertEqual(sid[4], sid[0])
        self.assertNotEqual(sid[5], sid[4])

    def test_only_frames_masks_lookahead_without_mutating_future(self):
        from vidclean.v4.fill import fill_masked

        seen_masks = {}

        class _RecordPP:
            def inpaint_clip(self, crops, masks, **_):
                seen_masks["n"] = len(masks)
                seen_masks["future_nonzero"] = int((masks[-1] > 0).sum())
                return [np.full_like(c, 222) for c in crops]

        frames = {t: np.zeros((64, 80, 3), dtype=np.uint8) for t in range(8)}
        masks = {}
        for t in range(2, 7):
            m = np.zeros((64, 80), np.uint8)
            m[20:30, 30:50] = 255
            masks[t] = m
        orig_future = frames[6].copy()
        fill_masked(_RecordPP(), frames, masks, set(), chunk=4, ctx=2, feather=1.0, only_frames={2, 3, 4})
        self.assertGreater(seen_masks.get("future_nonzero", 0), 0)  # lookahead frame 6 received mask
        self.assertTrue(np.array_equal(frames[6], orig_future))  # future frame itself not mutated
        self.assertEqual(int(frames[3][25, 40, 0]), 222)  # core frame filled

    def test_cross_chunk_clears_done_prefix_mask(self):
        from vidclean.v4.fill import fill_masked

        calls = []

        class _TracePP:
            def inpaint_clip(self, crops, masks, **_):
                calls.append([int((m > 0).sum()) for m in masks])
                return [np.full_like(c, 180) for c in crops]

        frames = {t: np.zeros((64, 80, 3), dtype=np.uint8) for t in range(10)}
        masks = {}
        for t in range(2, 8):
            m = np.zeros((64, 80), np.uint8)
            m[20:30, 30:50] = 255
            masks[t] = m
        fill_masked(_TracePP(), frames, masks, set(), chunk=3, ctx=2, feather=1.0)
        self.assertEqual(len(calls), 2)
        # Chunk 2 core=[5,6,7], clip=[3,4,5,6,7,8,9]; frames 3,4 were done by chunk 1 -> mask 0!
        self.assertEqual(calls[1][0], 0)
        self.assertEqual(calls[1][1], 0)
        self.assertGreater(calls[1][2], 0)  # frame 5 still masked
        self.assertGreater(calls[0][-1], 0)  # chunk 1 lookahead frame 6 is uncleaned -> still masked!

    def test_inpaint_backoff_splits_after_exiting_except(self):
        from vidclean.v4.fill import _inpaint_params, _inpaint_with_backoff

        seen = []

        class _OomOnLong:
            def inpaint_clip(self, crops, mks, **kw):
                seen.append((len(crops), kw.get("neighbor_len"), kw.get("raft_iters")))
                if len(crops) >= 20:
                    raise RuntimeError("MPS backend out of memory")
                return [np.full_like(c, 150) for c in crops]

        params = _inpaint_params()
        crops = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(24)]
        mks = [np.full((64, 64), 255, dtype=np.uint8) for _ in range(24)]
        res = _inpaint_with_backoff(_OomOnLong(), crops, mks)
        self.assertEqual(len(res), 24)
        self.assertTrue(any(n < 20 for n, _, _ in seen))
        self.assertEqual(seen[0], (24, params["neighbor_len"], params["raft_iters"]))

    def test_static_donor_fill_skips_propainter_and_falls_back_on_motion(self):
        from vidclean.v4.fill import fill_masked

        called = {"n": 0}

        class _CountPP:
            def inpaint_clip(self, crops, masks, **_):
                called["n"] += 1
                return [np.full_like(c, 200) for c in crops]

        rng = np.random.default_rng(11)
        bg = rng.integers(30, 180, (96, 128, 3), dtype=np.uint8)
        # Static shot: moving mask across 6 frames -> >=3 donors everywhere -> ProPainter skipped
        static_fr = {t: bg.copy() for t in range(6)}
        masks = {}
        for t in range(6):
            m = np.zeros((96, 128), np.uint8)
            m[30:50, 20 + t * 14 : 34 + t * 14] = 255
            static_fr[t][m > 0] = (0, 255, 255)
            masks[t] = m
        fill_masked(_CountPP(), static_fr, masks, set(), chunk=6, ctx=0, feather=1.0)
        self.assertEqual(called["n"], 0)
        self.assertTrue(np.allclose(static_fr[2][35:45, 50:58], bg[35:45, 50:58], atol=1))

        # Moving background -> must fall back to ProPainter
        moving_fr = {t: np.roll(bg, t * 5, axis=1) for t in range(6)}
        fill_masked(_CountPP(), moving_fr, masks, set(), chunk=6, ctx=0, feather=1.0)
        self.assertGreater(called["n"], 0)

    def test_heal_masks_filters_mild_g5_flags(self):
        from types import SimpleNamespace
        from vidclean.v4.gates import SpriteProbe
        from vidclean.v4.run import heal_masks_from_gates

        info = SimpleNamespace(width=80, height=60)
        pr = SpriteProbe("sp_a", np.zeros((8, 8), np.float32), np.zeros((8, 8), np.float32), {10: (20.0, 20.0)})
        smap = {"sp_a": np.full((8, 8), 255, np.uint8)}
        mild_rep = {"g2_sprites": {"sprites": {}}, "g5_temporal": {"flags": [{"frame": 10, "fter": 2.8, "e_in": 8.0}]}}
        sev_rep = {"g2_sprites": {"sprites": {}}, "g5_temporal": {"flags": [{"frame": 10, "fter": 4.5, "e_in": 15.0}]}}
        self.assertEqual(heal_masks_from_gates(mild_rep, info, [pr], smap, 0), {})
        self.assertIn(10, heal_masks_from_gates(sev_rep, info, [pr], smap, 0))

    def test_restore_subtitles_rejects_occluded_donor_outside_target(self):
        from vidclean.v4.pill_v4 import _find_sub_donor, _glyph_map, restore_subtitles

        h, w = 100, 160
        orig = {t: np.full((h, w, 3), 100, dtype=np.uint8) for t in range(5)}
        # Draw white text with jet-black border across subtitle band (y=82..94) on ALL frames
        for t in range(5):
            orig[t][82:94, 20:140] = (10, 10, 10)
            orig[t][85:91, 24:136] = (245, 245, 245)
        filled = {t: fr.copy() for t, fr in orig.items()}
        filled[1][80:96, 50:90] = (100, 100, 100)  # wiped by pill fill
        masks = {t: np.zeros((h, w), np.uint8) for t in range(5)}
        for t in range(5):
            masks[t][80:96, 50:90] = 255
        # Donor lookup alone rejects every occluded frame outside target
        reg = masks[1][75:] > 0
        outside = np.ones_like(reg) & ~reg
        self.assertIsNone(_find_sub_donor(1, orig, masks, 75, reg, _glyph_map(orig[1][75:]), outside, set(), 4))
        # Direct opaque-over-pill fallback still rescues the real white+jet-black subtitle
        st = restore_subtitles(filled, orig, masks, band_y=75, search=4, target_frames={1})
        self.assertEqual(st["restored"], 1)
        self.assertEqual(st["direct_restored"], 1)
        self.assertEqual(st["unresolved"], [])
        self.assertGreater(int(filled[1][88, 70, 0]), 230)

    def test_restore_subtitles_ignores_dim_pill_text(self):
        from vidclean.v4.pill_v4 import restore_subtitles

        h, w = 100, 160
        orig = {t: np.full((h, w, 3), 100, dtype=np.uint8) for t in range(5)}
        # Dim glass-pill-like text (V=200 on V=65, no jet-black outline)
        for t in range(5):
            orig[t][82:94, 52:88] = (65, 65, 65)
            orig[t][85:91, 56:84] = (200, 200, 200)
        filled = {t: np.full((h, w, 3), 100, dtype=np.uint8) for t in range(5)}
        masks = {t: np.zeros((h, w), np.uint8) for t in range(5)}
        for t in range(5):
            masks[t][80:96, 50:90] = 255
        st = restore_subtitles(filled, orig, masks, band_y=75, search=4, target_frames={1})
        self.assertEqual(st["restored"], 0)
        self.assertEqual(st["direct_restored"], 0)

    def test_pill_prop_masks_scopes_glyphs_to_sweep_and_prefix(self):
        from vidclean.v4.pill_v4 import _pill_prop_masks

        h, w, band_y = 100, 160, 70
        orig = {t: np.full((h, w, 3), 100, dtype=np.uint8) for t in range(6)}
        # Draw white+black glyph inside sweep (x=60..90, y=80..90) on prefix t=0 and lookahead t=4,
        # AND a far glyph outside sweep (x=5..30, y=80..90) on t=4.
        for t in (0, 4):
            orig[t][78:92, 58:92] = (10, 10, 10)
            orig[t][81:89, 61:89] = (245, 245, 245)
            orig[t][78:92, 4:30] = (10, 10, 10)
            orig[t][81:89, 7:27] = (245, 245, 245)
        masks = {}
        for t in (2, 3):
            m = np.zeros((h, w), np.uint8)
            m[75:92, 55:95] = 255
            masks[t] = m
        masks[4] = np.zeros((h, w), np.uint8)
        prop = _pill_prop_masks(masks, orig, core_lo=2, core_hi=3, ctx=2, band_y=band_y)
        self.assertIn(0, prop)
        self.assertGreater(int(prop[0][85, 70]), 0)  # prefix glyph masked
        self.assertGreater(int(prop[4][85, 70]), 0)  # lookahead glyph inside sweep masked
        self.assertEqual(int(prop[4][85, 15]), 0)    # far glyph outside sweep NOT masked
        # When pill is above band_y, sub_m is returned untouched
        hi_m = {2: np.zeros((h, w), np.uint8)}
        hi_m[2][10:30, 50:100] = 255
        self.assertIs(_pill_prop_masks(hi_m, orig, core_lo=2, core_hi=2, ctx=1, band_y=band_y)[2], hi_m[2])


class TrackedDualTrajRepairTest(unittest.TestCase):
    def test_present_mask_rescues_strong_tail_anchors(self):
        from vidclean.engines.tracked_dual import _compute_present_mask

        n = 320
        af = np.arange(0, n, 3, dtype=np.int32)
        asc = np.full(len(af), 0.10, dtype=np.float32)
        tail_mask = af >= 299
        asc[tail_mask] = 0.55  # 7 strong anchors near tail
        traj = {
            "valid": np.ones(n, dtype=bool),
            "side": np.ones(n, dtype=np.uint8),
            "anchor_frames": af,
            "anchor_scores": asc,
        }
        pres = _compute_present_mask(traj)
        self.assertFalse(bool(np.any(pres[:291])))
        self.assertTrue(bool(np.all(pres[299:320])))

    def test_repair_traj_gaps_bridges_short_flicker_gap(self):
        from vidclean.engines.tracked_dual import repair_traj_gaps

        n = 40
        valid = np.ones(n, dtype=bool)
        valid[18:23] = False  # 5-frame dropout
        x = np.linspace(100.0, 178.0, n, dtype=np.float32)
        y = np.linspace(50.0, 89.0, n, dtype=np.float32)
        x[18:23] = 0.0
        y[18:23] = 0.0
        af = np.arange(0, n, 3, dtype=np.int32)
        ax = np.linspace(100.0, 178.0, n, dtype=np.float32)[af]
        ay = np.linspace(50.0, 89.0, n, dtype=np.float32)[af]
        asc = np.full(len(af), 0.75, dtype=np.float32)
        traj = {
            "x": x,
            "y": y,
            "side": np.zeros(n, dtype=np.uint8),
            "sprite_side": np.ones(n, dtype=np.uint8),
            "valid": valid,
            "anchor_frames": af,
            "anchor_x": ax,
            "anchor_y": ay,
            "anchor_scores": asc,
        }
        repaired = repair_traj_gaps(traj)
        self.assertTrue(bool(np.all(repaired["valid"][18:23])))
        self.assertTrue(bool(np.all(repaired["present"][18:23])))
        self.assertTrue(np.allclose(repaired["x"][18:23], np.linspace(100.0, 178.0, n)[18:23], atol=0.5))
        self.assertTrue(np.allclose(repaired["y"][18:23], np.linspace(50.0, 89.0, n)[18:23], atol=0.5))


class OrbConsensusAndGateTieBreakTest(unittest.TestCase):
    def test_fill_track_gaps_interpolates_internal_missing_frame(self):
        from vidclean.v4.orb import _fill_track_gaps

        tr = OrbTrack([OrbDet(45, 620.0, 120.0, 24.0, 40.0), OrbDet(47, 624.0, 130.0, 24.0, 70.0)])
        _fill_track_gaps(tr)
        self.assertEqual([d.t for d in tr.dets], [45, 46, 47])
        self.assertAlmostEqual(tr.dets[1].cx, 622.0, places=2)
        self.assertAlmostEqual(tr.dets[1].cy, 125.0, places=2)
        self.assertTrue(tr.dets[1].weak)

    def test_unify_across_occurrences_projects_locked_tracks_and_rejects_unrelated(self):
        from vidclean.v4.orb import _unify_across_occurrences

        wins = [(45, 120), (1845, 1920), (3645, 3720)]
        t0 = OrbTrack([OrbDet(45 + dt, 620.0 + dt, 130.0 - dt, 24.0, 90.0) for dt in range(-18, 5)])
        # Occ 1 missing fade-in dt=-18..-16 and apex dt=0..4
        t1 = OrbTrack([OrbDet(1845 + dt, 621.0 + dt, 131.0 - dt, 24.0, 80.0) for dt in range(-15, 0)])
        small = {a + dt: np.zeros((16, 16, 3), dtype=np.uint8) for a, _ in wins for dt in range(-20, 15)}
        uni = _unify_across_occurrences([t0, t1], wins, small)
        self.assertEqual(len(uni), 3)
        t1_ts = [d.t for d in uni[1].dets]
        self.assertIn(1845 - 18, t1_ts)
        self.assertIn(1845 + 4, t1_ts)
        self.assertEqual(len(uni[2].dets), 23)  # projected onto Occ 2 too

        # Unrelated tracks (>50px apart) must NOT be unified
        far = OrbTrack([OrbDet(1845 + dt, 200.0 + dt, 400.0 - dt, 24.0, 80.0) for dt in range(-15, 5)])
        kept = _unify_across_occurrences([t0, far], wins, small)
        self.assertEqual(len(kept), 2)
        self.assertAlmostEqual(kept[1].dets[0].cx, 185.0, places=2)

    def test_gate_structure_prefers_zero_lag_on_tie(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from vidclean.v4 import gates

        info = SimpleNamespace(
            width=64, height=48, fps=30.0, r_frame_rate="30/1",
            color_space="bt709", color_range="tv", has_audio=True,
        )
        fr_a = np.full((48, 64, 3), 100, dtype=np.uint8)
        fr_b = fr_a.copy()
        fr_b[10:20, 10:20] = 102  # tiny difference simulating 0.06dB static near-tie
        seq = [(i, fr_a if i == 2 else fr_b) for i in range(6)]
        with patch("vidclean.v4.io.count_frames", return_value=6), \
             patch("vidclean.probe.probe_video", return_value=info), \
             patch("vidclean.v4.gates.iter_frames", side_effect=lambda *a, **kw: iter(seq)):
            rep = gates.gate_structure(Path("raw.mp4"), Path("out.mp4"), info, n_samples=1)
        self.assertEqual(rep["lag_nonzero"], 0)
        self.assertTrue(rep["passed"])


class GatesG4G5CalibrationTest(unittest.TestCase):
    def test_g4_skips_dark_and_single_edge_but_fails_real_blur(self):
        import cv2
        from vidclean.v4.gates import _eval_components

        h, w = 160, 160
        rng = np.random.default_rng(7)
        m = np.zeros((h, w), dtype=np.uint8)
        m[60:100, 60:100] = 1
        # 1) Pitch-black interior surrounded by bright texture -> skipped
        gray_dark = rng.integers(80, 220, (h, w), dtype=np.uint8)
        gray_dark[55:105, 55:105] = 12
        lap_d = cv2.Laplacian(gray_dark.astype(np.float32), cv2.CV_32F, ksize=3)
        acc_d = {"detail": [], "detail_warn": [], "temporal": [], "worst_ratio": 9.9, "worst_fter": 0.0}
        _eval_components(0, m, lap_d, gray_dark, None, None, acc_d)
        self.assertEqual(acc_d["detail"], [])

        # 2) Smooth interior with sharp edge on only 1 side (bottom) -> skipped
        gray_1s = np.full((h, w), 120, dtype=np.uint8)
        gray_1s[105:, :] = rng.integers(40, 220, (h - 105, w), dtype=np.uint8)
        lap_1s = cv2.Laplacian(gray_1s.astype(np.float32), cv2.CV_32F, ksize=3)
        acc_1s = {"detail": [], "detail_warn": [], "temporal": [], "worst_ratio": 9.9, "worst_fter": 0.0}
        _eval_components(0, m, lap_1s, gray_1s, None, None, acc_1s)
        self.assertEqual(acc_1s["detail"], [])

        # 3) Blurred patch surrounded on all 4 sides by high-texture noise -> hard FAIL
        gray_b = rng.integers(40, 220, (h, w), dtype=np.uint8)
        gray_b[56:104, 56:104] = 128
        lap_b = cv2.Laplacian(gray_b.astype(np.float32), cv2.CV_32F, ksize=3)
        acc_b = {"detail": [], "detail_warn": [], "temporal": [], "worst_ratio": 9.9, "worst_fter": 0.0}
        _eval_components(0, m, lap_b, gray_b, None, None, acc_b)
        self.assertEqual(len(acc_b["detail"]), 1)

    def test_g5_ignores_raw_overlay_flow_bias_but_catches_out_flicker(self):
        from types import SimpleNamespace
        from vidclean.v4 import gates

        def _write(path: Path, frs: list[np.ndarray]) -> None:
            p = subprocess.Popen(
                ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "160x120", "-r", "30", "-i", "pipe:0", *enc._FFV1_ARGS, str(path)],
                stdin=subprocess.PIPE,
            )
            for f in frs:
                p.stdin.write(f.tobytes())
            p.stdin.close()
            p.wait()

        with tempfile.TemporaryDirectory() as td:
            p_raw, p_out, p_flk = Path(td) / "r.mp4", Path(td) / "o.mp4", Path(td) / "f.mp4"
            base = np.full((120, 160, 3), 90, dtype=np.uint8)
            raw_frs, out_frs, flk_frs = [], [], []
            for i in range(4):
                r = base.copy()
                r[30:70, 20 + i * 25 : 55 + i * 25] = 240  # fast opaque bright moving block in RAW
                raw_frs.append(r)
                out_frs.append(base.copy())  # spotless static OUT
                fk = base.copy()
                if i % 2 == 1:
                    fk[30:70, 40:90] = 170  # real temporal flicker in OUT
                flk_frs.append(fk)
            _write(p_raw, raw_frs)
            _write(p_out, out_frs)
            _write(p_flk, flk_frs)
            info = SimpleNamespace(width=160, height=120, fps=30.0, r_frame_rate="30/1", color_space="bt709", color_range="tv", color_primaries="bt709", color_transfer="bt709", codec_name="ffv1", pix_fmt="bgr0")
            self.assertEqual(gates.gate_detail_temporal(p_raw, p_out, info)["temporal"]["n_flags"], 0)
            self.assertGreater(gates.gate_detail_temporal(p_raw, p_flk, info)["temporal"]["n_flags"], 0)


if __name__ == "__main__":
    unittest.main()
