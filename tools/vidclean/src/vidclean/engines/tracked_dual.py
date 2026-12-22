"""Dual-watermark engine: offline trajectory tracking + batched LaMa MPS inpainting."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

from vidclean.brand_ocr import (
    build_dark_outline_protect_mask,
    detect_mango_leaf_icons,
    expand_block,
    group_brand_boxes,
    is_brand,
    ocr_frame,
)
from vidclean.encode import build_audio_copy_args, build_decode_vf, build_encode_vf, build_video_encode_args
from vidclean.engines.roi_inpaint import (
    LAMA_WEIGHT_PATH,
    LAMA_WEIGHT_URL,
    PROPAINTER_DIR,
    _download_if_missing,
    harmonize_inpaint_patch as _harmonize_inpaint_patch,
    setup_ai,
)
from vidclean.probe import VideoInfo


@dataclass(slots=True)
class BannerSpec:
    side: str  # "L" | "R"
    x: int
    y: int
    w: int
    h: int
    feather: np.ndarray  # float32 (h, w) in [0, 1]
    bin_mask: np.ndarray  # float32 (h, w) 0 or 1


@dataclass(slots=True)
class LogoSprite:
    side: str  # "L" | "R"
    alpha: np.ndarray  # float32 (th, tw)
    wm_bgr: np.ndarray  # float32 (th, tw, 3)
    gx: np.ndarray  # float32 (th, tw)
    gy: np.ndarray  # float32 (th, tw)


def _yellow_score(bgr_patch: np.ndarray) -> int:
    hsv = cv2.cvtColor(bgr_patch, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 120)
    return int(mask.sum())


def _classify_frame_side(frame: np.ndarray) -> str:
    h, w = frame.shape[:2]
    top_h = min(h, 210)
    yl = _yellow_score(frame[:top_h, : int(w * 0.45)])
    yr = _yellow_score(frame[:top_h, int(w * 0.55) :])
    return "L" if yl >= yr else "R"


def _sprite_has_brand(sp: LogoSprite) -> bool:
    """Return True if sprite alpha rendered at 2x passes Apple Vision OCR is_brand (direct or fliplr)."""
    mx = float(sp.alpha.max())
    if mx <= 1e-6:
        return False
    gray = np.clip(sp.alpha / mx * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    big = cv2.resize(bgr, (max(16, bgr.shape[1] * 2), max(16, bgr.shape[0] * 2)), interpolation=cv2.INTER_CUBIC)
    for txt, _, _ in ocr_frame(big):
        if is_brand(txt):
            return True
    flip_big = np.ascontiguousarray(np.fliplr(big))
    for txt, _, _ in ocr_frame(flip_big):
        if is_brand(txt):
            return True
    return False


def _sprite_from_alpha(alpha: np.ndarray, side: str) -> LogoSprite:
    a = alpha.astype(np.float32)
    wm_bgr = np.full((a.shape[0], a.shape[1], 3), 218.0, dtype=np.float32)
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    return LogoSprite(side=side, alpha=a, wm_bgr=wm_bgr, gx=gx, gy=gy)


def _pick_orientation_for_sides(
    video_path: Path,
    src_alpha: np.ndarray,
    target_sides: list[str],
) -> dict[str, tuple[np.ndarray, str, float, float]]:
    """Score raw vs fliplr src_alpha on 24 evenly sampled frames per target_side via 0.5x Sobel match."""
    cand_raw = src_alpha
    cand_flip = np.ascontiguousarray(np.fliplr(src_alpha))
    out: dict[str, tuple[np.ndarray, str, float, float]] = {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        for s in target_sides:
            out[s] = (cand_flip, "fliplr", -1.0, -1.0)
        return out

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    hw, hh = max(64, w // 2), max(64, h // 2)
    sx, sy = w / float(hw), h / float(hh)

    def _half_sobel(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ah = cv2.resize(a, (max(8, int(round(a.shape[1] / sx))), max(8, int(round(a.shape[0] / sy)))), interpolation=cv2.INTER_AREA)
        return cv2.Sobel(ah, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ah, cv2.CV_32F, 0, 1, ksize=3)

    t_raw = _half_sobel(cand_raw)
    t_flip = _half_sobel(cand_flip)
    sampled_by_side: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {s: [] for s in target_sides}
    for fi in np.linspace(int(total * 0.10), int(total * 0.90), 24, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, f = cap.read()
        if not ok or f is None:
            continue
        fs = _classify_frame_side(f)
        if fs not in sampled_by_side:
            continue
        hf = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (hw, hh), interpolation=cv2.INTER_AREA).astype(np.float32)
        sampled_by_side[fs].append((cv2.Sobel(hf, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(hf, cv2.CV_32F, 0, 1, ksize=3)))
    cap.release()

    for s in target_sides:
        frames_s = sampled_by_side[s]
        if not frames_s:
            out[s] = (cand_flip, "fliplr", -1.0, -1.0)
            continue
        scores_raw: list[float] = []
        scores_flip: list[float] = []
        for gx_m, gy_m in frames_s:
            if gx_m.shape[0] >= t_raw[0].shape[0] and gx_m.shape[1] >= t_raw[0].shape[1]:
                r1 = (cv2.matchTemplate(gx_m, t_raw[0], cv2.TM_CCOEFF_NORMED) + cv2.matchTemplate(gy_m, t_raw[1], cv2.TM_CCOEFF_NORMED)) * 0.5
                scores_raw.append(float(cv2.minMaxLoc(r1)[1]))
            if gx_m.shape[0] >= t_flip[0].shape[0] and gx_m.shape[1] >= t_flip[0].shape[1]:
                r2 = (cv2.matchTemplate(gx_m, t_flip[0], cv2.TM_CCOEFF_NORMED) + cv2.matchTemplate(gy_m, t_flip[1], cv2.TM_CCOEFF_NORMED)) * 0.5
                scores_flip.append(float(cv2.minMaxLoc(r2)[1]))
        med_raw = float(np.median(scores_raw)) if scores_raw else -1.0
        med_flip = float(np.median(scores_flip)) if scores_flip else -1.0
        if med_flip >= med_raw:
            out[s] = (cand_flip, "fliplr", med_flip, med_raw)
        else:
            out[s] = (cand_raw, "raw", med_flip, med_raw)
    return out


def _bootstrap_bad_sides(video_path: Path, sprites: dict[str, LogoSprite]) -> dict[str, LogoSprite]:
    """Validate each side sprite via OCR; replace bad sides by scoring good side (raw/fliplr) on 24 frames."""
    ocr_ok = {k: _sprite_has_brand(sp) for k, sp in sprites.items()}
    print(f"[vidclean:calib] Sprite OCR check: {ocr_ok}")
    good_keys = [k for k, ok in ocr_ok.items() if ok]
    if not good_keys:
        raise RuntimeError(f"Both sides failed sprite OCR brand check ({ {k: s.alpha.shape for k, s in sprites.items()} })")

    bad_sides = [s for s in ("L", "R") if not ocr_ok.get(s, False)]
    if not bad_sides:
        return dict(sprites)

    picks = _pick_orientation_for_sides(video_path, sprites[good_keys[0]].alpha, bad_sides)
    out = dict(sprites)
    for bad_s in bad_sides:
        chosen, tag, med_flip, med_raw = picks[bad_s]
        print(f"[vidclean:calib] Bootstrapped side {bad_s} from {good_keys[0]} ({tag}: med_flip={med_flip:.3f}, med_raw={med_raw:.3f})")
        out[bad_s] = _sprite_from_alpha(chosen, bad_s)
    return out


def _refine_sprite_via_donors(
    src: Path,
    info: VideoInfo,
    sp_old: LogoSprite,
    traj: dict[str, np.ndarray],
    side: str,
    max_pairs: int = 24,
) -> LogoSprite | None:
    """Extract zero-cloud studio-grade sprite alpha via DIS-flow same-shot donor subtraction `(I-B)/(W-B)`."""
    side_int = 0 if side == "L" else 1
    xs, ys = traj["x"], traj["y"]
    valid = traj.get("present", traj["valid"])
    sp_side = traj["sprite_side"]
    scores = traj.get("scores", np.ones(len(xs), dtype=np.float32))
    n = len(xs)
    sh, sw = sp_old.alpha.shape[:2]
    cands = [i for i in range(30, max(30, n - 30)) if valid[i] and int(sp_side[i]) == side_int and float(scores[i]) >= 0.25]
    if len(cands) < 3:
        cands = [i for i in range(30, max(30, n - 30)) if valid[i] and int(sp_side[i]) == side_int]
    if len(cands) < 3:
        return None
    picks = [cands[int(k)] for k in np.linspace(0, len(cands) - 1, min(80, len(cands)), dtype=int)]
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return None
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    alphas: list[np.ndarray] = []
    try:
        for fi in picks:
            if len(alphas) >= max_pairs:
                break
            tx, ty = int(round(float(xs[fi]))), int(round(float(ys[fi])))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok_i, fr_i = cap.read()
            if not ok_i or fr_i is None:
                continue
            h, w = fr_i.shape[:2]
            wx1, wy1 = max(0, tx - 6), max(0, ty - 6)
            wx2, wy2 = min(w, tx + sw + 6), min(h, ty + sh + 6)
            if wx2 - wx1 < sw or wy2 - wy1 < sh:
                continue
            gw = cv2.cvtColor(fr_i[wy1:wy2, wx1:wx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
            sc_i, loc_i = _match_sobel_bipolar(
                cv2.Sobel(gw, cv2.CV_32F, 1, 0, ksize=3),
                cv2.Sobel(gw, cv2.CV_32F, 0, 1, ksize=3),
                sp_old.gx, sp_old.gy,
            )
            if sc_i < 0.28:
                continue
            xi, yi = wx1 + int(loc_i[0]), wy1 + int(loc_i[1])
            pad = 32
            rx1, ry1 = max(0, xi - pad), max(0, yi - pad)
            rx2, ry2 = min(w, xi + sw + pad), min(h, yi + sh + pad)
            if rx2 - rx1 < sw + 8 or ry2 - ry1 < sh + 8:
                continue
            ci = fr_i[ry1:ry2, rx1:rx2]
            gi = cv2.cvtColor(ci, cv2.COLOR_BGR2GRAY)
            rh, rw = ci.shape[:2]
            grid_x, grid_y = np.meshgrid(np.arange(rw, dtype=np.float32), np.arange(rh, dtype=np.float32))
            for delta in (30, -30, 48, -48, 20, -20, 65, -65):
                fj = fi + delta
                if fj < 0 or fj >= n:
                    continue
                xj, yj = int(round(float(xs[fj]))), int(round(float(ys[fj])))
                if valid[fj] and abs(xj - xi) < 24 and abs(yj - yi) < 24:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, fj)
                ok_j, fr_j = cap.read()
                if not ok_j or fr_j is None:
                    continue
                cj = fr_j[ry1:ry2, rx1:rx2]
                fl = dis.calc(gi, cv2.cvtColor(cj, cv2.COLOR_BGR2GRAY), None)
                mx, my = grid_x + fl[:, :, 0], grid_y + fl[:, :, 1]
                wj = cv2.remap(cj, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
                ring = np.ones((rh, rw), dtype=bool)
                ring[yi - ry1 : yi - ry1 + sh, xi - rx1 : xi - rx1 + sw] = False
                if valid[fj]:
                    jx1, jy1 = max(0, xj - rx1), max(0, yj - ry1)
                    jx2, jy2 = min(rw, xj + sw - rx1), min(rh, yj + sh - ry1)
                    if jx2 > jx1 and jy2 > jy1:
                        ring[jy1:jy2, jx1:jx2] = False
                if int(ring.sum()) < 64:
                    continue
                if float(np.mean(np.abs(wj[ring] - ci.astype(np.float32)[ring]))) >= 5.0:
                    continue
                pi = ci[yi - ry1 : yi - ry1 + sh, xi - rx1 : xi - rx1 + sw].astype(np.float32)
                bj = wj[yi - ry1 : yi - ry1 + sh, xi - rx1 : xi - rx1 + sw]
                a_est = np.mean((pi - bj) / np.maximum(248.0 - bj, 45.0), axis=2)
                a_est[np.mean(bj, axis=2) > 205.0] = np.nan
                if valid[fj]:
                    px_m = mx[yi - ry1 : yi - ry1 + sh, xi - rx1 : xi - rx1 + sw] + rx1
                    py_m = my[yi - ry1 : yi - ry1 + sh, xi - rx1 : xi - rx1 + sw] + ry1
                    ov = (px_m >= xj) & (px_m < xj + sw) & (py_m >= yj) & (py_m < yj + sh)
                    a_est[ov] = np.nan
                if int(np.isfinite(a_est).sum()) >= int(0.40 * sh * sw):
                    alphas.append(a_est)
                    break
    finally:
        cap.release()
    if len(alphas) < 3:
        return None
    stack = np.stack(alphas, axis=0)
    cnt = np.sum(np.isfinite(stack), axis=0)
    a_med = np.clip(np.nan_to_num(np.nanmedian(stack, axis=0), nan=0.0), 0.0, 0.72).astype(np.float32)
    a_med[cnt < 2] = 0.0
    a_clean = np.where(a_med > 0.04, a_med, 0.0).astype(np.float32)
    fg_u8 = cv2.morphologyEx((a_clean > 0.04).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n_l, lbls, st, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    keep = np.zeros_like(fg_u8)
    for cid in range(1, n_l):
        if int(st[cid, cv2.CC_STAT_AREA]) >= 12:
            keep[lbls == cid] = 255
    a_clean = np.where(keep > 0, a_clean, 0.0).astype(np.float32)
    bridge = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (55, 29)))
    bn_l, b_lbls, b_st, _ = cv2.connectedComponentsWithStats(bridge, connectivity=8)
    if bn_l > 1:
        main_lbl = 1 + int(np.argmax(b_st[1:, cv2.CC_STAT_AREA]))
        a_clean = np.where(b_lbls == main_lbl, a_clean, 0.0).astype(np.float32)
    ys_nz, xs_nz = np.where(a_clean > 0.04)
    if len(xs_nz) < 120:
        return None
    cy1, cy2 = max(0, int(ys_nz.min()) - 4), min(a_clean.shape[0], int(ys_nz.max()) + 5)
    cx1, cx2 = max(0, int(xs_nz.min()) - 4), min(a_clean.shape[1], int(xs_nz.max()) + 5)
    a_clean = a_clean[cy1:cy2, cx1:cx2].copy()
    fill_frac = float((a_clean > 0.04).mean())
    if float(a_clean.max()) < 0.12 or not (0.08 <= fill_frac <= 0.48):
        return None
    new_sp = _sprite_from_alpha(a_clean, side)
    if not _sprite_has_brand(new_sp) and fill_frac > 0.42:
        return None
    print(f"[vidclean:calib] Donor Sprite {side}: pairs={len(alphas)}, shape={a_clean.shape}, max_alpha={a_clean.max():.3f}, fill_frac={fill_frac:.3f}")
    return new_sp


def refine_sprites_from_traj(
    src: Path,
    info: VideoInfo,
    sprites: dict[str, LogoSprite],
    traj: dict[str, np.ndarray],
    max_frames: int = 160,
    min_score: float = 0.40,
) -> dict[str, LogoSprite]:
    """Re-estimate each side sprite via DIS-flow donor subtraction first, with k_big morphological fallback."""
    af = traj["anchor_frames"]
    ax = traj["anchor_x"]
    ay = traj["anchor_y"]
    asc = traj["anchor_scores"]
    sp_side_arr = traj["sprite_side"]
    max_w = int(round(0.62 * info.width)) if info.height >= info.width else int(round(0.40 * info.width))

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return dict(sprites)

    refined: dict[str, LogoSprite] = dict(sprites)
    refined_ok: list[str] = []
    failed_sides: list[str] = []
    try:
        for side, sp_old in sprites.items():
            donor_sp = _refine_sprite_via_donors(src, info, sp_old, traj, side)
            if donor_sp is not None:
                refined[side] = donor_sp
                refined_ok.append(side)
                continue
            side_int = 0 if side == "L" else 1
            cand_indices = [
                idx
                for idx in range(len(af))
                if float(asc[idx]) >= min_score
                and 0 <= int(af[idx]) < len(sp_side_arr)
                and int(sp_side_arr[int(af[idx])]) == side_int
            ]
            # Keep anchors spaced >= 10 frames apart, then subsample up to max_frames
            spaced: list[int] = []
            last_f = -999
            for idx in cand_indices:
                fi = int(af[idx])
                if fi - last_f >= 10:
                    spaced.append(idx)
                    last_f = fi
            if len(spaced) > max_frames:
                pick = np.linspace(0, len(spaced) - 1, max_frames, dtype=int)
                spaced = [spaced[p] for p in pick]

            sh, sw = sp_old.alpha.shape[:2]
            ch, cw = sh + 80, sw + 80
            k_big = max(57, int(round(1.3 * sh)))
            if k_big % 2 == 0:
                k_big += 1
            big_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_big, k_big))

            aligned55: list[np.ndarray] = []
            aligned_big: list[np.ndarray] = []

            for idx in spaced:
                fi = int(af[idx])
                tx = int(round(float(ax[idx])))
                ty = int(round(float(ay[idx])))
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, f = cap.read()
                if not ok or f is None:
                    continue
                wx1 = max(0, tx - 24)
                wy1 = max(0, ty - 24)
                wx2 = min(info.width, tx + sw + 24)
                wy2 = min(info.height, ty + sh + 24)
                if wx2 - wx1 < sw or wy2 - wy1 < sh:
                    continue
                w_gray = cv2.cvtColor(f[wy1:wy2, wx1:wx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
                gx_w = cv2.Sobel(w_gray, cv2.CV_32F, 1, 0, ksize=3)
                gy_w = cv2.Sobel(w_gray, cv2.CV_32F, 0, 1, ksize=3)
                res_w = (
                    cv2.matchTemplate(gx_w, sp_old.gx, cv2.TM_CCOEFF_NORMED)
                    + cv2.matchTemplate(gy_w, sp_old.gy, cv2.TM_CCOEFF_NORMED)
                ) * 0.5
                _, mv_w, _, ml_w = cv2.minMaxLoc(res_w)
                if mv_w < 0.26:
                    continue
                px = wx1 + int(ml_w[0])
                py = wy1 + int(ml_w[1])
                ex1 = max(0, px - 40)
                ey1 = max(0, py - 40)
                ex2 = min(info.width, px + sw + 40)
                ey2 = min(info.height, py + sh + 40)
                if ex2 <= ex1 + 16 or ey2 <= ey1 + 16:
                    continue

                patch_crop = f[ey1:ey2, ex1:ex2]
                a55 = _tophat_alpha(patch_crop)
                g_crop = cv2.cvtColor(patch_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
                bgk = cv2.morphologyEx(g_crop, cv2.MORPH_OPEN, big_kernel)
                abig = np.clip((g_crop - bgk) / np.maximum(218.0 - bgk, 45.0), 0.0, 0.72)

                ox = ex1 - (px - 40)
                oy = ey1 - (py - 40)
                c55 = np.full((ch, cw), np.nan, dtype=np.float32)
                c55[oy : oy + (ey2 - ey1), ox : ox + (ex2 - ex1)] = a55
                aligned55.append(c55)

                cbig = np.full((ch, cw), np.nan, dtype=np.float32)
                cbig[oy : oy + (ey2 - ey1), ox : ox + (ex2 - ex1)] = abig
                aligned_big.append(cbig)

            print(f"[vidclean:calib] Side {side}: candidates={len(spaced)}, valid_aligned={len(aligned55)}")
            if len(aligned55) < 10:
                print(f"[vidclean:calib] WARN side={side} valid_aligned={len(aligned55)} < 10")
                failed_sides.append(side)
                continue

            a55_med = np.nan_to_num(np.nanmedian(np.stack(aligned55, axis=0), axis=0), nan=0.0).astype(np.float32)
            abig_med = np.nan_to_num(np.nanmedian(np.stack(aligned_big, axis=0), axis=0), nan=0.0).astype(np.float32)

            pad_mask = np.zeros((ch, cw), dtype=bool)
            pad_mask[: min(30, ch), :] = True
            pad_mask[max(0, ch - 30) :, :] = True
            pad_mask[:, : min(30, cw)] = True
            pad_mask[:, max(0, cw - 30) :] = True
            bias = float(np.median(abig_med[pad_mask])) if np.any(pad_mask) else 0.0
            abig_c = np.clip(abig_med - bias, 0.0, 0.72).astype(np.float32)

            bin55 = cv2.morphologyEx((a55_med > 0.075).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            n_l, lbls, st, _ = cv2.connectedComponentsWithStats(bin55, connectivity=8)
            sb_x1, sb_y1, sb_x2, sb_y2 = 40 - 20, 40 - 20, 40 + sw + 20, 40 + sh + 20
            hull_pts: list[np.ndarray] = []
            for cid in range(1, n_l):
                area = int(st[cid, cv2.CC_STAT_AREA])
                if area < 12:
                    continue
                cx1 = int(st[cid, cv2.CC_STAT_LEFT])
                cy1 = int(st[cid, cv2.CC_STAT_TOP])
                cx2 = cx1 + int(st[cid, cv2.CC_STAT_WIDTH])
                cy2 = cy1 + int(st[cid, cv2.CC_STAT_HEIGHT])
                if cx2 >= sb_x1 and cx1 <= sb_x2 and cy2 >= sb_y1 and cy1 <= sb_y2:
                    ys_c, xs_c = np.where(lbls == cid)
                    hull_pts.append(np.column_stack([xs_c, ys_c]))
            zone = np.zeros((ch, cw), dtype=np.float32)
            if hull_pts:
                hull = cv2.convexHull(np.vstack(hull_pts).astype(np.int32))
                z_u8 = np.zeros((ch, cw), dtype=np.uint8)
                cv2.fillConvexPoly(z_u8, hull, 255)
                z_u8 = cv2.dilate(z_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
                zone = (z_u8 > 0).astype(np.float32)

            alpha_comb = np.maximum(a55_med, abig_c * zone)
            new_sp = _alpha_to_sprite(alpha_comb, side=side, seed_box=(40, 40, 40 + sw, 40 + sh))
            if new_sp is None:
                print(f"[vidclean:calib] WARN side={side} refined sprite empty")
                failed_sides.append(side)
                continue
            if not _sprite_has_brand(new_sp):
                print(f"[vidclean:calib] WARN side={side} refined sprite failed OCR brand check")
                failed_sides.append(side)
                continue
            if new_sp.alpha.shape[1] > max_w:
                print(f"[vidclean:calib] WARN side={side} width={new_sp.alpha.shape[1]} > max_w={max_w}")
                failed_sides.append(side)
                continue
            refined[side] = new_sp
            refined_ok.append(side)
            print(f"[vidclean:calib] Refined Sprite {side}: shape={new_sp.alpha.shape}, max_alpha={new_sp.alpha.max():.2f}, k_big={k_big}, bias={bias:.3f}")
    finally:
        cap.release()

    if not refined_ok:
        print(f"[vidclean:calib] WARN refine_sprites_from_traj fell back to initial OCR-verified sprites for {src.name}")
        return dict(sprites)

    if "L" in refined_ok and "R" in refined_ok:
        a_l, a_r = refined["L"].alpha, refined["R"].alpha
        sh_diff = abs(a_l.shape[0] - a_r.shape[0]) / float(max(1, a_l.shape[0]))
        sw_diff = abs(a_l.shape[1] - a_r.shape[1]) / float(max(1, a_l.shape[1]))
        if abs(float(a_l.max()) - float(a_r.max())) > 0.08 or sh_diff > 0.12 or sw_diff > 0.12:
            best_s = "L" if float(a_l.max()) <= float(a_r.max()) else "R"
            other_s = "R" if best_s == "L" else "L"
            picks = _pick_orientation_for_sides(src, refined[best_s].alpha, [other_s])
            chosen, _, _, _ = picks[other_s]
            refined[other_s] = _sprite_from_alpha(chosen, other_s)
            print(f"[vidclean:calib] Unified noisy side {other_s} from clean donor side {best_s}")
    if failed_sides:
        good_s = refined_ok[0]
        picks = _pick_orientation_for_sides(src, refined[good_s].alpha, failed_sides)
        for fs in failed_sides:
            chosen, tag, _, _ = picks[fs]
            refined[fs] = _sprite_from_alpha(chosen, fs)
            print(f"[vidclean:calib] Side {fs} copied from refined {good_s} ({tag})")

    return refined


def calibrate_and_track(
    src: Path,
    info: VideoInfo,
    banners: dict[str, BannerSpec],
    work_dir: Path | None = None,
) -> tuple[dict[str, LogoSprite], dict[str, np.ndarray]]:
    """Load or build multi-frame refined L/R sprites ({stem}_sprites.npz) and Pass-1 trajectory ({stem}_traj.npz)."""
    base_dir = work_dir if work_dir is not None else src.parent
    base_dir.mkdir(parents=True, exist_ok=True)
    sprites_cache = base_dir / f"{src.stem}_sprites.npz"
    traj0_cache = base_dir / f"{src.stem}_traj0.npz"
    traj_cache = base_dir / f"{src.stem}_traj.npz"

    if sprites_cache.exists():
        sdata = np.load(sprites_cache, allow_pickle=False)
        sprites = {k: _sprite_from_alpha(sdata[k], k) for k in sdata.files}
        print(f"[vidclean:calib] Loaded cached sprites ({sprites_cache.name}):", {k: s.alpha.shape for k, s in sprites.items()})
        traj = track_logo_trajectory(src, info, sprites, banners, cache_path=traj_cache)
        return sprites, traj

    print("[vidclean:dual] Calibrating initial floating logo templates ...")
    sprites0 = calibrate_floating_logos(src)
    sprites0 = _bootstrap_bad_sides(src, sprites0)
    traj0 = track_logo_trajectory(src, info, sprites0, banners, cache_path=traj0_cache)
    sprites = refine_sprites_from_traj(src, info, sprites0, traj0)
    np.savez_compressed(sprites_cache, **{k: sp.alpha for k, sp in sprites.items()})
    print(f"[vidclean:calib] Saved refined sprites -> {sprites_cache.name}")
    traj = track_logo_trajectory(src, info, sprites, banners, cache_path=traj_cache)
    return sprites, traj


def calibrate_banners(video_path: Path, sample_pairs: int = 10) -> dict[str, BannerSpec]:
    """Build tight Left & Right top-banner silhouette masks with generous surrounding context."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    dur = total / fps
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    l_cands: list[tuple[float, np.ndarray]] = []
    r_cands: list[tuple[float, np.ndarray]] = []
    scan_times = np.linspace(max(1.0, dur * 0.02), max(2.0, dur * 0.96), 48)
    top_h = min(h, 205)
    for t in scan_times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        if not ok or f is None:
            continue
        yl = _yellow_score(f[:top_h, : int(w * 0.45)])
        yr = _yellow_score(f[:top_h, int(w * 0.55) :])
        if max(yl, yr) < 400:
            continue
        if yl >= yr * 1.35:
            l_cands.append((yl, f[:top_h, :]))
        elif yr >= yl * 1.35:
            r_cands.append((yr, f[:top_h, :]))
    cap.release()

    max_keep = max(sample_pairs, 16)

    def _filter_peak(cands: list[tuple[float, np.ndarray]]) -> list[np.ndarray]:
        if not cands:
            return []
        p90 = float(np.percentile([c[0] for c in cands], 90))
        kept = [f for sc, f in cands if sc >= 0.35 * p90]
        if len(kept) < 5:
            kept = [f for _, f in cands]
        if len(kept) > max_keep:
            pick = np.linspace(0, len(kept) - 1, max_keep, dtype=int)
            kept = [kept[p] for p in pick]
        return kept

    l_frames = _filter_peak(l_cands)
    r_frames = _filter_peak(r_cands)

    specs: dict[str, BannerSpec] = {}
    for side, arr in (("L", l_frames), ("R", r_frames)):
        if len(arr) < 5:
            continue
        stack = np.stack(arr, axis=0)
        med = np.median(stack, axis=0).astype(np.uint8)
        x_lim_a, x_lim_b = (0, int(w * 0.56)) if side == "L" else (int(w * 0.44), w)

        sub = med[:, x_lim_a:x_lim_b]
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        g = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ed = np.sqrt(
            cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) ** 2
            + cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) ** 2
        )
        sub_s = stack[:, :, x_lim_a:x_lim_b].astype(np.float32)
        if len(arr) >= 8:
            iqr = np.mean(np.percentile(sub_s, 75, axis=0) - np.percentile(sub_s, 25, axis=0), axis=2)
            static_m = iqr < 40.0
        else:
            static_m = np.std(sub_s, axis=(0, 3)) < 45.0

        pill = static_m & (
            (ed > 42.0)
            | (
                (hsv[:, :, 0] >= 14)
                & (hsv[:, :, 0] <= 36)
                & (hsv[:, :, 1] > 120)
                & (hsv[:, :, 2] > 140)
            )
        )
        pill_u8 = cv2.morphologyEx(
            pill.astype(np.uint8) * 255,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (27, 27)),
        )
        num_l, _, stats, _ = cv2.connectedComponentsWithStats(pill_u8)
        if num_l <= 1:
            continue
        best = max(range(1, num_l), key=lambda i: int(stats[i, cv2.CC_STAT_AREA]))
        bx, by, bw, bh, _ = [int(v) for v in stats[best]]
        ux1, uy1, ux2, uy2 = bx, by, bx + bw, by + bh
        for cid in range(1, num_l):
            cx, cy, cw_c, ch_c, area_c = [int(v) for v in stats[cid]]
            if area_c < 30:
                continue
            if cy <= by + bh and (cy + ch_c) <= by + bh + 18:
                ux1 = min(ux1, cx)
                uy1 = min(uy1, cy)
                ux2 = max(ux2, cx + cw_c)
                uy2 = max(uy2, cy + ch_c)

        yellow_m = (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 40) & (hsv[:, :, 1] > 85) & (hsv[:, :, 2] > 40)
        green_m = (hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 45)
        white_m = (hsv[:, :, 1] < 75) & (hsv[:, :, 2] > 165)
        comp_mask = (static_m & ((ed > 18.0) | yellow_m | green_m | white_m)).astype(np.uint8) * 255
        box_gate = np.zeros_like(comp_mask)
        box_gate[
            max(0, uy1 - 8) : min(top_h, uy2 + 10),
            max(0, ux1 - 10) : min(sub.shape[1], ux2 + 10),
        ] = 255
        comp_mask = comp_mask & box_gate
        comp_mask = cv2.morphologyEx(
            comp_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        )
        cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            cv2.drawContours(comp_mask, cnts, -1, 255, cv2.FILLED)
        dark_in = float(((comp_mask > 0) & (hsv[:, :, 2] < 55)).sum()) / float(max(1, (comp_mask > 0).sum()))
        if dark_in > 0.15:
            # Opaque dark framed pill (e.g., 19111): expand past outer silver/dark bevel
            comp_mask = cv2.morphologyEx(
                comp_mask,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)),
            )
            cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                cv2.drawContours(comp_mask, cnts, -1, 255, cv2.FILLED)
            comp_mask = cv2.dilate(comp_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
        else:
            comp_mask = cv2.dilate(comp_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))

        pad_x = 180
        pad_y = 135
        cx1 = max(0, x_lim_a + ux1 - pad_x)
        cy1 = max(0, uy1 - pad_y)
        cx2 = min(w, x_lim_a + ux2 + pad_x)
        cy2 = min(h, uy2 + pad_y)
        cw = ((cx2 - cx1 + 15) // 16) * 16
        ch = ((cy2 - cy1 + 15) // 16) * 16
        cw = min(cw, (w // 16) * 16)
        ch = min(ch, (h // 16) * 16)
        if cx1 + cw > w:
            cx1 = max(0, w - cw)
        if cy1 + ch > h:
            cy1 = max(0, h - ch)

        full_mask = np.zeros((max(top_h, cy1 + ch), w), dtype=np.float32)
        full_mask[:top_h, x_lim_a:x_lim_b] = comp_mask.astype(np.float32) / 255.0
        local_bin = full_mask[cy1 : cy1 + ch, cx1 : cx1 + cw]
        feather = cv2.GaussianBlur(local_bin, (13, 13), 3.5)
        feather = np.clip(np.maximum(feather, local_bin), 0.0, 1.0).astype(np.float32)

        specs[side] = BannerSpec(
            side=side,
            x=cx1,
            y=cy1,
            w=cw,
            h=ch,
            feather=feather,
            bin_mask=(local_bin > 0.25).astype(np.float32),
        )
    return specs


def _extract_initial_logo_from_dark_frame(frame: np.ndarray) -> np.ndarray | None:
    """Locate the semi-transparent floating logo on a dark frame and return residual gray patch."""
    h, w = frame.shape[:2]
    y0, y1 = int(h * 0.13), int(h * 0.86)
    mid = cv2.cvtColor(frame[y0:y1, :], cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.morphologyEx(mid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    diff = np.maximum(0.0, mid - bg)

    bw_mask = (diff > 14.0).astype(np.uint8) * 255
    grouped = cv2.dilate(bw_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (29, 19)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(grouped)

    best_score = -1.0
    best_box = None
    for i in range(1, n):
        lx, ly, lw, lh, area = [int(v) for v in stats[i]]
        if not (220 <= lw <= 520 and 70 <= lh <= 210):
            continue
        aspect = lw / max(lh, 1)
        if not (1.8 <= aspect <= 4.8):
            continue
        sub_d = diff[ly : ly + lh, lx : lx + lw]
        p95 = float(np.percentile(sub_d, 95))
        if not (25.0 <= p95 <= 130.0):
            continue
        density = float((sub_d > 14.0).mean())
        score = density * area
        if score > best_score:
            best_score = score
            best_box = (lx, ly, lw, lh)

    if best_box is None:
        return None
    lx, ly, lw, lh = best_box
    pad_x, pad_y = 90, 12
    x1 = max(0, lx - pad_x)
    y_a = max(0, ly - pad_y)
    x2 = min(w, lx + lw + pad_x)
    y_b = min(y1 - y0, ly + lh + pad_y)
    return diff[y_a:y_b, x1:x2]


def _tophat_alpha(patch_bgr: np.ndarray) -> np.ndarray:
    """Estimate semi-transparent white watermark alpha from a dark-background crop."""
    patch_g = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg_25 = cv2.morphologyEx(patch_g, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    bg_55 = cv2.morphologyEx(patch_g, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55, 55)))
    diff_thin = np.maximum(0.0, patch_g - bg_25)
    diff_thick = np.maximum(0.0, patch_g - bg_55)
    stroke_zone = (
        cv2.dilate((diff_thin > 12.0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27))) > 0
    )
    diff_g = np.where(stroke_zone, np.maximum(diff_thin, diff_thick), diff_thin)
    return np.clip(diff_g / np.maximum(218.0 - bg_55, 45.0), 0.0, 0.72)


def _alpha_to_sprite(
    alpha_raw: np.ndarray,
    side: str,
    seed_box: tuple[int, int, int, int],
) -> LogoSprite | None:
    """Clean, chain-grow components around seed_box, tight-crop alpha, and build LogoSprite."""
    ch, cw = alpha_raw.shape[:2]
    alpha = np.nan_to_num(alpha_raw, nan=0.0).astype(np.float32)
    alpha[alpha < 0.05] = 0.0
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0.5)
    alpha[alpha < 0.045] = 0.0

    bin_a = cv2.morphologyEx((alpha > 0.075).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bin_a, connectivity=8)
    seed_x1, seed_y1, seed_x2, seed_y2 = seed_box
    core_ids: list[int] = []
    for cid in range(1, num_lbl):
        cx1 = int(stats[cid, cv2.CC_STAT_LEFT])
        cy1 = int(stats[cid, cv2.CC_STAT_TOP])
        cx2 = cx1 + int(stats[cid, cv2.CC_STAT_WIDTH])
        cy2 = cy1 + int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area >= 120 and cx2 >= seed_x1 - 80 and cx1 <= seed_x2 + 80 and cy2 >= seed_y1 - 30 and cy1 <= seed_y2 + 30:
            core_ids.append(cid)
    if not core_ids and num_lbl > 1:
        best_cid = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        core_ids = [best_cid]

    if core_ids:
        kept_ids = set(core_ids)
        while True:
            ux1 = min(int(stats[c, cv2.CC_STAT_LEFT]) for c in kept_ids)
            uy1 = min(int(stats[c, cv2.CC_STAT_TOP]) for c in kept_ids)
            ux2 = max(int(stats[c, cv2.CC_STAT_LEFT]) + int(stats[c, cv2.CC_STAT_WIDTH]) for c in kept_ids)
            uy2 = max(int(stats[c, cv2.CC_STAT_TOP]) + int(stats[c, cv2.CC_STAT_HEIGHT]) for c in kept_ids)
            added = False
            for cid in range(1, num_lbl):
                if cid in kept_ids:
                    continue
                area = int(stats[cid, cv2.CC_STAT_AREA])
                if area < 12:
                    continue
                cx1 = int(stats[cid, cv2.CC_STAT_LEFT])
                cy1 = int(stats[cid, cv2.CC_STAT_TOP])
                cx2 = cx1 + int(stats[cid, cv2.CC_STAT_WIDTH])
                cy2 = cy1 + int(stats[cid, cv2.CC_STAT_HEIGHT])
                if cx2 >= ux1 - 70 and cx1 <= ux2 + 70 and cy2 >= uy1 - 35 and cy1 <= uy2 + 35:
                    kept_ids.add(cid)
                    added = True
            if not added:
                break
        clean_bin = np.zeros_like(bin_a)
        for cid in kept_ids:
            clean_bin[labels == cid] = 255
    else:
        clean_bin = np.zeros_like(bin_a)

    keep_zone = cv2.dilate(clean_bin, np.ones((5, 5), np.uint8)) > 0
    alpha = np.where(keep_zone, alpha, 0.0).astype(np.float32)

    ys, xs = np.where(clean_bin > 0)
    if len(ys) < 80:
        return None
    pad = 4
    y1, y2 = max(0, int(ys.min()) - pad), min(ch, int(ys.max()) + pad + 1)
    x1, x2 = max(0, int(xs.min()) - pad), min(cw, int(xs.max()) + pad + 1)
    alpha_tight = alpha[y1:y2, x1:x2]
    wm_bgr = np.full((alpha_tight.shape[0], alpha_tight.shape[1], 3), 218.0, dtype=np.float32)

    gx = cv2.Sobel(alpha_tight, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(alpha_tight, cv2.CV_32F, 0, 1, ksize=3)
    return LogoSprite(side=side, alpha=alpha_tight, wm_bgr=wm_bgr, gx=gx, gy=gy)


def _refine_sprite_for_side(
    cap: cv2.VideoCapture,
    fps: float,
    candidate_times: list[float],
    seed_diff: np.ndarray,
    side: str,
    frame_w: int,
    frame_h: int,
) -> LogoSprite | None:
    th, tw = seed_diff.shape[:2]
    gx_t = cv2.Sobel(seed_diff, cv2.CV_32F, 1, 0, ksize=3)
    gy_t = cv2.Sobel(seed_diff, cv2.CV_32F, 0, 1, ksize=3)

    y_min, y_max = int(frame_h * 0.11), int(frame_h * 0.90)
    margin_x, margin_y = 120, 30
    cw = tw + 2 * margin_x
    ch = th + 2 * margin_y
    aligned_diffs: list[np.ndarray] = []

    for sec in candidate_times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
        ok, f = cap.read()
        if not ok or f is None:
            continue
        mid = cv2.cvtColor(f[y_min:y_max, :], cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx_m = cv2.Sobel(mid, cv2.CV_32F, 1, 0, ksize=3)
        gy_m = cv2.Sobel(mid, cv2.CV_32F, 0, 1, ksize=3)
        res = (
            cv2.matchTemplate(gx_m, gx_t, cv2.TM_CCOEFF_NORMED)
            + cv2.matchTemplate(gy_m, gy_t, cv2.TM_CCOEFF_NORMED)
        ) * 0.5
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv < 0.30:
            continue
        px, py = ml[0], y_min + ml[1]
        ex1 = max(0, px - margin_x)
        ey1 = max(0, py - margin_y)
        ex2 = min(frame_w, px + tw + margin_x)
        ey2 = min(frame_h, py + th + margin_y)
        if ex2 <= ex1 + 16 or ey2 <= ey1 + 16:
            continue

        alpha_patch = _tophat_alpha(f[ey1:ey2, ex1:ex2])

        canvas = np.full((ch, cw), np.nan, dtype=np.float32)
        ox = ex1 - (px - margin_x)
        oy = ey1 - (py - margin_y)
        canvas[oy : oy + (ey2 - ey1), ox : ox + (ex2 - ex1)] = alpha_patch
        aligned_diffs.append(canvas)

    if not aligned_diffs:
        return None

    alpha_med = np.nanmedian(np.stack(aligned_diffs, axis=0), axis=0).astype(np.float32)
    return _alpha_to_sprite(alpha_med, side=side, seed_box=(margin_x, margin_y, margin_x + tw, margin_y + th))


def calibrate_floating_logos(video_path: Path) -> dict[str, LogoSprite]:
    """Automatically find dark frames and extract clean Left & Right floating logo sprites."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    dur = total / fps
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    l_cands: list[tuple[float, float, np.ndarray]] = []
    r_cands: list[tuple[float, float, np.ndarray]] = []
    for sec in np.linspace(max(1.0, dur * 0.02), max(2.0, dur * 0.96), 72):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
        ok, f = cap.read()
        if not ok or f is None:
            continue
        side = _classify_frame_side(f)
        mid_mean = float(f[int(h * 0.13) : int(h * 0.72), :].mean())
        entry = (mid_mean, float(sec), f)
        if side == "L":
            l_cands.append(entry)
        else:
            r_cands.append(entry)

    l_cands.sort(key=lambda x: x[0])
    r_cands.sort(key=lambda x: x[0])

    seed_r = None
    for _, _, f in r_cands[:6]:
        seed_r = _extract_initial_logo_from_dark_frame(f)
        if seed_r is not None:
            break

    seed_l = None
    for _, _, f in l_cands[:6]:
        seed_l = _extract_initial_logo_from_dark_frame(f)
        if seed_l is not None:
            break

    if seed_r is None and seed_l is not None:
        seed_r = cv2.flip(seed_l, 1)
    if seed_l is None and seed_r is not None:
        seed_l = cv2.flip(seed_r, 1)

    sprites: dict[str, LogoSprite] = {}
    if seed_r is not None:
        r_times = [t for _, t, _ in r_cands[:12]]
        sp_r = _refine_sprite_for_side(cap, fps, r_times, seed_r, "R", w, h)
        if sp_r is not None:
            sprites["R"] = sp_r

    if seed_l is not None:
        l_times = [t for _, t, _ in l_cands[:12]]
        sp_l = _refine_sprite_for_side(cap, fps, l_times, seed_l, "L", w, h)
        if "R" in sprites and (sp_l is None or sp_l.alpha.shape[0] > sprites["R"].alpha.shape[0] + 35):
            a_f = cv2.flip(sprites["R"].alpha, 1)
            sp_l = LogoSprite(
                side="L",
                alpha=a_f,
                wm_bgr=np.full((*a_f.shape, 3), 218.0, dtype=np.float32),
                gx=cv2.Sobel(a_f, cv2.CV_32F, 1, 0, ksize=3),
                gy=cv2.Sobel(a_f, cv2.CV_32F, 0, 1, ksize=3),
            )
        if sp_l is not None:
            sprites["L"] = sp_l

    cap.release()
    return sprites


def _median_smooth_binary(seq: list[int], k: int = 7) -> list[int]:
    n = len(seq)
    if n == 0:
        return []
    r = k // 2
    out = [0] * n
    for i in range(n):
        lo = max(0, i - r)
        hi = min(n, i + r + 1)
        s = sum(seq[lo:hi])
        out[i] = 1 if s * 2 >= (hi - lo) else 0
    return out


def _clean_segment_anchors(
    seg_samples: list[tuple[int, float, float, float]],
    anchor_thresh: float,
) -> list[tuple[int, float, float]]:
    """Keep high-score anchors and drop outliers >25px from 7-anchor rolling median."""
    anchors = [(fi, ax, ay) for fi, ax, ay, sc in seg_samples if sc >= anchor_thresh]
    if len(anchors) < 4:
        return anchors
    cleaned: list[tuple[int, float, float]] = []
    m = len(anchors)
    for idx, (fi, ax, ay) in enumerate(anchors):
        lo = max(0, idx - 3)
        hi = min(m, idx + 4)
        mx = float(np.median([anchors[j][1] for j in range(lo, hi)]))
        my = float(np.median([anchors[j][2] for j in range(lo, hi)]))
        if np.hypot(ax - mx, ay - my) <= 25.0:
            cleaned.append((fi, ax, ay))
    return cleaned


def _match_sobel_bipolar(
    gx_img: np.ndarray,
    gy_img: np.ndarray,
    gx_t: np.ndarray,
    gy_t: np.ndarray,
) -> tuple[float, tuple[int, int]]:
    """Match Sobel templates across both positive and negative polarity (catches dark/inverted floating logos)."""
    res = (
        cv2.matchTemplate(gx_img, gx_t, cv2.TM_CCOEFF_NORMED)
        + cv2.matchTemplate(gy_img, gy_t, cv2.TM_CCOEFF_NORMED)
    ) * 0.5
    minv, maxv, minl, maxl = cv2.minMaxLoc(res)
    if abs(maxv) >= abs(minv):
        return float(maxv), maxl
    return float(abs(minv)), minl


def _rescue_strong_anchors(present: np.ndarray, i: int, j: int, seg_af: np.ndarray, seg_asc: np.ndarray) -> None:
    strong_idx = np.where(seg_asc >= 0.35)[0]
    if len(strong_idx) == 0:
        return
    grp: list[int] = [int(strong_idx[0])]

    def _mark_grp(g: list[int]) -> None:
        if len(g) >= 2 or float(seg_asc[g[0]]) >= 0.45:
            present[max(i, int(seg_af[g[0]]) - 3) : min(j, int(seg_af[g[-1]]) + 4)] = True

    for si in strong_idx[1:]:
        si_i = int(si)
        if int(seg_af[si_i]) - int(seg_af[grp[-1]]) <= 15:
            grp.append(si_i)
        else:
            _mark_grp(grp)
            grp = [si_i]
    _mark_grp(grp)


def _compute_present_mask(traj: dict[str, np.ndarray]) -> np.ndarray:
    """Gate floating-logo removal to sub-segments where >=25% of anchors have score >= 0.35."""
    valid = traj["valid"]
    side = traj["side"]
    af = traj["anchor_frames"]
    asc = traj["anchor_scores"]
    n = len(valid)
    present = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        s0 = side[i]
        j = i + 1
        while j < n and valid[j] and side[j] == s0:
            j += 1
        # Also split sub-segment on internal anchor gaps (> 30 frames without an anchor)
        seg_mask = (af >= i) & (af < j)
        seg_af = af[seg_mask]
        seg_asc = asc[seg_mask]
        if len(seg_af) > 0:
            splits = [i]
            for k in range(1, len(seg_af)):
                if seg_af[k] - seg_af[k - 1] > 30:
                    splits.append(int((seg_af[k] + seg_af[k - 1]) // 2))
            splits.append(j)
            for p in range(len(splits) - 1):
                sa, sb = splits[p], splits[p + 1]
                sub_m = (seg_af >= sa) & (seg_af < sb)
                sub_sc = seg_asc[sub_m]
                if len(sub_sc) > 0 and float(np.mean(sub_sc >= 0.22)) >= 0.20:
                    present[sa:sb] = True
            # Expand active spans outward ±30f within the same (valid, side) run so lead-in/out frames
            # before the first / after the last anchor (e.g. after a >30f gap) are still checked by Stage A/B.
            seg_pres = present[i:j].copy()
            if np.any(seg_pres):
                k_pad = 30
                idx_true = np.where(seg_pres)[0]
                rs = idx_true[0]
                for idx_k in range(1, len(idx_true)):
                    if idx_true[idx_k] > idx_true[idx_k - 1] + 1:
                        re = idx_true[idx_k - 1] + 1
                        present[i + max(0, rs - k_pad) : i + min(j - i, re + k_pad)] = True
                        rs = idx_true[idx_k]
                re = idx_true[-1] + 1
                present[i + max(0, rs - k_pad) : i + min(j - i, re + k_pad)] = True
            _rescue_strong_anchors(present, i, j, seg_af, seg_asc)
        i = j
    return present


def _bridge_gap_points(
    g0: int, g1: int, valid: np.ndarray, x: np.ndarray, y: np.ndarray, sp_side: np.ndarray,
    target_side: int, af: np.ndarray, ax: np.ndarray, ay: np.ndarray, asc: np.ndarray,
) -> list[tuple[float, float, float]]:
    n = len(valid)
    pts: list[tuple[float, float, float]] = []
    left = [t for t in range(g0 - 1, max(-1, g0 - 13), -1) if valid[t] and int(sp_side[t]) == target_side][:3]
    right = [t for t in range(g1, min(n, g1 + 12)) if valid[t] and int(sp_side[t]) == target_side][:3]
    for t in sorted(left):
        pts.append((float(t), float(x[t]), float(y[t])))
    in_gap = (af >= g0) & (af < g1) & (asc >= 0.35)
    for fi, x_i, y_i in zip(af[in_gap], ax[in_gap], ay[in_gap]):
        pts.append((float(fi), float(x_i), float(y_i)))
    for t in right:
        pts.append((float(t), float(x[t]), float(y[t])))
    pts.sort(key=lambda p: p[0])
    dedup: list[tuple[float, float, float]] = []
    for p in pts:
        if not dedup or p[0] > dedup[-1][0]:
            dedup.append(p)
    return dedup


def _fill_gap_values(pts: list[tuple[float, float, float]], g0: int, g1: int, x: np.ndarray, y: np.ndarray) -> None:
    fs = np.array([p[0] for p in pts], dtype=np.float64)
    xs = np.array([p[1] for p in pts], dtype=np.float64)
    ys = np.array([p[2] for p in pts], dtype=np.float64)
    t_eval = np.arange(g0, g1, dtype=np.float64)
    if len(pts) < 3:
        x[g0:g1] = np.interp(t_eval, fs, xs).astype(np.float32)
        y[g0:g1] = np.interp(t_eval, fs, ys).astype(np.float32)
        return
    px_v = PchipInterpolator(fs, xs, extrapolate=False)(t_eval)
    py_v = PchipInterpolator(fs, ys, extrapolate=False)(t_eval)
    x[g0:g1] = np.where(np.isfinite(px_v), px_v, np.interp(t_eval, fs, xs)).astype(np.float32)
    y[g0:g1] = np.where(np.isfinite(py_v), py_v, np.interp(t_eval, fs, ys)).astype(np.float32)


def repair_traj_gaps(traj: dict[str, np.ndarray], *, max_gap: int = 20) -> dict[str, np.ndarray]:
    """Bridge short ~valid flicker gaps using neighboring valid frames + strong anchors, then refresh `present`."""
    valid, x, y, sp_side = traj["valid"].copy(), traj["x"].copy(), traj["y"].copy(), traj["sprite_side"].copy()
    af, ax, ay, asc = traj["anchor_frames"], traj["anchor_x"], traj["anchor_y"], traj["anchor_scores"]
    n, i = len(valid), 0
    while i < n:
        if valid[i]:
            i += 1
            continue
        j = i + 1
        while j < n and not valid[j]:
            j += 1
        same_nb = i > 0 and j < n and valid[i - 1] and valid[j] and int(sp_side[i - 1]) == int(sp_side[j])
        has_strong = bool(np.any((af >= i) & (af < j) & (asc >= 0.35)))
        if j - i <= max_gap and (same_nb or has_strong):
            votes = [int(sp_side[k]) for k in (i - 1, j) if 0 <= k < n and valid[k]]
            target_side = int(sp_side[i]) if not votes else (1 if sum(votes) * 2 >= len(votes) else 0)
            pts = _bridge_gap_points(i, j, valid, x, y, sp_side, target_side, af, ax, ay, asc)
            if len(pts) >= 2:
                _fill_gap_values(pts, i, j, x, y)
                valid[i:j] = True
                sp_side[i:j] = target_side
        i = j
    out = dict(traj)
    out.update(valid=valid, x=x, y=y, sprite_side=sp_side)
    out["present"] = _compute_present_mask(out)
    return out


def _sprite_shapes_vec(sprites: dict[str, LogoSprite]) -> np.ndarray:
    sp_l = sprites.get("L")
    sp_r = sprites.get("R")
    return np.array(
        [
            sp_l.alpha.shape[0] if sp_l is not None else 0,
            sp_l.alpha.shape[1] if sp_l is not None else 0,
            sp_r.alpha.shape[0] if sp_r is not None else 0,
            sp_r.alpha.shape[1] if sp_r is not None else 0,
        ],
        dtype=np.int32,
    )


def track_logo_trajectory(
    src: Path,
    info: VideoInfo,
    sprites: dict[str, LogoSprite],
    banners: dict[str, BannerSpec],
    cache_path: Path | None = None,
    anchor_step: int = 3,
    anchor_thresh: float = 0.25,
) -> dict[str, np.ndarray]:
    """Pass 1: decode at 0.5x via ffmpeg, full-frame Sobel template search every 3rd frame, PCHIP per segment."""
    expected_shapes = _sprite_shapes_vec(sprites)
    if cache_path is not None and cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        traj = {k: data[k] for k in data.files}
        cur_ver = int(traj["traj_ver"][0]) if ("traj_ver" in traj and len(traj["traj_ver"]) >= 1) else 0
        shapes_ok = (
            "sprite_shapes" in traj
            and len(traj["sprite_shapes"]) == 4
            and np.array_equal(traj["sprite_shapes"].astype(np.int32), expected_shapes)
        )
        if cur_ver in (5, 6) and shapes_ok:
            if cur_ver < 6 or "present" not in traj:
                traj = repair_traj_gaps(traj)
                traj["traj_ver"] = np.array([6], dtype=np.int32)
                np.savez_compressed(cache_path, **traj)
            valid_pct = 100.0 * float(traj["valid"].mean()) if len(traj["valid"]) else 0.0
            present_pct = 100.0 * float(traj["present"].mean()) if len(traj["present"]) else 0.0
            invalid_cnt = int((~traj["valid"]).sum())
            print(
                f"[vidclean:traj] Loaded cached trajectory ({len(traj['valid'])}f): "
                f"valid={valid_pct:.1f}%, present={present_pct:.1f}%, invalid={invalid_cnt}"
            )
            return traj
        print("[vidclean:traj] Sprite shapes/version changed or cache stale; recomputing trajectory ...")

    if not sprites:
        raise RuntimeError("Cannot track floating logo without calibrated sprites")

    t0 = time.time()
    hw = max(64, info.width // 2)
    hh = max(64, info.height // 2)
    sx = info.width / float(hw)
    sy = info.height / float(hh)

    # Half-resolution Sobel templates (search full frame y in [0, hh], no 10-90% restriction)
    half_tmpls: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k, sp in sprites.items():
        a_h = cv2.resize(sp.alpha, (max(8, int(round(sp.alpha.shape[1] / sx))), max(8, int(round(sp.alpha.shape[0] / sy)))), interpolation=cv2.INTER_AREA)
        half_tmpls[k] = (
            cv2.Sobel(a_h, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(a_h, cv2.CV_32F, 0, 1, ksize=3),
        )

    single_banner_side = next(iter(banners)) if len(banners) == 1 else None
    single_sprite_key = next(iter(sprites)) if len(sprites) == 1 else None
    banner_half_rects: list[tuple[int, int, int, int]] = []
    for b in banners.values():
        bys, bxs = np.where(b.bin_mask > 0.25)
        if len(bys) > 0:
            fx1 = b.x + int(bxs.min())
            fy1 = b.y + int(bys.min())
            fx2 = b.x + int(bxs.max()) + 1
            fy2 = b.y + int(bys.max()) + 1
        else:
            fx1, fy1, fx2, fy2 = b.x, b.y, b.x + b.w, b.y + b.h
        banner_half_rects.append(
            (
                max(0, int(np.floor(fx1 / sx)) - 4),
                max(0, int(np.floor(fy1 / sy)) - 4),
                min(hw, int(np.ceil(fx2 / sx)) + 4),
                min(hh, int(np.ceil(fy2 / sy)) + 4),
            )
        )

    dec_cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(src),
        "-vf",
        f"scale={hw}:{hh}",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None

    frame_bytes = hw * hh * 3
    raw_sides: list[int] = []  # 0="L", 1="R"
    samples: list[tuple[int, float, float, float, int]] = []  # (frame_idx, x, y, score, sprite_side_int)
    top_h = min(hh, 105)
    f_idx = 0

    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            f = np.frombuffer(buf, dtype=np.uint8).reshape((hh, hw, 3))
            if single_banner_side is not None:
                s_bin = 0 if single_banner_side == "L" else 1
            else:
                yl = _yellow_score(f[:top_h, : int(hw * 0.45)])
                yr = _yellow_score(f[:top_h, int(hw * 0.55) :])
                s_bin = 0 if yl >= yr else 1
            raw_sides.append(s_bin)

            if f_idx % anchor_step == 0:
                gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
                gx_m = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
                gy_m = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
                for bx1, by1, bx2, by2 in banner_half_rects:
                    gx_m[by1:by2, bx1:bx2] = 0.0
                    gy_m[by1:by2, bx1:bx2] = 0.0

                if single_sprite_key is not None:
                    keys_to_try = [single_sprite_key]
                else:
                    # Try both sprites when both exist and keep higher score
                    keys_to_try = ["L", "R"]

                best_sc = -1.0
                best_loc = (0, 0)
                best_k = keys_to_try[0]
                for k in keys_to_try:
                    tx, ty = half_tmpls[k]
                    if gx_m.shape[0] < tx.shape[0] or gx_m.shape[1] < tx.shape[1]:
                        continue
                    mv, ml = _match_sobel_bipolar(gx_m, gy_m, tx, ty)
                    if mv > best_sc:
                        best_sc = mv
                        best_loc = ml
                        best_k = k

                samples.append(
                    (
                        f_idx,
                        float(best_loc[0]) * sx,
                        float(best_loc[1]) * sy,
                        best_sc,
                        0 if best_k == "L" else 1,
                    )
                )
            f_idx += 1
    finally:
        proc.stdout.close()
        err_b = proc.stderr.read() if proc.stderr else b""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Trajectory decode failed (rc={rc}): {err_b.decode('utf-8', 'ignore')[-400:]}")

    n_frames = len(raw_sides)
    if n_frames == 0:
        raise RuntimeError("No frames decoded during trajectory pass")

    smooth_sides = _median_smooth_binary(raw_sides, k=7)

    # Initial phase segments = contiguous runs of equal smooth side
    phase_runs: list[tuple[int, int, int]] = []
    cur_s = smooth_sides[0]
    run_st = 0
    for i in range(1, n_frames):
        if smooth_sides[i] != cur_s:
            phase_runs.append((run_st, i, cur_s))
            run_st = i
            cur_s = smooth_sides[i]
    phase_runs.append((run_st, n_frames, cur_s))

    # Index samples by segment and additionally split where consecutive high-score anchors jump >80px within 3 frames
    x_arr = np.zeros(n_frames, dtype=np.float32)
    y_arr = np.zeros(n_frames, dtype=np.float32)
    valid_arr = np.zeros(n_frames, dtype=bool)
    sprite_side_arr = np.array(smooth_sides, dtype=np.uint8)  # 0="L", 1="R"

    sub_segments: list[tuple[int, int, int, list[tuple[int, float, float, float, int]]]] = []
    for seg_a, seg_b, seg_side in phase_runs:
        seg_samps = [s for s in samples if seg_a <= s[0] < seg_b]
        # Split on >80px jump between consecutive >=anchor_thresh anchors within <=3 frames
        high = [s for s in seg_samps if s[3] >= anchor_thresh]
        split_pts = [seg_a]
        for idx in range(1, len(high)):
            f0, x0, y0, _, _ = high[idx - 1]
            f1, x1, y1, _, _ = high[idx]
            if (f1 - f0) <= 3 and np.hypot(x1 - x0, y1 - y0) > 80.0:
                split_pts.append((f0 + f1 + 1) // 2)
        split_pts.append(seg_b)
        for p_idx in range(len(split_pts) - 1):
            a, b = split_pts[p_idx], split_pts[p_idx + 1]
            sub_s = [s for s in seg_samps if a <= s[0] < b]
            sub_segments.append((a, b, seg_side, sub_s))

    total_clean_anchors = 0
    for seg_a, seg_b, seg_side, sub_s in sub_segments:
        raw4 = [(fi, ax, ay, sc) for fi, ax, ay, sc, _ in sub_s]
        cleaned = _clean_segment_anchors(raw4, anchor_thresh=anchor_thresh)
        if len(cleaned) < 4:
            continue
        total_clean_anchors += len(cleaned)
        af = np.array([c[0] for c in cleaned], dtype=np.float64)
        ax = np.array([c[1] for c in cleaned], dtype=np.float64)
        ay = np.array([c[2] for c in cleaned], dtype=np.float64)

        px = PchipInterpolator(af, ax, extrapolate=False)
        py = PchipInterpolator(af, ay, extrapolate=False)
        t_eval = np.clip(np.arange(seg_a, seg_b, dtype=np.float64), af[0], af[-1])
        x_arr[seg_a:seg_b] = px(t_eval).astype(np.float32)
        y_arr[seg_a:seg_b] = py(t_eval).astype(np.float32)
        valid_arr[seg_a:seg_b] = True

        # Vote dominant sprite side among high-score samples in this sub-segment
        if single_sprite_key is None:
            votes = [s[4] for s in sub_s if s[3] >= anchor_thresh]
            if votes:
                dom_sp = 1 if sum(votes) * 2 >= len(votes) else 0
                sprite_side_arr[seg_a:seg_b] = dom_sp

    anchor_frames = np.array([s[0] for s in samples], dtype=np.int32)
    anchor_x = np.array([s[1] for s in samples], dtype=np.float32)
    anchor_y = np.array([s[2] for s in samples], dtype=np.float32)
    anchor_scores = np.array([s[3] for s in samples], dtype=np.float32)

    traj = {
        "x": x_arr,
        "y": y_arr,
        "side": np.array(smooth_sides, dtype=np.uint8),
        "sprite_side": sprite_side_arr,
        "valid": valid_arr,
        "anchor_frames": anchor_frames,
        "anchor_x": anchor_x,
        "anchor_y": anchor_y,
        "anchor_scores": anchor_scores,
        "sprite_shapes": expected_shapes,
        "traj_ver": np.array([6], dtype=np.int32),
    }
    traj = repair_traj_gaps(traj)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **traj)

    valid_pct = 100.0 * float(valid_arr.mean())
    invalid_cnt = int((~valid_arr).sum())
    anchor_cov = 100.0 * float((anchor_scores >= anchor_thresh).mean()) if len(anchor_scores) else 0.0
    print(
        f"[vidclean:traj] Tracked {n_frames}f in {time.time()-t0:.1f}s | "
        f"anchors>={anchor_thresh:.2f}: {anchor_cov:.1f}% ({total_clean_anchors} clean) | "
        f"valid={valid_pct:.1f}%, invalid={invalid_cnt}"
    )
    return traj


class _BatchedLamaMPS:
    def __init__(self, target_hw: tuple[int, int] = (96, 320)) -> None:
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.45")
        os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.25")
        import torch

        if not LAMA_WEIGHT_PATH.exists():
            _download_if_missing(LAMA_WEIGHT_URL, LAMA_WEIGHT_PATH)

        self.torch = torch
        self.target_h, self.target_w = target_hw
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = torch.jit.load(str(LAMA_WEIGHT_PATH), map_location="cpu").eval()
        try:
            self.model.to(self.device)
        except Exception:
            self.device = torch.device("cpu")

    def inpaint_batch(
        self,
        crops_bgr: list[np.ndarray],
        masks: list[np.ndarray] | np.ndarray,
        target_hw: tuple[int, int] | None = None,
        max_subbatch: int = 30,
    ) -> list[np.ndarray]:
        if not crops_bgr:
            return []
        torch = self.torch
        th, tw = target_hw if target_hw is not None else (self.target_h, self.target_w)

        single_mask = isinstance(masks, np.ndarray)
        if single_mask:
            m_sm = cv2.resize(masks, (tw, th), interpolation=cv2.INTER_NEAREST)
            m_sm = (m_sm > 0.25).astype(np.float32)

        restored: list[np.ndarray] = []
        eff_batch = max(1, min(int(max_subbatch), 4))
        for s0 in range(0, len(crops_bgr), eff_batch):
            sub_crops = crops_bgr[s0 : s0 + eff_batch]
            imgs = []
            ms = []
            orig_shapes: list[tuple[int, int]] = []
            for idx, bgr in enumerate(sub_crops):
                orig_shapes.append((bgr.shape[0], bgr.shape[1]))
                sm = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(sm, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                imgs.append(rgb.transpose(2, 0, 1))
                if not single_mask:
                    mm = cv2.resize(masks[s0 + idx], (tw, th), interpolation=cv2.INTER_NEAREST)
                    ms.append((mm > 0.25).astype(np.float32)[None])

            x_t = torch.from_numpy(np.stack(imgs, axis=0)).to(self.device)
            if single_mask:
                m_t = torch.from_numpy(m_sm)[None, None].expand(len(sub_crops), 1, th, tw).to(self.device)
            else:
                m_t = torch.from_numpy(np.stack(ms, axis=0)).to(self.device)

            with torch.inference_mode():
                out_t = self.model(x_t, m_t)
                out_np = np.clip(
                    out_t.detach().cpu().numpy().transpose(0, 2, 3, 1) * 255.0, 0, 255
                ).astype(np.uint8)
            del x_t, m_t, out_t

            for i in range(len(sub_crops)):
                oh, ow = orig_shapes[i]
                bgr_sm = cv2.cvtColor(out_np[i], cv2.COLOR_RGB2BGR)
                bgr_full = cv2.resize(bgr_sm, (ow, oh), interpolation=cv2.INTER_CUBIC)
                restored.append(bgr_full)
        if self.device.type == "mps":
            torch.mps.empty_cache()
        return restored

    def inpaint_keyframes(
        self,
        crops_bgr: list[np.ndarray],
        bin_mask: np.ndarray,
    ) -> list[np.ndarray]:
        return self.inpaint_batch(crops_bgr, bin_mask, target_hw=(self.target_h, self.target_w))


def compute_propainter_windows(
    t_len: int,
    neighbor_len: int = 10,
    neighbor_stride: int = 5,
) -> list[tuple[int, list[int]]]:
    """Return (center_f0, nids) windows guaranteeing every index in 0..t_len-1 is covered."""
    half = max(1, neighbor_len // 2)
    step = max(1, min(neighbor_stride, 2 * half))
    f0_list = list(range(0, t_len, step))
    if f0_list[-1] + half < t_len - 1:
        f0_list.append(t_len - 1)
    windows: list[tuple[int, list[int]]] = []
    for f0 in f0_list:
        nids = list(range(max(0, f0 - half), min(t_len, f0 + half + 1)))
        if len(nids) < 2:
            nids = list(range(max(0, t_len - 2), t_len))
        windows.append((f0, nids))
    return windows


class _MovingProPainterRunner:
    """Lazy-loaded temporal optical-flow ProPainter runner for moving ROI clips."""

    def __init__(self) -> None:
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.45")
        os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.25")
        import torch

        if not (PROPAINTER_DIR / "inference_propainter.py").exists():
            setup_ai()
        if str(PROPAINTER_DIR) not in sys.path:
            sys.path.insert(0, str(PROPAINTER_DIR))

        from model.modules.flow_comp_raft import RAFT_bi
        from model.propainter import InpaintGenerator
        from model.recurrent_flow_completion import RecurrentFlowCompleteNet

        self.torch = torch
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        weights = PROPAINTER_DIR / "weights"
        self.fix_raft = RAFT_bi(str(weights / "raft-things.pth"), self.device)
        self.fix_flow_complete = (
            RecurrentFlowCompleteNet(str(weights / "recurrent_flow_completion.pth"))
            .to(self.device)
            .eval()
        )
        self.model = InpaintGenerator(model_path=str(weights / "ProPainter.pth")).to(self.device).eval()

    def inpaint_clip(
        self,
        crops_bgr: list[np.ndarray],
        masks_u8: list[np.ndarray],
        raft_iters: int = 6,
        neighbor_len: int = 8,
        neighbor_stride: int = 6,
        ref_stride: int = 12,
    ) -> list[np.ndarray]:
        torch = self.torch
        t_len = len(crops_bgr)
        if t_len == 0:
            return []
        if t_len == 1:
            return [crops_bgr[0].copy()]

        rh, rw = crops_bgr[0].shape[:2]
        frames_rgb = np.stack([cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops_bgr], axis=0)
        frames_t = (
            torch.from_numpy(frames_rgb.astype(np.float32) / 255.0 * 2.0 - 1.0)
            .permute(0, 3, 1, 2)
            .unsqueeze(0)
            .to(self.device)
        )
        masks_np = np.stack([(m > 127).astype(np.float32) for m in masks_u8], axis=0)
        masks_t = torch.from_numpy(masks_np).unsqueeze(0).unsqueeze(2).to(self.device)
        flow_masks_t = masks_t.clone()

        comp_sum = np.zeros((t_len, rh, rw, 3), dtype=np.float32)
        comp_cnt = np.zeros((t_len, 1, 1, 1), dtype=np.float32)

        with torch.inference_mode():
            short_len = 12
            ff_l, fb_l = [], []
            for f0 in range(0, t_len, short_len):
                f1 = min(t_len, f0 + short_len)
                sub = frames_t[:, f0:f1] if f0 == 0 else frames_t[:, f0 - 1 : f1]
                ff, fb = self.fix_raft(sub, iters=raft_iters)
                ff_l.append(ff)
                fb_l.append(fb)
            gt_flows_bi = (torch.cat(ff_l, dim=1), torch.cat(fb_l, dim=1))
            pred_flows_bi, _ = self.fix_flow_complete.forward_bidirect_flow(gt_flows_bi, flow_masks_t)
            pred_flows_bi = self.fix_flow_complete.combine_flow(gt_flows_bi, pred_flows_bi, flow_masks_t)

            masked_frames = frames_t * (1.0 - masks_t)
            prop_imgs, upd_local = self.model.img_propagation(
                masked_frames, pred_flows_bi, masks_t, interpolation="bilinear"
            )
            updated_frames = frames_t * (1.0 - masks_t) + prop_imgs.view(1, t_len, 3, rh, rw) * masks_t
            updated_masks = upd_local.view(1, t_len, 1, rh, rw)

            half = max(1, neighbor_len // 2)
            for f0, nids in compute_propainter_windows(t_len, neighbor_len=neighbor_len, neighbor_stride=neighbor_stride):
                rids = [i for i in range(0, t_len, ref_stride) if i not in nids]
                sel_imgs = updated_frames[:, nids + rids]
                sel_masks = masks_t[:, nids + rids]
                sel_upd = updated_masks[:, nids + rids]
                sel_flows = (pred_flows_bi[0][:, nids[:-1]], pred_flows_bi[1][:, nids[:-1]])
                pred = self.model(sel_imgs, sel_flows, sel_masks, sel_upd, len(nids))
                pred_np = (
                    ((pred.view(-1, 3, rh, rw).clamp(-1, 1) + 1.0) * 0.5 * 255.0)
                    .cpu()
                    .permute(0, 2, 3, 1)
                    .numpy()
                )
                if not np.all(np.isfinite(pred_np)):
                    raise RuntimeError("ProPainter produced non-finite values")
                for ii, idx in enumerate(nids):
                    bm = masks_np[idx][:, :, None]
                    img = pred_np[ii] * bm + frames_rgb[idx].astype(np.float32) * (1.0 - bm)
                    w = max(0.25, 1.0 - 0.5 * abs(idx - f0) / max(half, 1))
                    comp_sum[idx] += img * w
                    comp_cnt[idx, 0, 0, 0] += w

        assert bool(np.all(comp_cnt > 0.0)), "Uncovered frame in ProPainter inpaint_clip"
        avg = np.clip(comp_sum / comp_cnt, 0, 255).astype(np.uint8)
        del (
            frames_t,
            masks_t,
            flow_masks_t,
            ff_l,
            fb_l,
            gt_flows_bi,
            pred_flows_bi,
            masked_frames,
            prop_imgs,
            upd_local,
            updated_frames,
            updated_masks,
            sel_imgs,
            sel_masks,
            sel_upd,
            sel_flows,
            pred,
        )
        if self.device.type == "mps":
            torch.mps.empty_cache()
        return [cv2.cvtColor(avg[i], cv2.COLOR_RGB2BGR) for i in range(t_len)]


def propainter_adaptive_clip(
    pp: _MovingProPainterRunner,
    crops_full: list[np.ndarray],
    masks_full: list[np.ndarray],
    *,
    max_w: int = 440,
    max_h: int = 216,
    scale: float = 0.72,
    base_step: int = 2,
    max_kf_chunk: int = 20,
    raft_iters: int = 4,
    neighbor_len: int = 8,
    neighbor_stride: int = 8,
    ref_stride: int = 12,
) -> list[np.ndarray]:
    """Run MPS-safe adaptive-stride ProPainter + DIS bidirectional optical-flow interpolation."""
    t_len = len(crops_full)
    if t_len == 0:
        return []
    rh, rw = crops_full[0].shape[:2]
    if t_len == 1 or not any(np.any(m > 127) for m in masks_full):
        return [c.astype(np.float32) for c in crops_full]

    # Adaptive stride from median border MAD outside the mask union
    union_m = np.zeros((rh, rw), dtype=bool)
    for m in masks_full:
        union_m |= m > 127
    border = ~union_m
    if t_len <= 4:
        step = 1
    elif int(border.sum()) >= 64:
        grays = [cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32) for c in crops_full]
        mads = [float(np.mean(np.abs(grays[i][border] - grays[i - 1][border]))) for i in range(1, t_len)]
        med_mad = float(np.median(mads)) if mads else 99.0
        step = min(3, base_step + 1) if (med_mad < 3.5 and base_step >= 2) else max(1, base_step)
    else:
        step = max(1, base_step)

    kf = list(range(0, t_len, step))
    if kf[-1] != t_len - 1:
        kf.append(t_len - 1)
    if len(kf) < 2:
        kf = [0, t_len - 1]

    # Guard against ProPainter/RAFT NaN when crop height < 192 on MPS (Video 12 v3 fix)
    min_h = 192 if rh >= 192 else max(128, (rh // 8) * 8)
    dw = max(128, min(max_w, ((int(round(rw * scale)) + 7) // 8) * 8))
    dh = max(min_h, min(max_h, ((int(round(rh * scale)) + 7) // 8) * 8))
    if dw > rw:
        dw = max(64, (rw // 8) * 8)
    if dh > rh:
        dh = max(min_h if rh >= min_h else 64, (rh // 8) * 8)

    crops_sm = [
        cv2.resize(crops_full[k], (dw, dh), interpolation=cv2.INTER_AREA) if (dw, dh) != (rw, rh) else crops_full[k]
        for k in kf
    ]
    masks_sm = [
        (cv2.resize(masks_full[k], (dw, dh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255
        if (dw, dh) != (rw, rh)
        else (masks_full[k] > 127).astype(np.uint8) * 255
        for k in kf
    ]

    # Run ProPainter in MPS-safe keyframe chunks with 2-keyframe overlap crossfade
    kf_res_sm: dict[int, np.ndarray] = {}
    pos = 0
    while pos < len(kf):
        ov = min(2, pos) if pos > 0 else 0
        c0 = pos - ov
        c1 = min(len(kf), c0 + max_kf_chunk)
        if len(kf) - c1 == 1:
            c1 = min(len(kf), c1 + 1)
        if c1 - c0 < 2:
            c0 = max(0, c1 - 2)
            ov = max(0, pos - c0)
        try:
            sub_out = pp.inpaint_clip(
                crops_sm[c0:c1],
                masks_sm[c0:c1],
                raft_iters=raft_iters,
                neighbor_len=neighbor_len,
                neighbor_stride=neighbor_stride,
                ref_stride=ref_stride,
            )
        except RuntimeError as exc:
            if "non-finite" not in str(exc).lower():
                raise
            # Safe MPS fallback: retry chunk at min_h>=192 or fall back to LaMa on degenerate mask/crop
            if dh < 192:
                retry_crops = [cv2.resize(c, (max(192, dw), 192), interpolation=cv2.INTER_CUBIC) for c in crops_sm[c0:c1]]
                retry_masks = [cv2.resize(m, (max(192, dw), 192), interpolation=cv2.INTER_NEAREST) for m in masks_sm[c0:c1]]
                try:
                    raw_r = pp.inpaint_clip(retry_crops, retry_masks, raft_iters=4, neighbor_len=8, neighbor_stride=8, ref_stride=12)
                    sub_out = [cv2.resize(r, (dw, dh), interpolation=cv2.INTER_AREA) for r in raw_r]
                except RuntimeError:
                    lama_fb = _BatchedLamaMPS(target_hw=(max(192, _round64_clamped(dh, 512)), max(192, _round64_clamped(dw, 512))))
                    sub_out = lama_fb.inpaint_batch(
                        crops_sm[c0:c1],
                        [(m > 127).astype(np.float32) for m in masks_sm[c0:c1]],
                        max_subbatch=8,
                    )
                    del lama_fb
            else:
                lama_fb = _BatchedLamaMPS(target_hw=(max(192, _round64_clamped(dh, 512)), max(192, _round64_clamped(dw, 512))))
                sub_out = lama_fb.inpaint_batch(
                    crops_sm[c0:c1],
                    [(m > 127).astype(np.float32) for m in masks_sm[c0:c1]],
                    max_subbatch=8,
                )
                del lama_fb
        for ii, idx_kf in enumerate(range(c0, c1)):
            cur_arr = sub_out[ii].astype(np.float32)
            if not np.all(np.isfinite(cur_arr)):
                raise RuntimeError("ProPainter adaptive clip produced non-finite values")
            if ii < ov and idx_kf in kf_res_sm:
                w_cf = (ii + 1) / float(ov + 1)
                kf_res_sm[idx_kf] = kf_res_sm[idx_kf] * (1.0 - w_cf) + cur_arr * w_cf
            else:
                kf_res_sm[idx_kf] = cur_arr
        if pp.device.type == "mps":
            pp.torch.mps.empty_cache()
        if c1 >= len(kf):
            break
        pos = c1

    kf_out: dict[int, np.ndarray] = {}
    for idx_kf, frame_idx in enumerate(kf):
        r_sm = np.clip(kf_res_sm[idx_kf], 0, 255).astype(np.uint8)
        up = (
            cv2.resize(r_sm, (rw, rh), interpolation=cv2.INTER_CUBIC).astype(np.float32)
            if (dw, dh) != (rw, rh)
            else r_sm.astype(np.float32)
        )
        if np.any(masks_full[frame_idx] > 127):
            up = _harmonize_inpaint_patch(
                crops_full[frame_idx].astype(np.float32),
                up,
                (masks_full[frame_idx] > 127).astype(np.uint8) * 255,
            )
        kf_out[frame_idx] = up

    # Interpolate intermediate frames via cached bidirectional DIS optical flow
    dis = None
    flow_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    grid_x = grid_y = None
    out: list[np.ndarray] = [np.empty(0, dtype=np.float32)] * t_len
    for seg_i in range(len(kf)):
        k0 = kf[seg_i]
        out[k0] = kf_out[k0]
        if seg_i == len(kf) - 1:
            continue
        k1 = kf[seg_i + 1]
        if k1 - k0 <= 1:
            continue
        if dis is None:
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            grid_x, grid_y = np.meshgrid(np.arange(rw, dtype=np.float32), np.arange(rh, dtype=np.float32))
        pair = (k0, k1)
        if pair not in flow_cache:
            fw, fh = max(64, rw // 2), max(64, rh // 2)
            g0 = cv2.resize(cv2.cvtColor(np.clip(kf_out[k0], 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
            g1 = cv2.resize(cv2.cvtColor(np.clip(kf_out[k1], 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
            fl_f_s = dis.calc(g0, g1, None)
            fl_b_s = dis.calc(g1, g0, None)
            sx, sy = float(rw) / float(fw), float(rh) / float(fh)
            fl_f_u = cv2.resize(fl_f_s, (rw, rh), interpolation=cv2.INTER_LINEAR)
            fl_b_u = cv2.resize(fl_b_s, (rw, rh), interpolation=cv2.INTER_LINEAR)
            fl_f_u[:, :, 0] *= sx; fl_f_u[:, :, 1] *= sy
            fl_b_u[:, :, 0] *= sx; fl_b_u[:, :, 1] *= sy
            flow_cache[pair] = (fl_f_u, fl_b_u)
        fl_f, fl_b = flow_cache[pair]
        assert grid_x is not None and grid_y is not None
        span = float(k1 - k0)
        for i in range(k0 + 1, k1):
            t = (i - k0) / span
            w0 = cv2.remap(
                kf_out[k0],
                grid_x - t * fl_f[:, :, 0],
                grid_y - t * fl_f[:, :, 1],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            w1 = cv2.remap(
                kf_out[k1],
                grid_x - (1.0 - t) * fl_b[:, :, 0],
                grid_y - (1.0 - t) * fl_b[:, :, 1],
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            blend = (1.0 - t) * w0 + t * w1
            if np.any(masks_full[i] > 127):
                blend = _harmonize_inpaint_patch(
                    crops_full[i].astype(np.float32),
                    blend,
                    (masks_full[i] > 127).astype(np.uint8) * 255,
                )
            out[i] = blend
    return out


def _fit_unblend_params(
    patch_bgr: np.ndarray,
    alpha_2d: np.ndarray,
    gx_a: np.ndarray | None = None,
    gy_a: np.ndarray | None = None,
) -> tuple[float, float]:
    """Grid-search gain g and white W minimizing |corr(grad(clean_gray), grad(alpha))|."""
    a = alpha_2d.astype(np.float32)
    if gx_a is None:
        gx_a = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    if gy_a is None:
        gy_a = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)

    patch = patch_bgr.astype(np.float32)
    a3 = a[:, :, None]
    active2d = a3[:, :, 0] > 0.04
    if int(np.count_nonzero(active2d)) < 32:
        return 1.0, 218.0

    ax = gx_a[active2d]
    ay = gy_a[active2d]
    ax = ax - ax.mean()
    ay = ay - ay.mean()
    ax_norm = float(np.sqrt(np.dot(ax, ax))) + 1e-8
    ay_norm = float(np.sqrt(np.dot(ay, ay))) + 1e-8

    best_score = float("inf")
    best_gw = (1.0, 218.0)
    for g in (0.65, 0.80, 0.90, 1.0, 1.10, 1.25):
        a_eff = np.clip(g * a3, 0.0, 0.92)
        denom = np.maximum(1.0 - a_eff, 0.25)
        for W in (220.0, 238.0, 248.0, 255.0):
            clean = np.clip((patch - a_eff * W) / denom, 0.0, 255.0)
            c_gray = 0.114 * clean[:, :, 0] + 0.587 * clean[:, :, 1] + 0.299 * clean[:, :, 2]
            gx_c = cv2.Sobel(c_gray, cv2.CV_32F, 1, 0, ksize=3)[active2d]
            gy_c = cv2.Sobel(c_gray, cv2.CV_32F, 0, 1, ksize=3)[active2d]
            gx_c = gx_c - gx_c.mean()
            gy_c = gy_c - gy_c.mean()
            rx = abs(float(np.dot(gx_c, ax)) / ((float(np.sqrt(np.dot(gx_c, gx_c))) + 1e-8) * ax_norm))
            ry = abs(float(np.dot(gy_c, ay)) / ((float(np.sqrt(np.dot(gy_c, gy_c))) + 1e-8) * ay_norm))
            score = 0.5 * (rx + ry)
            if score < best_score:
                best_score = score
                best_gw = (g, W)
    return best_gw


def _unblend_floating_logo(
    frame: np.ndarray,
    sprite: LogoSprite,
    x: int,
    y: int,
    g: float = 1.0,
    W: float | None = None,
) -> None:
    h, w = frame.shape[:2]
    th, tw = sprite.alpha.shape[:2]
    if x >= w or y >= h or x + tw <= 0 or y + th <= 0:
        return
    fx1, fy1 = max(0, x), max(0, y)
    fx2, fy2 = min(w, x + tw), min(h, y + th)
    sx1, sy1 = fx1 - x, fy1 - y
    sx2, sy2 = sx1 + (fx2 - fx1), sy1 + (fy2 - fy1)

    a = sprite.alpha[sy1:sy2, sx1:sx2, None]
    patch = frame[fy1:fy2, fx1:fx2].astype(np.float32)

    a_eff = np.clip(g * a, 0.0, 0.92)
    wm = np.full_like(patch, float(W)) if W is not None else sprite.wm_bgr[sy1:sy2, sx1:sx2]

    active = a_eff > 0.04
    clean = (patch - a_eff * wm) / np.maximum(1.0 - a_eff, 0.25)
    floor_val = np.where(patch < 45.0, patch * 0.35, 0.0)
    clean = np.clip(clean, floor_val, 255.0)
    is_sub = np.min(patch, axis=2, keepdims=True) > 236.0
    out = np.where(active & (~is_sub), clean, patch)
    out_u8 = out.astype(np.uint8)
    opaque_2d = (a_eff[:, :, 0] > 0.72) & (~is_sub[:, :, 0])
    if np.any(opaque_2d):
        out_u8 = cv2.inpaint(out_u8, opaque_2d.astype(np.uint8) * 255, 2, cv2.INPAINT_TELEA)
    frame[fy1:fy2, fx1:fx2] = out_u8


def _round8(val: float) -> int:
    return max(16, ((int(round(val)) + 7) // 8) * 8)


def _round64_clamped(val: float, max_dim: int) -> int:
    r = ((int(round(val)) + 63) // 64) * 64
    max_mult8 = (max_dim // 8) * 8 or max_dim
    return max(64 if max_mult8 >= 64 else max_mult8, min(max_mult8, r))


def run_tracked_dual(
    src: Path,
    dst: Path,
    info: VideoInfo,
    hw: bool = False,
    start_time: float = 0.0,
    duration_limit: float | None = None,
    lama_size: tuple[int, int] = (96, 320),
    stride: int = 2,
    logo_mode: str = "inpaint",
    logo_scale: float = 1.0,
    banner_scale: float = 0.55,
    dilate_ksize: int = 9,
    anchor_thresh: float = 0.25,
    traj_cache_path: Path | None = None,
    brand_sweep: bool = True,
    banner_full_res: bool = False,
    logo_lama: str = "off",
    logo_lama_cap: float = 0.5,
    sweep_inpaint: bool = True,
) -> Path:
    """Remove alternating top banners, floating logos (offline traj + LaMa), and OCR/icon props."""
    t_start = time.time()
    print("[vidclean:dual] Calibrating top banner masks ...")
    banners = calibrate_banners(src)
    for k, b in banners.items():
        print(f"  - Banner {k}: x={b.x}, y={b.y}, w={b.w}, h={b.h}")

    sprites: dict[str, LogoSprite]
    traj: dict[str, np.ndarray] | None = None
    work_dir = traj_cache_path.parent if traj_cache_path is not None else src.parent
    if logo_mode in ("inpaint", "propainter", "lama_tight"):
        sprites, traj = calibrate_and_track(src, info, banners, work_dir=work_dir)
    else:
        print("[vidclean:dual] Calibrating floating logo templates ...")
        sprites = calibrate_floating_logos(src)

    for k, s in sprites.items():
        print(f"  - Floating Logo {k}: shape={s.alpha.shape}, max_alpha={s.alpha.max():.2f}")

    # Precompute stroke-only binary mask, symmetrized closed tight LaMa mask, and filled 15px ProPainter mask
    sprite_filled_masks: dict[str, np.ndarray] = {}
    sprite_tight_masks: dict[str, np.ndarray] = {}
    sprite_pp_masks: dict[str, np.ndarray] = {}
    close_5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    close_11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    tight_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    pp_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    def _effective_alpha(side_key: str) -> np.ndarray:
        cur = sprites[side_key].alpha
        alt_key = "R" if side_key == "L" else "L"
        alt = sprites.get(alt_key)
        if alt is None:
            return cur
        # Heal clipped specular rims / D-bites using the aligned horizontal mirror when L/R are symmetric
        a_alt = np.ascontiguousarray(np.fliplr(alt.alpha))
        if a_alt.shape[0] < cur.shape[0] or a_alt.shape[1] < cur.shape[1]:
            return cur
        g_cur = cv2.Sobel(cur, cv2.CV_32F, 1, 0, ksize=3)
        g_alt = cv2.Sobel(a_alt, cv2.CV_32F, 1, 0, ksize=3)
        res_sym = cv2.matchTemplate(g_alt, g_cur, cv2.TM_CCOEFF_NORMED)
        _, mv_sym, _, ml_sym = cv2.minMaxLoc(res_sym)
        if mv_sym < 0.80:
            return cur
        ox, oy = int(ml_sym[0]), int(ml_sym[1])
        patch = a_alt[oy : oy + cur.shape[0], ox : ox + cur.shape[1]]
        return np.maximum(cur, patch)

    for k, s in sprites.items():
        eff_a = _effective_alpha(k)
        m0 = (eff_a > 0.06).astype(np.uint8) * 255
        m0 = cv2.morphologyEx(m0, cv2.MORPH_CLOSE, close_5)
        sprite_filled_masks[k] = m0

        mt = (eff_a > 0.035).astype(np.uint8) * 255
        mt = cv2.morphologyEx(mt, cv2.MORPH_CLOSE, close_11)
        cnts_t, _ = cv2.findContours(mt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts_t:
            cv2.drawContours(mt, cnts_t, -1, 255, cv2.FILLED)
        # Convex-hull heal ONLY the mango circle outer rim (left/right end 170px) so specular edge bites never leak
        if mt.shape[1] >= 200:
            rx1, rx2 = (mt.shape[1] - 170, mt.shape[1]) if k == "L" else (0, 170)
            m_end = mt[:, rx1:rx2]
            c_end, _ = cv2.findContours(m_end, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if c_end:
                cv2.drawContours(m_end, [cv2.convexHull(max(c_end, key=cv2.contourArea))], -1, 255, cv2.FILLED)
        mt = cv2.dilate(mt, tight_kern)
        sprite_tight_masks[k] = mt

        # Thin-stroke native silhouette for ProPainter: keep interior gaps open so eyes/mouths/details
        # visible between strokes survive cleanly (requires zero-cloud donor sprite; no brick fill!).
        mp = (eff_a > 0.035).astype(np.uint8) * 255
        mp = cv2.dilate(mp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        sprite_pp_masks[k] = mp

    lama = _BatchedLamaMPS(target_hw=lama_size)
    propainter = _MovingProPainterRunner() if logo_mode == "propainter" else None

    # Precompute uniform logo crop & target sizes when logo_mode == "inpaint"
    crop_w = crop_h = lama_logo_w = lama_logo_h = 0
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_ksize, dilate_ksize))
    alpha_dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    protect_kernel = np.ones((5, 5), np.uint8)
    if logo_mode == "inpaint" and sprites:
        max_tw = max(s.alpha.shape[1] for s in sprites.values())
        max_th = max(s.alpha.shape[0] for s in sprites.values())
        crop_w = min(info.width, _round8(max_tw + 64))
        crop_h = min(info.height, _round8(max_th + 64))
        lama_logo_w = min(crop_w, _round8(crop_w * logo_scale))
        lama_logo_h = min(crop_h, _round8(crop_h * logo_scale))
        print(
            f"[vidclean:dual] Logo LaMa crop={crop_w}x{crop_h}, "
            f"infer={lama_logo_w}x{lama_logo_h}, dilate={dilate_ksize}px"
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    dec_cmd = ["ffmpeg", "-v", "error"]
    if start_time > 0:
        dec_cmd.extend(["-ss", f"{start_time:.3f}"])
    dec_cmd.extend(["-i", str(src)])
    if duration_limit is not None:
        dec_cmd.extend(["-t", f"{duration_limit:.3f}"])
    dec_cmd.extend([*build_decode_vf(info), "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"])

    enc_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{info.width}x{info.height}",
        "-r",
        info.r_frame_rate,
        "-i",
        "pipe:0",
    ]
    if info.has_audio:
        if start_time > 0:
            enc_cmd.extend(["-ss", f"{start_time:.3f}"])
        enc_cmd.extend(["-i", str(src)])
        if duration_limit is not None:
            enc_cmd.extend(["-t", f"{duration_limit:.3f}"])
        enc_cmd.extend(["-map", "0:v:0", "-map", "1:a?"])
    else:
        enc_cmd.extend(["-map", "0:v:0"])

    enc_cmd.extend(build_encode_vf(info))
    enc_cmd.extend(build_video_encode_args(info, hw=hw))
    enc_cmd.extend(build_audio_copy_args(info))
    enc_cmd.extend(["-movflags", "+faststart", str(dst)])

    dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert dec_proc.stdout is not None and enc_proc.stdin is not None

    frame_bytes = info.width * info.height * 3
    total_expected = int((duration_limit if duration_limit is not None else info.duration) * info.fps) or 1
    chunk_size = 90 if logo_mode == "propainter" else 60
    start_frame_offset = int(round(start_time * info.fps))

    # Fallback online state if logo_mode == "unblend"
    y_min = int(info.height * 0.10)
    y_max = int(info.height * 0.90)
    prev_xy: dict[str, tuple[float, float] | None] = {"L": None, "R": None}
    vel_xy: dict[str, tuple[float, float]] = {"L": (1.5, 3.0), "R": (1.5, 3.0)}
    miss_streak: dict[str, int] = {"L": 0, "R": 0}

    processed_frames = 0
    log_step = 5
    next_log_pct = log_step
    stage_t = {"ocr_wait": 0.0, "banner": 0.0, "logo": 0.0, "sweep": 0.0, "encode": 0.0}
    banner_ema_state: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _boxes_intersect(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
        return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])

    def _submit_chunk_ocr(
        executor: ThreadPoolExecutor,
        raw_batch: list[np.ndarray],
    ) -> dict[int, Future[tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]]]:
        if not brand_sweep:
            return {}

        def _analyze(img_bgr: np.ndarray) -> tuple[
            list[tuple[int, int, int, int]],
            list[tuple[int, int, int, int]],
            list[tuple[int, int, int, int]],
        ]:
            hits = ocr_frame(img_bgr, max_side=1280)
            raw_b = group_brand_boxes(hits)
            exp_b = [expand_block(img_bgr, b) for b in raw_b]
            non_b = [box for txt, _, box in hits if not is_brand(txt)]
            icons = detect_mango_leaf_icons(img_bgr) if sweep_inpaint else []
            return exp_b, non_b, icons

        return {k: executor.submit(_analyze, raw_batch[k].copy()) for k in range(0, len(raw_batch), 10)}

    def _process_chunk(
        batch: list[np.ndarray],
        chunk_start_abs: int,
        ocr_futures: dict[int, Future],
    ) -> None:
        n = len(batch)
        if n == 0:
            return

        # Preserve pre-banner grayscale frames for prop template tracking & shot-cut detection
        raw_grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in batch]
        thumbs: list[np.ndarray] = [
            cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
            for g in raw_grays
        ]
        shot_breaks = [
            float(np.mean(np.abs(thumbs[m + 1] - thumbs[m]))) > 18.0
            for m in range(max(0, n - 1))
        ]
        pp_hists = [
            cv2.normalize(
                cv2.calcHist([np.clip(t, 0, 255).astype(np.uint8)], [0], None, [32], [0, 256]),
                None,
            ).flatten()
            for t in thumbs
        ]
        pp_breaks: list[bool] = []
        for m in range(max(0, n - 1)):
            diff_m = float(np.mean(np.abs(thumbs[m + 1] - thumbs[m])))
            corr_m = float(cv2.compareHist(pp_hists[m], pp_hists[m + 1], cv2.HISTCMP_CORREL))
            pp_breaks.append(diff_m > 42.0 or (diff_m > 28.0 and corr_m < 0.70))

        def _same_shot(a: int, b: int) -> bool:
            if a == b:
                return True
            lo, hi = (a, b) if a < b else (b, a)
            return not any(shot_breaks[lo:hi])

        def _same_pp_shot(a: int, b: int) -> bool:
            if a == b:
                return True
            lo, hi = (a, b) if a < b else (b, a)
            return not any(pp_breaks[lo:hi])

        # Determine side per frame
        if traj is not None:
            t_len = len(traj["side"])
            sides = [
                "L" if traj["side"][min(t_len - 1, chunk_start_abs + i)] == 0 else "R"
                for i in range(n)
            ]
        elif len(banners) == 1:
            only_side = next(iter(banners))
            sides = [only_side] * n
        else:
            raw_sides = [_classify_frame_side(f) for f in batch]
            sides = list(raw_sides)
            for i in range(1, n - 1):
                if raw_sides[i - 1] == raw_sides[i + 1] and raw_sides[i] != raw_sides[i - 1]:
                    sides[i] = raw_sides[i - 1]

        # 1. Banner removal FIRST — check BOTH L and R directly inside bin_mask (never miss inverted traj["side"]!)
        tb0 = time.time()
        banner_targets: dict[str, list[int]] = {}
        for sd_chk, ban_chk in banners.items():
            m_b = ban_chk.bin_mask > 0.5
            act: list[int] = []
            for fk in range(n):
                if sides[fk] == sd_chk:
                    act.append(fk)
                    continue
                sub_chk = batch[fk][ban_chk.y : ban_chk.y + ban_chk.h, ban_chk.x : ban_chk.x + ban_chk.w]
                if sub_chk.shape[:2] != m_b.shape:
                    continue
                hsv_c = cv2.cvtColor(sub_chk, cv2.COLOR_BGR2HSV)
                y_c = int(((hsv_c[:, :, 0] >= 15) & (hsv_c[:, :, 0] <= 36) & (hsv_c[:, :, 1] >= 165) & (hsv_c[:, :, 2] >= 175) & m_b).sum())
                g_c = int(((hsv_c[:, :, 0] >= 36) & (hsv_c[:, :, 0] <= 84) & (hsv_c[:, :, 1] >= 130) & (hsv_c[:, :, 2] >= 100) & m_b).sum())
                if y_c >= 800 and g_c >= 50:
                    act.append(fk)
            if act:
                banner_targets[sd_chk] = act

        for sd, active_fks in banner_targets.items():
            ban = banners.get(sd)
            if ban is None:
                continue
            # Split active_fks into contiguous runs
            runs_b: list[list[int]] = []
            for fk in active_fks:
                if not runs_b or fk != runs_b[-1][-1] + 1:
                    runs_b.append([fk])
                else:
                    runs_b[-1].append(fk)
            for run_b in runs_b:
                run_start, run_end = run_b[0], run_b[-1] + 1
                shot_spans: list[list[int]] = []
                cur_s: list[int] = []
                for fk in range(run_start, run_end):
                    if not cur_s or _same_pp_shot(cur_s[-1], fk):
                        cur_s.append(fk)
                    else:
                        shot_spans.append(cur_s)
                        cur_s = [fk]
                if cur_s:
                    shot_spans.append(cur_s)

                ban_u8 = (ban.bin_mask > 0.25).astype(np.uint8) * 255
                border_band = ban.bin_mask < 0.1
                f3 = ban.feather[:, :, None]

                if logo_mode == "propainter" and propainter is not None:
                    # Fast ultra-smooth static corner banners: LaMa keyframes (stride=6 static / 3 motion)
                    # + bidirectional DIS optical-flow midpoint interpolation + border-gated EMA (<0.85x flicker, 6x faster)
                    ban_target = (
                        (ban.h, ban.w)
                        if banner_full_res
                        else (_round64_clamped(ban.h * banner_scale, ban.h), _round64_clamped(ban.w * banner_scale, ban.w))
                    )
                    dis_ban = None
                    gx_b = gy_b = None
                    for sp_i, sp_frames in enumerate(shot_spans):
                        crops = [
                            batch[fk][ban.y : ban.y + ban.h, ban.x : ban.x + ban.w]
                            for fk in sp_frames
                        ]
                        sp_len = len(crops)
                        kf_indices = [0]
                        last_kf = 0
                        for idx in range(1, sp_len - 1):
                            mad = float(
                                np.mean(
                                    np.abs(
                                        crops[idx][border_band].astype(np.float32)
                                        - crops[last_kf][border_band].astype(np.float32)
                                    )
                                )
                            )
                            step_ok = (idx - last_kf >= 6 and mad < 1.8) or (idx - last_kf >= 3 and mad >= 1.8)
                            if mad > 12.0 or step_ok or (idx - last_kf >= 30):
                                kf_indices.append(idx)
                                last_kf = idx
                        if sp_len - 1 not in kf_indices:
                            kf_indices.append(sp_len - 1)

                        kf_crops = [crops[k] for k in kf_indices]
                        repaired_kf = lama.inpaint_batch(
                            kf_crops,
                            ban.bin_mask,
                            target_hw=ban_target,
                            max_subbatch=16,
                        )
                        harmonized_kf = [
                            _harmonize_inpaint_patch(crops[k].astype(np.float32), rep_k.astype(np.float32), ban_u8)
                            for k, rep_k in zip(kf_indices, repaired_kf)
                        ]

                        interp_reps: list[np.ndarray] = [np.empty(0, dtype=np.float32)] * sp_len
                        for seg_i in range(len(kf_indices)):
                            k0 = kf_indices[seg_i]
                            rep0 = harmonized_kf[seg_i]
                            interp_reps[k0] = rep0
                            if seg_i == len(kf_indices) - 1:
                                continue
                            k1 = kf_indices[seg_i + 1]
                            rep1 = harmonized_kf[seg_i + 1]
                            span = max(1, k1 - k0)
                            if span <= 1:
                                continue
                            kf_mad = float(
                                np.mean(
                                    np.abs(
                                        crops[k1][border_band].astype(np.float32)
                                        - crops[k0][border_band].astype(np.float32)
                                    )
                                )
                            )
                            if kf_mad < 2.5:
                                for kk in range(k0 + 1, k1):
                                    w1 = (kk - k0) / float(span)
                                    interp_reps[kk] = rep0 * (1.0 - w1) + rep1 * w1
                                continue
                            if dis_ban is None:
                                dis_ban = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
                                gx_b, gy_b = np.meshgrid(
                                    np.arange(ban.w, dtype=np.float32),
                                    np.arange(ban.h, dtype=np.float32),
                                )
                            fw_b, fh_b = max(64, ban.w // 2), max(64, ban.h // 2)
                            g0 = cv2.resize(cv2.cvtColor(np.clip(rep0, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw_b, fh_b), interpolation=cv2.INTER_AREA)
                            g1 = cv2.resize(cv2.cvtColor(np.clip(rep1, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw_b, fh_b), interpolation=cv2.INTER_AREA)
                            fl_f = cv2.resize(dis_ban.calc(g0, g1, None), (ban.w, ban.h), interpolation=cv2.INTER_LINEAR)
                            fl_b = cv2.resize(dis_ban.calc(g1, g0, None), (ban.w, ban.h), interpolation=cv2.INTER_LINEAR)
                            sx_b, sy_b = float(ban.w) / float(fw_b), float(ban.h) / float(fh_b)
                            fl_f[:, :, 0] *= sx_b; fl_f[:, :, 1] *= sy_b
                            fl_b[:, :, 0] *= sx_b; fl_b[:, :, 1] *= sy_b
                            assert gx_b is not None and gy_b is not None
                            for kk in range(k0 + 1, k1):
                                w1 = (kk - k0) / float(span)
                                w0_img = cv2.remap(
                                    rep0,
                                    gx_b - w1 * fl_f[:, :, 0],
                                    gy_b - w1 * fl_f[:, :, 1],
                                    cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE,
                                )
                                w1_img = cv2.remap(
                                    rep1,
                                    gx_b - (1.0 - w1) * fl_b[:, :, 0],
                                    gy_b - (1.0 - w1) * fl_b[:, :, 1],
                                    cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE,
                                )
                                blend = (1.0 - w1) * w0_img + w1 * w1_img
                                interp_reps[kk] = _harmonize_inpaint_patch(crops[kk].astype(np.float32), blend, ban_u8)

                        prev_raw_ban: np.ndarray | None = None
                        prev_ema_ban: np.ndarray | None = None
                        if sp_i == 0 and sd in banner_ema_state:
                            prev_raw_ban, prev_ema_ban = banner_ema_state[sd]
                        for pos, fk in enumerate(sp_frames):
                            cur_raw = crops[pos].astype(np.float32)
                            rep_ban = interp_reps[pos]
                            if prev_raw_ban is not None and prev_ema_ban is not None:
                                bmad = float(np.mean(np.abs(cur_raw[border_band] - prev_raw_ban[border_band])))
                                if bmad > 28.0:
                                    prev_raw_ban = prev_ema_ban = None
                                elif bmad < 1.5:
                                    rep_ban = 0.82 * prev_ema_ban + 0.18 * rep_ban
                                elif bmad < 4.5:
                                    rep_ban = 0.55 * prev_ema_ban + 0.45 * rep_ban
                            prev_raw_ban = cur_raw
                            prev_ema_ban = rep_ban
                            batch[fk][ban.y : ban.y + ban.h, ban.x : ban.x + ban.w] = np.clip(
                                rep_ban * f3 + cur_raw * (1.0 - f3), 0, 255
                            ).astype(np.uint8)
                        if prev_raw_ban is not None and prev_ema_ban is not None:
                            banner_ema_state[sd] = (prev_raw_ban, prev_ema_ban)
                else:
                    ban_target = (
                        (ban.h, ban.w)
                        if banner_full_res
                        else (_round64_clamped(ban.h * banner_scale, ban.h), _round64_clamped(ban.w * banner_scale, ban.w))
                    )
                    for sp_i, sp_frames in enumerate(shot_spans):
                        crops = [
                            batch[fk][ban.y : ban.y + ban.h, ban.x : ban.x + ban.w]
                            for fk in sp_frames
                        ]
                        sp_len = len(crops)
                        kf_indices = [0]
                        last_kf = 0
                        for idx in range(1, sp_len - 1):
                            mad = float(
                                np.mean(
                                    np.abs(
                                        crops[idx][border_band].astype(np.float32)
                                        - crops[last_kf][border_band].astype(np.float32)
                                    )
                                )
                            )
                            if (
                                mad > 12.0
                                or (idx - last_kf >= stride and mad >= 2.0)
                                or (idx - last_kf >= 30)
                            ):
                                kf_indices.append(idx)
                                last_kf = idx
                        if sp_len - 1 not in kf_indices:
                            kf_indices.append(sp_len - 1)

                        kf_crops = [crops[k] for k in kf_indices]
                        repaired_kf = lama.inpaint_batch(
                            kf_crops,
                            ban.bin_mask,
                            target_hw=ban_target,
                            max_subbatch=16,
                        )
                        harmonized_kf = [
                            _harmonize_inpaint_patch(crops[k].astype(np.float32), rep_k.astype(np.float32), ban_u8)
                            for k, rep_k in zip(kf_indices, repaired_kf)
                        ]

                        interp_reps: list[np.ndarray] = [np.empty(0, dtype=np.float32)] * sp_len
                        for seg_i in range(len(kf_indices)):
                            k0 = kf_indices[seg_i]
                            rep0 = harmonized_kf[seg_i]
                            if seg_i == len(kf_indices) - 1:
                                interp_reps[k0] = rep0
                            else:
                                k1 = kf_indices[seg_i + 1]
                                rep1 = harmonized_kf[seg_i + 1]
                                span = max(1, k1 - k0)
                                for kk in range(k0, k1):
                                    w1 = (kk - k0) / span
                                    interp_reps[kk] = rep0 * (1.0 - w1) + rep1 * w1

                        prev_raw_ban: np.ndarray | None = None
                        prev_ema_ban: np.ndarray | None = None
                        if sp_i == 0 and sd in banner_ema_state:
                            prev_raw_ban, prev_ema_ban = banner_ema_state[sd]
                        for pos, fk in enumerate(sp_frames):
                            cur_raw = crops[pos].astype(np.float32)
                            rep_ban = interp_reps[pos]
                            if prev_raw_ban is not None and prev_ema_ban is not None:
                                bmad = float(np.mean(np.abs(cur_raw[border_band] - prev_raw_ban[border_band])))
                                if bmad > 28.0:
                                    prev_raw_ban = prev_ema_ban = None
                                elif bmad < 1.5:
                                    rep_ban = 0.85 * prev_ema_ban + 0.15 * rep_ban
                                elif bmad < 4.5:
                                    rep_ban = 0.55 * prev_ema_ban + 0.45 * rep_ban
                            prev_raw_ban = cur_raw
                            prev_ema_ban = rep_ban
                            batch[fk][ban.y : ban.y + ban.h, ban.x : ban.x + ban.w] = np.clip(
                                rep_ban * f3 + cur_raw * (1.0 - f3), 0, 255
                            ).astype(np.uint8)
                        if prev_raw_ban is not None and prev_ema_ban is not None:
                            banner_ema_state[sd] = (prev_raw_ban, prev_ema_ban)
        stage_t["banner"] += time.time() - tb0

        # 2. Collect lookahead async OCR + mango-icon futures & compute shot cuts
        to0 = time.time()
        ocr_cache: dict[
            int,
            tuple[
                list[tuple[int, int, int, int]],
                list[tuple[int, int, int, int]],
                list[tuple[int, int, int, int]],
            ],
        ] = {k: fut.result() for k, fut in ocr_futures.items()}
        stage_t["ocr_wait"] += time.time() - to0

        def _build_protect_mask(frame_idx: int, frame_bgr: np.ndarray, solid_rect: bool = True) -> np.ndarray:
            if not ocr_cache:
                return np.zeros((info.height, info.width), dtype=np.uint8)
            nearest_k = min(
                (k for k in ocr_cache if abs(k - frame_idx) <= 12 and _same_shot(frame_idx, k)),
                key=lambda k: abs(k - frame_idx),
                default=None,
            )
            if nearest_k is None:
                return np.zeros((info.height, info.width), dtype=np.uint8)
            return build_dark_outline_protect_mask(frame_bgr, ocr_cache[nearest_k][1], solid_rect=solid_rect)

        sprite_bbox_per_frame: list[tuple[int, int, int, int] | None] = [None] * n

        # 3. Floating Logo removal (gated by present mask + per-frame local ±20px refine)
        tl0 = time.time()
        if logo_mode in ("inpaint", "propainter", "lama_tight") and traj is not None and sprites:
            t_len = len(traj["valid"])
            present_arr = traj.get("present", traj["valid"])
            batch_items: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
            crop_list: list[np.ndarray] = []
            mask_list: list[np.ndarray] = []

            # Stage A: local ±20px full-res Sobel match per present frame
            cands: list[tuple[LogoSprite, np.ndarray, int, int, float, np.ndarray] | None] = [None] * len(batch)
            for i, f in enumerate(batch):
                abs_i = min(t_len - 1, chunk_start_abs + i)
                if not present_arr[abs_i]:
                    continue
                sp_key = "L" if traj["sprite_side"][abs_i] == 0 else "R"
                sp = sprites.get(sp_key) or next(iter(sprites.values()))
                sp_filled = (
                    sprite_filled_masks[sp_key]
                    if sp_key in sprite_filled_masks
                    else next(iter(sprite_filled_masks.values()))
                )
                sp_pp = (
                    sprite_pp_masks[sp_key]
                    if sp_key in sprite_pp_masks
                    else next(iter(sprite_pp_masks.values()))
                )
                tx = int(round(float(traj["x"][abs_i])))
                ty = int(round(float(traj["y"][abs_i])))
                sh, sw = sp.alpha.shape[:2]

                # Per-frame full-res Sobel local refine in window ±20px around traj (x, y)
                wx1 = max(0, tx - 20)
                wy1 = max(0, ty - 20)
                wx2 = min(info.width, tx + sw + 20)
                wy2 = min(info.height, ty + sh + 20)
                lx, ly = tx, ty
                mv_w = 0.0
                if wx2 - wx1 >= sw and wy2 - wy1 >= sh:
                    w_gray = cv2.cvtColor(f[wy1:wy2, wx1:wx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
                    gx_w = cv2.Sobel(w_gray, cv2.CV_32F, 1, 0, ksize=3)
                    gy_w = cv2.Sobel(w_gray, cv2.CV_32F, 0, 1, ksize=3)
                    mv_w, ml_w = _match_sobel_bipolar(gx_w, gy_w, sp.gx, sp.gy)
                    if mv_w >= 0.18:
                        lx = wx1 + int(ml_w[0])
                        ly = wy1 + int(ml_w[1])
                if mv_w < 0.18 and len(sprites) > 1:
                    alt_key = "R" if sp_key == "L" else "L"
                    alt_sp = sprites.get(alt_key)
                    if alt_sp is not None:
                        ash, asw = alt_sp.alpha.shape[:2]
                        awx1 = max(0, tx - 20)
                        awy1 = max(0, ty - 20)
                        awx2 = min(info.width, tx + asw + 20)
                        awy2 = min(info.height, ty + ash + 20)
                        if awx2 - awx1 >= asw and awy2 - awy1 >= ash:
                            ag = cv2.cvtColor(f[awy1:awy2, awx1:awx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
                            agx = cv2.Sobel(ag, cv2.CV_32F, 1, 0, ksize=3)
                            agy = cv2.Sobel(ag, cv2.CV_32F, 0, 1, ksize=3)
                            mv_alt, ml_alt = _match_sobel_bipolar(agx, agy, alt_sp.gx, alt_sp.gy)
                            if mv_alt >= 0.18 and mv_alt > mv_w:
                                sp = alt_sp
                                sp_filled = sprite_filled_masks.get(alt_key, sp_filled)
                                sp_pp = sprite_pp_masks.get(alt_key, sp_pp)
                                lx = awx1 + int(ml_alt[0])
                                ly = awy1 + int(ml_alt[1])
                                mv_w = mv_alt
                cands[i] = (sp, sp_filled, lx, ly, float(mv_w), sp_pp)

            # Stage B: propainter bridges ±6 same-shot frames; inpaint/lama_tight use strict local presence
            # (never stamp onto teleported/absent frames where mv_w < 0.18).
            confirmed = [False] * len(batch)
            if logo_mode == "propainter":
                for i in range(len(batch)):
                    c = cands[i]
                    if c is not None and c[4] >= 0.18:
                        for j in range(max(0, i - 6), min(len(batch), i + 7)):
                            if cands[j] is not None and _same_shot(i, j):
                                confirmed[j] = True
                # Bridge trajectory-present low-contrast frames (e.g. f=12909..12915 dropout fix)
                for i in range(len(batch)):
                    if confirmed[i] or cands[i] is None:
                        continue
                    abs_i = min(t_len - 1, chunk_start_abs + i)
                    if present_arr[abs_i] and cands[i][4] >= 0.12:
                        tx_i = int(round(float(traj["x"][abs_i])))
                        ty_i = int(round(float(traj["y"][abs_i])))
                        if abs(cands[i][2] - tx_i) <= 30 and abs(cands[i][3] - ty_i) <= 30:
                            confirmed[i] = True
                # If a chunk boundary isolates a few present frames with no anchor in this chunk, still clean them
                if not any(confirmed):
                    for i in range(len(batch)):
                        abs_i = min(t_len - 1, chunk_start_abs + i)
                        if cands[i] is not None and present_arr[abs_i] and cands[i][4] >= 0.10:
                            confirmed[i] = True
            else:
                direct = [bool(c is not None and c[4] >= 0.18) for c in cands]
                for i in range(len(batch)):
                    if direct[i]:
                        confirmed[i] = True
                    elif cands[i] is not None:
                        prev_d = next((j for j in range(i - 1, max(-1, i - 3), -1) if direct[j] and _same_shot(j, i)), None)
                        next_d = next((j for j in range(i + 1, min(len(batch), i + 3)) if direct[j] and _same_shot(i, j)), None)
                        if prev_d is not None and next_d is not None:
                            cp, cn = cands[prev_d], cands[next_d]
                            assert cp is not None and cn is not None
                            if abs(cp[2] - cn[2]) < 25 and abs(cp[3] - cn[3]) < 25:
                                confirmed[i] = True

            if logo_mode == "propainter" and propainter is not None:
                # Smooth (lx, ly) across ±1 same-shot confirmed neighbors to eliminate ±1px jitter
                smoothed_xy: dict[int, tuple[int, int]] = {}
                for i in range(len(batch)):
                    if not confirmed[i] or cands[i] is None:
                        continue
                    nbrs = [
                        cands[j]
                        for j in (i - 1, i, i + 1)
                        if 0 <= j < len(batch) and confirmed[j] and cands[j] is not None and _same_pp_shot(i, j)
                    ]
                    if len(nbrs) >= 2:
                        sx = int(round(float(np.median([nb[2] for nb in nbrs]))))
                        sy = int(round(float(np.median([nb[3] for nb in nbrs]))))
                        smoothed_xy[i] = (sx, sy)
                for i, (sx, sy) in smoothed_xy.items():
                    sp_i, spf_i, _, _, mv_i, spp_i = cands[i]  # type: ignore[misc]
                    cands[i] = (sp_i, spf_i, sx, sy, mv_i, spp_i)

                # Group confirmed frames into bounded same-shot runs to keep MPS memory & span compact
                runs: list[list[int]] = []
                cur_run: list[int] = []
                cur_xs: list[int] = []
                cur_ys: list[int] = []
                for i in range(len(batch)):
                    if not confirmed[i]:
                        if cur_run:
                            runs.append(cur_run)
                            cur_run = []
                            cur_xs = []
                            cur_ys = []
                        continue
                    cand_i = cands[i]
                    assert cand_i is not None
                    cx, cy = cand_i[2], cand_i[3]
                    can_merge = bool(cur_run) and _same_pp_shot(cur_run[-1], i) and len(cur_run) < 36
                    if can_merge and len(cur_run) >= 2:
                        nx_min = min(min(cur_xs), cx)
                        nx_max = max(max(cur_xs), cx)
                        ny_min = min(min(cur_ys), cy)
                        ny_max = max(max(cur_ys), cy)
                        if (nx_max - nx_min) > 120 or (ny_max - ny_min) > 120:
                            can_merge = False
                    if can_merge:
                        cur_run.append(i)
                        cur_xs.append(cx)
                        cur_ys.append(cy)
                    else:
                        if cur_run:
                            runs.append(cur_run)
                        cur_run = [i]
                        cur_xs = [cx]
                        cur_ys = [cy]
                if cur_run:
                    runs.append(cur_run)

                if len(runs) >= 2:
                    merged_runs: list[list[int]] = []
                    for r in runs:
                        if len(r) == 1 and merged_runs and _same_pp_shot(merged_runs[-1][-1], r[0]):
                            merged_runs[-1].extend(r)
                        else:
                            merged_runs.append(r)
                    runs = merged_runs

                prev_run: list[int] | None = None
                prev_raw_tail: dict[int, np.ndarray] = {}
                for run in runs:
                    ov = 0
                    ext_run = run
                    if (
                        prev_run is not None
                        and len(prev_run) >= 2
                        and len(run) >= 2
                        and _same_pp_shot(prev_run[-1], run[0])
                    ):
                        cand_ov = min(6, len(prev_run) // 2)
                        while cand_ov >= 2:
                            test_ext = prev_run[-cand_ov:] + run
                            xs_t = [cands[idx][2] for idx in test_ext]  # type: ignore[index]
                            ys_t = [cands[idx][3] for idx in test_ext]  # type: ignore[index]
                            if (max(xs_t) - min(xs_t)) <= 160 and (max(ys_t) - min(ys_t)) <= 160:
                                ov = cand_ov
                                ext_run = test_ext
                                break
                            cand_ov -= 2

                    next_raw_tail = {idx: batch[idx].copy() for idx in run[-6:]}

                    boxes = []
                    for i in ext_run:
                        cand = cands[i]
                        assert cand is not None
                        sp, _, lx, ly, _, _ = cand
                        sh, sw = sp.alpha.shape[:2]
                        sprite_bbox_per_frame[i] = (
                            max(0, lx),
                            max(0, ly),
                            min(info.width, lx + sw),
                            min(info.height, ly + sh),
                        )
                        boxes.append((lx, ly, lx + sw, ly + sh))

                    pad_pp = 40
                    rx1 = max(0, min(b[0] for b in boxes) - pad_pp)
                    ry1 = max(0, min(b[1] for b in boxes) - pad_pp)
                    rx2 = min(info.width, max(b[2] for b in boxes) + pad_pp)
                    ry2 = min(info.height, max(b[3] for b in boxes) + pad_pp)
                    rw = min((info.width // 8) * 8 or info.width, ((rx2 - rx1 + 7) // 8) * 8)
                    rh = min((info.height // 8) * 8 or info.height, ((ry2 - ry1 + 7) // 8) * 8)
                    if rx1 + rw > info.width:
                        rx1 = max(0, info.width - rw)
                    if ry1 + rh > info.height:
                        ry1 = max(0, info.height - rh)

                    pp_crops: list[np.ndarray] = []
                    pp_masks: list[np.ndarray] = []
                    prot_crops: list[np.ndarray | None] = []
                    for pos_i, i in enumerate(ext_run):
                        cand = cands[i]
                        assert cand is not None
                        sp, _, lx, ly, _, sp_pp = cand
                        sh, sw = sp.alpha.shape[:2]
                        src_frame = prev_raw_tail[i] if (pos_i < ov and i in prev_raw_tail) else batch[i]
                        crop_i = src_frame[ry1 : ry1 + rh, rx1 : rx1 + rw].copy()
                        mask_i = np.zeros((rh, rw), dtype=np.uint8)
                        rel_x, rel_y = lx - rx1, ly - ry1
                        dx1, dy1 = max(0, rel_x), max(0, rel_y)
                        dx2, dy2 = min(rw, rel_x + sw), min(rh, rel_y + sh)
                        sx1, sy1 = dx1 - rel_x, dy1 - rel_y
                        sx2, sy2 = sx1 + (dx2 - dx1), sy1 + (dy2 - dy1)
                        if dx2 > dx1 and dy2 > dy1:
                            mask_i[dy1:dy2, dx1:dx2] = sp_pp[sy1:sy2, sx1:sx2]
                        prot_crop = None
                        if brand_sweep:
                            pf = _build_protect_mask(i, src_frame, solid_rect=False)
                            pf[: int(info.height * 0.50), :] = 0
                            if np.any(pf):
                                pc = pf[ry1 : ry1 + rh, rx1 : rx1 + rw]
                                mask_i[pc > 0] = 0
                                prot_crop = pc
                        pp_crops.append(crop_i)
                        pp_masks.append(mask_i)
                        prot_crops.append(prot_crop)

                    if len(ext_run) < 2:
                        if not np.any(pp_masks[0]):
                            prev_run = run
                            prev_raw_tail = next_raw_tail
                            continue
                        long_s = max(rw, rh)
                        if long_s > 512:
                            sc_r = 512.0 / long_s
                            iw = int(round(rw * sc_r))
                            ih = int(round(rh * sc_r))
                        else:
                            iw, ih = rw, rh
                        inf_w = min(512, max(64, ((iw + 63) // 64) * 64))
                        inf_h = min(512, max(64, ((ih + 63) // 64) * 64))
                        rep_crops = lama.inpaint_batch(
                            pp_crops,
                            [(pp_masks[0] > 127).astype(np.float32)],
                            target_hw=(inf_h, inf_w),
                        )
                    else:
                        rep_crops = propainter_adaptive_clip(
                            propainter,
                            pp_crops,
                            pp_masks,
                            max_w=512,
                            max_h=256,
                            scale=0.85,
                            base_step=1,
                            max_kf_chunk=16,
                            raft_iters=2,
                            neighbor_len=5,
                            neighbor_stride=6,
                            ref_stride=10,
                        )
                    for pos_i, (i, rep, m_u8, pc) in enumerate(zip(ext_run, rep_crops, pp_masks, prot_crops)):
                        if not np.any(m_u8):
                            continue
                        m_f = (m_u8 > 127).astype(np.float32)
                        feather = np.clip(np.maximum(cv2.GaussianBlur(m_f, (9, 9), 2.5), m_f), 0.0, 1.0)
                        if pc is not None:
                            feather = np.where(pc > 0, 0.0, feather)
                        f3 = feather[:, :, None]
                        src_frame = prev_raw_tail[i] if (pos_i < ov and i in prev_raw_tail) else batch[i]
                        orig = src_frame[ry1 : ry1 + rh, rx1 : rx1 + rw].astype(np.float32)
                        comp = np.clip(rep.astype(np.float32) * f3 + orig * (1.0 - f3), 0, 255).astype(np.uint8)
                        if pos_i < ov:
                            w_cf = (pos_i + 1) / (ov + 1)
                            prev_patch = batch[i][ry1 : ry1 + rh, rx1 : rx1 + rw].astype(np.float32)
                            comp = np.clip(
                                prev_patch * (1.0 - w_cf) + comp.astype(np.float32) * w_cf, 0, 255
                            ).astype(np.uint8)
                        batch[i][ry1 : ry1 + rh, rx1 : rx1 + rw] = comp

                    prev_run = run
                    prev_raw_tail = next_raw_tail
            elif logo_mode == "lama_tight":
                # Stage C-tight: direct tight-silhouette LaMa + 2-frame static reuse + boundary harmonization
                tight_buckets: dict[
                    tuple[int, int],
                    list[tuple[int, int, int, int, int, np.ndarray, np.ndarray, np.ndarray]],
                ] = {}
                reuse_map: dict[int, list[tuple[int, int, int, int, int, np.ndarray, np.ndarray, np.ndarray]]] = {}
                last_kf: tuple[int, int, int, np.ndarray, tuple[int, int, int, int], np.ndarray] | None = None
                for i in range(len(batch)):
                    if not confirmed[i] or cands[i] is None:
                        continue
                    sp, _, lx, ly, _, _ = cands[i]  # type: ignore[misc]
                    sh, sw = sp.alpha.shape[:2]
                    mt = sprite_tight_masks.get(sp.side)
                    if mt is None:
                        continue
                    sprite_bbox_per_frame[i] = (
                        max(0, lx),
                        max(0, ly),
                        min(info.width, lx + sw),
                        min(info.height, ly + sh),
                    )
                    pad_t = 48
                    px1 = max(0, lx - pad_t)
                    py1 = max(0, ly - pad_t)
                    px2 = min(info.width, lx + sw + pad_t)
                    py2 = min(info.height, ly + sh + pad_t)
                    ch_t, cw_t = py2 - py1, px2 - px1
                    if ch_t < 16 or cw_t < 16:
                        continue
                    mask_crop = np.zeros((ch_t, cw_t), dtype=np.uint8)
                    dx1, dy1 = max(0, lx - px1), max(0, ly - py1)
                    dx2, dy2 = min(cw_t, lx + sw - px1), min(ch_t, ly + sh - py1)
                    sx1, sy1 = dx1 - (lx - px1), dy1 - (ly - py1)
                    sx2, sy2 = sx1 + (dx2 - dx1), sy1 + (dy2 - dy1)
                    if dx2 > dx1 and dy2 > dy1:
                        mask_crop[dy1:dy2, dx1:dx2] = mt[sy1:sy2, sx1:sx2]
                    if brand_sweep:
                        pf = _build_protect_mask(i, batch[i], solid_rect=False)
                        pf[: int(info.height * 0.50), :] = 0
                        if np.any(pf):
                            mask_crop[pf[py1:py2, px1:px2] > 0] = 0
                    if not np.any(mask_crop):
                        continue
                    crop_i = batch[i][py1:py2, px1:px2].copy()
                    m_f = (mask_crop > 127).astype(np.float32)
                    can_reuse = False
                    if last_kf is not None:
                        kf_i, kf_lx, kf_ly, kf_crop, kf_box, kf_mask = last_kf
                        if (
                            i - kf_i < 2
                            and _same_shot(kf_i, i)
                            and kf_box == (px1, py1, px2, py2)
                            and abs(lx - kf_lx) <= 2
                            and abs(ly - kf_ly) <= 2
                        ):
                            border = kf_mask == 0
                            if np.any(border) and float(np.mean(np.abs(crop_i[border].astype(np.float32) - kf_crop[border].astype(np.float32)))) < 2.0:
                                can_reuse = True
                    if can_reuse and last_kf is not None:
                        reuse_map.setdefault(last_kf[0], []).append((i, px1, py1, px2, py2, crop_i, m_f, mask_crop))
                        continue
                    inf_h = min(192, _round64_clamped(ch_t * 0.65, ch_t))
                    inf_w = min(384, _round64_clamped(cw_t * 0.65, cw_t))
                    tight_buckets.setdefault((inf_h, inf_w), []).append(
                        (i, px1, py1, px2, py2, crop_i, m_f, mask_crop)
                    )
                    last_kf = (i, lx, ly, crop_i, (px1, py1, px2, py2), mask_crop)

                for (inf_h, inf_w), items in tight_buckets.items():
                    rep_list = lama.inpaint_batch(
                        [it[5] for it in items],
                        [it[6] for it in items],
                        target_hw=(inf_h, inf_w),
                        max_subbatch=4,
                    )
                    for (i, px1, py1, px2, py2, orig_c, m_f, m_u8), rep in zip(items, rep_list):
                        rep_f = rep.astype(np.float32)
                        orig_f = orig_c.astype(np.float32)
                        rep_h = _harmonize_inpaint_patch(orig_f, rep_f, m_u8)
                        fea = cv2.GaussianBlur(m_f, (9, 9), 2.5)
                        fea = np.clip(np.maximum(fea, m_f), 0.0, 1.0)[:, :, None]
                        batch[i][py1:py2, px1:px2] = np.clip(rep_h * fea + orig_f * (1.0 - fea), 0, 255).astype(np.uint8)
                        for ri, rpx1, rpy1, rpx2, rpy2, rorig_c, rm_f, rm_u8 in reuse_map.get(i, ()):
                            rorig_f = rorig_c.astype(np.float32)
                            rrep_h = _harmonize_inpaint_patch(rorig_f, rep_f, rm_u8)
                            rfea = cv2.GaussianBlur(rm_f, (9, 9), 2.5)
                            rfea = np.clip(np.maximum(rfea, rm_f), 0.0, 1.0)[:, :, None]
                            batch[ri][rpy1:rpy2, rpx1:rpx2] = np.clip(rrep_h * rfea + rorig_f * (1.0 - rfea), 0, 255).astype(np.uint8)
            else:
                # Stage C: fit (g, W) on confirmed frames, smooth across window 7, unblend + optional stroke LaMa
                conf_indices = [i for i in range(len(batch)) if confirmed[i]]
                raw_gw: dict[int, tuple[float, float]] = {}
                for pos, i in enumerate(conf_indices):
                    is_cut = pos > 0 and not _same_shot(conf_indices[pos - 1], i)
                    if not (pos % 3 == 0 or pos == len(conf_indices) - 1 or is_cut):
                        continue
                    cand = cands[i]
                    assert cand is not None
                    sp, _, lx, ly, _, _ = cand
                    sh, sw = sp.alpha.shape[:2]
                    fx1, fy1 = max(0, lx), max(0, ly)
                    fx2, fy2 = min(info.width, lx + sw), min(info.height, ly + sh)
                    if fx2 > fx1 and fy2 > fy1:
                        sx1, sy1 = fx1 - lx, fy1 - ly
                        sx2, sy2 = sx1 + (fx2 - fx1), sy1 + (fy2 - fy1)
                        raw_gw[i] = _fit_unblend_params(
                            batch[i][fy1:fy2, fx1:fx2],
                            sp.alpha[sy1:sy2, sx1:sx2],
                            sp.gx[sy1:sy2, sx1:sx2],
                            sp.gy[sy1:sy2, sx1:sx2],
                        )
                    else:
                        raw_gw[i] = (1.0, 218.0)

                fitted_keys = sorted(raw_gw.keys())
                for pos, i in enumerate(conf_indices):
                    win_idx = [
                        conf_indices[q]
                        for q in range(max(0, pos - 3), min(len(conf_indices), pos + 4))
                        if _same_shot(i, conf_indices[q]) and conf_indices[q] in raw_gw
                    ]
                    if win_idx:
                        med_g = float(np.median([raw_gw[q][0] for q in win_idx]))
                        med_w = float(np.median([raw_gw[q][1] for q in win_idx]))
                    elif fitted_keys:
                        nearest_q = min(fitted_keys, key=lambda q: abs(q - i))
                        med_g, med_w = raw_gw[nearest_q]
                    else:
                        med_g, med_w = (1.0, 218.0)

                    f = batch[i]
                    cand = cands[i]
                    assert cand is not None
                    sp, sp_filled, lx, ly, _, _ = cand
                    sh, sw = sp.alpha.shape[:2]

                    sprite_bbox_per_frame[i] = (
                        max(0, lx),
                        max(0, ly),
                        min(info.width, lx + sw),
                        min(info.height, ly + sh),
                    )

                    prot_full = _build_protect_mask(i, f, solid_rect=True) if brand_sweep else None
                    # Exact 1px full-res lock before unblending prevents sub-pixel ghost ringing
                    rx1_l, ry1_l = max(0, lx - 3), max(0, ly - 3)
                    rx2_l, ry2_l = min(info.width, lx + sw + 3), min(info.height, ly + sh + 3)
                    if rx2_l - rx1_l >= sw and ry2_l - ry1_l >= sh:
                        g_l = cv2.cvtColor(f[ry1_l:ry2_l, rx1_l:rx2_l], cv2.COLOR_BGR2GRAY).astype(np.float32)
                        sc_l, loc_l = _match_sobel_bipolar(
                            cv2.Sobel(g_l, cv2.CV_32F, 1, 0, ksize=3),
                            cv2.Sobel(g_l, cv2.CV_32F, 0, 1, ksize=3),
                            sp.gx, sp.gy,
                        )
                        if sc_l >= 0.24:
                            lx, ly = rx1_l + int(loc_l[0]), ry1_l + int(loc_l[1])

                    _unblend_floating_logo(f, sp, lx, ly, g=med_g, W=med_w)

                    if logo_lama == "off":
                        fx1, fy1 = max(0, lx), max(0, ly)
                        fx2, fy2 = min(info.width, lx + sw), min(info.height, ly + sh)
                        sx1, sy1 = fx1 - lx, fy1 - ly
                        sx2, sy2 = sx1 + (fx2 - fx1), sy1 + (fy2 - fy1)
                        if fx2 > fx1 and fy2 > fy1:
                            mag = np.hypot(sp.gx[sy1:sy2, sx1:sx2], sp.gy[sy1:sy2, sx1:sx2])
                            mag_max = float(mag.max())
                            if mag_max > 0.0:
                                band = (
                                    cv2.dilate(
                                        (mag > 0.15 * mag_max).astype(np.uint8) * 255,
                                        np.ones((3, 3), np.uint8),
                                    )
                                    > 0
                                )
                                if prot_full is not None:
                                    band = band & (prot_full[fy1:fy2, fx1:fx2] == 0)
                                if np.any(band):
                                    patch = f[fy1:fy2, fx1:fx2]
                                    med_patch = cv2.medianBlur(patch, 3)
                                    patch[band] = med_patch[band]
                        continue

                    cx = lx + sw // 2
                    cy = ly + sh // 2
                    x1 = max(0, min(info.width - crop_w, cx - crop_w // 2))
                    y1 = max(0, min(info.height - crop_h, cy - crop_h // 2))

                    placed_mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
                    placed_alpha = np.zeros((crop_h, crop_w), dtype=np.float32)
                    rel_x, rel_y = lx - x1, ly - y1
                    dx1, dy1 = max(0, rel_x), max(0, rel_y)
                    dx2, dy2 = min(crop_w, rel_x + sw), min(crop_h, rel_y + sh)
                    sx1, sy1 = dx1 - rel_x, dy1 - rel_y
                    sx2, sy2 = sx1 + (dx2 - dx1), sy1 + (dy2 - dy1)
                    if dx2 > dx1 and dy2 > dy1:
                        placed_mask[dy1:dy2, dx1:dx2] = sp_filled[sy1:sy2, sx1:sx2]
                        placed_alpha[dy1:dy2, dx1:dx2] = sp.alpha[sy1:sy2, sx1:sx2]
                    if not np.any(placed_mask):
                        continue

                    dil_mask = cv2.dilate(placed_mask, dilate_kernel)
                    crop = f[y1 : y1 + crop_h, x1 : x1 + crop_w]
                    if prot_full is not None:
                        protect = prot_full[y1 : y1 + crop_h, x1 : x1 + crop_w]
                    else:
                        protect_raw = ((np.min(crop, axis=2) > 225) & (dil_mask > 0)).astype(np.uint8) * 255
                        protect = cv2.dilate(protect_raw, protect_kernel) if np.any(protect_raw) else protect_raw
                    inpaint_m = ((dil_mask > 0) & (protect == 0)).astype(np.float32)
                    if not np.any(inpaint_m):
                        continue

                    w_a = cv2.GaussianBlur(cv2.dilate(placed_alpha, alpha_dilate_kernel), (9, 9), 2.5)
                    feather = np.minimum(np.clip(w_a / 0.20, 0.0, 1.0), float(logo_lama_cap))
                    if np.any(protect):
                        feather = np.where(protect > 0, 0.0, feather)

                    crop_list.append(crop)
                    mask_list.append(inpaint_m)
                    batch_items.append((i, x1, y1, crop, feather))

                if crop_list:
                    repaired = lama.inpaint_batch(
                        crop_list,
                        mask_list,
                        target_hw=(lama_logo_h, lama_logo_w),
                        max_subbatch=16,
                    )
                    for (i, x1, y1, orig_crop, feather), rep_crop in zip(batch_items, repaired):
                        f3 = feather[:, :, None]
                        comp = rep_crop.astype(np.float32) * f3 + orig_crop.astype(np.float32) * (1.0 - f3)
                        batch[i][y1 : y1 + crop_h, x1 : x1 + crop_w] = np.clip(comp, 0, 255).astype(np.uint8)

        elif logo_mode == "unblend":
            for i, f in enumerate(batch):
                sd = sides[i]
                sp = sprites.get(sd)
                if sp is None:
                    continue
                gray_f = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
                sub = gray_f[y_min:y_max, :]
                gx_s = cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3)
                gy_s = cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3)
                mv, ml = _match_sobel_bipolar(gx_s, gy_s, sp.gx, sp.gy)
                if mv >= 0.21:
                    prev_xy[sd] = (float(ml[0]), float(y_min + ml[1]))
                    miss_streak[sd] = 0
                    _unblend_floating_logo(f, sp, int(ml[0]), int(y_min + ml[1]))
                elif prev_xy[sd] is not None:
                    miss_streak[sd] += 1
                    if miss_streak[sd] <= 12:
                        nx = prev_xy[sd][0] + vel_xy[sd][0]
                        ny = prev_xy[sd][1] + vel_xy[sd][1]
                        prev_xy[sd] = (nx, ny)
                        _unblend_floating_logo(f, sp, int(round(nx)), int(round(ny)))
                    else:
                        prev_xy[sd] = None
        stage_t["logo"] += time.time() - tl0

        # 4. Filtered + Same-Shot Prop-Tracked + Bucketed OCR & Mango-Icon Sweep
        ts0 = time.time()
        if brand_sweep and sweep_inpaint and ocr_cache:
            sweep_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            max_brand_area = 0.09 * float(info.width * info.height)
            max_icon_area = 0.08 * float(info.width * info.height)
            top_y = int(round(0.13 * info.height))
            buckets: dict[
                tuple[int, int],
                list[tuple[int, int, int, int, int, np.ndarray, np.ndarray, np.ndarray]],
            ] = {}

            def _box_ok(blk: tuple[int, int, int, int], is_icon: bool) -> bool:
                area_b = (blk[2] - blk[0]) * (blk[3] - blk[1])
                if area_b > (max_icon_area if is_icon else max_brand_area):
                    return False
                if is_icon and blk[1] < top_y:
                    return False
                return True

            filtered_ocr: dict[int, list[tuple[int, int, int, int]]] = {}
            tracked_blocks: list[list[tuple[int, int, int, int]]] = [[] for _ in range(n)]
            for k, (exp_b, _, icons) in ocr_cache.items():
                ban_k = banners.get(sides[k])
                ban_rect_k = (ban_k.x, ban_k.y, ban_k.x + ban_k.w, ban_k.y + ban_k.h) if ban_k is not None else None
                sp_k = sprite_bbox_per_frame[k]
                sp_exp_k = (
                    (max(0, sp_k[0] - 80), max(0, sp_k[1] - 80), min(info.width, sp_k[2] + 80), min(info.height, sp_k[3] + 80))
                    if sp_k is not None
                    else None
                )
                valid_k = [b for b in exp_b if _box_ok(b, False)] + [b for b in icons if _box_ok(b, True)]
                kept_k: list[tuple[int, int, int, int]] = []
                for blk in valid_k:
                    if ban_rect_k is not None and _boxes_intersect(blk, ban_rect_k):
                        continue
                    if sp_exp_k is not None and _boxes_intersect(blk, sp_exp_k):
                        continue
                    kept_k.append(blk)
                filtered_ocr[k] = kept_k

                for bx1, by1, bx2, by2 in kept_k:
                    tx1 = max(0, bx1 - 8)
                    ty1 = max(0, by1 - 8)
                    tx2 = min(info.width, bx2 + 8)
                    ty2 = min(info.height, by2 + 8)
                    tw, th = tx2 - tx1, ty2 - ty1
                    if tw < 8 or th < 8:
                        continue
                    tmpl = raw_grays[k][ty1:ty2, tx1:tx2]
                    off_x1, off_y1 = bx1 - tx1, by1 - ty1
                    off_x2, off_y2 = bx2 - tx1, by2 - ty1
                    for step_dir in (1, -1):
                        cx1, cy1, cx2, cy2 = tx1, ty1, tx2, ty2
                        miss = 0
                        t = k + step_dir
                        while 0 <= t < n and _same_shot(k, t):
                            wx1 = max(0, cx1 - 64)
                            wy1 = max(0, cy1 - 64)
                            wx2 = min(info.width, cx2 + 64)
                            wy2 = min(info.height, cy2 + 64)
                            if wx2 - wx1 < tw or wy2 - wy1 < th:
                                break
                            win = raw_grays[t][wy1:wy2, wx1:wx2]
                            res_t = cv2.matchTemplate(win, tmpl, cv2.TM_CCOEFF_NORMED)
                            _, mv_t, _, ml_t = cv2.minMaxLoc(res_t)
                            if mv_t >= 0.60:
                                cx1 = wx1 + int(ml_t[0])
                                cy1 = wy1 + int(ml_t[1])
                                cx2, cy2 = cx1 + tw, cy1 + th
                                tracked_blocks[t].append(
                                    (
                                        max(0, cx1 + off_x1),
                                        max(0, cy1 + off_y1),
                                        min(info.width, cx1 + off_x2),
                                        min(info.height, cy1 + off_y2),
                                    )
                                )
                                miss = 0
                            else:
                                miss += 1
                                if miss >= 2:
                                    break
                            t += step_dir

            for i, f in enumerate(batch):
                cand_blocks: list[tuple[int, int, int, int]] = list(tracked_blocks[i])
                for k, kept_k in filtered_ocr.items():
                    if abs(k - i) <= 10 and _same_shot(i, k):
                        cand_blocks.extend(kept_k)
                if not cand_blocks:
                    continue

                ban = banners.get(sides[i])
                ban_rect = (ban.x, ban.y, ban.x + ban.w, ban.y + ban.h) if ban is not None else None
                sp_box = sprite_bbox_per_frame[i]
                sp_exp = (
                    (max(0, sp_box[0] - 80), max(0, sp_box[1] - 80), min(info.width, sp_box[2] + 80), min(info.height, sp_box[3] + 80))
                    if sp_box is not None
                    else None
                )

                raw_mask = np.zeros((info.height, info.width), dtype=np.uint8)
                has_kept = False
                for blk in cand_blocks:
                    if (blk[2] - blk[0]) * (blk[3] - blk[1]) > max_brand_area:
                        continue
                    if ban_rect is not None and _boxes_intersect(blk, ban_rect):
                        continue
                    if sp_exp is not None and _boxes_intersect(blk, sp_exp):
                        continue
                    raw_mask[blk[1] : blk[3], blk[0] : blk[2]] = 255
                    has_kept = True

                if not has_kept:
                    continue

                ocr_mask = cv2.dilate(raw_mask, sweep_dilate)
                prot_full = _build_protect_mask(i, f, solid_rect=True)
                if np.any(prot_full):
                    ocr_mask[prot_full > 0] = 0
                if not np.any(ocr_mask):
                    continue

                num_reg, lbls, stats, _ = cv2.connectedComponentsWithStats(ocr_mask)
                for reg_i in range(1, num_reg):
                    rx, ry, rw, rh, area = [int(v) for v in stats[reg_i]]
                    if area < 32:
                        continue
                    pad_r = 48
                    rcx1 = max(0, rx - pad_r)
                    rcy1 = max(0, ry - pad_r)
                    rcx2 = min(info.width, rx + rw + pad_r)
                    rcy2 = min(info.height, ry + rh + pad_r)
                    rcw = min(info.width, ((rcx2 - rcx1 + 7) // 8) * 8)
                    rch = min(info.height, ((rcy2 - rcy1 + 7) // 8) * 8)
                    if rcx1 + rcw > info.width:
                        rcx1 = max(0, info.width - rcw)
                    if rcy1 + rch > info.height:
                        rcy1 = max(0, info.height - rch)

                    r_crop = f[rcy1 : rcy1 + rch, rcx1 : rcx1 + rcw].copy()
                    r_mask = (lbls[rcy1 : rcy1 + rch, rcx1 : rcx1 + rcw] == reg_i).astype(np.float32)
                    if not np.any(r_mask):
                        continue
                    r_prot = prot_full[rcy1 : rcy1 + rch, rcx1 : rcx1 + rcw]

                    long_s = max(rcw, rch)
                    if long_s > 512:
                        sc_r = 512.0 / long_s
                        iw = int(round(rcw * sc_r))
                        ih = int(round(rch * sc_r))
                    else:
                        iw, ih = rcw, rch
                    inf_w = min(512, max(64, ((iw + 63) // 64) * 64))
                    inf_h = min(512, max(64, ((ih + 63) // 64) * 64))
                    buckets.setdefault((inf_h, inf_w), []).append((i, rcx1, rcy1, rcw, rch, r_crop, r_mask, r_prot))

            for (inf_h, inf_w), items in buckets.items():
                b_crops = [it[5] for it in items]
                b_masks = [it[6] for it in items]
                rep_list = lama.inpaint_batch(b_crops, b_masks, target_hw=(inf_h, inf_w), max_subbatch=4)
                for (fi, rcx1, rcy1, rcw, rch, _, r_mask, r_prot), rep in zip(items, rep_list):
                    r_feather = cv2.GaussianBlur(r_mask, (9, 9), 2.5)
                    r_feather = np.clip(np.maximum(r_feather, r_mask), 0.0, 1.0)
                    if np.any(r_prot):
                        r_feather = np.where(r_prot > 0, 0.0, r_feather)
                    rf3 = r_feather[:, :, None]
                    cur_patch = batch[fi][rcy1 : rcy1 + rch, rcx1 : rcx1 + rcw].astype(np.float32)
                    r_u8 = (r_mask > 0.25).astype(np.uint8) * 255
                    rep_h = _harmonize_inpaint_patch(cur_patch, rep.astype(np.float32), r_u8)
                    comp = rep_h * rf3 + cur_patch * (1.0 - rf3)
                    batch[fi][rcy1 : rcy1 + rch, rcx1 : rcx1 + rcw] = np.clip(comp, 0, 255).astype(np.uint8)
        stage_t["sweep"] += time.time() - ts0

    ov_chunk = 6 if (logo_mode == "propainter" and propainter is not None) else 0
    held_raw_tail: list[np.ndarray] = []
    held_clean_tail: list[np.ndarray] = []
    raw_frames_read = 0

    def _emit_chunk(
        batch_in: list[np.ndarray],
        start_abs: int,
        futures: dict[int, Future],
        ov_prefix: int,
        is_final: bool,
    ) -> int:
        nonlocal held_clean_tail
        raw_head_thumbs = (
            [
                cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA).astype(
                    np.float32
                )
                for f in batch_in[: ov_prefix + 1]
            ]
            if ov_prefix > 0 and len(batch_in) > ov_prefix
            else []
        )

        _process_chunk(batch_in, start_abs, futures)

        te0 = time.time()
        if ov_prefix > 0 and len(held_clean_tail) == ov_prefix:
            same_across = bool(raw_head_thumbs) and all(
                float(np.mean(np.abs(raw_head_thumbs[m + 1] - raw_head_thumbs[m]))) <= 42.0
                for m in range(len(raw_head_thumbs) - 1)
            )
            for j in range(ov_prefix):
                if same_across:
                    w_cf = (j + 1) / (ov_prefix + 1)
                    batch_in[j] = np.clip(
                        held_clean_tail[j].astype(np.float32) * (1.0 - w_cf)
                        + batch_in[j].astype(np.float32) * w_cf,
                        0,
                        255,
                    ).astype(np.uint8)
                else:
                    batch_in[j] = held_clean_tail[j]

        if is_final or ov_chunk <= 0 or len(batch_in) <= ov_chunk:
            out_frames = batch_in
            held_clean_tail = []
        else:
            out_frames = batch_in[:-ov_chunk]
            held_clean_tail = batch_in[-ov_chunk:]

        for f in out_frames:
            enc_proc.stdin.write(f.tobytes())
        stage_t["encode"] += time.time() - te0
        return len(batch_in) - ov_prefix

    def _prepare_batch(
        new_frames: list[np.ndarray],
        executor: ThreadPoolExecutor,
    ) -> tuple[list[np.ndarray], int, dict[int, Future], int]:
        nonlocal held_raw_tail, raw_frames_read
        ov_p = len(held_raw_tail)
        combined = held_raw_tail + new_frames
        c_start = start_frame_offset + raw_frames_read - ov_p
        raw_frames_read += len(new_frames)
        held_raw_tail = [f.copy() for f in combined[-ov_chunk:]] if ov_chunk > 0 else []
        futs = _submit_chunk_ocr(executor, combined)
        return combined, c_start, futs, ov_p

    buf: list[np.ndarray] = []
    pending_batch: list[np.ndarray] | None = None
    pending_start = 0
    pending_futures: dict[int, Future] = {}
    pending_ov = 0
    chunk_counter = 0

    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            while True:
                raw = dec_proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((info.height, info.width, 3)).copy()
                buf.append(frame)
                if len(buf) >= chunk_size:
                    cur_batch, cur_start, cur_futures, cur_ov = _prepare_batch(buf, executor)
                    buf = []
                    if pending_batch is not None:
                        processed_frames += _emit_chunk(pending_batch, pending_start, pending_futures, pending_ov, False)
                        chunk_counter += 1
                        if chunk_counter % 10 == 0:
                            gc.collect()
                        pct = int(processed_frames * 100 / total_expected)
                        if pct >= next_log_pct:
                            elapsed = time.time() - t_start
                            fps_eff = processed_frames / max(elapsed, 0.1)
                            eta = (total_expected - processed_frames) / max(fps_eff, 0.1)
                            print(
                                f"[vidclean:dual] {pct}% ({processed_frames}/{total_expected}f) "
                                f"elapsed={elapsed:.1f}s eff={fps_eff:.1f}fps ETA={eta/60:.1f}m"
                            )
                            next_log_pct += log_step
                    pending_batch, pending_start, pending_futures, pending_ov = (
                        cur_batch,
                        cur_start,
                        cur_futures,
                        cur_ov,
                    )

            if buf:
                cur_batch, cur_start, cur_futures, cur_ov = _prepare_batch(buf, executor)
                buf = []
                if pending_batch is not None:
                    processed_frames += _emit_chunk(pending_batch, pending_start, pending_futures, pending_ov, False)
                pending_batch, pending_start, pending_futures, pending_ov = (
                    cur_batch,
                    cur_start,
                    cur_futures,
                    cur_ov,
                )

            if pending_batch is not None:
                processed_frames += _emit_chunk(pending_batch, pending_start, pending_futures, pending_ov, True)
    finally:
        dec_proc.stdout.close()
        enc_proc.stdin.close()
        dec_rc = dec_proc.wait()
        enc_err = enc_proc.stderr.read() if enc_proc.stderr else b""
        enc_rc = enc_proc.wait()
        if enc_rc != 0 or dec_rc != 0:
            raise RuntimeError(
                f"tracked_dual failed (dec={dec_rc}, enc={enc_rc}): "
                f"{enc_err.decode('utf-8', 'ignore')[-600:]}"
            )

    elapsed = time.time() - t_start
    print(
        f"[vidclean:dual] Finished {processed_frames} frames in {elapsed:.1f}s "
        f"({processed_frames/max(elapsed,0.1):.1f} fps) | stages(s): "
        + " ".join(f"{k}={v:.1f}" for k, v in stage_t.items())
    )
    return dst
