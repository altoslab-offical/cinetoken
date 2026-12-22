"""M1b — centre-bumper cleaner v4: cross-occurrence colour-agreement thin masks + native-res whole-window ProPainter.

Why v3.x smeared faces/shirt ("transparent moving ghost" at 0:02-0:03):
  * masks were `_fill_holes + dilate(17)` bricks -> every real pixel between letters was hallucinated;
  * `_inpaint_window_outside_in` squeezed an ~800px ROI to 320px and upscaled back -> soft blotches;
  * chunks of <=18 frames had no clean frames inside -> each chunk hallucinated independently -> shimmer.
The Huangguo bumper is a pixel-identical animation in every occurrence (verified: orb path locked at
the same coordinates in all 3 occurrences of 10767), so an overlay pixel is one whose *colour class*
agrees across >=2 phase-aligned occurrences while the backgrounds differ. That gives thin, exact masks.
The whole window (+clean context on both sides) goes through ProPainter in ONE clip at near-native
resolution, so clean pre/post frames propagate real pixels through the whole animation.
"""

from __future__ import annotations

import cv2
import numpy as np

from vidclean.probe import VideoInfo
from vidclean.v4.io import read_frames


def _colour_classes(bgr: np.ndarray) -> np.ndarray:
    """uint8 bitfield: 1=orange/yellow, 2=green leaf, 4=white."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    out = np.zeros(h.shape, np.uint8)
    out |= (((h >= 5) & (h <= 36) & (s >= 120) & (v >= 140)).astype(np.uint8) * 1)
    out |= (((h >= 36) & (h <= 86) & (s >= 100) & (v >= 90)).astype(np.uint8) * 2)
    out |= (((s <= 55) & (v >= 200)).astype(np.uint8) * 4)
    return out


def _phase_align(occ: list[dict[int, np.ndarray]], ref_k: int = 0, search: int = 12) -> list[int]:
    """Per-occurrence frame shift maximising orange-class IoU with the reference occurrence."""
    shifts = [0] * len(occ)
    ref = occ[ref_k]
    keys = sorted(ref)
    probe = keys[len(keys) // 3 : 2 * len(keys) // 3 : 3]
    ref_m = {d: (_colour_classes(ref[d]) & 1) > 0 for d in probe}
    for k, o in enumerate(occ):
        if k == ref_k:
            continue
        best, best_s = -1.0, 0
        for s in range(-search, search + 1):
            inter = union = 0
            for d in probe:
                if d + s not in o:
                    continue
                m = (_colour_classes(o[d + s]) & 1) > 0
                inter += int((m & ref_m[d]).sum())
                union += int((m | ref_m[d]).sum())
            iou = inter / union if union else 0.0
            if iou > best:
                best, best_s = iou, s
        shifts[k] = best_s
    return shifts


def _agreement_masks(occ: list[dict[int, np.ndarray]], shifts: list[int], L: int, h: int, w: int, n_wins: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    need_white = n_wins if n_wins >= 3 else 2
    per_dt: list[np.ndarray] = []
    core_dt: list[np.ndarray] = []
    for d in range(L):
        cls = [_colour_classes(o[d + shifts[k]]) for k, o in enumerate(occ) if (d + shifts[k]) in o]
        imgs = [o[d + shifts[k]].astype(np.float32) for k, o in enumerate(occ) if (d + shifts[k]) in o]
        if len(cls) < 2:
            per_dt.append(np.zeros((h, w), np.uint8))
            core_dt.append(np.zeros((h, w), np.uint8))
            continue
        sd = np.stack(imgs, 0).std(0).mean(2)
        c_orange = sum(((c & 1) > 0).astype(np.uint8) for c in cls)
        c_green = sum(((c & 2) > 0).astype(np.uint8) for c in cls)
        c_white = sum(((c & 4) > 0).astype(np.uint8) for c in cls)
        colour_core = ((c_orange >= 2) | (c_green >= 2)) & (sd < 38.0)
        white_ok = (c_white >= need_white) & (sd < 26.0)
        per_dt.append((colour_core | white_ok).astype(np.uint8))
        core = cv2.morphologyEx(colour_core.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lbl, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
        keep = np.zeros((h, w), np.uint8)
        for j in range(1, n):
            if st[j, cv2.CC_STAT_AREA] >= 40:
                keep[lbl == j] = 1
        core_dt.append(keep)
    return per_dt, core_dt


def bumper_masks_v4(
    raw,
    info: VideoInfo,
    windows: list[tuple[int, int]],
    *,
    pad_pre: int = 16,
    pad_post: int = 16,
    dilate_px: int = 5,
) -> tuple[dict[int, np.ndarray], dict]:
    """Return full-frame uint8 masks keyed by absolute frame index (+ diagnostics)."""
    if len(windows) < 2:
        return {}, {"reason": "need >=2 occurrences for agreement masks"}
    L = max(b - a for a, b in windows) + pad_pre + pad_post + 1
    want: set[int] = set()
    for a, _ in windows:
        want.update(range(max(0, a - pad_pre - 14), a - pad_pre + L + 14))
    frames = read_frames(raw, info, want)
    occ = [{d: frames[a - pad_pre + d] for d in range(-14, L + 14) if (a - pad_pre + d) in frames} for a, _ in windows]
    shifts = _phase_align(occ)
    h, w = info.height, info.width
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2)
    per_dt, core_dt = _agreement_masks(occ, shifts, L, h, w, len(windows))
    # Spatial gate: compute an expanded horizontal band around the orange/green logo core per frame
    # (the white "短剧" text extends ~320px right of the mango icon, far beyond a 45px radius!).
    # Restrict pure pixel constancy (`const_ok`) to the core bbox expanded generously rightward & down,
    # keeping background walls/windows completely untouched.
    k_reg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (141, 141))
    zone_y1, zone_y2 = int(h * 0.18), int(h * 0.86)
    zone = np.zeros((h, w), np.uint8)
    zone[zone_y1:zone_y2, :] = 1
    per_dt = [p & zone for p in per_dt]
    core_dt = [c & zone for c in core_dt]
    main_dts = [d for d in range(L) if int(core_dt[d].sum()) >= 2500]
    out_rel: list[np.ndarray] = []
    for d in range(L):
        reg = np.zeros((h, w), np.uint8)
        for dd in range(-3, 4):
            if 0 <= d + dd < L:
                reg |= core_dt[d + dd]
        is_body = d in main_dts or any(abs(d - md) <= 1 for md in main_dts)
        if not is_body:
            out_rel.append(np.zeros((h, w), np.uint8))
            continue
        ys_c, xs_c = np.nonzero(reg)
        if len(ys_c) > 0:
            rx1 = max(0, int(xs_c.min()) - 40)
            rx2 = min(w, int(xs_c.max()) + 380)
            ry1 = max(zone_y1, int(ys_c.min()) - 15)
            ry2 = min(zone_y2, int(ys_c.max()) + 85)
            region = np.zeros((h, w), np.uint8)
            region[ry1:ry2, rx1:rx2] = 1
        else:
            region = cv2.dilate(reg, k_reg)
        m = per_dt[d] & region
        for dd in (-1, 1):
            if 0 <= d + dd < L:
                m = m | (per_dt[d + dd] & region)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lbl, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        clean = np.zeros((h, w), np.uint8)
        for j in range(1, n):
            if st[j, cv2.CC_STAT_AREA] >= 25:
                clean[lbl == j] = 1
        out_rel.append(cv2.dilate(clean * 255, k_dil))
    # Exit fade-out guard: bumper actually ends at d_end (e.g. f=118); ONLY keep frames where real core exists.
    if main_dts:
        d_end = main_dts[-1]
        for d in range(d_end + 1, min(L, d_end + 5)):
            if int(core_dt[d].sum()) < 200:
                out_rel[d] = np.zeros((h, w), np.uint8)
    masks: dict[int, np.ndarray] = {}
    max_f = int(round(info.duration * info.fps)) + 2
    for k, (a, _) in enumerate(windows):
        for d in range(L):
            t_abs = a - pad_pre + d + shifts[k]
            if 0 <= t_abs < max_f and np.any(out_rel[d]):
                masks[t_abs] = out_rel[d]
    act = [d for d in range(L) if np.any(out_rel[d])]
    return masks, {"L": L, "shifts": shifts, "active_dt": act[:3] + act[-3:]}
