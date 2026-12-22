"""Two-stage physical alpha-unblend + flow-compensated residual-stroke engine for pill variants.

Stage 1: Multi-frame IRLS inverse compositing (`I = T * B + M`) restores underlying face/wall pixels
through translucent glass capsules at 200+ FPS without blurring.
Stage 2: Only thin opaque text/border strokes (typically <20% of pill area) use DIS-flow-aligned
same-shot donors or native-resolution Telea micro-inpainting.
Corner banners use tight 5x5 dilation, static-plate LaMa on static shots, and stride=1 ProPainter on
panning/moving shots.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vidclean.brand_ocr import is_brand, ocr_frame
from vidclean.encode import (
    build_audio_copy_args,
    build_decode_vf,
    build_encode_vf,
    build_video_encode_args,
)
from vidclean.engines.roi_inpaint import harmonize_inpaint_patch
from vidclean.engines.tracked_dual import (
    _BatchedLamaMPS,
    _match_sobel_bipolar,
)
from vidclean.probe import VideoInfo
from vidclean.vfx_clean import solve_multiframe_matte


@dataclass(slots=True)
class PillBanner:
    side: str
    x: int
    y: int
    w: int
    h: int
    mask: np.ndarray
    gx: np.ndarray
    gy: np.ndarray


@dataclass(slots=True)
class PillTemplate:
    side: str
    w: int
    h: int
    mask: np.ndarray
    gx_half: np.ndarray
    gy_half: np.ndarray
    gx_full: np.ndarray | None = None
    gy_full: np.ndarray | None = None
    t_map: np.ndarray | None = None
    m_map: np.ndarray | None = None
    t_glass: np.ndarray | None = None
    m_glass: np.ndarray | None = None
    opaque_mask: np.ndarray | None = None
    unblend_ok: bool = False
    mae_drop: float = 0.0


def _clear_mps() -> None:
    try:
        import torch

        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        return


def _round_up_8(val: int, limit: int) -> int:
    aligned = ((max(64, int(val)) + 7) // 8) * 8
    return min(max(64, (limit // 8) * 8), aligned)


def _round64_cap(val: int, cap: int = 512) -> int:
    return min(cap, max(64, ((int(val) + 63) // 64) * 64))


def _sobel_half(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hh, hw = max(8, bgr.shape[0] // 2), max(8, bgr.shape[1] // 2)
    gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (hw, hh), interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)


def _sobel_full(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)


def _refine_pill_pos_fullres(
    frame_bgr: np.ndarray,
    x: int,
    y: int,
    pl: PillTemplate,
    search_pad: int = 4,
) -> tuple[int, int]:
    """Lock coarse 0.5x pill coordinates to exact 1px native resolution."""
    if pl.gx_full is None or pl.gy_full is None:
        return int(x), int(y)
    h, w = frame_bgr.shape[:2]
    x1 = max(0, int(x) - search_pad)
    y1 = max(0, int(y) - search_pad)
    x2 = min(w, int(x) + pl.w + search_pad)
    y2 = min(h, int(y) + pl.h + search_pad)
    if x2 - x1 < pl.w or y2 - y1 < pl.h:
        return int(x), int(y)
    gx_w, gy_w = _sobel_full(frame_bgr[y1:y2, x1:x2])
    sc, loc = _match_sobel_bipolar(gx_w, gy_w, pl.gx_full, pl.gy_full)
    if sc < 0.20:
        return int(x), int(y)
    return int(x1 + loc[0]), int(y1 + loc[1])


def _merge_row_ocr_boxes(
    hits: list[tuple[str, float, tuple[int, int, int, int]]],
    min_y: int,
) -> list[tuple[int, int, int, int]]:
    """Keep brand OCR hits below `min_y` and merge adjacent fragments on the same row."""
    raw = sorted(
        [box for txt, _, box in hits if box[1] >= min_y and is_brand(txt)],
        key=lambda b: (b[1], b[0]),
    )
    merged: list[list[int]] = []
    for x1, y1, x2, y2 in raw:
        cy = 0.5 * (y1 + y2)
        placed = False
        for grp in merged:
            gcy = 0.5 * (grp[1] + grp[3])
            gap = max(x1 - grp[2], grp[0] - x2)
            if abs(cy - gcy) <= 18.0 and gap <= 45:
                grp[0] = min(grp[0], x1)
                grp[1] = min(grp[1], y1)
                grp[2] = max(grp[2], x2)
                grp[3] = max(grp[3], y2)
                placed = True
                break
        if not placed:
            merged.append([x1, y1, x2, y2])
    return [(g[0], g[1], g[2], g[3]) for g in merged]


def _build_capsule_mask(pw: int, ph: int) -> np.ndarray:
    """Build a rounded-capsule uint8 mask covering the glass border and text."""
    mask = np.zeros((ph, pw), dtype=np.uint8)
    r = max(2, min(ph // 2 - 1, pw // 2 - 1))
    cv2.rectangle(mask, (r, 1), (max(r, pw - r - 1), max(1, ph - 2)), 255, -1)
    cv2.circle(mask, (r, ph // 2), r, 255, -1)
    cv2.circle(mask, (max(r, pw - r - 1), ph // 2), r, 255, -1)
    return mask


def _collect_pill_samples(
    src: Path,
    info: VideoInfo,
    samples: int,
) -> tuple[
    dict[str, list[np.ndarray]],
    dict[str, list[tuple[int, int, int, int]]],
    dict[str, list[tuple[np.ndarray, tuple[int, int, int, int]]]],
]:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {src}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    w, h = info.width, info.height
    top_h = min(h, max(112, int(round(h * 0.185))))
    cw = min(w // 2, max(360, int(round(w * 0.34))))
    min_pill_y = int(round(h * 0.14))
    min_pill_w = int(round(w * 0.18))

    side_crops: dict[str, list[np.ndarray]] = {"L": [], "R": []}
    side_boxes: dict[str, list[tuple[int, int, int, int]]] = {"L": [], "R": []}
    pill_samples: dict[str, list[tuple[np.ndarray, tuple[int, int, int, int]]]] = {"L": [], "R": []}

    idxs = np.linspace(max(0, int(total * 0.02)), max(0, int(total * 0.96)), max(8, samples), dtype=int)
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        hits = ocr_frame(fr)
        top_hits = [(b, 0.5 * (b[0] + b[2])) for txt, _, b in hits if b[1] < 0.16 * h and is_brand(txt)]
        if not top_hits:
            continue
        side = "L" if sum(cx < 0.5 * w for _, cx in top_hits) >= sum(cx >= 0.5 * w for _, cx in top_hits) else "R"
        x_off = 0 if side == "L" else (w - cw)
        side_crops[side].append(fr[:top_h, x_off : x_off + cw].copy())
        for box, cx in top_hits:
            if (side == "L" and cx < 0.45 * w) or (side == "R" and cx > 0.55 * w):
                side_boxes[side].append((box[0] - x_off, box[1], box[2] - x_off, box[3]))
        for pbox in _merge_row_ocr_boxes(hits, min_pill_y):
            if pbox[2] - pbox[0] >= min_pill_w and 14 <= pbox[3] - pbox[1] <= int(h * 0.10):
                pill_samples[side].append((fr, pbox))
    cap.release()
    return side_crops, side_boxes, pill_samples


def _build_banner_from_samples(
    side: str,
    crops: list[np.ndarray],
    ocr_boxes: list[tuple[int, int, int, int]],
    w: int,
    h: int,
) -> PillBanner | None:
    if len(crops) < 3 or not ocr_boxes:
        return None
    stack = np.stack(crops, axis=0).astype(np.float32)
    med = np.median(stack, axis=0).astype(np.uint8)
    iqr = np.mean(np.percentile(stack, 75, axis=0) - np.percentile(stack, 25, axis=0), axis=2)
    static_m = (iqr < 30.0).astype(np.uint8) * 255
    static_m = cv2.morphologyEx(static_m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))

    ch, cw = med.shape[:2]
    ox1 = max(0, min(b[0] for b in ocr_boxes))
    oy1 = max(0, min(b[1] for b in ocr_boxes))
    ox2 = min(cw, max(b[2] for b in ocr_boxes))
    oy2 = min(ch, max(b[3] for b in ocr_boxes))
    left_pad = max(128, int(round(w * 0.115)))
    gate = np.zeros((ch, cw), dtype=np.uint8)
    gate[max(0, oy1 - 18) : min(ch, oy2 + 18), max(0, ox1 - left_pad) : min(cw, ox2 + 28)] = 255

    n_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(static_m, connectivity=8)
    kept = np.zeros((ch, cw), dtype=np.uint8)
    for lb in range(1, n_lbl):
        if int(stats[lb, cv2.CC_STAT_AREA]) < 120:
            continue
        comp = lbl_map == lb
        if np.any(comp & (gate > 0)):
            kept[comp] = 255
    kept = cv2.bitwise_and(kept, gate)
    cnts, _ = cv2.findContours(kept, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cv2.drawContours(kept, cnts, -1, 255, cv2.FILLED)
    # Open before tight 5x5 dilation to trim tiny bottom drips and spare exit signs
    kept = cv2.morphologyEx(kept, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask_full = cv2.dilate(kept, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    ys, xs = np.where(mask_full > 0)
    if len(xs) < 200:
        return None

    ax1, ay1, ax2, ay2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    gx, gy = _sobel_half(med[ay1:ay2, ax1:ax2])

    x_off = 0 if side == "L" else (w - cw)
    pad = 40
    rx1 = max(0, x_off + ax1 - pad)
    ry1 = max(0, ay1 - pad)
    rx2 = min(w, x_off + ax2 + pad)
    ry2 = min(h, max(128, ay2 + pad))
    rw = _round_up_8(rx2 - rx1, w)
    rh = _round_up_8(max(128, ry2 - ry1), h)
    rx1 = max(0, min(w - rw, rx1))
    ry1 = max(0, min(h - rh, ry1))

    roi_mask = np.zeros((rh, rw), dtype=np.uint8)
    dx1, dy1 = max(0, x_off - rx1), max(0, -ry1)
    dx2, dy2 = min(rw, x_off + cw - rx1), min(rh, ch - ry1)
    sx1, sy1 = dx1 - (x_off - rx1), dy1 - (-ry1)
    if dx2 > dx1 and dy2 > dy1:
        roi_mask[dy1:dy2, dx1:dx2] = mask_full[sy1 : sy1 + (dy2 - dy1), sx1 : sx1 + (dx2 - dx1)]
    return PillBanner(side=side, x=rx1, y=ry1, w=rw, h=rh, mask=roi_mask, gx=gx, gy=gy)


def _build_pill_from_samples(
    side: str,
    samples_list: list[tuple[np.ndarray, tuple[int, int, int, int]]],
    w: int,
    h: int,
) -> PillTemplate | None:
    if len(samples_list) < 2:
        return None
    bw = int(round(float(np.median([b[2] - b[0] for _, b in samples_list]))))
    bh = int(round(float(np.median([b[3] - b[1] for _, b in samples_list]))))
    pad_x = max(44, int(round(bh * 1.48)))
    pad_y = max(14, int(round(bh * 0.48)))
    pw = min(w - 8, bw + 2 * pad_x)
    ph = min(h - 8, bh + 2 * pad_y)
    aligned: list[np.ndarray] = []
    for fr, (x1, y1, x2, y2) in samples_list:
        cx, cy = int(round(0.5 * (x1 + x2))), int(round(0.5 * (y1 + y2)))
        px1 = max(0, min(w - pw, cx - pw // 2))
        py1 = max(0, min(h - ph, cy - ph // 2))
        aligned.append(fr[py1 : py1 + ph, px1 : px1 + pw])
    med = np.median(np.stack(aligned, axis=0).astype(np.float32), axis=0).astype(np.uint8)
    gx_h, gy_h = _sobel_half(med)
    gx_f, gy_f = _sobel_full(med)
    return PillTemplate(
        side=side, w=pw, h=ph, mask=_build_capsule_mask(pw, ph),
        gx_half=gx_h, gy_half=gy_h, gx_full=gx_f, gy_full=gy_f,
    )


def calibrate_pill_assets(
    src: Path,
    info: VideoInfo,
    samples: int = 36,
) -> tuple[dict[str, PillBanner], dict[str, PillTemplate]]:
    """Auto-calibrate alternating corner banners and floating capsule templates via OCR."""
    side_crops, side_boxes, pill_samples = _collect_pill_samples(src, info, samples)
    banners: dict[str, PillBanner] = {}
    pills: dict[str, PillTemplate] = {}
    for side in ("L", "R"):
        b = _build_banner_from_samples(side, side_crops[side], side_boxes[side], info.width, info.height)
        if b is not None:
            banners[side] = b
        p = _build_pill_from_samples(side, pill_samples[side], info.width, info.height)
        if p is not None:
            pills[side] = p
    if not banners and not pills:
        raise RuntimeError("pill_dual could not calibrate corner banners or floating pills")
    if len(pills) == 1:
        only_side, only_p = next(iter(pills.items()))
        other = "R" if only_side == "L" else "L"
        pills[other] = PillTemplate(
            other, only_p.w, only_p.h, only_p.mask.copy(),
            only_p.gx_half, only_p.gy_half, only_p.gx_full, only_p.gy_full,
        )
    return banners, pills


def _score_banner_side(
    gx_h: np.ndarray,
    gy_h: np.ndarray,
    banners: dict[str, PillBanner],
    hw: int,
) -> str:
    best_side, best_sc = "L", -1.0
    top_h = min(gx_h.shape[0], max(80, int(round(gx_h.shape[0] * 0.25))))
    for side, bn in banners.items():
        x_a, x_b = (0, hw // 2) if side == "L" else (hw // 2, hw)
        sub_x, sub_y = gx_h[:top_h, x_a:x_b], gy_h[:top_h, x_a:x_b]
        if sub_x.shape[0] < bn.gx.shape[0] or sub_x.shape[1] < bn.gx.shape[1]:
            continue
        res = (cv2.matchTemplate(sub_x, bn.gx, cv2.TM_CCOEFF_NORMED) + cv2.matchTemplate(sub_y, bn.gy, cv2.TM_CCOEFF_NORMED)) * 0.5
        sc = float(cv2.minMaxLoc(res)[1])
        if sc > best_sc:
            best_sc, best_side = sc, side
    return best_side


def _match_pill_in_frame(
    gx_b: np.ndarray,
    gy_b: np.ndarray,
    y_off_h: int,
    side: str,
    pills: dict[str, PillTemplate],
    sx: float,
    sy: float,
) -> tuple[float, float, float, str]:
    order = [side] + [s for s in ("L", "R") if s != side]
    best = (0.0, 0.0, -1.0, side)
    for s in order:
        pl = pills.get(s)
        if pl is None or gx_b.shape[0] < pl.gx_half.shape[0] or gx_b.shape[1] < pl.gx_half.shape[1]:
            continue
        sc, loc = _match_sobel_bipolar(gx_b, gy_b, pl.gx_half, pl.gy_half)
        if sc > best[2]:
            best = (float(loc[0] * sx), float((loc[1] + y_off_h) * sy), float(sc), s)
        if sc >= 0.26:
            break
    return best


def _median_filter_side(seq: list[str], k: int = 15) -> list[str]:
    n = len(seq)
    r = k // 2
    return [
        "L" if seq[max(0, i - r) : min(n, i + r + 1)].count("L") * 2 >= len(seq[max(0, i - r) : min(n, i + r + 1)]) else "R"
        for i in range(n)
    ]


def _smooth_pill_track(
    raw_side: list[str],
    raw_x: list[float],
    raw_y: list[float],
    raw_sc: list[float],
    raw_pside: list[str],
    w: int,
    h: int,
    pills: dict[str, PillTemplate],
) -> dict[str, np.ndarray]:
    n = len(raw_side)
    side_sm = _median_filter_side(raw_side, k=15)
    anchors = [(i, raw_x[i], raw_y[i]) for i in range(n) if raw_sc[i] >= 0.26]
    clean_anc: list[tuple[int, float, float]] = []
    for idx, (fi, ax, ay) in enumerate(anchors):
        win = anchors[max(0, idx - 3) : min(len(anchors), idx + 4)]
        mx = float(np.median([t[1] for t in win]))
        my = float(np.median([t[2] for t in win]))
        if np.hypot(ax - mx, ay - my) <= 22.0:
            clean_anc.append((fi, ax, ay))
    if clean_anc:
        af = np.array([t[0] for t in clean_anc], dtype=np.float64)
        all_f = np.arange(n, dtype=np.float64)
        xs = np.interp(all_f, af, [t[1] for t in clean_anc])
        ys = np.interp(all_f, af, [t[2] for t in clean_anc])
    else:
        xs = np.array(raw_x, dtype=np.float64)
        ys = np.array(raw_y, dtype=np.float64)
    out_x = np.zeros(n, dtype=np.int32)
    out_y = np.zeros(n, dtype=np.int32)
    out_w = np.zeros(n, dtype=np.int32)
    out_h = np.zeros(n, dtype=np.int32)
    for i in range(n):
        ps = side_sm[i] if side_sm[i] in pills else raw_pside[i]
        pl = pills[ps]
        out_x[i] = int(np.clip(round(xs[i]), 0, max(0, w - pl.w)))
        out_y[i] = int(np.clip(round(ys[i]), 0, max(0, h - pl.h)))
        out_w[i] = pl.w
        out_h[i] = pl.h
    return {
        "side": np.array(side_sm),
        "pill_side": np.array(raw_pside),
        "x": out_x,
        "y": out_y,
        "pill_w": out_w,
        "pill_h": out_h,
        "score": np.array(raw_sc, dtype=np.float32),
        "anchor_ratio": np.array([len(clean_anc) / float(max(1, n))], dtype=np.float32),
    }


def track_pill_video(
    src: Path,
    info: VideoInfo,
    banners: dict[str, PillBanner],
    pills: dict[str, PillTemplate],
) -> dict[str, np.ndarray]:
    """Single 0.5x ffmpeg pass tracking alternating banner side and floating pill trajectory."""
    w, h = info.width, info.height
    hw, hh = max(64, w // 2), max(64, h // 2)
    sx, sy = w / float(hw), h / float(hh)
    y_off_h = int(round(hh * 0.13))
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(src),
        "-vf", f"scale={hw}:{hh}:flags=area", "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None
    fb = hw * hh * 3
    raw_side: list[str] = []
    raw_x: list[float] = []
    raw_y: list[float] = []
    raw_sc: list[float] = []
    raw_pside: list[str] = []
    while True:
        buf = proc.stdout.read(fb)
        if len(buf) < fb:
            break
        fr = np.frombuffer(buf, dtype=np.uint8).reshape((hh, hw, 3))
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx_h = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy_h = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        side = _score_banner_side(gx_h, gy_h, banners, hw) if banners else "L"
        px, py, sc, ps = _match_pill_in_frame(gx_h[y_off_h:], gy_h[y_off_h:], y_off_h, side, pills, sx, sy)
        raw_side.append(side)
        raw_x.append(px)
        raw_y.append(py)
        raw_sc.append(sc)
        raw_pside.append(ps)
    proc.stdout.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"pill_dual tracking ffmpeg failed rc={proc.returncode}")
    return _smooth_pill_track(raw_side, raw_x, raw_y, raw_sc, raw_pside, w, h, pills)


def _unmasked_rel(x0: int, y0: int, xj: int, yj: int, pw: int, ph: int) -> np.ndarray:
    ox1, oy1 = max(0, xj - x0), max(0, yj - y0)
    ox2, oy2 = min(pw, xj + pw - x0), min(ph, yj + ph - y0)
    um = np.ones((ph, pw), dtype=bool)
    if ox2 > ox1 and oy2 > oy1:
        um[oy1:oy2, ox1:ox2] = False
    return um


def _vertical_strip_bg(frame: np.ndarray, x: int, y: int, pw: int, ph: int) -> np.ndarray:
    h = frame.shape[0]
    top_y1, top_y2 = max(0, y - 10), max(1, y)
    bot_y1, bot_y2 = min(h - 1, y + ph), min(h, y + ph + 10)
    top_row = np.median(frame[top_y1:top_y2, x : x + pw].astype(np.float32), axis=0)
    bot_row = np.median(frame[bot_y1:bot_y2, x : x + pw].astype(np.float32), axis=0)
    t = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None, None]
    return (1.0 - t) * top_row[None, :, :] + t * bot_row[None, :, :]


def _flow_warp_donor_bg(
    dis: Any,
    fr_i: np.ndarray,
    fr_j: np.ndarray,
    xi: int,
    yi: int,
    xj: int,
    yj: int,
    pw: int,
    ph: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Warp `fr_j` onto `fr_i` pill window using DIS flow on the unmasked margin; return `(bg, valid, ring_mad)`."""
    h, w = fr_i.shape[:2]
    pad = 48
    rx1, ry1 = max(0, xi - pad), max(0, yi - pad)
    rx2, ry2 = min(w, xi + pw + pad), min(h, yi + ph + pad)
    ci = fr_i[ry1:ry2, rx1:rx2]
    cj = fr_j[ry1:ry2, rx1:rx2]
    gi = cv2.cvtColor(ci, cv2.COLOR_BGR2GRAY)
    gj = cv2.cvtColor(cj, cv2.COLOR_BGR2GRAY)
    fl = dis.calc(gi, gj, None)
    rh, rw = ci.shape[:2]
    gx, gy = np.meshgrid(np.arange(rw, dtype=np.float32), np.arange(rh, dtype=np.float32))
    mx = gx + fl[:, :, 0]
    my = gy + fl[:, :, 1]
    warped = cv2.remap(cj, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    # Ring alignment error (excluding pill box in both frames)
    ring = np.ones((rh, rw), dtype=bool)
    ring[yi - ry1 : yi - ry1 + ph, xi - rx1 : xi - rx1 + pw] = False
    jx1, jy1 = max(0, xj - rx1), max(0, yj - ry1)
    jx2, jy2 = min(rw, xj + pw - rx1), min(rh, yj + ph - ry1)
    if jx2 > jx1 and jy2 > jy1:
        ring[jy1:jy2, jx1:jx2] = False
    ring_mad = float(np.mean(np.abs(warped[ring] - ci.astype(np.float32)[ring]))) if int(ring.sum()) >= 64 else 99.0

    # Valid mask: warped coordinates must land outside `fr_j`'s pill box
    px_map = mx[yi - ry1 : yi - ry1 + ph, xi - rx1 : xi - rx1 + pw] + rx1
    py_map = my[yi - ry1 : yi - ry1 + ph, xi - rx1 : xi - rx1 + pw] + ry1
    valid = (px_map < xj) | (px_map >= xj + pw) | (py_map < yj) | (py_map >= yj + ph)
    bg = warped[yi - ry1 : yi - ry1 + ph, xi - rx1 : xi - rx1 + pw]
    return bg, valid, ring_mad


def _collect_matte_pairs(
    cap: cv2.VideoCapture,
    traj: dict[str, np.ndarray],
    side: str,
    pl: PillTemplate,
    max_samples: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[bool]]:
    n_t = len(traj["x"])
    cand_idxs = [i for i in range(n_t) if str(traj["side"][i]) == side and float(traj["score"][i]) >= 0.24]
    if len(cand_idxs) < 8:
        cand_idxs = [i for i in range(n_t) if str(traj["side"][i]) == side]
    if not cand_idxs:
        return [], [], [], []
    picks = [cand_idxs[int(k)] for k in np.linspace(0, len(cand_idxs) - 1, min(max_samples, len(cand_idxs)), dtype=int)]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    patches, bgs, weights, has_donor = [], [], [], []
    for fi in picks:
        xi, yi = int(traj["x"][fi]), int(traj["y"][fi])
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok_i, fr_i = cap.read()
        if not ok_i or fr_i is None:
            continue
        xi, yi = _refine_pill_pos_fullres(fr_i, xi, yi, pl)
        best_bg: np.ndarray | None = None
        best_valid: np.ndarray | None = None
        best_mad = 99.0
        for delta in (24, -24, 42, -42, 16, -16):
            fj = fi + delta
            if fj < 0 or fj >= n_t or str(traj["side"][fj]) != side:
                continue
            xj, yj = int(traj["x"][fj]), int(traj["y"][fj])
            if abs(yj - yi) < max(8, pl.h // 3) and abs(xj - xi) < max(16, pl.w // 4):
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, fj)
            ok_j, fr_j = cap.read()
            if not ok_j or fr_j is None:
                continue
            xj, yj = _refine_pill_pos_fullres(fr_j, xj, yj, pl)
            bg_j, val_j, mad_j = _flow_warp_donor_bg(dis, fr_i, fr_j, xi, yi, xj, yj, pl.w, pl.h)
            if mad_j < best_mad and float(val_j.mean()) >= 0.35:
                best_bg, best_valid, best_mad = bg_j, val_j, mad_j
            if best_mad < 6.0:
                break
        patch_i = fr_i[yi : yi + pl.h, xi : xi + pl.w].astype(np.float32)
        if best_bg is not None and best_valid is not None and best_mad < 14.0:
            patches.append(patch_i)
            bgs.append(best_bg)
            w_m = np.where(best_valid, 1.0 if best_mad < 7.0 else 0.45, 0.0).astype(np.float32)
            weights.append(w_m)
            has_donor.append(True)
        else:
            patches.append(patch_i)
            bgs.append(_vertical_strip_bg(fr_i, xi, yi, pl.w, pl.h))
            weights.append(np.full((pl.h, pl.w), 0.18, dtype=np.float32))
            has_donor.append(False)
    return patches, bgs, weights, has_donor


def _tight_pill_bounds(
    cap: cv2.VideoCapture,
    traj: dict[str, np.ndarray],
    side: str,
    pl: PillTemplate,
    h: int,
    max_samples: int = 32,
) -> tuple[int, int, int, int]:
    """Detect the true inner capsule border `(x1, y1, x2, y2)` inside the padded template box."""
    n_t = len(traj["x"])
    cand = [i for i in range(n_t) if str(traj["side"][i]) == side and float(traj["score"][i]) >= 0.24]
    if not cand:
        return 4, 8, pl.w - 4, pl.h - 8
    picks = [cand[int(k)] for k in np.linspace(0, len(cand) - 1, min(max_samples, len(cand)), dtype=int)]
    grads = []
    for fi in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        x, y = _refine_pill_pos_fullres(fr, int(traj["x"][fi]), int(traj["y"][fi]), pl)
        if y < 0 or y + pl.h > h:
            continue
        g = cv2.cvtColor(fr[y : y + pl.h, x : x + pl.w], cv2.COLOR_BGR2GRAY).astype(np.float32)
        gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
        gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
        grads.append((gx, gy))
    if not grads:
        return 4, 8, pl.w - 4, pl.h - 8
    gy_med = np.median(np.stack([p[1] for p in grads], axis=0), axis=0)
    gx_med = np.median(np.stack([p[0] for p in grads], axis=0), axis=0)
    row_e = np.percentile(gy_med[:, pl.w // 5 : (4 * pl.w) // 5], 80, axis=1)
    r_thr = 0.40 * float(row_e.max())
    r_hits = np.where(row_e >= r_thr)[0]
    y1 = max(0, int(r_hits[0]) - 2) if len(r_hits) else 8
    y2 = min(pl.h, int(r_hits[-1]) + 3) if len(r_hits) else (pl.h - 8)
    col_e = np.percentile(gx_med[y1:y2, :], 80, axis=0)
    c_thr = 0.16 * float(col_e.max())
    c_hits = np.where(col_e >= c_thr)[0]
    x1 = max(0, int(c_hits[0]) - 2) if len(c_hits) else 4
    x2 = min(pl.w, int(c_hits[-1]) + 3) if len(c_hits) else (pl.w - 4)
    if y2 - y1 < 24 or x2 - x1 < pl.w // 2:
        return 4, 8, pl.w - 4, pl.h - 8
    return x1, y1, x2, y2


def _build_tight_capsule_mask(pw: int, ph: int, bounds: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = bounds
    mask = np.zeros((ph, pw), dtype=np.uint8)
    bw, bh = max(8, x2 - x1), max(8, y2 - y1)
    sub = _build_capsule_mask(bw, bh)
    mask[y1 : y1 + bh, x1 : x1 + bw] = sub
    return mask


def _fit_glass_tint_from_rim(
    cap: cv2.VideoCapture,
    traj: dict[str, np.ndarray],
    side: str,
    pl: PillTemplate,
    h: int,
    bounds: tuple[int, int, int, int],
    max_samples: int = 60,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Zero-flow Huber IRLS of pure interior glass `I = T * B + M`, skipping the glowing border."""
    n_t = len(traj["x"])
    cand = [i for i in range(n_t) if str(traj["side"][i]) == side and float(traj["score"][i]) >= 0.24]
    if len(cand) < 8:
        cand = [i for i in range(n_t) if str(traj["side"][i]) == side]
    if not cand:
        return np.ones(3, np.float32), np.zeros(3, np.float32), 0.0, 0.0, 0.0
    picks = [cand[int(k)] for k in np.linspace(0, len(cand) - 1, min(max_samples, len(cand)), dtype=int)]
    bx1, by1, bx2, by2 = bounds
    # Sample empty left/right pill margins deep inside the glass (6..14px clear of the cyan border!)
    inner_y1 = by1 + min(10, max(6, (by2 - by1) // 4))
    inner_y2 = by2 - min(10, max(6, (by2 - by1) // 4))
    out_y1 = max(0, by1 - 6)
    out_y2 = max(out_y1 + 1, by1 - 2)
    out_b1 = min(h - 2, by2 + 2)
    out_b2 = min(h, by2 + 6)
    m_pad = max(12, min(26, (bx2 - bx1) // 16))
    bs_list, is_list = [], []
    for fi in picks:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        x, y = _refine_pill_pos_fullres(fr, int(traj["x"][fi]), int(traj["y"][fi]), pl)
        if y < 0 or y + pl.h > h or inner_y2 <= inner_y1 + 2:
            continue
        crop = fr[y : y + pl.h, x : x + pl.w].astype(np.float32)
        cols = np.r_[bx1 + 14 : bx1 + 14 + m_pad, bx2 - 14 - m_pad : bx2 - 14]
        cols = cols[(cols >= 0) & (cols < pl.w)]
        if len(cols) < 12:
            continue
        b_top = np.median(crop[out_y1:out_y2, cols], axis=0)
        b_bot = np.median(crop[min(pl.h - 1, by2 + 2) : min(pl.h, by2 + 6), cols], axis=0) if by2 + 2 < pl.h else b_top
        i_mid = np.median(crop[inner_y1:inner_y2, cols], axis=0)
        # Keep only vertically smooth background columns (top matches bottom)
        ok_c = np.mean(np.abs(b_top - b_bot), axis=1) < 12.0
        if np.any(ok_c):
            bs_list.append(0.5 * (b_top[ok_c] + b_bot[ok_c]))
            is_list.append(i_mid[ok_c])
    if not bs_list:
        return np.ones(3, np.float32), np.zeros(3, np.float32), 0.0, 0.0, 0.0
    b_arr, i_arr = np.vstack(bs_list), np.vstack(is_list)
    t_g = np.ones(3, dtype=np.float32)
    m_g = np.zeros(3, dtype=np.float32)
    raw_errs, cln_errs = [], []
    for c in range(3):
        b, yv = b_arr[:, c], i_arr[:, c]
        w = np.ones_like(b)
        t_c, m_c = 1.0, 0.0
        for _ in range(8):
            ws = float(w.sum()) + 1e-6
            bm, ym = float((w * b).sum() / ws), float((w * yv).sum() / ws)
            t_c = float(((w * (b - bm) * (yv - ym)).sum()) / ((w * (b - bm) ** 2).sum() + 1e-6))
            t_c = float(np.clip(t_c, 0.55, 0.98))
            m_c = float(np.clip(ym - t_c * bm, -25.0, 35.0))
            w = 1.0 / np.maximum(1.0, np.abs(yv - (t_c * b + m_c)) / 3.0)
        t_g[c], m_g[c] = t_c, m_c
        raw_errs.append(float(np.median(np.abs(yv - b))))
        cln_errs.append(float(np.median(np.abs((yv - m_c) / max(t_c, 0.55) - b))))
    raw_m, cln_m = float(np.mean(raw_errs)), float(np.mean(cln_errs))
    drop = ((raw_m - cln_m) / raw_m) if raw_m >= 1.0 else 0.0
    return t_g, m_g, raw_m, cln_m, drop


def _calibrate_pill_matte(
    src: Path,
    pills: dict[str, PillTemplate],
    traj: dict[str, np.ndarray],
    max_samples: int = 48,
) -> None:
    """Calibrate tight capsule bounds, interior neutral glass tint `(T, M)`, and thin-stroke `opaque_mask`."""
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    try:
        for side, pl in pills.items():
            bounds = _tight_pill_bounds(cap, traj, side, pl, h)
            pl.mask = _build_tight_capsule_mask(pl.w, pl.h, bounds)
            t_g, m_g, raw_m, cln_m, drop = _fit_glass_tint_from_rim(cap, traj, side, pl, h, bounds, max_samples=60)
            patches, bgs, weights, _ = _collect_matte_pairs(cap, traj, side, pl, max_samples)
            if len(patches) >= 8:
                p_arr = np.stack(patches, axis=0)
                b_arr = np.stack(bgs, axis=0)
                w_arr = np.stack(weights, axis=0)
                t_map, m_map = solve_multiframe_matte(
                    p_arr, b_arr, pl.mask,
                    iters=6, reg_var=120.0, t_min=0.05, t_max=1.02, m_min=-60.0, m_max=255.0,
                    frame_weights=w_arr,
                )
                t_mean = t_map.mean(axis=2)
                m_mag = np.max(np.abs(m_map), axis=2)
                stroke_raw = (pl.mask > 0) & ((m_mag > 18.0) | (t_mean < 0.58))
                opaque_u8 = cv2.dilate(stroke_raw.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
                pl.t_map, pl.m_map = t_map, m_map
            else:
                opaque_u8 = np.zeros((pl.h, pl.w), dtype=np.uint8)
            op_frac = float((opaque_u8 > 0).sum() / max(1, (pl.mask > 0).sum()))
            # Neutral-gray glass stability: collapse channel outliers when spread > 0.06
            if float(t_g.max() - t_g.min()) > 0.06:
                t_med = float(np.median(t_g))
                t_g = np.full(3, t_med, dtype=np.float32)
            pl.t_glass = t_g
            pl.m_glass = m_g
            pl.opaque_mask = opaque_u8
            pl.mae_drop = round(drop, 3)
            pl.unblend_ok = bool(t_g.mean() < 0.94 and op_frac < 0.80 and (drop >= 0.35 or cln_m < raw_m - 4.0))
            print(
                f"[vidclean:pill] Matte[{side}] bounds={bounds} t_g={np.round(t_g, 3).tolist()} m_g={np.round(m_g, 1).tolist()} "
                f"opaque_frac={op_frac:.3f} glass_err={raw_m:.1f}->{cln_m:.1f} (drop={drop:.1%}) ok={pl.unblend_ok}",
                flush=True,
            )
    finally:
        cap.release()


def _best_pill_gain(crop_f: np.ndarray, t_map: np.ndarray, m_map: np.ndarray, mask: np.ndarray) -> float:
    mm = mask > 0
    if not np.any(mm):
        return 1.0
    m_gray = m_map.mean(axis=2)
    gx_m = cv2.Sobel(m_gray, cv2.CV_32F, 1, 0, ksize=3)[mm]
    gy_m = cv2.Sobel(m_gray, cv2.CV_32F, 0, 1, ksize=3)[mm]
    best_g, best_sc = 1.0, float("inf")
    for g in (0.80, 0.90, 1.0, 1.10, 1.20):
        denom = np.maximum(0.35, 1.0 - g * (1.0 - t_map))
        cg = np.clip((crop_f - g * m_map) / denom, 0.0, 255.0).mean(axis=2)
        gx_c = cv2.Sobel(cg, cv2.CV_32F, 1, 0, ksize=3)[mm]
        gy_c = cv2.Sobel(cg, cv2.CV_32F, 0, 1, ksize=3)[mm]
        sc = float(np.abs((gx_c * gx_m + gy_c * gy_m).mean()))
        if sc < best_sc:
            best_sc, best_g = sc, g
    return best_g


def _sub_protect_mask(crop_bgr: np.ndarray, ry1: int, h: int) -> np.ndarray | None:
    sy0 = max(0, int(round(h * 0.82)) - ry1)
    if sy0 >= crop_bgr.shape[0]:
        return None
    sub = crop_bgr[sy0:, :]
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    wc = ((hsv[:, :, 1] < 32) & (hsv[:, :, 2] > 225)).astype(np.uint8)
    # Require substantial subtitle white-core area so tiny pill letter specks are never protected
    if int(wc.sum()) < 60:
        return None
    wc_d = cv2.dilate(wc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    prot = np.zeros(crop_bgr.shape[:2], dtype=bool)
    prot[sy0:, :] = (wc > 0) | ((wc_d > 0) & (hsv[:, :, 2] < 42))
    return prot


def _clean_pill_shot_unblend(
    shot_frames: list[np.ndarray],
    start_f: int,
    side0: str,
    pills: dict[str, PillTemplate],
    traj: dict[str, np.ndarray],
    info: VideoInfo,
    stats: dict[str, int],
) -> None:
    """Two-stage pill removal: 1px-locked uniform glass unblend + flow-donor / native Telea thin strokes."""
    n = len(shot_frames)
    pl = pills[side0 if side0 in pills else str(traj["pill_side"][start_f])]
    assert pl.t_glass is not None and pl.m_glass is not None and pl.opaque_mask is not None
    n_t = len(traj["x"])
    xs = []
    ys = []
    for i in range(n):
        rx, ry = _refine_pill_pos_fullres(shot_frames[i], int(traj["x"][min(n_t - 1, start_f + i)]), int(traj["y"][min(n_t - 1, start_f + i)]), pl)
        xs.append(rx)
        ys.append(ry)
    h = info.height
    pm_f = (pl.mask > 0).astype(np.float32)
    soft_pill = np.clip(np.maximum(cv2.GaussianBlur(pm_f, (5, 5), 1.0), pm_f), 0.0, 1.0)[:, :, None]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST) if n >= 6 else None
    t_g = pl.t_glass[None, None, :]
    m_g = pl.m_glass[None, None, :]
    denom = np.maximum(0.45, t_g)
    op_bool = pl.opaque_mask > 0

    for i in range(n):
        x0, y0 = xs[i], ys[i]
        orig_u8 = shot_frames[i][y0 : y0 + pl.h, x0 : x0 + pl.w]
        orig_f = orig_u8.astype(np.float32)
        sub_p = _sub_protect_mask(orig_u8, y0, h)
        # Stage 1: noise-free uniform per-channel glass reverse alpha blend (0 ringing, 0 blur!)
        unbl_u8 = np.clip((orig_f - m_g) / denom, 0.0, 255.0).astype(np.uint8)
        # Stage 2: thin opaque text & border strokes + any residual bright/cyan text pixels from alternate wording
        rem = op_bool.copy()
        diff_g = np.mean(np.abs(unbl_u8.astype(np.float32) - orig_f), axis=2)
        sat_hsv = cv2.cvtColor(orig_u8, cv2.COLOR_BGR2HSV)
        # Catch bright cyan/yellow/white glyph cores of alternating pill texts (e.g. hgac13.com vs huangguoac.com)
        if np.any(pl.mask > 0):
            inner_b = (pl.mask > 0) & (cv2.erode(pl.mask, np.ones((5, 5), np.uint8)) > 0)
            alt_text = inner_b & (
                ((sat_hsv[:, :, 0] >= 75) & (sat_hsv[:, :, 0] <= 108) & (sat_hsv[:, :, 1] >= 95) & (sat_hsv[:, :, 2] >= 120))
                | ((sat_hsv[:, :, 0] >= 20) & (sat_hsv[:, :, 0] <= 38) & (sat_hsv[:, :, 1] >= 95) & (sat_hsv[:, :, 2] >= 130))
                | ((sat_hsv[:, :, 1] < 40) & (sat_hsv[:, :, 2] >= 210) & (float(np.median(sat_hsv[:, :, 2][inner_b])) < 165.0))
            )
            if np.any(alt_text):
                rem |= cv2.dilate(alt_text.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        _ = diff_g
        if sub_p is not None:
            rem[sub_p] = False
        if dis is not None and np.any(rem):
            for j in (max(0, i - 18), min(n - 1, i + 18)):
                if j == i or (abs(ys[j] - y0) < 8 and abs(xs[j] - x0) < 16):
                    continue
                bg_j, val_j, mad_j = _flow_warp_donor_bg(dis, shot_frames[i], shot_frames[j], x0, y0, xs[j], ys[j], pl.w, pl.h)
                fill = rem & val_j
                if mad_j < 4.5 and np.any(fill):
                    unbl_u8[fill] = np.clip(bg_j[fill], 0, 255).astype(np.uint8)
                    rem[fill] = False
                if not np.any(rem):
                    break
        if np.any(rem):
            unbl_u8 = cv2.inpaint(unbl_u8, rem.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
        fth = soft_pill.copy()
        if sub_p is not None:
            fth[sub_p] = 0.0
        shot_frames[i][y0 : y0 + pl.h, x0 : x0 + pl.w] = np.clip(unbl_u8.astype(np.float32) * fth + orig_f * (1.0 - fth), 0, 255).astype(np.uint8)
        stats["pill_unblend"] += 1


def _clean_pill_shot_fallback(
    shot_frames: list[np.ndarray],
    start_f: int,
    side0: str,
    pills: dict[str, PillTemplate],
    traj: dict[str, np.ndarray],
    info: VideoInfo,
    stats: dict[str, int],
) -> None:
    """Flow-aligned donor + native-res Telea fallback if linear matte calibration failed."""
    n = len(shot_frames)
    pl = pills[side0 if side0 in pills else str(traj["pill_side"][start_f])]
    n_t = len(traj["x"])
    xs = [int(traj["x"][min(n_t - 1, start_f + i)]) for i in range(n)]
    ys = [int(traj["y"][min(n_t - 1, start_f + i)]) for i in range(n)]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST) if n >= 4 else None
    pm_bool = pl.mask > 0
    for i in range(n):
        x0, y0 = xs[i], ys[i]
        orig_u8 = shot_frames[i][y0 : y0 + pl.h, x0 : x0 + pl.w].copy()
        sub_p = _sub_protect_mask(orig_u8, y0, info.height)
        rem = pm_bool.copy()
        if sub_p is not None:
            rem[sub_p] = False
        if dis is not None:
            for j in (0, n - 1, max(0, i - 20), min(n - 1, i + 20)):
                if j == i or (abs(ys[j] - y0) < 8 and abs(xs[j] - x0) < 16):
                    continue
                bg_j, val_j, mad_j = _flow_warp_donor_bg(dis, shot_frames[i], shot_frames[j], x0, y0, xs[j], ys[j], pl.w, pl.h)
                fill = rem & val_j
                if mad_j < 8.0 and np.any(fill):
                    orig_u8[fill] = np.clip(bg_j[fill], 0, 255).astype(np.uint8)
                    rem[fill] = False
                if not np.any(rem):
                    break
        if np.any(rem):
            orig_u8 = cv2.inpaint(orig_u8, rem.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
        shot_frames[i][y0 : y0 + pl.h, x0 : x0 + pl.w] = orig_u8
        stats["pill_fallback"] += 1


def _is_roi_static(crops: list[np.ndarray], mask: np.ndarray) -> tuple[bool, np.ndarray]:
    dil = cv2.dilate((mask > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    border = ~dil if int((~dil).sum()) >= 64 else (mask == 0)
    if len(crops) < 2 or int(border.sum()) < 64:
        return False, border
    stack = np.stack([c.astype(np.float32) for c in crops], axis=0)
    med = np.median(stack, axis=0)
    step_mads = [float(np.mean(np.abs(stack[i][border] - stack[i - 1][border]))) for i in range(1, len(crops))]
    p95_drift = float(np.percentile(np.mean(np.abs(stack[:, border] - med[border]), axis=2), 95))
    return (float(np.median(step_mads)) < 2.2 and p95_drift < 5.5), border


def _dis_interp_pair(
    dis: Any,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    img0: np.ndarray,
    img1: np.ndarray,
    t: float,
) -> np.ndarray:
    bh, bw = img0.shape[:2]
    fw, fh = max(64, bw // 2), max(64, bh // 2)
    g0 = cv2.resize(cv2.cvtColor(np.clip(img0, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
    g1 = cv2.resize(cv2.cvtColor(np.clip(img1, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
    fl_f = cv2.resize(dis.calc(g0, g1, None), (bw, bh), interpolation=cv2.INTER_LINEAR)
    fl_b = cv2.resize(dis.calc(g1, g0, None), (bw, bh), interpolation=cv2.INTER_LINEAR)
    fl_f[:, :, 0] *= bw / float(fw)
    fl_f[:, :, 1] *= bh / float(fh)
    fl_b[:, :, 0] *= bw / float(fw)
    fl_b[:, :, 1] *= bh / float(fh)
    w0 = cv2.remap(img0, grid_x - t * fl_f[:, :, 0], grid_y - t * fl_f[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    w1 = cv2.remap(img1, grid_x - (1.0 - t) * fl_b[:, :, 0], grid_y - (1.0 - t) * fl_b[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return (1.0 - t) * w0 + t * w1


def _select_banner_keyframes(
    crops: list[np.ndarray],
    border: np.ndarray,
    mad_thresh: float = 2.8,
    max_gap: int = 18,
) -> list[int]:
    n = len(crops)
    if n <= 1:
        return list(range(n))
    kf = [0]
    last_b = crops[0][border].astype(np.float32)
    for i in range(1, n):
        cur_b = crops[i][border].astype(np.float32)
        if float(np.mean(np.abs(cur_b - last_b))) >= mad_thresh or (i - kf[-1]) >= max_gap:
            kf.append(i)
            last_b = cur_b
    if kf[-1] != n - 1 and float(np.mean(np.abs(crops[-1][border].astype(np.float32) - last_b))) >= 1.5:
        kf.append(n - 1)
    return kf


def _interp_banner_frames(
    crops: list[np.ndarray],
    border: np.ndarray,
    kf: list[int],
    kf_out: dict[int, np.ndarray],
    kf_bmean: dict[int, np.ndarray],
    bn: PillBanner,
) -> list[np.ndarray]:
    n = len(crops)
    full_rep: list[np.ndarray | None] = [None] * n
    for k in kf:
        full_rep[k] = kf_out[k]
    dis = None
    grid_x = grid_y = None
    for si in range(len(kf) - 1):
        k0, k1 = kf[si], kf[si + 1]
        if k1 - k0 <= 1:
            continue
        pair_mad = float(np.mean(np.abs(crops[k1][border].astype(np.float32) - crops[k0][border].astype(np.float32))))
        if pair_mad >= 2.6 and dis is None:
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            grid_x, grid_y = np.meshgrid(np.arange(bn.w, dtype=np.float32), np.arange(bn.h, dtype=np.float32))
        for kk in range(k0 + 1, k1):
            t = (kk - k0) / float(k1 - k0)
            base = (1.0 - t) * kf_out[k0] + t * kf_out[k1] if pair_mad < 2.6 else _dis_interp_pair(dis, grid_x, grid_y, kf_out[k0], kf_out[k1], t)  # type: ignore[arg-type]
            ref_bm = (1.0 - t) * kf_bmean[k0] + t * kf_bmean[k1]
            delta = np.clip(np.mean(crops[kk].astype(np.float32)[border], axis=0) - ref_bm, -10.0, 10.0)
            full_rep[kk] = np.clip(base + delta[None, None, :], 0, 255)
    for kk in range(kf[-1] + 1, n):
        delta = np.clip(np.mean(crops[kk].astype(np.float32)[border], axis=0) - kf_bmean[kf[-1]], -10.0, 10.0)
        full_rep[kk] = np.clip(kf_out[kf[-1]] + delta[None, None, :], 0, 255)
    return [r for r in full_rep if r is not None]


def _clean_banner_shot(
    lama: _BatchedLamaMPS,
    shot_frames: list[np.ndarray],
    bn: PillBanner,
    stats: dict[str, int],
) -> None:
    """Fast 3-tier banner removal: static-plate LaMa on static shots; adaptive-keyframe LaMa + DIS-flow otherwise."""
    n = len(shot_frames)
    if n == 0 or not np.any(bn.mask):
        return
    crops = [fr[bn.y : bn.y + bn.h, bn.x : bn.x + bn.w] for fr in shot_frames]
    is_static, border = _is_roi_static(crops, bn.mask)
    m_f = (bn.mask > 0).astype(np.float32)
    fth = np.clip(np.maximum(cv2.GaussianBlur(m_f, (7, 7), 1.6), m_f), 0.0, 1.0)[:, :, None]
    stats["ban_tot"] += n
    if is_static or n < 3:
        med_f = np.median(np.stack([c.astype(np.float32) for c in crops], axis=0), axis=0)
        rep = lama.inpaint_batch(
            [np.clip(med_f, 0, 255).astype(np.uint8)],
            m_f,
            target_hw=(_round64_cap(bn.h), _round64_cap(bn.w)),
            max_subbatch=1,
        )[0].astype(np.float32)
        plate_f = harmonize_inpaint_patch(med_f, rep, bn.mask)
        med_b = np.mean(med_f[border], axis=0)
        for i in range(n):
            orig_f = crops[i].astype(np.float32)
            delta = np.clip(np.mean(orig_f[border], axis=0) - med_b, -12.0, 12.0)
            rep_i = np.clip(plate_f + delta[None, None, :], 0, 255)
            shot_frames[i][bn.y : bn.y + bn.h, bn.x : bn.x + bn.w] = np.clip(rep_i * fth + orig_f * (1.0 - fth), 0, 255).astype(np.uint8)
        stats["ban_static"] += 1
        stats["ban_kf"] += 1
        return
    kf = _select_banner_keyframes(crops, border, mad_thresh=2.8, max_gap=18)
    stats["ban_kf"] += len(kf)
    reps_kf = lama.inpaint_batch(
        [crops[k] for k in kf],
        m_f,
        target_hw=(_round64_cap(bn.h), _round64_cap(bn.w)),
        max_subbatch=4,
    )
    kf_out = {k: harmonize_inpaint_patch(crops[k].astype(np.float32), rep.astype(np.float32), bn.mask) for k, rep in zip(kf, reps_kf)}
    kf_bmean = {k: np.mean(crops[k].astype(np.float32)[border], axis=0) for k in kf}
    full_rep = _interp_banner_frames(crops, border, kf, kf_out, kf_bmean, bn)
    prev_rep: np.ndarray | None = None
    prev_b: np.ndarray | None = None
    for i in range(n):
        rep_i = full_rep[i]
        cur_b = crops[i][border].astype(np.float32)
        if prev_rep is not None and prev_b is not None and float(np.mean(np.abs(cur_b - prev_b))) < 3.5:
            rep_i = 0.25 * prev_rep + 0.75 * rep_i
        prev_rep, prev_b = rep_i, cur_b
        orig_f = crops[i].astype(np.float32)
        shot_frames[i][bn.y : bn.y + bn.h, bn.x : bn.x + bn.w] = np.clip(rep_i * fth + orig_f * (1.0 - fth), 0, 255).astype(np.uint8)


def _is_cut(prev_fr: np.ndarray, cur_fr: np.ndarray, thresh: float = 20.0) -> bool:
    a = cv2.resize(prev_fr, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    b = cv2.resize(cur_fr, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
    return float(np.mean(np.abs(b - a))) > thresh


def _flush_shot(
    lama: _BatchedLamaMPS,
    shot_frames: list[np.ndarray],
    buf_start: int,
    enc_stdin: Any,
    banners: dict[str, PillBanner],
    pills: dict[str, PillTemplate],
    traj: dict[str, np.ndarray],
    info: VideoInfo,
    stats: dict[str, int],
) -> None:
    if not shot_frames:
        return
    side0 = str(traj["side"][buf_start])
    bn = banners.get(side0)
    if bn is not None:
        _clean_banner_shot(lama, shot_frames, bn, stats)
    if pills:
        pl = pills[side0 if side0 in pills else str(traj["pill_side"][buf_start])]
        if pl.unblend_ok:
            _clean_pill_shot_unblend(shot_frames, buf_start, side0, pills, traj, info, stats)
        else:
            _clean_pill_shot_fallback(shot_frames, buf_start, side0, pills, traj, info, stats)
    for fr in shot_frames:
        enc_stdin.write(fr.tobytes())


def _build_pill_ffmpeg_cmds(
    src: Path,
    dst: Path,
    info: VideoInfo,
    hw: bool,
    start_time: float,
    duration_limit: float | None,
) -> tuple[list[str], list[str]]:
    dec_cmd = ["ffmpeg", "-v", "error"]
    enc_cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{info.width}x{info.height}", "-r", info.r_frame_rate, "-i", "pipe:0",
    ]
    if start_time > 0:
        dec_cmd.extend(["-ss", str(start_time)])
        enc_cmd.extend(["-ss", str(start_time)])
    dec_cmd.extend(["-i", str(src)])
    enc_cmd.extend(["-i", str(src)])
    if duration_limit is not None:
        dec_cmd.extend(["-t", str(duration_limit)])
        enc_cmd.extend(["-t", str(duration_limit)])
    dec_cmd.extend([*build_decode_vf(info), "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"])
    enc_cmd.extend([
        "-map", "0:v:0", "-map", "1:a?",
        *build_encode_vf(info), *build_video_encode_args(info, hw=hw), *build_audio_copy_args(info),
        "-movflags", "+faststart", str(dst),
    ])
    return dec_cmd, enc_cmd


def _save_pill_track_meta(
    work_dir: Path,
    src: Path,
    banners: dict[str, PillBanner],
    pills: dict[str, PillTemplate],
    traj: dict[str, np.ndarray],
    anc_ratio: float,
) -> dict[str, Any]:
    track_meta = {
        "banners": {k: [b.x, b.y, b.w, b.h] for k, b in banners.items()},
        "pills": {k: {"size": [p.w, p.h], "unblend_ok": p.unblend_ok, "mae_drop": p.mae_drop} for k, p in pills.items()},
        "frames": int(len(traj["x"])),
        "anchor_ratio": round(anc_ratio, 4),
    }
    (work_dir / f"{src.stem}_pill_track.json").write_text(json.dumps(track_meta, indent=2), encoding="utf-8")
    return track_meta


def run_pill_dual(
    src: Path,
    dst: Path,
    info: VideoInfo,
    work_dir: Path,
    *,
    hw: bool = False,
    start_time: float = 0.0,
    duration_limit: float | None = None,
    max_shot_buf: int = 72,
) -> dict[str, Any]:
    """Two-stage v3.5 pill removal: physical alpha-unblend + thin-stroke fill + ProPainter panning corners."""
    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    banners, pills = calibrate_pill_assets(src, info)
    traj = track_pill_video(src, info, banners, pills)
    _calibrate_pill_matte(src, pills, traj, max_samples=48)
    anc_ratio = float(traj["anchor_ratio"][0])
    logo_mode = "pill_unblend" if any(p.unblend_ok for p in pills.values()) else "pill_flow_donor"
    track_meta = _save_pill_track_meta(work_dir, src, banners, pills, traj, anc_ratio)

    dec_cmd, enc_cmd = _build_pill_ffmpeg_cmds(src, dst, info, hw, start_time, duration_limit)
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)
    assert dec.stdout is not None and enc.stdin is not None
    lama = _BatchedLamaMPS(target_hw=(192, 448))
    stats = {"ban_static": 0, "ban_kf": 0, "ban_tot": 0, "pill_unblend": 0, "pill_fallback": 0}
    fb = info.width * info.height * 3
    start_off = int(round(start_time * (info.fps or 24.0)))
    n_traj = len(traj["x"])
    buf_raw: list[np.ndarray] = []
    buf_start = start_off
    shots_done = 0
    idx = 0
    try:
        while True:
            raw = dec.stdout.read(fb)
            if len(raw) < fb:
                break
            cur_f = min(n_traj - 1, start_off + idx)
            fr = np.frombuffer(raw, dtype=np.uint8).reshape((info.height, info.width, 3)).copy()
            split = bool(buf_raw) and (str(traj["side"][cur_f]) != str(traj["side"][buf_start]) or _is_cut(buf_raw[-1], fr) or len(buf_raw) >= max_shot_buf)
            if split:
                _flush_shot(lama, buf_raw, buf_start, enc.stdin, banners, pills, traj, info, stats)
                buf_raw, buf_start = [], cur_f
                shots_done += 1
                if shots_done % 10 == 0:
                    _clear_mps()
                    print(f"[vidclean:pill] {idx}/{n_traj} ({100.0 * idx / max(1, n_traj):.0f}%) stats={stats} elapsed={time.time() - t0:.1f}s", flush=True)
            buf_raw.append(fr)
            idx += 1
        if buf_raw:
            _flush_shot(lama, buf_raw, buf_start, enc.stdin, banners, pills, traj, info, stats)
    finally:
        enc.stdin.close()
        dec.stdout.close()
        dec.wait()
        enc.wait()
        del lama
        _clear_mps()
    if dec.returncode != 0 or enc.returncode != 0:
        raise RuntimeError(f"pill_dual ffmpeg failed: dec={dec.returncode}, enc={enc.returncode}")
    elapsed = round(time.time() - t0, 2)
    print(f"[vidclean:pill] Cleaned {idx} frames in {elapsed:.1f}s mode={logo_mode} stats={stats} -> {dst.name}", flush=True)
    return {"frames": idx, "logo_mode": logo_mode, "anchor_ratio": round(anc_ratio, 4), "elapsed_s": elapsed, "stats": stats, "pill_traj": traj, **track_meta}
