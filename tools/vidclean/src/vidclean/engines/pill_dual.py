"""Compact floating-pill & alternating corner-banner engine for 黄果漫剧 variants (stride=1 ProPainter)."""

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
from vidclean.engines.tracked_dual import _BatchedLamaMPS, _match_sobel_bipolar
from vidclean.probe import VideoInfo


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


def _sobel_half(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hh, hw = max(8, bgr.shape[0] // 2), max(8, bgr.shape[1] // 2)
    gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (hw, hh), interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)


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
    """Build a crisp filled rounded-capsule uint8 mask covering the glass border and text."""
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
    static_m = (iqr < 34.0).astype(np.uint8) * 255
    static_m = cv2.morphologyEx(static_m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))

    ch, cw = med.shape[:2]
    ox1 = max(0, min(b[0] for b in ocr_boxes))
    oy1 = max(0, min(b[1] for b in ocr_boxes))
    ox2 = min(cw, max(b[2] for b in ocr_boxes))
    oy2 = min(ch, max(b[3] for b in ocr_boxes))
    # Expand left generously to capture the circular mango icon left of "黄果漫剧"
    left_pad = max(128, int(round(w * 0.115)))
    gate = np.zeros((ch, cw), dtype=np.uint8)
    gate[max(0, oy1 - 24) : min(ch, oy2 + 24), max(0, ox1 - left_pad) : min(cw, ox2 + 40)] = 255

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
    mask_full = cv2.dilate(kept, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    ys, xs = np.where(mask_full > 0)
    if len(xs) < 200:
        return None

    ax1, ay1, ax2, ay2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    gx, gy = _sobel_half(med[ay1:ay2, ax1:ax2])

    x_off = 0 if side == "L" else (w - cw)
    pad = 48
    rx1 = max(0, x_off + ax1 - pad)
    ry1 = max(0, ay1 - pad)
    rx2 = min(w, x_off + ax2 + pad)
    ry2 = min(h, max(144, ay2 + pad))
    rw = _round_up_8(rx2 - rx1, w)
    rh = _round_up_8(max(144, ry2 - ry1), h)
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
    # Pad symmetrically to encompass the outer translucent capsule arcs & top/bottom glow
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
    return PillTemplate(side=side, w=pw, h=ph, mask=_build_capsule_mask(pw, ph), gx_half=gx_h, gy_half=gy_h)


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
        pills[other] = PillTemplate(other, only_p.w, only_p.h, only_p.mask.copy(), only_p.gx_half, only_p.gy_half)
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
    out: list[str] = []
    for i in range(n):
        win = seq[max(0, i - r) : min(n, i + r + 1)]
        out.append("L" if win.count("L") * 2 >= len(win) else "R")
    return out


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
    for i in range(n):
        ps = side_sm[i] if side_sm[i] in pills else raw_pside[i]
        pl = pills[ps]
        out_x[i] = int(np.clip(round(xs[i]), 0, max(0, w - pl.w)))
        out_y[i] = int(np.clip(round(ys[i]), 0, max(0, h - pl.h)))
    return {
        "side": np.array(side_sm),
        "pill_side": np.array(raw_pside),
        "x": out_x,
        "y": out_y,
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


def _round64_cap(val: int, cap: int = 512) -> int:
    return min(cap, max(64, ((int(val) + 63) // 64) * 64))


def _is_roi_static(
    crops: list[np.ndarray],
    masks: list[np.ndarray],
) -> tuple[bool, np.ndarray]:
    """Return `(is_static, border_bool_mask)` using strict unmasked-border frame-diff & drift gates."""
    rh, rw = crops[0].shape[:2]
    union_m = np.zeros((rh, rw), dtype=np.uint8)
    for m in masks:
        union_m |= (m > 0).astype(np.uint8)
    union_dil = cv2.dilate(union_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    border = ~union_dil
    if len(crops) < 2 or int(border.sum()) < 128:
        return False, border
    stack = np.stack([c.astype(np.float32) for c in crops], axis=0)
    med = np.median(stack, axis=0)
    step_mads = [float(np.mean(np.abs(stack[i][border] - stack[i - 1][border]))) for i in range(1, len(crops))]
    p95_drift = float(np.percentile(np.mean(np.abs(stack[:, border] - med[border]), axis=2), 95))
    return (max(step_mads) < 1.8 and p95_drift < 4.5), border


def _apply_static_plate(
    crops: list[np.ndarray],
    masks: list[np.ndarray],
    plate_f: np.ndarray,
    med_f: np.ndarray,
    border: np.ndarray,
) -> list[np.ndarray]:
    med_b = np.mean(med_f[border], axis=0)
    out: list[np.ndarray] = []
    for orig_c, m_u8 in zip(crops, masks):
        if not np.any(m_u8):
            out.append(orig_c.copy())
            continue
        orig_f = orig_c.astype(np.float32)
        delta = np.clip(np.mean(orig_f[border], axis=0) - med_b, -12.0, 12.0)
        rep = np.clip(plate_f + delta[None, None, :], 0, 255)
        m_f = (m_u8 > 0).astype(np.float32)
        fth = np.clip(np.maximum(cv2.GaussianBlur(m_f, (9, 9), 2.2), m_f), 0.0, 1.0)[:, :, None]
        out.append(np.clip(rep * fth + orig_f * (1.0 - fth), 0, 255).astype(np.uint8))
    return out


def _inpaint_static_banner_lama(
    lama: _BatchedLamaMPS,
    crops: list[np.ndarray],
    mask: np.ndarray,
    border: np.ndarray,
) -> list[np.ndarray]:
    """Tier 2: single full-res LaMa clean plate for static corner banners (0.000 flicker)."""
    med_f = np.median(np.stack([c.astype(np.float32) for c in crops], axis=0), axis=0)
    med_u8 = np.clip(med_f, 0, 255).astype(np.uint8)
    rh, rw = med_u8.shape[:2]
    rep = lama.inpaint_batch(
        [med_u8],
        (mask > 0).astype(np.float32),
        target_hw=(_round64_cap(rh), _round64_cap(rw)),
        max_subbatch=1,
    )[0].astype(np.float32)
    plate_f = harmonize_inpaint_patch(med_f, rep, mask)
    return _apply_static_plate(crops, [mask] * len(crops), plate_f, med_f, border)


def _inpaint_static_pill_hybrid(
    lama: _BatchedLamaMPS | None,
    crops: list[np.ndarray],
    masks: list[np.ndarray],
    border: np.ndarray,
) -> list[np.ndarray]:
    """Tier 1+2: exact unmasked temporal donors + single LaMa fill only for uncovered core."""
    stack = np.stack([c.astype(np.float32) for c in crops], axis=0)
    med_f = np.median(stack, axis=0)
    plate_f = med_f.copy()
    unmasked = np.stack([m == 0 for m in masks], axis=0)
    union_m = np.any(~unmasked, axis=0)
    cnt = unmasked.sum(axis=0)
    ys_ok, xs_ok = np.where(union_m & (cnt >= 2))
    if len(ys_ok) > 0:
        vals = stack[:, ys_ok, xs_ok, :]
        inv = ~unmasked[:, ys_ok, xs_ok]
        vals[inv] = np.nan
        plate_f[ys_ok, xs_ok] = np.nanmedian(vals, axis=0)
    rem = (union_m & (cnt < 2)).astype(np.uint8) * 255
    if np.any(rem) and lama is not None:
        rh, rw = plate_f.shape[:2]
        rem_d = cv2.dilate(rem, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        rep = lama.inpaint_batch(
            [np.clip(plate_f, 0, 255).astype(np.uint8)],
            (rem_d > 0).astype(np.float32),
            target_hw=(_round64_cap(rh), _round64_cap(rw)),
            max_subbatch=1,
        )[0].astype(np.float32)
        rep_h = harmonize_inpaint_patch(plate_f, rep, rem_d)
        sel = rem > 0
        plate_f[sel] = rep_h[sel]
    return _apply_static_plate(crops, masks, plate_f, med_f, border)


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
    mad_thresh: float = 1.6,
    max_gap: int = 24,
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
    if kf[-1] != n - 1:
        if float(np.mean(np.abs(crops[-1][border].astype(np.float32) - last_b))) >= 1.2:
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
        if pair_mad >= 2.4 and dis is None:
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            grid_x, grid_y = np.meshgrid(np.arange(bn.w, dtype=np.float32), np.arange(bn.h, dtype=np.float32))
        for kk in range(k0 + 1, k1):
            t = (kk - k0) / float(k1 - k0)
            base = (1.0 - t) * kf_out[k0] + t * kf_out[k1] if pair_mad < 2.4 else _dis_interp_pair(dis, grid_x, grid_y, kf_out[k0], kf_out[k1], t)  # type: ignore[arg-type]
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
    """Adaptive-keyframe full-res LaMa banner cleaning with temporal stabilization (0 flicker)."""
    n = len(shot_frames)
    if n == 0 or not np.any(bn.mask):
        return
    crops = [fr[bn.y : bn.y + bn.h, bn.x : bn.x + bn.w] for fr in shot_frames]
    dil = cv2.dilate((bn.mask > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    border = ~dil if int((~dil).sum()) >= 64 else (bn.mask == 0)
    kf = _select_banner_keyframes(crops, border)
    stats["ban_kf"] += len(kf)
    stats["ban_tot"] += n
    reps_kf = lama.inpaint_batch(
        [crops[k] for k in kf],
        (bn.mask > 0).astype(np.float32),
        target_hw=(_round64_cap(bn.h), _round64_cap(bn.w)),
        max_subbatch=4,
    )
    kf_out = {k: harmonize_inpaint_patch(crops[k].astype(np.float32), rep.astype(np.float32), bn.mask) for k, rep in zip(kf, reps_kf)}
    kf_bmean = {k: np.mean(crops[k].astype(np.float32)[border], axis=0) for k in kf}
    full_rep = _interp_banner_frames(crops, border, kf, kf_out, kf_bmean, bn)

    m_f = (bn.mask > 0).astype(np.float32)
    fth = np.clip(np.maximum(cv2.GaussianBlur(m_f, (9, 9), 2.2), m_f), 0.0, 1.0)[:, :, None]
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


def _unmasked_rel(x0: int, y0: int, xj: int, yj: int, pw: int, ph: int) -> np.ndarray:
    ox1, oy1 = max(0, xj - x0), max(0, yj - y0)
    ox2, oy2 = min(pw, xj + pw - x0), min(ph, yj + ph - y0)
    um = np.ones((ph, pw), dtype=bool)
    if ox2 > ox1 and oy2 > oy1:
        um[oy1:oy2, ox1:ox2] = False
    return um


def _donor_fill_pill_frame(
    shot_frames: list[np.ndarray],
    i: int,
    xs: list[int],
    ys: list[int],
    pl: PillTemplate,
    w: int,
    h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill pill pixels at frame `i` from verified unmasked same-shot donors; return `(patch, rem_mask)`."""
    n, (x0, y0), (pw, ph) = len(shot_frames), (xs[i], ys[i]), (pl.w, pl.h)
    pm = pl.mask > 0
    patch = shot_frames[i][y0 : y0 + ph, x0 : x0 + pw].astype(np.float32)
    filled = np.zeros((ph, pw), dtype=bool)
    if n < 3:
        return patch, (pm & ~filled).astype(np.uint8) * 255

    pre_js = sorted({j for j in (0, max(0, i - 24), max(0, i - 44)) if j < i})
    post_js = sorted({j for j in (n - 1, min(n - 1, i + 24), min(n - 1, i + 44)) if j > i}, reverse=True)
    for ja in pre_js:
        ua = _unmasked_rel(x0, y0, xs[ja], ys[ja], pw, ph)
        pa = shot_frames[ja][y0 : y0 + ph, x0 : x0 + pw].astype(np.float32)
        for jb in post_js:
            both = pm & (~filled) & ua & _unmasked_rel(x0, y0, xs[jb], ys[jb], pw, ph)
            if not np.any(both):
                continue
            pb = shot_frames[jb][y0 : y0 + ph, x0 : x0 + pw].astype(np.float32)
            agree = both & (np.mean(np.abs(pa - pb), axis=2) < 9.0)
            if np.any(agree):
                patch[agree] = 0.5 * (pa[agree] + pb[agree])
                filled |= agree

    if not np.any(pm & ~filled):
        return patch, np.zeros((ph, pw), dtype=np.uint8)
    bx1, by1, bx2, by2 = max(0, x0 - 12), max(0, y0 - 12), min(w, x0 + pw + 12), min(h, y0 + ph + 12)
    ring_i = shot_frames[i][by1:by2, bx1:bx2].astype(np.float32)
    rm = np.ones(ring_i.shape[:2], dtype=bool)
    rm[y0 - by1 : y0 - by1 + ph, x0 - bx1 : x0 - bx1 + pw] = False
    if int(rm.sum()) < 64:
        return patch, (pm & ~filled).astype(np.uint8) * 255
    for j in sorted(set(pre_js + post_js), key=lambda k: -abs(k - i)):
        rem_now = pm & (~filled) & _unmasked_rel(x0, y0, xs[j], ys[j], pw, ph)
        if not np.any(rem_now):
            continue
        rdiff = np.mean(np.abs(ring_i[rm] - shot_frames[j][by1:by2, bx1:bx2].astype(np.float32)[rm]), axis=1)
        if float(np.mean(rdiff)) < 3.0 and float(np.percentile(rdiff, 90)) < 9.0:
            patch[rem_now] = shot_frames[j][y0 : y0 + ph, x0 : x0 + pw].astype(np.float32)[rem_now]
            filled |= rem_now
    return patch, (pm & ~filled).astype(np.uint8) * 255


def _apply_pill_lama_batch(
    lama: _BatchedLamaMPS,
    shot_frames: list[np.ndarray],
    lama_idxs: list[int],
    lama_crops: list[np.ndarray],
    lama_masks: list[np.ndarray],
    lama_boxes: list[tuple[int, int, int, int]],
) -> None:
    reps = lama.inpaint_batch(lama_crops, lama_masks, target_hw=(128, 384), max_subbatch=4)
    prev_i, prev_box, prev_clean = -99, (0, 0, 0, 0), None
    for i, crop, m_f, rep, (rx1, ry1, rx2, ry2) in zip(lama_idxs, lama_crops, lama_masks, reps, lama_boxes):
        m_u8 = (m_f > 0.5).astype(np.uint8) * 255
        rep_h = harmonize_inpaint_patch(crop.astype(np.float32), rep.astype(np.float32), m_u8)
        fth = np.clip(np.maximum(cv2.GaussianBlur(m_f, (9, 9), 2.2), m_f), 0.0, 1.0)[:, :, None]
        comp = np.clip(rep_h * fth + crop.astype(np.float32) * (1.0 - fth), 0, 255)
        if prev_clean is not None and i == prev_i + 1:
            ox1, oy1, ox2, oy2 = max(rx1, prev_box[0]), max(ry1, prev_box[1]), min(rx2, prev_box[2]), min(ry2, prev_box[3])
            if ox2 > ox1 and oy2 > oy1:
                ov_m = (m_f[oy1 - ry1 : oy2 - ry1, ox1 - rx1 : ox2 - rx1] > 0.5)[:, :, None]
                p_sl = prev_clean[oy1 - prev_box[1] : oy2 - prev_box[1], ox1 - prev_box[0] : ox2 - prev_box[0]]
                c_sl = comp[oy1 - ry1 : oy2 - ry1, ox1 - rx1 : ox2 - rx1]
                comp[oy1 - ry1 : oy2 - ry1, ox1 - rx1 : ox2 - rx1] = np.where(ov_m, 0.25 * p_sl + 0.75 * c_sl, c_sl)
        shot_frames[i][ry1:ry2, rx1:rx2] = comp.astype(np.uint8)
        prev_i, prev_box, prev_clean = i, (rx1, ry1, rx2, ry2), comp


def _clean_pill_shot(
    lama: _BatchedLamaMPS,
    shot_frames: list[np.ndarray],
    start_f: int,
    side0: str,
    pills: dict[str, PillTemplate],
    traj: dict[str, np.ndarray],
    info: VideoInfo,
    stats: dict[str, int],
) -> None:
    """Tier-1 exact shot-donor fill + Tier-2 batched LaMa only on uncovered dynamic pixels."""
    n = len(shot_frames)
    if n == 0 or not pills:
        return
    pl = pills[side0 if side0 in pills else str(traj["pill_side"][start_f])]
    n_t = len(traj["x"])
    xs = [int(traj["x"][min(n_t - 1, start_f + i)]) for i in range(n)]
    ys = [int(traj["y"][min(n_t - 1, start_f + i)]) for i in range(n)]
    w, h = info.width, info.height
    pm_f = (pl.mask > 0).astype(np.float32)
    fth_pill = np.clip(np.maximum(cv2.GaussianBlur(pm_f, (9, 9), 2.2), pm_f), 0.0, 1.0)[:, :, None]

    donors = [_donor_fill_pill_frame(shot_frames, i, xs, ys, pl, w, h) for i in range(n)]
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    lama_idxs: list[int] = []
    lama_crops: list[np.ndarray] = []
    lama_masks: list[np.ndarray] = []
    lama_boxes: list[tuple[int, int, int, int]] = []
    def _sub_protect_mask(crop_bgr: np.ndarray, ry1: int) -> np.ndarray | None:
        sy0 = max(0, int(round(h * 0.82)) - ry1)
        if sy0 >= crop_bgr.shape[0]:
            return None
        sub = crop_bgr[sy0:, :]
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        wc = ((hsv[:, :, 1] < 32) & (hsv[:, :, 2] > 225)).astype(np.uint8)
        if not np.any(wc):
            return None
        wc_d = cv2.dilate(wc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        prot = np.zeros(crop_bgr.shape[:2], dtype=bool)
        prot[sy0:, :] = (wc > 0) | ((wc_d > 0) & (hsv[:, :, 2] < 42))
        return prot

    for i, (patch_i, rem_i) in enumerate(donors):
        x0, y0 = xs[i], ys[i]
        orig_u8 = shot_frames[i][y0 : y0 + pl.h, x0 : x0 + pl.w]
        orig_p = orig_u8.astype(np.float32)
        sub_p = _sub_protect_mask(orig_u8, y0)
        filled_f = ((pl.mask > 0) & (rem_i == 0)).astype(np.float32)
        if sub_p is not None:
            filled_f[sub_p] = 0.0
            rem_i = rem_i.copy()
            rem_i[sub_p] = 0
        if np.any(filled_f > 0):
            ff = np.clip(np.maximum(cv2.GaussianBlur(filled_f, (7, 7), 1.8), filled_f), 0.0, 1.0)[:, :, None]
            if sub_p is not None:
                ff[sub_p] = 0.0
            shot_frames[i][y0 : y0 + pl.h, x0 : x0 + pl.w] = np.clip(patch_i * ff + orig_p * (1.0 - ff), 0, 255).astype(np.uint8)
        rcnt = int(cv2.countNonZero(rem_i))
        if rcnt == 0:
            stats["pill_exact"] += 1
            continue
        if rcnt <= 24:
            stats["pill_exact"] += 1
            in_p = cv2.inpaint(shot_frames[i][y0 : y0 + pl.h, x0 : x0 + pl.w], cv2.dilate(rem_i, k5), 3, cv2.INPAINT_TELEA)
            fth_use = fth_pill.copy()
            if sub_p is not None:
                fth_use[sub_p] = 0.0
            shot_frames[i][y0 : y0 + pl.h, x0 : x0 + pl.w] = np.clip(in_p.astype(np.float32) * fth_use + orig_p * (1.0 - fth_use), 0, 255).astype(np.uint8)
            continue
        rx1, ry1, rx2, ry2 = max(0, x0 - 36), max(0, y0 - 42), min(w, x0 + pl.w + 36), min(h, y0 + pl.h + 42)
        rm_full = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
        rm_d = cv2.dilate(rem_i, k5)
        if sub_p is not None:
            rm_d[sub_p] = 0
        rm_full[y0 - ry1 : y0 - ry1 + pl.h, x0 - rx1 : x0 - rx1 + pl.w] = rm_d
        lama_idxs.append(i)
        lama_crops.append(shot_frames[i][ry1:ry2, rx1:rx2].copy())
        lama_masks.append((rm_full > 0).astype(np.float32))
        lama_boxes.append((rx1, ry1, rx2, ry2))
    if lama_idxs:
        stats["pill_lama"] += len(lama_idxs)
        _apply_pill_lama_batch(lama, shot_frames, lama_idxs, lama_crops, lama_masks, lama_boxes)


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
        _clean_pill_shot(lama, shot_frames, buf_start, side0, pills, traj, info, stats)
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


def _save_pill_track_meta(work_dir: Path, src: Path, banners: dict[str, PillBanner], pills: dict[str, PillTemplate], traj: dict[str, np.ndarray], anc_ratio: float) -> dict[str, Any]:
    track_meta = {
        "banners": {k: [b.x, b.y, b.w, b.h] for k, b in banners.items()},
        "pills": {k: [p.w, p.h] for k, p in pills.items()},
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
    """End-to-end shot-donor + adaptive-keyframe LaMa removal of banners & floating capsule pills."""
    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    banners, pills = calibrate_pill_assets(src, info)
    traj = track_pill_video(src, info, banners, pills)
    anc_ratio = float(traj["anchor_ratio"][0])
    print(f"[vidclean:pill] Calibrated banners={list(banners)} pills={ {k: (v.w, v.h) for k, v in pills.items()} } anchor_ratio={anc_ratio:.3f}", flush=True)
    track_meta = _save_pill_track_meta(work_dir, src, banners, pills, traj, anc_ratio)

    dec_cmd, enc_cmd = _build_pill_ffmpeg_cmds(src, dst, info, hw, start_time, duration_limit)
    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)
    assert dec.stdout is not None and enc.stdin is not None
    lama = _BatchedLamaMPS(target_hw=(192, 448))
    stats = {"ban_kf": 0, "ban_tot": 0, "pill_exact": 0, "pill_lama": 0}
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
    print(f"[vidclean:pill] Cleaned {idx} frames in {elapsed:.1f}s stats={stats} -> {dst.name}", flush=True)
    return {"frames": idx, "anchor_ratio": round(anc_ratio, 4), "elapsed_s": elapsed, "stats": stats, **track_meta}
