"""Apple Silicon MPS SAM 2.1 Tiny frame-by-frame mask tracker with foreground hand/face guards."""

from __future__ import annotations

import gc
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vidclean.prop_clean import _get_face_hair_mask, _get_true_hand_skin_mask
from vidclean.vlm_detect import BrandCategory, BrandDetection

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

SAM2_TINY_CFG = "configs/sam2.1/sam2.1_hiera_t.yaml"
SAM2_TINY_CKPT = Path.home() / ".cache" / "vidclean" / "sam2.1_hiera_tiny.pt"
SAM2_TINY_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt"

_VIDEO_PRED = None
_IMAGE_PRED = None


def sam2_available() -> bool:
    try:
        import sam2  # noqa: F401
        return True
    except Exception:
        return False


def ensure_sam2_checkpoint(ckpt_path: Path = SAM2_TINY_CKPT) -> Path:
    if ckpt_path.exists() and ckpt_path.stat().st_size > 100_000_000:
        return ckpt_path
    import urllib.request

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".pt.part")
    print(f"[vidclean:sam2] Downloading SAM 2.1 Tiny checkpoint -> {ckpt_path} ...")
    urllib.request.urlretrieve(SAM2_TINY_URL, str(tmp))
    tmp.replace(ckpt_path)
    return ckpt_path


def _get_video_predictor():
    global _VIDEO_PRED
    if _VIDEO_PRED is not None:
        return _VIDEO_PRED
    import torch
    from sam2.build_sam import build_sam2_video_predictor

    ckpt = ensure_sam2_checkpoint()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    _VIDEO_PRED = build_sam2_video_predictor(SAM2_TINY_CFG, str(ckpt), device=dev)
    return _VIDEO_PRED


def release_sam2_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


@dataclass(slots=True)
class TrackedMask:
    obj_id: int
    category: BrandCategory
    has_fg: bool
    masks: dict[int, np.ndarray]  # frame_idx -> uint8 (H, W) 0/255 mask (post-margin, fg subtracted)
    raw_boxes: dict[int, tuple[int, int, int, int]]


def _sample_points_in_mask(mask_u8: np.ndarray, max_pts: int = 4) -> np.ndarray:
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        return np.empty((0, 2), dtype=np.float32)
    step = max(1, len(xs) // max_pts)
    idxs = list(range(0, len(xs), step))[:max_pts]
    return np.stack([xs[idxs], ys[idxs]], axis=1).astype(np.float32)


def _strict_non_pink_hand_mask(frame_bgr: np.ndarray, person_mask: np.ndarray) -> np.ndarray:
    """Protect true warm-tan hands/fingers while excluding pink door surfaces and yellow/green brand cores."""
    base = _get_true_hand_skin_mask(frame_bgr, person_mask)
    if not np.any(base):
        return base
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
    hh, ss = hsv[:, :, 0], hsv[:, :, 1]
    cr = ycrcb[:, :, 1]
    warm_tan = (hh >= 6) & (hh <= 21) & (ss >= 35) & (ss <= 135) & (cr >= 133) & (cr <= 170)
    pink_door = (hh >= 152) | (hh <= 5)
    logo_core = (hh >= 18) & (hh <= 88) & (ss >= 115)
    keep = (base > 0) & warm_tan & (~pink_door) & (~logo_core)
    return np.where(keep, 255, 0).astype(np.uint8)


def _brand_yg_union(frame_bgr: np.ndarray, box: tuple[int, int, int, int], category: BrandCategory) -> np.ndarray:
    """Return bright yellow/green brand core mask inside `box` (with wider horizontal sweep for shirts)."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(8, x2 - x1), max(8, y2 - y1)
    pad_x = max(8, int(round(0.12 * bw)))
    pad_y = max(8, int(round(0.12 * bh)))
    if category == "shirt":
        sx1 = max(0, x1 - min(140, int(round(1.3 * bh))))
        sx2 = min(w, x2 + min(140, int(round(1.0 * bh))))
    else:
        sx1, sx2 = max(0, x1 - pad_x), min(w, x2 + pad_x)
    sy1, sy2 = max(0, y1 - pad_y), min(h, y2 + pad_y)
    sub = frame_bgr[sy1:sy2, sx1:sx2]
    out = np.zeros((h, w), dtype=np.uint8)
    if sub.size == 0:
        return out
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    yellow = (hh >= 14) & (hh <= 42) & (ss >= 80) & (vv >= 75)
    green = (hh >= 35) & (hh <= 88) & (ss >= 65) & (vv >= 55)
    yg = np.where(yellow | green, 255, 0).astype(np.uint8)
    yg = cv2.morphologyEx(yg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    out[sy1:sy2, sx1:sx2] = yg
    return out


def _pick_best_sam_mask(masks_p: np.ndarray, scores_p: np.ndarray, box_area: int) -> tuple[np.ndarray, float]:
    """Pick highest-scoring mask from `multimask_output=True` within `[0.06, 0.92] * box_area`."""
    lo, hi = 0.06 * box_area, 0.92 * box_area
    best_i, best_sc = -1, -1.0
    for i in range(len(masks_p)):
        area = int(np.count_nonzero(masks_p[i] > 0.0))
        sc = float(scores_p[i])
        if lo <= area <= hi and sc > best_sc:
            best_i, best_sc = i, sc
    if best_i < 0:
        best_i = int(np.argmax(scores_p))
        best_sc = float(scores_p[best_i])
    return (masks_p[best_i] > 0.0).astype(np.uint8) * 255, best_sc


def _build_shirt_anomaly_mask(frame_bgr: np.ndarray, mask_u8: np.ndarray, extra_dilate: int = 0) -> np.ndarray:
    """Grow a shirt badge mask over adjacent gray/metallic tails WITHOUT flooding dark straps/skin/subtitles."""
    h, w = frame_bgr.shape[:2]
    core = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    ys, xs = np.where(core > 0)
    if len(xs) == 0:
        return np.zeros((h, w), dtype=np.uint8)
    y1, y2, x1, x2 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    bh = max(12, y2 - y1)
    core_area = int(cv2.countNonZero(core))
    ext_x1 = max(0, x1 - min(40, int(round(0.35 * bh))))
    ext_x2 = min(w, x2 + min(240, int(round(1.85 * bh))))
    pad_y = min(14, max(4, int(round(0.15 * bh))))
    ry1, ry2 = max(0, y1 - pad_y), min(h, y2 + pad_y)

    roi_bgr = frame_bgr[ry1:ry2, ext_x1:ext_x2]
    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bright_fabric = roi_gray[(roi_hsv[:, :, 1] <= 32) & (roi_gray >= 115.0)]
    if bright_fabric.size < 64:
        k = 15 + extra_dilate
        return cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k | 1, k | 1)))

    ref_lum = float(np.percentile(bright_fabric, 85))
    on_light_shirt = roi_gray >= (ref_lum - 85.0)
    anomaly = ((roi_hsv[:, :, 1] > 32) | (np.abs(roi_gray - ref_lum) > 14.0)) & on_light_shirt

    # Exclude bottom-zone crisp white subtitles with black outlines
    if ry2 > int(0.76 * h):
        sub_y0 = max(0, int(0.76 * h) - ry1)
        near_black = cv2.dilate((roi_gray < 35.0).astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 0
        is_sub = (roi_gray > 225.0) & near_black
        sub_mask = np.zeros_like(anomaly)
        sub_mask[sub_y0:, :] = is_sub[sub_y0:, :]
        anomaly &= ~sub_mask

    sub_core = core[ry1:ry2, ext_x1:ext_x2] > 0
    cand = np.where(sub_core | anomaly, 255, 0).astype(np.uint8)
    near_core = cv2.dilate(sub_core.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49))) > 0

    max_comp_area = max(2200, int(round(2.2 * core_area)))
    max_comp_w = max(220, int(round(3.2 * bh)))
    n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(cand)
    keep = np.where(sub_core, 255, 0).astype(np.uint8)
    for lid in range(1, n_lbl):
        comp_area = int(stats[lid, cv2.CC_STAT_AREA])
        comp_w = int(stats[lid, cv2.CC_STAT_WIDTH])
        if comp_area > max_comp_area or comp_w > max_comp_w:
            continue
        comp = lbls == lid
        if np.any(comp & near_core):
            keep[comp] = 255

    keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    out = np.zeros((h, w), dtype=np.uint8)
    out[ry1:ry2, ext_x1:ext_x2] = keep
    k = 13 + extra_dilate
    return cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k | 1, k | 1)))


def _apply_category_margin(
    frame_bgr: np.ndarray,
    mask_u8: np.ndarray,
    category: BrandCategory,
    *,
    hand_mask: np.ndarray | None = None,
    face_mask: np.ndarray | None = None,
    extra_dilate: int = 0,
) -> np.ndarray:
    """Apply category-specific safety dilation/halo/tail capture and strictly subtract foreground protection."""
    h, w = frame_bgr.shape[:2]
    m = (mask_u8 > 127).astype(np.uint8) * 255
    if not np.any(m):
        return np.zeros((h, w), dtype=np.uint8)

    if category == "wall":
        # Union adjacent warm yellow halo (45px) AND blurred dark brand text (24px) near wall logo
        near = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (91, 91))) > 0
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        warm = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 34) & (hsv[:, :, 1] > 88) & (hsv[:, :, 2] > 65)
        near_dark = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49))) > 0
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg_vals = gray[near_dark & (m == 0)]
        bg_p75 = float(np.percentile(bg_vals, 75)) if bg_vals.size >= 32 else 140.0
        dark_txt = near_dark & (gray < (bg_p75 - 20.0))
        m = np.where((m > 0) | (near & warm) | dark_txt, 255, 0).astype(np.uint8)
        k = 25 + extra_dilate
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k | 1, k | 1)))
    elif category == "shirt":
        m = _build_shirt_anomaly_mask(frame_bgr, m, extra_dilate=extra_dilate)
    elif category == "door":
        # Close + convex hull inside pink door panel to guarantee 0 bottom URL slivers
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = np.zeros_like(m)
        for c in cnts:
            if cv2.contourArea(c) >= 24:
                cv2.drawContours(hull, [cv2.convexHull(c)], -1, 255, cv2.FILLED)
        k = 13 + extra_dilate
        m = cv2.dilate(hull, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k | 1, k | 1)))
    else:
        k = 15 + extra_dilate
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k | 1, k | 1)))

    # Strict foreground protection (hands on doors; faces/hair on walls & shirts)
    if category == "door" and hand_mask is not None and np.any(hand_mask):
        m[cv2.dilate(hand_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0] = 0
    elif category in ("wall", "shirt") and face_mask is not None and np.any(face_mask):
        m[face_mask > 0] = 0
    return m


def _get_image_predictor():
    """Lazy-load fp32 SAM 2.1 Tiny image predictor on MPS (~0.35s/keyframe vs 4-7s/frame video predictor)."""
    global _IMAGE_PRED
    if _IMAGE_PRED is not None:
        return _IMAGE_PRED
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    ckpt = ensure_sam2_checkpoint()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model = build_sam2(SAM2_TINY_CFG, str(ckpt), device=dev)
    _IMAGE_PRED = SAM2ImagePredictor(model)
    return _IMAGE_PRED


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / float(max(1, ua))


def _dedupe_object_tracks(
    anchors: list[tuple[int, list[BrandDetection]]],
    w: int,
    h: int,
) -> tuple[dict[int, tuple[BrandCategory, bool]], dict[int, list[tuple[int, BrandDetection]]]]:
    """Group anchor detections across frames into persistent object IDs (IoU or close centroid)."""
    obj_meta: dict[int, tuple[BrandCategory, bool]] = {}
    by_oid: dict[int, list[tuple[int, BrandDetection]]] = {}
    max_cdist = 0.25 * max(w, h)
    next_id = 1
    for fi, dets in sorted(anchors, key=lambda x: x[0]):
        for det in dets:
            cx, cy = 0.5 * (det.box_px[0] + det.box_px[2]), 0.5 * (det.box_px[1] + det.box_px[3])
            best_id, best_score = None, -1.0
            for oid, items in by_oid.items():
                if obj_meta[oid][0] != det.category:
                    continue
                pbox = items[-1][1].box_px
                ov = _iou(pbox, det.box_px)
                pcx, pcy = 0.5 * (pbox[0] + pbox[2]), 0.5 * (pbox[1] + pbox[3])
                dist = float(np.hypot(cx - pcx, cy - pcy))
                if ov >= 0.15 or dist <= max_cdist:
                    sc = ov + max(0.0, 1.0 - dist / max(1.0, max_cdist))
                    if sc > best_score:
                        best_id, best_score = oid, sc
            if best_id is None:
                best_id = next_id
                next_id += 1
                obj_meta[best_id] = (det.category, det.has_foreground_hand_or_head)
            elif det.has_foreground_hand_or_head:
                obj_meta[best_id] = (obj_meta[best_id][0], True)
            by_oid.setdefault(best_id, []).append((fi, det))
    return obj_meta, by_oid


def _dis_shift_box(
    dis: cv2.DISOpticalFlow,
    g_src: np.ndarray,
    g_dst: np.ndarray,
    box: tuple[int, int, int, int],
    w: int,
    h: int,
    scale: float = 0.25,
) -> tuple[int, int, int, int]:
    """Propagate a bounding box from g_src -> g_dst via median DIS flow inside the box."""
    x1, y1, x2, y2 = box
    sx1, sy1 = max(0, int(x1 * scale)), max(0, int(y1 * scale))
    sx2, sy2 = min(g_src.shape[1], max(sx1 + 2, int(x2 * scale))), min(g_src.shape[0], max(sy1 + 2, int(y2 * scale)))
    fl = dis.calc(g_src, g_dst, None)
    patch = fl[sy1:sy2, sx1:sx2]
    dx = float(np.median(patch[:, :, 0])) / scale if patch.size else 0.0
    dy = float(np.median(patch[:, :, 1])) / scale if patch.size else 0.0
    if abs(dx) > w * 0.2 or abs(dy) > h * 0.2:
        dx = dy = 0.0
    nx1 = max(0, min(w - 2, int(round(x1 + dx))))
    ny1 = max(0, min(h - 2, int(round(y1 + dy))))
    nx2 = max(nx1 + 1, min(w, int(round(x2 + dx))))
    ny2 = max(ny1 + 1, min(h, int(round(y2 + dy))))
    return (nx1, ny1, nx2, ny2)


def _build_obj_boxes(
    frames: list[np.ndarray],
    items: list[tuple[int, BrandDetection]],
    grays_q: list[np.ndarray],
    dis: cv2.DISOpticalFlow,
    w: int,
    h: int,
) -> dict[int, tuple[int, int, int, int]]:
    """Interpolate/track per-frame boxes across 0..n-1 using anchor linear interp + 0.25x DIS ends."""
    n = len(frames)
    items_s = sorted(items, key=lambda x: x[0])
    boxes: dict[int, tuple[int, int, int, int]] = {}
    for fi, det in items_s:
        boxes[fi] = det.box_px
    # Linearly interpolate between consecutive anchors
    for (f0, d0), (f1, d1) in zip(items_s, items_s[1:]):
        if f1 <= f0:
            continue
        for f in range(f0 + 1, f1):
            t = (f - f0) / float(f1 - f0)
            boxes[f] = tuple(int(round(d0.box_px[k] * (1.0 - t) + d1.box_px[k] * t)) for k in range(4))  # type: ignore[assignment]
    # Propagate backward from first anchor & forward from last anchor via step-4 DIS flow
    f_lo, f_hi = items_s[0][0], items_s[-1][0]
    cur = boxes[f_lo]
    for f in range(f_lo - 1, -1, -1):
        cur = _dis_shift_box(dis, grays_q[f + 1], grays_q[f], cur, w, h)
        boxes[f] = cur
    cur = boxes[f_hi]
    for f in range(f_hi + 1, n):
        cur = _dis_shift_box(dis, grays_q[f - 1], grays_q[f], cur, w, h)
        boxes[f] = cur
    return boxes


def _fallback_ellipse_mask(h: int, w: int, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    m = np.zeros((h, w), dtype=np.uint8)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    rx, ry = max(4, (x2 - x1) // 2), max(4, (y2 - y1) // 2)
    cv2.ellipse(m, (cx, cy), (rx, ry), 0, 0, 360, 255, cv2.FILLED)
    return m


def _interpolate_masks_dis(
    frames: list[np.ndarray],
    kf_masks: dict[int, np.ndarray],
    dis: cv2.DISOpticalFlow,
    w: int,
    h: int,
) -> dict[int, np.ndarray]:
    """Fill intermediate frames between keyframe SAM 2.1 masks using local 0.5x DIS optical flow warp."""
    keys = sorted(kf_masks)
    out: dict[int, np.ndarray] = dict(kf_masks)
    for k0, k1 in zip(keys, keys[1:]):
        span = k1 - k0
        if span <= 1:
            continue
        m0, m1 = kf_masks[k0], kf_masks[k1]
        if span <= 4:
            for f in range(k0 + 1, k1):
                out[f] = np.maximum(m0, m1)
            continue
        ys, xs = np.where((m0 > 0) | (m1 > 0))
        if len(xs) == 0:
            continue
        x1, y1 = max(0, int(xs.min()) - 32), max(0, int(ys.min()) - 32)
        x2, y2 = min(w, int(xs.max()) + 33), min(h, int(ys.max()) + 33)
        bw, bh = x2 - x1, y2 - y1
        fw, fh = max(32, bw // 2), max(32, bh // 2)
        g0 = cv2.resize(cv2.cvtColor(frames[k0][y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
        g1 = cv2.resize(cv2.cvtColor(frames[k1][y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
        fl_f = cv2.resize(dis.calc(g0, g1, None), (bw, bh), interpolation=cv2.INTER_LINEAR)
        fl_b = cv2.resize(dis.calc(g1, g0, None), (bw, bh), interpolation=cv2.INTER_LINEAR)
        fl_f[:, :, 0] *= bw / float(fw); fl_f[:, :, 1] *= bh / float(fh)
        fl_b[:, :, 0] *= bw / float(fw); fl_b[:, :, 1] *= bh / float(fh)
        gx, gy = np.meshgrid(np.arange(bw, dtype=np.float32), np.arange(bh, dtype=np.float32))
        s0, s1 = m0[y1:y2, x1:x2].astype(np.float32), m1[y1:y2, x1:x2].astype(np.float32)
        for f in range(k0 + 1, k1):
            t = (f - k0) / float(span)
            w0 = cv2.remap(s0, gx - t * fl_f[:, :, 0], gy - t * fl_f[:, :, 1], cv2.INTER_LINEAR)
            w1 = cv2.remap(s1, gx - (1.0 - t) * fl_b[:, :, 0], gy - (1.0 - t) * fl_b[:, :, 1], cv2.INTER_LINEAR)
            full = np.zeros((h, w), dtype=np.uint8)
            full[y1:y2, x1:x2] = np.where((1.0 - t) * w0 + t * w1 > 96.0, 255, 0).astype(np.uint8)
            out[f] = full
    return out


def _postprocess_obj_masks(
    frames: list[np.ndarray],
    obj_meta: dict[int, tuple[BrandCategory, bool]],
    raw_masks: dict[int, dict[int, np.ndarray]],
    person_masks: list[np.ndarray] | None,
    extra_dilate: int,
) -> list[TrackedMask]:
    h, w = frames[0].shape[:2]
    results: list[TrackedMask] = []
    hand_cache: dict[int, np.ndarray] = {}
    face_cache: dict[int, np.ndarray] = {}
    for oid, (cat, has_fg) in obj_meta.items():
        final_masks: dict[int, np.ndarray] = {}
        final_boxes: dict[int, tuple[int, int, int, int]] = {}
        for fi, m_raw in raw_masks[oid].items():
            hm = fm = None
            if cat == "door":
                if fi not in hand_cache:
                    pm_i = person_masks[fi] if (person_masks is not None and fi < len(person_masks)) else np.full((h, w), 255, dtype=np.uint8)
                    hand_cache[fi] = _strict_non_pink_hand_mask(frames[fi], pm_i)
                hm = hand_cache[fi]
            elif cat in ("wall", "shirt") and has_fg:
                if fi not in face_cache:
                    face_cache[fi] = _get_face_hair_mask(frames[fi])
                fm = face_cache[fi]
            m_clean = _apply_category_margin(frames[fi], m_raw, cat, hand_mask=hm, face_mask=fm, extra_dilate=extra_dilate)
            if np.any(m_clean):
                final_masks[fi] = m_clean
                ys, xs = np.where(m_clean > 0)
                final_boxes[fi] = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        if final_masks:
            results.append(TrackedMask(obj_id=oid, category=cat, has_fg=has_fg, masks=final_masks, raw_boxes=final_boxes))
    return results


def track_detections_sam2_fast(
    frames: list[np.ndarray],
    anchors: list[tuple[int, list[BrandDetection]]],
    *,
    person_masks: list[np.ndarray] | None = None,
    extra_dilate: int = 0,
    kf_stride: int = 10,
    fg_stride: int = 6,
) -> list[TrackedMask]:
    """Fast SAM 2.1 Tiny (fp32 ImagePredictor on keyframes + DIS flow mask warp): ~100x faster on M3 MPS."""
    import torch

    n = len(frames)
    if n == 0 or not anchors:
        return []
    h, w = frames[0].shape[:2]
    obj_meta, by_oid = _dedupe_object_tracks(anchors, w, h)
    if not by_oid:
        return []

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    qw, qh = max(64, w // 4), max(64, h // 4)
    grays_q = [cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (qw, qh), interpolation=cv2.INTER_AREA) for fr in frames]
    obj_boxes = {oid: _build_obj_boxes(frames, items, grays_q, dis, w, h) for oid, items in by_oid.items()}

    has_shirt = any(v[0] == "shirt" for v in obj_meta.values())
    stride = fg_stride if any(v[1] for v in obj_meta.values()) else kf_stride
    if has_shirt:
        stride = min(stride, 3)
    kfs = sorted({0, n - 1} | set(range(0, n, max(1, stride))) | {fi for fi, _ in anchors})
    pred = _get_image_predictor()
    kf_masks: dict[int, dict[int, np.ndarray]] = {oid: {} for oid in obj_meta}

    with torch.inference_mode():
        for kf in kfs:
            rgb = cv2.cvtColor(frames[kf], cv2.COLOR_BGR2RGB)
            pred.set_image(rgb)
            for oid, (cat, has_fg) in obj_meta.items():
                box = obj_boxes[oid][kf]
                x1, y1, x2, y2 = box
                box_arr = np.array([x1, y1, x2, y2], dtype=np.float32)
                pts_neg, labels = None, None
                if has_fg and cat in ("door", "wall"):
                    pm_i = person_masks[kf] if (person_masks is not None and kf < len(person_masks)) else np.zeros((h, w), dtype=np.uint8)
                    fg_i = _strict_non_pink_hand_mask(frames[kf], pm_i) if cat == "door" else _get_face_hair_mask(frames[kf])
                    sub_fg = np.zeros_like(fg_i)
                    sub_fg[y1:y2, x1:x2] = fg_i[y1:y2, x1:x2]
                    pts_raw = _sample_points_in_mask(sub_fg, max_pts=4)
                    if len(pts_raw) > 0:
                        pts_neg, labels = pts_raw, np.zeros((len(pts_raw),), dtype=np.int32)
                masks_p, scores_p, _ = pred.predict(
                    point_coords=pts_neg, point_labels=labels, box=box_arr[None, :], multimask_output=True
                )
                box_area = max(1, (x2 - x1) * (y2 - y1))
                m_u8, best_sc = _pick_best_sam_mask(masks_p, scores_p, box_area)
                if best_sc < 0.35 or int(cv2.countNonZero(m_u8)) < int(0.06 * box_area):
                    m_u8 = _fallback_ellipse_mask(h, w, box)
                # Always union bright yellow/green logo core so disconnected mango+text logos never lose one half
                yg_u = _brand_yg_union(frames[kf], box, cat)
                if np.any(yg_u):
                    m_u8 = cv2.bitwise_or(m_u8, yg_u)
                kf_masks[oid][kf] = m_u8
    release_sam2_cache()

    raw_masks = {oid: _interpolate_masks_dis(frames, km, dis, w, h) for oid, km in kf_masks.items()}
    return _postprocess_obj_masks(frames, obj_meta, raw_masks, person_masks, extra_dilate)


def _collect_video_pass(predictor, state, start_fi: int, reverse: bool, raw_masks, w: int, h: int, scale: float, skip_existing: bool = False) -> None:
    for out_fi, out_oids, out_logits in predictor.propagate_in_video(state, start_frame_idx=start_fi, reverse=reverse):
        for k, oid in enumerate(out_oids):
            if skip_existing and int(out_fi) in raw_masks[int(oid)]:
                continue
            m_s = (out_logits[k, 0] > 0.0).detach().cpu().numpy().astype(np.uint8) * 255
            if np.any(m_s):
                raw_masks[int(oid)][int(out_fi)] = cv2.resize(m_s, (w, h), interpolation=cv2.INTER_NEAREST) if scale < 1.0 else m_s


def track_detections_sam2(
    frames: list[np.ndarray],
    anchors: list[tuple[int, list[BrandDetection]]],
    *,
    person_masks: list[np.ndarray] | None = None,
    extra_dilate: int = 0,
    max_side: int = 960,
    mode: str = "fast",
) -> list[TrackedMask]:
    """Track VLM bounding-box anchors across a shot (`mode='fast'` keyframe+DIS default; `mode='video'` full predictor)."""
    if mode != "video":
        return track_detections_sam2_fast(frames, anchors, person_masks=person_masks, extra_dilate=extra_dilate)
    import torch

    n = len(frames)
    if n == 0 or not anchors:
        return []
    h, w = frames[0].shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    tw, th = max(64, int(round(w * scale))), max(64, int(round(h * scale)))

    obj_meta, by_oid = _dedupe_object_tracks(anchors, w, h)
    if not by_oid:
        return []

    predictor = _get_video_predictor()
    raw_masks: dict[int, dict[int, np.ndarray]] = {oid: {} for oid in obj_meta}
    with tempfile.TemporaryDirectory(prefix="vidclean_sam2_") as tmp_dir:
        for i, fr in enumerate(frames):
            sm = cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA) if scale < 1.0 else fr
            cv2.imwrite(os.path.join(tmp_dir, f"{i:05d}.jpg"), sm, [cv2.IMWRITE_JPEG_QUALITY, 90])

        with torch.inference_mode():
            state = predictor.init_state(video_path=tmp_dir)
            seed_frames_used: set[int] = set()
            for oid, items in by_oid.items():
                items_s = sorted(items, key=lambda x: x[0])
                chosen = [items_s[0]] if len(items_s) == 1 else [items_s[0], items_s[-1]]
                for fi, det in chosen:
                    x1, y1, x2, y2 = det.box_px
                    box_s = np.array([x1 * scale, y1 * scale, x2 * scale, y2 * scale], dtype=np.float32)
                    pts_neg = np.empty((0, 2), dtype=np.float32)
                    if det.has_foreground_hand_or_head and det.category in ("door", "wall"):
                        pm_i = person_masks[fi] if (person_masks is not None and fi < len(person_masks)) else np.zeros((h, w), dtype=np.uint8)
                        fg_i = _get_true_hand_skin_mask(frames[fi], pm_i) if det.category == "door" else _get_face_hair_mask(frames[fi])
                        sub_fg = np.zeros_like(fg_i)
                        sub_fg[y1:y2, x1:x2] = fg_i[y1:y2, x1:x2]
                        pts_raw = _sample_points_in_mask(sub_fg, max_pts=4)
                        if len(pts_raw) > 0:
                            pts_neg = pts_raw * scale
                    if len(pts_neg) > 0:
                        predictor.add_new_points_or_box(
                            inference_state=state, frame_idx=fi, obj_id=oid, box=box_s,
                            points=pts_neg, labels=np.zeros((len(pts_neg),), dtype=np.int32),
                        )
                    else:
                        predictor.add_new_points_or_box(inference_state=state, frame_idx=fi, obj_id=oid, box=box_s)
                    seed_frames_used.add(fi)

            min_f, max_f = min(seed_frames_used), max(seed_frames_used)
            _collect_video_pass(predictor, state, min_f, False, raw_masks, w, h, scale)
            if min_f > 0:
                _collect_video_pass(predictor, state, min_f, True, raw_masks, w, h, scale, skip_existing=True)
            if max_f < n - 1:
                _collect_video_pass(predictor, state, max_f, False, raw_masks, w, h, scale)
            predictor.reset_state(state)

    release_sam2_cache()
    return _postprocess_obj_masks(frames, obj_meta, raw_masks, person_masks, extra_dilate)
