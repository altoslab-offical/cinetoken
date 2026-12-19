"""Apple Vision OCR brand detection, grouping, and icon-aware mask expansion."""

from __future__ import annotations

import re

import cv2
import numpy as np
from ocrmac import ocrmac
from PIL import Image

BRAND_RE = re.compile(
    r"(黄果|黃果|果黄|果黃|短剧|短劇|剧短|劇短|huang|guoai|hgai|gnauh|iaoug|\.com|moo\.|\.c0m)",
    re.I,
)


def is_brand(text: str) -> bool:
    """Return True if OCR text (or reversed mirrored text) contains brand keywords."""
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return False
    return bool(BRAND_RE.search(compact) or BRAND_RE.search(compact[::-1]))


def ocr_frame(bgr: np.ndarray, max_side: int = 0) -> list[tuple[str, float, tuple[int, int, int, int]]]:
    """Run Apple Vision accurate OCR on BGR frame and return (text, conf, (x1,y1,x2,y2)) px."""
    h, w = bgr.shape[:2]
    src_bgr = bgr
    if max_side > 0 and max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        src_bgr = cv2.resize(bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    raw = ocrmac.OCR(
        pil_img,
        recognition_level="accurate",
        language_preference=["zh-Hans", "en-US"],
    ).recognize()

    out: list[tuple[str, float, tuple[int, int, int, int]]] = []
    for txt, conf, box in raw:
        nx, ny, nw, nh = [float(v) for v in box]
        x1 = max(0, min(w, int(round(nx * w))))
        y1 = max(0, min(h, int(round((1.0 - ny - nh) * h))))
        x2 = max(0, min(w, int(round((nx + nw) * w))))
        y2 = max(0, min(h, int(round((1.0 - ny) * h))))
        if x2 > x1 and y2 > y1:
            out.append((str(txt), float(conf), (x1, y1, x2, y2)))
    return out


def brand_span_box(text: str, box: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    """Return full box for short brand hits, or proportional substring span for long (>8 char) lines."""
    if not is_brand(text):
        return None
    compact = re.sub(r"\s+", "", text)
    if len(compact) <= 8:
        return box

    x1, y1, x2, y2 = box
    n = len(compact)
    spans: list[tuple[int, int]] = [(m.start(), m.end()) for m in BRAND_RE.finditer(compact)]
    for m in BRAND_RE.finditer(compact[::-1]):
        spans.append((n - m.end(), n - m.start()))
    if not spans:
        return box

    s_idx = max(0, min(s for s, _ in spans))
    e_idx = min(n, max(e for _, e in spans))
    bw = max(1, x2 - x1)
    span_w = max(8.0, (e_idx - s_idx) / n * bw)
    pad_x = int(round(0.15 * span_w))
    sx1 = max(x1, int(round(x1 + (s_idx / n) * bw)) - pad_x)
    sx2 = min(x2, int(round(x1 + (e_idx / n) * bw)) + pad_x)
    sy1 = max(0, y1 - 2)
    sy2 = y2 + 2
    if sx2 <= sx1:
        return box
    return (sx1, sy1, sx2, sy2)


def group_brand_boxes(
    hits: list[tuple[str, float, tuple[int, int, int, int]]],
) -> list[tuple[int, int, int, int]]:
    """Filter to brand hits (splitting long subtitle lines to brand span) and merge lines."""
    boxes: list[tuple[int, int, int, int]] = []
    for txt, _, box in hits:
        sp = brand_span_box(txt, box)
        if sp is not None:
            boxes.append(sp)
    if len(boxes) <= 1:
        return boxes

    merged = True
    while merged:
        merged = False
        next_boxes: list[tuple[int, int, int, int]] = []
        used = [False] * len(boxes)
        for i in range(len(boxes)):
            if used[i]:
                continue
            x1, y1, x2, y2 = boxes[i]
            used[i] = True
            changed = True
            while changed:
                changed = False
                for j in range(len(boxes)):
                    if used[j]:
                        continue
                    bx1, by1, bx2, by2 = boxes[j]
                    max_lh = max(y2 - y1, by2 - by1, 8)
                    v_gap = max(0, max(y1, by1) - min(y2, by2))
                    h_overlap = min(x2, bx2) - max(x1, bx1)
                    if v_gap <= 1.5 * max_lh and h_overlap >= -0.35 * max_lh:
                        x1, y1 = min(x1, bx1), min(y1, by1)
                        x2, y2 = max(x2, bx2), max(y2, by2)
                        used[j] = True
                        changed = True
                        merged = True
            next_boxes.append((x1, y1, x2, y2))
        boxes = next_boxes
    return boxes


def _logo_like_ratio(patch_bgr: np.ndarray) -> float:
    if patch_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    orange_yellow = (
        (hsv[:, :, 0] >= 8)
        & (hsv[:, :, 0] <= 35)
        & (hsv[:, :, 1] > 110)
        & (hsv[:, :, 2] > 110)
    )
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bg = cv2.morphologyEx(gray, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    bright_logo = (gray - bg) > 18.0
    return float(np.mean(orange_yellow | bright_logo))


def expand_block(frame: np.ndarray, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Pad grouped brand text box and conditionally extend left/right/up to include mango icon."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bh = max(8, y2 - y1)
    pad = int(round(0.35 * bh))
    ex1 = max(0, x1 - pad)
    ey1 = max(0, y1 - pad)
    ex2 = min(w, x2 + pad)
    ey2 = min(h, y2 + pad)

    win = int(round(1.3 * bh))
    if ex1 > 0:
        lw = frame[ey1:ey2, max(0, ex1 - win) : ex1]
        if _logo_like_ratio(lw) >= 0.08:
            ex1 = max(0, ex1 - win)
    if ex2 < w:
        rw = frame[ey1:ey2, ex2 : min(w, ex2 + win)]
        if _logo_like_ratio(rw) >= 0.08:
            ex2 = min(w, ex2 + win)
    if ey1 > 0:
        uw = frame[max(0, ey1 - win) : ey1, ex1:ex2]
        if _logo_like_ratio(uw) >= 0.08:
            ey1 = max(0, ey1 - win)
    return (ex1, ey1, ex2, ey2)


def detect_mango_icons(bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Detect orange/yellow circular mango play-button prop logos and adjacent text blocks."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    oy = (
        (hsv[:, :, 0] >= 10)
        & (hsv[:, :, 0] <= 32)
        & (hsv[:, :, 1] > 140)
        & (hsv[:, :, 2] > 140)
    ).astype(np.uint8) * 255
    oy = cv2.morphologyEx(oy, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(oy, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    edge_mag = np.sqrt(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) ** 2
        + cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) ** 2
    )
    bg_edge = max(8.0, float(np.median(edge_mag)))

    out: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (250.0 <= area <= 60000.0):
            continue
        perim = cv2.arcLength(cnt, True)
        if perim <= 0:
            continue
        circ = 4.0 * np.pi * area / (perim * perim)
        if circ <= 0.55:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / max(1, bh)
        if not (0.7 <= aspect <= 1.4):
            continue

        # Require inner bright play triangle: shrunk 15% bbox has 4-35% bright low-sat pixels
        ix1 = x + int(round(0.15 * bw))
        iy1 = y + int(round(0.15 * bh))
        ix2 = x + int(round(0.85 * bw))
        iy2 = y + int(round(0.85 * bh))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        inner = hsv[iy1:iy2, ix1:ix2]
        tri_frac = float(np.mean((inner[:, :, 2] > 200) & (inner[:, :, 1] < 70)))
        if not (0.04 <= tri_frac <= 0.35):
            continue

        d = max(bw, bh)
        pad = int(round(0.3 * d))
        ex1 = max(0, x - pad)
        ey1 = max(0, y - pad)
        ex2 = min(w, x + bw + pad)
        ey2 = min(h, y + bh + pad)

        # Extend horizontally toward the side with higher Sobel edge density up to 3.5*d
        max_ext_h = int(round(3.5 * d))
        lw_x1 = max(0, ex1 - max_ext_h)
        rw_x2 = min(w, ex2 + max_ext_h)
        l_dens = float(edge_mag[ey1:ey2, lw_x1:ex1].mean()) if ex1 > lw_x1 else 0.0
        r_dens = float(edge_mag[ey1:ey2, ex2:rw_x2].mean()) if rw_x2 > ex2 else 0.0
        step = max(8, int(round(0.7 * d)))
        if r_dens >= l_dens and r_dens > 1.3 * bg_edge:
            cur = ex2
            while cur < rw_x2:
                nxt = min(rw_x2, cur + step)
                if float(edge_mag[ey1:ey2, cur:nxt].mean()) > 1.3 * bg_edge:
                    cur = nxt
                else:
                    break
            ex2 = cur
        elif l_dens > r_dens and l_dens > 1.3 * bg_edge:
            cur = ex1
            while cur > lw_x1:
                prv = max(lw_x1, cur - step)
                if float(edge_mag[ey1:ey2, prv:cur].mean()) > 1.3 * bg_edge:
                    cur = prv
                else:
                    break
            ex1 = cur

        # Extend downward up to 1.0*d if edge density > 2*bg_edge
        max_ext_d = min(h, ey2 + int(round(1.0 * d)))
        if max_ext_d > ey2 and float(edge_mag[ey2:max_ext_d, ex1:ex2].mean()) > 2.0 * bg_edge:
            ey2 = max_ext_d

        out.append((ex1, ey1, ex2, ey2))
    out.extend(detect_mango_leaf_icons(bgr, hsv=hsv, edge_mag=edge_mag, bg_edge=bg_edge))
    return out


def detect_mango_leaf_icons(
    bgr: np.ndarray,
    hsv: np.ndarray | None = None,
    edge_mag: np.ndarray | None = None,
    bg_edge: float | None = None,
) -> list[tuple[int, int, int, int]]:
    """Leaf-first detector for green-leaf + orange/yellow mango badges and adjacent brand text."""
    h, w = bgr.shape[:2]
    if hsv is None:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    green = (
        (hsv[:, :, 0] >= 30)
        & (hsv[:, :, 0] <= 62)
        & (hsv[:, :, 1] > 70)
        & (hsv[:, :, 2] > 60)
    ).astype(np.uint8) * 255
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    leaf_cnts, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not leaf_cnts:
        return []

    orange = (
        (hsv[:, :, 0] >= 5)
        & (hsv[:, :, 0] <= 30)
        & (hsv[:, :, 1] > 110)
        & (hsv[:, :, 2] > 80)
    ).astype(np.uint8) * 255

    if edge_mag is None:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        edge_mag = np.sqrt(
            cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) ** 2
            + cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) ** 2
        )
    if bg_edge is None:
        bg_edge = max(8.0, float(np.median(edge_mag)))

    out: list[tuple[int, int, int, int]] = []
    for lcnt in leaf_cnts:
        leaf_area = cv2.contourArea(lcnt)
        if not (6.0 <= leaf_area <= 2500.0):
            continue
        gx, gy, gw, gh = cv2.boundingRect(lcnt)
        ls = max(gw, gh)

        sx1 = max(0, int(round(gx - 3.0 * ls)))
        sx2 = min(w, int(round(gx + 1.5 * ls)))
        sy1 = max(0, int(round(gy + 0.3 * gh)))
        sy2 = min(h, int(round(gy + 4.0 * ls)))
        if sx2 <= sx1 or sy2 <= sy1:
            continue

        o_sub = orange[sy1:sy2, sx1:sx2]
        o_cnts, _ = cv2.findContours(o_sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not o_cnts:
            continue
        best_o = max(o_cnts, key=cv2.contourArea)
        o_area = cv2.contourArea(best_o)
        if not (1.5 * leaf_area <= o_area <= min(25000.0, 40.0 * leaf_area)):
            continue

        lx, ly, ow, oh = cv2.boundingRect(best_o)
        ox, oy = sx1 + lx, sy1 + ly
        if oy - (gy + gh) > 1.0 * ls:
            continue
        aspect = ow / max(1, oh)
        if not (0.5 <= aspect <= 3.0):
            continue

        o_patch = hsv[oy : oy + oh, ox : ox + ow]
        o_mean_s = float(o_patch[:, :, 1].mean()) if o_patch.size else 0.0
        if o_mean_s < 115.0:
            continue

        ix1 = ox + int(round(0.2 * ow))
        iy1 = oy + int(round(0.2 * oh))
        ix2 = ox + int(round(0.8 * ow))
        iy2 = oy + int(round(0.8 * oh))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        inner = hsv[iy1:iy2, ix1:ix2]
        o_med_v = float(np.median(o_patch[:, :, 2]))
        tri_mask = ((inner[:, :, 2] > 170) & (inner[:, :, 1] < 80)) | (
            (inner[:, :, 2] > o_med_v + 12.0) & (inner[:, :, 1] < o_mean_s * 0.65)
        )
        if float(np.mean(tri_mask)) < 0.02:
            continue

        ux1 = min(gx, ox)
        uy1 = min(gy, oy)
        ux2 = max(gx + gw, ox + ow)
        uy2 = max(gy + gh, oy + oh)
        d = max(ow, oh)
        pad = int(round(0.4 * d))
        ex1 = max(0, ux1 - pad)
        ey1 = max(0, uy1 - pad)
        ex2 = min(w, ux2 + pad)
        ey2 = min(h, uy2 + pad)

        step = max(8, int(round(0.7 * d)))
        cur_r = ex2
        rw_x2 = min(w, ex2 + int(round(2.0 * d)))
        while cur_r < rw_x2:
            nxt = min(rw_x2, cur_r + step)
            if float(edge_mag[ey1:ey2, cur_r:nxt].mean()) > 1.3 * bg_edge:
                cur_r = nxt
            else:
                break
        ex2 = cur_r

        cur_l = ex1
        lw_x1 = max(0, ex1 - int(round(1.0 * d)))
        while cur_l > lw_x1:
            prv = max(lw_x1, cur_l - step)
            if float(edge_mag[ey1:ey2, prv:cur_l].mean()) > 1.3 * bg_edge:
                cur_l = prv
            else:
                break
        ex1 = cur_l

        out.append((ex1, ey1, ex2, ey2))
    return out


_PROTECT_BOX_DILATE = np.ones((9, 9), np.uint8)
_PROTECT_DARK_NEAR = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_PROTECT_FINAL_DILATE = np.ones((5, 5), np.uint8)


def build_dark_outline_protect_mask(
    frame_bgr: np.ndarray,
    non_brand_boxes: list[tuple[int, int, int, int]],
    solid_rect: bool = True,
) -> np.ndarray:
    """Protect white dark-outlined subtitles; optionally OR solid subtitle strips (h <= 0.08*H, w >= 2*h)."""
    h, w = frame_bgr.shape[:2]
    if not non_brand_boxes:
        return np.zeros((h, w), dtype=np.uint8)
    box_mask = np.zeros((h, w), dtype=np.uint8)
    sub_rect = np.zeros((h, w), dtype=np.uint8) if solid_rect else None
    for bx1, by1, bx2, by2 in non_brand_boxes:
        box_mask[by1:by2, bx1:bx2] = 255
        if sub_rect is not None:
            bw = bx2 - bx1
            bh = by2 - by1
            if bh <= 0.08 * h and bw >= 2 * bh:
                sub_rect[max(0, by1 - 4) : min(h, by2 + 4), max(0, bx1 - 4) : min(w, bx2 + 4)] = 255
    box_mask = cv2.dilate(box_mask, _PROTECT_BOX_DILATE)
    bright = np.min(frame_bgr, axis=2) > 200
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    dark_near = cv2.dilate((gray < 70).astype(np.uint8) * 255, _PROTECT_DARK_NEAR) > 0
    prot = ((box_mask > 0) & bright & dark_near).astype(np.uint8) * 255
    if np.any(prot):
        prot = cv2.dilate(prot, _PROTECT_FINAL_DILATE)
    if sub_rect is not None and np.any(sub_rect):
        prot = np.maximum(prot, sub_rect)
    return prot
