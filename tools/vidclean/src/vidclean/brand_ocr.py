"""Apple Vision OCR brand detection, grouping, and icon-aware mask expansion."""

from __future__ import annotations

import re

import cv2
import numpy as np
from ocrmac import ocrmac
from PIL import Image

BRAND_RE = re.compile(
    r"(黄果|黃果|果黄|果黃|短剧|短劇|剧短|劇短|漫剧|漫劇|huang|guoai|guoac|hgai|hgac|gnauh|iaoug|永久域名|中转域名|免翻墙|免翻墻|ac\.net|\.com|moo\.|\.c0m|ruang|wangg|unngg|qvoa|gvoa|voal|uoal|pood\.|huangp|duangg|tuangg)",
    re.I,
)
PARTIAL_BRAND_RE = re.compile(r"(hua|guo|uang|guoa|gvoa|qvoa|黄果|黃果|短剧|短劇|短副|短剭|短緊|短即|短)", re.I)


def is_brand(text: str) -> bool:
    """Return True if OCR text (or reversed mirrored text) contains brand keywords."""
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return False
    return bool(BRAND_RE.search(compact) or BRAND_RE.search(compact[::-1]))


def is_partial_brand_near_yellow(
    frame_bgr: np.ndarray,
    text: str,
    box: tuple[int, int, int, int],
) -> bool:
    """Match occluded/partial brand tokens (e.g. 'hua', '短') ONLY when adjacent to mango-yellow pixels."""
    compact = re.sub(r"\s+", "", text)
    if not compact or len(compact) > 10:
        return False
    # Forward-only match on short tokens prevents reversed English words like "through" -> "guo"
    if not PARTIAL_BRAND_RE.search(compact):
        return False
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bh = max(12, y2 - y1)
    pad = int(round(1.6 * bh))
    wx1, wy1 = max(0, x1 - pad), max(0, y1 - pad)
    wx2, wy2 = min(w, x2 + pad), min(h, y2 + pad)
    patch = frame_bgr[wy1:wy2, wx1:wx2]
    if patch.size == 0:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    ym = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 95)
    return float(np.mean(ym)) >= 0.04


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
    for _ in range(2):
        if ex1 <= 0:
            break
        lw = frame[ey1:ey2, max(0, ex1 - win) : ex1]
        if _logo_like_ratio(lw) >= 0.08:
            ex1 = max(0, ex1 - win)
        else:
            break
    for _ in range(2):
        if ex2 >= w:
            break
        rw = frame[ey1:ey2, ex2 : min(w, ex2 + win)]
        if _logo_like_ratio(rw) >= 0.08:
            ex2 = min(w, ex2 + win)
        else:
            break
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


def _expand_emblem_text(
    frame_bgr: np.ndarray,
    edge_mag: np.ndarray,
    bg_edge: float,
    ux1: int,
    uy1: int,
    ux2: int,
    uy2: int,
    d: int,
) -> tuple[int, int, int, int]:
    """Expand a detected mango emblem bbox strictly across adjacent brand-text color strokes."""
    _ = edge_mag, bg_edge
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    # Text strokes are saturated mango-yellow/gold/orange (avoid matching dark room walls/shadows)
    text_px = (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 40) & (hsv[:, :, 1] > 105) & (hsv[:, :, 2] > 80)
    pad = max(6, int(round(0.22 * d)))
    ex1 = max(0, ux1 - pad)
    ey1 = max(0, uy1 - pad)
    ex2 = min(w, ux2 + pad)
    ey2 = min(h, uy2 + pad)
    step = max(8, int(round(0.35 * d)))

    # Extend right up to 2.6*d while contiguous brand-text color density stays >= 0.08
    cur_r = ex2
    rw_lim = min(w, ex2 + int(round(2.6 * d)))
    miss = 0
    while cur_r < rw_lim:
        nxt = min(rw_lim, cur_r + step)
        band = text_px[ey1:ey2, cur_r:nxt]
        if band.size and float(band.mean()) >= 0.08:
            cur_r = nxt
            miss = 0
        else:
            miss += 1
            if miss >= 2:
                break
            cur_r = nxt
    ex2 = cur_r if miss == 0 else max(ux2 + pad, cur_r - step * miss)

    # Extend left up to 2.6*d for mirrored wall signs (e.g. [mirrored 黄果短剧] + [mango])
    cur_l = ex1
    lw_lim = max(0, ex1 - int(round(2.6 * d)))
    miss_l = 0
    while cur_l > lw_lim:
        prv = max(lw_lim, cur_l - step)
        band = text_px[ey1:ey2, prv:cur_l]
        if band.size and float(band.mean()) >= 0.08:
            cur_l = prv
            miss_l = 0
        else:
            miss_l += 1
            if miss_l >= 2:
                break
            cur_l = prv
    ex1 = cur_l if miss_l == 0 else min(ux1 - pad, cur_l + step * miss_l)
    ex1 = max(0, ex1)

    # Extend down up to 1.15*d for stacked layouts (pink door: icon above 黄果短剧 / huangguoai.com)
    cur_d = ey2
    dw_lim = min(h, ey2 + int(round(1.15 * d)))
    miss_d = 0
    while cur_d < dw_lim:
        nxt = min(dw_lim, cur_d + max(8, int(round(0.30 * d))))
        band = text_px[cur_d:nxt, ex1:ex2]
        if band.size and float(band.mean()) >= 0.08:
            cur_d = nxt
            miss_d = 0
        else:
            miss_d += 1
            if miss_d >= 2:
                break
            cur_d = nxt
    ey2 = cur_d if miss_d == 0 else max(uy2 + pad, cur_d - max(8, int(round(0.30 * d))) * miss_d)

    # Slightly widen horizontally only when stacked text below was found
    if ey2 - uy2 > int(round(0.45 * d)):
        extra_x = int(round(0.55 * d))
        ex1 = max(0, ex1 - extra_x)
        ex2 = min(w, ex2 + extra_x)
    return (ex1, ey1, ex2, ey2)


def detect_strict_mango_emblems(
    bgr: np.ndarray,
    templates: list[np.ndarray] | None = None,
) -> list[tuple[int, int, int, int]]:
    """High-precision mango emblem detector (zero warm-room FP spam).

    Uses two complementary anchors:
      1. Triangle-in-mango anchor: bright inner right-pointing play triangle surrounded >=60% by
         yellow-orange ring with a green leaf on top/top-right (catches wall signs & pink doors).
      2. Small leaf+orange+adjacent-dark-text anchor: catches tiny shirt-pocket badges (e.g. 30px
         wide on a polo shirt) corroborated by upscaled OCR or canonical template match.
    """
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hs = hsv[:, :, 0].astype(np.float32)
    ss = hsv[:, :, 1].astype(np.float32)
    vs = hsv[:, :, 2].astype(np.float32)
    oy = ((hs >= 10) & (hs <= 32) & (ss > 125) & (vs > 80)).astype(np.uint8)
    green = ((hs >= 28) & (hs <= 84) & (ss > 55) & (vs > 40)).astype(np.uint8)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    edge_mag = np.sqrt(
        cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) ** 2
        + cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) ** 2
    )
    bg_edge = max(8.0, float(np.median(edge_mag)))

    out: list[tuple[int, int, int, int]] = []

    # Anchor 1a: Desaturated inner play-triangle (handles bright white AND shaded gray triangles)
    desat_abs = (ss < 115.0) & (vs > 55.0)
    loc_mean_s = cv2.GaussianBlur(ss, (0, 0), 15.0)
    desat_rel = (ss < loc_mean_s - 45.0) & (vs > 55.0)
    bright = (desat_abs | desat_rel).astype(np.uint8) * 255
    t_cnts, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in t_cnts:
        area = cv2.contourArea(c)
        if not (14.0 <= area <= 45000.0):
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < 5 or bh < 5:
            continue
        if not (0.40 <= bw / float(bh) <= 1.65):
            continue
        d = max(bw, bh)
        rx1, ry1 = max(0, x - int(0.85 * d)), max(0, y - int(0.85 * d))
        rx2, ry2 = min(w, x + bw + int(0.85 * d)), min(h, y + bh + int(0.85 * d))
        ring = np.ones((ry2 - ry1, rx2 - rx1), dtype=bool)
        ring[y - ry1 : y + bh - ry1, x - rx1 : x + bw - rx1] = False
        if not ring.any():
            continue
        oy_frac = float(oy[ry1:ry2, rx1:rx2][ring].mean())
        if oy_frac < 0.62:
            continue
        ring_s_mean = float(ss[ry1:ry2, rx1:rx2][ring].mean())
        in_s_mean = float(ss[y : y + bh, x : x + bw].mean())
        if ring_s_mean < 150.0 or (ring_s_mean - in_s_mean) < 55.0:
            continue
        mask_t = np.zeros((bh, bw), dtype=np.uint8)
        cv2.drawContours(mask_t, [c - np.array([[[x, y]]])], -1, 255, cv2.FILLED)
        l_fill = float((mask_t[:, : max(1, bw // 2)] > 0).mean())
        r_fill = float((mask_t[:, bw // 2 :] > 0).mean())
        # Accept BOTH right-pointing AND mirrored left-pointing play triangles
        asym = max(l_fill / max(r_fill, 0.01), r_fill / max(l_fill, 0.01))
        if asym < 1.20:
            continue
        approx = cv2.approxPolyDP(c, 0.10 * cv2.arcLength(c, True), True)
        if not (3 <= len(approx) <= 5):
            continue
        # Search green leaf above mango across BOTH left & right (handles mirrored signs)
        ly1, ly2 = max(0, y - int(2.3 * d)), max(0, y - int(0.10 * d))
        lx1, lx2 = max(0, x - int(1.6 * d)), min(w, x + bw + int(1.6 * d))
        leaf_px = int(green[ly1:ly2, lx1:lx2].sum()) if (ly2 > ly1 and lx2 > lx1) else 0
        if leaf_px < max(6, int(0.12 * area)):
            continue
        # Plant/tree foliage immunity: reject when surrounding outer ring (excluding leaf band) is heavily green
        ox1, oy1_o = max(0, x - int(2.8 * d)), max(0, y - int(2.8 * d))
        ox2, oy2_o = min(w, x + bw + int(2.8 * d)), min(h, y + bh + int(2.8 * d))
        outer_g = green[oy1_o:oy2_o, ox1:ox2]
        if outer_g.size > 0:
            outer_keep = np.ones(outer_g.shape, dtype=bool)
            if ly2 > ly1 and lx2 > lx1:
                outer_keep[max(0, ly1 - oy1_o) : min(oy2_o - oy1_o, ly2 - oy1_o), max(0, lx1 - ox1) : min(ox2 - ox1, lx2 - ox1)] = False
            if outer_keep.any() and float(outer_g[outer_keep].mean()) >= 0.22:
                continue
        # Approximate mango body box from triangle size (~2.6x triangle)
        rad = int(round(1.35 * d))
        ux1, uy1 = max(0, x + bw // 2 - rad), max(0, y + bh // 2 - int(round(1.55 * d)))
        ux2, uy2 = min(w, x + bw // 2 + rad), min(h, y + bh // 2 + rad)
        out.append(_expand_emblem_text(bgr, edge_mag, bg_edge, ux1, uy1, ux2, uy2, rad * 2))

    # Anchor 1b: Mango-blob-first enclosed-hole triangle (catches giant bokeh f=13256 & mirrored wall-attached f=4830)
    oy_255 = oy * 255
    b_cnts, _ = cv2.findContours(oy_255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in b_cnts:
        area = cv2.contourArea(c)
        if not (220.0 <= area <= 180000.0):
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < 16 or bh < 16 or not (0.55 <= bw / float(bh) <= 2.2):
            continue
        filled = np.zeros((bh, bw), dtype=np.uint8)
        cv2.drawContours(filled, [c - np.array([[[x, y]]])], -1, 255, cv2.FILLED)
        f_area = float((filled > 0).sum())
        if f_area / float(bw * bh) < 0.45:
            continue
        sub_oy = oy_255[y : y + bh, x : x + bw]
        sub_s = ss[y : y + bh, x : x + bw]
        in_oy_mask = (filled > 0) & (sub_oy > 0)
        if not np.any(in_oy_mask):
            continue
        ring_s = float(sub_s[in_oy_mask].mean())
        if ring_s < 150.0:
            continue
        k_er = max(3, int(round(min(bw, bh) * 0.06)) | 1)
        interior = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er)))
        hole = ((filled > 0) & ((sub_oy == 0) | (sub_s < ring_s - 55.0))).astype(np.uint8) * 255
        hole = cv2.bitwise_and(hole, interior)
        h_cnts, _ = cv2.findContours(hole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        tri_ok = False
        for hc in h_cnts:
            ha = cv2.contourArea(hc)
            if not (0.015 * f_area <= ha <= 0.35 * f_area):
                continue
            hx, hy, hbw, hbh = cv2.boundingRect(hc)
            if hbw < 4 or hbh < 5 or not (0.40 <= hbw / float(hbh) <= 1.65):
                continue
            mt = np.zeros((hbh, hbw), dtype=np.uint8)
            cv2.drawContours(mt, [hc - np.array([[[hx, hy]]])], -1, 255, cv2.FILLED)
            lf = float((mt[:, : max(1, hbw // 2)] > 0).mean())
            rf = float((mt[:, hbw // 2 :] > 0).mean())
            if max(lf / max(rf, 0.01), rf / max(lf, 0.01)) < 1.18:
                continue
            approx = cv2.approxPolyDP(hc, 0.10 * cv2.arcLength(hc, True), True)
            if 3 <= len(approx) <= 5:
                tri_ok = True
                break
        if not tri_ok:
            continue
        d = max(bw, bh)
        ly1, ly2 = max(0, y - int(0.45 * d)), min(h, y + int(0.25 * d))
        lx1, lx2 = max(0, x - int(0.15 * d)), min(w, x + bw + int(0.15 * d))
        leaf_px = int(green[ly1:ly2, lx1:lx2].sum()) if (ly2 > ly1 and lx2 > lx1) else 0
        if leaf_px < max(6, int(0.012 * f_area)):
            continue
        ox1, oy1_o = max(0, x - int(0.9 * d)), max(0, y - int(0.9 * d))
        ox2, oy2_o = min(w, x + bw + int(0.9 * d)), min(h, y + bh + int(0.9 * d))
        og = green[oy1_o:oy2_o, ox1:ox2]
        if og.size > 0:
            ok_m = np.ones(og.shape, dtype=bool)
            ok_m[max(0, ly1 - oy1_o) : min(oy2_o - oy1_o, ly2 - oy1_o), max(0, lx1 - ox1) : min(ox2 - ox1, lx2 - ox1)] = False
            if ok_m.any() and float(og[ok_m].mean()) >= 0.22:
                continue
        out.append(_expand_emblem_text(bgr, edge_mag, bg_edge, x, y, x + bw, y + bh, d))

    # Anchor 2: Small yellow-orange mango + green leaf on top (catches blurry shirt-pocket badges)
    g_u8 = cv2.morphologyEx(green * 255, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    l_cnts, _ = cv2.findContours(g_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    oy_u8 = (oy * 255)
    for lc in l_cnts:
        la = cv2.contourArea(lc)
        if not (6.0 <= la <= 900.0):
            continue
        gx, gy, gw, gh = cv2.boundingRect(lc)
        ls = max(gw, gh)
        sx1, sx2 = max(0, gx - int(2.5 * ls)), min(w, gx + int(1.8 * ls))
        sy1, sy2 = max(0, gy + int(0.2 * gh)), min(h, gy + int(3.8 * ls))
        if sx2 <= sx1 + 6 or sy2 <= sy1 + 6:
            continue
        o_cnts, _ = cv2.findContours(oy_u8[sy1:sy2, sx1:sx2], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not o_cnts:
            continue
        bo = max(o_cnts, key=cv2.contourArea)
        oa = cv2.contourArea(bo)
        if not (max(80.0, 1.8 * la) <= oa <= 5500.0):
            continue
        lx, ly, ow, oh = cv2.boundingRect(bo)
        ox, oy_y = sx1 + lx, sy1 + ly
        if oy_y - (gy + gh) > int(0.9 * ls):
            continue
        if not (0.55 <= ow / float(max(1, oh)) <= 2.4):
            continue
        if float(ss[oy_y : oy_y + oh, ox : ox + ow].mean()) < 145.0:
            continue
        if float(edge_mag[oy_y : oy_y + oh, ox : ox + ow].mean()) < 1.35 * bg_edge:
            continue
        # Must sit on a relatively uniform/light background OR pass template/OCR corroboration
        d = max(ow, oh)
        ox1_g, oy1_g = max(0, ox - int(2.2 * d)), max(0, oy_y - int(2.2 * d))
        ox2_g, oy2_g = min(w, ox + ow + int(2.2 * d)), min(h, oy_y + oh + int(2.2 * d))
        og2 = green[oy1_g:oy2_g, ox1_g:ox2_g]
        if og2.size > 0:
            ok2 = np.ones(og2.shape, dtype=bool)
            ok2[max(0, gy - oy1_g) : min(oy2_g - oy1_g, gy + gh - oy1_g), max(0, gx - ox1_g) : min(ox2_g - ox1_g, gx + gw - ox1_g)] = False
            if ok2.any() and float(og2[ok2].mean()) >= 0.22:
                continue
        pad_x, pad_y = int(round(0.35 * d)), int(round(0.45 * d))
        bx1, by1 = max(0, min(gx, ox) - pad_x), max(0, min(gy, oy_y) - pad_y)
        bx2, by2 = min(w, max(gx + gw, ox + ow) + int(round(3.6 * d))), min(h, max(gy + gh, oy_y + oh) + int(round(0.6 * d)))
        sub_bgr = bgr[by1:by2, bx1:bx2]
        if sub_bgr.shape[0] < 14 or sub_bgr.shape[1] < 24:
            continue
        # Fast pre-filter: require high-contrast dark/warm text strokes right of mango
        rx1 = min(w, ox + ow)
        rx2 = min(w, ox + ow + int(round(2.4 * d)))
        if rx2 <= rx1 + 4:
            continue
        r_band = gray[max(0, oy_y) : min(h, oy_y + oh), rx1:rx2]
        r_edge = edge_mag[max(0, oy_y) : min(h, oy_y + oh), rx1:rx2]
        if r_band.size == 0 or float(r_edge.mean()) < 1.30 * bg_edge:
            continue
        # Check canonical template OR 3x upscaled OCR on shirt/door badge neighborhood
        ok_corr = False
        if templates:
            cg = cv2.cvtColor(bgr[oy_y : oy_y + oh, ox : ox + ow], cv2.COLOR_BGR2GRAY)
            for tm in templates:
                th, tw = tm.shape[:2]
                if th >= 8 and tw >= 8:
                    sc = float(cv2.matchTemplate(cv2.resize(cg, (tw, th), interpolation=cv2.INTER_AREA), tm, cv2.TM_CCOEFF_NORMED)[0, 0])
                    if sc >= 0.55:
                        ok_corr = True
                        break
        if not ok_corr:
            up = cv2.resize(sub_bgr, (min(960, sub_bgr.shape[1] * 3), min(480, sub_bgr.shape[0] * 3)), interpolation=cv2.INTER_CUBIC)
            for txt, _, _ in ocr_frame(up):
                t_c = re.sub(r"\s+", "", txt)
                if is_brand(t_c) or (len(t_c) >= 2 and bool(PARTIAL_BRAND_RE.search(t_c))):
                    ok_corr = True
                    break
        if not ok_corr:
            continue
        out.append((bx1, by1, bx2, by2))

    # Anchor 3: Compact pure mango-yellow brand badge sitting on uniform light cloth/shirt fabric
    # (catches small AI-warped shirt-pocket badges like 10586 f=975 while rejecting warm lamps/plants)
    shirt_oy = ((hs >= 14) & (hs <= 30) & (ss > 140) & (vs > 110)).astype(np.uint8) * 255
    shirt_oy = cv2.morphologyEx(shirt_oy, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    s_cnts, _ = cv2.findContours(shirt_oy, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for sc in s_cnts:
        sa = cv2.contourArea(sc)
        if not (280.0 <= sa <= 4800.0):
            continue
        sx, sy, sw, sh = cv2.boundingRect(sc)
        if sh < 16 or sw < 32 or not (1.35 <= sw / float(sh) <= 3.6):
            continue
        # Outer border ring around the badge must be uniform light fabric (V>125, S<75, low std)
        px = max(12, int(round(0.35 * sh)))
        py = max(12, int(round(0.45 * sh)))
        ox1, oy1 = max(0, sx - px), max(0, sy - py)
        ox2, oy2 = min(w, sx + sw + px), min(h, sy + sh + py)
        ring = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
        ring[sy - oy1 : sy + sh - oy1, sx - ox1 : sx + sw - ox1] = False
        if not ring.any():
            continue
        r_s = ss[oy1:oy2, ox1:ox2][ring]
        r_v = vs[oy1:oy2, ox1:ox2][ring]
        light_frac = float(np.mean((r_v > 125.0) & (r_s < 75.0)))
        if light_frac < 0.78 or float(np.std(r_s)) > 28.0 or float(np.std(r_v)) > 32.0:
            continue
        # Plant/foliage immunity around badge
        gx1, gy1_o = max(0, sx - int(round(1.5 * sh))), max(0, sy - int(round(1.5 * sh)))
        gx2, gy2_o = min(w, sx + sw + int(round(1.5 * sh))), min(h, sy + sh + int(round(1.5 * sh)))
        if float(green[gy1_o:gy2_o, gx1:gx2].mean()) >= 0.15:
            continue
        # Inside badge must contain crisp dark/brown text strokes alongside the yellow icon (not a plain yellow sticker)
        in_v = vs[sy : sy + sh, sx : sx + sw]
        dark_frac = float(np.mean(in_v < 115.0))
        yellow_frac = float(np.mean(shirt_oy[sy : sy + sh, sx : sx + sw] > 0))
        if not (0.04 <= dark_frac <= 0.45 and 0.30 <= yellow_frac <= 0.85):
            continue
        out.append((max(0, sx - 10), max(0, sy - 10), min(w, sx + sw + int(round(0.65 * sh))), min(h, sy + sh + 12)))

    if len(out) <= 1:
        return out
    merged: list[tuple[int, int, int, int]] = []
    for box in sorted(out, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True):
        if any(
            min(box[2], mb[2]) > max(box[0], mb[0]) and min(box[3], mb[3]) > max(box[1], mb[1])
            for mb in merged
        ):
            continue
        merged.append(box)
    return merged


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
