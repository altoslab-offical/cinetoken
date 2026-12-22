"""M4 — third-party watermark "sprite lock" (OCR discovers, glyph template cleans).

Generic OCR rules are only a *discovery* signal. Nothing is erased unless the exact glyph template
(gradient NCC) re-locks onto it along a screen-space motion model (static or linear drift) that is
supported by anchors in >=2 shots (a watermark survives hard cuts; dialogue/UI text does not).
Subtitles / phone UI are therefore never masked: they never match a brand glyph template.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from vidclean.probe import VideoInfo
from vidclean.v4.io import iter_frames

THIRD_PARTY_RE = re.compile(
    r"(荔枝|lizdj|lizhi|短剧|短劇|漫剧|漫劇|剧场|劇場|[a-z0-9]{3,}\s?\.\s?(com|cn|tv|net|cc|vip|top|xyz))",
    re.I,
)
HUANGGUO_RE = re.compile(r"(黄果|黃果|huang|guoai|guoac|hgai|hgac|永久域名|中转域名|免翻墙)", re.I)


def _grad(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)


def grad_ncc(gray_f32: np.ndarray, tgx: np.ndarray, tgy: np.ndarray) -> np.ndarray:
    gx, gy = _grad(gray_f32)
    return 0.5 * (cv2.matchTemplate(gx, tgx, cv2.TM_CCOEFF_NORMED) + cv2.matchTemplate(gy, tgy, cv2.TM_CCOEFF_NORMED))


@dataclass
class OcrHit:
    t: int
    text: str
    box: tuple[int, int, int, int]
    flipped: bool


@dataclass
class SpriteSeg:
    t0: int
    t1: int
    x0: float  # position at t=0 of the model
    y0: float
    vx: float
    vy: float
    n_anchor: int
    n_shots: int
    flipped: bool = False

    def pos(self, t: int) -> tuple[float, float]:
        return self.x0 + self.vx * t, self.y0 + self.vy * t


@dataclass
class LockedSprite:
    name: str
    tpl_gray: np.ndarray
    mask: np.ndarray  # uint8 stroke mask (template-sized)
    segs: list[SpriteSeg] = field(default_factory=list)
    anchors: list[tuple[int, float, int, int]] = field(default_factory=list)


def discover_third_party(
    video: Path,
    info: VideoInfo,
    *,
    step: int = 6,
    subtitle_band: float = 0.80,
) -> list[OcrHit]:
    """Bidirectional (forward + cv2.flip) Apple Vision OCR discovery of non-Huangguo brand text."""
    from concurrent.futures import ProcessPoolExecutor

    from vidclean.v4.gates import _ocr_both

    hits: list[OcrHit] = []
    h = info.height

    def _take(res) -> None:
        t, items, *_ = res
        for txt, _conf, (x1, y1, x2, y2), flipped in items:
            compact = re.sub(r"\s+", "", txt)
            if not compact or not THIRD_PARTY_RE.search(compact) or HUANGGUO_RE.search(compact):
                continue
            if y1 >= subtitle_band * h and not re.search(r"\.(com|cn|tv|net)", compact, re.I):
                continue  # dialogue band: only hard URL evidence may seed discovery
            hits.append(OcrHit(t, compact, (x1, y1, x2, y2), flipped))

    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = []
        for t, fr in iter_frames(video, info):
            if t % step:
                continue
            futs.append(ex.submit(_ocr_both, (t, fr)))
            while len(futs) > 12:
                _take(futs.pop(0).result())
        for f in futs:
            _take(f.result())
    return hits


def _scan_template_dual(
    video: Path, info: VideoInfo, tpl: np.ndarray
) -> tuple[list[tuple[int, float, int, int]], list[tuple[int, float, int, int]]]:
    """Single-pass gradient NCC scan for both original (`fwd`) and horizontally mirrored (`mir`) template."""
    tgx_f, tgy_f = _grad(tpl)
    tgx_m, tgy_m = _grad(cv2.flip(tpl, 1))
    out_f: list[tuple[int, float, int, int]] = []
    out_m: list[tuple[int, float, int, int]] = []
    for t, fr in iter_frames(video, info):
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx, gy = _grad(g)
        rf = 0.5 * (cv2.matchTemplate(gx, tgx_f, cv2.TM_CCOEFF_NORMED) + cv2.matchTemplate(gy, tgy_f, cv2.TM_CCOEFF_NORMED))
        _, mvf, _, mlf = cv2.minMaxLoc(rf)
        out_f.append((t, float(mvf), int(mlf[0]), int(mlf[1])))
        rm = 0.5 * (cv2.matchTemplate(gx, tgx_m, cv2.TM_CCOEFF_NORMED) + cv2.matchTemplate(gy, tgy_m, cv2.TM_CCOEFF_NORMED))
        _, mvm, _, mlm = cv2.minMaxLoc(rm)
        out_m.append((t, float(mvm), int(mlm[0]), int(mlm[1])))
    return out_f, out_m


def _fit_segments(
    anchors: list[tuple[int, float, int, int]], shot_of: dict[int, int], w: int, h: int, tw: int, th: int, n_frames: int,
    *, flipped: bool = False,
) -> list[SpriteSeg]:
    pts = np.array([(t, x, y) for t, _, x, y in anchors], dtype=np.float64)
    segs: list[SpriteSeg] = []
    remaining = np.ones(len(pts), bool)
    rng = np.random.default_rng(7)
    while remaining.sum() >= 6:
        idx = np.nonzero(remaining)[0]
        best_inl: np.ndarray | None = None
        for _ in range(4000):
            a, b = rng.choice(idx, 2, replace=False)
            dt = pts[b, 0] - pts[a, 0]
            if abs(dt) < 1:
                continue
            vx = (pts[b, 1] - pts[a, 1]) / dt
            vy = (pts[b, 2] - pts[a, 2]) / dt
            if abs(vx) > 6 or abs(vy) > 6:
                continue
            px = pts[a, 1] + vx * (pts[idx, 0] - pts[a, 0])
            py = pts[a, 2] + vy * (pts[idx, 0] - pts[a, 0])
            inl = idx[(np.abs(px - pts[idx, 1]) <= 3.5) & (np.abs(py - pts[idx, 2]) <= 3.5)]
            if best_inl is None or len(inl) > len(best_inl):
                best_inl = inl
        if best_inl is None or len(best_inl) < 6:
            break
        tt = pts[best_inl, 0]
        A = np.stack([np.ones_like(tt), tt], 1)
        cx, *_ = np.linalg.lstsq(A, pts[best_inl, 1], rcond=None)
        cy, *_ = np.linalg.lstsq(A, pts[best_inl, 2], rcond=None)
        x0, vx, y0, vy = float(cx[0]), float(cx[1]), float(cy[0]), float(cy[1])
        if abs(vx) < 0.05 and abs(vy) < 0.05:
            vx = vy = 0.0
            x0, y0 = float(np.median(pts[best_inl, 1])), float(np.median(pts[best_inl, 2]))
        n_shots = len({shot_of.get(int(t), -1) for t in tt})
        ta, tb = int(tt.min()), int(tt.max())
        if vx != 0.0 or vy != 0.0:
            def inside(t: int) -> bool:
                x, y = x0 + vx * t, y0 + vy * t
                return x > -0.6 * tw and y > -0.6 * th and x < w - 0.4 * tw and y < h - 0.4 * th

            while ta > 0 and inside(ta - 1):
                ta -= 1
            while tb < n_frames - 1 and inside(tb + 1):
                tb += 1
        else:
            ta, tb = max(0, ta - 45), min(n_frames - 1, tb + 45)
        segs.append(SpriteSeg(ta, tb, x0, y0, vx, vy, int(len(best_inl)), n_shots, flipped=flipped))
        remaining[best_inl] = False
    return segs


def _overlap_seg(ta: int, tb: int, x0: float, y0: float, vx: float, vy: float, existing: list[SpriteSeg]) -> bool:
    tm = 0.5 * (ta + tb)
    xm, ym = x0 + vx * tm, y0 + vy * tm
    for q in existing:
        if q.t1 < ta or q.t0 > tb:
            continue
        qx, qy = q.pos(int(tm))
        if abs(qx - xm) < 16.0 and abs(qy - ym) < 16.0:
            return True
    return False


def _cluster_velocity_passes(
    scan: list[tuple[int, float, int, int]], vx: float, vy: float, existing: list[SpriteSeg],
    shot_of: dict[int, int], w: int, h: int, tw: int, th: int, n_frames: int,
    *, flipped: bool, low_thr: float = 0.18,
) -> list[SpriteSeg]:
    cand = [
        (t, x - vx * t, y - vy * t)
        for t, v, x, y in scan
        if v >= low_thr and not any(q.t0 <= t <= q.t1 and q.flipped == flipped for q in existing)
    ]
    if len(cand) < 8:
        return []
    arr = np.array(cand)
    used = np.zeros(len(arr), bool)
    out: list[SpriteSeg] = []
    for i in np.argsort(arr[:, 0]):
        if used[i]:
            continue
        near = (~used) & (np.abs(arr[:, 1] - arr[i, 1]) <= 4.0) & (np.abs(arr[:, 2] - arr[i, 2]) <= 4.0)
        idx = np.nonzero(near)[0]
        if len(idx) < 8 or arr[idx, 0].max() - arr[idx, 0].min() < 30:
            continue
        used[idx] = True
        x0, y0 = float(np.median(arr[idx, 1])), float(np.median(arr[idx, 2]))
        ta, tb = int(arr[idx, 0].min()), int(arr[idx, 0].max())

        def inside(t: int) -> bool:
            x, y = x0 + vx * t, y0 + vy * t
            return x > -0.6 * tw and y > -0.6 * th and x < w - 0.4 * tw and y < h - 0.4 * th

        while ta > 0 and inside(ta - 1):
            ta -= 1
        while tb < n_frames - 1 and inside(tb + 1):
            tb += 1
        if _overlap_seg(ta, tb, x0, y0, vx, vy, existing + out):
            continue
        n_shots = len({shot_of.get(int(t), -1) for t in arr[idx, 0]})
        out.append(SpriteSeg(ta, tb, x0, y0, vx, vy, int(len(idx)), n_shots, flipped=flipped))
    return out


def _velocity_locked_passes(
    scan_fwd: list[tuple[int, float, int, int]],
    scan_mir: list[tuple[int, float, int, int]],
    segs: list[SpriteSeg],
    shot_of: dict[int, int], w: int, h: int, tw: int, th: int, n_frames: int, low_thr: float = 0.18,
) -> list[SpriteSeg]:
    """Re-find weak passes (either orientation, and ±vx) by clustering motion-model intercepts."""
    out: list[SpriteSeg] = []
    vel_set: list[tuple[float, float]] = []
    for s in segs:
        if s.vx == 0.0 and s.vy == 0.0:
            continue
        for cand_v in ((s.vx, s.vy), (-s.vx, s.vy)):
            if not any(abs(cand_v[0] - a) < 0.05 and abs(cand_v[1] - b) < 0.05 for a, b in vel_set):
                vel_set.append(cand_v)
    for vx, vy in vel_set:
        for flipped, scan in ((False, scan_fwd), (True, scan_mir)):
            found = _cluster_velocity_passes(
                scan, vx, vy, segs + out, shot_of, w, h, tw, th, n_frames, flipped=flipped, low_thr=low_thr,
            )
            out.extend(found)
    return out


def _stroke_mask(
    video: Path, info: VideoInfo, anchors: list[tuple[int, float, int, int]], tw: int, th: int
) -> tuple[np.ndarray, np.ndarray]:
    """Median-stack the best anchors -> tight deviation-from-background stroke mask (dilated 3x3)."""
    best = sorted(anchors, key=lambda a: -a[1])[:60]
    want = {a[0]: a for a in best}
    crops = []
    pad = 6
    for t, fr in iter_frames(video, info, stop=max(want)):
        if t not in want:
            continue
        _, _, x, y = want[t]
        x1, y1 = x - pad, y - pad
        if x1 < 0 or y1 < 0 or x1 + tw + 2 * pad > info.width or y1 + th + 2 * pad > info.height:
            continue
        crops.append(fr[y1 : y1 + th + 2 * pad, x1 : x1 + tw + 2 * pad].astype(np.float32))
    stack = np.stack(crops, 0)
    tpl = np.median(stack, 0).astype(np.uint8)
    g = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ring = np.concatenate([g[:3].ravel(), g[-3:].ravel(), g[:, :3].ravel(), g[:, -3:].ravel()])
    dev = np.abs(g - float(np.median(ring)))
    core = (dev > 6.5).astype(np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.dilate(core * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return mask[pad:-pad, pad:-pad], cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)[pad:-pad, pad:-pad]


def _load_or_scan_dual(
    video: Path, info: VideoInfo, tpl: np.ndarray, scan_cache: Path | None
) -> tuple[list[tuple[int, float, int, int]], list[tuple[int, float, int, int]]]:
    import json

    if scan_cache is not None and scan_cache.exists():
        data = json.loads(scan_cache.read_text())
        if isinstance(data, dict) and "fwd" in data and "mir" in data:
            return [tuple(a) for a in data["fwd"]], [tuple(a) for a in data["mir"]]
    scan_f, scan_m = _scan_template_dual(video, info, tpl)
    if scan_cache is not None:
        scan_cache.write_text(json.dumps({"fwd": scan_f, "mir": scan_m}))
    return scan_f, scan_m


def lock_sprite(
    video: Path,
    info: VideoInfo,
    seed_frame: np.ndarray,
    seed_box: tuple[int, int, int, int],
    shot_of: dict[int, int],
    name: str,
    *,
    anchor_thr: float = 0.45,
    scan_cache: Path | None = None,
) -> LockedSprite | None:
    x1, y1, x2, y2 = seed_box
    pad = 4
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(info.width, x2 + pad), min(info.height, y2 + pad)
    tpl = cv2.cvtColor(seed_frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    th, tw = tpl.shape
    scan_fwd, scan_mir = _load_or_scan_dual(video, info, tpl, scan_cache)
    anc_fwd = [a for a in scan_fwd if a[1] >= anchor_thr]
    anc_mir = [a for a in scan_mir if a[1] >= anchor_thr]
    if len(anc_fwd) < 6 and len(anc_mir) < 6:
        return None
    n_frames = len(scan_fwd)
    segs = _fit_segments(anc_fwd, shot_of, info.width, info.height, tw, th, n_frames, flipped=False)
    segs += _fit_segments(anc_mir, shot_of, info.width, info.height, tw, th, n_frames, flipped=True)
    segs += _velocity_locked_passes(scan_fwd, scan_mir, segs, shot_of, info.width, info.height, tw, th, n_frames)
    segs = [s for s in segs if s.n_anchor >= 8 and (s.n_shots >= 2 or (s.vx != 0.0 or s.vy != 0.0))]
    if not segs:
        return None
    # Canonicalize LockedSprite.tpl_gray & .mask to the orientation of the FIRST/strongest anchor set
    # Note: seed frame 2970 is mirrored, so `scan_fwd` matches mirrored passes (2731, 931) and
    # `scan_mir` matches forward passes (31, 1831, 3631) — keep `tpl_med` in the `best_anc` frame orientation
    # and flip `mask` only when a segment's `flipped` differs from `use_mir`!
    use_mir = len(anc_mir) > len(anc_fwd)
    best_anc = anc_mir if use_mir else anc_fwd
    mask, tpl_med = _stroke_mask(video, info, best_anc, tw, th)
    if use_mir:
        mask = cv2.flip(mask, 1)
        tpl_med = cv2.flip(tpl_med, 1)
    return LockedSprite(name, tpl_med, mask, segs, anc_fwd + anc_mir)


def sprite_masks_for_frame(sp: LockedSprite, t: int, h: int, w: int) -> np.ndarray | None:
    """Full-frame uint8 mask for sprite at frame t (sub-pixel position -> union of the 2x2 integer taps)."""
    out = None
    th, tw = sp.mask.shape
    # Refine exact (dx, dy) between fwd & mir templates? No: the tight median crop matches both,
    # and we keep a compact 5x5 dilation so sub-pixel drift never leaves an outline rim.
    cur_dil = cv2.dilate(sp.mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    for s in sp.segs:
        if not (s.t0 <= t <= s.t1):
            continue
        cur_mask = cv2.flip(cur_dil, 1) if s.flipped else cur_dil
        fx, fy = s.pos(t)
        if out is None:
            out = np.zeros((h, w), np.uint8)
        for ix in {int(np.floor(fx)), int(np.ceil(fx))}:
            for iy in {int(np.floor(fy)), int(np.ceil(fy))}:
                x1, y1 = max(0, ix), max(0, iy)
                x2, y2 = min(w, ix + tw), min(h, iy + th)
                if x2 <= x1 or y2 <= y1:
                    continue
                sub = cur_mask[y1 - iy : y2 - iy, x1 - ix : x2 - ix]
                out[y1:y2, x1:x2] = np.maximum(out[y1:y2, x1:x2], sub)
    return out
