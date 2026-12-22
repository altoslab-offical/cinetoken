"""M1 — bumper fly-in orb trajectory tracker (flow-compensated residual x colour x shape x track).

Why not `|I - med_bg|`: a temporal median breaks on head turns / camera moves (false positives on
faces) and HSV gates miss the translucent fade-in frames. Here the reference for frame t is the
median of DIS-flow-warped neighbours, so anything that follows scene motion (orange phone case,
clothes) has ~0 residual; only an object that moves *against* the dense flow survives. A candidate
must additionally (a) be orb-coloured, (b) be compact, and (c) belong to a >=3-detection track whose
end connects to a detected centre-bumper onset. Fade frames are recovered by trajectory
extrapolation with a lowered threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from vidclean.probe import VideoInfo
from vidclean.v4.io import read_frames, shot_cut_flags

SCALE = 0.5


@dataclass
class OrbDet:
    t: int
    cx: float  # full-res
    cy: float
    r: float
    strength: float
    weak: bool = False
    pix: np.ndarray | None = None  # full-res bool mask of the CC (optional)


@dataclass
class OrbTrack:
    dets: list[OrbDet] = field(default_factory=list)

    @property
    def t0(self) -> int:
        return self.dets[0].t

    @property
    def t1(self) -> int:
        return self.dets[-1].t

    def path_len(self) -> float:
        return float(sum(np.hypot(b.cx - a.cx, b.cy - a.cy) for a, b in zip(self.dets, self.dets[1:])))


def _warp_to(g_t: np.ndarray, g_s: np.ndarray, img_s: np.ndarray, dis: cv2.DISOpticalFlow) -> np.ndarray:
    fl = dis.calc(g_t, g_s, None)
    h, w = g_t.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img_s, gx + fl[:, :, 0], gy + fl[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _orb_colour(hsv: np.ndarray, s_min: int = 110, v_min: int = 140) -> np.ndarray:
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return (h >= 8) & (h <= 34) & (s >= s_min) & (v >= v_min)


def _leaf_colour(hsv: np.ndarray) -> np.ndarray:
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    return (h >= 35) & (h <= 85) & (s >= 100) & (v >= 90)


def compute_residuals(
    small: dict[int, np.ndarray], cuts: set[int], offsets: tuple[int, ...] = (-10, -5, 5, 10)
) -> dict[int, np.ndarray]:
    """Per-frame max-channel |I_t - median(flow-warped neighbours)| at SCALE resolution."""
    idxs = sorted(small)
    shot_id: dict[int, int] = {}
    sid = 0
    for i in idxs:
        if i in cuts:
            sid += 1
        shot_id[i] = sid
    gray = {i: cv2.cvtColor(small[i], cv2.COLOR_BGR2GRAY) for i in idxs}
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    out: dict[int, np.ndarray] = {}
    for t in idxs:
        refs = []
        for k in offsets:
            s = t + k
            if s in small and shot_id[s] == shot_id[t]:
                refs.append(_warp_to(gray[t], gray[s], small[s], dis).astype(np.float32))
        if len(refs) < 2:
            # fall back to the nearest same-shot frames available
            for k in (-2, 2, -12, 12):
                s = t + k
                if s in small and shot_id[s] == shot_id[t]:
                    refs.append(_warp_to(gray[t], gray[s], small[s], dis).astype(np.float32))
            if len(refs) < 2:
                continue
        ref = np.median(np.stack(refs, 0), 0)
        out[t] = np.max(np.abs(small[t].astype(np.float32) - ref), axis=2)
    return out


def detect_candidates(small: dict[int, np.ndarray], resid: dict[int, np.ndarray]) -> list[OrbDet]:
    dets: list[OrbDet] = []
    k2 = np.ones((2, 2), np.uint8)
    for t, r in resid.items():
        hsv = cv2.cvtColor(small[t], cv2.COLOR_BGR2HSV)
        col = _orb_colour(hsv)
        leaf = _leaf_colour(hsv)
        cand = ((r >= 28.0) & (col | leaf)).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k2)
        n, lbl, st, cen = cv2.connectedComponentsWithStats(cand, connectivity=8)
        for j in range(1, n):
            area = int(st[j, cv2.CC_STAT_AREA])
            bw, bh = int(st[j, cv2.CC_STAT_WIDTH]), int(st[j, cv2.CC_STAT_HEIGHT])
            if not (10 <= area <= 900) or max(bw, bh) / max(1, min(bw, bh)) > 3.2:
                continue
            m = lbl == j
            if float(col[m].mean()) < 0.45 or float(r[m].mean()) < 36.0:
                continue
            fill = area / float(bw * bh)
            if fill < 0.35:
                continue
            req = float(np.sqrt(area / np.pi))
            dets.append(OrbDet(t, float(cen[j][0]) / SCALE, float(cen[j][1]) / SCALE, req / SCALE, float(r[m].mean())))
    return dets


def link_tracks(dets: list[OrbDet], max_jump: float = 190.0, max_gap: int = 2) -> list[OrbTrack]:
    by_t: dict[int, list[OrbDet]] = {}
    for d in dets:
        by_t.setdefault(d.t, []).append(d)
    tracks: list[OrbTrack] = []
    for t in sorted(by_t):
        for d in sorted(by_t[t], key=lambda q: -q.strength):
            best, best_d = None, max_jump
            for tr in tracks:
                last = tr.dets[-1]
                if not (1 <= t - last.t <= max_gap + 1):
                    continue
                dist = float(np.hypot(d.cx - last.cx, d.cy - last.cy))
                if dist < best_d:
                    best, best_d = tr, dist
            if best is not None and best.dets[-1].t != t:
                best.dets.append(d)
            else:
                tracks.append(OrbTrack([d]))
    return tracks


def _extend_weak(tr: OrbTrack, small: dict[int, np.ndarray], resid: dict[int, np.ndarray], direction: int, max_ext: int = 16) -> None:
    for _ in range(max_ext):
        ref = tr.dets[0] if direction < 0 else tr.dets[-1]
        nb = tr.dets[1] if direction < 0 and len(tr.dets) > 1 else (tr.dets[-2] if len(tr.dets) > 1 else ref)
        dt = max(1, abs(ref.t - nb.t))
        vx = (ref.cx - nb.cx) / dt
        vy = (ref.cy - nb.cy) / dt
        t = ref.t + direction
        if t not in resid:
            return
        px, py = ref.cx + vx, ref.cy + vy
        r = resid[t]
        hh, ww = r.shape
        rad = max(6.0, 2.6 * ref.r * SCALE)
        sx, sy = px * SCALE, py * SCALE
        x1, y1 = int(max(0, sx - rad)), int(max(0, sy - rad))
        x2, y2 = int(min(ww, sx + rad + 1)), int(min(hh, sy + rad + 1))
        if x2 <= x1 or y2 <= y1:
            return
        hsv = cv2.cvtColor(small[t][y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        roi_r = r[y1:y2, x1:x2]
        warm = (hsv[:, :, 0] >= 6) & (hsv[:, :, 0] <= 40) & (hsv[:, :, 1] >= 40)
        m = (roi_r >= 9.0) & warm
        if direction < 0:
            yy, xx = np.indices(roi_r.shape)
            near = np.hypot(xx - (sx - x1), yy - (sy - y1)) <= 2.4 * ref.r * SCALE
            m = m | ((roi_r >= 12.0) & (hsv[:, :, 2] >= 60) & near)
        if int(m.sum()) < 5:
            return
        ys, xs = np.nonzero(m)
        d = OrbDet(t, (x1 + float(xs.mean())) / SCALE, (y1 + float(ys.mean())) / SCALE, ref.r, float(roi_r[m].mean()), weak=True)
        if direction < 0:
            tr.dets.insert(0, d)
        else:
            tr.dets.append(d)


def _fill_track_gaps(tr: OrbTrack) -> None:
    """Make tr.dets contiguous step=1 by linearly interpolating missing internal frames."""
    by_t: dict[int, OrbDet] = {}
    for d in tr.dets:
        if d.t not in by_t or d.strength > by_t[d.t].strength:
            by_t[d.t] = d
    pts = [by_t[t] for t in sorted(by_t)]
    if len(pts) < 2:
        tr.dets = pts
        return
    filled: list[OrbDet] = []
    for a, b in zip(pts, pts[1:]):
        filled.append(a)
        gap = b.t - a.t
        for step in range(1, gap):
            w = step / float(gap)
            filled.append(
                OrbDet(
                    a.t + step,
                    a.cx + (b.cx - a.cx) * w,
                    a.cy + (b.cy - a.cy) * w,
                    a.r + (b.r - a.r) * w,
                    0.0,
                    weak=True,
                )
            )
    filled.append(pts[-1])
    tr.dets = filled


def _recenter_orb(d: OrbDet, img: np.ndarray | None, R: float, mult: float = 1.8) -> None:
    if img is None:
        return
    hh, ww = img.shape[:2]
    rad = mult * R * SCALE
    sx, sy = d.cx * SCALE, d.cy * SCALE
    x1, y1 = int(max(0, sx - rad)), int(max(0, sy - rad))
    x2, y2 = int(min(ww, sx + rad + 1)), int(min(hh, sy + rad + 1))
    if x2 <= x1 or y2 <= y1:
        return
    hsv = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    col = _orb_colour(hsv, s_min=90, v_min=120)
    if int(col.sum()) >= max(6, int(0.20 * np.pi * (R * SCALE) ** 2)):
        ys, xs = np.nonzero(col)
        d.cx, d.cy = (x1 + float(xs.mean())) / SCALE, (y1 + float(ys.mean())) / SCALE


def _regularize(tr: OrbTrack, small: dict[int, np.ndarray], guard: int = 2) -> None:
    """Constant orb radius (p80 of pre-swirl strong dets, clamped >= 21px so leaf & rim are never clipped),
    contiguous step=1 gap fill, colour-centroid re-centring, and fade-in/out guard frames."""
    _fill_track_gaps(tr)
    # Exclude tail swirl debris (keep the first 25 frames of strong detections, or all if shorter)
    strong_all = [d.r for d in tr.dets if not d.weak]
    head = strong_all[:25] if len(strong_all) > 25 else strong_all
    R_raw = float(np.percentile(head, 80)) if head else float(np.percentile([d.r for d in tr.dets], 80))
    R = max(21.0, min(32.0, R_raw))
    for d in tr.dets:
        d.r = R
        _recenter_orb(d, small.get(d.t), R, mult=1.8)
    for direction in (-1, 1):
        for _ in range(guard):
            ref = tr.dets[0] if direction < 0 else tr.dets[-1]
            nb = (tr.dets[1] if direction < 0 else tr.dets[-2]) if len(tr.dets) > 1 else ref
            dt = max(1, abs(ref.t - nb.t))
            t = ref.t + direction
            if t not in small:
                break
            d = OrbDet(t, ref.cx + (ref.cx - nb.cx) / dt, ref.cy + (ref.cy - nb.cy) / dt, R, 0.0, weak=True)
            if direction < 0:
                tr.dets.insert(0, d)
            else:
                tr.dets.append(d)


def _unify_across_occurrences(
    kept: list[OrbTrack], bumper_windows: list[tuple[int, int]], small: dict[int, np.ndarray],
    *, look_back: int = 100, look_ahead: int = 40, lock_dist: float = 15.0,
) -> list[OrbTrack]:
    """Pool phase-locked fly-in tracks across occurrences so skin-colour apexes & grey fade-ins never leak."""
    if len(bumper_windows) < 2 or len(kept) < 2:
        return kept
    by_win: dict[int, OrbTrack] = {}
    for tr in kept:
        best_k, best_gap = None, 10**9
        for k, (a, _) in enumerate(bumper_windows):
            if a - look_back <= tr.t0 <= a - 3 and a - 45 <= tr.t1 <= a + look_ahead:
                gap = abs(tr.t1 - a)
                if gap < best_gap:
                    best_k, best_gap = k, gap
        if best_k is not None and (best_k not in by_win or len(tr.dets) > len(by_win[best_k].dets)):
            by_win[best_k] = tr
    if len(by_win) < 2:
        return kept
    rel_strong: dict[int, list[tuple[float, float]]] = {}
    rel_weak: dict[int, list[tuple[float, float]]] = {}
    for k, tr in by_win.items():
        a_k = bumper_windows[k][0]
        for d in tr.dets:
            dt = d.t - a_k
            bucket = rel_weak if d.weak else rel_strong
            bucket.setdefault(dt, []).append((d.cx, d.cy))
    dists = []
    for pts in rel_strong.values():
        if len(pts) >= 2:
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    dists.append(float(np.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])))
    if len(dists) < 5 or float(np.median(dists)) > lock_dist:
        return kept
    all_dts = sorted(set(rel_strong) | set(rel_weak))
    min_dt, max_dt = all_dts[0], min(12, all_dts[-1])
    if max_dt < min_dt:
        return kept
    all_r = [d.r for tr in by_win.values() for d in tr.dets]
    R = max(21.0, min(32.0, float(np.median(all_r))))
    proto = OrbTrack()
    for dt in range(min_dt, max_dt + 1):
        if dt in rel_strong:
            cx = float(np.median([p[0] for p in rel_strong[dt]]))
            cy = float(np.median([p[1] for p in rel_strong[dt]]))
            proto.dets.append(OrbDet(dt, cx, cy, R, 50.0, weak=False))
        elif dt in rel_weak:
            cx = float(np.median([p[0] for p in rel_weak[dt]]))
            cy = float(np.median([p[1] for p in rel_weak[dt]]))
            proto.dets.append(OrbDet(dt, cx, cy, R, 0.0, weak=True))
    _fill_track_gaps(proto)
    unified: list[OrbTrack] = []
    for a_k, _ in bumper_windows:
        dets_k: list[OrbDet] = []
        for pd in proto.dets:
            t_abs = a_k + pd.t
            if t_abs not in small:
                continue
            d = OrbDet(t_abs, pd.cx, pd.cy, R, pd.strength, weak=pd.weak)
            _recenter_orb(d, small.get(t_abs), R, mult=1.4)
            dets_k.append(d)
        if dets_k:
            unified.append(OrbTrack(dets_k))
    return unified if unified else kept


def detect_orb_tracks(
    video: Path,
    info: VideoInfo,
    bumper_windows: list[tuple[int, int]],
    *,
    look_back: int = 100,
    look_ahead: int = 40,
) -> tuple[list[OrbTrack], dict]:
    """Return orb tracks linked to each bumper onset + diagnostics."""
    total = int(round(info.duration * (info.fps or 30.0)))
    wanted: set[int] = set()
    for a, _ in bumper_windows:
        wanted.update(range(max(0, a - look_back - 8), min(total, a + look_ahead + 8)))
    full = read_frames(video, info, wanted)
    small = {i: cv2.resize(f, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA) for i, f in full.items()}
    cuts = shot_cut_flags(full)
    del full
    resid = compute_residuals(small, cuts)
    dets = detect_candidates(small, resid)
    tracks = link_tracks(dets)
    kept: list[OrbTrack] = []
    for tr in tracks:
        if len(tr.dets) < 3 or tr.path_len() < 40.0:
            continue
        # Fly-in orb: starts BEFORE the bumper onset (swirl particles inside the bumper are owned by
        # bumper.py), ends near the onset, and moves fast against the scene flow (not a static prop).
        if not any(a - look_back <= tr.t0 <= a - 3 and a - 45 <= tr.t1 <= a + look_ahead for a, _ in bumper_windows):
            continue
        steps = [np.hypot(b.cx - p.cx, b.cy - p.cy) / max(1, b.t - p.t) for p, b in zip(tr.dets, tr.dets[1:])]
        if float(np.median(steps)) < 4.0:
            continue
        _extend_weak(tr, small, resid, -1)
        _extend_weak(tr, small, resid, +1)
        _regularize(tr, small)
        kept.append(tr)
    kept = _unify_across_occurrences(kept, bumper_windows, small, look_back=look_back, look_ahead=look_ahead)
    diag = {
        "n_candidates": len(dets),
        "n_tracks_raw": len(tracks),
        "tracks": [
            {"t0": tr.t0, "t1": tr.t1, "n": len(tr.dets), "weak": sum(d.weak for d in tr.dets), "path": round(tr.path_len(), 1)}
            for tr in kept
        ],
        "cuts": sorted(cuts),
    }
    return kept, diag


def track_masks(tr: OrbTrack, h: int, w: int, pad_px: float = 7.0, grow: float = 1.3) -> dict[int, np.ndarray]:
    """Full-res uint8 masks: motion-swept capsule (covers blur + leaf) per detection frame."""
    out: dict[int, np.ndarray] = {}
    dets = tr.dets
    for k, d in enumerate(dets):
        prv = dets[k - 1] if k > 0 else d
        nxt = dets[k + 1] if k + 1 < len(dets) else d
        ax = d.cx - 0.5 * (d.cx - prv.cx) / max(1, d.t - prv.t) if prv is not d else d.cx
        ay = d.cy - 0.5 * (d.cy - prv.cy) / max(1, d.t - prv.t) if prv is not d else d.cy
        bx = d.cx + 0.5 * (nxt.cx - d.cx) / max(1, nxt.t - d.t) if nxt is not d else d.cx
        by = d.cy + 0.5 * (nxt.cy - d.cy) / max(1, nxt.t - d.t) if nxt is not d else d.cy
        rad = int(round(d.r * grow + pad_px))
        m = out.get(d.t, np.zeros((h, w), np.uint8))
        cv2.line(m, (int(round(ax)), int(round(ay))), (int(round(bx)), int(round(by))), 255, thickness=2 * rad)
        cv2.circle(m, (int(round(d.cx)), int(round(d.cy))), rad, 255, -1)
        # leaf sits well above the orb centre (up to ~1.5*R); cover both orb & leaf cleanly
        cv2.circle(m, (int(round(d.cx)), int(round(d.cy - 1.15 * d.r))), int(round(0.95 * rad)), 255, -1)
        out[d.t] = m
    return out
