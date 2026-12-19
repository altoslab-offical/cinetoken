"""On-screen action, measured from the picture alone (no transcript, no tokens): which seconds of a gameplay stream
are worth a gameplay-first Short.

Streamers talk during menus and pauses, so speech-ranked picks land on pause screens and the real gameplay (a plane
in a storm) has no talk (2026-12-12, two GTA 6 Shorts pulled). Here every sample is scored on the part of the frame
a 9:16 facecam Short shows (the game band: the centre of the 16:9 frame, render.py `_facecam_graph`), which also
leaves out the streamer's corner webcam and side chat overlays:

motion   mean absolute change between consecutive samples (camera moving, things happening)
change   histogram distance to the previous sample (a new scene)
luma     mean brightness: below DARK_LUMA it is a black/loading frame
sharp    median over an 8x8 grid of the mean absolute Laplacian: below BLUR_SHARP it is a blurred pause background
         or a fade; below REL_BLUR of the span's own sharp level (75th percentile) it is a menu over a blurred game (a weapon wheel: its
         sharp UI boxes lift the frame's mean but not the median; 2026-12-12). Relative, because a flight through
         clouds is soft all the way through and is still gameplay.

A paused game (menu, map at rest, save screen with story text) does not move, so it scores ~0 without having to be
recognised. Known limit (unverified on every stream): a map being scrolled moves and is sharp, so it can score;
the review sheet is the check for that.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

import numpy as np

REGION = (0.24, 0.0, 0.76, 1.0)  # x0, y0, x1, y1 of the 16:9 frame the facecam game band shows
SIZE = (160, 180)  # decoded sample size (w, h) of that region: small, enough for motion and blur
DARK_LUMA = 0.10
BLUR_SHARP = 0.009
REL_BLUR = 0.3
MOTION_FULL = 0.10  # mean abs change (0-1) that counts as full action
FADE_SHARE = 0.7  # change mostly from the whole frame brightening/darkening together: a fade, not action
DISTINCT = 0.4  # thumb structure distance two shots of one Short must exceed (alike chase-cam shots: 0.08-0.19,
                # distinct moments: 1.4-1.6; measured on ng_gp_sunset_muscle vs ng_gp_cash_rush 2026-12-12)
CHANGE_FULL = 0.30


@dataclass
class Sample:
    t: float  # seconds in the source
    motion: float
    change: float
    luma: float
    sharp: float
    rel: float = 1.0  # sharp / the span's 75th-percentile sharp
    fade: float = 0.0  # |brightness change| / motion: near 1 when the frame only brightens or darkens as a whole
    thumb: np.ndarray | None = None  # 10x10 block means: what the picture looks like, for telling shots apart

    @property
    def score(self) -> float:
        """0-1.5: action in this sample, 0 for a dark, blurred or fading frame."""
        if self.luma < DARK_LUMA or self.sharp < BLUR_SHARP or self.rel < REL_BLUR:
            return 0.0
        if self.motion > 0.015 and self.fade > FADE_SHARE:
            return 0.0
        return min(self.motion / MOTION_FULL, 1.0) + 0.5 * min(self.change / CHANGE_FULL, 1.0)


def decode(path: str, a: float, b: float, fps: float = 4.0, region=REGION, size=SIZE, keyframes: bool = False) -> np.ndarray:
    """Gray frames (n, h, w) float32 0-1 of the region from a to b seconds. keyframes: decode only key frames
    (whole-stream scans: a 4-hour VOD in minutes; the sample spacing is then the GOP, ~2 s)."""
    x0, y0, x1, y1 = region
    w, h = size
    crop = f"crop=iw*{x1 - x0:.4f}:ih*{y1 - y0:.4f}:iw*{x0:.4f}:ih*{y0:.4f}"
    vf = f"{crop},scale={w}:{h}:flags=area,format=gray" if keyframes else f"fps={fps},{crop},scale={w}:{h}:flags=area,format=gray"
    args = ["ffmpeg", "-nostdin", "-v", "error"] + (["-skip_frame", "nokey"] if keyframes else []) + \
           ["-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", path, "-vf", vf] + (["-fps_mode", "passthrough"] if keyframes else []) + \
           ["-f", "rawvideo", "-"]
    raw = subprocess.run(args, capture_output=True).stdout
    n = len(raw) // (w * h)
    return np.frombuffer(raw[: n * w * h], dtype=np.uint8).reshape(n, h, w).astype(np.float32) / 255.0


def measure(frames: np.ndarray, times: list[float] | np.ndarray) -> list[Sample]:
    """One Sample per frame; the first frame has no previous one, so it takes the second one's motion."""
    out = []
    for k, f in enumerate(frames):
        lap = np.abs(4 * f[1:-1, 1:-1] - f[:-2, 1:-1] - f[2:, 1:-1] - f[1:-1, :-2] - f[1:-1, 2:])
        h, w = lap.shape[0] // 8 * 8, lap.shape[1] // 8 * 8
        sharp = float(np.median(lap[:h, :w].reshape(8, h // 8, 8, w // 8).mean(axis=(1, 3))))
        if k:
            p = frames[k - 1]
            motion = float(np.abs(f - p).mean())
            ha, _ = np.histogram(f, 32, (0, 1))
            hb, _ = np.histogram(p, 32, (0, 1))
            change = float(np.abs(ha - hb).sum() / (2 * f.size))
        else:
            motion = change = 0.0
        fade = abs(float(f.mean()) - float(frames[k - 1].mean())) / motion if k and motion > 0 else 0.0
        bh, bw = f.shape[0] // 10 * 10, f.shape[1] // 10 * 10
        thumb = f[:bh, :bw].reshape(10, bh // 10, 10, bw // 10).mean(axis=(1, 3)).ravel()
        out.append(Sample(float(times[k]), motion, change, float(f.mean()), sharp, fade=fade, thumb=thumb))
    if len(out) > 1:
        out[0].motion, out[0].change, out[0].fade = out[1].motion, 0.0, out[1].fade
    ref = float(np.percentile([x.sharp for x in out], 75)) if out else 0.0  # the span's usual sharp picture
    for x in out:
        x.rel = x.sharp / ref if ref > 0 else 1.0
    return out


def samples(path: str, a: float, b: float, fps: float = 4.0) -> list[Sample]:
    frames = decode(path, a, b, fps)
    return measure(frames, [a + k / fps for k in range(len(frames))])


def look_distance(a: Sample, b: Sample) -> float:
    """1 - correlation of two samples' mean-removed thumbs: 0 same view, ~1 unrelated, up to 2 inverted."""
    if a.thumb is None or b.thumb is None:
        return 1.0
    x, y = a.thumb - a.thumb.mean(), b.thumb - b.thumb.mean()
    return 1.0 - float((x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-6))


def window_score(ss: list[Sample]) -> float:
    """Mean action of a window, with every dead sample (dark, blurred, frozen) costing extra: a window that is half
    pause screen loses to a steady one with the same peak."""
    if not ss:
        return 0.0
    sc = np.array([s.score for s in ss])
    return float(sc.mean() - 0.5 * (sc < 0.15).mean())


def best_span(ss: list[Sample], lo: float = 10.0, hi: float = 20.0) -> tuple[float, float]:
    """The lo..hi second stretch with the most action: the longest span whose window_score stays within 90 % of the
    best lo-second window's."""
    if not ss:
        raise ValueError("no samples")
    step = ss[1].t - ss[0].t if len(ss) > 1 else 0.25
    n_lo, n_hi = max(1, round(lo / step)), max(1, round(hi / step))
    if len(ss) <= n_lo:
        return ss[0].t, ss[-1].t + step
    best = max(range(len(ss) - n_lo + 1), key=lambda i: window_score(ss[i:i + n_lo]))
    top = window_score(ss[best:best + n_lo])
    i, j = best, best + n_lo
    while j - i < n_hi:  # grow toward the better neighbour while the window stays strong
        cand = [(window_score(ss[i - 1:j]), i - 1, j) if i > 0 else None, (window_score(ss[i:j + 1]), i, j + 1) if j < len(ss) else None]
        cand = [c for c in cand if c]
        if not cand:
            break
        sc, ni, nj = max(cand)
        if sc < 0.9 * top:
            break
        i, j = ni, nj
    while j - i > n_lo and ss[j - 1].score < 0.15:  # growing may have picked up the first dead samples: drop them
        j -= 1
    while j - i > n_lo and ss[i].score < 0.15:
        i += 1
    return ss[i].t, ss[j - 1].t + step


def shots(ss: list[Sample], a: float, b: float, first: float = 2.6, length: float = 4.5, n: int = 4,
          gap: float = 1.5, dead: float = 0.2) -> list[tuple[float, float]]:
    """2-4 separate moments of a..b, in source order, for a Short that cuts instead of riding one take: the
    strongest `length`-s spans (window_score), never closer than `gap` s to each other (so every cut is a visible
    jump), none with more than `dead` of its samples dark/blurred/frozen. The first shot is cut to `first` s
    around its peak: GTA hits cut by ~3 s, misses at ~7 s (market sample 2026-12-12, 12 v 12)."""
    inside = [x for x in ss if a <= x.t < b]
    if len(inside) < 2:
        return []
    step = inside[1].t - inside[0].t
    k = max(1, round(length / step))
    cands = sorted(((window_score(inside[i:i + k]), inside[i].t) for i in range(len(inside) - k + 1)
                    if sum(x.score < 0.15 for x in inside[i:i + k]) <= dead * k), reverse=True)
    by_t = {round(x.t, 3): x for x in inside}

    def mid(t0: float) -> Sample:
        return by_t.get(round(t0 + (k // 2) * step, 3)) or min(inside, key=lambda x: abs(x.t - t0 - length / 2))

    picked: list[tuple[float, float]] = []
    for sc, t0 in cands:
        if len(picked) == n:
            break
        apart = all(t0 + length + gap <= p0 or t0 >= p1 + gap for p0, p1 in picked)
        if apart and all(look_distance(mid(t0), mid(p0)) >= DISTINCT for p0, _ in picked):  # a cut must show
            picked.append((t0, t0 + k * step))
    picked.sort()
    if not picked:
        return []
    if len(picked) < 2 and len(cands) > 1:
        raise ValueError(f"{a:g}-{b:g}: the strong moments all look alike (same view), so cuts between them would not "
                         "show; widen the window or use shots=False")
    for i in range(1, len(picked)):  # vary the later shots' lengths (3 equal 4.5 s shots read as a loop: lint W109)
        q0, q1 = picked[i]
        picked[i] = (q0, q1 - round((i * 0.618) % 1 * 1.2 / step) * step)
    p0, p1 = picked[0]
    part = [x for x in inside if p0 <= x.t < p1]
    m = max(1, round(first / step))
    i = max(range(max(1, len(part) - m + 1)), key=lambda j: window_score(part[j:j + m]))
    s0 = part[i].t if part else p0
    picked[0] = (s0, min(p1, s0 + first))
    return [(round(x, 2), round(y, 2)) for x, y in picked]


def segments(ss: list[Sample], a: float, b: float, beat: tuple[float, float] = (1.5, 2.3), drop: float = 0.15) -> list[tuple[float, float]]:
    """Cut a..b into beats of beat[0]..beat[1] s; a beat that is mostly dead (score < drop) is left out, which jump-cuts
    past a stall. Beat lengths vary with the picture so the cuts never fall on a fixed cycle (lint W114)."""
    inside = [s for s in ss if a <= s.t < b]
    out, t = [], a
    k = 0
    while t < b - 0.6:
        d = beat[0] + (beat[1] - beat[0]) * ((k * 0.618 + (inside[0].motion * 37 if inside else 0)) % 1)
        e = min(b, t + d)
        if b - e < 0.8:  # a sliver left over joins this beat
            e = b
        part = [s for s in inside if t <= s.t < e]
        if not part or np.mean([p.score >= drop for p in part]) >= 0.5:
            s0, e0 = t, e
            while part and part[-1].score < drop and part[-1].t - s0 >= 0.8:  # a kept beat never ends on a menu frame
                e0 = part.pop().t
            while part and part[0].score < drop and e0 - part[0].t >= 0.8:  # ...nor opens on one
                part.pop(0)
                s0 = part[0].t if part else s0
            out.append((round(s0, 2), round(e0, 2)))
        t, k = e, k + 1
    return out
