"""Face-aware 9:16 framing: a vertical cut of a 4:3 / 16:9 film keeps the speaker in frame.

Found by eye on the first auto-drafted Short (2026-12-06): the plain centre crop showed the sofa while Harry, the man
speaking the line, sat cut off at the edge. Both render paths (2D ffmpeg and the 3D stage) apply a piece's `crop`
(active picture) first, so this narrows that crop to a 3:4 window centred on the largest face before rendering; the
canvas' own centre crop and the 3D camera then land on the face. `crop` is part of every cache key, so a reframed
shot re-renders and an unchanged one stays cached. Faces come from thumbpick's Vision detector (macOS); without it
the centre crop stays and the build says so once.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .model import Ingest
from .timeline import Piece, Timeline

WINDOW_ASPECT = 3 / 4  # portrait window: wider than 9:16 so 3D moves and pushes keep some room
CENTRE_DEADBAND = 0.08  # a face this close to the middle already reads: leave the shot alone
TRACK_MOVE_MIN = 0.08  # horizontal travel (share of width) before engaging smooth pan tracking
MAX_PAN_SPEED = 0.22  # max horizontal pan speed (share of width per second)


def _piece_layers(tl: Timeline) -> list[tuple[Piece, object]]:
    out, seen = [], set()
    for v in tl.vsegs:
        for layer in (v.layer, v.layer_a):
            if layer is None or "matte" in layer.cam or "cinema_box" in layer.cam or {"facecam", "gamebox"} & set(layer.cam.split("+")):  # keep full widescreen framing inside matte/cinema_box
                continue
            for p in list(layer.pieces) + list(layer.pieces2):
                if id(p) not in seen and p.kind in ("video", "still", "parallax") and p.path:
                    seen.add(id(p))
                    out.append((p, layer))
    return out


def _pieces(tl: Timeline) -> list[Piece]:
    return [p for p, _ in _piece_layers(tl)]


def _base(p: Piece, ingest: Ingest) -> tuple[int, int, int, int] | None:
    if p.crop:
        w, h, x, y = (int(float(v)) for v in p.crop.split(":")[:4])
        return w, h, x, y
    m = ingest.media_by_id().get(p.media)
    if m and m.width and m.height:
        return m.width, m.height, 0, 0
    return None


def window(base: tuple[int, int, int, int], fc: float) -> tuple[int, int, int, int]:
    """The 3:4 window (w, h, x, y) inside the active picture whose centre is the face centre fc (0-1), clamped."""
    w, h, x, y = base
    nw = min(w, int(h * WINDOW_ASPECT) // 2 * 2)
    nx = int(round(x + fc * w - nw / 2))
    nx = max(x, min(x + w - nw, nx))
    return nw, h, nx // 2 * 2, y


def smooth_track_endpoints(samples: list[float | None], dur: float) -> tuple[float | None, float | None]:
    """Filter face-center outliers and clamp pan velocity to MAX_PAN_SPEED (share of width / sec)."""
    pts = [float(s) for s in samples if s is not None]
    if not pts:
        return None, None
    sorted_pts = sorted(pts)
    med = sorted_pts[len(sorted_pts) // 2]
    if len(pts) >= 3:
        inliers = [v for v in pts if abs(v - med) <= 0.35]
        if inliers:
            pts = inliers
    if len(pts) == 1:
        return pts[0], pts[0]
    half = max(1, len(pts) // 2)
    fc0 = sum(pts[:half]) / half
    fc1 = sum(pts[-half:]) / half
    max_delta = MAX_PAN_SPEED * max(dur, 0.5)
    delta = fc1 - fc0
    if abs(delta) > max_delta:
        mid = 0.5 * (fc0 + fc1)
        sign = 1.0 if delta >= 0 else -1.0
        fc0 = max(0.0, min(1.0, mid - 0.5 * sign * max_delta))
        fc1 = max(0.0, min(1.0, mid + 0.5 * sign * max_delta))
    return round(fc0, 4), round(fc1, 4)


def tracking_crop(base: tuple[int, int, int, int], fc0: float, fc1: float) -> tuple[tuple[int, int, int, int], tuple[float, float]]:
    """Compute a wider enclosing crop and normalized (u0, u1) pan centres inside its spare margin."""
    w, h, x, y = base
    w0 = window(base, fc0)
    w1 = window(base, fc1)
    nw = w0[0]
    cx0 = w0[2] + nw / 2.0
    cx1 = w1[2] + nw / 2.0
    bx1 = max(x, min(w0[2], w1[2]))
    bx2 = min(x + w, max(w0[2] + nw, w1[2] + nw))
    bw = min(w, max(nw + 2, ((bx2 - bx1 + 1) // 2) * 2))
    bx1 = max(x, min(x + w - bw, bx1)) // 2 * 2
    spare = max(1.0, float(bw - nw))
    u0 = max(0.0, min(1.0, (cx0 - nw / 2.0 - bx1) / spare))
    u1 = max(0.0, min(1.0, (cx1 - nw / 2.0 - bx1) / spare))
    return (bw, h, bx1, y), (round(u0, 4), round(u1, 4))


def _sample_times(p: Piece) -> list[float]:
    if p.kind != "video" or p.dur < 1.5:
        t = p.src_in if p.kind != "video" else p.src_in + p.dur / 2
        return [round(t, 2)]
    n = min(5, max(3, int(round(p.dur))))
    lo, hi = p.src_in + 0.12 * p.dur, p.src_in + 0.88 * p.dur
    return [round(lo + (hi - lo) * i / (n - 1), 2) for i in range(n)]


def reframe_vertical(tl: Timeline, ingest: Ingest, cache: Path, log=print) -> int:
    """Rewrite crops (and smooth track_x pans) for vertical timelines. Returns how many shots moved off centre."""
    if tl.width >= tl.height:
        return 0
    from .thumbpick import _grab, detect

    jobs: dict[str, tuple[str, list[float], float, tuple[int, int, int, int], list[tuple[Piece, object]]]] = {}
    for p, layer in _piece_layers(tl):
        base = _base(p, ingest)
        if base is None or base[0] / base[1] <= WINDOW_ASPECT + 0.01:
            continue
        ts = _sample_times(p)
        key = hashlib.sha256(
            repr(("reframe_track_v1", p.path, Path(p.path).stat().st_mtime_ns, ts, base)).encode()
        ).hexdigest()[:20]
        jobs.setdefault(key, (p.path, ts, p.dur, base, []))[4].append((p, layer))
    if not jobs:
        return 0
    d = cache / "reframe"
    d.mkdir(parents=True, exist_ok=True)
    known = {k: json.loads((d / f"{k}.json").read_text()) for k in jobs if (d / f"{k}.json").exists()}
    todo = [k for k in jobs if k not in known]
    if todo:
        req: list[tuple[str, int, str, float, tuple[int, int, int, int]]] = []
        for k in todo:
            path, ts, _dur, base, _ = jobs[k]
            for i, t in enumerate(ts):
                req.append((k, i, path, t, base))
        with ThreadPoolExecutor(6) as ex:
            paths = list(ex.map(lambda r: _grab(r[2], r[3], d / f"{r[0]}_{r[1]}.jpg", r[4]), req))
        found = detect([g for g in paths if g])
        if found is None:
            for g in paths:
                if g:
                    g.unlink(missing_ok=True)
            log("  reframe: no face detector (macOS Vision, or run ct setup for the OpenCV model): 9:16 shots keep the centre crop")
            return 0
        per_key: dict[str, list[float | None]] = {k: [None] * len(jobs[k][1]) for k in todo}
        for (k, i, *_), g in zip(req, paths):
            faces = found.get(str(g), []) if g else []
            if faces:
                f = max(faces, key=lambda b: b[2] * b[3] * (0.5 + b[4]))
                per_key[k][i] = f[0] + f[2] / 2
            if g:
                g.unlink(missing_ok=True)
        for k in todo:
            fc0, fc1 = smooth_track_endpoints(per_key[k], jobs[k][2])
            known[k] = {"fc0": fc0, "fc1": fc1}
            (d / f"{k}.json").write_text(json.dumps(known[k]))
    moved = 0
    for k, (_, _, _, base, pairs) in jobs.items():
        data = known[k]
        fc0 = data.get("fc0", data.get("fc"))
        fc1 = data.get("fc1", fc0)
        if fc0 is None or fc1 is None:
            continue
        if abs(fc1 - fc0) >= TRACK_MOVE_MIN:
            (bw, bh, bx, by), u_pair = tracking_crop(base, fc0, fc1)
            for p, layer in pairs:
                p.crop = f"{bw}:{bh}:{bx}:{by}"
                p.aspect = bw / bh
                if hasattr(layer, "track_x"):
                    layer.track_x = u_pair
            moved += 1
        elif abs(0.5 * (fc0 + fc1) - 0.5) >= CENTRE_DEADBAND:
            w, h, x, y = window(base, 0.5 * (fc0 + fc1))
            for p, _ in pairs:
                p.crop = f"{w}:{h}:{x}:{y}"
                p.aspect = w / h
            moved += 1
    log(f"  reframe: {moved}/{len(jobs)} vertical shots re-centred/tracked on a face")
    return moved
