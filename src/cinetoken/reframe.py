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


def _pieces(tl: Timeline) -> list[Piece]:
    out, seen = [], set()
    for v in tl.vsegs:
        for layer in (v.layer, v.layer_a):
            if layer is None or "matte" in layer.cam or "cinema_box" in layer.cam or "facecam" in layer.cam.split("+"):  # keep full widescreen framing inside matte/cinema_box
                continue
            for p in list(layer.pieces) + list(layer.pieces2):
                if id(p) not in seen and p.kind in ("video", "still", "parallax") and p.path:
                    seen.add(id(p))
                    out.append(p)
    return out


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


def reframe_vertical(tl: Timeline, ingest: Ingest, cache: Path, log=print) -> int:
    """Rewrite the crop of every film piece in a vertical timeline. Returns how many shots moved off centre."""
    if tl.width >= tl.height:
        return 0
    from .thumbpick import _grab, detect

    pieces = _pieces(tl)
    jobs = {}
    for p in pieces:
        base = _base(p, ingest)
        if base is None or base[0] / base[1] <= WINDOW_ASPECT + 0.01:
            continue
        t = p.src_in if p.kind != "video" else p.src_in + p.dur / 2
        key = hashlib.sha256(repr((p.path, Path(p.path).stat().st_mtime_ns, round(t, 2), base)).encode()).hexdigest()[:20]
        jobs.setdefault(key, (p.path, t, base, []))[3].append(p)
    if not jobs:
        return 0
    d = cache / "reframe"
    d.mkdir(parents=True, exist_ok=True)
    known = {k: json.loads((d / f"{k}.json").read_text()) for k in jobs if (d / f"{k}.json").exists()}
    todo = [k for k in jobs if k not in known]
    if todo:
        with ThreadPoolExecutor(6) as ex:
            grabbed = dict(zip(todo, ex.map(lambda k: _grab(jobs[k][0], jobs[k][1], d / f"{k}.jpg", jobs[k][2]), todo)))
        found = detect([g for g in grabbed.values() if g])
        if found is None:
            log("  reframe: no face detector (macOS Vision, or run ct setup for the OpenCV model): 9:16 shots keep the centre crop")
            return 0
        for k, g in grabbed.items():
            faces = found.get(str(g), []) if g else []
            fc = None
            if faces:
                f = max(faces, key=lambda b: b[2] * b[3] * (0.5 + b[4]))
                fc = f[0] + f[2] / 2
            known[k] = {"fc": fc}
            (d / f"{k}.json").write_text(json.dumps(known[k]))
            if g:
                g.unlink(missing_ok=True)
    moved = 0
    for k, (_, _, base, ps) in jobs.items():
        fc = known[k].get("fc")
        if fc is None or abs(fc - 0.5) < CENTRE_DEADBAND:
            continue
        w, h, x, y = window(base, fc)
        for p in ps:
            p.crop = f"{w}:{h}:{x}:{y}"
            p.aspect = w / h
        moved += 1
    log(f"  reframe: {moved}/{len(jobs)} vertical shots re-centred on a face")
    return moved
