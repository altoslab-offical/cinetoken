"""Face-aimed camera moves: `punch_face` (static 1.35 cut-in on the main face) and `push_face` (eased push 1.0 ->
1.28 into the main face). The top-creator grammar: re-frame on the reaction instead of a centre zoom.

Before rendering, each shot with a face move gets its face found once (Vision / YuNet, as reframe does) at the
middle of its picture; the move is rewritten to `punch_face:<cx>:<cy>` in canvas coordinates, which the camera
expressions read. No face found: the move stays a centre-biased punch / push. Results are cached per frame.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .model import Ingest
from .timeline import Timeline

FACE_MOVES = ("punch_face", "push_face")
FACE_ALL = FACE_MOVES + ("facecam",)


def _canvas_point(fx: float, fy: float, src_aspect: float, canvas_aspect: float) -> tuple[float, float]:
    """A point of the active picture (0-1) -> the canvas after scale-to-cover + centre crop."""
    if src_aspect > canvas_aspect:  # wider: sides cut
        vis = canvas_aspect / src_aspect
        return (fx - (0.5 - vis / 2)) / vis, fy
    vis = src_aspect / canvas_aspect
    return fx, (fy - (0.5 - vis / 2)) / vis


def aim_faces(tl: Timeline, ingest: Ingest, cache: Path, log=print) -> int:
    from .reframe import _base
    from .thumbpick import _grab, detect

    jobs: dict[str, tuple] = {}
    layers = []
    for v in tl.vsegs:
        for layer in (v.layer, v.layer_a):
            if layer is None:
                continue
            parts = layer.cam.split("+")
            move = "facecam" if "facecam" in parts else parts[0].split(":")[0]
            if move not in FACE_MOVES and move != "facecam":
                continue
            p = next((p for p in layer.pieces if p.kind in ("video", "still") and p.path), None)
            if p is None:
                continue
            base = _base(p, ingest)
            if base is None:
                continue
            t = p.src_in + (p.dur / 2 if p.kind == "video" else 0.0)
            key = hashlib.sha256(repr((p.path, Path(p.path).stat().st_mtime_ns, round(t, 2), base)).encode()).hexdigest()[:20]
            jobs.setdefault(key, (p.path, t, base))
            layers.append((layer, move, key, base[0] / base[1]))
    if not layers:
        return 0
    d = cache / "focus"
    d.mkdir(parents=True, exist_ok=True)
    known = {k: json.loads((d / f"{k}.json").read_text()) for k in jobs if (d / f"{k}.json").exists()}
    todo = [k for k in jobs if k not in known]
    if todo:
        with ThreadPoolExecutor(4) as ex:
            grabbed = dict(zip(todo, ex.map(lambda k: _grab(jobs[k][0], jobs[k][1], d / f"{k}.jpg", jobs[k][2]), todo)))
        found = detect([g for g in grabbed.values() if g])
        if found is None:
            log("  focus: no face detector: punch_face / push_face aim at the upper third")
            found = {}
        for k, g in grabbed.items():
            faces = found.get(str(g), []) if g else []
            fc = None
            if faces:
                f = max(faces, key=lambda b: b[2] * b[3])
                fc = [f[0] + f[2] / 2, f[1] + f[3] * 0.45]  # a little above the box centre: eyes, not chin
            known[k] = {"fc": fc}
            (d / f"{k}.json").write_text(json.dumps(known[k]))
            if g:
                g.unlink(missing_ok=True)
    aimed = 0
    canvas_aspect = tl.width / tl.height
    for layer, move, key, src_aspect in layers:
        fc = known[key].get("fc")
        if not fc:
            continue
        if move == "facecam":
            layer.face = (round(fc[0], 3), round(fc[1], 3))
            aimed += 1
            continue
        cx, cy = _canvas_point(fc[0], fc[1], src_aspect, canvas_aspect)
        rest = layer.cam.split("+")[1:]
        layer.cam = "+".join([f"{move}:{min(max(cx, 0), 1):.3f}:{min(max(cy, 0), 1):.3f}", *rest])
        aimed += 1
    log(f"  focus: {aimed}/{len(layers)} face moves aimed at a face")
    return aimed
