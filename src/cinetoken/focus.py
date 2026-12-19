"""Face-aimed camera moves: `punch_face` (static 1.35 cut-in on the main face) and `push_face` (eased push 1.0 ->
1.28 into the main face). The top-creator grammar: re-frame on the reaction instead of a centre zoom.

Before rendering, each shot with a face move gets its face found once (Vision / YuNet, as reframe does) at the
middle of its picture; the move is rewritten to `punch_face:<cx>:<cy>` in canvas coordinates, which the camera
expressions read. No face found: the move stays a centre-biased punch / push. Results are cached per frame.

`facecam` (9:16 streamer stack) wants the streamer's webcam, not the biggest face: a game cutscene fills the middle
with big faces while the streamer sits in a small fixed box in a corner. So per source it samples frames across
(at least) WEBCAM_SPAN seconds, looks for faces in each corner and side-edge crop, dim ones contrast-stretched, all blown up (a webcam face is ~15 px on a 480 px
frame, too small for the detector whole), keeps the small off-centre face that sits at the same spot in most samples,
and takes the static inset around it (pixels that barely change across the samples) as the window to crop.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .model import Ingest
from .timeline import Timeline

FACE_MOVES = ("punch_face", "push_face")
FACE_ALL = FACE_MOVES + ("facecam",)

WEBCAM_SAMPLES = 16  # frames sampled per source
WEBCAM_SPAN = 90.0  # seconds the samples span at least (the inset is static, the game is not)
CORNER_W, CORNER_H = 0.40, 0.55  # each edge crop, as a share of the frame; they overlap in the middle band
CORNERS = {"tl": (0.0, 0.0), "tr": (1 - CORNER_W, 0.0), "bl": (0.0, 1 - CORNER_H), "br": (1 - CORNER_W, 1 - CORNER_H),
           # mid-left / mid-right: a webcam halfway down a side edge sits centred in one crop, not across two
           "ml": (0.0, (1 - CORNER_H) / 2), "mr": (1 - CORNER_W, (1 - CORNER_H) / 2)}
CORNER_PX = 1280  # corner crops are detected at this width
DIM = 0.30  # a crop darker than this mean luma (0-1) is contrast-stretched before detection
WEBCAM_MAX_W = 0.10  # a webcam face is at most this share of the frame width
WEBCAM_OFF = 0.15  # ...and its centre at least this far left or right of the frame centre
WEBCAM_MIN_HITS = 0.5  # ...in at least this share of the samples
STATIC_STD = 0.10  # luma std (0-1) that counts as fully moving; the inset's room sits well below
STATIC_STD_MIN = 0.03  # ...lowered to the frame's own 75th percentile (a dark night scene moves in small steps), not below this
EDGE_MIN = 0.35  # an inset edge: moving outside minus moving inside, at least this
BORDER_MOVE = 0.6  # the frame border as an edge: weaker than a real one, so letterbox bars do not swallow it
WEBCAM_TALL = 1.3  # a box this much taller than 16:9 is not a webcam's shape (see _fit_16_9)
EDGE_SLACK = 0.12  # edges this close to the sharpest one count as just as good (then the nearest one wins)


def _near(faces: list[list[float]], c) -> list[float] | None:
    """The face of one sample at the same spot and about the same size as c, if any."""
    cx, cy = c[0] + c[2] / 2, c[1] + c[3] / 2
    best = None
    for f in faces:
        dx, dy = abs(f[0] + f[2] / 2 - cx), abs(f[1] + f[3] / 2 - cy)
        if dx <= max(0.03, c[2]) and dy <= max(0.05, c[3]) and 0.5 <= f[2] / c[2] <= 2.0:
            if best is None or dx + dy < best[0]:
                best = (dx + dy, f)
    return best[1] if best else None


def webcam_face(samples: list[list[list[float]]]) -> tuple[float, float, float, float] | None:
    """samples: per sampled frame, its face boxes [x, y, w, h, ...] (0-1, full frame). The streamer's webcam face is
    small, off the centre, and at the same spot in most samples; returns its median box, or None."""
    top_w = 0.0
    need = max(3, math.ceil(WEBCAM_MIN_HITS * len(samples)))
    top = None
    for c in (f for fs in samples for f in fs):
        if c[2] > WEBCAM_MAX_W or abs(c[0] + c[2] / 2 - 0.5) < WEBCAM_OFF:
            continue
        hits = [m for m in (_near(fs, c) for fs in samples) if m is not None]
        if len(hits) >= need and (top is None or len(hits) * c[2] > len(top) * top_w):
            top, top_w = hits, c[2]  # seen most often and biggest: the streamer, not a guest beside them
    if top is None:
        return None
    return tuple(float(np.median([h[k] for h in top])) for k in range(4))


def webcam_faces(samples: list[list[list[float]]]) -> list[tuple[tuple[float, float, float, float], list[bool]]]:
    """samples in time order. Every spot the webcam sat at, with the samples that show it there: the main spot
    (webcam_face), then any spot it was dragged to mid-stream: a small off-centre face about the main face's size in
    >= 3 samples, none of them while the main spot shows (a guest beside the streamer shows at the same time, so is not a spot)."""
    main = webcam_face(samples)
    if main is None:
        return []
    spots = [(main, [_near(fs, main) is not None for fs in samples])]
    while True:
        taken = [i for _, hit in spots for i, h in enumerate(hit) if h]
        best = None
        for c in (f for fs in samples for f in fs):
            if (c[2] > WEBCAM_MAX_W or abs(c[0] + c[2] / 2 - 0.5) < WEBCAM_OFF or not 0.5 <= c[2] / main[2] <= 2.0
                    or any(_near([c], sp) for sp, _ in spots)):  # a dragged webcam keeps its scale; a cutscene face does not
                continue
            idx = [i for i, fs in enumerate(samples) if _near(fs, c) is not None]
            if len(idx) < 3 or any(idx[0] <= i <= idx[-1] for i in taken):
                continue
            if best is None or len(idx) * c[2] > len(best[1]) * best[0][2]:
                best = (c, idx)
        if best is None:
            return spots
        hits = [m for m in (_near(samples[i], best[0]) for i in best[1]) if m is not None]
        face = tuple(float(np.median([h[k] for h in hits])) for k in range(4))
        spots.append((face, [i in best[1] for i in range(len(samples))]))


def nearest_spot(hits: list[list[bool]], times: list[float], t: float) -> int:
    """Index of the spot whose nearest sighting (in time) is nearest t."""
    def gap(hit: list[bool]) -> float:
        return min((abs(tt - t) for tt, h in zip(times, hit) if h), default=math.inf)

    return min(range(len(hits)), key=lambda k: gap(hits[k]))


def _edge(prof: np.ndarray, lo: int, hi: int, inside: int, k: int = 3) -> int | None:
    """Index in [lo, hi] where the profile (0 still .. 1 moving) turns from moving (away from `inside`) to still
    (toward it); the frame border counts as BORDER_MOVE. A one-pixel moving gap is enough outside (an overlay such as a
    stream timer often sits flush against the webcam), so `outside` is the pixel just outside or the window's mean,
    whichever moves more. Of the edges about as sharp
    as the sharpest (EDGE_SLACK), the one nearest the face wins. None if no edge is sharp enough."""
    n = len(prof)
    scored = []
    for i in range(max(lo, 0), min(hi, n) + 1):
        if inside >= i:  # inside lies after i: [i, i+k) inside, [i-k, i) outside, i-1 the pixel just outside
            ins, out = prof[i:i + k], prof[max(i - k, 0):i]
            adj = out[-1] if len(out) else BORDER_MOVE
        else:  # inside lies before i: [i-k, i) inside, [i, i+k) outside, i the pixel just outside
            ins, out = prof[max(i - k, 0):i], prof[i:i + k]
            adj = out[0] if len(out) else BORDER_MOVE
        if len(ins) == 0:
            continue
        scored.append((max(adj, out.mean() if len(out) else BORDER_MOVE) - ins.mean(), i))
    good = [(sc, i) for sc, i in scored if sc >= EDGE_MIN]
    if not good:
        return None
    best = max(sc for sc, _ in good)
    return min((i for sc, i in good if sc >= best - EDGE_SLACK), key=lambda i: abs(i - inside))


def _fit_16_9(left: int, right: int, top: int, bottom: int, h: int) -> tuple[int, int]:
    """A box far taller than a webcam whose top or bottom is the frame border (a cutscene's black bar is as still as
    the room, so motion alone runs the edge on to the border): rebuild that edge from the width, as 16:9.
    Webcam captures are 16:9; the frame border is the weakest edge evidence, so only it is replaced."""
    tall = round((right - left) * 9 / 16)
    if bottom - top <= tall * WEBCAM_TALL:
        return top, bottom
    if bottom >= h and top > 0:
        return top, min(h, top + tall)
    if top <= 0 and bottom < h:
        return max(0, bottom - tall), bottom
    return top, bottom


def inset_box(lumas: np.ndarray, face: tuple[float, float, float, float]) -> tuple[float, float, float, float] | None:
    """lumas: n x h x w (0-1) samples of one source. The static rectangle around the webcam face (x, y, w, h; 0-1),
    found from per-pixel change across the samples: still inside (the streamer's room), moving outside (the game)."""
    n, h, w = lumas.shape
    std = lumas.std(0)
    mov = np.clip(std / min(STATIC_STD, max(float(np.percentile(std, 75)), STATIC_STD_MIN)), 0, 1)
    fx0, fy0 = int(face[0] * w), int(face[1] * h)
    fx1, fy1 = int(math.ceil((face[0] + face[2]) * w)), int(math.ceil((face[1] + face[3]) * h))
    fw, fh = fx1 - fx0, fy1 - fy0
    reach_x, reach_y = int(0.35 * w), int(0.45 * h)
    r0, r1 = max(fy0 - fh, 0), min(fy1 + fh, h)
    box = None
    for _ in range(2):  # sides from the face rows, then top/bottom from the sides, then sides again from those
        cols = mov[r0:r1].mean(0)
        left = _edge(cols, fx0 - reach_x, fx0 - fw // 2, inside=fx0)
        right = _edge(cols, fx1 + fw // 2, fx1 + reach_x, inside=fx1 - 1)
        if left is None or right is None:
            return None
        rows = mov[:, left:right].mean(1)
        top = _edge(rows, fy0 - reach_y, fy0 - fh // 3, inside=fy0)
        bottom = _edge(rows, fy1, fy1 + reach_y, inside=fy1 - 1)  # a slouching streamer: chin on the lower edge
        if top is None or bottom is None:
            return None
        top, bottom = _fit_16_9(left, right, top, bottom, h)
        r0, r1 = top, bottom
        box = (left / w, top / h, (right - left) / w, (bottom - top) / h)
    bw, bh = box[2], box[3]
    if not (2.5 * face[2] <= bw <= 0.6 and 2.0 * face[3] <= bh <= 0.7):
        return None
    return box


def _face_box(face: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """No inset edges found: a window ~7 face widths wide around the face, inside the frame."""
    w = min(max(7 * face[2], 0.12), 0.30)
    h = min(w * 1.2, 1.0)
    cx, cy = face[0] + face[2] / 2, face[1] + face[3] * 0.45
    return (min(max(cx - w / 2, 0.0), 1 - w), min(max(cy - h * 0.42, 0.0), 1 - h), w, h)


def _sample(src: str, t: float, out: Path, base: tuple[int, int, int, int]) -> Path | None:
    vf = f"crop={base[0]}:{base[1]}:{base[2]}:{base[3]}"
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.3f}", "-i", src, "-frames:v", "1", "-vf", vf,
                        "-q:v", "2", "-y", str(out)], capture_output=True)
    return out if p.returncode == 0 and out.exists() else None


def find_webcam(src: str, times: list[float], base: tuple[int, int, int, int], log=print) -> dict:
    """{"cams": [{"face", "box" ([x, y, w, h], 0-1), "inset", "hit" (per sample)}], "times", "n"} for one source:
    one cam per spot the webcam sat at (webcam_faces), none when there is no webcam."""
    from PIL import Image, ImageOps, ImageStat

    from . import thumbpick

    with tempfile.TemporaryDirectory(prefix="ct-webcam-") as td:
        d = Path(td)
        with ThreadPoolExecutor(4) as ex:
            got = list(ex.map(lambda it: _sample(src, it[1], d / f"f{it[0]}.jpg", base), enumerate(times)))
        kept = [(t, f) for t, f in zip(times, got) if f]
        frames = [f for _, f in kept]
        crops, lumas = {}, []
        for i, f in enumerate(frames):
            im = Image.open(f).convert("RGB")
            W, H = im.size
            lumas.append(np.asarray(im.convert("L").resize((480, max(2, round(480 * H / W)))), dtype=np.float32) / 255)
            for c, (x, y) in CORNERS.items():
                box = (round(x * W), round(y * H), round((x + CORNER_W) * W), round((y + CORNER_H) * H))
                cw = box[2] - box[0]
                out = d / f"c_{i}_{c}.jpg"
                crop = im.crop(box).resize((CORNER_PX, round(CORNER_PX * (box[3] - box[1]) / cw)), Image.LANCZOS)
                if ImageStat.Stat(crop.convert("L")).mean[0] < DIM * 255:  # a dim, colour-lit webcam over a night scene
                    crop = ImageOps.autocontrast(crop, cutoff=1)  # (on a well-lit crop it loses faces: not there)
                crop.save(out, quality=92)
                crops[out] = (i, x, y)
        found = thumbpick.detect(list(crops)) if crops else {}
        if found is None:
            log("  facecam: no face detector: the top band shows the lower-right corner")
            return {"cams": [], "times": [], "n": len(frames), "no_detector": True}
        samples: list[list[list[float]]] = [[] for _ in frames]
        for out, (i, x, y) in crops.items():
            for f in found.get(str(out), []):
                samples[i].append([x + f[0] * CORNER_W, y + f[1] * CORNER_H, f[2] * CORNER_W, f[3] * CORNER_H])
    spots = webcam_faces(samples) if samples else []
    cams = []
    for face, hit in spots:
        # the inset from the samples that show it there: a cut to a full-screen camera moves the webcam's pixels
        box = inset_box(np.stack([lu for lu, h in zip(lumas, hit) if h]), face) if sum(hit) >= 4 else None
        cams.append({"face": [round(v, 4) for v in face], "box": [round(v, 4) for v in box or _face_box(face)],
                     "inset": box is not None, "hit": hit})
    return {"cams": merge_cams(cams), "times": [t for t, _ in kept], "n": len(frames)}


def merge_cams(cams: list[dict]) -> list[dict]:
    """A spot whose face sits inside another spot's inset is the streamer shifting inside that webcam, not a dragged
    webcam: it joins it (its sightings added; the face seen more often centres the crop)."""
    out = list(cams)
    for c in cams:
        cx, cy = c["face"][0] + c["face"][2] / 2, c["face"][1] + c["face"][3] / 2
        home = next((o for o in out if o is not c and o["inset"] and o["box"][0] <= cx <= o["box"][0] + o["box"][2]
                     and o["box"][1] <= cy <= o["box"][1] + o["box"][3]), None)
        if home is None or (c["inset"] and sum(c["hit"]) >= sum(home["hit"])):
            continue  # keep the better-sighted of two insets; the other one merges into it on its own turn
        if sum(c["hit"]) > sum(home["hit"]):
            home["face"] = c["face"]
        home["hit"] = [x or y for x, y in zip(home["hit"], c["hit"])]
        out.remove(c)
    return out


    return {"cams": cams, "times": [t for t, _ in kept], "n": len(frames)}


def _aim_webcams(cams: list[tuple], ingest: Ingest, cache: Path, log=print) -> int:
    """cams: (layer, piece, base) for every facecam shot. One webcam search per source, over all its shots' span."""
    groups: dict[tuple, list] = {}
    for layer, p, base in cams:
        groups.setdefault((p.path, base), []).append((layer, p))
    d = cache / "facecam"
    d.mkdir(parents=True, exist_ok=True)
    aimed = 0
    by_id = ingest.media_by_id()
    for (path, base), items in groups.items():
        lo = min(p.src_in for _, p in items)
        hi = max(p.src_in + p.dur for _, p in items)
        m = by_id.get(items[0][1].media)
        end = m.dur if m and m.dur else hi + WEBCAM_SPAN
        if hi - lo < WEBCAM_SPAN:  # widen to WEBCAM_SPAN around the shots, slid to stay inside the source
            mid = (lo + hi) / 2
            lo = min(max(mid - WEBCAM_SPAN / 2, 0.0), max(end - WEBCAM_SPAN, 0.0))
            hi = lo + WEBCAM_SPAN
        lo, hi = max(lo, 0.0), min(hi, end - 0.1)
        mids = [round(p.src_in + p.dur / 2, 2) for _, p in items]  # every shot's own frame, so a moved webcam is caught
        times = sorted({round(float(t), 2) for t in np.linspace(lo, hi, WEBCAM_SAMPLES)} | {t for t in mids if t < end})
        key = hashlib.sha256(repr(("webcam-v8", path, Path(path).stat().st_mtime_ns, times, base)).encode()).hexdigest()[:20]
        f = d / f"{key}.json"
        if f.exists():
            res = json.loads(f.read_text())
        else:
            res = find_webcam(path, times, base, log=log)
            if not res.get("no_detector"):  # retry once a detector is installed
                f.write_text(json.dumps(res))
        name = items[0][1].media
        cams = res.get("cams") or []
        if not cams:
            log(f"  facecam: {name}: no webcam face in {res.get('n', 0)} samples: the top band shows the lower-right corner")
            continue
        for (layer, _), t in zip(items, mids):
            cam = cams[nearest_spot([c["hit"] for c in cams], res["times"], t)]
            x, y, w, h = cam["face"]
            layer.face = (round(x + w / 2, 3), round(y + h * 0.45, 3))
            layer.facebox = tuple(cam["box"])
            aimed += 1
        for c in cams:
            log(f"  facecam: {name}: webcam at {[round(v, 3) for v in c['box']]} ({'inset' if c['inset'] else 'face window'}, "
                f"face in {sum(c['hit'])}/{res['n']} samples)")
    return aimed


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
    cams: list[tuple] = []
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
            if move == "facecam":
                cams.append((layer, p, base))
                continue
            t = p.src_in + (p.dur / 2 if p.kind == "video" else 0.0)
            key = hashlib.sha256(repr((p.path, Path(p.path).stat().st_mtime_ns, round(t, 2), base)).encode()).hexdigest()[:20]
            jobs.setdefault(key, (p.path, t, base))
            layers.append((layer, move, key, base[0] / base[1]))
    aimed = _aim_webcams(cams, ingest, cache, log=log) if cams else 0
    if not layers:
        return aimed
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
    moves = 0
    canvas_aspect = tl.width / tl.height
    for layer, move, key, src_aspect in layers:
        fc = known[key].get("fc")
        if not fc:
            continue
        cx, cy = _canvas_point(fc[0], fc[1], src_aspect, canvas_aspect)
        rest = layer.cam.split("+")[1:]
        layer.cam = "+".join([f"{move}:{min(max(cx, 0), 1):.3f}:{min(max(cy, 0), 1):.3f}", *rest])
        moves += 1
    log(f"  focus: {moves}/{len(layers)} face moves aimed at a face")
    return aimed + moves
