"""`ct thumb --pick`: three thumbnail candidates from the cut itself, for YouTube's Test & Compare (up to 3).

Research notes (2026-12, vidIQ study of 500 breakout videos; descriptive, not causal): 69 % of breakouts show a
human face (80 % of the biggest), 72 % carry overlay text; Test & Compare picks the winner by watch-time share, so the
candidates must all be honest to the video. So: candidates come only from pictures the video actually shows, faces
are found with Apple's Vision framework (on-device, no download; `faces.swift`, compiled once), and each candidate is
scored on a readable face (size, position, eyes-level), sharpness, contrast and exposure. Without Swift (non-Mac) the
score falls back to image statistics only and says so.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .project import home

SWIFT_SRC = Path(__file__).with_name("faces.swift")
MIN_APART = 30.0  # s of film time between two candidates: three different images, not one shot thrice


@dataclass
class Cand:
    t: float
    path: Path
    face: tuple[float, float, float, float] | None = None
    others: list | None = None  # the other face boxes in the frame (the words keep off them too)
    score: float = 0.0
    why: str = ""


def faces_bin() -> Path | None:
    out = home() / "bin" / "ctfaces"
    if out.exists() and out.stat().st_mtime >= SWIFT_SRC.stat().st_mtime:
        return out
    if not shutil.which("swiftc"):
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(["swiftc", "-O", str(SWIFT_SRC), "-o", str(out)], capture_output=True)
    return out if p.returncode == 0 and out.exists() else None


def detector() -> list[str] | None:
    """Command that prints face JSON lines for image paths: Apple Vision on macOS (best: real capture quality),
    else OpenCV YuNet (Windows/Linux; needs the model from `ct setup`). CINETOKEN_FACES=vision|opencv forces one."""
    import os
    import sys

    from .faces_cv import MODEL

    want = os.environ.get("CINETOKEN_FACES", "")
    if want != "opencv":
        b = faces_bin()
        if b is not None:
            return [str(b)]
    if want != "vision" and (home() / "models" / MODEL).exists():
        return [sys.executable, "-P", "-X", "utf8", "-m", "cinetoken.faces_cv"]  # -P: cwd is not on sys.path
    return None


def detect(paths: list[Path]) -> dict[str, list[list[float]]] | None:
    cmd = detector()
    if cmd is None:
        return None
    res = {}
    for k in range(0, len(paths), 200):  # stay under Windows' 32k command-line limit
        p = subprocess.run([*cmd, *map(str, paths[k:k + 200])], capture_output=True, text=True, encoding="utf-8")
        res.update(_parse(p.stdout))
    return res


def _parse(stdout: str) -> dict[str, list[list[float]]]:
    res = {}
    for line in stdout.splitlines():
        try:
            d = json.loads(line)
            res[d["path"]] = d["faces"]
        except (ValueError, KeyError):
            continue
    return res


def times_from_edit(edit, tl, film_id: str) -> list[float]:
    """Film times the video shows: stills, moving clips (a second in), line beats (40 % into the line)."""
    out = []
    for q in tl.quotes:
        if q.media == film_id:
            out.append(q.src_in + q.dur * 0.4)
    for sh in edit.shots:
        if sh.vis.id == film_id and sh.vis.in_s is not None and not sh.vis.line:
            out.append(sh.vis.in_s + (0 if sh.vis.still else 1.0))
    out.sort()
    dedup = []
    for t in out:
        if not dedup or t - dedup[-1] > 3.0:
            dedup.append(t)
    return dedup


def _grab(src: str, t: float, out: Path, crop: tuple[int, int, int, int] | None) -> Path | None:
    vf = (f"crop={crop[0]}:{crop[1]}:{crop[2]}:{crop[3]}," if crop else "") + "scale=480:-2"
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.3f}", "-i", src, "-frames:v", "1", "-vf", vf,
                        "-q:v", "3", "-y", str(out)], capture_output=True)
    return out if p.returncode == 0 and out.exists() else None


def score(img: np.ndarray, faces: list[list[float]] | None) -> tuple[float, tuple | None, str]:
    """img: HxW luma 0-1. Higher is better. Returns (score, best face box, reasons)."""
    gy, gx = np.gradient(img)
    sharp = float(np.sqrt(gx ** 2 + gy ** 2).mean())
    contrast = float(img.std())
    mean = float(img.mean())
    s = min(1.0, sharp / 0.03) * 1.0 + min(1.0, contrast / 0.22) * 1.0 - max(0.0, 0.22 - mean) * 6 - max(0.0, mean - 0.75) * 6
    why = [f"sharp {sharp:.3f}", f"contrast {contrast:.2f}", f"exposure {mean:.2f}"]
    best = None
    if faces:
        f = max(faces, key=lambda b: b[2] * b[3] * (0.5 + b[4]))
        area = f[2] * f[3]
        q = f[5] if len(f) > 5 and f[5] >= 0 else None
        cx, cy = f[0] + f[2] / 2, f[1] + f[3] / 2
        size = min(1.0, area / 0.12) - max(0.0, area - 0.4) * 3  # a close-up reads at 168 px; a nostril shot does not
        place = 0.4 * (abs(cx - 0.5) > 0.12) + 0.3 * (0.2 <= cy <= 0.6)  # off-centre (room for words), eyes up
        h, w = img.shape
        x0, y0 = min(w - 1, max(0, int(f[0] * w))), min(h - 1, max(0, int(f[1] * h)))
        x1, y1 = min(w, max(x0 + 1, int((f[0] + f[2]) * w))), min(h, max(y0 + 1, int((f[1] + f[3]) * h)))
        lit = float(img[y0:y1, x0:x1].mean())
        s += 2.5 * size + place + f[4] - max(0.0, 0.25 - lit) * 6  # a face in the dark does not read at 168 px
        if q is not None:
            s += 3.0 * q  # sharp, frontal, eyes open
        best = (f[0], f[1], f[2], f[3])
        why.append(f"face {area:.0%} of frame, lit {lit:.2f}, conf {f[4]:.2f}" + (f", quality {q:.2f}" if q is not None else ""))
    elif faces is not None:
        why.append("no face found")
    return s, best, ", ".join(why)


def pick(src: str, times: list[float], work: Path, crop=None, n: int = 3, log=print) -> tuple[list[Cand], bool]:
    """Best n candidates (>= MIN_APART s apart). Second value: whether face detection ran."""
    from PIL import Image

    work.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as ex:
        grabbed = list(ex.map(lambda kt: _grab(src, kt[1], work / f"c{kt[0]:04d}.jpg", crop), enumerate(times)))
    cands = [Cand(t, p) for t, p in zip(times, grabbed) if p]
    found = detect([c.path for c in cands])
    for c in cands:
        img = np.asarray(Image.open(c.path).convert("L"), dtype=np.float32) / 255.0
        fs = found.get(str(c.path), []) if found is not None else None
        c.score, c.face, c.why = score(img, fs)
        c.others = [tuple(b[:4]) for b in fs or [] if c.face is None or tuple(b[:4]) != c.face]
    chosen: list[Cand] = []
    for c in sorted(cands, key=lambda c: -c.score):
        if all(abs(c.t - o.t) >= MIN_APART for o in chosen):
            chosen.append(c)
        if len(chosen) == n:
            break
    log(f"thumb: scored {len(cands)} frames from the cut" + ("" if found is not None else " (no face detector: run ct setup)"))
    return chosen, found is not None
