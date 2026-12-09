"""Timeline windows -> Stage3D specs -> cached, graded-ready clips.

A 3D shot window is rendered to an exact-frame-count bt709 clip, then re-enters the
normal segment graph as a plain `video` piece with a static camera, so LUT, grain,
vignette and the 2D motion-graphics layer are applied exactly as for 2D shots.

Content frames are extracted at the film's *active* aspect (black bars cropped), so the
floating screens and prints have the true 4:3 / 1.85 / 2.39 shape of the film.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .. import ffmpeg
from ..timeline import Layer, Piece
from . import HERE, Stage3D

VERSION = "s3d-v1"
_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


_MACRO_RE = re.compile(r"^MACROS\.(\w+) = .*?^};", re.M | re.S)
_ALL = ("whip_fly_3d",)  # samples its neighbours' cameras: depends on every macro


@functools.lru_cache(maxsize=1)
def _code_parts(js_mtime: int, html_mtime: int) -> tuple[str, dict[str, str]]:
    js = (HERE / "stage.js").read_text()
    blocks = {m.group(1): hashlib.sha1(m.group(0).encode()).hexdigest()[:12] for m in _MACRO_RE.finditer(js)}
    shared = hashlib.sha1(_MACRO_RE.sub("", js).encode() + (HERE / "stage.html").read_bytes()).hexdigest()[:12]
    return shared, blocks


def _code_hash(cam: str | None = None) -> str:
    """Hash of the Stage3D code a clip depends on: the shared code plus its own macro.
    Editing one macro re-renders only that macro's clips; cam=None (or a whip) means all of it."""
    shared, blocks = _code_parts((HERE / "stage.js").stat().st_mtime_ns, (HERE / "stage.html").stat().st_mtime_ns)
    if cam is None or cam in _ALL or cam not in blocks:
        own = "".join(blocks[k] for k in sorted(blocks))
    else:
        own = blocks[cam]
    return hashlib.sha1(f"{shared}|{own}".encode()).hexdigest()[:12]


@dataclass
class Still:
    path: str
    t: float
    crop: str = ""


@dataclass
class Extras:
    board: list[Still] = field(default_factory=list)  # [next evidence, older evidence...]
    strips: list[Still] = field(default_factory=list)


def _tex_w(s_w: int) -> int:
    return 1440 if s_w >= 1280 else 720


def _frames_dir(cache: Path, path: str, t0: float, n: int, crop: str, fps: int, w: int, still: bool) -> Path:
    key = hashlib.sha256(repr((path, Path(path).stat().st_mtime_ns, round(t0, 4), n, crop, fps, w, still)).encode()).hexdigest()[:20]
    d = cache / "stage3d" / "frames" / key
    if (d / ".ok").exists() and (d / "f_00001.jpg").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    vf = (f"crop={crop}," if crop else "") + f"scale={w}:-2:flags=bicubic+accurate_rnd+full_chroma_int"
    if still:
        seek = ["-ss", f"{t0:.4f}"] if t0 > 0 and Path(path).suffix.lower() not in _IMG_EXTS else []
        args = [*seek, "-i", path, "-frames:v", "1", "-vf", vf, "-q:v", "2", str(d / "f_00001.jpg")]
    else:
        args = ["-ss", f"{max(t0, 0):.4f}", "-i", path, "-vf", vf + f",fps={fps}", "-frames:v", str(n), "-q:v", "2", str(d / "f_%05d.jpg")]
    ffmpeg.run(args)
    if not (d / "f_00001.jpg").exists():
        raise RuntimeError(f"stage3d extracted 0 frames from {path}")
    (d / ".ok").write_text("ok")
    return d


def _piece_urls(st: Stage3D, p: Piece, n: int, fps: int, w: int, cache: Path) -> list[str]:
    """One URL per output frame of this piece (hold = repeat the first frame)."""
    if p.kind in ("still", "image", "parallax"):
        t = p.src_in if p.src_in >= 0 else 0.0
        d = _frames_dir(cache, p.path, t, 1, p.crop, fps, w, True)
        u = st.serve(d / "f_00001.jpg")
        return [u] * n
    if p.kind != "video":
        raise ValueError(f"3D camera on a {p.kind} piece")
    hold = min(n, round(p.hold * fps))
    m = n - hold
    d = _frames_dir(cache, p.path, p.src_in, max(m, 1), p.crop, fps, w, False)
    files = sorted(d.glob("f_*.jpg"))
    urls = [st.serve(f) for f in files] or [st.serve(d / "f_00001.jpg")]
    seq = [urls[0]] * hold + [urls[min(k, len(urls) - 1)] for k in range(m)]
    return seq


def _layer_spec(st: Stage3D, layer: Layer, frames: int, fps: int, w: int, cache: Path) -> dict:
    from ..render import piece_frames

    urls: list[str] = []
    for p, n in zip(layer.pieces, piece_frames(layer.pieces, frames, fps)):
        urls += _piece_urls(st, p, n, fps, w, cache)
    p0 = layer.pieces[0]
    first = st._files[urls[0].rsplit("/", 1)[1]]
    tint = _tint(first)
    aspect = p0.aspect or _img_aspect(first)
    return {"frames": urls, "aspect": aspect, "tint": tint}


def _img_aspect(path: Path) -> float:
    import cv2

    im = cv2.imread(str(path))
    return im.shape[1] / im.shape[0]


def _tint(path: Path) -> list[float]:
    import cv2

    im = cv2.imread(str(path))[::8, ::8, ::-1].astype(np.float32) / 255
    c = (im ** 2.2).reshape(-1, 3).mean(0)
    c = c / max(c.max(), 1e-3)
    return [round(float(0.55 + 0.45 * x), 3) for x in c]  # mostly neutral, a hint of the frame's colour


def _still_url(st: Stage3D, s: Still, w: int, fps: int, cache: Path) -> dict:
    d = _frames_dir(cache, s.path, s.t, 1, s.crop, fps, w, True)
    f = d / "f_00001.jpg"
    return {"url": st.serve(f), "aspect": round(_img_aspect(f), 4)}


def _depth(st: Stage3D, layer: Layer, cache: Path) -> tuple[str, float]:
    import cv2

    from ..parallax import depth_map, grab_rgb

    p = layer.pieces[0]
    t = p.src_in if p.src_in >= 0 else -1
    key = hashlib.sha256(repr(("d3", p.path, round(t, 3), p.crop)).encode()).hexdigest()[:16]
    f = cache / "stage3d" / f"depth_{key}.png"
    meta = f.with_suffix(".json")
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        d = depth_map(grab_rgb(p.path, t, p.crop))
        d = cv2.bilateralFilter(cv2.resize(d, (640, round(640 * d.shape[0] / d.shape[1])), interpolation=cv2.INTER_AREA), 9, 0.1, 6)
        h, w = d.shape
        subj = float(np.percentile(d[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4], 80))
        cv2.imwrite(str(f), (np.clip(d, 0, 1) * 255).astype(np.uint8))
        meta.write_text(json.dumps({"subject": subj}))
    return st.serve(f), json.loads(meta.read_text())["subject"]


def content_seed(cam: str, layer: Layer, layer_b: Layer | None = None) -> int:
    """Seed from what the shot shows, not its row number: inserting or deleting a row must not
    change (and so re-render) every later 3D clip."""
    def sig(ly: Layer | None) -> str:
        if ly is None or not ly.pieces:
            return "-"
        p = ly.pieces[0]
        return f"{p.media}@{p.src_in:.3f}:{p.kind}"

    h = hashlib.sha1(f"{cam}|{sig(layer)}|{sig(layer_b)}".encode()).hexdigest()
    return 1000 + int(h[:6], 16) % 100000


def build_spec(st: Stage3D, cam: str, layer: Layer, frames: int, w: int, h: int, fps: int, quality: str, x3d: dict,
               extras: Extras, cache: Path, row: int, layer_b: Layer | None = None, shot_dur: float | None = None, t0: float | None = None) -> dict:
    tw = _tex_w(w)
    spec = {"w": w, "h": h, "fps": fps, "t0": layer.t0 if t0 is None else t0, "dur": shot_dur or layer.shot_dur, "seed": content_seed(cam, layer, layer_b),
            "cam": cam, "stage": x3d.get("stage", "darkroom_fog_v1"), "quality": quality,
            "a": _layer_spec(st, layer, frames, fps, tw, cache)}
    if layer_b is not None:
        spec["b"] = _layer_spec(st, layer_b, frames, fps, tw, cache)
    if cam == "orbit_parallax" or (cam == "dutch_creep_3d" and layer.pieces[0].kind in ("still", "image", "parallax")):
        spec["a"]["depth"], spec["a"]["subject_depth"] = _depth(st, layer, cache)
    mg3 = x3d.get("mg3", {})
    if x3d.get("line_in") is not None or "floating_tag" in mg3:
        args = mg3.get("floating_tag") or []
        tc = ""
        if x3d.get("line_in") is not None:
            t = int(x3d["line_in"])
            tc = f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}"
        spec["tag"] = " ".join(a for a in args if a) or tc
    if "red_thread" in mg3:
        spec["thread_label"] = " ".join(mg3["red_thread"])
    if "doc_3d_hl" in mg3:
        a = mg3["doc_3d_hl"]
        lines = ([a[1]] if len(a) > 1 else []) + [a[0]] + a[2:]
        spec["doc"] = {"lines": lines, "hl": a[0]}
    if cam in ("pull_to_board", "whip_fly_3d"):
        pool = extras.board[:7] if cam == "pull_to_board" else (extras.board + extras.strips)[:4]
        spec["board"] = [_still_url(st, s, tw // 2, fps, cache) for s in pool]
    spec["strips"] = [_still_url(st, s, 320, fps, cache)["url"] for s in extras.strips[:3]]
    return spec


def _spec_key(spec: dict, st: Stage3D) -> str:
    def norm(o):
        if isinstance(o, str) and o.startswith("http://ct.local/m/"):
            p = st._files[o.rsplit("/", 1)[1]]
            return f"{p}:{p.stat().st_mtime_ns}"
        if isinstance(o, dict):
            return {k: norm(v) for k, v in o.items()}
        if isinstance(o, list):
            return [norm(v) for v in o]
        return o

    blob = json.dumps({"v": VERSION, "code": _code_hash(spec.get("cam")), "spec": norm(spec)}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def render_clip(st: Stage3D, spec: dict, frames: int, cache: Path, log=None) -> Path:
    out = cache / "stage3d" / f"{_spec_key(spec, st)}.mp4"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = st.render(spec, frames, log=log)
    tmp = out.with_name(out.stem + ".part.mp4")
    ffmpeg.run(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{spec['w']}x{spec['h']}", "-r", str(spec["fps"]), "-i", "-",
                "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,format=yuv420p",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(tmp)],
               input=np.ascontiguousarray(arr).tobytes())
    tmp.replace(out)
    return out


def as_layer(clip: Path, frames: int, fps: int, like: Layer) -> Layer:
    p = Piece("stage3d", str(clip), "video", 0.0, frames / fps, "bt709", aspect=0.0)
    return replace(like, pieces=[p], pieces2=[], cam="static")
