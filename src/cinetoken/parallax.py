"""2.5D parallax: a still + a monocular depth map -> a short dolly shot.

Depth: Depth-Anything-V2-Small (Apache-2.0) as ONNX, ~99 MB in ~/.cinetoken/models, run
with onnxruntime on CPU (~0.3 s per still). Without the model a pseudo-depth (lower
frame = nearer, centre bias) keeps the move plausible rather than failing.

Rendering: per frame, sample depth at the undisplaced grid, displace x/y by
camera_delta * (depth - focal), remap with OpenCV. The depth map is dilated first
(near objects grow by a few pixels) so foreground edges smear into background, not
the other way round, which hides most stretch halos.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np

from . import ffmpeg
from .project import home

MODEL = "depth_anything_v2_small.onnx"
MODEL_URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
_session = None


_IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def grab_rgb(path: str, t: float, crop: str = "") -> np.ndarray:
    """One frame (or an image) as RGB uint8, black bars cropped."""
    vf = (f"crop={crop}," if crop else "") + "scale=in_color_matrix=bt709:in_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,format=rgb24"
    seek = ["-ss", f"{t:.4f}"] if t > 0 and Path(path).suffix.lower() not in _IMG_EXTS else []
    args = ["-nostdin", "-v", "error", *seek, "-i", path, "-frames:v", "1", "-vf", vf, "-f", "rawvideo", "-"]
    info = ffmpeg.media_info(path)
    p = subprocess.run([ffmpeg._bin("ffmpeg"), *args], capture_output=True)
    if p.returncode != 0:
        raise ffmpeg.FFmpegError(f"frame grab failed: {p.stderr.decode(errors='replace')[-200:]}")
    w, h = info["width"], info["height"]
    if crop:
        w, h = (int(x) for x in crop.split(":")[:2])
    return np.frombuffer(p.stdout, np.uint8)[: w * h * 3].reshape(h, w, 3)


def depth_map(rgb: np.ndarray) -> np.ndarray:
    """float32 (H, W) in [0, 1], 1 = near."""
    global _session
    import cv2

    model = home() / "models" / MODEL
    H, W = rgb.shape[:2]
    if not model.exists():
        y = np.linspace(0, 1, H)[:, None] * np.ones((1, W))
        x = np.linspace(-1, 1, W)[None, :]
        return (0.7 * y + 0.3 * np.exp(-x * x * 2)).astype(np.float32)
    import onnxruntime as ort

    if _session is None:
        _session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    x = cv2.resize(rgb, (518, 518), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    inp = x.transpose(2, 0, 1)[None].astype(np.float32)
    out = _session.run(None, {_session.get_inputs()[0].name: inp})[0].squeeze()
    d = cv2.resize(out.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def render(rgb: np.ndarray, depth: np.ndarray, out_w: int, out_h: int, frames: int, fps: int, t0: float, shot_d: float,
           strength: float = 0.045, zoom: float = 0.06) -> np.ndarray:
    """-> uint8 (frames, out_h, out_w, 3)."""
    import cv2

    margin = 1.0 + strength * 1.6 + zoom
    H0, W0 = rgb.shape[:2]
    s = max(out_w * margin / W0, out_h * margin / H0)
    cw, ch = int(np.ceil(W0 * s)), int(np.ceil(H0 * s))
    canvas = cv2.resize(rgb, (cw, ch), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    dep = cv2.resize(depth, (cw, ch), interpolation=cv2.INTER_LINEAR)
    k = max(3, int(round(min(cw, ch) * 0.006)) | 1)
    dep = cv2.dilate(dep, np.ones((k, k), np.uint8))  # foreground wins at edges
    dep = cv2.GaussianBlur(dep, (0, 0), k / 2)
    focal = float(np.percentile(dep, 35))
    u, v = np.meshgrid(np.arange(out_w, dtype=np.float32), np.arange(out_h, dtype=np.float32))
    out = np.empty((frames, out_h, out_w, 3), np.uint8)
    for f in range(frames):
        T = t0 + f / fps
        p = min(max(T / max(shot_d, 1e-3), 0.0), 1.0)
        e = 0.5 - 0.5 * np.cos(np.pi * p)
        z = 1 + zoom * e
        dx = (e - 0.5) * 2 * strength * out_w
        dy = -(e - 0.5) * 0.6 * strength * out_h
        bx = ((u - out_w / 2) / z + cw / 2).astype(np.float32)
        by = ((v - out_h / 2) / z + ch / 2).astype(np.float32)
        d = cv2.remap(dep, bx, by, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mx = (bx - dx * (d - focal)).astype(np.float32)
        my = (by - dy * (d - focal)).astype(np.float32)
        out[f] = cv2.remap(canvas, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return out


def clip(path: str, t: float, crop: str, out_w: int, out_h: int, frames: int, fps: int, t0: float, shot_d: float, cache: Path) -> Path:
    """Cached parallax clip (exact frame count, bt709, near-lossless)."""
    key = hashlib.sha256(repr(("plx-v1", path, Path(path).stat().st_mtime_ns, round(t, 3), crop, out_w, out_h, frames, fps, round(t0, 4), round(shot_d, 4), (home() / "models" / MODEL).exists())).encode()).hexdigest()[:20]
    out = cache / "parallax" / f"{key}.mp4"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    dkey = hashlib.sha256(repr((path, round(t, 3), crop)).encode()).hexdigest()[:16]
    dfile = cache / "parallax" / f"depth_{dkey}.npy"
    rgb = grab_rgb(path, t, crop)
    if dfile.exists():
        dep = np.load(dfile)
    else:
        dep = depth_map(rgb)
        np.save(dfile, dep)
    frames_arr = render(rgb, dep, out_w, out_h, frames, fps, t0, shot_d)
    tmp = out.with_name(out.stem + ".part.mp4")
    ffmpeg.run(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", str(fps), "-i", "-",
                "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(tmp)], input=frames_arr.tobytes())
    tmp.replace(out)
    return out
