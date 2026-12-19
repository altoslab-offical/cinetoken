"""Thin, strict wrappers around ffmpeg / ffprobe.

Every invocation passes -nostdin: ffmpeg otherwise reads the parent's stdin and can
swallow input meant for other processes (observed during the M3 benchmarks).
"""

from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .filememo import memo


class FFmpegError(RuntimeError):
    pass


def _bin(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise FFmpegError(f"{name} not found on PATH ({'winget install Gyan.FFmpeg' if os.name == 'nt' else 'brew install ffmpeg'})")
    return path


def run(args: list[str], *, capture: bool = True, input: bytes | None = None, timeout: float | None = 1800) -> subprocess.CompletedProcess:
    """Run ffmpeg; never block forever (filter graphs can deadlock at EOF)."""
    cmd = [_bin("ffmpeg"), "-hide_banner", "-y"]
    if input is None:  # stdin is the data channel only when we feed it
        cmd.append("-nostdin")
    try:
        p = subprocess.run([*cmd, *args], capture_output=capture, input=input, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise FFmpegError(f"ffmpeg timed out after {timeout:.0f}s (graph deadlock?)") from e
    if p.returncode != 0:
        err = (p.stderr or b"").decode(errors="replace").strip().splitlines()
        tail = " | ".join(err[-4:])
        raise FFmpegError(f"ffmpeg failed ({p.returncode}): {tail}")
    return p


def probe(path: str | Path) -> dict:
    p = subprocess.run(
        [_bin("ffprobe"), "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True,
    )
    if p.returncode != 0:
        raise FFmpegError(f"ffprobe failed on {path}: {p.stderr.decode(errors='replace').strip()[:200]}")
    return json.loads(p.stdout)


def _rate(s: str | None) -> float:
    if not s or s in ("0/0",):
        return 0.0
    n, _, d = s.partition("/")
    return float(n) / float(d or 1) if float(d or 1) else 0.0


def media_info(path: str | Path) -> dict:
    """Normalized facts about a media file."""
    j = probe(path)
    fmt = j.get("format", {})
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")), None)
    a = next((s for s in j.get("streams", []) if s.get("codec_type") == "audio"), None)
    dur = float(fmt.get("duration") or (v or {}).get("duration") or 0.0)
    is_image = v is not None and (fmt.get("format_name", "") in ("image2", "png_pipe", "jpeg_pipe", "webp_pipe") or dur == 0.0)
    rot = 0
    if v:
        for sd in v.get("side_data_list", []) or []:
            if "rotation" in sd:
                rot = int(sd["rotation"])
    w, h = (int(v.get("width", 0)), int(v.get("height", 0))) if v else (0, 0)
    if abs(rot) in (90, 270):
        w, h = h, w
    return {
        "dur": 0.0 if is_image else dur,
        "has_video": v is not None and not is_image,
        "is_image": is_image,
        "has_audio": a is not None,
        "width": w,
        "height": h,
        "fps": _rate((v or {}).get("avg_frame_rate")) or _rate((v or {}).get("r_frame_rate")),
        "color_space": (v or {}).get("color_space", "") or "",
    }


def decode_audio(path: str | Path, sr: int = 48000, mono: bool = True, start: float = 0.0, dur: float | None = None) -> np.ndarray:
    """Decode audio to float32 [-1, 1]. Shape (n,) mono or (n, 2) stereo."""
    ch = 1 if mono else 2
    args = ["-nostdin", "-v", "error"]
    if start:
        args += ["-ss", f"{start:.6f}"]
    if dur is not None:
        args += ["-t", f"{dur:.6f}"]
    args += ["-i", str(path), "-vn", "-ac", str(ch), "-ar", str(sr), "-f", "f32le", "-"]
    p = subprocess.run([_bin("ffmpeg"), *args], capture_output=True)
    if p.returncode != 0:
        raise FFmpegError(f"audio decode failed for {path}: {p.stderr.decode(errors='replace')[-200:]}")
    x = np.frombuffer(p.stdout, dtype=np.float32)
    return x if mono else x.reshape(-1, 2)


def write_wav(path: str | Path, x: np.ndarray, sr: int = 48000) -> None:
    """Write float32 PCM (mono (n,) or (n, ch)) as a 32-bit float WAV via ffmpeg."""
    ch = 1 if x.ndim == 1 else x.shape[1]
    data = np.ascontiguousarray(x, dtype=np.float32).tobytes()
    run(["-f", "f32le", "-ar", str(sr), "-ac", str(ch), "-i", "-", "-c:a", "pcm_f32le", str(path)], input=data)


@functools.cache
def encoders() -> set[str]:
    p = subprocess.run([_bin("ffmpeg"), "-hide_banner", "-encoders"], capture_output=True, text=True)
    return {m[1] for m in re.finditer(r"^\s*[VAS][\w.]{5}\s+(\S+)", p.stdout, re.M)}


@functools.cache
def has_working_videotoolbox() -> bool:
    if "h264_videotoolbox" not in encoders():
        return False
    try:
        run(["-f", "lavfi", "-i", "color=black:s=128x72:r=30:d=0.2", "-c:v", "h264_videotoolbox", "-f", "null", "-"])
        return True
    except FFmpegError:
        return False


def loudness(path: str | Path) -> dict[str, float]:
    """Integrated loudness (LUFS) and true peak (dBTP) via the EBU R128 scanner (one scan per file in a `ct qa` run:
    T1 and B1 share it)."""
    return dict(_loudness(path))


@memo
def _loudness(path: str | Path) -> dict[str, float]:
    p = subprocess.run(
        [_bin("ffmpeg"), "-nostdin", "-hide_banner", "-i", str(path), "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
    )
    summary = p.stderr[p.stderr.rfind("Summary:") :]
    i = re.search(r"I:\s+(-?[\d.]+|-inf) LUFS", summary)
    tp = re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", summary)
    if not i or not tp:
        raise FFmpegError(f"could not measure loudness of {path}")
    f = lambda s: float("-inf") if s == "-inf" else float(s)  # noqa: E731
    return {"I": f(i[1]), "TP": f(tp[1])}


@memo
def count_frames(path: str | Path) -> int:
    p = subprocess.run(
        [_bin("ffprobe"), "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
    )
    return int(p.stdout.strip() or 0)
