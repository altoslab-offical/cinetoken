"""`ct review <video>`: look at any finished video without putting the video in the agent's context.

Measured failure this replaces (2026-12-08): an agent called read_file on 34 raw .mp4 renders (525 MB), hit 383k
input tokens per turn with zero cache reads and timed out 26 times. Agents never read media files; they read this:

  text   duration, size, fps, loudness/true peak, shot count + average shot length, shortest shots,
         black stretches, silent stretches, flash frames (V1 detector), longest unbroken shot
  image  one JPEG (< 1 MB) of up to 24 tiles: the middle frame of each detected shot (or evenly spaced when a
         shot list would overflow), each labelled with its timestamp

Works on any video (ct renders, other scripts' outputs, downloads). --start/--end review a range.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import ffmpeg
from .flash import BIG, GH, GW, find_flashes

TILES = 24
COLS = 4
TILE_W = 300
MAX_JPEG = 950_000
MAX_SIDE = 1900  # px, longest side of the sheet


def _thumbs(video: Path, start: float, dur: float | None) -> np.ndarray:
    rng = (["-ss", f"{start:.3f}"] if start else []) + (["-t", f"{dur:.3f}"] if dur else [])
    p = subprocess.run([ffmpeg._bin("ffmpeg"), "-nostdin", "-v", "error", *rng, "-i", str(video), "-an", "-vf",
                        f"scale={GW}:{GH}:flags=area,format=rgb24", "-f", "rawvideo", "-"], capture_output=True)
    n = len(p.stdout) // (GW * GH * 3)
    return np.frombuffer(p.stdout[: n * GW * GH * 3], np.uint8).reshape(n, GH, GW, 3).astype(np.float32)


def shots(f: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) frame ranges split at hard changes; flash-length runs merge into their neighbour."""
    if len(f) == 0:
        return []
    d = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2, 3))
    cuts = [0] + [int(i) + 1 for i in np.flatnonzero(d >= BIG)] + [len(f)]
    out: list[tuple[int, int]] = []
    for a, b in zip(cuts, cuts[1:]):
        if b <= a:
            continue
        if out and b - a <= 2:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _stretches(video: Path, filt: str, key: str, start: float, dur: float | None) -> list[tuple[float, float]]:
    rng = (["-ss", f"{start:.3f}"] if start else []) + (["-t", f"{dur:.3f}"] if dur else [])
    media = ["-an", "-vf", filt] if key == "black" else ["-vn", "-af", filt]
    p = subprocess.run([ffmpeg._bin("ffmpeg"), "-nostdin", "-hide_banner", *rng, "-i", str(video), *media, "-f", "null", "-"],
                       capture_output=True, text=True)
    if key == "black":
        return [(float(a) + start, float(b) + start) for a, b in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", p.stderr)]
    ss = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", p.stderr)]
    ee = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", p.stderr)]
    return [(a + start, b + start) for a, b in zip(ss, ee)]


def parse_time(x: str | None) -> float | None:
    """'95', '1:35', '0:01:35.5' -> seconds."""
    if not x:
        return None
    t = 0.0
    for part in x.split(":"):
        t = t * 60 + float(part)
    return t


def _clock(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m)}:{s:04.1f}"


def _font(size: int):
    for name in ("Menlo.ttc", "DejaVuSansMono.ttf", "consola.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _sheet(video: Path, times: list[float], out: Path, aspect: float) -> Path:
    th = int(round(TILE_W / aspect)) if aspect else 169
    rows = (len(times) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * TILE_W, max(1, rows) * (th + 18)), (16, 16, 16))
    draw, font = ImageDraw.Draw(sheet), _font(13)
    for k, t in enumerate(times):
        p = subprocess.run([ffmpeg._bin("ffmpeg"), "-nostdin", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video), "-frames:v", "1",
                            "-vf", f"scale={TILE_W}:{th}", "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
        x, y = (k % COLS) * TILE_W, (k // COLS) * (th + 18)
        if p.stdout:
            import io

            sheet.paste(Image.open(io.BytesIO(p.stdout)).convert("RGB"), (x, y))
        draw.text((x + 4, y + th + 2), _clock(t), fill=(235, 235, 235), font=font)
    if max(sheet.size) > MAX_SIDE:  # image readers refuse very tall sheets (9:16 tiles stack high)
        k = MAX_SIDE / max(sheet.size)
        sheet = sheet.resize((round(sheet.size[0] * k), round(sheet.size[1] * k)), Image.LANCZOS)
    q = 82
    while True:
        sheet.save(out, "JPEG", quality=q, optimize=True)
        if out.stat().st_size <= MAX_JPEG or q <= 40:
            return out
        q -= 12


MIN_TILES = 6  # fewer detected shots than this is a detector miss, not a one-shot video


def sheet_times(sh: list[tuple[int, int]], fps: float, start: float, dur: float) -> list[float]:
    """Tile times: one per detected shot, else evenly spaced. A 9:16 facecam stack (the webcam half never changes)
    hides most cuts from the whole-frame difference, which drew a one-tile sheet (2026-12-12): then 8 even tiles."""
    mids = [start + (a + b) / 2 / fps for a, b in sh]
    if len(mids) > TILES:
        return [start + dur * (k + 0.5) / TILES for k in range(TILES)]
    if len(mids) < MIN_TILES:
        return [start + dur * (k + 0.5) / 8 for k in range(8)]
    return mids


def review(video: Path, out_dir: Path, start: float = 0.0, end: float | None = None) -> tuple[str, Path]:
    info = ffmpeg.media_info(video)
    fps = float(info.get("fps") or 30.0)
    full = float(info.get("dur") or 0.0)
    dur = (min(end, full) - start) if end else (full - start)
    f = _thumbs(video, start, dur if (start or end) else None)
    sh = shots(f)
    lens = [(b - a) / fps for a, b in sh]
    lines = [f"{video.name}: {_clock(full)} total, {info.get('width')}x{info.get('height')} @ {fps:g} fps, "
             f"{video.stat().st_size / 1e6:.1f} MB" + (f"; reviewing {_clock(start)}-{_clock(start + dur)}" if start or end else "")]
    if info.get("has_audio", True):
        try:
            lo = ffmpeg.loudness(video)
            lines.append(f"audio: {lo['I']:.1f} LUFS, true peak {lo['TP']:.1f} dBTP (YouTube target -14 LUFS, peak <= -1)")
        except ffmpeg.FFmpegError:
            lines.append("audio: none or unreadable")
    if lens:
        order = np.argsort(lens)
        lines.append(f"shots: {len(sh)}, average {np.mean(lens):.2f}s, median {np.median(lens):.2f}s, "
                     f"longest {max(lens):.1f}s at {_clock(start + sh[int(order[-1])][0] / fps)}")
        short = [f"{_clock(start + sh[i][0] / fps)} ({lens[i]:.2f}s)" for i in order[:5] if lens[i] < 0.5]
        if short:
            lines.append("shortest: " + ", ".join(short))
    fl = find_flashes(f)
    if fl:
        lines.append("check by eye (designed white flashes/whips look the same here; logo plates and stray frames are defects): " + ", ".join(f"{_clock(start + a / fps)} {n}f {k}" for a, n, k in fl[:10]))
    blk = [x for x in _stretches(video, "blackdetect=d=0.25:pix_th=0.08", "black", start, dur) if x[1] - x[0] >= 0.25]
    if blk:
        lines.append("black: " + ", ".join(f"{_clock(a)}-{_clock(b)}" for a, b in blk[:8]))
    sil = [x for x in _stretches(video, "silencedetect=n=-45dB:d=0.8", "silence", start, dur) if x[1] - x[0] >= 0.8]
    if sil:
        lines.append("silent: " + ", ".join(f"{_clock(a)}-{_clock(b)}" for a, b in sil[:8]))
    mids = sheet_times(sh, fps, start, dur)
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = info.get("width") or 16, info.get("height") or 9
    sheet = _sheet(video, mids, out_dir / f"review_{video.stem}.jpg", w / h)
    lines.append(f"sheet: {sheet} ({sheet.stat().st_size // 1000} KB, {len(mids)} tiles: " +
                 ("one per shot)" if len(mids) == len(sh) else "evenly spaced)"))
    return "\n".join(lines), sheet
