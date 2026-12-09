"""Beat grid of a music bed, for `bgm: <id>|snap=beat`: picture cuts move to the nearest beat (within BEAT_WIN) so
hard cuts land on the music, the way montage and Shorts editors cut. Narration is untouched: only where the picture
changes moves, a few frames at most, like a tiny J/L cut.

Tempo: autocorrelation of the spectral-flux onset envelope (60-180 BPM, prefers 90-140); phase: the grid offset
with the most onset energy. Cached per file (path + mtime) in memory.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

SR = 22050
HOP = 256
BEAT_WIN = 0.15   # s: a cut moves at most this far
MIN_SHOT = 0.45   # s: snapping never makes a shot shorter than this


@lru_cache(maxsize=8)
def _beats(path: str, mtime: float, seconds: float) -> tuple[float, ...]:
    from . import ffmpeg
    from .bench import onset_flux

    x = ffmpeg.decode_audio(path, sr=SR, mono=True, dur=seconds).astype(np.float32)
    if len(x) < SR * 4:
        return ()
    env = onset_flux(x, SR, hop=HOP)
    env = env - np.convolve(env, np.ones(16) / 16, mode="same")
    env = np.maximum(env, 0)
    fps = SR / HOP
    lags = np.arange(int(fps * 60 / 180), int(fps * 60 / 60) + 1)
    ac = np.array([float(np.dot(env[:-lag], env[lag:])) for lag in lags])
    bpm = 60 * fps / lags
    ac *= np.exp(-0.5 * (np.log2(bpm / 118) / 0.6) ** 2)  # mild prior around 118 BPM
    period = lags[int(np.argmax(ac))]
    phase = int(np.argmax([env[p::period].sum() for p in range(period)]))
    return tuple(float(t) for t in (np.arange(phase, len(env), period) / fps))


def beat_times(path: str | Path, seconds: float) -> list[float]:
    p = Path(path)
    return list(_beats(str(p), p.stat().st_mtime, round(seconds + 2, 1)))


def snap_cuts(F: list[int], beats: list[float], fps: int, fixed: set[int] = frozenset()) -> tuple[list[int], int]:
    """Move interior cut frames F[1..n-1] to the nearest beat within BEAT_WIN, keeping every shot >= MIN_SHOT.
    `fixed` = indexes that must not move (J/L cuts, transitions). Returns (new F, how many moved)."""
    if not beats:
        return F, 0
    b = np.array(beats)
    out = list(F)
    moved = 0
    win, min_f = round(BEAT_WIN * fps), round(MIN_SHOT * fps)
    for i in range(1, len(out) - 1):
        if i in fixed:
            continue
        t = out[i] / fps
        k = int(np.argmin(np.abs(b - t)))
        target = round(b[k] * fps)
        if target == out[i] or abs(target - out[i]) > win:
            continue
        if target - out[i - 1] < min_f or out[i + 1] - target < min_f:
            continue
        out[i] = target
        moved += 1
    return out, moved
