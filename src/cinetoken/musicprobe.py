"""Measure a music bed so an agent can pick one by numbers, not by name (it cannot listen).

Why (2026-12-12): the YouTube Audio Library labels tracks by genre and mood only, and half of an "upbeat R&B" set had
lead vocals, which fight the streamer's voice under a Short. `probe` measures what matters for a bed under speech:
- vocal_db: vocal stem level minus the full mix level (demucs, one 20 s window from the middle). Near 0 dB means
  the vocals carry the track; instrumentals sit far below (they still leak a little energy into the vocal stem).
- bpm: from the same onset autocorrelation the beat snapper uses (beats.py), so the number matches cut snapping.
- energy_db: RMS level of the bed; dyn_db: spread of 2 s block levels (a flat loop vs a build with drops).
- bright: spectral centroid in Hz (dark cinematic beds are low, trap hats and synth leads are high).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SR = 22050
VOCAL_DB_MAX = -10.0  # 2026-12-12, 32 Audio Library tracks: sung tracks -3.7..-8.5 dB, approved beds <= -12 dB


def _rms_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x))) + 1e-9))


def tempo(x: np.ndarray, sr: int = SR) -> float:
    """BPM of a mono signal (60-180, mild prior around 118), the beat snapper's estimator."""
    from .bench import onset_flux

    hop = 256
    env = onset_flux(x, sr, hop=hop)
    env = np.maximum(env - np.convolve(env, np.ones(16) / 16, mode="same"), 0)
    fps = sr / hop
    lags = np.arange(int(fps * 60 / 180), int(fps * 60 / 60) + 1)
    ac = np.array([float(np.dot(env[:-lag], env[lag:])) for lag in lags])
    bpm = 60 * fps / lags
    ac *= np.exp(-0.5 * (np.log2(bpm / 118) / 0.6) ** 2)
    return float(round(bpm[int(np.argmax(ac))], 1))


def brightness(x: np.ndarray, sr: int = SR) -> float:
    """Mean spectral centroid (Hz) over 2048-sample frames."""
    n = 2048
    frames = [x[i:i + n] for i in range(0, len(x) - n, n)]
    if not frames:
        return 0.0
    mag = np.abs(np.fft.rfft(np.array(frames) * np.hanning(n), axis=1))
    freqs = np.fft.rfftfreq(n, 1 / sr)
    c = (mag * freqs).sum(1) / (mag.sum(1) + 1e-9)
    return float(round(np.median(c)))


def dynamics(x: np.ndarray, sr: int = SR, block: float = 2.0) -> float:
    """Spread (dB) of block loudness: under 2 dB is a flat loop, over 5 dB has builds and drops."""
    b = int(sr * block)
    lv = [_rms_db(x[i:i + b]) for i in range(0, len(x) - b, b)]
    return float(round(np.percentile(lv, 90) - np.percentile(lv, 10), 1)) if len(lv) > 2 else 0.0


def vocal_db(path: str | Path, start: float, dur: float = 20.0) -> float | None:
    """Vocal stem level relative to the mix for [start, start + dur]; None when demucs is not installed."""
    from . import ffmpeg, stems

    if not stems.available():
        return None
    x = ffmpeg.decode_audio(str(path), sr=stems.SR_MODEL, mono=False, start=start, dur=dur)
    src = stems.separate(x, shifts=0)
    return float(round(_rms_db(src["vocals"]) - _rms_db(x), 1))


def probe(path: str | Path, vocals: bool = True) -> dict:
    """All measures of one bed file. The vocal window is the middle 20 s (intros are often instrumental)."""
    from . import ffmpeg

    x = ffmpeg.decode_audio(str(path), sr=SR, mono=True).astype(np.float32)
    secs = len(x) / SR
    out = {"secs": round(secs, 1), "bpm": tempo(x), "energy_db": round(_rms_db(x), 1), "dyn_db": dynamics(x),
           "bright": brightness(x)}
    if vocals:
        out["vocal_db"] = vocal_db(path, max(0.0, secs / 2 - 10), min(20.0, secs))
    return out


def has_vocals(p: dict) -> bool:
    return p.get("vocal_db") is not None and p["vocal_db"] > VOCAL_DB_MAX
