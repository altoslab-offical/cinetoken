"""`ct hype <media>`: the loudest, busiest, most reactive moments of a long recording (streams, podcasts, raw
footage), so an agent picks clips from a 12-line list instead of reading hours of transcript (token cost).

Per second: loudness above the recording's own speaking level, sound events (spectral-flux onsets: yells,
slams, laughter bursts, alerts), speech rate, and reaction words in the transcript when the media was ingested
(bro, no way, what, oh my god, let's go, laughter...). Scores are z-scored within the recording, smoothed over
the window length, and the top non-overlapping windows are printed with their transcript.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from . import ffmpeg

REACT = re.compile(r"\b(bro|bruh|no way|what|wait|oh my god|omg|let'?s go|yo+|nah|hell|crazy|insane|stop|ha(ha)+|lol|lmao|chat|w+ow|holy)\b", re.I)


def _z(x: np.ndarray) -> np.ndarray:
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def signal(path: Path, sr: int = 16000) -> tuple[np.ndarray, np.ndarray]:
    """Per-second loudness (dB) and onset count."""
    x = ffmpeg.decode_audio(path, sr=sr, mono=True).astype(np.float32)
    n = len(x) // sr
    if n < 2:
        return np.zeros(0), np.zeros(0)
    sec = x[: n * sr].reshape(n, sr)
    db = 20 * np.log10(np.sqrt((sec ** 2).mean(axis=1)) + 1e-9)
    from .bench import onset_flux

    flux = onset_flux(x, sr)
    per = sr / 256
    thr = np.median(flux) * 3 + 1
    onsets = np.array([float((flux[int(i * per): int((i + 1) * per)] > thr).sum()) for i in range(n)])
    return db, onsets


def hype(path: Path, sentences=None, top: int = 12, length: float = 20.0) -> list[dict]:
    db, on = signal(path)
    n = len(db)
    if n == 0:
        return []
    speak = np.percentile(db, 60)
    loud = np.clip(db - speak, 0, None)
    words = np.zeros(n)
    react = np.zeros(n)
    text_at: dict[int, list[str]] = {}
    for s in sentences or []:
        for w in s.words or []:
            k = int(w.start)
            if 0 <= k < n:
                words[k] += 1
        k = int(s.start)
        if 0 <= k < n:
            react[k] += len(REACT.findall(s.text))
            text_at.setdefault(k, []).append(s.text)
    score = _z(loud) * 1.0 + _z(on) * 0.8 + (_z(words) * 0.4 if words.any() else 0) + (_z(react) * 0.9 if react.any() else 0)
    L = max(3, int(length))
    win = np.convolve(score, np.ones(L) / L, mode="valid")
    picked: list[dict] = []
    taken = np.zeros(len(win), bool)
    for i in np.argsort(-win):
        if len(picked) >= top:
            break
        if taken[max(0, i - L + 1): i + L].any():
            continue
        taken[i] = True
        peak = i + int(np.argmax(score[i: i + L]))
        lines = [t for k in range(i, i + L) for t in text_at.get(k, [])]
        picked.append({"start": float(i), "end": float(i + L), "peak": float(peak), "score": float(win[i]), "text": " ".join(lines)})
    return sorted(picked, key=lambda d: -d["score"])


def clock(t: float) -> str:
    h, r = divmod(int(t), 3600)
    m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"
