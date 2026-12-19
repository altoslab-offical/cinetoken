"""`ct hype <media>`: the moments of a long recording worth clipping (streams, podcasts, raw footage), so an agent
picks from a 12-line list instead of reading hours of transcript (token cost).

What decides the order, best evidence first:
1. The audience. YouTube's "most replayed" curve, when a `<media>.replay.json` sits beside the file
   (`ct hype <media> --yt <id>` fetches it; videos need some views and days before they have one).
2. Laughter, then shouting, heard by Apple's on-device sound classifier (macOS; sounds.swift).
3. Loudness, sound events, speech rate and reaction words: the old score, now only a tie-breaker.

Why (measured 2026-12-16, 24 of Ray's videos against their replay curves, 20 s windows, share of the top 5 picks that
land in the most replayed fifth): random 17 %, old score 30 %, laughter + shouting 41 % with each video scored by
weights fitted on the others. Speech rate and reaction words added nothing. Re-run: scripts/pickbench.py.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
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


SPONSOR = re.compile(r"\b(promo code|use (?:my )?code|sign ?up|link in (?:the |my )?(?:bio|description)|first deposit|deposit match|"
                     r"new users?|sponsor(?:ed)?|download (?:the|their) app|(?:get|win|play your first) \$\d+|\$\d+ (?:bonus|free|in lineups?)|"
                     r"lineups?|sportsbook|prize ?picks?|underdog fantasy|stake\.com|betting app)\b", re.I)
AD_PAD = 15.0  # s around an ad read: the pitch starts before the first keyword and ends after the last


def ad_spans(sentences) -> list[tuple[float, float]]:
    """Sponsor reads in a transcript: two or more sponsor-phrase sentences within 60 s, padded by AD_PAD.
    Why (2026-12-12): an ad read is the loudest, densest talk in a vlog, so hype ranked a sports-betting read first in
    Ray's McDonald's video. Clipping it re-uploads an ad (and promotes gambling). One stray "sign up" is not an ad."""
    hits = [(s.start, s.end) for s in sentences or [] if SPONSOR.search(s.text or "")]
    spans: list[list[float]] = []
    for a, b in hits:
        if spans and a - spans[-1][1] <= 60:
            spans[-1][1], spans[-1][2] = max(spans[-1][1], b), spans[-1][2] + 1
        else:
            spans.append([a, b, 1])
    return [(max(0.0, a - AD_PAD), b + AD_PAD) for a, b, n in spans if n >= 2]


SWIFT_SRC = Path(__file__).with_name("sounds.swift")
LAUGH = ("laughter", "giggling", "belly_laugh", "chuckle_chortle")
SHOUT = ("screaming", "shout", "yell", "battle_cry", "whoop", "children_shouting")
W_LAUGH, W_SHOUT, W_OLD, W_CROWD = 1.0, 0.7, 0.1, 4.0
OPENING = 30.0  # s: every video's opening is replayed because people land there, not because it is a highlight


def sounds_bin() -> Path | None:
    from .project import home

    out = home() / "bin" / "ctsounds"
    if out.exists() and out.stat().st_mtime >= SWIFT_SRC.stat().st_mtime:
        return out
    if not shutil.which("swiftc"):
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(["swiftc", "-O", str(SWIFT_SRC), "-o", str(out)], capture_output=True)
    return out if p.returncode == 0 and out.exists() else None


def parse_sounds(text: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-second laughter and shouting confidence from the classifier's lines (one line per 2 s window)."""
    laugh, shout = np.zeros(n), np.zeros(n)
    for line in text.splitlines():
        t, _, labels = line.partition(",")
        d = dict(x.split("=") for x in labels.split(";") if "=" in x)
        k = int(float(t))
        laugh[k: k + 2] = max(float(d.get(x, 0)) for x in LAUGH)
        shout[k: k + 2] = max(float(d.get(x, 0)) for x in SHOUT)
    return laugh, shout


def sounds(path: Path, n: int) -> tuple[np.ndarray, np.ndarray] | None:
    """None where the classifier is not available (not macOS, no swiftc): the old score then decides alone."""
    exe = sounds_bin()
    if exe is None:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "a.wav"  # the classifier reads no webm/mkv
        ffmpeg.run(["-y", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)])
        p = subprocess.run([str(exe), str(wav)], capture_output=True, text=True)
    return parse_sounds(p.stdout, n) if p.returncode == 0 and p.stdout else None


def replay_file(path: Path) -> Path:
    return path.with_name(path.name.split(".")[0] + ".replay.json")


def fetch_replay(yt: str, path: Path) -> int:
    """Save YouTube's most-replayed curve beside the media (metadata only, no download). Returns the number of points."""
    if not re.fullmatch(r"[\w-]{11}", yt):
        raise ValueError(f"not a YouTube id: {yt!r}")
    p = subprocess.run(["yt-dlp", "--ignore-config", "--skip-download", "--no-warnings", "--print", "%(heatmap)j", "--", yt], capture_output=True, text=True)
    if p.returncode != 0:
        raise ValueError(f"could not read {yt}: {p.stderr.strip()[-160:]}")
    curve = json.loads(p.stdout.strip().splitlines()[-1]) or []
    if isinstance(curve, list) and curve:
        replay_file(path).write_text(json.dumps([[round(c["start_time"], 2), round(c["end_time"], 2), round(c["value"], 4)] for c in curve]))
        return len(curve)
    return 0


def replay(path: Path, n: int) -> np.ndarray | None:
    """Per-second rank (0 to 1) of how often viewers replay that second, opening left out; None without a curve."""
    f = replay_file(path)
    if not f.exists():
        return None
    v = np.zeros(n)
    for a, b, x in json.loads(f.read_text()):
        v[int(a): int(np.ceil(b))] = x
    v[: int(min(max(OPENING, 0.02 * n), n / 4))] = 0
    return np.searchsorted(np.sort(v), v, side="left") / max(1, n)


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
    path = Path(path)
    heard, crowd = sounds(path, n), replay(path, n)
    if heard is not None and (heard[0].any() or heard[1].any()):
        score = score * W_OLD + _z(heard[0]) * W_LAUGH + _z(heard[1]) * W_SHOUT
    if crowd is not None:
        score = score + _z(crowd) * W_CROWD
    L = max(3, int(length))
    win = np.convolve(score, np.ones(L) / L, mode="valid")
    for a, b in ad_spans(sentences):  # never offer a window that touches a sponsor read
        win[max(0, int(a) - L + 1): max(0, int(b) + 1)] = -np.inf
    picked: list[dict] = []
    taken = np.zeros(len(win), bool)
    for i in np.argsort(-win):
        if len(picked) >= top or not np.isfinite(win[i]):
            break
        if taken[max(0, i - L + 1): i + L].any():
            continue
        taken[i] = True
        peak = i + int(np.argmax(score[i: i + L]))
        lines = [t for k in range(i, i + L) for t in text_at.get(k, [])]
        picked.append({"start": float(i), "end": float(i + L), "peak": float(peak), "score": float(win[i]), "laugh": float(heard[0][i: i + L].mean()) if heard else None,
                       "replay": float(crowd[i: i + L].mean()) if crowd is not None else None, "text": " ".join(lines)})
    return sorted(picked, key=lambda d: -d["score"])


def clock(t: float) -> str:
    h, r = divmod(int(t), 3600)
    m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def why(h: dict) -> str:
    """Short evidence for one pick: how it ranks with viewers, how much laughter it holds."""
    out = []
    if h.get("replay") is not None:
        out.append(f"replays top {max(1, round((1 - h['replay']) * 100))}%")
    if h.get("laugh"):
        out.append(f"laugh {h['laugh']:.2f}")
    return f" [{', '.join(out)}]" if out else ""
