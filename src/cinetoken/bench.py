"""`ct bench`: measure any finished video's edit grammar from the picture and sound alone, so reference videos
(top creators) and our own renders are measured the same way, then compare a cut with a reference profile.

Owner goal 2026-12-09: "verify that cuts made with this tool can match top KOLs like MrBeast". What a video file
can show about the EDIT (not the filming, the budget or the idea) is measured here:

  pace      cuts/min, average + median shot length, share of shots under 1 s, longest shot, first cut,
            cuts in the first 30 s, visual events/min (cuts + punch-ins + graphics popping + flashes)
  picture   motion inside shots, saturation, brightness, faces on screen (share, size)
  text      share of seconds with on-screen text (captions/titles), words per minute, text inside the first 3 s
  sound     loudness, speech share, silent share, sound events/min (sfx / hits / punctuation proxy)

Profiles (`ct bench <refs...> --save NAME`) keep each metric's reference range; `ct bench <video> --vs NAME`
scores a cut against it. Edit header `bench: NAME` adds QA check B1 (style: advises, never blocks).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import ffmpeg
from .critique import Check
from .filememo import memo
from .flash import GH, GW

SWIFT_SRC = Path(__file__).with_name("vision.swift")
EVENT_DIFF = 14.0   # mean abs RGB diff between frames that reads as a visual event (punch, pop, flash, cut)
EVENT_GAP = 0.25    # s: events closer than this merge

# metric -> (label, unit, how the band is used): "both" = stay inside, "floor" = at least, "ceil" = at most
METRICS: dict[str, tuple[str, str, str]] = {
    "cuts_per_min": ("cuts per minute", "/min", "floor"),
    "asl": ("average shot length", "s", "ceil"),
    "shot_p50": ("median shot length", "s", "ceil"),
    "short_share": ("shots under 1 s", "%", "both"),
    "longest_shot": ("longest shot", "s", "ceil"),
    "events_per_min": ("visual events per minute", "/min", "floor"),
    "first_cut": ("first cut", "s", "ceil"),
    "cuts_first30": ("cuts in the first 30 s", "", "floor"),
    "motion": ("motion inside shots", "", "floor"),
    "saturation": ("saturation", "", "floor"),
    "brightness": ("brightness", "", "floor"),
    "face_share": ("seconds with a face", "%", "floor"),
    "text_share": ("seconds with on-screen text", "%", "floor"),
    "text_first3": ("text in the first 3 s", "", "floor"),
    "speech_share": ("speech share", "%", "floor"),
    "silent_share": ("silent share", "%", "ceil"),
    "sound_events_per_min": ("sound events per minute", "/min", "floor"),
    "dropouts_per_min": ("punchline drop-outs per minute", "/min", "floor"),
    "bass_hits_per_min": ("bass hits per minute", "/min", "floor"),
    "level_contrast": ("loud/quiet contrast", "dB", "both"),
    "lufs": ("loudness", "LUFS", "both"),
}
PCT = {"short_share", "face_share", "text_share", "speech_share", "silent_share"}


def vision_bin() -> Path | None:
    from .project import home

    out = home() / "bin" / "ctvision"
    if out.exists() and out.stat().st_mtime >= SWIFT_SRC.stat().st_mtime:
        return out
    if not shutil.which("swiftc"):
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(["swiftc", "-O", str(SWIFT_SRC), "-o", str(out)], capture_output=True)
    return out if p.returncode == 0 and out.exists() else None


def _frames(video: Path, dur: float | None) -> tuple[np.ndarray, float]:
    info = ffmpeg.media_info(video)
    fps = float(info.get("fps") or 30.0)
    if not dur:  # the whole file: the same decode V1 makes (shared inside a `ct qa` run)
        from .flash import thumbs_u8

        return thumbs_u8(video), fps
    rng = ["-t", f"{dur:.3f}"] if dur else []
    p = subprocess.run([ffmpeg._bin("ffmpeg"), "-nostdin", "-v", "error", *rng, "-i", str(video), "-an", "-vf",
                        f"scale={GW}:{GH}:flags=area,format=rgb24", "-f", "rawvideo", "-"], capture_output=True)
    n = len(p.stdout) // (GW * GH * 3)
    return np.frombuffer(p.stdout[: n * GW * GH * 3], np.uint8).reshape(n, GH, GW, 3), fps


def active_region(f: np.ndarray) -> np.ndarray:
    """Crop away a static template (a 9:16 clip inside a fixed 16:9 frame, a permanent border or banner):
    cuts and events are measured where the picture actually changes."""
    sub = f[:: max(1, len(f) // 400)].astype(np.float32)
    live = sub.std(axis=0).mean(axis=2) > 6.0
    if live.mean() > 0.85 or not live.any():
        return f
    cols, rows = np.flatnonzero(live.mean(axis=0) > 0.3), np.flatnonzero(live.mean(axis=1) > 0.3)
    if len(cols) < 3 or len(rows) < 3:
        return f
    return f[:, rows[0]: rows[-1] + 1, cols[0]: cols[-1] + 1]


def _diffs(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per neighbouring frame pair: mean abs RGB change, and 1 - correlation of the mean-removed luma (structure
    change, insensitive to how dark the footage is). 2000 frames at a time (uint8 in, small float out)."""
    d_out, c_out = [], []
    for a in range(0, len(f) - 1, 2000):
        c = f[a: a + 2001].astype(np.float32)
        d_out.append(np.abs(np.diff(c, axis=0)).mean(axis=(1, 2, 3)))
        y = c.mean(axis=3).reshape(len(c), -1)
        y -= y.mean(axis=1, keepdims=True)
        y /= np.linalg.norm(y, axis=1, keepdims=True) + 1e-6
        c_out.append(1.0 - (y[1:] * y[:-1]).sum(axis=1))
    return (np.concatenate(d_out), np.concatenate(c_out)) if d_out else (np.zeros(0), np.zeros(0))


CUT_STRUCT = 0.55   # 1 - correlation above this is a new picture...
CUT_MIN_DIFF = 4.0  # ...as long as something actually changed (noise on a flat frame is not a cut)


def _shots_from(d: np.ndarray, n: int, struct: np.ndarray | None = None) -> list[tuple[int, int]]:
    from .review import BIG

    hit = d >= BIG
    if struct is not None:
        hit |= (struct >= CUT_STRUCT) & (d >= CUT_MIN_DIFF)
    cuts = [0] + [int(i) + 1 for i in np.flatnonzero(hit)] + [n]
    out: list[tuple[int, int]] = []
    for a, b in zip(cuts, cuts[1:]):
        if b <= a:
            continue
        if out and b - a <= 2:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


@memo
def vision_full(video: Path) -> list[dict] | None:
    """_vision over the whole file in its own temp dir: what `ct qa` prefetches while the stems run."""
    with tempfile.TemporaryDirectory(prefix="ctbench_") as td:
        return _vision(video, None, Path(td))


def _vision(video: Path, dur: float | None, tmp: Path) -> list[dict] | None:
    b = vision_bin()
    if b is None:
        return None
    rng = ["-t", f"{dur:.3f}"] if dur else []
    subprocess.run([ffmpeg._bin("ffmpeg"), "-nostdin", "-v", "error", *rng, "-i", str(video), "-an",
                    "-vf", "fps=1,scale=640:-2", "-q:v", "4", str(tmp / "s_%05d.jpg")], capture_output=True)
    paths = sorted(tmp.glob("s_*.jpg"))
    out: list[dict] = []
    for k in range(0, len(paths), 200):
        p = subprocess.run([str(b), *map(str, paths[k:k + 200])], capture_output=True, text=True, encoding="utf-8")
        for line in p.stdout.splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    out.sort(key=lambda d: d.get("path", ""))
    return out


def onset_flux(x: np.ndarray, sr: int, hop: int = 256, win: int = 1024) -> np.ndarray:
    """Spectral flux per hop, computed 10 s at a time so an hour of audio stays a few MB of working memory."""
    out = []
    step = sr * 10
    win_fn = np.hanning(win).astype(np.float32)
    prev = None
    for a in range(0, max(1, len(x) - win), step):
        seg = x[a: a + step + win]
        fr = (len(seg) - win) // hop
        if fr < 1:
            break
        fr = min(fr, step // hop)
        idx = np.arange(win)[None, :] + hop * np.arange(fr)[:, None]
        mag = np.log1p(np.abs(np.fft.rfft(seg[idx] * win_fn, axis=1)).astype(np.float32) * 50)
        if prev is not None:
            mag = np.vstack([prev[None, :], mag])
        out.append(np.maximum(np.diff(mag, axis=0), 0).sum(axis=1))
        prev = mag[-1]
    return np.concatenate(out) if out else np.zeros(0, np.float32)


@memo
def pcm16k(video: Path) -> np.ndarray:
    """The whole soundtrack, mono 16 kHz (read-only): prefetched by `ct qa`."""
    x = ffmpeg.decode_audio(video, sr=16000, mono=True)
    x.flags.writeable = False
    return x


def _audio(video: Path, dur: float | None) -> dict[str, float]:
    sr = 16000
    try:
        x = ffmpeg.decode_audio(video, sr=sr, mono=True, dur=dur) if dur else pcm16k(video)
    except Exception:
        return {}
    if x is None or len(x) < sr:
        return {}
    x = x.astype(np.float32)
    secs = len(x) / sr
    w = sr // 10
    n = len(x) // w
    rms = np.sqrt((x[: n * w].reshape(n, w) ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    ref = np.percentile(db, 90)
    silent = float((db < ref - 30).mean())
    # sound events: spectral-flux onsets (hits, sfx, stingers, punctuation), at most one per 150 ms
    flux = onset_flux(x, sr)
    med = np.median(flux)
    mad = np.median(np.abs(flux - med)) + 1e-9
    thr = med + 6 * mad
    peaks, last = 0, -1e9
    min_gap = int(0.15 * sr / 256)
    for i in range(1, len(flux) - 1):
        if flux[i] > thr and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1] and i - last >= min_gap:
            peaks += 1
            last = i
    speech = float("nan")
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        ts = get_speech_timestamps(x, VadOptions(min_silence_duration_ms=300))
        speech = sum(t["end"] - t["start"] for t in ts) / len(x)
    except Exception:
        pass
    out = {"silent_share": silent, "sound_events_per_min": peaks / (secs / 60), "speech_share": speech}
    out.update(_sound_design(x, sr, db))
    try:
        out["lufs"] = ffmpeg.loudness(video)["I"] if not dur else float("nan")
    except ffmpeg.FFmpegError:
        pass
    return out


def _sound_design(x: np.ndarray, sr: int, db: np.ndarray) -> dict[str, float]:
    """How a video uses sound beyond 'how many hits' (Antigravity request 2026-12-09):
    dropouts_per_min  a sudden 0.2-1.5 s cut to near-silence and back (the punchline audio blackout)
    bass_hits_per_min sub/low thumps (20-150 Hz) 9 dB above the last 2 s (vine booms, bass-boosted hits, drops)
    level_contrast    p95 - p10 of the 400 ms level, silence excluded (ducked beds vs drops, quiet vs loud)
    Sound-effect *kinds* (which meme sound) are not recognised: that needs a trained classifier."""
    secs = len(x) / sr
    out: dict[str, float] = {}
    # drop-outs, on the 100 ms level track
    n = len(db)
    drops, k = 0, 10
    while k < n - 2:
        base = float(np.median(db[k - 10:k]))
        if db[k] < base - 18 and base > np.percentile(db, 40):
            j = k
            while j < n and db[j] < base - 12 and j - k < 16:
                j += 1
            if 2 <= j - k <= 15 and j < n and db[j] > base - 8:
                drops += 1
                k = j + 5
                continue
        k += 1
    out["dropouts_per_min"] = drops / (secs / 60)
    # bass hits: low-band energy per 50 ms
    w = sr // 20
    m = len(x) // w
    if m > 40:
        frames = x[: m * w].reshape(m, w) * np.hanning(w)
        spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        f = np.fft.rfftfreq(w, 1 / sr)
        low = 10 * np.log10(spec[:, (f >= 20) & (f <= 150)].sum(axis=1) + 1e-12)
        hits, last = 0, -100
        for i in range(40, m - 1):
            if low[i] >= low[i - 1] and low[i] >= low[i + 1] and low[i] > np.median(low[i - 40:i]) + 9 and i - last >= 5:
                hits += 1
                last = i
        out["bass_hits_per_min"] = hits / (secs / 60)
    # contrast over 400 ms windows, silence excluded
    q = len(db) // 4
    if q > 10:
        st = db[: q * 4].reshape(q, 4).mean(axis=1)
        st = st[st > np.percentile(db, 90) - 30]
        if len(st) > 10:
            out["level_contrast"] = float(np.percentile(st, 95) - np.percentile(st, 10))
    return out


def measure(video: Path, dur: float | None = None, log=print) -> dict[str, float]:
    from .jobs import heavy

    with heavy("bench"):
        return _measure(video, dur)


def _measure(video: Path, dur: float | None = None) -> dict[str, float]:
    f, fps = _frames(video, dur)
    if len(f) < 2:
        raise ValueError(f"no frames in {video}")
    secs = len(f) / fps
    f = active_region(f)
    d, struct = _diffs(f)
    sh = _shots_from(d, len(f), struct)
    lens = np.array([(b - a) / fps for a, b in sh])
    cuts = [a / fps for a, _ in sh[1:]]
    ev, last = 0, -1e9
    for i in np.flatnonzero((d >= EVENT_DIFF) | ((struct >= CUT_STRUCT) & (d >= CUT_MIN_DIFF))):
        t = (i + 1) / fps
        if t - last >= EVENT_GAP:
            ev += 1
            last = t
    cut_set = {a for a, _ in sh[1:]}
    inside = np.array([d[i] for i in range(len(d)) if (i + 1) not in cut_set and d[i] < EVENT_DIFF])
    sub = f[::max(1, int(fps // 2))].astype(np.float32)
    hsv_s = (sub.max(axis=3) - sub.min(axis=3)) / (sub.max(axis=3) + 1e-3)
    m = {
        "duration": secs,
        "cuts_per_min": len(cuts) / (secs / 60),
        "asl": float(lens.mean()),
        "shot_p50": float(np.median(lens)),
        "short_share": float((lens < 1.0).mean()),
        "longest_shot": float(lens.max()),
        "events_per_min": ev / (secs / 60),
        "first_cut": cuts[0] if cuts else secs,
        "cuts_first30": float(sum(c < 30 for c in cuts)),
        "motion": float(inside.mean()) if len(inside) else 0.0,
        "saturation": float(hsv_s.mean()),
        "brightness": float(sub.mean() / 255),
    }
    if dur:
        with tempfile.TemporaryDirectory(prefix="ctbench_") as td:
            vis = _vision(video, dur, Path(td))
    else:
        vis = vision_full(video)
    if vis:
        n = len(vis)
        m["face_share"] = sum(bool(v["faces"]) for v in vis) / n
        texty = [v for v in vis if any(len(t[4].strip()) >= 2 for t in v["text"])]
        m["text_share"] = len(texty) / n
        m["text_first3"] = float(any(any(len(t[4].strip()) >= 2 for t in v["text"]) for v in vis[:3]))
    a = _audio(video, dur)
    m.update({k: v for k, v in a.items() if v == v})
    return m


def save_profile(name: str, measures: list[dict[str, float]], sources: list[str]) -> Path:
    from .project import home

    prof = {"name": name, "sources": sources, "metrics": {}}
    for k in METRICS:
        vals = [mm[k] for mm in measures if k in mm]
        if vals:
            prof["metrics"][k] = {"min": min(vals), "max": max(vals), "mean": float(np.mean(vals)), "p50": float(np.median(vals))}
    d = home() / "bench"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.json"
    p.write_text(json.dumps(prof, indent=1), encoding="utf-8")
    return p


SHIPPED = Path(__file__).with_name("bench_profiles")  # measured 2026-12-09 (numbers only; the videos were deleted)


def load_profile(name: str) -> dict | None:
    """Your own profile (~/.cinetoken/bench) first, else the shipped one (mrbeast_long, mrbeast_shorts, ref_*)."""
    from .project import home

    for p in (home() / "bench" / f"{name}.json", SHIPPED / f"{name}.json"):
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def profiles() -> list[str]:
    from .project import home

    names = {p.stem for d in (home() / "bench", SHIPPED) if d.exists() for p in d.glob("*.json")}
    return sorted(names)


FLOOR_K, CEIL_K = 0.80, 1.25  # "on par" = at least 80 % of the reference average (floors), at most 125 % (ceilings)


SLACK = {"silent_share": 0.03, "short_share": 0.05, "first_cut": 0.5, "text_first3": 0.0}
INFO_ONLY = {"lufs"}  # masters differ (MrBeast files sit near -7 LUFS; YouTube turns them down to ~-14): shown, not scored


def center(r: dict) -> float:
    """A metric's typical reference value: the median when the profile has one (market samples have outliers: one
    hit whose first cut is at 24 s pulls the mean of 20 to 4.6 s while the median is 2.7 s), else the mean."""
    return r.get("p50", r["mean"])


def target(k: str, r: dict) -> tuple[float, float]:
    """(low, high) a cut must stay within to be on par with the references' typical video (not their weakest)."""
    how = METRICS[k][2]
    mean = center(r)
    slack = SLACK.get(k, 0.0)
    if how == "floor":
        return min(mean * FLOOR_K, mean - slack), float("inf")
    if how == "ceil":
        return float("-inf"), max(mean * CEIL_K, mean + slack)
    lo, hi = r["min"], r["max"]
    span = max(hi - lo, abs(mean) * 0.10, 0.02 if k in PCT else 0.05)
    lo, hi = min(lo - 0.15 * span, mean - abs(mean) * 0.3), max(hi + 0.15 * span, mean + abs(mean) * 0.3)
    return (max(lo, 0.0), min(hi, 1.0)) if k in PCT else (lo, hi)


def compare(m: dict[str, float], prof: dict) -> list[tuple[str, float, float, float, bool]]:
    """[(metric, value, low, high, ok)] for every metric the profile and the measurement share."""
    out = []
    for k in METRICS:
        r = prof["metrics"].get(k)
        if r is None or k not in m or k in INFO_ONLY:
            continue
        lo, hi = target(k, r)
        v = m[k]
        out.append((k, v, lo, hi, lo <= v <= hi))
    return out


def _fmt(k: str, v: float) -> str:
    return f"{v * 100:.0f}%" if k in PCT else f"{v:.2f}"


def report(m: dict[str, float], prof: dict | None = None) -> str:
    lines = []
    if prof is None:
        for k, (label, unit, _) in METRICS.items():
            if k in m:
                lines.append(f"{label}: {_fmt(k, m[k])}{'' if k in PCT else (' ' + unit if unit else '')}")
        return "\n".join(lines)
    rows = compare(m, prof)
    hit = sum(r[4] for r in rows)
    lines.append(f"vs {prof['name']}: {hit}/{len(rows)} metrics on par ({hit / max(1, len(rows)):.0%})")
    for k, v, lo, hi, ok in rows:
        how = METRICS[k][2]
        target = f">= {_fmt(k, lo)}" if how == "floor" else f"<= {_fmt(k, hi)}" if how == "ceil" else f"{_fmt(k, lo)}..{_fmt(k, hi)}"
        lines.append(f"  {'ok ' if ok else 'OFF'} {METRICS[k][0]}: {_fmt(k, v)} (reference {target})")
    return "\n".join(lines)


def b1_bench(video: Path, name: str) -> Check:
    prof = load_profile(name)
    if prof is None:
        return Check("B1", "benchmark", False, [f"no bench profile '{name}': ct bench <reference videos> --save {name}"])
    m = measure(video)
    rows = compare(m, prof)
    off = [r for r in rows if not r[4]]
    lines = report(m, prof).splitlines()
    return Check("B1", "benchmark", len(off) <= max(1, len(rows) // 8), [lines[0]] + [x for x in lines[1:] if x.strip().startswith("OFF")])
