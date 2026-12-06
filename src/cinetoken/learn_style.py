"""`ct learn-style`: measure reference videos -> a `.rig.toon` the linter and renderer use.

What is measured (and how far to trust it)
  picture  PySceneDetect AdaptiveDetector cuts -> ASL, median, spread (cv), the first
           15 s (hook) ASL, p95 hold.                          solid on edited video
  speech   faster-whisper segments (VAD) -> words per minute, pause lengths, the share
           of cuts that land mid-sentence (J/L cutting habit).  solid
  mix      level of non-speech stretches relative to speech -> music bed level.
                                                                heuristic
  look     luma percentiles, saturation, mean -> contrast/lift/saturation/exposure of
           the grade.                                           a starting point only:
           a different source shot under different light changes these more than the
           channel's own grade does
It never copies anything out of the references: only numbers go in the rig file.
Validate on known material first: `ct learn-style renders/preview.mp4` should report
the ASL and WPM that `ct lint` (I201) and `ct voice` printed for that edit.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

from . import ffmpeg
from .ingest import detect_scenes, film_lines
from .project import home
from .rigs import RIGS


def _clamp(x: float, lo: float, hi: float) -> float:
    return float(min(hi, max(lo, x)))


def _shots(path: Path, dur: float) -> list[float]:
    sc = detect_scenes(path, dur)
    return [b - a for a, b in sc if b - a > 1 / 30]


def _look(path: Path, dur: float, n: int = 36) -> dict:
    lum, sat = [], []
    for k in range(n):
        t = dur * (k + 0.5) / n
        raw = ffmpeg.run_bytes(["-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1", "-vf", "scale=160:90", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]) if hasattr(ffmpeg, "run_bytes") else None
        if raw is None:
            import subprocess

            raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v", "1", "-vf", "scale=160:90",
                                  "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
        if len(raw) != 160 * 90 * 3:
            continue
        x = np.frombuffer(raw, np.uint8).reshape(90, 160, 3).astype(np.float32) / 255
        y = x @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        if y.mean() < 0.03:  # black frames (fades, cards) say nothing about the grade
            continue
        lum.append(y.ravel())
        mx, mn = x.max(axis=2), x.min(axis=2)
        sat.append(float(np.mean(np.where(mx > 1e-3, (mx - mn) / np.maximum(mx, 1e-3), 0))))
    if not lum:
        return {}
    L = np.concatenate(lum)
    return {"luma_mean": float(L.mean()), "p2": float(np.percentile(L, 2)), "p98": float(np.percentile(L, 98)), "sat": float(np.mean(sat))}


def _speech(path: Path, model: str) -> list[tuple[float, float, str]]:
    return film_lines(path, model, "en" if model.endswith(".en") else None)


def _mix(path: Path, segs: list[tuple[float, float, str]], dur: float) -> dict:
    x = ffmpeg.decode_audio(path, sr=16000)
    if x.size == 0:
        return {}
    hop = 1600  # 100 ms
    n = x.size // hop
    rms = 20 * np.log10(np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-9)
    speech = np.zeros(n, bool)
    for a, b, _ in segs:
        speech[int(a * 10) : int(b * 10) + 1] = True
    quiet_floor = -70
    sp = rms[speech & (rms > quiet_floor)]
    out: dict = {}
    if sp.size >= 20:
        # pauses between phrases: quiet runs (>= 20 dB under speech) of 0.1-2 s inside talk
        thr = float(np.median(sp)) - 20
        runs, k = [], 0
        for v, s_ in zip(rms, speech):
            if s_ and v < thr:
                k += 1
            else:
                if 1 <= k <= 20:
                    runs.append(k / 10)
                k = 0
        if runs:
            out["pause_median"] = float(np.median(runs))
    ns = rms[~speech & (rms > quiet_floor)]
    if sp.size >= 20 and ns.size >= 30:  # enough music-only stretches to judge the bed
        out["speech_db"] = float(np.median(sp))
        out["nonspeech_db"] = float(np.percentile(ns, 25))  # low quartile: bed, not hits
    return out


def measure(path: Path, model: str = "small.en", log=print) -> dict:
    info = ffmpeg.probe(path)
    dur = float(info["format"]["duration"])
    log(f"  {path.name}: {dur:.0f}s scenes…")
    shots = _shots(path, dur)
    log(f"  {path.name}: speech…")
    segs = _speech(path, model)
    starts = np.cumsum([0.0] + shots[:-1])
    m: dict = {"file": path.name, "dur": round(dur, 1), "shots": len(shots)}
    if shots:
        m["asl"] = statistics.fmean(shots)
        m["median"] = statistics.median(shots)
        m["cv"] = statistics.pstdev(shots) / m["asl"] if m["asl"] else 0.0
        m["p95"] = float(np.percentile(shots, 95))
        hook = [d for s, d in zip(starts, shots) if s < 15.0]  # same window as lint W120
        m["hook_asl"] = statistics.fmean(hook) if hook else m["asl"]
    if segs:
        words = sum(len(t.split()) for _, _, t in segs)
        talk = sum(b - a for a, b, _ in segs)
        m["wpm"] = words / (talk / 60) if talk else 0.0
        m["speech_share"] = talk / dur
        cuts = [float(c) for c in starts[1:]]
        bounds = sorted({round(a, 2) for a, _, _ in segs} | {round(b, 2) for _, b, _ in segs})
        inside = [c for c in cuts if any(a + 0.25 < c < b - 0.25 for a, b, _ in segs)]
        m["cuts_mid_sentence"] = len(inside) / len(cuts) if cuts else 0.0
        near = [min(abs(c - b) for b in bounds) for c in cuts if bounds]
        m["cut_to_boundary_median"] = statistics.median(near) if near else 0.0
    m.update(_mix(path, segs, dur))
    m.update(_look(path, dur))
    return m


def to_rig(ms: list[dict], name: str, base: str) -> dict:
    def avg(k: str) -> float | None:
        v = [m[k] for m in ms if k in m]
        return float(statistics.fmean(v)) if v else None

    rig: dict = {"rig": name, "base": base if base in RIGS else "essay_noir", "learned_from": [m["file"] for m in ms]}
    pace: dict = {}
    if (asl := avg("asl")) is not None:
        pace["asl"] = round(asl, 2)
        pace["max_hold"] = round(_clamp(avg("p95") or asl * 2, 3.5, 9.0), 1)
        pace["hook_asl"] = round(_clamp((avg("hook_asl") or asl) * 1.15, 1.5, 6.0), 2)
        pace["cv_min"] = round(_clamp((avg("cv") or 0.4) * 0.75, 0.15, 0.6), 2)
    if (pm := avg("pause_median")) is not None:
        pace["pace"] = "tight" if pm < 0.45 else "natural"
    if pace:
        rig["pace"] = pace
    sp, ns = avg("speech_db"), avg("nonspeech_db")
    if sp is not None and ns is not None:
        rig["mix"] = {"bgm_gain_db": round(_clamp(ns - sp - 2.0, -28.0, -10.0), 1)}
    if (p98 := avg("p98")) is not None:
        p2, mean, sat = avg("p2") or 0.0, avg("luma_mean") or 0.45, avg("sat") or 0.3
        rig["grade"] = {
            "contrast": round(_clamp((p98 - p2 - 0.62) * 0.9, 0.05, 0.4), 3),
            "lift": round(_clamp(p2 - 0.015, 0.0, 0.05), 3),
            "saturation": round(_clamp(0.55 + sat * 1.5, 0.55, 1.15), 2),
            "exposure": round(_clamp((mean - 0.42) * 0.25, -0.06, 0.06), 3),
        }
    rig["measured"] = [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()} for m in ms]
    return rig


def learn(videos: list[Path], name: str, base: str = "essay_noir", model: str = "small.en", log=print) -> Path:
    import toon_format

    if not videos:
        raise ValueError("give at least one reference video")
    ms = []
    for v in videos:
        if not v.exists():
            raise FileNotFoundError(v)
        ms.append(measure(v, model, log))
    rig = to_rig(ms, name, base)
    out = home() / "rigs" / f"{name}.rig.toon"
    out.parent.mkdir(parents=True, exist_ok=True)
    measured = rig.pop("measured")
    text = toon_format.encode(rig) + "\n# measured (read-only, for humans):\n" + "\n".join("# " + json.dumps(m) for m in measured) + "\n"
    out.write_text(text)
    log(f"learn-style: {name} <- {len(videos)} video(s)")
    return out
