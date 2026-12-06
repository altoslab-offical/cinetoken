"""`ct voice`: a script with sentence anchors -> voice-over WAV + exact sentence timings.

Script format (the us-essay-scriptwriter skill's output):
    #s01 [clip: ring vanish frame] At two hours and seventeen minutes ...
    #s02 [still: close-up hand] That isn't a continuity error.
    <blank line = paragraph break: a longer breath>
`[cue]` brackets are stage directions for the editor: kept in the sidecar, never spoken.

Because we synthesize sentence by sentence we *know* every boundary, so the sidecar
`vo_<name>.wav.align.json` replaces transcription entirely (ct ingest reads it).

Engine: Kokoro-82M (Apache-2.0 weights) via kokoro-onnx on CPU. Honest limit: a
synthetic narrator is the weakest part of a monetization case; record the same script
yourself and `ct ingest` aligns it with Whisper instead (same sentence IDs).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import ffmpeg
from .project import home

SR_OUT = 48000
GAP_SENT = 0.30
GAP_PARA = 0.70
_LINE = re.compile(r"^#?(s\d+)\s*(?:\[([^\]]*)\])?\s*(.*)$")


@dataclass
class Line:
    id: str
    text: str
    cue: str
    para_break: bool  # a blank line precedes this sentence


def parse_script(text: str) -> list[Line]:
    out: list[Line] = []
    pending_break = False
    auto = 0
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            pending_break = bool(out)
            continue
        if s.startswith("# ") or s == "#":
            continue
        m = _LINE.match(s)
        if m and m[3]:
            sid, cue, body = m[1], m[2] or "", m[3]
        else:
            auto += 1
            sid, cue, body = f"s{len(out) + 1:02d}", "", re.sub(r"\[[^\]]*\]", "", s)
        body = re.sub(r"\[[^\]]*\]", "", body).strip()
        if body:
            out.append(Line(sid, body, cue.strip(), pending_break))
        pending_break = False
    return out


def _trim(x: np.ndarray, sr: int, rel_db: float = -42.0) -> np.ndarray:
    if x.size == 0:
        return x
    win = max(1, int(0.01 * sr))
    env = np.sqrt(np.convolve(x.astype(np.float64) ** 2, np.ones(win) / win, mode="same"))
    idx = np.nonzero(env > env.max() * 10 ** (rel_db / 20))[0]
    if not idx.size:
        return x
    a = max(0, idx[0] - int(0.02 * sr))
    b = min(x.size, idx[-1] + int(0.06 * sr))
    return x[a:b]


def synthesize(script: Path, out_dir: Path, voice: str = "am_michael", speed: float = 1.0, log=print) -> Path:
    from kokoro_onnx import Kokoro

    lines = parse_script(script.read_text())
    if not lines:
        raise ValueError(f"no sentences in {script}")
    models = home() / "models"
    k = Kokoro(str(models / "kokoro-v1.0.onnx"), str(models / "voices-v1.0.bin"))
    chunks: list[np.ndarray] = []
    sents = []
    t = 0.25
    sr = 24000
    chunks.append(np.zeros(int(t * sr), np.float32))
    for i, ln in enumerate(lines):
        if i:
            gap = GAP_PARA if ln.para_break else GAP_SENT + (0.08 if lines[i - 1].text.endswith("?") else 0.0)
            chunks.append(np.zeros(int(gap * sr), np.float32))
            t += gap
        x, sr = k.create(ln.text, voice=voice, speed=speed, lang="en-us")
        x = _trim(np.asarray(x, np.float32), sr)
        chunks.append(x)
        d = x.size / sr
        sents.append({"id": ln.id, "start": round(t, 4), "end": round(t + d, 4), "text": ln.text, "cue": ln.cue})
        t += d
        log(f"  {ln.id} {d:4.1f}s {ln.text[:60]}")
    chunks.append(np.zeros(int(0.5 * sr), np.float32))
    audio = np.concatenate(chunks)
    audio *= 10 ** (-3 / 20) / (np.abs(audio).max() + 1e-9)
    out_dir.mkdir(parents=True, exist_ok=True)
    wav = out_dir / f"vo_{re.sub(r'[^a-z0-9]+', '_', script.stem.lower()).strip('_')}.wav"
    tmp = wav.with_name(wav.stem + ".part.wav")
    ffmpeg.run(["-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", "-af", f"aresample={SR_OUT}", "-c:a", "pcm_s24le", str(tmp)], input=audio.tobytes())
    tmp.replace(wav)
    words = sum(len(s["text"].split()) for s in sents)
    meta = {"engine": "kokoro-82M", "voice": voice, "speed": speed, "script": str(script), "sentences": sents,
            "duration": round(t + 0.5, 3), "wpm": round(words / (t / 60), 1)}
    wav.with_name(wav.name + ".align.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    log(f"voice: {wav} {t:.1f}s {len(sents)} sentences {meta['wpm']} wpm")
    return wav
