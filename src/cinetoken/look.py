"""`ct look` / `ct find`: let an agent *see* a feature film for ~1.5k tokens, not 100k.

look : a labelled contact sheet of the scenes in a time range (one image, 24 tiles by
       default) + the dialogue spoken in that range as compact text. A multimodal agent
       picks shots from the sheet by their scene id / timecode.
find : search the film's dialogue for a line; prints timecodes and scene ids.
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path

import numpy as np

from .dsl import fmt_time, parse_time
from .model import Ingest, Media
from .thumb import mono_font


def _range(spec: str | None, m: Media) -> tuple[float, float]:
    if not spec:
        return 0.0, m.dur
    a, _, b = spec.partition("-")
    lo = parse_time(a) if a else 0.0
    hi = parse_time(b) if b else m.dur
    if lo is None or hi is None:
        raise ValueError(f"bad range {spec!r}; use 1:20:00-1:25:00")
    return max(0.0, lo), min(m.dur, hi)


def media_lines(ing: Ingest, m: Media) -> list[tuple[float, float, str]]:
    """Dialogue of a media file: film/video lines, or for a talk source (VOD, podcast, voice-over) its sentences."""
    if m.lines:
        return list(m.lines)
    return [(s.start, s.end, s.text) for s in ing.sentences if s.src == m.id]


def scenes_in(m: Media, lo: float, hi: float) -> list[tuple[int, float, float]]:
    sc = m.scenes or [(0.0, m.dur)]
    return [(k, a, b) for k, (a, b) in enumerate(sc, start=1) if b > lo and a < hi]


def look(ing: Ingest, media_id: str, spec: str | None, out_dir: Path, n: int = 24, cols: int = 6) -> tuple[Path, list[str]]:
    from PIL import Image, ImageDraw

    from .parallax import grab_rgb

    m = ing.media_by_id().get(media_id)
    if m is None:
        raise ValueError(f"unknown media {media_id}")
    lo, hi = _range(spec, m)
    picks = scenes_in(m, lo, hi)
    if len(picks) < min(n, 4) and m.kind != "image" and hi - lo > 2.0 * n:
        # one long scene (a stream VOD, a podcast): n evenly spaced tiles instead of one
        edges = np.linspace(lo, hi, n + 1)
        picks = [(k, float(a), float(b)) for k, (a, b) in enumerate(zip(edges[:-1], edges[1:]), start=1)]
    if len(picks) > n:  # evenly spread over the range
        idx = np.linspace(0, len(picks) - 1, n).round().astype(int)
        picks = [picks[i] for i in sorted(set(idx))]
    tw = 320
    a_ = (int(m.crop.split(":")[0]) / int(m.crop.split(":")[1])) if m.crop else (m.width / m.height if m.height else 16 / 9)
    th = int(tw / a_)
    rows = (len(picks) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * (th + 22)), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    font = mono_font(14)
    for j, (k, a, b) in enumerate(picks):
        t = (max(a, lo) + min(b, hi)) / 2 if m.kind != "image" else -1
        rgb = grab_rgb(m.path, t, m.crop)
        tile = Image.fromarray(rgb).resize((tw, th))
        x, y = (j % cols) * tw, (j // cols) * (th + 22)
        sheet.paste(tile, (x, y))
        draw.text((x + 4, y + th + 3), f"{m.id}.{k} {fmt_time(a)} {b - a:.1f}s", fill=(235, 235, 235), font=font)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"look_{m.id}_{int(lo)}_{int(hi)}.jpg"
    sheet.save(out, quality=82)
    lines = [f"{fmt_time(s)} {t}" for s, e, t in media_lines(ing, m) if e > lo and s < hi]
    return out, lines


def find(ing: Ingest, media_id: str, query: str, limit: int = 12) -> list[str]:
    m = ing.media_by_id().get(media_id)
    if m is None:
        raise ValueError(f"unknown media {media_id}")
    q = query.lower()
    qw = set(re.findall(r"[a-z']+", q))
    scored = []
    for s, e, t in media_lines(ing, m):
        tl = t.lower()
        if q in tl:
            score = 2.0
        else:
            tw = set(re.findall(r"[a-z']+", tl))
            score = (len(qw & tw) / max(1, len(qw))) + 0.5 * difflib.SequenceMatcher(None, q, tl).ratio()
        if score > 0.55:
            scored.append((score, s, e, t))
    scored.sort(key=lambda x: (-x[0], x[1]))
    out = []
    for _, s, e, t in scored[:limit]:
        k = next((k for k, a, b in scenes_in(m, s, s + 0.01)), 0)
        out.append(f"{fmt_time(s)}-{fmt_time(e)} {m.id}.{k} {t}")
    return out


_WORDS = """
import json, sys, subprocess
import numpy as np
from faster_whisper import WhisperModel
path, t0, dur, model = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
p = subprocess.run(["ffmpeg","-nostdin","-v","error","-ss",str(t0),"-t",str(dur),"-i",path,"-vn","-ac","1","-ar","16000","-f","f32le","-"], capture_output=True)
x = np.frombuffer(p.stdout, dtype=np.float32)
m = WhisperModel(model, device="cpu", compute_type="int8")
segs, _ = m.transcribe(x, language="en" if model.endswith(".en") else None, word_timestamps=True, beam_size=5, condition_on_previous_text=False)
print(json.dumps([[round(w.start + t0, 3), round(w.end + t0, 3), w.word.strip()] for s in segs for w in (s.words or [])]))
"""


def _norm(w: str) -> str:
    return re.sub(r"[^a-z0-9']", "", w.lower())


def _words(m, t0: float, dur: float, model: str) -> list:
    """Word timestamps for [t0, t0+dur) of a media file. Cached on disk by content fingerprint: a full-length
    `ct draft` resolves 30+ lines and each Whisper run costs ~3 s, so redrafts after a script edit must not pay again."""
    import json
    import os
    import subprocess
    import sys

    from .project import home

    path = home() / "cache" / "words" / f"{m.fingerprint or m.id}_{t0:.3f}_{dur:.3f}_{model}.json"
    if path.exists():
        try:
            return json.loads(path.read_text())
        except ValueError:
            pass
    p = subprocess.run([sys.executable, "-I", "-c", _WORDS, m.path, f"{t0:.3f}", f"{dur:.3f}", model],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if p.returncode != 0:
        raise RuntimeError(f"word alignment failed: {p.stderr.strip()[-200:]}")
    words = json.loads(p.stdout.strip().splitlines()[-1])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(words))
    tmp.replace(path)
    return words


def quote_data(ing: Ingest, media_id: str, query: str, model: str = "small.en", near: float | None = None) -> dict | None:
    """Word-exact in/out for a line of film dialogue.

    `ct find` times are segment level (+-0.5 s) and bleed into the neighbouring line;
    this re-transcribes a few seconds around the best hit with word timestamps.
    near: prefer the match closest to this film time (a recap follows the story).
    Returns {t_in, word_end, t_out, text, match, context} or None."""
    m = ing.media_by_id().get(media_id)
    if m is None:
        raise ValueError(f"unknown media {media_id}")
    hits = find(ing, media_id, query, limit=6 if near is not None else 1)
    if not hits:
        return None
    if near is not None:
        top = hits[:]
        hits = sorted(top, key=lambda h: abs((parse_time(h.split("-", 1)[0]) or 0.0) - near))
        # keep the best text match unless a near one is (almost) as good
        best = top[0]
        if hits[0] != best and difflib.SequenceMatcher(None, query.lower(), hits[0].split(" ", 2)[-1].lower()).ratio() < 0.7:
            hits = [best]
    span = hits[0].split(" ", 1)[0]
    a, _, b = span.partition("-")
    lo, hi = parse_time(a) or 0.0, parse_time(b) or 0.0
    t0 = max(0.0, lo - 3.0)
    words = _words(m, t0, hi + 3.0 - t0, model)
    q = [_norm(w) for w in query.split() if _norm(w)]
    if not words or not q:
        return {"t_in": lo, "word_end": hi, "t_out": hi, "text": hits[0].split(" ", 2)[-1], "match": 0.0, "context": ""}
    best, best_i, best_n = -1.0, 0, len(q)
    for n in range(max(1, len(q) - 3), len(q) + 2):  # ASR may merge/split words ("cellar is a" -> "sellers of")
        for i in range(0, max(1, len(words) - n + 1)):
            cand = [_norm(w[2]) for w in words[i : i + n]]
            score = difflib.SequenceMatcher(None, " ".join(q), " ".join(cand)).ratio()
            if lo - 0.6 <= words[i][0] <= hi:  # inside the line `ct find` matched
                score += 0.12
            if score > best:
                best, best_i, best_n = score, i, n

    def sc(i: int, n: int) -> float:
        return difflib.SequenceMatcher(None, " ".join(q), " ".join(_norm(w[2]) for w in words[i : i + n])).ratio()

    while best_n > 1:  # shed edge words that do not help the match ("place" | sellers of death draft)
        if sc(best_i + 1, best_n - 1) >= sc(best_i, best_n) - 0.02:
            best_i, best_n = best_i + 1, best_n - 1
        elif sc(best_i, best_n - 1) >= sc(best_i, best_n) - 0.02:
            best_n -= 1
        else:
            break
    sel = words[best_i : best_i + best_n]
    t_in = max(0.0, sel[0][0] - 0.06)
    prev_end = words[best_i - 1][1] if best_i > 0 else -1.0
    t_in = max(t_in, prev_end + 0.02)  # never catch the tail of the previous word
    t_out = sel[-1][1] + 0.18
    if best_i + best_n < len(words):
        t_out = min(t_out, words[best_i + best_n][0] - 0.02)
    ctx = " ".join(w[2] for w in words[max(0, best_i - 6) : best_i]) + " [" + " ".join(w[2] for w in sel) + "] " + \
        " ".join(w[2] for w in words[best_i + best_n : best_i + best_n + 6])
    word_end = stem_word_end(m, round(t_in, 2), sel[-1][1])
    return {"t_in": round(t_in, 2), "word_end": round(word_end, 3), "t_out": round(t_out, 2),
            "text": " ".join(w[2] for w in sel), "match": min(best, 1.0), "context": ctx}


def stem_word_end(m, t_in: float, word_end: float, max_pull: float = 0.3) -> float:
    """Whisper word ends run 0.1-0.2 s late; critique C3 measures the last word on the dialogue stem's envelope and
    fails a payoff hit > 80 ms after it. So the cut point comes from the same measurement C3 uses, over the same
    window the line row will have. Only ever pulls the end earlier, by at most max_pull (a quiet last word stays)."""
    from . import stems
    from .critique import last_word_end
    from .project import home

    if not m.path or not stems.available():
        return word_end
    dur = round(word_end - t_in + 0.03, 2)
    try:
        x = stems.stems(m.path, t_in, dur, home() / "cache")["vocals"].mean(1)
    except Exception:
        return word_end
    end = t_in + last_word_end(x)
    return end if word_end - max_pull <= end < word_end else word_end


def quote_cut(ing: Ingest, media_id: str, query: str, model: str = "small.en", cap: float = 2.5) -> list[str]:
    """Paste-ready cells for a film line (`ct quote`)."""
    q = quote_data(ing, media_id, query, model)
    if q is None:
        return ["no match; try `ct find` with fewer words"]
    d = round(q["t_out"] - q["t_in"], 2)
    line_d = round(q["word_end"] - q["t_in"] + 0.03, 2)  # a line beat ends on the last word: the hit lands there (C3)
    out = [f"{media_id}@{fmt_time(q['t_in'])}|quote:{d:g}   \"{q['text']}\"  match={q['match']:.2f}",
           f"line beat row: @{media_id}@{fmt_time(q['t_in'])}~{line_d:g},line,dolly_3d_full,hard,sub_clean:\"{query.strip()}\",_"]  # the subtitle shows the words you asked for; ASR text above is what it heard
    if d > cap:
        out.append(f"  over the {cap:g}s quote cap: trim the line or quote a shorter phrase")
    out.append(f"  context: {q['context']}")
    return out
