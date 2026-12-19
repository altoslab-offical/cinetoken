"""Meme sounds for streamer highlights: which moments get one, which sound, and where it lands.

The editor (or agent) used to hand-pick a code per row with no rule, so every punch got vine_boom at the cut.
Here each line beat is read (its words and its loudness), given a moment (busted, rizz, roast, fail...), and the
strongest moments win a sound inside a density budget, spaced out, rotated so no sound repeats back to back.
A line-beat sound lands @punch: right after the last word of the line, the beat editors leave for the laugh.
The word lists are a heuristic (INFERRED); the editor still overrides any row by hand.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from . import ffmpeg
from .model import Edit, Ingest
from .timeline import QuoteClip, Timeline

# moment -> (strength, word pattern, sounds in rotation order)
MOMENTS: list[tuple[str, int, str, list[str]]] = [
    ("busted", 4, r"\b(caught|snitch\w*|cops?|police|security|arrest\w*|busted|banned|swat\w*|report\w*)\b", ["alert_bang", "siren", "record_scratch"]),
    ("money", 4, r"(\$\d|\b(money|cash|paid|pay|bought|buy|rich|broke|bands|racks|rolex|lambo|ferrari|car)\b)", ["cash_register", "coin"]),
    ("rizz", 4, r"\b(girl\w*|baby|shawty|cute|beautiful|pretty|fine|number|date|kiss\w*|in love|love you|rizz|wife|married|crush)\b", ["rizz_shimmer", "sparkle", "harp_heaven"]),
    ("roast", 4, r"\b(ugly|bald|fat|dumb|stupid|shut (up|your mouth)|trash|clown|weird\w*|goofy|corny|broke boy|fake|liar|lying)\b", ["crowd_ooh", "bonk", "slap", "clown_honk", "punch_cartoon"]),
    ("gross", 4, r"\b(nasty|disgusting|smell\w*|stinks?|stank|fart\w*|ew+|throw up|puke)\b", ["fart", "bruh_real"]),
    ("fail", 3, r"\b(no+|nah+|lost|lose|losing|fail\w*|died|dead|denied|cooked|it'?s over|fell|rejected|curved)\b", ["sad_trombone", "crowd_laugh", "boowomp", "bruh_real", "game_over"]),
    ("win", 3, r"\b(let'?s go+|yes+|won|win\w*|goat|dub|clutch|w)\b", ["airhorn", "victory_jingle", "applause"]),
    ("shock", 2, r"(\?!|\b(what+|wait|yo+|bro+|huh|deadass|fr|wtf|oh my god|omg|hell no|no way)\b)", ["vine_boom", "record_scratch", "deep_bong"]),
]
SCREAM = ("scream", 5, ["metal_pipe", "fahhh", "bass_boost"])
CARD = ("card", 1, ["vine_boom", "deep_bong", "record_scratch"])
MEME = sorted({s for _, _, _, ss in MOMENTS for s in ss} | set(SCREAM[2]) | set(CARD[2]) | {
    "bruh_drop", "error_buzz", "boing_pop", "cartoon_slip", "crickets", "rimshot", "squeak", "whip_crack", "tada",
    "fanfare", "wrong_chord", "drumroll", "gong", "alarm_nuke", "explosion", "glass_break", "dun_dun", "slide_whistle_down",
    "slide_whistle_up", "level_up"})
CARD_MG = {"meme_caption", "comedy_pop", "meme_hook", "speed_lines", "impact_burst", "emoji_pop", "word_pop", "kw_pop", "stamp"}
PER_MIN = 4.0  # measured 2026-12-10: Zylok.clipss (US, 8 refs) ~1 vine_boom per 19 s Short; @glazemydaddy ~1-2 per 25 s
MIN_GAP = 3.0  # seconds between two meme sounds (the reference never stacks them)


@dataclass
class Pick:
    row: int
    moment: str
    strength: int
    words: str
    t: float  # timeline seconds where the sound lands
    at: str  # punch | cut
    sfx: str = ""


def line_words(q: QuoteClip, ing: Ingest) -> list[tuple[float, float, str]]:
    """(source start, end, word) spoken inside a line beat's window."""
    from .captions import _timed_words

    lo, hi = q.src_in, q.src_in + q.dur
    out = []
    for s in ing.sentences:
        if s.src == q.media and s.end > lo and s.start < hi:
            out += [w for w in _timed_words(s) if w[1] > lo + 0.05 and w[0] < hi - 0.05]
    if not out:
        m = ing.media_by_id().get(q.media)
        for a, b, text in (m.lines if m else []):
            if b > lo and a < hi:
                toks = text.split()
                out += [(max(a, lo) + k * (min(b, hi) - max(a, lo)) / max(1, len(toks)), min(b, hi), w) for k, w in enumerate(toks)]
    return sorted(out)


def punch_time(q: QuoteClip, ing: Ingest) -> float | None:
    """Timeline time just after the last word of a line beat (None if no words are known)."""
    ws = line_words(q, ing)
    if not ws:
        return None
    end = min(ws[-1][1], q.src_in + q.dur)
    try:  # whisper word ends run 0.1-0.2 s late: use C3's own measurement when it agrees (owner 2026-12-13: on the word)
        from .critique import line_end
        from .project import home

        env = q.src_in + line_end(q, q.path, home() / "cache")
        end = env if end - 0.3 <= env <= end + 0.15 else end
    except Exception:
        pass
    return q.tl_start + max(0.0, end - q.src_in) + 0.04


def _scream(q: QuoteClip) -> bool:
    try:
        x = ffmpeg.decode_audio(q.path, sr=16000, mono=True, start=q.src_in, dur=q.dur)
    except Exception:
        return False
    n = 1600
    if x.size < 4 * n:
        return False
    rms = np.sqrt(np.convolve(x.astype(np.float64) ** 2, np.ones(n) / n, "valid")[::n // 2]) + 1e-9
    db = 20 * np.log10(rms)
    return float(db.max()) >= -14 and float(db.max() - np.median(db)) >= 14


def _moment(text: str) -> tuple[str, int, list[str]] | None:
    t = text.lower()
    for name, strength, pat, sounds in MOMENTS:
        if re.search(pat, t):
            return name, strength, sounds
    return None


def suggest(edit: Edit, tl: Timeline, ing: Ingest, per_min: float = PER_MIN, loud: bool = True) -> list[Pick]:
    quotes = {q.row: q for q in tl.quotes if q.line}
    cands: list[tuple[Pick, list[str]]] = []
    for i, sh in enumerate(edit.shots):
        a = tl.shot_frames[i][0] / tl.fps
        q = quotes.get(sh.row)
        if q is not None:
            ws = line_words(q, ing)
            text = " ".join(w[2] for w in ws)
            m = SCREAM if loud and _scream(q) else None
            m = (m[0], m[1], m[2]) if m else _moment(text)
            if m:
                t = punch_time(q, ing) or tl.shot_frames[i][1] / tl.fps
                cands.append((Pick(sh.row, m[0], m[1], text[-60:], t, "punch"), m[2]))
        elif sh.mg is not None and sh.mg.type in CARD_MG:
            text = " ".join(sh.mg.args)
            m = _moment(text) or CARD
            cands.append((Pick(sh.row, m[0], min(m[1], 3), text[:60], a, "cut"), m[2]))
    dur = tl.total_frames / tl.fps
    budget = max(1, math.ceil(dur / 60 * per_min))
    chosen: list[tuple[Pick, list[str]]] = []
    for p, ss in sorted(cands, key=lambda c: (-c[0].strength, c[0].t)):
        if len(chosen) >= budget:
            break
        if all(abs(p.t - c.t) >= MIN_GAP for c, _ in chosen):
            chosen.append((p, ss))
    chosen.sort(key=lambda c: c[0].t)
    last_used: dict[str, int] = {}
    prev = ""
    for k, (p, ss) in enumerate(chosen):
        options = [s for s in ss if s != prev] or ss
        p.sfx = min(options, key=lambda s: (last_used.get(s, -99), ss.index(s)))
        last_used[p.sfx] = k
        prev = p.sfx
    return [p for p, _ in chosen]


def _cells(line: str) -> list[str]:
    """Split a shots row on commas outside double quotes."""
    out, cur, q, esc = [], "", False, False
    for ch in line:
        if esc:
            cur += ch
            esc = False
        elif ch == "\\":
            cur += ch
            esc = True
        elif ch == '"':
            cur += ch
            q = not q
        elif ch == "," and not q:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    return out + [cur]


def apply(text: str, picks: list[Pick]) -> str:
    """Rewrite the sfx cells: meme sounds are the picker's (old ones removed), other sounds stay."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.lstrip().startswith("shots["))
    fields = [f.strip() for f in lines[start][lines[start].index("{") + 1: lines[start].index("}")].split(",")]
    col = fields.index("sfx") if "sfx" in fields else None
    by_row = {p.row: p for p in picks}
    row = 0
    for i in range(start + 1, len(lines)):
        ln = lines[i]
        if not ln.startswith("  ") or not ln.strip():
            break
        row += 1
        cells = _cells(ln)
        if col is None:
            cells.append("_")
            c = len(cells) - 1
        else:
            while len(cells) <= col:
                cells.append("_")
            c = col
        keep = [x for x in cells[c].strip().split("+") if x and x != "_" and x.split("@")[0] not in MEME]
        if row in by_row:
            p = by_row[row]
            keep.append(p.sfx if p.at == "cut" else f"{p.sfx}@punch")
        cells[c] = ("  " if c == 0 else "") + ("+".join(keep) or "_")
        lines[i] = ",".join(cells)
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")
