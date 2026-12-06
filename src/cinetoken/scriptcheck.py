"""`ct script-check`: catch the expensive mistakes in a script before `ct voice` (3 min) and a render (15 min).

Measured on this channel's cuts (2026-12): the synthetic narrator reads 171 wpm; a `ct draft` cut runs
narration / 0.786 (line beats, chapter cards) plus the end-screen hold. So length is predictable from the word count.

E  (must fix)   predicted length under the minimum (L1 gate: 10:00); cold open narration > 45 s (R1 allows the first
                card by 60 s); a `line:` cue that is not in the film's transcript (when ingested)
W  (look)       chapter with < 2 `line:` cues (the draft fills in automatic lines: check they serve the point);
                cold open > 30 s; AI-tell words / "isn't just X, it's Y" (humanizer-en-us); sentences > 30 words;
                a closing "subscribe" or moral summary; fewer than 6 chapters; a chapter longer than 3 minutes (R2)
Calibrated on notld_full (published 2026-12-06, every gate PASS): it gets warnings only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .draft import parse_cue
from .publish import AI_WORDS
from .voice import parse_script

WPM = 171.0
CUT_FACTOR = 1 / 0.786
END_SCREEN_S = 12.0
COLD_OPEN_WARN = 30.0
COLD_OPEN_MAX = 45.0
CHAPTER_MAX = 180.0
NOT_JUST = re.compile(r"\b(isn't|is not|wasn't|was not|aren't|weren't)\s+(just|only|simply|merely)\b[^.?!]{0,80}[,;:—-]\s*(it's|it is|it was|they're|this is)", re.I)
OUTRO = re.compile(r"\b(subscribe|like and|smash that|hit the bell|comment below|what do you think|reminds us|in conclusion|at the end of the day)\b", re.I)


@dataclass
class Finding:
    level: str
    where: str
    msg: str

    def render(self) -> str:
        return f"{self.level} {self.where}: {self.msg}"


def _secs(words: int) -> float:
    return words / WPM * 60


def check(text: str, min_minutes: float = 10.0, film_lines: list[str] | None = None) -> tuple[list[Finding], dict]:
    lines = parse_script(text)
    out: list[Finding] = []
    words = sum(len(l.text.split()) for l in lines)
    vo_s = _secs(words)
    predicted = vo_s * CUT_FACTOR + END_SCREEN_S
    need_words = int(((min_minutes * 60 - END_SCREEN_S) / CUT_FACTOR) / 60 * WPM + 0.999)
    if predicted < min_minutes * 60:
        out.append(Finding("E", "length", f"predicted {predicted / 60:.1f} min < {min_minutes:g} min: about {need_words - words} more "
                                          f"words ({need_words} total), as new chapters or deeper beats, never filler"))
    chapters: list[tuple[str, int, int, int]] = []  # (title, first sentence index, line cues, words)
    norm = [re.sub(r"[^a-z0-9' ]+", "", t.lower()) for t in (film_lines or [])]
    joined = " ".join(norm)
    for k, l in enumerate(lines):
        cue = parse_cue(l.cue)
        if cue.chapter or not chapters:
            chapters.append((cue.chapter or "(cold open)", k, 0, 0))
        t, i, n, w = chapters[-1]
        chapters[-1] = (t, i, n + (1 if cue.line else 0), w + len(l.text.split()))
        if cue.line and film_lines is not None:
            q = re.sub(r"[^a-z0-9' ]+", "", cue.line.lower()).strip()
            if q and q not in joined:
                out.append(Finding("E", l.id, f'line: "{cue.line}" is not in the film transcript: copy it from `ct find`'))
        low = l.text.lower()
        tells = [w for w in AI_WORDS if re.search(rf"\b{re.escape(w)}\b", low)]
        if tells:
            out.append(Finding("W", l.id, f"AI-tell word(s): {', '.join(tells)} (humanizer-en-us)"))
        if NOT_JUST.search(l.text):
            out.append(Finding("W", l.id, "'isn't just X, it's Y': say the thing directly (humanizer-en-us)"))
        if len(l.text.split()) > 30:
            out.append(Finding("W", l.id, f"{len(l.text.split())} words in one sentence: split it (spoken max ~20, 30 hard)"))
    has_cards = any(c[0] != "(cold open)" for c in chapters)
    for t, i, n, w in chapters:
        secs = _secs(w) * CUT_FACTOR
        where = f"{lines[i].id} {t}"
        if t == "(cold open)" and has_cards:
            if _secs(w) > COLD_OPEN_WARN:
                lvl = "E" if _secs(w) > COLD_OPEN_MAX else "W"
                out.append(Finding(lvl, where, f"cold open runs ~{_secs(w):.0f}s of narration (aim <= {COLD_OPEN_WARN:g}s, max "
                                               f"{COLD_OPEN_MAX:g}s): get to the question faster"))
            continue
        if n < 2 and i > 0:
            out.append(Finding("W", where, f"{n} `line:` cue(s) (aim >= 2): the draft will pick lines here; better to choose them"))
        if secs > CHAPTER_MAX:
            out.append(Finding("W", where, f"chapter runs ~{secs:.0f}s (> {CHAPTER_MAX:g}s): split it so a card re-hooks (R2)"))
    real = [c for c in chapters if c[0] != "(cold open)"]
    if len(real) < 6:
        out.append(Finding("W", "chapters", f"{len(real)} chapters (aim 6-12, 1-3 min each)"))
    if lines and OUTRO.search(" ".join(l.text for l in lines[-3:])):
        out.append(Finding("W", lines[-1].id, "the ending asks for a subscribe/comment or sums up a moral: end on a hard line"))
    stats = {"sentences": len(lines), "words": words, "narration_s": round(vo_s), "predicted_s": round(predicted),
             "chapters": len(real), "line_cues": sum(c[2] for c in chapters)}
    return out, stats
