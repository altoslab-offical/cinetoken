"""ct scorecard: one table that measures an edit set on the four things the owner grades (2026-12-12 polish sprint).

effects  accent effects shared with the previous edit in the list (neighbouring Shorts must look different)
flow     lint warnings, shots held longer than the niche's normal shot (bench profile asl x 1.25, else 3 s), and clip
         edges inside a spoken word (an audible chop)
polish   lone caption words ("RED" between "A" and "FLAG"), caption cues shorter than 0.3 s
copy     title too long for a phone, hook card too long to read in a second, hook repeating the title, a title
         ending like the previous one (e.g. repeated trailing emoji across consecutive uploads)
No render: it reads the edit, the timeline and the captions the renderer would burn, so it costs seconds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

SIGNATURE = {"cam:facecam", "cam:gamebox", "cam:bright", "mg:hook_pop"}  # a format's fixed look, not an accent
TITLE_MAX = 60  # characters a phone shows of a Shorts title before cutting it
HOOK_WORDS = 6  # words a viewer reads in about a second
_EMOJI = re.compile(r"[\U0001F300-\U0001FAFF☀-➿]")


@dataclass
class Score:
    name: str
    effects: set = field(default_factory=set)
    repeat: float | None = None  # share of this edit's accent effects the previous edit also used
    warnings: list = field(default_factory=list)
    holds: int = 0
    lone: int = 0
    short_cues: int = 0
    midword: int = 0  # clip edges (in or out) that fall inside a spoken word: an audible chop
    copy: list = field(default_factory=list)


def _hooks(edit) -> list[str]:
    out = []
    for s in edit.shots:
        for m in [s.mg, *s.mg3]:
            if m is not None and m.type == "hook_pop" and m.args and "hold" not in m.args[-1:]:
                out.append(" ".join(a for a in m.args[:2] if a and a not in ("low", "hold", "hold low")))
    return out


def _words(t: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9$']+", t.lower()) if len(w) > 2}


def copy_findings(title: str, hooks: list[str], prev_title: str | None = None) -> list[str]:
    out = []
    if len(title) > TITLE_MAX:
        out.append(f"title {len(title)} chars > {TITLE_MAX} (cut off on a phone)")
    for h in hooks[:1]:
        if len(h.split()) > HOOK_WORDS:
            out.append(f"hook {len(h.split())} words > {HOOK_WORDS}: {h!r}")
        hw, tw = _words(h), _words(title)
        if hw and len(hw & tw) / len(hw) > 0.6:
            out.append(f"hook repeats the title: {h!r}")
    if prev_title:
        end, pend = _EMOJI.findall(title)[-1:], _EMOJI.findall(prev_title)[-1:]
        if end and end == pend:
            out.append(f"ends with {end[0]} like the previous title")
    return out


def score(path: Path, ingest, prev: Score | None = None, prev_title: str | None = None) -> Score:
    from . import captions
    from .bench import center, load_profile
    from .lint import lint_text
    from .novelty import effects

    sc = Score(path.stem)
    edit, tl, issues = lint_text(path.read_text(encoding="utf-8"), ingest)
    sc.warnings = sorted({i.code for i in issues if i.level in ("W", "E")})
    if edit is None:
        return sc
    sc.effects = effects(edit) - SIGNATURE
    if prev is not None and sc.effects:
        sc.repeat = len(sc.effects & prev.effects) / len(sc.effects)
    sc.copy = copy_findings(edit.title or "", _hooks(edit), prev_title)
    if tl is None:
        return sc
    m = (load_profile(edit.bench) or {}).get("metrics", {}) if getattr(edit, "bench", None) else {}
    limit = center(m["asl"]) * 1.25 if "asl" in m else 3.0
    sc.holds = sum(1 for a, b in tl.shot_frames if (b - a) / tl.fps > limit + 0.01)
    sc.midword = _midword(tl, ingest)
    if captions.is_pop_style(edit.burn_subs):
        _, cues = captions.overlay_layout(edit, tl, ingest, edit.burn_subs, 1080, 1920)
        sc.lone = sum(1 for _, _, t in cues if len(t.split()) == 1 and t[-1:] not in ",.!?")
        sc.short_cues = sum(1 for a, b, _ in cues if b - a < 0.3 - 1e-6)
    return sc


def _midword(tl, ingest) -> int:
    from .captions import _timed_words

    words: dict[str, list] = {}
    for s in ingest.sentences:
        words.setdefault(s.src, []).extend(_timed_words(s))
    return sum(1 for q in tl.quotes for t in (q.src_in, q.src_in + q.dur)
               if any(a + 0.04 < t < b - 0.04 for a, b, _ in words.get(q.media, ())))


def run(paths: list[Path], ingest) -> list[Score]:
    out: list[Score] = []
    for p in paths:
        prev = out[-1] if out else None
        prev_title = None
        if prev is not None:
            m = re.search(r'^title:\s*"?(.*?)"?\s*$', paths[len(out) - 1].read_text(encoding="utf-8"), re.M)
            prev_title = m[1] if m else None
        out.append(score(p, ingest, prev, prev_title))
    return out


def table(rows: list[Score]) -> str:
    lines = ["| edit | effects | repeat vs prev | lint warnings | long holds | mid-word edges | lone caption words | cues < 0.3 s | copy |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rep = "-" if r.repeat is None else f"{r.repeat:.0%}"
        lines.append(f"| {r.name} | {len(r.effects)} | {rep} | {len(r.warnings)} {' '.join(r.warnings)} | {r.holds} | {r.midword} | "
                     f"{r.lone} | {r.short_cues} | {len(r.copy)} {'; '.join(r.copy)} |")
    reps = [r.repeat for r in rows if r.repeat is not None]
    n = len(rows) or 1
    lines.append(f"| **mean** | {sum(len(r.effects) for r in rows) / n:.1f} | {sum(reps) / len(reps):.0%} | "
                 f"{sum(len(r.warnings) for r in rows) / n:.1f} | {sum(r.holds for r in rows) / n:.1f} | {sum(r.midword for r in rows) / n:.1f} | "
                 f"{sum(r.lone for r in rows) / n:.1f} | {sum(r.short_cues for r in rows) / n:.1f} | "
                 f"{sum(len(r.copy) for r in rows) / n:.1f} |" if reps else "| **mean** | | | | | | | | |")
    return "\n".join(lines)
