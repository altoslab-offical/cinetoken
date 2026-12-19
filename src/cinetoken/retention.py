"""Retention gates for long-form (16:9) videos: R1-R4, run by `ct critique` / `ct qa` next to C1-C4.

Where the numbers come from (research notes, 2026-12; creator-industry analyses, not YouTube documentation, so they
are editorial floors, not ranking rules):
- The first 30 s is the steepest drop on almost every retention graph; a deliberate pattern interrupt belongs at
  ~25-35 s and the stakes inside 15 s (AIR Media-Tech retention study; prepublish.ai retention guide).
- Viewers need a re-hook every ~2-3 minutes; the classic dip sits at 40-60 % of the runtime (AIR; lenspov).
- Two seconds without motion or sound reads as "the video ended" (AIR); documentary explainers change the picture
  every 3-6 s, tied to the narration.

R1 opening    first pattern interrupt (film line or graphic, not the title) <= 35 s; cold open ends (first chapter
              card) <= 60 s
R2 rehooks    chapter cards <= 180 s apart (start, between, and to the end); one re-hook inside 35-65 % of the runtime
R3 holds      no narration picture held > 8 s; no frozen still with a static camera > 3 s
R4 dead air   (needs the render) no stretch >= 1.5 s quieter than -50 dBFS, except the final second
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from .critique import Check
from .filememo import memo
from .model import Edit
from .timeline import Timeline

INTERRUPT_MAX = 35.0
COLD_OPEN_MAX = 60.0
REHOOK_MAX = 180.0
MID = (0.35, 0.65)
HOLD_MAX = 8.0
FROZEN_MAX = 3.0
SILENCE_DB = -50.0
SILENCE_S = 1.5
CHAPTER_MG = {"chapter_card", "chapter_pill"}  # chapter_pill: a banner over live footage (streams), no cut to a card


def _is_chapter(mg) -> bool:
    """A chapter opener: chapter_card/pill, or a story_card with a kicker ("KICKER|LINE"; "|LINE" is a commentary note)."""
    return bool(mg) and (mg.type in CHAPTER_MG or (mg.type == "story_card" and bool(mg.args) and bool(mg.args[0].strip())))
REHOOK_MG = CHAPTER_MG | {"story_card", "kw_pop", "quote_card", "stamp", "spotlight", "plot_timeline", "red_thread", "motif_compare", "rule_counter",
                          "meme_hook", "meme_caption", "word_pop", "impact_burst", "speed_lines", "comedy_pop"}


def _start(tl: Timeline, i: int) -> float:
    return tl.shot_frames[i][0] / tl.fps


def _mm(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def r1_opening(edit: Edit, tl: Timeline) -> Check:
    first = None
    for i, sh in enumerate(edit.shots):
        if sh.vis.line or (sh.mg and sh.mg.type not in ("hook_title", "sub_clean")):
            first = (_start(tl, i), "film line" if sh.vis.line else sh.mg.type, sh.row)
            break
    chapters = [_start(tl, i) for i, sh in enumerate(edit.shots) if _is_chapter(sh.mg)]
    ok = first is not None and first[0] <= INTERRUPT_MAX
    out = [f"first pattern interrupt at {first[0]:.1f}s ({first[1]}, row {first[2]}; max {INTERRUPT_MAX:g}s)" if first
           else "no film line or graphic at all: nothing breaks the narration"]
    if chapters:
        ok = ok and chapters[0] <= COLD_OPEN_MAX
        out.append(f"cold open ends at {chapters[0]:.1f}s (first chapter card; max {COLD_OPEN_MAX:g}s)")
    if first and first[0] > INTERRUPT_MAX:
        out.append("fix: cue a film line or a graphic (kw/stamp/spot) inside the first 30 s of the script")
    return Check("R1", "opening (first 60 s)", ok, out)


def r2_rehooks(edit: Edit, tl: Timeline) -> Check:
    total = tl.duration
    cards = [_start(tl, i) for i, sh in enumerate(edit.shots) if _is_chapter(sh.mg)]
    hooks = [_start(tl, i) for i, sh in enumerate(edit.shots) if sh.mg and sh.mg.type in REHOOK_MG]
    marks = [0.0] + cards + [total]
    gaps = [(a, b) for a, b in zip(marks, marks[1:]) if b - a > REHOOK_MAX + 1e-6]
    lo, hi = MID[0] * total, MID[1] * total
    mid = [t for t in hooks if lo <= t <= hi]
    ok = not gaps and bool(mid)
    longest = max((b - a for a, b in zip(marks, marks[1:])), default=total)
    out = [f"{len(cards)} chapter cards, longest stretch without one {longest:.0f}s (max {REHOOK_MAX:g}s); "
           f"{len(mid)} re-hooks in the middle third ({_mm(lo)}-{_mm(hi)})"]
    for a, b in gaps:
        out.append(f"no chapter card {_mm(a)}-{_mm(b)} ({b - a:.0f}s): split that chapter with a `chapter:` cue "
                   "(streams: mg chapter_pill:\"Part 2|THE DENIAL\" keeps the footage on screen)")
    if not mid:
        out.append("nothing re-hooks the midpoint dip: put a chapter, kw/stamp/quote graphic or a reveal there")
    return Check("R2", "re-hooks", ok, out)


def r3_holds(edit: Edit, tl: Timeline) -> Check:
    long_, frozen = [], []
    for i, sh in enumerate(edit.shots):
        d = tl.shot_dur(i)
        if sh.vis.line or (sh.mg and sh.mg.type in ("chapter_card", "end_screen")):
            continue  # an actor's line holds as long as the line; chapter and end cards are designed beats
        if d > HOLD_MAX + 1e-6:
            long_.append((sh.row, d, _start(tl, i)))
        if sh.vis.still and sh.cam == "static" and d > FROZEN_MAX + 1e-6:
            frozen.append((sh.row, d, _start(tl, i)))
    ok = not long_ and not frozen
    pics = [i for i, sh in enumerate(edit.shots) if not sh.vis.line and not (sh.mg and sh.mg.type in ("chapter_card", "end_screen"))]
    n = len(pics)
    avg = sum(tl.shot_dur(i) for i in pics) / max(1, n)
    out = [f"narration pictures: {n}, average {avg:.1f}s (explainer norm 3-6 s)"]
    out += [f"row {r}: held {d:.1f}s at {_mm(t)} (max {HOLD_MAX:g}s): split it (s05:1/2) or add a second picture" for r, d, t in long_[:8]]
    out += [f"row {r}: frozen still with a static camera {d:.1f}s at {_mm(t)}: give it a move (push_slow, drift)" for r, d, t in frozen[:8]]
    return Check("R3", "picture holds", ok, out)


@memo
def _levels(video: Path, sr: int = 8000, hop: float = 0.05) -> np.ndarray:
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(video), "-map", "0:a:0", "-ac", "1", "-ar", str(sr),
                        "-f", "f32le", "-"], capture_output=True)
    if p.returncode != 0:
        raise ValueError(p.stderr.decode(errors="replace")[-200:])
    x = np.frombuffer(p.stdout, dtype=np.float32)
    n = int(sr * hop)
    x = x[: len(x) // n * n].reshape(-1, n)
    return 20 * np.log10(np.sqrt((x.astype(np.float64) ** 2).mean(axis=1)) + 1e-9)


def silent_runs(db: np.ndarray, hop: float = 0.05, floor: float = SILENCE_DB, min_s: float = SILENCE_S) -> list[tuple[float, float]]:
    quiet = db < floor
    runs, start = [], None
    for k, q in enumerate(np.append(quiet, False)):
        if q and start is None:
            start = k
        elif not q and start is not None:
            if (k - start) * hop >= min_s:
                runs.append((start * hop, k * hop))
            start = None
    return runs


def r4_dead_air(video: Path | None) -> Check:
    if video is None:
        return Check("R4", "dead air", False, ["no render found: ct render first"])
    db = _levels(video)
    total = len(db) * 0.05
    runs = [(a, b) for a, b in silent_runs(db) if a < total - 1.0]
    out = [f"{len(runs)} silent stretches >= {SILENCE_S:g}s below {SILENCE_DB:g} dBFS"]
    out += [f"silence at {_mm(a)} ({a:.1f}s) for {b - a:.1f}s: music bed missing or a gap in the cut" for a, b in runs[:8]]
    return Check("R4", "dead air", not runs, out)


def retention(edit: Edit, tl: Timeline, video: Path | None) -> list[Check]:
    return [r1_opening(edit, tl), r2_rehooks(edit, tl), r3_holds(edit, tl), r4_dead_air(video)]
