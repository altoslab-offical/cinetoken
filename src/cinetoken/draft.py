"""`ct draft`: script (+ cues) -> a complete, lint-clean edit.cine for a full-length film explainer.

Writing 300+ rows by hand costs an agent tens of thousands of tokens and drifts; the script already says
what the narration is about. The agent writes cues, this writes the rows, `ct qa` judges the result, and the
agent `ct patch`es only what fails.

Cue grammar (inside the script's [brackets], tokens separated by `;`):
    @1:23:45            picture for this sentence starts at this film time (also moves the story cursor)
    @1:23:45 still      ...as a frozen frame
    line: "exact words" play the actor's line right after this sentence (word-exact, score removed)
    chapter: Title      a chapter card before this sentence (numbered "Part one", "Part two"...)
    hook: Title|kicker  the opening title (first sentence)
    music: drone_tense  the score changes to this bed here (crossfaded on the chapter card); with no music cues
                        the draft builds an arc from the chapters (varied middle, a swell before the end, warm answer)
    kw: Word | stamp: Text | lower: Name|role | quote: text|who | spot: x:.5,y:.4,r:.2|Label | thread: label
Anything else in the brackets is a note for humans and is ignored.

No @time: the picture comes from the next scenes after the story cursor, so a chronological recap needs
almost no timecodes. Long sentences are split across 2-3 pictures; moving clips and stills alternate
(lint E302); line beats arrive at least every ~25 s (W312 / critique C1): when the script gives none, a real
line near the cursor is picked from the film's own dialogue.
"""

from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass, field

from .dsl import fmt_time, parse_time
from .model import Ingest, Media, Sentence

ORD = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
       "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
MOVE_CAMS = ["push_slow", "drift", "pull_slow", "pan_r", "push_slow", "pan_l"]
STILL_CAMS = ["push_slow", "pull_slow", "parallax_3d", "push_fast"]
MG_KEYS = {"kw": "kw_pop", "stamp": "stamp", "lower": "lower_third", "quote": "quote_card", "spot": "spotlight", "hook": "hook_title"}
RUN_MAX = 23.0       # a narration run may not pass this (W312 fires at 25 s; leave room for pauses)
RUN_STEPS = (RUN_MAX, 20.0, 18.0, 16.0, 14.0, 12.0)  # tightened until the voice-over share fits
VO_TARGET = 0.78     # critique C1 fails above 80 % voice-over; keep a margin for frame rounding
CLIP_MAX = 4.4       # lint E301 caps moving film clips at 4.5 s
LINE_MIN, LINE_MAX = 1.8, 6.0
CALLBACK_WINDOW = 900.0  # how far back a callback line may come from (s)
CUED_LINE_MIN = 0.6  # a line the writer asked for ("Good shot.") plays even when short; auto lines need LINE_MIN
SNAP = 0.7  # sentence_splits may move a part edge by up to 0.6 s: split moving clips keep this margin under the cap
RHYTHM = [0.75, 1.35, 0.9, 1.6, 0.7, 1.15]  # x target: 2.4 / 4.3 / 2.9 / 5.1 / 2.2 / 3.7 s at 16:9


@dataclass
class Cue:
    at: float | None = None
    still: bool = False
    line: str | None = None
    chapter: str | None = None
    mgs: dict[str, str] = field(default_factory=dict)
    thread: str | None = None
    music: str | None = None


SCORE_MIDDLE = ["drone_tense", "tick_suspense", "arp_mystery", "drone_dark", "piano_sparse"]


def score_arc(chapters: list[str], cued: dict[str, str], seed: str = "") -> list[tuple[str, str]]:
    """(sentence id, music id) changes. Explicit `music:` cues win. Otherwise: the cold open and first chapter on the
    header bed (drone_dark), the middle chapters rotate tense/dark/pulse starting at a point picked from the title (two
    videos do not share one template), the chapter before the end swells (pulse_low or strings_swell), the last
    chapter (the answer) warm."""
    if cued:
        return sorted(cued.items(), key=lambda kv: chapters.index(kv[0]) if kv[0] in chapters else 10**6)
    if len(chapters) < 3:
        return []
    import zlib

    off = zlib.crc32(seed.encode()) % len(SCORE_MIDDLE)
    out = []
    for k, sid in enumerate(chapters[1:], start=1):
        if k == len(chapters) - 1:
            out.append((sid, "drone_warm"))
        elif k == len(chapters) - 2:
            out.append((sid, "strings_swell" if off % 2 else "pulse_low"))
        else:
            out.append((sid, SCORE_MIDDLE[(off + k - 1) % len(SCORE_MIDDLE)]))
    return out


def _norm(t: str) -> str:
    return re.sub(r"[^a-z0-9' ]+", "", t.lower()).strip()


def parse_cue(text: str) -> Cue:
    c = Cue()
    for tok in (t.strip() for t in text.split(";")):
        if not tok:
            continue
        m = re.match(r"^@\s*([0-9:.]+)\s*(still)?$", tok)
        if m:
            c.at, c.still = parse_time(m.group(1)), bool(m.group(2))
            continue
        k, sep, v = tok.partition(":")
        k, v = k.strip().lower(), v.strip().strip('"').strip("“”")
        if not sep:
            continue
        if k == "line":
            c.line = v
        elif k == "chapter":
            c.chapter = v
        elif k == "thread":
            c.thread = v
        elif k == "music":
            c.music = v.lstrip("#")
        elif k in MG_KEYS:
            c.mgs[k] = v
    return c


def _q(s: str) -> str:
    return '"' + s.replace('"', "'") + '"'


@dataclass
class Draft:
    text: str
    notes: list[str]
    auto_lines: int
    rows: int
    vo_share: float = 0.0


def refresh_cues(ing: Ingest, vo_id: str | None = None) -> tuple[Ingest, list[str]]:
    """Cues from the script as it is now. `ct voice` stores each sentence's cue in the sidecar, so editing a cue
    (a timecode, a `line:`) used to need a full re-voice before `ct draft` saw it. Text edits still do: the audio
    says the old words, so those are reported, not applied."""
    import json
    from pathlib import Path

    from .voice import parse_script

    notes: list[str] = []
    talks = list(dict.fromkeys(s.src for s in ing.sentences))
    vo = vo_id or (talks[0] if len(talks) == 1 else None)
    m = ing.media_by_id().get(vo) if vo else None
    side = Path(m.path + ".align.json") if m is not None and m.path else None
    script = json.loads(side.read_text()).get("script") if side is not None and side.exists() else None
    if not script or not Path(script).exists():
        return ing, notes
    now = {ln.id: ln for ln in parse_script(Path(script).read_text())}
    norm = lambda t: re.sub(r"\W+", " ", t.lower()).strip()
    out, changed, stale = [], 0, []
    for s in ing.sentences:
        ln = now.get(s.id) if s.src == vo else None
        if ln is None:
            out.append(s)
            continue
        if norm(ln.text) != norm(s.text):
            stale.append(s.id)
        if ln.cue != s.cue:
            changed += 1
            s = s.model_copy(update={"cue": ln.cue})
        out.append(s)
    if changed:
        notes.append(f"{changed} cue(s) read from {Path(script).name} (edited since ct voice)")
    if stale:
        notes.append(f"sentence text changed since ct voice ({', '.join(stale[:6])}{'…' if len(stale) > 6 else ''}): "
                     f"the narration still says the old words; run ct voice {Path(script).name} and ct ingest media")
    return ing.model_copy(update={"sentences": out}), notes


def draft(ing: Ingest, film_id: str | None = None, vo_id: str | None = None, **kw) -> Draft:
    """Draft, then tighten the run limit until the movie speaks often enough: critique C1 fails a cut whose
    voice-over is > 80 % of the runtime, and how much the film talks varies by script. Line alignments are cached,
    so each retry costs a second, not a minute."""
    ing, cue_notes = refresh_cues(ing, vo_id)
    d = None
    for run_max in RUN_STEPS:
        d = _draft(ing, film_id, vo_id, run_max=run_max, **kw)
        if d.vo_share <= VO_TARGET:
            break
    if d.vo_share > VO_TARGET:
        d.notes.append(f"voice-over is {d.vo_share:.0%} of the cut even with a line beat every {RUN_STEPS[-1]:g}s: "
                       "add `line:` cues or cut narration (critique C1 fails above 80 %)")
    d.notes[:0] = cue_notes
    return d


def _draft(ing: Ingest, film_id: str | None = None, vo_id: str | None = None, *, title: str = "", rig: str = "cinemastix_3a_noir",
           aspect: str = "16:9", fps: int = 24, depth: str = "light", kicker: str = "", shot: float | None = None, line_model: str = "small.en",
           resolve_line=None, run_max: float = RUN_MAX, avoid: list[tuple[float, float]] | None = None,
           end_screen: float = 12.0, only: tuple[str, str] | None = None) -> Draft:
    """depth: none (2D only) | light (3D on line beats) | full (3D line beats, board payoffs, chapter openers)."""
    from .look import quote_data

    films = [m for m in ing.media if m.kind == "film"]
    film = next((m for m in films if m.id == film_id), None) if film_id else (films[0] if len(films) == 1 else None)
    if film is None:
        raise ValueError(f"pick the film with --film ({', '.join(m.id for m in films) or 'no film ingested'})")
    talks = sorted({s.src for s in ing.sentences})
    vo = vo_id or (talks[0] if len(talks) == 1 else None)
    if vo is None:
        raise ValueError(f"pick the narration with --vo ({', '.join(talks)})")
    sents = [s for s in ing.sentences if s.src == vo]
    dropped: list[str] = []
    if only:  # a Short cut from a section of the long video's narration (same voice file, the rest dropped)
        from .dsl import sid_num

        lo, hi = sid_num(only[0]), sid_num(only[1])
        if lo is None or hi is None or lo > hi:
            raise ValueError(f"bad --range {only[0]}-{only[1]}: use s38-s47")
        dropped = [s.id for s in sents if not lo <= (sid_num(s.id) or 0) <= hi]
        sents = [s for s in sents if lo <= (sid_num(s.id) or 0) <= hi]
        if not sents:
            raise ValueError(f"--range {only[0]}-{only[1]} matches no sentence of {vo}")
    vertical = aspect == "9:16"
    target = shot or (2.2 if vertical else 3.2)
    resolve_line = resolve_line or (lambda q, near: quote_data(ing, film.id, q, line_model, near=near))

    scenes = film.scenes or [(0.0, film.dur)]
    used_spans: list[tuple[float, float]] = []  # film time of every line played or rejected: never twice

    def used(a: float, b: float) -> bool:
        return any(a < y and x < b for x, y in used_spans)
    rows: list[str] = []
    notes: list[str] = []
    cursor = 0.0
    run = 0.0
    chapter_n = 0
    moving_next = True
    cam_i = still_i = 0
    auto = 0
    last_line_at = -1e9
    pending_payoff = False
    quiet_until = -1.0

    def span(i: int) -> float:  # screen time of sentence i, the breath before the next one included
        return (sents[i + 1].start - sents[i].start) if i + 1 < len(sents) else (sents[i].end - sents[i].start)

    def scene_after(t: float, k: int = 0) -> tuple[float, float]:
        i = next((j for j, (a, b) in enumerate(scenes) if b > t + 0.05), len(scenes) - 1)
        i = min(i + k, len(scenes) - 1)
        return scenes[i]

    avoid_r = [(ra, min(rb, film.dur)) for ra, rb in (avoid or [])]
    back_n = 0

    def in_avoid(a: float, b: float) -> tuple[float, float] | None:
        return next(((ra, rb) for ra, rb in avoid_r if a < rb and ra < b), None)

    def clear(t: float) -> float:
        """Move a picture time out of an --avoid range (burned-in credits, logos): past it, or before it at the end."""
        nonlocal back_n
        r = in_avoid(t, t + 0.01)
        if r is None:
            return t
        if r[1] < film.dur - 1.0:
            return r[1] + 0.05
        back_n += 1
        return max(0.0, r[0] - 3.0 - 5.0 * (back_n % 6))  # vary the frame: the walk keeps landing here

    def picture(t: float, dur: float, want_still: bool | None, exact: bool = False, margin: float = SNAP) -> tuple[str, bool, float]:
        nonlocal moving_next
        if in_avoid(t, t + 0.01):
            if exact:
                notes.append(f"@{fmt_time(round(t, 2))} is inside an --avoid range: moved to {fmt_time(round(clear(t), 2))}")
            t = clear(t)
        a, b = scene_after(t)
        if not exact and (r := in_avoid(a, b)) and t < r[0]:
            b = r[0]  # the scene runs into the avoided range: stop before it
        too_long = dur > CLIP_MAX - margin  # lint E301: a moving film clip is capped; a still is not
        if exact:  # the script named this frame: use it as written (still when a moving clip cannot follow, E302/E301)
            still = bool(want_still) or too_long or not moving_next or b - t < min(dur, CLIP_MAX) + 0.3
            moving_next = still
            return f"{film.id}@{fmt_time(round(t, 2))}" + ("|still" if still else ""), still, b
        if a < t <= b - 0.3:
            a = t
        still = (not moving_next) if want_still is None else want_still
        if not still and (too_long or b - a < min(dur, CLIP_MAX) + 0.3):
            still = True  # a scene shorter than the shot runs into the next one
        moving_next = still
        if still:
            tc = a + min(0.45 * (b - a), 2.0)
            return f"{film.id}@{fmt_time(round(tc, 2))}|still", True, b
        tc = a + min(0.4, 0.15 * (b - a))
        return f"{film.id}@{fmt_time(round(tc, 2))}", False, b

    def cam_for(still: bool) -> str:
        nonlocal cam_i, still_i
        if still:
            c = STILL_CAMS[still_i % len(STILL_CAMS)]
            still_i += 1
            return c
        c = MOVE_CAMS[cam_i % len(MOVE_CAMS)]
        cam_i += 1
        return c

    def line_beat(q: dict, label: str, lo: float = LINE_MIN, said: str | None = None) -> bool:
        nonlocal run, last_line_at, pending_payoff, cursor
        if q is None:
            notes.append(f"{label}: no match in the film dialogue; row skipped")
            return False
        d = round(q["word_end"] - q["t_in"] + 0.03, 2)
        if not (lo <= d <= LINE_MAX):
            notes.append(f"{label}: '{q['text']}' is {d:.2f}s (keep {lo}-{LINE_MAX}s); row skipped")
            return False
        cam = "static" if depth == "none" else "dolly_3d_full"
        # the subtitle shows the intended words (the cue, or the film's segment transcript); word-level ASR mishears
        # ("sellers of death draft" for "the cellar is a death trap")
        text = (said or q["text"]).strip()
        heard = q["text"].strip()
        if said and difflib.SequenceMatcher(None, _norm(heard), _norm(said)).ratio() < 0.75:
            if label.startswith("auto"):  # nobody asked for these words: show what was cut
                text = heard
            else:
                notes.append(f"{label}: word alignment heard '{heard}' for '{said}': listen to this row "
                             "(if the start is clipped, cue a shorter phrase or fix the subtitle with ct patch)")
        rows.append(f"@{film.id}@{fmt_time(q['t_in'])}~{d:g},line,{cam},hard,sub_clean:{_q(text)},_")
        used_spans.append((q["t_in"], q["t_in"] + d))
        run, last_line_at, pending_payoff = 0.0, q["t_in"], True
        cursor = max(cursor, q["t_in"])
        return True

    def auto_line() -> bool:
        nonlocal auto
        cands = [(s, e, t) for s, e, t in film.lines
                 if 2.2 <= e - s <= 5.5 and len(t.split()) >= 5 and not used(s, e) and not in_avoid(s, e) and abs(s - last_line_at) > 20]
        ahead = sorted((c for c in cands if cursor - 40 <= c[0] <= cursor + 240), key=lambda c: abs(c[0] - cursor))
        # the film is silent for minutes (a chase, a fire): echo an earlier line instead, as a callback
        back = sorted((c for c in cands if cursor - CALLBACK_WINDOW <= c[0] < cursor - 40), key=lambda c: cursor - c[0])
        for s, e, t in ahead[:6] + back[:4]:  # word alignment can shorten a segment below LINE_MIN: try the next one
            q = resolve_line(t, s)
            if q is None or not (LINE_MIN <= q["word_end"] - q["t_in"] + 0.03 <= LINE_MAX) or used(q["t_in"], q["word_end"]):
                used_spans.append((s, e))  # the text matched elsewhere, or too short: never try this segment again
                continue
            if line_beat(q, f"auto line near {fmt_time(round(cursor))}", said=t):
                auto += 1
                kind = "callback line" if s < cursor - 40 else "auto line beat"
                notes.append(f"{kind} at {fmt_time(round(s, 1))}: \"{q['text']}\" (replace with a `line:` cue if it misses the point)")
                return True
        nonlocal quiet_until
        quiet_until = cursor + 45.0  # a dialogue-free stretch of the film: say so once, not on every sentence
        notes.append(f"the film has no usable line near {fmt_time(round(cursor))}: add a `line:` cue (or accept W312 there)")
        return False

    chapter_sids: list[str] = []
    music_cues: dict[str, str] = {}
    for si, s in enumerate(sents):
        cue = parse_cue(s.cue)
        if cue.chapter and vertical:
            cue.chapter = None  # a Short has no chapter cards: one idea, start to payoff
        if cue.chapter:
            chapter_sids.append(s.id)
        if cue.music:
            music_cues[s.id] = cue.music
        if cue.chapter:
            chapter_n += 1
            n = ORD[chapter_n - 1] if chapter_n <= len(ORD) else str(chapter_n)
            if rows:
                rows.append(f"_~2.4,black,static,dip_black,chapter_card:{_q(f'Part {n}|{cue.chapter}')},braam")
            else:  # frame 0 is the hook (S1/E005): the first chapter becomes the hook title instead of a black card
                cue.mgs.setdefault("hook", cue.chapter if not title else f"{title}|{cue.chapter}")
        if cue.at is not None:
            cursor = cue.at
        d = s.end - s.start
        tgt = target * RHYTHM[si % len(RHYTHM)]  # vary picture length: montage beats and breathing shots (W102/W109)
        if s.start - sents[0].start < 15.0:
            tgt = min(tgt, 2.3 if not vertical else 1.8)  # the hook: fast cuts in the first 15 s (W120)
        if vertical:
            tgt = min(tgt, 2.6)  # Shorts: a change every 1.5-3 s (critique S2), with room for the split's snap
        parts = max(1, math.ceil(d / tgt - 0.15))
        parts = min(parts, 2)  # 3 equal parts of one sentence read as a metronome (W109)
        cap = 2.9 if vertical else CLIP_MAX + 0.6  # Shorts: S2 fails any shot over 3 s
        while span(si) / parts > cap and parts < 4:  # ...unless the pictures would run past the cap
            parts += 1
        mg = None
        for k, v in cue.mgs.items():
            mg = f"{MG_KEYS[k]}:{_q(v)}"
            break
        if si == 0 and mg is None and title:
            mg = f"hook_title:{_q(title + ('|' + kicker if kicker else ''))}"
        t = cursor
        for p in range(parts):
            at = s.id if parts == 1 else f"{s.id}:{p + 1}/{parts}"
            want_still = cue.still if (p == 0 and cue.at is not None) else None
            payoff = pending_payoff and p == 0
            if payoff:
                want_still = True
            vis, still, scene_end = picture(t, span(si) / parts, want_still, margin=SNAP if parts > 1 else 0.15, exact=(p == 0 and cue.at is not None and not payoff))
            cam = cam_for(still)
            sfx = "_"
            cell_mg = mg if p == 0 else None
            if payoff:
                if depth == "full":
                    cam = "pull_to_board"
                    if cue.thread:
                        cell_mg = (cell_mg + "+" if cell_mg else "") + f"red_thread:{_q(cue.thread)}"
                else:
                    cam = "push_fast"
                sfx = "hit_sub"
                pending_payoff = False
            elif cue.chapter and p == 0 and depth == "full":
                cam = "dolly_3d_in"
            elif p == 0 and cue.line:
                sfx = "riser_short@end" if parts == 1 else "_"
            if p == parts - 1 and cue.line and parts > 1 and sfx == "_":
                sfx = "riser_short@end"
            rows.append(f"{at},{vis},{cam},hard,{cell_mg or '_'},{sfx}")
            t = scene_end + 0.01
        cursor = t
        run += span(si)
        if cue.line:
            line_beat(resolve_line(cue.line, cursor), f"{s.id} line", lo=CUED_LINE_MIN, said=cue.line)
        elif si < len(sents) - 1 and cursor >= quiet_until and not parse_cue(sents[si + 1].cue).line and \
                run + span(si + 1) > run_max:  # look ahead: never let a run pass 25 s (W312)
            auto_line()

    if end_screen > 0 and not vertical:  # room for YouTube's end-screen elements (5-20 s): session watch time
        label = (kicker.split("·")[0].strip() if kicker else title) or "Thanks for watching"
        rows.append(f"_~{min(20.0, max(5.0, end_screen)):g},black,static,dip_black,end_screen:{_q(label.upper() + '|Keep watching')},_")
    head = [f"title: {_q(title or 'Untitled')}", "mode: " + ("shortform-viral" if vertical else "cinema-essay"), f"rig: {rig}", "stage_3d: darkroom_fog_v1",
            f'aspect: "{aspect}"', f"fps: {fps}", "pace: tight", "guard: strict", f"vo: {vo}", "bgm: drone_dark|duck=carve"]
    if dropped:
        head.append(f"drop[{len(dropped)}]: " + ",".join(dropped))
    arc = score_arc(chapter_sids, music_cues, title)
    if arc:
        head.append("score: " + ",".join(f"{a}:{b}" for a, b in arc))
    head += [f"shots[{len(rows)}]{{at,vis,cam,cut,mg,sfx}}:"]
    vo = sents[-1].end - sents[0].start
    other = sum(float(m.group(1)) for r in rows if (m := re.match(r"^[@_][^~,]*~([0-9.]+),", r)) and "end_screen:" not in r)
    return Draft("\n".join(head + ["  " + r for r in rows]) + "\n", notes, auto, len(rows), vo / (vo + other) if vo > 0 else 0.0)
