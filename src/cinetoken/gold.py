"""Gold profiles: the owner-approved cut, measured, becomes the pass/fail band for every later video.

`ct gold <edit.cine> --name shade_on` measures an approved edit (no render needed) and writes
~/.cinetoken/profiles/shade_on.json. An edit opts in with the meta line `gold: shade_on`;
`ct qa` then runs G1, which fails when the new cut drifts outside the gold's bands.

Everything here is measured from the edit and its compiled timeline, so it is cheap (no
decoding) and runs before a render as part of lint-time planning too.

Why rates and ratios: the gold is usually a 3-6 minute sample, the videos it governs run 10+ minutes.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from .critique import Check
from .model import Edit
from .project import home
from .timeline import Timeline

PLAIN_CUTS = {"hard", "j", "l", "smash"}
CARD_MG = {"chapter_card", "location_slam", "hook_title", "plot_timeline", "motif_compare", "rule_counter"}
SHORT_SHOT = 1.0  # seconds: under this reads as a flash cut


def profiles_dir() -> Path:
    return home() / "profiles"


def _move(cam: str) -> str:
    from .camera import split_chain

    return split_chain(cam)[0]


def period(seq: list[str], max_p: int = 8, min_match: float = 0.8) -> int | None:
    """Smallest p with seq[i] == seq[i+p] for >= min_match of positions: a cut made by `x[i % p]`.

    A human edit repeats favourite moves, but not on a fixed cycle; a builder that rotates a
    tuple does. A single repeated value is monotony, not rotation, and is not flagged here.
    """
    for p in range(2, max_p + 1):
        if len(seq) < 3 * p or len(set(seq[:p])) < 2:
            continue
        same = sum(seq[i] == seq[i + p] for i in range(len(seq) - p))
        if same / (len(seq) - p) >= min_match:
            return p
    return None


def reused_footage(tl: Timeline, min_overlap: float = 0.5) -> list[tuple[int, int, str, float]]:
    """(earlier row, later row, media, overlap s) for moving footage shown twice."""
    seen: list[tuple[int, str, float, float]] = []
    out: list[tuple[int, int, str, float]] = []
    for v in tl.vsegs:
        if v.kind != "body":
            continue
        for p in list(v.layer.pieces) + list(v.layer.pieces2):
            if p.kind != "video" or not p.media or p.dur <= 0:
                continue
            a, b = p.src_in, p.src_in + p.dur
            for row, m, a0, b0 in seen:
                ov = min(b, b0) - max(a, a0)
                if m == p.media and row != v.row and ov >= min_overlap:
                    out.append((row, v.row, m, round(ov, 2)))
                    break
            seen.append((v.row, p.media, a, b))
    return out


def measure(edit: Edit, tl: Timeline) -> dict:
    n = len(edit.shots)
    end_screen = sum(tl.shot_dur(i) for i, sh in enumerate(edit.shots) if sh.mg and sh.mg.type == "end_screen")
    runtime = max(1e-6, tl.duration - end_screen)
    minutes = runtime / 60
    body = [tl.shot_dur(i) for i, sh in enumerate(edit.shots) if not sh.vis.line and not (sh.mg and sh.mg.type == "end_screen")]
    vo = sum(r.dur for r in tl.voice if r.src)
    lines = [q for q in tl.quotes if q.line]
    run, best = 0.0, 0.0
    for i, sh in enumerate(edit.shots):
        run = 0.0 if sh.vis.line else run + tl.shot_dur(i)
        best = max(best, run)
    cuts = [s.cut.kind for s in edit.shots[1:]]
    fx = [k for k in cuts if k not in PLAIN_CUTS]
    mgs = [s.mg for s in edit.shots if s.mg]
    sfx = [x for s in edit.shots for x in s.sfx if not x.name.startswith("amb_")]
    cams = [_move(s.cam) for s in edit.shots if not s.vis.line]
    return {
        "runtime_s": round(runtime, 1),
        "shots": n,
        "asl_s": round(statistics.fmean(body), 2) if body else 0.0,
        "short_shot_share": round(sum(d < SHORT_SHOT for d in body) / len(body), 3) if body else 0.0,
        "vo_share": round(vo / runtime, 3),
        "line_beats": len(lines),
        "line_every_s": round(runtime / len(lines), 1) if lines else runtime,
        "max_narration_run_s": round(best, 1),
        "fx_ratio": round(len(fx) / len(cuts), 3) if cuts else 0.0,
        "fx_kinds": len(set(fx)),
        "marks_per_min": round((len(mgs) + len(sfx)) / minutes, 2),
        "cards_per_min": round(sum(m.type in CARD_MG for m in mgs) / minutes, 3),
        "cam_rotation": period(cams),
        "fx_rotation": period(fx),
        "reused_s": round(sum(o for *_, o in reused_footage(tl)), 1),
    }


def bands(g: dict) -> dict:
    """Pass bands around a gold measurement. Tunable per profile by editing the JSON."""
    return {
        "asl_s": [round(g["asl_s"] * 0.75, 2), round(g["asl_s"] * 1.35, 2)],
        "short_shot_share": [0.0, round(g["short_shot_share"] + 0.05, 3)],
        "vo_share": [0.0, round(min(0.80, g["vo_share"] + 0.03), 3)],
        # house rules cap the gold: a line beat at least every 30 s, narration runs <= 30 s (C1, rig target 25 s)
        "line_every_s": [0.0, round(min(30.0, max(g["line_every_s"] * 1.35, g["line_every_s"] + 8)), 1)],
        "max_narration_run_s": [0.0, round(min(30.0, max(g["max_narration_run_s"] * 1.25, g["max_narration_run_s"] + 5)), 1)],
        "fx_ratio": [round(g["fx_ratio"] * 0.5, 3), round(g["fx_ratio"] * 1.5 + 0.02, 3)],
        "fx_kinds": [round(g["fx_kinds"] * 0.6), 99],
        "marks_per_min": [round(g["marks_per_min"] * 0.7, 2), 999],
        "cards_per_min": [round(g["cards_per_min"] * 0.6, 3), 999],
        "reused_s": [0.0, max(3.0, g["reused_s"])],
    }


WHY = {
    "asl_s": "average shot length drifted from the approved pace",
    "short_shot_share": "too many sub-1s shots: reads as flashing/jumpy",
    "vo_share": "narration crowds out the movie",
    "line_every_s": "the movie speaks too rarely",
    "max_narration_run_s": "one narration stretch runs too long",
    "fx_ratio": "effect transitions used much more/less than the approved cut",
    "fx_kinds": "too few kinds of transition: one trick repeated",
    "marks_per_min": "too few edit marks (cards, sfx, callouts) per minute: plain/PPT feel",
    "cards_per_min": "too few chapter/location cards: no structure",
    "reused_s": "the same footage is shown twice",
}


def make_profile(name: str, edit_file: Path, edit: Edit, tl: Timeline) -> dict:
    g = measure(edit, tl)
    return {"name": name, "gold_edit": str(edit_file), "rig": edit.rig, "aspect": edit.aspect, "gold": g, "bands": bands(g)}


def save_profile(prof: dict) -> Path:
    d = profiles_dir()
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{prof['name']}.json"
    p.write_text(json.dumps(prof, indent=1))
    return p


def load_profile(name: str, project_root: Path | None = None) -> dict | None:
    for d in ([project_root / "profiles"] if project_root else []) + [profiles_dir()]:
        p = d / f"{name}.json"
        if p.exists():
            return json.loads(p.read_text())
    return None


def check(edit: Edit, tl: Timeline, prof: dict) -> Check:
    m = measure(edit, tl)
    out: list[str] = []
    ok = True
    for k, (lo, hi) in prof["bands"].items():
        v = m.get(k)
        if v is None:
            continue
        if not (lo - 1e-9 <= v <= hi + 1e-9):
            ok = False
            out.append(f"{k} {v} outside {lo}..{hi} (gold {prof['gold'].get(k)}): {WHY.get(k, '')}")
    for k, what in (("cam_rotation", "camera moves"), ("fx_rotation", "transitions")):
        if m[k]:
            ok = False
            out.append(f"{what} repeat on a fixed {m[k]}-step cycle: pick each by the beat (hook, reveal, line), not by rotation")
    if edit.aspect != prof.get("aspect", edit.aspect):
        out.append(f"note: gold is {prof['aspect']}, this cut is {edit.aspect}")
    head = f"vs gold '{prof['name']}': ASL {m['asl_s']}s, VO {m['vo_share']:.0%}, line every {m['line_every_s']}s, {m['marks_per_min']} marks/min"
    return Check("G1", "gold bands", ok, [head] + out)
