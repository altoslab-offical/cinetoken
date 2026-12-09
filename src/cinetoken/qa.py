"""`ct qa`: the one gate an agent runs before calling a video done (any agent: Claude, Antigravity, Codex).

G0 lint      no errors
T1 tech      frames exact, -14 +/- 0.5 LUFS, true peak <= -1 dBTP, audio and video the same length
G1 gold      with `gold: <profile>` in the edit: the cut stays inside the bands measured from the owner-approved
             cut (`ct gold`): pace, narration share, line-beat spacing, edit marks, cards, no rotation, no reused footage
C5 subs      burned subtitles never sit on a face (sampled at each cue)
V1 flash     no 1-6 frame logo/color plates or unreadable micro-shots (designed strobes and effect cuts excepted)
C*/S*/R*     `ct critique` for the edit's mode (cinema-essay: C1-C4 + R1-R4 retention; 9:16: S1-S4 (+C2-C4 when used))
L1 length    long (16:9) videos run >= 10:00 (channel rule, 2026-12-06: 8+ minutes unlocks mid-rolls, and the
             owner publishes long-form at 10+ minutes); Shorts are judged by S1-S4 instead
P1-P4        the upload package (title, description + chapters, tags, thumbnail)

Output is compact on purpose (token cost): one line per passing check, details only for failures and warnings.
Writes renders/qa/<stem>.json for dashboards and batch runs.
"""

from __future__ import annotations

import json
from pathlib import Path

from .critique import Check, critique, default_video
from .issues import has_errors
from .lint import lint_text
from .publish import check_package


LONG_MIN_S = 600.0


def length(duration: float) -> Check:
    m, sec = divmod(int(round(duration)), 60)
    ok = duration >= LONG_MIN_S
    hint = "" if ok else f"; needs {LONG_MIN_S - duration:.0f}s more: more chapters/line beats (craft/long-form.md), never padding"
    return Check("L1", "long-form length", ok, [f"{m}:{sec:02d} (min {int(LONG_MIN_S) // 60}:00){hint}"])


def package_for(project, edit_file: Path) -> Path:
    yt = project.renders / "yt"
    own = yt / f"{edit_file.stem}.md"
    return own if own.exists() or edit_file.stem != "edit" else yt / "metadata.md"


def tech(video: Path, frames: int) -> Check:
    from .build import verify

    v = verify(video, frames)
    ok = v["frames_ok"] and abs(v["I"] + 14) <= 0.5 and v["TP"] <= -1.0 and abs(v["video_s"] - v["audio_s"]) < 0.1
    return Check("T1", "tech master", ok, [f"{v['frames']}/{frames} frames, {v['I']:.1f} LUFS, TP {v['TP']:.1f} dBTP, "
                                         f"video {v['video_s']:.2f}s / audio {v['audio_s']:.2f}s"])


def run_qa(project, edit_file: Path, video: Path | None = None, pkg: Path | None = None, render: bool = False, log=print) -> tuple[list[Check], Path]:
    text = edit_file.read_text()
    edit, tl, issues = lint_text(text, project.load_ingest())
    out_dir = project.renders / "qa"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / f"{edit_file.stem}.json"
    if has_errors(issues) or tl is None or edit is None:
        checks = [Check("G0", "lint", False, [i.render() for i in issues if i.level == "E"][:12])]
    else:
        checks = [Check("G0", "lint", True, [f"{sum(i.level == 'W' for i in issues)} warnings"])]
        if render:
            from .build import build

            res = build(project, text, "final", out_name=project.output(edit_file, "final").name, log=log)
            video = res.output
        video = video or default_video(project, edit_file)
        if video is None:
            checks.append(Check("T1", "tech master", False, ["no render: ct render <edit> (or ct qa --render)"]))
        else:
            checks.append(tech(video, tl.total_frames))
        crit, _ = critique(project, edit_file, video)
        checks += crit
        if edit.gold:
            from .gold import check as gold_check
            from .gold import load_profile

            prof = load_profile(edit.gold, project.root)
            checks.append(gold_check(edit, tl, prof) if prof else
                          Check("G1", "gold bands", False, [f"no profile '{edit.gold}': ct gold <approved.cine> --name {edit.gold}"]))
        if video is not None:
            from .flash import v1_flash

            checks.append(v1_flash(tl, video, project.load_ingest(), edit))
        if edit.burn_subs != "none" and video is not None:
            from .subsafe import c5_subs_clear

            checks.append(c5_subs_clear(edit, tl, project.load_ingest(), video, out_dir))
        short = edit.mode == "shortform-viral" or edit.aspect == "9:16"
        if not short:
            checks.append(length(tl.duration))
        checks += check_package(pkg or package_for(project, edit_file), tl.duration, short=short)
    report.write_text(json.dumps({"edit": str(edit_file), "video": str(video) if video else None,
                                  "verdict": "PASS" if all(c.ok for c in checks) else "FAIL",
                                  "checks": [{"code": c.code, "ok": bool(c.ok), "lines": c.lines} for c in checks]}, indent=1))
    return checks, report


def compact(checks: list[Check]) -> str:
    """PASS lines collapse to one line (warnings kept); FAIL lines keep every detail."""
    out = []
    for c in checks:
        if c.ok:
            warns = [x for x in c.lines if "(warn" in x]
            out.append(f"PASS {c.code} {c.name}: {c.lines[0] if c.lines else ''}" + "".join(f"\n  {w}" for w in warns))
        else:
            out.append(c.render())
    out.append(f"verdict: {'PASS' if all(c.ok for c in checks) else 'FAIL'}")
    return "\n".join(out)
