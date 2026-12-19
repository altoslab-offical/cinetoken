"""`ct qa`: the one gate an agent runs before calling a video done (any agent: Claude, Antigravity, Codex).

G0 lint      no errors
T1 tech      frames exact, -14 +/- 0.5 LUFS, true peak <= -1 dBTP, audio and video the same length
G1 gold      with `gold: <profile>` in the edit: the cut stays inside the bands measured from the owner-approved
             cut (`ct gold`): pace, narration share, line-beat spacing, edit marks, cards, no rotation, no reused footage
C5 subs      burned subtitles never sit on a face (sampled at each cue)
V1 flash     no 1-6 frame logo/color plates or unreadable micro-shots (designed strobes and effect cuts excepted)
C*/S*/R*     `ct critique` for the edit's mode (cinema-essay: C1-C4 + R1-R4 retention; 9:16: S1-S4 + R4 dead air (+C2-C4 when used))
L1 length    long (16:9) videos run >= 10:00 (channel rule, 2026-12-06: 8+ minutes unlocks mid-rolls, and the
             owner publishes long-form at 10+ minutes); Shorts are judged by S1-S4 instead
P1-P4        the upload package (title, description + chapters, tags, thumbnail)

B1 benchmark this cut's measured edit grammar vs a reference profile (`bench: NAME`, ct bench --save; style)
A1 voice     streamer Shorts: the voice is >= 4 dB over game + music while a caption is up (demucs on the final file)
N1 variety   share of this cut's effects the channel's last 3 passing cuts already used (style: advises > 60%,
             names unused catalog options)
D1 defects   lint W114 (moves/transitions on a fixed cycle), W116 (the same footage twice), W117 (narration over a
             film line): mechanical defects, so they block
Defects block, style advises (owner decision 2026-12-09): G1, C1-C3, R1-R3, S1-S2 print ADVISE + the numbers and a
`style x/y` score; they never fail the verdict. Everything else is a defect and fails it.

Output is compact on purpose (token cost): one line per passing check, details only for failures and warnings.
Writes renders/qa/<stem>.json for dashboards and batch runs.
"""

from __future__ import annotations

import json
from pathlib import Path

from .critique import Check, check_json, critique, default_video, style_score, verdict
from .issues import has_errors
from .lint import lint_text
from .publish import check_package


LONG_MIN_S = 600.0
MECHANICAL = {"W114", "W116", "W117"}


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


def run_qa(project, edit_file: Path, video: Path | None = None, pkg: Path | None = None, render: bool = False, log=print,
           sample: bool = False) -> tuple[list[Check], Path]:
    """sample: a gold / approval sample (60-90 s), not an upload. L1 length and the P package checks are skipped and
    the report goes to renders/qa/<stem>.sample.json, which `ct stage` never reads, so a sample cannot be uploaded."""
    from .filememo import session
    from .jobs import heavy

    with heavy(f"qa {edit_file.name}", log=log), session():
        return _run_qa(project, edit_file, video, pkg, render, log, sample)


def _prefetch_calls(edit, video: Path) -> list[tuple]:
    """The whole-file passes this run's checks will make, in the order they are needed: T1's frame count and R128
    scan, the 32x18 frames V1 and B1 share, R4's levels, B1's Vision frames and soundtrack. They run on
    a few threads while critique works (demucs on the GPU); each check then reads the one shared result (filememo)."""
    from . import ffmpeg
    from .flash import thumbs_u8

    from .retention import _levels

    calls: list[tuple] = [(ffmpeg.count_frames, video), (ffmpeg._loudness, video), (thumbs_u8, video), (_levels, video)]
    if edit.bench:
        from . import bench

        if bench.load_profile(edit.bench) is not None:
            calls += [(bench.vision_full, video), (bench.pcm16k, video)]
    return calls


def _run_qa(project, edit_file: Path, video: Path | None, pkg: Path | None, render: bool, log, sample: bool = False) -> tuple[list[Check], Path]:
    from .filememo import prefetch
    from .jobs import workers

    text = edit_file.read_text()
    edit, tl, issues = lint_text(text, project.load_ingest())
    out_dir = project.renders / "qa"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / f"{edit_file.stem}{'.sample' if sample else ''}.json"
    if has_errors(issues) or tl is None or edit is None:
        checks = [Check("G0", "lint", False, [i.render() for i in issues if i.level == "E"][:12])]
    else:
        checks = [Check("G0", "lint", True, [f"{sum(i.level == 'W' for i in issues)} warnings"])]
        mech = [i for i in issues if i.code in MECHANICAL]
        checks.append(Check("D1", "mechanical defects", not mech,
                            [i.render() for i in mech][:12] or ["no rotation, reused footage or two voices at once"]))
        if render:
            from .build import build

            res = build(project, text, "final", out_name=project.output(edit_file, "final").name, log=log)
            video = res.output
        video = video or default_video(project, edit_file)
        with prefetch(_prefetch_calls(edit, video) if video is not None else [], workers=min(3, workers())):
            checks += _render_checks(project, edit_file, edit, tl, video, pkg, out_dir, sample)
    if edit is not None and verdict(checks) == "PASS" and not sample:
        from .novelty import record

        record(edit, edit_file)
    report.write_text(json.dumps({"edit": str(edit_file), "video": str(video) if video else None, "sample": sample,
                                  "verdict": verdict(checks), "style": style_score(checks),
                                  "checks": [check_json(c) for c in checks]}, indent=1))
    return checks, report


def _render_checks(project, edit_file: Path, edit, tl, video: Path | None, pkg: Path | None, out_dir: Path,
                   sample: bool) -> list[Check]:
    """T1 onward, in report order (a lint-clean edit)."""
    checks: list[Check] = []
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
    from .subsafe import c6_layout_clear

    checks.append(c6_layout_clear(edit, tl))
    if video is not None:
        from .clarity import a1_voice

        if (a1 := a1_voice(edit, tl, project.load_ingest(), video)) is not None:
            checks.append(a1)
    from .novelty import n1_variety

    checks.append(n1_variety(edit, edit_file))
    if edit.bench and video is not None:
        from .bench import b1_bench

        checks.append(b1_bench(video, edit.bench))
    short = edit.mode == "shortform-viral" or edit.aspect == "9:16"
    if not short and not sample:
        checks.append(length(tl.duration))
    if not sample:
        checks += check_package(pkg or package_for(project, edit_file), tl.duration, short=short)
    return checks


def compact(checks: list[Check]) -> str:
    """PASS lines collapse to one line (warnings kept); FAIL and ADVISE lines keep every detail."""
    out = []
    for c in checks:
        if c.ok:
            warns = [x for x in c.lines if "(warn" in x]
            out.append(f"PASS {c.code} {c.name}: {c.lines[0] if c.lines else ''}" + "".join(f"\n  {w}" for w in warns))
        else:
            out.append(c.render())
    out.append(f"verdict: {verdict(checks)}  style {style_score(checks)} (ADVISE = taste, never blocks)")
    return "\n".join(out)
