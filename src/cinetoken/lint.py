"""`ct lint`: parse + compile + craft + fair-use checks, one line per finding.

Rules live here as code, not as prose in an agent skill (ARCHITECTURE.md §1.2).

What these checks are, honestly:
* craft (W1xx): pacing and variety heuristics for watchability, tuned per rig.
* fair-use discipline (E30x/W30x): editorial guardrails that keep film footage in a
  supporting, commented role (short clips, interleaved analysis, muted source audio).
  They make a fair-use argument *easier to make*; they are not a legal opinion, they
  do not stop Content ID from matching footage, and nothing here tries to.
* None of this certifies YouTube monetization: YPP review judges the channel's
  originality, which comes from the script and the voice, not from the edit.
"""

from __future__ import annotations

import statistics

from . import catalog, dsl
from .issues import Issue
from .model import Edit, Ingest
from .rigs import get_rig
from .timeline import Timeline, compile_timeline

STILL_CAMS = {"static", "punch_115", "punch_130"}
PLAIN_CUTS = {"hard", "j", "l", "smash"}
ANALYSIS_MG = {"spotlight", "split_2x", "quote_card", "palette_bar", "plot_timeline", "chapter_card", "motif_compare", "rule_counter"}
CLEARED = {"public_domain", "cc0", "owned", "licensed"}
CLIP_CAP = 4.5
QUOTE_CAP = 2.5
LINE_CAP = 6.5  # a movie-line beat (narrator silent, the actor speaks): one complete line, never a scene
LINE_MIN = 2.0


def lint_text(text: str, ingest: Ingest | None) -> tuple[Edit | None, Timeline | None, list[Issue]]:
    edit, issues = dsl.parse(text)
    if edit is None or any(i.level == "E" for i in issues):
        return edit, None, _sorted(issues)
    if ingest is None:
        issues.append(Issue("E002", "no manifest; run `ct ingest <media_dir>` first"))
        return edit, None, issues
    tl, ci = compile_timeline(edit, ingest)
    issues += ci
    if tl is not None:
        issues += craft_checks(edit, tl)
        issues += fair_use_checks(edit, tl, ingest)
    return edit, tl, _sorted(issues)


def _sorted(issues: list[Issue]) -> list[Issue]:
    order = {"E": 0, "W": 1, "I": 2}
    return sorted(issues, key=lambda i: (order[i.level], i.row, i.code))


def _check_transitions(edit: Edit, tl: Timeline, out: list[Issue]) -> None:
    """Audit transition ratio, rig spacing, and Marvel consecutive-FX rotation."""
    n = len(edit.shots)
    fx = [s for s in edit.shots[1:] if s.cut.kind not in PLAIN_CUTS]
    run_kind, run_len = None, 0
    for s in edit.shots[1:]:
        k = s.cut.kind
        if k in PLAIN_CUTS:
            run_kind, run_len = None, 0
            continue
        run_len = run_len + 1 if k == run_kind else 1
        run_kind = k
        if run_len == 3:
            out.append(Issue("W103", "same transition 3x in a row", row=s.row, field="cut", value=k))
    if n > 1 and len(fx) / (n - 1) > 0.3:
        out.append(Issue("W103", f"{len(fx)}/{n - 1} cuts are effects (>30%)", hints=["prefer hard/j/l; save effects for section changes"]))

    if edit.rig in ("shade_on_essay_v2", "framevault_essay_v2", "cinemastix_3a_noir") and edit.aspect != "9:16":
        flashy = {"glitch_rgb", "whip_l", "whip_r", "zoom_in", "burn_fade", "flash_cut"}
        last_fx_t = -999.0
        for i, s in enumerate(edit.shots[1:], 1):
            t_cut = tl.shot_frames[i][0] / max(tl.fps, 1)
            if s.cut.kind == "glitch_rgb":
                out.append(Issue("W112", "glitch_rgb jars immersion in a film-school essay", row=s.row, field="cut", value="glitch_rgb", hints=["hard", "j0.35", "dip_black"]))
            elif s.cut.kind in flashy and (t_cut - last_fx_t) < 30.0:
                out.append(Issue("W112", f"{s.cut.kind} too close to previous effect cut (<30s)", row=s.row, field="cut", value=s.cut.kind, hints=["use hard/j0.35/l0.30"]))
            if s.cut.kind in flashy:
                last_fx_t = t_cut

    if edit.rig in ("shade_on_marvel_v3", "framevault_marvel_v3"):
        prev_fx = None
        for s in edit.shots[1:]:
            k = s.cut.kind
            if k in PLAIN_CUTS:
                continue
            if k == prev_fx:
                out.append(Issue("W113", f"same effect transition '{k}' twice in a row", row=s.row, field="cut", value=k,
                                 hints=["choose by the beat: trailer_slam = reveal, whip_streak = escalation, shadow_dissolve = time/mood shift; never by rotation"]))
            prev_fx = k


def _check_mechanical(edit: Edit, tl: Timeline, out: list[Issue]) -> None:
    """W114 moves/transitions on a fixed cycle (a builder's x[i % n]); W116 the same footage shown twice."""
    from .camera import split_chain
    from .gold import period, reused_footage

    cams = [split_chain(s.cam)[0] for s in edit.shots if not s.vis.line]
    fx = [s.cut.kind for s in edit.shots[1:] if s.cut.kind not in PLAIN_CUTS]
    for what, seq in (("camera moves", cams), ("effect transitions", fx)):
        p = period(seq)
        if p:
            out.append(Issue("W114", f"{what} repeat on a fixed {p}-step cycle", field="cam" if what.startswith("camera") else "cut",
                             hints=["pick each by what the shot does (hook, reveal, line, breather), not by rotation"]))
    for q in tl.quotes:  # W117: the narrator talks over an actor (j/l cut or a quote laid on a VO shot)
        for r in tl.voice:
            if not r.src:
                continue
            ov = min(q.tl_start + q.dur, r.tl_start + r.dur) - max(q.tl_start, r.tl_start)
            if ov > 0.15:
                out.append(Issue("W117", f"narration overlaps the movie {'line' if q.line else 'quote'} by {ov:.2f}s: two voices at once",
                                 row=q.row, field="at", hints=["end the VO before the line (hard cut, not j/l), or move the quote to a gap _~N row"]))
                break
    for first, row, media, ov in reused_footage(tl):
        out.append(Issue("W116", f"{media} footage already shown at r{first} ({ov:.1f}s overlap)", row=row, field="vis",
                         hints=["move the in-point past the earlier use, or pick another shot with ct find"]))


def craft_checks(edit: Edit, tl: Timeline) -> list[Issue]:
    out: list[Issue] = []
    rig = get_rig(edit.rig)
    durs = [tl.shot_dur(i) for i in range(len(edit.shots))]

    # W199: accepted code the renderer does not draw yet (honest degradation, not silent)
    for s in edit.shots:
        for part in s.cam.split("+"):
            if catalog.CAM.get(part, ("ok",))[0] == "plan":
                out.append(Issue("W199", f"planned; renders as {catalog.CAM_SUBST.get(part, 'static')}", row=s.row, field="cam", value=part))
        if s.mg and catalog.MG[s.mg.type][0] == "plan":
            sub = catalog.MG_SUBST.get(s.mg.type)
            out.append(Issue("W199", f"planned; {'renders as ' + sub if sub else 'skipped'}", row=s.row, field="mg", value=s.mg.type))

    # W101: too long without a change of visual state
    for i, (s, d) in enumerate(zip(edit.shots, durs)):
        move = s.cam.split("+")
        still_frame = tl.shot_kind[i] in ("still", "image", "color") or s.vis.id == "talk"
        no_change = all(m in STILL_CAMS or m in catalog.CAM_MODS for m in move) and s.mg is None
        if (still_frame and no_change and d > rig.max_hold) or d > 2 * rig.max_hold:
            out.append(Issue("W101", f"{d:.1f}s without a visual change (rig max {rig.max_hold:g}s)", row=s.row,
                             hints=["split the shot", "cam push_slow", "add mg"]))

    n = len(durs)
    if n >= 6:  # W102: monotone rhythm
        mean = statistics.fmean(durs)
        cv = statistics.pstdev(durs) / mean if mean else 0.0
        if cv < rig.cv_min:
            out.append(Issue("W102", f"shot lengths too even (cv={cv:.2f} < {rig.cv_min:g})", hints=["mix 1.5-3s montage with 4-5.5s breathing shots"]))
    for i in range(2, n):  # W109: three in a row of the same length
        a, b, c = durs[i - 2 : i + 1]
        if max(a, b, c) - min(a, b, c) < 0.15:
            out.append(Issue("W109", f"3 shots in a row at ~{b:.1f}s", row=edit.shots[i].row, hints=["merge or split one of them"]))

    hook = [d for i, d in enumerate(durs) if tl.shot_frames[i][0] / tl.fps < 15.0]  # W120
    if len(hook) >= 2 and statistics.fmean(hook) > rig.hook_asl:
        out.append(Issue("W120", f"first 15s ASL {statistics.fmean(hook):.1f}s > {rig.hook_asl:g}s hook target", hints=["split the opening into 1.8-2.8s beats"]))

    _check_transitions(edit, tl, out)
    _check_mechanical(edit, tl, out)

    # W104: sfx density (beds excluded)
    n_sfx = sum(1 for s in edit.shots for x in s.sfx if not x.name.startswith("amb_"))
    minutes = max(tl.duration / 60.0, 1 / 60)
    if n_sfx / minutes > rig.sfx_per_min:
        out.append(Issue("W104", f"{n_sfx / minutes:.1f} sfx/min > {rig.sfx_per_min} for rig {rig.name}"))

    # W105: overlay fighting a tight punch-in
    for s in edit.shots:
        if s.mg and "punch_130" in s.cam and s.mg.type not in ("kw_pop", "stamp"):
            out.append(Issue("W105", "mg over a 130% punch-in crowds the frame", row=s.row, hints=["cam static", "cam push_slow"]))
        if s.mg and s.mg.type == "split_2x" and s.vis.id2 is None:
            out.append(Issue("W111", "split_2x labels need a split picture", row=s.row, field="vis", hints=[f"{s.vis.id}+<other>"]))
        if s.mg and s.mg.type == "chapter_card" and s.vis.id not in ("black", "paper"):
            out.append(Issue("I112", "chapter_card covers the picture; vis black is cheaper", row=s.row, field="vis"))

    # W108: visible jump cut inside the same camera without a size change
    bodies = [v for v in tl.vsegs if v.kind == "body"]
    for prev, v in zip(bodies, bodies[1:]):
        if v.sync and prev.sync and prev.pieces[-1].media == v.pieces[0].media:
            p_end = prev.pieces[-1].src_in + prev.pieces[-1].dur
            if abs(v.pieces[0].src_in - p_end) > 0.05 and prev.cam == v.cam and v.cam in STILL_CAMS and edit.shots[v.index].cut.kind in ("hard", "j", "l"):
                out.append(Issue("W108", "jump cut on same framing", row=v.row, field="cam", hints=["punch_115" if v.cam != "punch_115" else "static"]))

    out.append(rhythm_report(edit, tl, durs))
    return out


def fair_use_checks(edit: Edit, tl: Timeline, ingest: Ingest) -> list[Issue]:
    out: list[Issue] = []
    media = ingest.media_by_id()
    film_ids = {m.id for m in ingest.media if m.kind == "film"}
    if not film_ids:
        return out

    def in_scope(mid: str) -> bool:
        if mid not in film_ids or edit.guard == "off":
            return False
        return edit.guard == "strict" or (media[mid].rights or "fair_use") not in CLEARED

    durs = [tl.shot_dur(i) for i in range(len(edit.shots))]
    dyn = [tl.shot_kind[i] == "video" and tl.shot_media[i] in film_ids for i in range(len(edit.shots))]
    for i, s in enumerate(edit.shots):
        mid = tl.shot_media[i]
        if not in_scope(mid):
            continue
        line = bool(s.vis.line)
        if line and durs[i] > LINE_CAP + 1e-6:
            out.append(Issue("E301", f"line beat {durs[i]:.1f}s > {LINE_CAP:g}s: one line, not a scene", row=s.row, field="at",
                             hints=["ct quote <film> \"<the line>\" for a tighter cut"]))
        elif dyn[i] and not line and durs[i] > CLIP_CAP + 1e-6:
            out.append(Issue("E301", f"film clip {durs[i]:.1f}s > {CLIP_CAP:g}s cap (guard {edit.guard})", row=s.row, field="vis", value=mid,
                             hints=["split: clip + still/spotlight", f"{s.vis.id}|still"]))
        if line and s.vis.quote and s.vis.quote < LINE_MIN - 1e-6:
            out.append(Issue("I310", f"line beat {s.vis.quote:g}s < {LINE_MIN:g}s: lands like a sting, not a beat (fine for punchlines)", row=s.row, field="at"))
        if not line and s.vis.quote and s.vis.quote > QUOTE_CAP + 1e-6:
            out.append(Issue("E303", f"quoted source audio {s.vis.quote:g}s > {QUOTE_CAP:g}s", row=s.row, field="vis", hints=[f"quote:{QUOTE_CAP:g}"]))
        if s.at.kind == "gap" and dyn[i] and not s.vis.quote:
            out.append(Issue("W306", "film plays with no voice-over or quote: commentary carries fair use", row=s.row, field="at"))
        if i > 0 and dyn[i] and dyn[i - 1] and tl.shot_media[i - 1] == mid and not line and not edit.shots[i - 1].vis.line:
            prev = edit.shots[i - 1]
            analysed = (s.mg and s.mg.type in ANALYSIS_MG) or (prev.mg and prev.mg.type in ANALYSIS_MG)
            if not analysed:
                out.append(Issue("E302", "two moving clips of the same film back to back", row=s.row, field="vis", value=mid,
                                 hints=[f"{s.vis.id}|still +parallax_3d", "mg spotlight", "insert another source"]))

    # I305: the numbers a reviewer (or a fair-use argument) would ask for
    total = tl.duration or 1.0
    film_t = sum(d for i, d in enumerate(durs) if tl.shot_media[i] in film_ids)
    moving_t = sum(d for i, d in enumerate(durs) if dyn[i])
    vo_t = sum(r.dur for r in tl.voice if r.src)
    longest, run = 0.0, 0.0
    for i, d in enumerate(durs):
        run = run + d if dyn[i] else 0.0
        longest = max(longest, run)
    q = sum(c.dur for c in tl.quotes)
    out.append(Issue("I305", f"film on screen {film_t / total:.0%} (moving {moving_t / total:.0%}), voice-over {vo_t / total:.0%}, "
                             f"longest moving run {longest:.1f}s, source audio {q:.1f}s"))
    if vo_t / total < 0.6:
        out.append(Issue("W307", f"voice-over covers {vo_t / total:.0%} of runtime (< 60%): add commentary"))
    out += weave_checks(edit, tl)
    return out


def weave_checks(edit: Edit, tl: Timeline) -> list[Issue]:
    """The dialogue weave: setup (VO) -> the movie speaks (line beat) -> payoff (VO)."""
    from .rigs import get_rig

    out: list[Issue] = []
    shots = edit.shots
    for i, s in enumerate(shots):
        if not s.vis.line:
            continue
        nxt = shots[i + 1] if i + 1 < len(shots) else None
        button = nxt is not None and nxt.at.kind == "gap" and any(m.type == "chapter_card" for m in ([nxt.mg] if nxt.mg else []) + list(nxt.mg3))
        short_end = nxt is None and (edit.mode == "shortform-viral" or edit.aspect == "9:16")  # a Short ends on the line: it loops
        if (nxt is None or nxt.at.kind != "talk") and not button and not short_end:  # a line that closes a chapter is its own payoff
            out.append(Issue("W308", "line beat with no narrated payoff right after it: the line needs its point landed", row=s.row, field="at",
                             hints=["next row: s<NN>,<still>,pull_to_board,hard,red_thread:\"..\",hit_sub"]))
        if s.cam not in ("dolly_3d_full", "dolly_3d_in", "static", "push_slow", "matte+static", "matte+push_slow"):
            out.append(Issue("I311", f"line beats read best on dolly_3d_full (the face, full frame); {s.cam} competes with the line", row=s.row, field="cam"))
    rig = get_rig(edit.rig)
    run_max = float(rig.extra.get("vo_run_max", 0) or 0)
    if run_max:  # the rig sets a narration ceiling: it holds whether or not the cut has line beats yet
        run, start_row = 0.0, shots[0].row if shots else 1
        for i, s in enumerate(shots):
            if s.vis.line:
                run, start_row = 0.0, (shots[i + 1].row if i + 1 < len(shots) else s.row)
                continue
            run += tl.shot_dur(i)
            if run > run_max + 1e-6:
                out.append(Issue("W312", f"narration runs {run:.0f}s without the movie speaking (> {run_max:g}s, rig {rig.name})", row=start_row,
                                 hints=["insert a line beat: @<film>@<tc>~<sec>,line,dolly_3d_full,hard,_,_  (ct quote prints one)"]))
                run = -1e9  # report once per run
    return out


def rhythm_report(edit: Edit, tl: Timeline, durs: list[float]) -> Issue:
    mean = statistics.fmean(durs)
    sd = statistics.pstdev(durs)
    longest = max(range(len(durs)), key=lambda i: durs[i])
    n = max(len(edit.shots) - 1, 1)
    plain = sum(1 for s in edit.shots[1:] if s.cut.kind in ("hard", "smash"))
    jl = sum(1 for s in edit.shots[1:] if s.cut.kind in ("j", "l"))
    m, s = divmod(round(tl.duration), 60)
    return Issue(
        "I201",
        f"shots={len(durs)} dur={m}:{s:02d} ASL={mean:.1f}s sd={sd:.1f} cv={sd / mean if mean else 0:.2f} "
        f"longest={durs[longest]:.1f}s(r{edit.shots[longest].row}) cuts hard={plain * 100 // n}% jl={jl * 100 // n}% fx={(n - plain - jl) * 100 // n}%",
    )
