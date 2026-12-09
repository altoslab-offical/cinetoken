"""MCP server: the same engine as `ct`, as tools for Claude Code, Antigravity or any MCP client.

stdio only. stdout belongs to the protocol, so every progress line goes to stderr and
the tools return compact text (plus contact-sheet images where seeing beats reading).
"""

from __future__ import annotations

import sys
from pathlib import Path

import anyio

INSTRUCTIONS = """CineToken: a video-editing compiler. You write a small text edit (.cine); it renders frame-exact video.
Loop: ct_ingest -> ct_look/ct_find (pick shots) -> write edit.cine -> ct_lint -> ct_render preview -> ct_critique (MANDATORY: look at its keyframe sheet yourself) -> ct_patch -> ct_qa render=true. Done means ct_qa verdict PASS (skill file QUALITY.md); never report done or upload on FAIL. Shorts: a second edit file (short_01.cine, aspect 9:16) in the same project gets the S1-S3 Shorts checks.
edit.cine:
  meta lines: title, rig (essay_noir|essay_warm|thriller_dark|studio_clean|cinemastix_3a_noir|<learned>), stage_3d darkroom_fog_v1|noir_board_v1, aspect 16:9|9:16|1:1|4:5, fps 24|30, pace tight|natural, guard strict|rights|off, bgm <music id>|duck=carve
  shots[N]{at,vis,cam,cut,mg,sfx}:   one row per shot, cells comma-separated, quote cells containing commas
  at : s05 | s05-s07 | s05:2/3 (part 2 of sentence s05 split at word pauses) | _~1.8 (gap seconds, for quotes/cards)
       | @<film>@44:02~3.5 LINE BEAT: narrator silent, the actor's line plays clean (score removed: |stem:vocal_only is the default, |stem:full keeps the mix); vis=line
  (column aliases: audio=at, cam_3d=cam, mg_3d=mg)
  vis: <media>@1:23:45.5 | <media>@t|still | <media>@t|quote:1.6 (play film audio) | a|still+b (split) | black | paper | talk
  cam: static push_slow push_fast pull_slow pan_l pan_r tilt_u drift punch_115 punch_130 parallax_3d(still only); +matte +shake_hit +dutch_3deg
       3D (real Z camera, DoF, motion blur, fog; no +modifiers): dolly_3d_in dolly_3d_full(line beats) pull_to_board(still: evidence wall, red thread) orbit_parallax(still) rack_3d_layers(doc_3d_hl) dutch_creep_3d
  cut: hard j0.3 l0.3 smash dissolve dip_black dip_white whip_l whip_r zoom_in luma_fade burn_fade glitch_rgb whip_fly_3d
  mg : hook_title:"Title|kicker" chapter_card:"Part one|Name" kw_pop:"Word" spotlight:"x:.5,y:.4,r:.2|Label" quote_card:"text|who" split_2x:"A|B" plot_timeline:"a -> b -> c" lower_third:"Name|role" stamp:"Text" cta_minimal:"Next video"
       3D, stack after one 2D mg with +: sub_clean:"line text" floating_tag:"01:42" red_thread:"label" doc_3d_hl:"highlight|title|line|line"
  sfx: whoosh_fast hit_sub braam riser_short sub_drop pop_soft ui_click shutter tick_clock foley_paper glitch_zap amb_drone (+ to stack, @cut|@mid|@end)
Rules the linter enforces (fix every E before rendering): every sentence used once or listed in drop; film clips <= 4.5s and quotes <= 2.5s under guard strict;
never two moving clips of the same film back to back (put a |still, another source, or an analysis mg between).
Dialogue weave (rig cinemastix_3a_noir): VO setup (+riser_short) -> line beat 2.0-6.5s on dolly_3d_full with sub_clean -> payoff row pull_to_board + red_thread + hit_sub;
a line beat every 3-5 shots, narration never > 25s unbroken (W312), VO <= 80% of runtime.
Use ct_find exact=true for word-exact film quotes. ct_catalog lists every code with status (plan = accepted but substituted).
Fair-use guard is editorial discipline, not legal advice; it does not and must not try to evade Content ID."""


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _proj(project: str):
    from .project import Project

    root = Path(project).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"project folder not found: {root}")
    return Project(root)


def _issues_text(issues, info: bool = True) -> str:
    return "\n".join(i.render() for i in issues if info or i.level != "I") or "ok"


def build_server():
    from mcp.server.mcpserver import Image, MCPServer

    srv = MCPServer(name="cinetoken", instructions=INSTRUCTIONS)

    @srv.tool(name="ct_ingest", description="Analyse <project>/<media_dir> (scenes, speech, film dialogue, rights) and return manifest.toon. Cached per file; cheap to re-run.")
    async def ct_ingest(project: str, media_dir: str = "media") -> str:
        def run() -> str:
            from .ingest import ingest
            from .manifest import to_toon

            p = _proj(project)
            ing = ingest(p.root / media_dir, p.load_ingest(), film_cache=p.dot / "film", log=_log)
            p.save_ingest(ing)
            p.manifest_path.write_text(to_toon(ing))
            return p.manifest_path.read_text()

        return await anyio.to_thread.run_sync(run)

    @srv.tool(name="ct_look", description="Contact sheet of a film/b-roll time range (e.g. '1:20:00-1:25:00') + the dialogue in it. Pick shots by the timecodes printed on the tiles.")
    async def ct_look(project: str, media: str, range: str = "", n: int = 24, max_lines: int = 40) -> list:
        def run():
            from .look import look

            p = _proj(project)
            ing = p.load_ingest()
            if ing is None:
                raise ValueError("no manifest; call ct_ingest first")
            sheet, lines = look(ing, media, range or None, p.renders / "look", n=n)
            txt = f"sheet: {sheet}\n" + "\n".join(lines[:max_lines]) + (f"\n... {len(lines) - max_lines} more lines" if len(lines) > max_lines else "")
            return [txt, Image(path=str(sheet))]

        return await anyio.to_thread.run_sync(run)

    @srv.tool(name="ct_find", description="Search a film's dialogue. exact=true re-aligns the best hit word by word and returns a paste-ready vis cell (<media>@t|quote:d).")
    async def ct_find(project: str, media: str, query: str, exact: bool = False) -> str:
        def run() -> str:
            from .look import find, quote_cut

            p = _proj(project)
            ing = p.load_ingest()
            if ing is None:
                raise ValueError("no manifest; call ct_ingest first")
            return "\n".join(quote_cut(ing, media, query) if exact else (find(ing, media, query) or ["no match"]))

        return await anyio.to_thread.run_sync(run)

    @srv.tool(name="ct_catalog", description="Codes for one category: cam|cut|mg|sfx|rig|aspect|music. Columns code,status,what.")
    def ct_catalog(category: str = "") -> str:
        from . import catalog

        extra = None
        if category == "music":
            from .assets import music_ids

            return "\n".join(music_ids())
        if category == "rig":
            from .rigs import rig_names

            extra = {"rig": [{"code": r, "st": "ok", "what": ""} for r in rig_names()]}
        return catalog.render_catalog(category or None, extra)

    @srv.tool(name="ct_lint", description="Parse, compile and check an edit file (default edit.cine). One line per issue: CODE row.field \"value\" message -> hints. Fix all E* before rendering.")
    async def ct_lint(project: str, file: str = "edit.cine") -> str:
        def run() -> str:
            from .lint import lint_text

            p = _proj(project)
            _, _, issues = lint_text((p.root / file).read_text(), p.load_ingest())
            return _issues_text(issues)

        return await anyio.to_thread.run_sync(run)

    @srv.tool(name="ct_render", description="mode=preview (640x360 + contact sheets, seconds when cached) | final (full res, verified -14 LUFS/-1 dBTP) | otio (timeline for Resolve/Premiere). Only changed segments re-render.")
    async def ct_render(project: str, file: str = "edit.cine", mode: str = "preview", sheets: bool = True) -> list:
        def run():
            import json

            from .build import build, verify

            p = _proj(project)
            text = (p.root / file).read_text()
            if mode == "otio":
                from .otio_export import export

                return [f"otio: {export(p, text, p.renders / (Path(file).stem + '.otio'))}"]
            if mode not in ("preview", "final"):
                raise ValueError("mode must be preview|final|otio")
            res = build(p, text, mode, out_name=p.output(file, mode).name, log=_log)
            if not res.ok:
                return [_issues_text(res.issues)]
            out = [_issues_text([i for i in res.issues if i.level != "I" or i.code in ("I201", "I305")]), f"out: {res.output}", "stats: " + json.dumps(res.stats)]
            if mode == "final":
                v = verify(res.output, res.stats["frames"])
                out.append("verify: " + json.dumps({k: round(x, 3) if isinstance(x, float) else x for k, x in v.items()}))
            out += [f"sheet: {s}" for s in res.sheets]
            content: list = ["\n".join(out)]
            if sheets:
                content += [Image(path=str(s)) for s in res.sheets]
            return content

        return await anyio.to_thread.run_sync(run)

    @srv.tool(name="ct_critique", description="Mandatory after every preview render, before reporting done. C1 weave (VO<=80%, a line beat in every 30s), C2 3D camera (12-keyframe sheet + parallax/DoF metrics; LOOK at the sheet), C3 slam (line end -> hit < 80ms), C4 stems (score under lines < -45dB, clip caps). Returns the report and the keyframe sheet.")
    async def ct_critique(project: str, file: str = "edit.cine", video: str = "") -> list:
        def run():
            from .critique import critique

            p = _proj(project)
            checks, report = critique(p, p.root / file, (p.root / video).resolve() if video else None)
            text = "\n".join(c.render() for c in checks) + f"\nverdict: {'PASS' if all(c.ok for c in checks) else 'FAIL'}\nreport: {report}"
            sheet = report.parent / "keyframes_3d.png"
            return [text] + ([Image(path=str(sheet))] if sheet.exists() else [])

        return await anyio.to_thread.run_sync(run)

    @srv.tool(name="ct_qa", description="The publish gate. Run it last; never call a video done or upload it while the verdict is FAIL. G0 lint, T1 tech master (frames, -14 LUFS, <= -1 dBTP), the mode's critique (essay C1-C4; Shorts S1 hook frame, S2 cadence, S3 length + loop), P1-P4 upload package (renders/yt/<stem>.md: title, description + chapters, tags, thumbnail); G1 gold bands when the edit has `gold: <profile>`; V1 flash frames; C5 burned subtitles over faces. render=true renders the final master first. After PASS, only `ct stage` puts the video in an upload folder. Compact output.")
    async def ct_qa(project: str, file: str = "edit.cine", video: str = "", package: str = "", render: bool = False) -> str:
        def run() -> str:
            from .qa import compact, run_qa

            p = _proj(project)
            checks, report = run_qa(p, p.root / file, (p.root / video).resolve() if video else None,
                                    (p.root / package).resolve() if package else None, render=render, log=_log)
            return compact(checks) + f"\nreport: {report}"

        return await anyio.to_thread.run_sync(run)

    @srv.tool(name="ct_patch", description="Replace one shot row (1-based, as lint reports rN) with new_row; written only if the edit still has no errors. Returns the lint result.")
    async def ct_patch(project: str, row: int, new_row: str, file: str = "edit.cine") -> str:
        def run() -> str:
            from . import dsl
            from .issues import has_errors
            from .lint import lint_text

            p = _proj(project)
            f = p.root / file
            new = dsl.replace_row(f.read_text(), row, new_row)
            _, _, issues = lint_text(new, p.load_ingest())
            if has_errors(issues):
                return "not written\n" + _issues_text(issues, info=False)
            f.write_text(new)
            return "written\n" + _issues_text(issues)

        return await anyio.to_thread.run_sync(run)

    @srv.tool(name="ct_voice", description="Script (#s01 [cue] text lines) -> narration WAV + exact sentence timings in <project>/media/vo. Synthetic (Kokoro); a recorded human take ingests the same way.")
    async def ct_voice(project: str, script: str, voice: str = "am_michael", speed: float = 1.0) -> str:
        def run() -> str:
            import json

            from .voice import synthesize

            p = _proj(project)
            wav = synthesize((p.root / script).resolve(), p.root / "media" / "vo", voice=voice, speed=speed, log=_log)
            meta = json.loads(wav.with_name(wav.name + ".align.json").read_text())
            return f"wav: {wav}\nduration: {meta['duration']}s wpm: {meta['wpm']}\nnext: ct_ingest"

        return await anyio.to_thread.run_sync(run)

    @srv.tool(name="ct_fetch", description="Public-domain/CC0 media with a rights sidecar. source=ia-search (query) | ia (identifier) | commons (query) | nasa (query). Downloads into <project>/media.")
    async def ct_fetch(project: str, source: str, query: str, n: int = 3) -> str:
        def run() -> str:
            from . import fetch

            p = _proj(project)
            if source == "ia-search":
                return "\n".join(f"{d.get('identifier')} | {d.get('title')} | {d.get('year', '')} | {d.get('licenseurl', 'no license url')}" for d in fetch.ia_search(query))
            if source == "ia":
                return str(fetch.ia_fetch(query, p.root / "media" / "film", log=_log))
            if source == "commons":
                return "\n".join(map(str, fetch.commons_fetch(query, p.root / "media" / "img", n=n, log=_log)))
            if source == "nasa":
                return "\n".join(map(str, fetch.nasa_fetch(query, p.root / "media" / "broll", n=n, log=_log)))
            raise ValueError("source must be ia-search|ia|commons|nasa")

        return await anyio.to_thread.run_sync(run)

    @srv.tool(name="ct_learn_style", description="Measure reference videos (local files) -> <name>.rig.toon: pacing (ASL, hook, holds), music level, grade. Use as `rig: <name>`.")
    async def ct_learn_style(videos: list[str], name: str, base: str = "essay_noir") -> str:
        def run() -> str:
            from .learn_style import learn

            out = learn([Path(v).expanduser().resolve() for v in videos], name, base=base, log=_log)
            return f"rig: {out}\n{out.read_text()}"

        return await anyio.to_thread.run_sync(run)

    return srv


def main() -> None:
    build_server().run(transport="stdio")


if __name__ == "__main__":
    main()
