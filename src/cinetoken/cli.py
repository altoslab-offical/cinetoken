"""`ct` command line. Output is terse on purpose: agents read every byte of it.

Exit codes: 0 ok, 1 lint errors, 2 usage or runtime failure.
First run: ct setup; new project: ct init <dir>.
Typical loop: fetch/voice -> ingest -> look/find -> write edit.cine -> lint -> preview -> patch -> render.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import catalog, dsl
from .issues import has_errors
from .project import Project


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _print_issues(issues, show_info: bool = True) -> None:
    for i in issues:
        if i.level != "I" or show_info:
            print(i.render())


def cmd_ingest(a) -> int:
    from .ingest import ingest
    from .manifest import to_toon

    proj = Project(Path(a.project).resolve())
    media_dir = Path(a.media_dir).resolve()
    if not media_dir.is_dir():
        _err(f"not a directory: {media_dir}")
        return 2
    ing = ingest(media_dir, proj.load_ingest(), model=a.model, language=a.lang, film_model=a.film_model,
                 film_cache=proj.dot / "film", log=_err)
    proj.save_ingest(ing)
    proj.manifest_path.write_text(to_toon(ing))
    kinds = {}
    for m in ing.media:
        kinds[m.kind] = kinds.get(m.kind, 0) + 1
    print(f"manifest: {proj.manifest_path} " + " ".join(f"{k}={v}" for k, v in sorted(kinds.items())) + f" sentences={len(ing.sentences)}")
    return 0


def cmd_lint(a) -> int:
    from .lint import lint_text

    f = Path(a.file).resolve()
    _, _, issues = lint_text(f.read_text(), Project(f.parent).load_ingest())
    _print_issues(issues)
    return 1 if has_errors(issues) else 0


def cmd_fmt(a) -> int:
    f = Path(a.file)
    try:
        out = dsl.fmt(f.read_text())
    except ValueError as e:
        _err(str(e))
        return 1
    if a.write:
        f.write_text(out)
    else:
        sys.stdout.write(out)
    return 0


def cmd_catalog(a) -> int:
    extra = {}
    if a.category in ("music", "sfx_files"):
        from .assets import registry

        r = registry()
        extra = {"music": [{"id": k, "file": v} for k, v in r["music"].items()],
                 "sfx_files": [{"cat": c, "variants": str(len(v)), "packs": ",".join(sorted({x.get("pack", "core") for x in v}))} for c, v in r["sfx"].items()]}
        extra = {a.category: extra[a.category]}
    try:
        print(catalog.render_catalog(a.category, extra or None))
    except KeyError:
        _err(f"unknown category; use one of: {', '.join(catalog.CATEGORIES)}, music, sfx_files")
        return 2
    if a.category in (None, "rig"):
        from .rigs import RIGS, rig_names

        custom = [n for n in rig_names() if n not in RIGS]
        if custom:
            print("learned rigs: " + ", ".join(custom))
    return 0


def cmd_review(a) -> int:
    from .review import parse_time, review

    v = Path(a.video).resolve()
    if not v.exists():
        _err(f"no such video: {v}")
        return 2
    out = Path(a.out).resolve() if a.out else v.parent / "review"
    text, _ = review(v, out, parse_time(a.start) or 0.0, parse_time(a.end))
    print(text)
    return 0


def cmd_panels(a) -> int:
    from .stills import panels

    src = Path(a.src).resolve()
    out = Path(a.out).resolve() if a.out else Path(a.project).resolve() / "media" / "img"
    res = panels(src, out, a.prefix)
    for p, w, h in res:
        print(f"{p.name}  {w}x{h}  {'scroll_down' if h > w * 1.25 else 'push_slow'}")
    print(f"{len(res)} panels -> {out} (run ct ingest to use them as vis ids)")
    return 0


def cmd_cutout(a) -> int:
    import tempfile

    from .stills import cutout

    out = Path(a.out).resolve() if a.out else Path(a.project).resolve() / "media" / "img"
    w, h = (int(x) for x in a.size.lower().split("x"))
    with tempfile.TemporaryDirectory(prefix="ctcut_") as td:
        for src in a.images:
            png, cardp, how = cutout(Path(src).resolve(), out, (w, h), Path(td))
            print(f"{Path(src).name}: cut-out {png.name}, card {cardp.name} ({how})")
    return 0


def cmd_hype(a) -> int:
    from .hype import clock, hype

    proj = Project(Path(a.project).resolve())
    ing = proj.load_ingest()
    m = ing.media_by_id().get(a.media) if ing else None
    path = Path(m.path) if m else Path(a.media).resolve()
    if not path.exists():
        _err(f"no media '{a.media}' (an ingested id, or a file path)")
        return 2
    sents = [s for s in ing.sentences if s.src == m.id] if (ing and m) else []
    for k, h in enumerate(hype(path, sents, a.top, a.len), 1):
        txt = (h["text"][:140] + "...") if len(h["text"]) > 140 else h["text"]
        print(f"{k:2d}. {clock(h['start'])}-{clock(h['end'])} peak {clock(h['peak'])} score {h['score']:.2f}  {txt}")
    return 0


def cmd_bench(a) -> int:
    from .bench import load_profile, measure, report, save_profile

    vids = [Path(v).resolve() for v in a.videos]
    ms = []
    for v in vids:
        m = measure(v, a.seconds)
        ms.append(m)
        if not a.save:
            prof = load_profile(a.vs) if a.vs else None
            if a.vs and prof is None:
                _err(f"no bench profile '{a.vs}'")
                return 2
            print(f"== {v.name} ({m['duration']:.0f}s)")
            print(report(m, prof))
    if a.save:
        p = save_profile(a.save, ms, [v.name for v in vids])
        print(f"profile: {p} ({len(ms)} references)")
        print(report({k: sum(m[k] for m in ms if k in m) / max(1, sum(k in m for m in ms)) for k in ms[0]}))
    return 0


def cmd_look(a) -> int:
    from .look import look

    proj = Project(Path(a.project).resolve())
    ing = proj.load_ingest()
    if ing is None:
        _err("no manifest; run ct ingest first")
        return 2
    sheet, lines = look(ing, a.media, a.range, proj.renders / "look", n=a.n)
    print(f"sheet: {sheet}")
    for ln in lines[: a.max_lines]:
        print(ln)
    if len(lines) > a.max_lines:
        print(f"... {len(lines) - a.max_lines} more lines (narrow the range)")
    return 0


def cmd_find(a) -> int:
    from .look import find

    ing = Project(Path(a.project).resolve()).load_ingest()
    if ing is None:
        _err("no manifest; run ct ingest first")
        return 2
    hits = find(ing, a.media, a.query)
    print("\n".join(hits) if hits else "no match")
    return 0


def cmd_quote(a) -> int:
    from .look import quote_cut

    ing = Project(Path(a.project).resolve()).load_ingest()
    if ing is None:
        _err("no manifest; run ct ingest first")
        return 2
    print("\n".join(quote_cut(ing, a.media, a.query, a.model)))
    return 0


def cmd_voice(a) -> int:
    from .voice import synthesize

    synthesize(Path(a.script).resolve(), Path(a.to).resolve(), voice=a.voice, speed=a.speed, log=_err)
    return 0


def cmd_fetch(a) -> int:
    from . import fetch

    to = Path(a.to).resolve()
    if a.source == "ia-search":
        for d in fetch.ia_search(a.query, a.collection):
            print(f"{d['identifier']} | {d.get('title')} | {d.get('year', '')} | dl={d.get('downloads')} | {d.get('licenseurl', 'no license url')}")
        return 0
    if a.source == "ia":
        print(fetch.ia_fetch(a.query, to, a.pick, log=_err))
    elif a.source == "commons":
        print("\n".join(map(str, fetch.commons_fetch(a.query, to, a.n, a.media_type or "image", log=_err))))
    elif a.source == "nasa":
        print("\n".join(map(str, fetch.nasa_fetch(a.query, to, a.n, a.media_type or "video", log=_err))))
    _err("note: 'public domain' is the uploader's claim; restorations and Content ID claims can still apply. Keep the .rights.toon source URL.")
    return 0


def _build(
    file: Path,
    mode: str,
    encoder: str | None,
    verify: bool,
    otio: bool = False,
    stage_dir: str | None = None,
    move: bool = False,
) -> int:
    from .build import build
    from .build import verify as verify_fn

    proj = Project(file.parent)
    res = build(proj, file.read_text(), mode, encoder=encoder, out_name=proj.output(file, mode).name, log=_err)
    _print_issues([i for i in res.issues if i.level != "I" or i.code in ("I201", "I305")] if res.ok else res.issues)
    if not res.ok:
        return 1
    print(f"out: {res.output}")
    for s in res.sheets:
        print(f"sheet: {s}")
    print("stats: " + json.dumps(res.stats, ensure_ascii=False))
    if otio:
        from .otio_export import export

        print(f"otio: {export(proj, file.read_text(), proj.renders / (file.stem + '.otio'))}")
    if verify:
        v = verify_fn(res.output, res.stats["frames"])
        print("verify: " + json.dumps({k: round(x, 3) if isinstance(x, float) else x for k, x in v.items()}))
        if not (v["frames_ok"] and abs(v["I"] + 14) <= 0.5 and v["TP"] <= -1.0):
            return 2
    if stage_dir:
        from .stage import stage_file

        dst = Path(stage_dir).resolve() / res.output.name
        from .stage import QAGateError

        try:
            mode_used = stage_file(res.output, dst, move=move)
        except QAGateError as e:
            print(f"not staged: {e}")
            return 1
        print(f"staged ({mode_used}): {dst}")
    return 0


def cmd_preview(a) -> int:
    return _build(Path(a.file).resolve(), "preview", a.encoder, a.verify)


def cmd_render(a) -> int:
    return _build(Path(a.file).resolve(), "final", a.encoder, a.verify, a.otio, a.stage, a.move)


def cmd_stage(a) -> int:
    """Stage rendered files to an upload folder via APFS CoW (cp -c) or mv; video only with a fresh QA PASS."""
    from .stage import QAGateError, stage_file

    to_dir = Path(a.to).resolve()
    refused = 0
    for raw in a.files:
        src = Path(raw).resolve()
        dst = to_dir / src.name
        try:
            mode_used = stage_file(src, dst, move=a.move)
        except QAGateError as e:
            print(f"refused: {e}")
            refused += 1
            continue
        print(f"staged ({mode_used}): {dst}")
    return 1 if refused else 0


def cmd_critique(a) -> int:
    from .critique import critique, style_score, verdict

    f = Path(a.file).resolve()
    checks, report = critique(Project(f.parent), f, Path(a.video).resolve() if a.video else None)
    for c in checks:
        print(c.render())
    print(f"verdict: {verdict(checks)}  style {style_score(checks)}")
    print(f"report: {report}")
    return 0 if verdict(checks) == "PASS" else 1


def _ranges(spec: str | None) -> list[tuple[float, float]]:
    """"0:00-2:17,1:33:48-end" -> [(0, 137), (5628, inf)]."""
    from .dsl import parse_time

    out = []
    for part in (spec or "").split(","):
        if not part.strip():
            continue
        a, sep, b = part.strip().partition("-")
        lo = parse_time(a)
        hi = float("inf") if b.strip() == "end" else parse_time(b)
        if not sep or lo is None or hi is None or hi <= lo:
            raise ValueError(f"bad range {part!r}: use start-end, e.g. 0:00-2:17 or 1:33:48-end")
        out.append((lo, hi))
    return out


def cmd_draft(a) -> int:
    from .draft import draft
    from .lint import lint_text

    root = Path(a.project).resolve()
    proj = Project(root)
    ing = proj.load_ingest()
    if ing is None:
        _err("no manifest; run ct ingest first")
        return 2
    out = root / a.out
    if out.exists() and not a.force:
        _err(f"{out.name} exists; pass --force to overwrite or --out another name")
        return 2
    try:
        avoid = _ranges(a.avoid)
    except ValueError as e:
        _err(str(e))
        return 2
    d = draft(ing, a.film, a.vo, title=a.title, kicker=a.kicker, rig=a.rig, aspect=a.aspect, fps=a.fps, depth=a.depth, shot=a.shot,
              avoid=avoid, end_screen=a.end_screen, only=tuple(a.range.split("-", 1)) if a.range else None)
    out.write_text(d.text)
    _, tl, issues = lint_text(d.text, ing)
    print(f"draft: {out} ({d.rows} rows, {d.auto_lines} automatic line beats, voice-over {d.vo_share:.0%}" + (f", {tl.duration / 60:.1f} min" if tl else "") + ")")
    for n in d.notes:
        print(f"  note: {n}")
    _print_issues(issues, show_info=False)
    return 1 if has_errors(issues) else 0


def cmd_qa(a) -> int:
    from .critique import verdict
    from .qa import compact, run_qa

    f = Path(a.file).resolve()
    checks, report = run_qa(Project(f.parent), f, Path(a.video).resolve() if a.video else None,
                            Path(a.package).resolve() if a.package else None, render=a.render, log=_err)
    print(compact(checks))
    print(f"report: {report}")
    return 0 if verdict(checks) == "PASS" else 1


def cmd_gold(a) -> int:
    from .gold import load_profile, make_profile, save_profile
    from .lint import lint_text

    f = Path(a.file).resolve()
    proj = Project(f.parent)
    edit, tl, issues = lint_text(f.read_text(), proj.load_ingest())
    if tl is None or edit is None:
        _print_issues(issues)
        return 1
    if a.check:
        from .gold import check

        prof = load_profile(a.check, proj.root)
        if prof is None:
            print(f"no profile '{a.check}'")
            return 1
        c = check(edit, tl, prof)
        print(("PASS " if c.ok else "FAIL ") + "\n  ".join(c.lines))
        return 0 if c.ok else 1
    if not a.name:
        print("give --name <profile> to write a gold profile, or --check <profile>")
        return 2
    prof = make_profile(a.name, f, edit, tl)
    print(json.dumps(prof["gold"]))
    print(f"profile: {save_profile(prof)}")
    return 0


def cmd_chapters(a) -> int:
    from .lint import lint_text
    from .publish import chapters

    f = Path(a.file).resolve()
    edit, tl, issues = lint_text(f.read_text(), Project(f.parent).load_ingest())
    if tl is None:
        _print_issues(issues)
        return 1
    print("\n".join(chapters(edit, tl, a.opening or "")))
    return 0


def cmd_script_check(a) -> int:
    from .scriptcheck import check

    f = Path(a.script).resolve()
    film_lines = None
    ing = Project(Path.cwd()).load_ingest()
    if ing is not None:
        films = [m for m in ing.media if m.kind == "film"]
        if films:
            film_lines = [t for m in films for _, _, t in m.lines]
    found, st = check(f.read_text(), a.min, film_lines)
    print(f"script: {st['sentences']} sentences, {st['words']} words, ~{st['narration_s'] // 60}:{st['narration_s'] % 60:02d} narration -> "
          f"cut ~{st['predicted_s'] // 60}:{st['predicted_s'] % 60:02d}; {st['chapters']} chapters, {st['line_cues']} line cues"
          + ("" if film_lines is not None else " (no ingested film: line cues not checked)"))
    for x in found:
        print(x.render())
    errs = sum(x.level == "E" for x in found)
    print(f"verdict: {'FAIL' if errs else 'PASS'} ({errs} errors, {len(found) - errs} warnings)")
    return 1 if errs else 0


def cmd_captions(a) -> int:
    from .captions import srt
    from .lint import lint_text

    f = Path(a.file).resolve()
    proj = Project(f.parent)
    edit, tl, issues = lint_text(f.read_text(), proj.load_ingest())
    if tl is None:
        _print_issues(issues)
        return 1
    out = Path(a.out).resolve() if a.out else proj.renders / "yt" / f"{f.stem}.en.srt"
    out.parent.mkdir(parents=True, exist_ok=True)
    text = srt(edit, tl, proj.load_ingest())
    out.write_text(text)
    print(f"captions: {out} ({text.count(' --> ')} cues; upload in Studio > Subtitles > Upload file > With timing)")
    return 0


def cmd_thumb(a) -> int:
    import shutil

    from .dsl import fmt_time, parse_time
    from .thumb import make_thumb

    root = Path.cwd()
    src, crop, film_id = a.src, None, None
    if not Path(src).exists():
        ing = Project(root).load_ingest()
        m = ing.media_by_id().get(src) if ing else None
        if m is None:
            _err(f"{src}: neither a video file nor a media id in manifest.toon")
            return 2
        src, film_id = m.path, m.id
        if m.crop:
            crop = tuple(int(v) for v in str(m.crop).split(":"))
    out = Path(a.out).resolve()
    if a.pick:
        from .lint import lint_text
        from .thumbpick import pick, times_from_edit

        if film_id is None:
            _err("--pick needs a film media id (the frames come from the cut's own pictures of that film)")
            return 2
        ef = Path(a.pick).resolve()
        proj = Project(ef.parent)
        edit, tl, issues = lint_text(ef.read_text(), proj.load_ingest())
        if tl is None:
            _print_issues(issues)
            return 1
        times = times_from_edit(edit, tl, film_id)
        chosen, faced = pick(src, times, proj.cache / "thumbpick" / ef.stem, crop, n=a.n)
        if not chosen:
            _err("no usable frame in the cut")
            return 1
        for k, c in enumerate(chosen, 1):
            dst = out.with_name(f"{out.stem}_{k}{out.suffix}")
            try:
                make_thumb(src, c.t, a.text or "", dst, crop, c.face, c.others)
            except ValueError as e:
                _err(str(e))
                return 2
            if k == 1:
                shutil.copyfile(dst, out)
            print(f"thumb {k}: {dst.name} at {fmt_time(c.t)} score {c.score:.2f} ({c.why})")
        print(f"thumb: {out.name} = candidate 1; look at all {len(chosen)} before listing one (Test & Compare takes up to 3)")
        if not faced:
            print("thumb: face detection unavailable (macOS Vision, or run ct setup for the OpenCV model): check faces by eye")
        return 0
    if not a.at:
        _err("give --at <time>, or --pick <edit.cine> to choose from the cut")
        return 2
    t = parse_time(a.at)
    if t is None:
        _err(f"bad --at {a.at!r}: use 1:23:45 or seconds")
        return 2
    try:
        out = make_thumb(src, t, a.text or "", out, crop)
    except ValueError as e:
        _err(str(e))
        return 2
    print(f"thumb: {out} ({out.stat().st_size // 1024} KB, 1280x720)")
    return 0


def cmd_relay(a) -> int:
    from . import relay

    try:
        v, th = relay.check_files(a.video, a.thumb)
    except ValueError as e:
        _err(str(e))
        return 2
    files = relay.plan(v, th)
    print(f"relay: http://127.0.0.1:{a.port}/  ({', '.join(f['key'] + ' ' + str(f['size']) for f in files)} bytes)")
    print("Run these in the YouTube Studio tab, in order (docs/ANTIGRAVITY.md step 11):")
    for k, js in relay.snippets(a.port, files).items():
        print(f"--- {k}\n{js}")
    if a.snippets_only:
        return 0
    n = relay.serve(files, a.port, a.timeout)
    print(f"relay: {n}/{len(files)} files fetched; server stopped")
    return 0 if n == len(files) else 1


def cmd_export(a) -> int:
    from .otio_export import export

    f = Path(a.file).resolve()
    proj = Project(f.parent)
    out = Path(a.out).resolve() if a.out else proj.renders / (f.stem + ".otio")
    print(f"otio: {export(proj, f.read_text(), out)}")
    return 0


def cmd_patch(a) -> int:
    f = Path(a.file).resolve()
    text = f.read_text()
    try:
        new = dsl.replace_row(text, a.row, a.new_row)
    except ValueError as e:
        _err(f"E004 {e}")
        return 1
    from .lint import lint_text

    _, _, issues = lint_text(new, Project(f.parent).load_ingest())
    if has_errors(issues):
        _print_issues(issues, show_info=False)
        _err("patch not applied")
        return 1
    f.write_text(new)
    return _build(f, "final" if a.final else "preview", a.encoder, False)


def cmd_setup(a) -> int:
    from .setup import doctor, setup

    rows = doctor() if a.check else setup(skip_models=a.no_models, log=_err)
    bad = 0
    for name, ok, note in rows:
        skipped = not ok and a.no_models and name.startswith("model ")  # asked not to fetch: report, don't fail
        print(f"{'ok ' if ok else 'skipped' if skipped else 'MISSING'} {name}: {note}")
        bad += not ok and not skipped
    return 0 if not bad else 2


def cmd_init(a) -> int:
    from .setup import init_project

    for p in init_project(Path(a.dir).resolve(), a.title, log=_err):
        print(p)
    return 0


def cmd_init_assets(a) -> int:
    from .assets import init_assets

    made = init_assets(force=a.force, log=_err)
    print(f"assets: {len(made)} files written")
    return 0


def cmd_import_pack(a) -> int:
    from .assets import import_pack

    res = import_pack(Path(a.path).resolve(), a.name, a.cat, log=_err)
    print(json.dumps(res))
    return 0


def cmd_learn_style(a) -> int:
    from .learn_style import learn

    out = learn([Path(p).resolve() for p in a.videos], a.name, base=a.base, log=_err)
    print(f"rig: {out}")
    print(out.read_text())
    return 0


def cmd_mcp(a) -> int:
    from .mcp_server import main as serve

    serve()
    return 0


def main(argv: list[str] | None = None) -> int:
    if os.name == "nt" and not sys.flags.utf8_mode and argv is None:
        # Windows defaults files and pipes to the ANSI code page (cp1252/cp950): scripts with "—" or 中文 would break.
        # Re-run once in Python's UTF-8 mode; stdio is inherited, so `ct mcp` still speaks on the same pipes.
        # -P: do not put the working directory (a project folder holding downloaded media) on sys.path.
        import subprocess

        return subprocess.call([sys.executable, "-P", "-X", "utf8", "-m", "cinetoken", *sys.argv[1:]])
    ap = argparse.ArgumentParser(prog="ct", description="CineToken: token-frugal video editing compiler for AI agents")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="analyse a media folder -> manifest.toon")
    p.add_argument("media_dir")
    p.add_argument("--project", default=".", help="project root (default: cwd)")
    p.add_argument("--model", default="large-v3-turbo", help="faster-whisper model for talk (tiny/small/large-v3-turbo...)")
    p.add_argument("--film-model", default="small.en", help="faster-whisper model for film dialogue")
    p.add_argument("--lang", default=None, help="speech language, e.g. en, zh (Traditional prompt)")
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("voice", help="script (#s01 [cue] text) -> voice-over wav + sentence timings")
    p.add_argument("script")
    p.add_argument("--to", default="media/vo")
    p.add_argument("--voice", default="am_michael", help="Kokoro voice id (af_heart, am_michael, bm_george ...)")
    p.add_argument("--speed", type=float, default=1.0)
    p.set_defaults(fn=cmd_voice)

    p = sub.add_parser("fetch", help="public-domain media with rights sidecars")
    p.add_argument("source", choices=["ia-search", "ia", "commons", "nasa"])
    p.add_argument("query", help="search words, or an Internet Archive identifier for `ia`")
    p.add_argument("--to", default="media/film")
    p.add_argument("--pick", default=None, help="ia: substring of the file name to download")
    p.add_argument("--collection", default="feature_films")
    p.add_argument("-n", type=int, default=5)
    p.add_argument("--media-type", default=None, help="image|video")
    p.set_defaults(fn=cmd_fetch)

    p = sub.add_parser("look", help="contact sheet + dialogue of a media time range")
    p.add_argument("media")
    p.add_argument("range", nargs="?", help="e.g. 1:20:00-1:25:00")
    p.add_argument("--project", default=".")
    p.add_argument("-n", type=int, default=24)
    p.add_argument("--max-lines", type=int, default=40)
    p.set_defaults(fn=cmd_look)

    p = sub.add_parser("panels", help="cut a webtoon / manhwa strip (or a folder of them) into panel images at the gutters")
    p.add_argument("src")
    p.add_argument("--project", default=".")
    p.add_argument("--out")
    p.add_argument("--prefix", default="panel")
    p.set_defaults(fn=cmd_panels)

    p = sub.add_parser("cutout", help="product cut-out + clean gradient card (official store images)")
    p.add_argument("images", nargs="+")
    p.add_argument("--project", default=".")
    p.add_argument("--out")
    p.add_argument("--size", default="1080x1920", help="card size WxH")
    p.set_defaults(fn=cmd_cutout)

    p = sub.add_parser("hype", help="the top moments of a long recording (loudness, sound events, reactions in the transcript)")
    p.add_argument("media", help="ingested media id or a file path")
    p.add_argument("--project", default=".")
    p.add_argument("--top", type=int, default=12)
    p.add_argument("--len", type=float, default=20.0, help="window seconds")
    p.set_defaults(fn=cmd_hype)

    p = sub.add_parser("bench", help="measure a finished video's edit grammar (pace, text, faces, sound); --save a reference profile; --vs compare")
    p.add_argument("videos", nargs="+")
    p.add_argument("--save", help="save the videos as reference profile NAME")
    p.add_argument("--vs", help="compare with reference profile NAME")
    p.add_argument("--seconds", type=float, help="only the first N seconds")
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("review", help="look at any finished video as text + one <1 MB contact sheet (agents never read .mp4 files)")
    p.add_argument("video")
    p.add_argument("--start", help="seconds or m:ss")
    p.add_argument("--end", help="seconds or m:ss")
    p.add_argument("--out", help="folder for the sheet (default: <video folder>/review)")
    p.set_defaults(fn=cmd_review)

    p = sub.add_parser("find", help="search a film's dialogue")
    p.add_argument("media")
    p.add_argument("query")
    p.add_argument("--project", default=".")
    p.set_defaults(fn=cmd_find)

    p = sub.add_parser("quote", help="word-exact in/out for a film line -> paste-ready vis cell")
    p.add_argument("media")
    p.add_argument("query")
    p.add_argument("--model", default="small.en")
    p.add_argument("--project", default=".")
    p.set_defaults(fn=cmd_quote)

    p = sub.add_parser("lint", help="check a .cine edit; one line per issue")
    p.add_argument("file")
    p.set_defaults(fn=cmd_lint)

    p = sub.add_parser("fmt", help="canonical form (aliases resolved)")
    p.add_argument("file")
    p.add_argument("-w", "--write", action="store_true")
    p.set_defaults(fn=cmd_fmt)

    p = sub.add_parser("catalog", help="list codes (cam|cut|mg|sfx|rig|music|sfx_files)")
    p.add_argument("category", nargs="?")
    p.set_defaults(fn=cmd_catalog)

    for name, fn, hlp in (("preview", cmd_preview, "360p proxy + contact sheets"), ("render", cmd_render, "full-resolution master")):
        p = sub.add_parser(name, help=hlp)
        p.add_argument("file")
        p.add_argument("--encoder", choices=["vt", "x264"], default=None)
        p.add_argument("--verify", action="store_true", help="check frames, -14 LUFS, <= -1 dBTP")
        if name == "render":
            p.add_argument("--otio", action="store_true", help="also write an OpenTimelineIO timeline")
            p.add_argument("--stage", metavar="DIR", default=None, help="stage output via APFS cp -c (or --move)")
            p.add_argument("--move", action="store_true", help="move instead of APFS CoW clone when --stage is set")
        p.set_defaults(fn=fn)

    p = sub.add_parser("stage", help="move or APFS CoW-clone renders to *_READY_TO_UPLOAD/ (video only with a fresh ct qa PASS; writes <file>.qa.json)")
    p.add_argument("files", nargs="+")
    p.add_argument("--to", required=True, help="destination folder (e.g. ../FRAMEVAULT_READY_TO_UPLOAD/...)")
    p.add_argument("--move", action="store_true", help="move instead of APFS cp -c clone")
    p.set_defaults(fn=cmd_stage)

    p = sub.add_parser("critique", help="mandatory before calling a cut done: weave, 3D keyframes, line->slam sync, score bleed")
    p.add_argument("file")
    p.add_argument("--video", help="rendered file to inspect (default renders/final.mp4 or renders/<stem>.final.mp4, else the preview)")
    p.set_defaults(fn=cmd_critique)
    p = sub.add_parser("draft", help="script cues -> a complete edit.cine (full-length explainers); then lint/preview/qa and patch")
    p.add_argument("project", nargs="?", default=".")
    p.add_argument("--film", help="film media id (default: the only film)")
    p.add_argument("--vo", help="narration media id (default: the only one)")
    p.add_argument("--out", default="edit.cine")
    p.add_argument("--force", action="store_true")
    p.add_argument("--title", default="")
    p.add_argument("--kicker", default="", help="small line over the hook title, e.g. the film and year")
    p.add_argument("--rig", default="cinemastix_3a_noir")
    p.add_argument("--aspect", default="16:9", choices=["16:9", "9:16"])
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--depth", default="light", choices=["none", "light", "full"], help="3D budget: none | light (line beats) | full")
    p.add_argument("--shot", type=float, default=None, help="target seconds per picture (default 3.2; 2.2 for 9:16)")
    p.add_argument("--avoid", help="film ranges never picked automatically (burned-in credits, logos): 0:00-2:17,1:33:48-end")
    p.add_argument("--range", help="a Short from a section of the same narration: s38-s47 (use with --aspect 9:16 --fps 30)")
    p.add_argument("--end-screen", type=float, default=12.0, help="seconds held at the end for YouTube end-screen elements (5-20; 0 = none)")
    p.set_defaults(fn=cmd_draft)
    p = sub.add_parser("qa", help="the publish gate: lint + tech master + critique for the mode + upload package; compact PASS/FAIL")
    p.add_argument("file")
    p.add_argument("--video", help="rendered file (default renders/final.mp4 or renders/<stem>.final.mp4)")
    p.add_argument("--package", help="upload package .md (default renders/yt/<stem>.md, else renders/yt/metadata.md)")
    p.add_argument("--render", action="store_true", help="render the final master first")
    p.set_defaults(fn=cmd_qa)
    p = sub.add_parser("gold", help="measure an owner-approved cut into a gold profile (bands for ct qa G1), or --check a cut against one")
    p.add_argument("file")
    p.add_argument("--name", help="profile name to write, e.g. shade_on")
    p.add_argument("--check", metavar="PROFILE", help="check this cut against a profile instead of writing one")
    p.set_defaults(fn=cmd_gold)
    p = sub.add_parser("chapters", help="YouTube chapter lines (0:00 Label) from the chapter cards, for the package description")
    p.add_argument("file")
    p.add_argument("--opening", help="label of the 0:00 chapter (default: the hook title)")
    p.set_defaults(fn=cmd_chapters)
    p = sub.add_parser("script-check", help="before ct voice: predicted length, line cues per chapter, cold open, AI-tell words")
    p.add_argument("script")
    p.add_argument("--min", type=float, default=10.0, help="minimum minutes for the final cut (L1)")
    p.set_defaults(fn=cmd_script_check)
    p = sub.add_parser("captions", help="English .srt from the timeline (narration words + unburned film lines) for YouTube")
    p.add_argument("file")
    p.add_argument("--out", help="default renders/yt/<stem>.en.srt")
    p.set_defaults(fn=cmd_captions)
    p = sub.add_parser("thumb", help="1280x720 thumbnail: one frame + <= 3 words (gate P4)")
    p.add_argument("src", help="film media id (black bars cropped) or a video file, e.g. renders/x.final.mp4")
    p.add_argument("--at", help="time of the frame, e.g. 1:27:53")
    p.add_argument("--pick", metavar="EDIT", help="score the cut's own frames (faces via macOS Vision) -> <out>_1.._n + <out> = best")
    p.add_argument("-n", type=int, default=3, help="candidates with --pick (YouTube Test & Compare takes up to 3)")
    p.add_argument("--text", default="", help="<= 3 words, never the title (craft/packaging.md)")
    p.add_argument("--out", default="renders/yt/thumbnail.jpg")
    p.set_defaults(fn=cmd_thumb)
    p = sub.add_parser("relay", help="serve a render to YouTube Studio in the agent's browser (files > 10 MB); prints the JS steps")
    p.add_argument("video")
    p.add_argument("--thumb", help="thumbnail jpg (< 2 MB)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--timeout", type=float, default=900.0, help="seconds before the server gives up")
    p.add_argument("--snippets-only", action="store_true", help="print the JS steps, do not serve")
    p.set_defaults(fn=cmd_relay)
    p = sub.add_parser("export", help="OpenTimelineIO export (DaVinci Resolve, Premiere via adapters)")
    p.add_argument("file")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("patch", help="replace one shot row and re-render only what changed")
    p.add_argument("file")
    p.add_argument("row", type=int)
    p.add_argument("new_row")
    p.add_argument("--final", action="store_true")
    p.add_argument("--encoder", choices=["vt", "x264"], default=None)
    p.set_defaults(fn=cmd_patch)

    p = sub.add_parser("init-assets", help="build the Core Open Pack (LUTs, SFX, music beds)")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_init_assets)

    p = sub.add_parser("import-pack", help="normalise + anchor a royalty-free SFX pack into Local Pro")
    p.add_argument("path")
    p.add_argument("--name", default=None)
    p.add_argument("--cat", default=None, help="force one category for every file")
    p.set_defaults(fn=cmd_import_pack)

    p = sub.add_parser("learn-style", help="reference videos -> <name>.rig.toon pacing/mix/look rig")
    p.add_argument("videos", nargs="+")
    p.add_argument("--name", required=True)
    p.add_argument("--base", default="essay_noir")
    p.set_defaults(fn=cmd_learn_style)

    p = sub.add_parser("setup", help="download models, build the asset library, check ffmpeg/Chrome (idempotent)")
    p.add_argument("--check", action="store_true", help="only report")
    p.add_argument("--no-models", action="store_true")
    p.set_defaults(fn=cmd_setup)

    p = sub.add_parser("init", help="scaffold a new project folder (media/, script/, edit.cine, AGENTS.md, .mcp.json)")
    p.add_argument("dir")
    p.add_argument("--title", default="Untitled")
    p.set_defaults(fn=cmd_init)

    p = sub.add_parser("mcp", help="serve the MCP tools over stdio (Claude Code, Antigravity, any MCP client)")
    p.set_defaults(fn=cmd_mcp)

    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except Exception as e:  # surface one line, not a traceback, to the agent
        from .ffmpeg import FFmpegError

        if isinstance(e, (FFmpegError, FileNotFoundError, ValueError, KeyError, RuntimeError)):
            _err(f"error: {type(e).__name__}: {e}")
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
