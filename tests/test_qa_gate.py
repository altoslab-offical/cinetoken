"""The publish gate (`ct qa`), Shorts critique and the cache-stability fixes. No browser, no render."""

from __future__ import annotations

from pathlib import Path

import pytest

from cinetoken import critique
from cinetoken.lint import lint_text
from cinetoken.model import Ingest, Media, Sentence
from cinetoken.project import Project
from cinetoken.publish import check_package
from cinetoken.stage3d import prep
from cinetoken.timeline import Layer, Piece


@pytest.fixture
def ing() -> Ingest:
    sents, t = [], 0.3
    for i in range(1, 13):
        sents.append(Sentence(id=f"s{i:02d}", src="vo_x", start=t, end=t + 2.0, text="words " * 6))
        t += 2.3
    return Ingest(media=[
        Media(id="vo_x", kind="talk", path="/nonexistent/vo.wav", fingerprint="a", dur=t + 0.5, has_video=False, has_audio=True),
        Media(id="f_film", kind="film", path="/nonexistent/film.mp4", fingerprint="b", dur=5000.0, has_video=True, has_audio=True,
              width=1440, height=1080, fps=24, scenes=[(0.0, 100.0), (100.0, 5000.0)], rights="public_domain"),
    ], sentences=sents)


def short(*r: str, aspect: str = "9:16") -> str:
    used = set()
    for x in r:
        a = x.split(",", 1)[0]
        if a.startswith("s"):
            lo, _, hi = a.partition("-")
            used |= {f"s{i:02d}" for i in range(int(lo[1:]), int((hi or lo)[1:]) + 1)}
    drop = [f"s{i:02d}" for i in range(1, 13) if f"s{i:02d}" not in used]
    return (f"title: t\nmode: shortform-viral\nrig: cinemastix_3a_noir\naspect: {aspect}\nfps: 30\nguard: strict\n"
            f"drop[{len(drop)}]: {','.join(drop)}\nshots[0]{{at,vis,cam,cut,mg,sfx}}:\n" + "".join(f"  {x}\n" for x in r))


# ------------------------------------------------------------------ Shorts critique

def test_shorts_hook_rejects_black_open_and_flags_missing_text(ing):
    edit, tl, _ = lint_text(short("s01,black,static,hard,_,_", "s02,f_film@200,push_slow,hard,_,_"), ing)
    c = critique.s1_hook(edit, tl, None)
    assert not c.ok and any("frame 0 is 'black'" in x for x in c.lines)
    edit, tl, _ = lint_text(short("s01,f_film@200,push_slow,hard,_,_", "s02,f_film@300,push_slow,hard,_,_"), ing)
    c = critique.s1_hook(edit, tl, None)
    assert c.ok and any("(warn)" in x for x in c.lines)


def test_shorts_cadence_catches_a_long_hold(ing):
    edit, tl, _ = lint_text(short("s01-s03,f_film@200,push_slow,hard,hook_title:\"A|b\",_", "s04,f_film@300,push_slow,hard,_,_"), ing)
    c = critique.s2_cadence(edit, tl)
    assert not c.ok and any(x.startswith("r1: holds") for x in c.lines)
    edit, tl, _ = lint_text(short("s01,f_film@200,push_slow,hard,hook_title:\"A|b\",_", "s02,f_film@300,push_slow,hard,_,_"), ing)
    assert critique.s2_cadence(edit, tl).ok


def test_shorts_length_needs_vertical_and_no_black_ending(ing):
    edit, tl, _ = lint_text(short("s01,f_film@200,push_slow,hard,_,_", "s02,black,static,hard,_,_", aspect="16:9"), ing)
    c = critique.s3_length(edit, tl)
    assert not c.ok and any("aspect 16:9" in x for x in c.lines) and any("ends on black" in x for x in c.lines)


# ------------------------------------------------------------------ publish package

VARIANTS = "- Night of the Living Dead's Ending Isn't Cruel. It's Logical.\n- The Line at 44:03 That Decides How the Night Ends\n"


def _pkg(tmp_path: Path, title="Night of the Living Dead Explained: The Rule That Killed Ben", desc=None, thumb=True,
         keyword="Night of the Living Dead", variants=VARIANTS) -> Path:
    desc = desc if desc is not None else "Hook line.\n\n0:00 The shot\n0:28 Part one\n1:15 Part two\n"
    p = tmp_path / "metadata.md"
    kw = f"## Keyword\n{keyword}\n" if keyword else ""
    p.write_text(f"## Title\n{title}\n{kw}## Title variants\n{variants}\n## Description\n{desc}\n## Tags\na, b, c\n")
    if thumb:
        from PIL import Image

        Image.new("RGB", (1280, 720), (30, 30, 30)).save(tmp_path / "thumbnail.jpg")
    return p


def test_package_passes_when_clean(tmp_path):
    assert all(c.ok for c in check_package(_pkg(tmp_path), 172.0))


def test_package_chapter_rules(tmp_path):
    bad = check_package(_pkg(tmp_path, desc="x\n0:05 A\n0:10 B\n"), 172.0)
    p2 = next(c for c in bad if c.code == "P2")
    assert not p2.ok and "0:00" in " ".join(p2.lines) and "at least 3" in " ".join(p2.lines)


def test_package_flags_ai_words_url_and_missing_thumbnail(tmp_path):
    cs = {c.code: c for c in check_package(_pkg(tmp_path, title="Let's Delve Into the Ending", desc="see https://x.y\n", thumb=False), 172.0)}
    assert not cs["P1"].ok and "delve" in " ".join(cs["P1"].lines)
    assert cs["P2"].ok and any("URL (warn" in x for x in cs["P2"].lines)
    assert not cs["P4"].ok


def test_title_needs_front_loaded_keyword_and_distinct_variants(tmp_path):
    p1 = lambda **k: next(c for c in check_package(_pkg(tmp_path, **k), 172.0) if c.code == "P1")
    assert not p1(keyword="").ok
    late = p1(title="Why Everyone Remembers the Ending Wrong in the Classic Night of the Living Dead")
    assert not late.ok and "first 45" in " ".join(late.lines)
    same = p1(variants="- Night of the Living Dead Explained: The Rule That Killed Ben!\n- x y z\n")
    assert same.ok and any("near-identical" in x for x in same.lines)
    noted = p1(variants="- Night of the Living Dead's Ending Was Set Up Early\n- Why Ben Never Stood a Chance\n(note: " + "x" * 120 + ")\n")
    assert noted.ok and not any("variant" in x for x in noted.lines)
    assert any("fewer than 3" in x for x in p1(variants="").lines)


def test_missing_package_is_p0(tmp_path):
    (c,) = check_package(tmp_path / "nope.md", 60.0)
    assert c.code == "P0" and not c.ok


# ------------------------------------------------------------------ outputs and cache stability

def test_each_edit_gets_its_own_render(tmp_path):
    p = Project(tmp_path)
    assert p.output(tmp_path / "edit.cine", "final").name == "final.mp4"
    assert p.output(tmp_path / "short_01.cine", "final").name == "short_01.final.mp4"


def _layer(src_in: float) -> Layer:
    pc = Piece("f_film", "/x/film.mp4", "still", src_in, 2.0)
    return Layer(pieces=[pc], pieces2=[], cam="dolly_3d_in", t0=0.0, shot_dur=2.0)


def test_3d_seed_depends_on_content_not_row():
    a = prep.content_seed("dolly_3d_in", _layer(100.0))
    assert a == prep.content_seed("dolly_3d_in", _layer(100.0))
    assert a != prep.content_seed("dolly_3d_in", _layer(101.0))


def test_macro_code_hash_is_per_macro(monkeypatch):
    js = "shared();\nMACROS.a = (S) => {\n  one();\n};\nMACROS.b = (S) => {\n  two();\n};\nMACROS.whip_fly_3d = (S) => {\n  w();\n};\n"
    calls = {"js": js}

    class F:
        def __init__(self, name):
            self.name = name

        def read_text(self):
            return calls["js"]

        def read_bytes(self):
            return b"<html>"

        def stat(self):
            class S:
                st_mtime_ns = hash(calls["js"])
            return S()

    class H:
        def __truediv__(self, name):
            return F(name)

    monkeypatch.setattr(prep, "HERE", H())
    prep._code_parts.cache_clear()
    a0, b0, w0 = prep._code_hash("a"), prep._code_hash("b"), prep._code_hash("whip_fly_3d")
    calls["js"] = js.replace("one();", "one(2);")
    prep._code_parts.cache_clear()
    assert prep._code_hash("a") != a0          # its own macro changed
    assert prep._code_hash("b") == b0          # untouched macro keeps its cache
    assert prep._code_hash("whip_fly_3d") != w0  # the whip samples every macro
    calls["js"] = "changed();" + js
    prep._code_parts.cache_clear()
    assert prep._code_hash("b") != b0          # shared code invalidates all
    prep._code_parts.cache_clear()


# ------------------------------------------------------------------ ct draft

def test_cue_grammar():
    from cinetoken.draft import parse_cue

    c = parse_cue('@1:02:03.5 still; line: "the cellar is a death trap"; chapter: The Siege; kw: Logical; free note')
    assert c.at == pytest.approx(3723.5) and c.still and c.line == "the cellar is a death trap"
    assert c.chapter == "The Siege" and c.mgs == {"kw": "Logical"}
    assert parse_cue("clip: posse in the field").at is None


def _draft_ing() -> Ingest:
    sents, t = [], 0.3
    cues = {1: "chapter: Night", 7: "chapter: Day", 4: 'line: "they are coming to get you"', 9: "@40:00 still; kw: Trap"}
    for i in range(1, 21):
        d = [4.2, 2.1, 6.3, 3.0, 5.1, 1.7, 3.8][i % 7]  # real narration varies
        sents.append(Sentence(id=f"s{i:02d}", src="vo_x", start=t, end=t + d, text="word " * 10, cue=cues.get(i, "")))
        t += d + 0.3
    scenes = [(k * 6.0, k * 6.0 + 6.0) for k in range(900)]
    lines = [(k * 30.0 + 2, k * 30.0 + 5.5, "this is a line of dialogue here") for k in range(150)]
    return Ingest(media=[
        Media(id="vo_x", kind="talk", path="/nonexistent/vo.wav", fingerprint="a", dur=t + 1, has_video=False, has_audio=True),
        Media(id="f_film", kind="film", path="/nonexistent/film.mp4", fingerprint="b", dur=5400.0, has_video=True, has_audio=True,
              width=1440, height=1080, fps=24, scenes=scenes, rights="public_domain", lines=lines),
    ], sentences=sents)


def test_draft_compiles_with_line_beats_chapters_and_no_e302():
    from cinetoken.draft import draft

    ing = _draft_ing()
    fake = lambda q, near: {"t_in": round(near or 100.0, 2), "word_end": round((near or 100.0) + 3.0, 3), "t_out": 0, "text": q, "match": 1.0, "context": ""}
    d = draft(ing, title="Test", resolve_line=fake)
    edit, tl, issues = lint_text(d.text, ing)
    errs = [i.render() for i in issues if i.level == "E"]
    assert tl is not None and not errs, errs
    assert 'hook_title:"Test|Night"' in d.text and 'chapter_card:"Part two|Day"' in d.text
    assert d.text.count(",line,dolly_3d_full,") >= 3  # the cued line + automatic ones keep narration runs short
    assert "W312" not in {i.code for i in issues}
    assert "f_film@40:00|still,parallax_3d" in d.text or "f_film@40:00|still," in d.text  # an @cue is used exactly
    i = next(k for k, r in enumerate(d.text.splitlines()) if ",line," in r)
    assert "hit_sub" in d.text.splitlines()[i + 1]  # the payoff lands right after the line (W308 / C3)


def test_second_narration_in_the_folder_does_not_hijack_sentence_ids():
    """Found by the full-length stress test: a project with two VOs (s01.. in both) mapped s02:2/2 onto the other
    file's timing (zero-length shots, E005) and made every older edit fail E003. `vo:` names the file."""
    from cinetoken.draft import draft

    ing = _draft_ing()
    old = [Sentence(id=f"s{i:02d}", src="vo_old", start=100 + i * 3.0, end=101.5 + i * 3.0, text="old " * 5) for i in range(1, 6)]
    ing = Ingest(media=[*ing.media, Media(id="vo_old", kind="talk", path="/nonexistent/old.wav", fingerprint="c", dur=130.0,
                                          has_video=False, has_audio=True)], sentences=[*old, *ing.sentences])
    fake = lambda q, near: {"t_in": round(near or 100.0, 2), "word_end": round((near or 100.0) + 3.0, 3), "t_out": 0, "text": q, "match": 1.0, "context": ""}
    d = draft(ing, vo_id="vo_x", title="Test", resolve_line=fake)
    assert "vo: vo_x" in d.text
    _, tl, issues = lint_text(d.text, ing)
    assert tl is not None and not [i for i in issues if i.level == "E"], [i.render() for i in issues if i.level == "E"]
    assert {r.src for r in tl.voice if r.src} == {"vo_x"}
    no_vo = "\n".join(ln for ln in d.text.splitlines() if not ln.startswith("vo:"))
    _, tl, issues = lint_text(no_vo, ing)
    assert tl is None and any(i.code == "E002" and i.field == "vo" for i in issues)
    _, tl, issues = lint_text(d.text.replace("vo: vo_x", "vo: vo_nope"), ing)
    assert tl is None and any(i.code == "E002" and "vo_x" in " ".join(i.hints) for i in issues)


def test_line_beat_that_closes_a_chapter_needs_no_narrated_payoff():
    from cinetoken.draft import draft

    ing = _draft_ing()
    fake = lambda q, near: {"t_in": round(near or 100.0, 2), "word_end": round((near or 100.0) + 3.0, 3), "t_out": 0, "text": q, "match": 1.0, "context": ""}
    rows = draft(ing, title="Test", resolve_line=fake).text.splitlines()
    k = next(i for i, r in enumerate(rows) if "chapter_card" in r)
    beat = '  @f_film@30:02~3,line,dolly_3d_full,hard,sub_clean:"a line",_'
    text = "\n".join(rows[:k] + [beat] + rows[k:]).replace(f"shots[{sum(1 for r in rows if r.startswith('  '))}]", f"shots[{sum(1 for r in rows if r.startswith('  ')) + 1}]")
    _, tl, issues = lint_text(text, ing)
    assert tl is not None
    assert not [i for i in issues if i.code == "W308" and i.row == k - rows.index(next(r for r in rows if r.startswith("  "))) + 1]


def test_silent_stretch_of_the_film_gets_a_callback_line_instead_of_a_long_run():
    """Found by the full-length stress test: the cemetery chase has no dialogue for minutes, the draft only looked
    ahead, and critique C1 failed on a 60 s run without the film speaking. Now it echoes an earlier line."""
    from cinetoken.draft import draft

    ing = _draft_ing()
    film = ing.media[1]
    film.lines = [(k * 20.0 + 2, k * 20.0 + 5.5, "an early line of dialogue here") for k in range(20)]  # 0-6:40 only
    sents = [s.model_copy(update={"cue": "@10:00" if s.id == "s01" else ""}) for s in ing.sentences]
    ing = Ingest(media=ing.media, sentences=sents)
    fake = lambda q, near: {"t_in": round(near, 2), "word_end": round(near + 3.0, 3), "t_out": 0, "text": q, "match": 1.0, "context": ""}
    d = draft(ing, title="Test", resolve_line=fake)
    assert any(n.startswith("callback line") for n in d.notes), d.notes
    _, tl, issues = lint_text(d.text, ing)
    assert tl is not None and "W312" not in {i.code for i in issues}


def test_chapters_come_from_the_compiled_timeline():
    from cinetoken.draft import draft
    from cinetoken.publish import chapters

    ing = _draft_ing()
    fake = lambda q, near: {"t_in": round(near or 100.0, 2), "word_end": round((near or 100.0) + 3.0, 3), "t_out": 0, "text": q, "match": 1.0, "context": ""}
    edit, tl, _ = lint_text(draft(ing, title="Test", resolve_line=fake).text, ing)
    ch = chapters(edit, tl, "The shot")
    assert ch[0] == "0:00 The shot" and ch[1].endswith(" Day") and len(ch) == 2
    k = next(i for i, s in enumerate(edit.shots) if s.mg and s.mg.type == "chapter_card")
    t = tl.shot_frames[k][0] / tl.fps
    assert ch[1].startswith(f"{int(t // 60)}:{int(t % 60):02d} ")


def test_draft_tightens_runs_until_the_film_speaks_enough():
    """Found by the full-length stress test: a 10-min draft had 83 % voice-over and critique C1 (max 80 %) failed."""
    from cinetoken import draft as D
    from cinetoken.critique import c1_weave

    ing = _draft_ing()
    fake = lambda q, near: {"t_in": round(near or 100.0, 2), "word_end": round((near or 100.0) + 3.4, 3), "t_out": 0, "text": q, "match": 1.0, "context": ""}
    loose = D._draft(ing, title="T", resolve_line=fake, run_max=60.0)
    d = D.draft(ing, title="T", resolve_line=fake)
    assert loose.vo_share > D.VO_TARGET >= d.vo_share
    edit, tl, _ = lint_text(d.text, ing)
    c1 = c1_weave(edit, tl)
    assert c1.ok and abs(float(c1.lines[0].split("%")[0].split()[-1]) / 100 - d.vo_share) < 0.03, c1.lines


def test_draft_never_plays_the_same_film_line_twice():
    """Found on the full-length contact sheet: 5 lines played 3 times each (dedupe keyed on the candidate start,
    but the row used the word-aligned start; callbacks then picked the same lines again)."""
    import re as _re

    from cinetoken import draft as D

    ing = _draft_ing()
    film = ing.media[1]
    film.lines = [(k * 20.0 + 2, k * 20.0 + 5.5, f"early line number {k} of the dialogue") for k in range(8)]
    sents = [s.model_copy(update={"cue": "@10:00" if s.id == "s01" else ""}) for s in ing.sentences]
    ing = Ingest(media=ing.media, sentences=sents)
    fake = lambda q, near: {"t_in": round(near + 0.13, 2), "word_end": round(near + 3.3, 3), "t_out": 0, "text": q, "match": 1.0, "context": ""}
    d = D.draft(ing, title="T", resolve_line=fake)
    from cinetoken.dsl import parse_time

    starts = [parse_time(m.group(1)) for m in _re.finditer(r"@f_film@([0-9:.]+)~", d.text)]
    assert starts and len(starts) == len(set(starts)), starts


def test_avoid_ranges_keep_burned_in_credits_out_of_the_cut():
    """Found on the full-length contact sheet: the cold open walked into the end credits and an @0:40 cue sat on
    the opening titles. --avoid names those film ranges."""
    import re as _re

    from cinetoken import draft as D
    from cinetoken.dsl import parse_time

    ing = _draft_ing()
    sents = [s.model_copy(update={"cue": {"s01": "@89:55", "s06": "@0:40"}.get(s.id, "")}) for s in ing.sentences]
    ing = Ingest(media=ing.media, sentences=sents)
    fake = lambda q, near: {"t_in": round(near, 2), "word_end": round(near + 3.3, 3), "t_out": 0, "text": q, "match": 1.0, "context": ""}
    avoid = [(0.0, 137.0), (5390.0, float("inf"))]  # titles; end credits from 1:29:50 (film is 90:00)
    d = D.draft(ing, title="T", resolve_line=fake, avoid=avoid)
    times = [parse_time(m.group(1)) for m in _re.finditer(r"f_film@([0-9:.]+)", d.text)]
    assert times and not [t for t in times if t < 137.0 or t >= 5390.0], times
    assert any("inside an --avoid range" in n for n in d.notes)


def test_cue_edits_reach_ct_draft_without_re_voicing(tmp_path):
    """Found by the proxy-agent run (ISSUES.md 1): cues were read from the ct voice sidecar, so a cue edit did
    nothing until the whole narration was regenerated."""
    import json

    from cinetoken.draft import refresh_cues

    ing = _draft_ing()
    vo = ing.media[0].model_copy(update={"path": str(tmp_path / "vo.wav")})
    ing = Ingest(media=[vo, ing.media[1]], sentences=ing.sentences)
    lines = [f"#{s.id} [{s.cue}] {s.text.strip()}" for s in ing.sentences]
    lines[1] = f"#s02 [@12:00; line: \"a new line\"] {ing.sentences[1].text.strip()}"  # cue edit only
    lines[2] = "#s03 Completely different words now."  # text edit: needs ct voice
    (tmp_path / "script.txt").write_text("\n".join(lines) + "\n")
    (tmp_path / "vo.wav.align.json").write_text(json.dumps({"script": str(tmp_path / "script.txt"), "sentences": []}))
    new, notes = refresh_cues(ing, "vo_x")
    assert new.sentences[1].cue == '@12:00; line: "a new line"'
    assert any(n.startswith("1 cue(s) read from script.txt") for n in notes), notes
    assert any("s03" in n and "ct voice" in n for n in notes), notes
    assert new.sentences[2].text == ing.sentences[2].text  # text is never swapped under the old audio


def test_line_subtitle_uses_the_cued_words_not_the_asr_guess():
    """Found by the proxy-agent run (ISSUES.md 2): the subtitle read 'sellers of death draft'."""
    from cinetoken import draft as D

    ing = _draft_ing()
    sents = [s.model_copy(update={"cue": 'line: "The cellar is a death trap."' if s.id == "s03" else s.cue}) for s in ing.sentences]
    ing = Ingest(media=ing.media, sentences=sents)

    def fake(q, near):
        heard = "sellers of death draft" if "cellar" in q else q
        return {"t_in": round(near or 100.0, 2), "word_end": round((near or 100.0) + 2.0, 3), "t_out": 0, "text": heard, "match": 1.0, "context": ""}

    d = D.draft(ing, title="T", resolve_line=fake)
    assert 'sub_clean:"The cellar is a death trap."' in d.text and "sellers of death draft" not in d.text
    assert any("heard 'sellers of death draft'" in n for n in d.notes)


def test_thumb_makes_a_p4_valid_jpg_and_caps_the_words(tmp_path):
    """Found by the proxy-agent run (ISSUES.md, step 8): no way to put text on a thumbnail."""
    import subprocess

    import pytest

    from cinetoken.publish import _image_size
    from cinetoken.thumb import make_thumb

    v = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=640x480:rate=24:duration=2",
                    "-pix_fmt", "yuv420p", str(v)], check=True)
    out = make_thumb(str(v), 1.0, "DEATH TRAP.", tmp_path / "t.jpg")
    assert _image_size(out) == (1280, 720) and out.stat().st_size < 2 * 1024 * 1024
    with pytest.raises(ValueError):
        make_thumb(str(v), 1.0, "one two three four", tmp_path / "x.jpg")


def test_relay_serves_only_listed_files_then_stops(tmp_path):
    import threading
    import time
    import urllib.request
    from cinetoken import relay

    v = tmp_path / "x.mp4"
    v.write_bytes(b"\0" * 300_000)
    th = tmp_path / "t.jpg"
    th.write_bytes(b"\xff\xd8" + b"1" * 1000)
    (tmp_path / "secret.txt").write_text("no")
    files = relay.plan(*relay.check_files(str(v), str(th)))
    assert [f["key"] for f in files] == ["thumb", "video"]
    port = 18765
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("n", relay.serve(files, port, timeout=20, log=lambda *_: None)))
    t.start()
    time.sleep(0.3)
    import socket

    try:
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
    except OSError:
        import pytest

        t.join(0)
        pytest.skip("loopback connect blocked: macOS firewall is holding this python (allow it once in the pop-up)")
    base = f"http://127.0.0.1:{port}"
    urlopen = urllib.request.build_opener(urllib.request.ProxyHandler({})).open  # loopback, never via a proxy
    home = relay.root(files)
    assert len(home) > 20 and home in relay.snippets(port, files)["1_arm"]
    try:
        urlopen(base + "/video")
        raise AssertionError("served a file without the token")
    except urllib.error.HTTPError as e:
        assert e.code == 404
    req = urllib.request.Request(base + files[1]["url"], headers={"Host": f"evil.example:{port}"})
    try:
        urlopen(req)
        raise AssertionError("served a foreign Host")
    except urllib.error.HTTPError as e:
        assert e.code == 421
    page = urlopen(base + home).read().decode()
    assert "https://studio.youtube.com" in page and str(tmp_path) not in page  # no local paths leak to the page
    try:
        urlopen(base + "/secret.txt")
        raise AssertionError("served an unlisted file")
    except urllib.error.HTTPError as e:
        assert e.code == 404
    r = urlopen(base + files[1]["url"])
    assert r.headers["Access-Control-Allow-Origin"] == "https://studio.youtube.com"
    assert len(r.read()) == 300_000
    assert len(urlopen(base + files[0]["url"]).read()) == 1002
    t.join(10)
    assert out["n"] == 2 and not t.is_alive()


def test_relay_rejects_big_thumb(tmp_path):
    import pytest
    from cinetoken import relay

    v = tmp_path / "x.mp4"
    v.write_bytes(b"0")
    th = tmp_path / "t.jpg"
    th.write_bytes(b"0" * (2 * 1024 * 1024))
    with pytest.raises(ValueError, match="2 MB"):
        relay.check_files(str(v), str(th))
    s = relay.snippets(8765, relay.plan(v, None))
    assert list(s)[0] == "1_arm" and "127.0.0.1:8765" in s["1_arm"]


def test_script_json_cannot_close_the_script():
    import json
    from cinetoken.htmlsafe import script_json

    v = {"t": "</script><img src=x onerror=1> &  "}
    s = script_json(v)
    assert "<" not in s and ">" not in s and "&" not in s and " " not in s
    assert json.loads(s) == v


def test_long_form_length_gate():
    from cinetoken.qa import length

    assert not length(173).ok and "needs 427s more" in length(173).lines[0]
    assert length(669.4).ok and length(669.4).lines[0].startswith("11:09")


def test_retention_gates_pass_a_draft_and_catch_holds_and_silence():
    import numpy as np
    from cinetoken.draft import draft
    from cinetoken.retention import r1_opening, r2_rehooks, r3_holds, silent_runs

    ing = _draft_ing()
    fake = lambda q, near: {"t_in": round(near or 100.0, 2), "word_end": round((near or 100.0) + 3.0, 3), "t_out": 0, "text": q, "match": 1.0, "context": ""}
    edit, tl, _ = lint_text(draft(ing, title="Test", resolve_line=fake).text, ing)
    assert r1_opening(edit, tl).ok and r3_holds(edit, tl).ok, (r1_opening(edit, tl).lines, r3_holds(edit, tl).lines)
    # stretch one narration picture past the hold limit
    i = next(k for k, s in enumerate(edit.shots) if not s.vis.line and not s.mg)
    a, _ = tl.shot_frames[i]
    tl.shot_frames[i] = (a, a + 10 * tl.fps)
    r3 = r3_holds(edit, tl)
    assert not r3.ok and "held 10.0s" in " ".join(r3.lines)
    # no chapter cards at all on a 4-minute cut: the re-hook gate fails
    for s in edit.shots:
        if s.mg and s.mg.type == "chapter_card":
            s.mg = None
    tl.total_frames = 240 * tl.fps
    assert not r2_rehooks(edit, tl).ok
    db = np.full(200, -20.0)
    db[40:80] = -70.0  # 2.0 s of silence at 2.0 s
    db[100:110] = -70.0  # 0.5 s: a breath, allowed
    assert silent_runs(db) == [(2.0, 4.0)]


def test_score_arc_and_cues():
    from cinetoken.draft import score_arc

    ch = ["s01", "s10", "s20", "s30", "s40", "s50"]
    arc = dict(score_arc(ch, {}, "Night"))
    from cinetoken.draft import SCORE_MIDDLE

    assert "s01" not in arc and arc["s50"] == "drone_warm" and arc["s40"] in ("pulse_low", "strings_swell")
    assert {arc["s10"], arc["s20"], arc["s30"]} <= set(SCORE_MIDDLE) and len({arc["s10"], arc["s20"], arc["s30"]}) == 3
    assert len({tuple(score_arc(ch, {}, t)) for t in ("a", "b", "c", "d", "e", "f")}) > 1  # not one template for all
    assert score_arc(ch, {"s20": "pulse_low"}, "x") == [("s20", "pulse_low")]  # cues win
    assert score_arc(["s01", "s09"], {}, "x") == []


def test_score_header_round_trips_and_changes_on_the_card(tmp_path, monkeypatch):
    import numpy as np
    from cinetoken import audio
    from cinetoken.draft import draft
    from cinetoken.dsl import emit, parse

    ing = _draft_ing()
    fake = lambda q, near: {"t_in": round(near or 100.0, 2), "word_end": round((near or 100.0) + 3.0, 3), "t_out": 0, "text": q, "match": 1.0, "context": ""}
    text = draft(ing, title="Test", resolve_line=fake).text
    card = next(l for l in text.splitlines() if "chapter_card" in l)
    sid = text.splitlines()[text.splitlines().index(card) + 1].strip().split(",")[0].split(":")[0]
    text = text.replace("bgm: drone_dark|duck=carve", f"bgm: drone_dark|duck=carve\nscore: {sid}:drone_tense")
    edit, tl, issues = lint_text(text, ing)
    assert edit.score == [(sid, "drone_tense")] and not [i for i in issues if i.level == "E"]
    assert "score: " + f"{sid}:drone_tense" in emit(parse(text)[0])
    ch = audio.score_changes(edit, tl)
    k = next(i for i, s in enumerate(edit.shots) if s.mg and s.mg.type == "chapter_card")
    assert ch == [(0.0, "drone_dark"), (tl.shot_frames[k][0] / tl.fps, "drone_tense")]
    bad, _, iss = lint_text(text.replace(":drone_tense", ":nope_bed"), ing)
    assert any(i.code == "E002" and i.field == "score" for i in iss)
    # the bed: constant 0.5 / -0.5 beds, equal-power crossfade at the change
    beds = {"drone_dark": np.full((audio.SR, 2), 0.5, np.float32), "drone_tense": np.full((audio.SR, 2), -0.5, np.float32)}
    monkeypatch.setattr(audio, "bgm_path", lambda b, ing: b.id)
    monkeypatch.setattr(audio.ffmpeg, "decode_audio", lambda p, **kw: beds[p])
    monkeypatch.setattr(audio.ffmpeg, "loudness", lambda p: {"I": audio.SCORE_LUFS})
    got = {}
    monkeypatch.setattr(audio.ffmpeg, "write_wav", lambda p, x, sr=48000: got.setdefault("x", x))
    audio.score_bed([(0.0, "drone_dark"), (5.0, "drone_tense")], 10.0, ing, tmp_path / "b.wav")
    x = got["x"][:, 0]
    assert len(x) == 10 * audio.SR and abs(x[audio.SR] - 0.5) < 1e-6 and abs(x[9 * audio.SR] + 0.5) < 1e-6
    assert abs(x[5 * audio.SR]) < 0.02  # the middle of the crossfade


def test_captions_from_timeline():
    import re
    from cinetoken.captions import cues, srt
    from cinetoken.draft import draft

    ing = _draft_ing()
    fake = lambda q, near: {"t_in": round(near or 100.0, 2), "word_end": round((near or 100.0) + 3.0, 3), "t_out": 0, "text": q, "match": 1.0, "context": ""}
    edit, tl, _ = lint_text(draft(ing, title="Test", resolve_line=fake).text, ing)
    cs = cues(edit, tl, ing)
    assert cs and all(b > a for a, b, _ in cs) and all(b2 >= b1 - 1e-6 for (_, b1, _), (b2, _, _) in zip(cs, cs[1:]))
    assert cs[-1][1] <= tl.duration + 0.5 and all(len(t) <= 84 for *_, t in cs)
    said = " ".join(t for *_, t in cs)
    vo_words = sum(len(s.text.split()) for s in ing.sentences)
    assert len(said.split()) >= 0.9 * vo_words  # every narration word is captioned once
    text = srt(edit, tl, ing)
    assert re.match(r"1\n00:00:0\d,\d{3} --> 00:00:\d\d,\d{3}\n", text)


def test_thumb_pick_scores_readable_faces_and_text_avoids_them(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image
    from cinetoken import thumb
    from cinetoken.thumbpick import score

    rng = np.random.default_rng(0)
    img = np.clip(0.45 + 0.25 * rng.standard_normal((270, 480)), 0, 1).astype(np.float32)
    none, _, why0 = score(img, [])
    small, _, _ = score(img, [[0.6, 0.3, 0.08, 0.12, 0.8, 0.5]])
    close, box, why = score(img, [[0.55, 0.2, 0.3, 0.5, 0.8, 0.7]])
    dark = img.copy()
    dark[54:189, 264:408] = 0.05
    in_dark, _, _ = score(dark, [[0.55, 0.2, 0.3, 0.5, 0.8, 0.7]])
    assert close > small > none and in_dark < close and "no face" in why0 and "quality 0.70" in why
    # face on the left -> words drawn on the right half
    frame = Image.new("RGB", (1280, 720), (120, 120, 120))
    monkeypatch.setattr(thumb, "_frame", lambda src, t: frame.copy())
    out = thumb.make_thumb("x.mp4", 1.0, "DEATH TRAP.", tmp_path / "t.jpg", face=(0.05, 0.2, 0.3, 0.5))
    a = np.asarray(Image.open(out).convert("L"), dtype=np.float32)
    white = a > 240
    assert white[:, 700:].sum() > 20 * white[:, :500].sum()


def test_draft_ends_on_an_end_screen_hold():
    from cinetoken.draft import draft
    from cinetoken.retention import r3_holds

    ing = _draft_ing()
    fake = lambda q, near: {"t_in": round(near or 100.0, 2), "word_end": round((near or 100.0) + 3.0, 3), "t_out": 0, "text": q, "match": 1.0, "context": ""}
    edit, tl, issues = lint_text(draft(ing, title="Test", kicker="Some Film · 1968", resolve_line=fake).text, ing)
    last = edit.shots[-1]
    assert last.mg.type == "end_screen" and last.mg.args[0] == "SOME FILM" and abs(tl.shot_dur(len(edit.shots) - 1) - 12) < 0.1
    assert r3_holds(edit, tl).ok and not [i for i in issues if i.level == "E"]
    none, _, _ = lint_text(draft(ing, title="Test", resolve_line=fake, end_screen=0).text, ing)
    assert none.shots[-1].mg is None or none.shots[-1].mg.type != "end_screen"


def test_script_check_predicts_length_and_flags_tells():
    from cinetoken.scriptcheck import check

    body = " ".join(["word"] * 14) + "."
    short = "#s01 [hook: T] " + body + "\n#s02 [chapter: One; line: \"we go\"] " + body + "\n"
    found, st = check(short, 10.0, ["We go now", "other"])
    assert any(f.level == "E" and f.where == "length" for f in found) and st["words"] == 28
    long_ = "\n".join(f"#s{k:02d} [{'chapter: C%d' % k if k % 12 == 1 and k > 1 else ''}] {body}" for k in range(1, 101))
    found, st = check(long_, 10.0)
    assert not any(f.where == "length" for f in found) and 600 <= st["predicted_s"] <= 700, st
    bad = "#s01 This isn't just a zombie movie, it's a mirror.\n#s02 Let us delve into it.\n#s03 [line: \"never said\"] Ok.\n#s04 Subscribe for more."
    found, _ = check(bad, 0.1, ["something else"])
    msgs = " ".join(f.render() for f in found)
    assert "isn't just" in msgs and "delve" in msgs and "not in the film transcript" in msgs and "subscribe" in msgs


def test_reframe_window_follows_the_face_and_clamps():
    from cinetoken.reframe import window

    base = (640, 480, 0, 0)  # 4:3 active picture
    w, h, x, y = window(base, 0.85)
    assert (w, h) == (360, 480) and x + w == 640  # face at the right edge: window clamps to the edge
    w, h, x, y = window(base, 0.5)
    assert x == 140
    w, h, x, y = window((600, 480, 20, 0), 0.1)
    assert x == 20  # never left of the active picture (black bars stay cropped)


def test_short_from_a_range_drops_the_rest(tmp_path):
    from cinetoken.draft import draft

    ing = _draft_ing()
    fake = lambda q, near: {"t_in": round(near or 100.0, 2), "word_end": round((near or 100.0) + 3.0, 3), "t_out": 0, "text": q, "match": 1.0, "context": ""}
    ids = [s.id for s in ing.sentences]
    lo, hi = ids[2], ids[6]
    text = draft(ing, title="S", aspect="9:16", fps=30, resolve_line=fake, only=(lo, hi)).text
    edit, tl, issues = lint_text(text, ing)
    assert edit.mode == "shortform-viral" and not [i for i in issues if i.level == "E"], [i.render() for i in issues if i.level == "E"]
    used = {s.at.first.split(":")[0] for s in edit.shots if s.at.first}
    assert used <= set(ids[2:7]) and set(edit.drop) == set(ids) - set(ids[2:7])
    assert not any(s.mg and s.mg.type in ("chapter_card", "end_screen") for s in edit.shots)
    assert max(tl.shot_dur(i) for i, s in enumerate(edit.shots) if not s.vis.line) <= 3.0


def test_thumb_words_move_off_a_second_face():
    from PIL import Image, ImageDraw

    from cinetoken.thumb import H, W, _font, _text_y

    d = ImageDraw.Draw(Image.new("RGB", (W, H)))
    f = _font(150)
    lines = ["DEATH", "TRAP."]
    assert _text_y(lines, 150, f, d, True, []) == (H - 2 * 150 * 1.02) / 2  # nothing in the way: centred
    tom = (W - 400, H / 2, W - 200, H - 10)  # a face in the lower half of the words' side
    y = _text_y(lines, 150, f, d, True, [tom])
    assert y == 48.0 and y + 2 * 150 * 1.02 < tom[1]


def test_opencv_face_backend_contract(monkeypatch, tmp_path):
    import cinetoken.thumbpick as tp
    from cinetoken.faces_cv import frontal

    row = [0, 0, 10, 10, 30, 50, 70, 50, 50, 70, 0, 0, 0, 0, 0.9]  # eyes at x 30/70, nose at 50: frontal
    assert frontal(row) == 1.0
    row[8] = 70  # nose under one eye: half profile
    assert frontal(row) == 0.0
    monkeypatch.setenv("CINETOKEN_HOME", str(tmp_path))
    monkeypatch.setenv("CINETOKEN_FACES", "opencv")
    assert tp.detector() is None  # no model yet: say so (ct setup fetches it), never crash
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "face_detection_yunet_2023mar.onnx").write_bytes(b"x")
    assert tp.detector()[-1] == "cinetoken.faces_cv"
    assert tp._parse('{"path": "a.jpg", "faces": [[0.1, 0.2, 0.3, 0.4, 0.9, 0.8]]}\nnoise\n') == {"a.jpg": [[0.1, 0.2, 0.3, 0.4, 0.9, 0.8]]}


def test_windows_cli_relaunches_in_utf8_mode(monkeypatch):
    import subprocess
    import sys

    from cinetoken import cli

    if sys.flags.utf8_mode:
        return
    seen = {}
    monkeypatch.setattr(cli.os, "name", "nt")
    monkeypatch.setattr(sys, "argv", ["ct", "lint", "x.cine"])
    monkeypatch.setattr(subprocess, "call", lambda cmd: seen.setdefault("cmd", cmd) and 7)
    assert cli.main() == 7
    assert seen["cmd"][1:] == ["-P", "-X", "utf8", "-m", "cinetoken", "lint", "x.cine"]  # -P: cwd off sys.path
