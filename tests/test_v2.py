"""CineDSL v2 + film workflow: sentence parts, split cells, fair-use lint, transitions,
SFX anchors, OTIO export, MCP surface."""

from __future__ import annotations

import numpy as np
import pytest

from cinetoken import catalog, dsl, fx
from cinetoken.lint import lint_text
from cinetoken.model import Ingest, Media, Sentence
from cinetoken.timeline import sentence_splits


@pytest.fixture
def film_ingest() -> Ingest:
    """A narration track (8 sentences) and a public-domain feature film with audio."""
    sents, t = [], 0.3
    for i in range(1, 9):
        d = 2.4 + (i % 3) * 1.1  # 2.4 / 3.5 / 4.6 s
        sents.append(Sentence(id=f"s{i:02d}", src="vo_x", start=t, end=t + d, text="words " * 8))
        t += d + 0.3
    return Ingest(media=[
        Media(id="vo_x", kind="talk", path="/nonexistent/vo.wav", fingerprint="a", dur=t + 0.5, has_video=False, has_audio=True),
        Media(id="f_film", kind="film", path="/nonexistent/film.mp4", fingerprint="b", dur=5000.0, has_video=True, has_audio=True,
              width=1440, height=1080, fps=24, scenes=[(0.0, 100.0), (100.0, 5000.0)], rights="public_domain"),
    ], sentences=sents)


HEAD = "title: t\nrig: essay_noir\nfps: 24\nguard: strict\nshots[0]{at,vis,cam,cut,mg,sfx}:\n"


def rows(*r: str) -> str:
    return HEAD + "".join(f"  {x}\n" for x in r)


def codes(issues):
    return {i.code for i in issues}


ALL8 = ["s01,f_film@10,push_slow,hard,_,_", "s02,f_film@200|still,parallax_3d,hard,_,_", "s03,f_film@300,static,hard,_,_",
        "s04,f_film@400|still,push_slow,hard,_,_", "s05,f_film@500,drift,hard,_,_", "s06,black,static,dip_black,chapter_card:\"Part two|x\",_",
        "s07,f_film@700,push_fast,hard,_,_", "s08,f_film@800|still,push_slow,hard,_,_"]


# ------------------------------------------------------------------ DSL v2

def test_sentence_parts_roundtrip_and_cover_the_sentence(film_ingest):
    text = rows("s01:1/2,f_film@10,push_slow,hard,_,_", "s01:2/2,f_film@20|still,parallax_3d,hard,_,_", *ALL8[1:])
    edit, tl, issues = lint_text(text, film_ingest)
    assert tl is not None, [i.render() for i in issues if i.level == "E"]
    assert dsl.emit_row(edit.shots[0]).startswith("s01:1/2,") and dsl.emit_row(edit.shots[1]).startswith("s01:2/2,")
    a, b = tl.voice[0], tl.voice[1]
    assert a.src_out == pytest.approx(b.src_in)  # contiguous: no audible cut inside the sentence
    assert tl.shot_frames[1][0] > tl.shot_frames[0][0]


def test_missing_sentence_part_is_an_error(film_ingest):
    _, _, issues = lint_text(rows("s01:1/3,f_film@10,push_slow,hard,_,_", "s01:3/3,f_film@20|still,parallax_3d,hard,_,_", *ALL8[1:]), film_ingest)
    assert any(i.code == "E003" and "missing [2]" in i.msg for i in issues), [i.render() for i in issues]


def test_split_cell_keeps_per_side_options():
    v, issues = dsl.parse_vis("f_film@1:00|still+f_film@2:00|quote:1.2")
    assert not issues and v.still and v.id2.in_s == 120 and v.id2.quote == 1.2 and not v.id2.still
    assert dsl.emit_vis(v) == "f_film@1:00|still+f_film@2:00|quote:1.2"


def test_forgiving_meta_spellings():
    edit, issues = dsl.parse("v: 2\naspect: 16x9\nshots[1]{at,vis,cam,cut}:\n  _~2,black,static,hard\n")
    assert edit is not None and edit.aspect == "16:9" and not [i for i in issues if i.level == "E"]


def test_sentence_splits_snap_to_the_pause(tmp_path):
    from cinetoken import ffmpeg

    sr = 48000
    t = np.arange(int(3.0 * sr)) / sr
    x = 0.3 * np.sin(2 * np.pi * 220 * t) * ((t < 1.8) | (t > 2.1))  # a word gap at 1.8-2.1 s
    wav = tmp_path / "vo.wav"
    ffmpeg.write_wav(wav, np.stack([x, x], axis=1).astype(np.float32))
    m = Media(id="vo", kind="talk", path=str(wav), fingerprint="x", dur=3.0, has_video=False, has_audio=True)
    (cut,) = sentence_splits(m, 0.0, 3.0, 2)  # the even split (1.5 s) is mid-word
    assert 1.78 <= cut <= 2.12, cut


# ------------------------------------------------------------------ fair-use lint

def test_long_film_clip_is_e301(film_ingest):
    _, _, issues = lint_text(rows(*ALL8[:2], "s03,f_film@300,static,hard,_,_", *ALL8[3:]).replace("s03,f_film@300", "s03-s03,f_film@300"), film_ingest)
    # s03 is 4.6 s of voice + pads -> a moving film clip over 4.5 s
    assert "E301" in codes(issues), [i.render() for i in issues]


def test_back_to_back_moving_clips_of_one_film_is_e302(film_ingest):
    bad = rows(ALL8[0], "s02,f_film@200,push_slow,hard,_,_", *ALL8[2:])
    _, _, issues = lint_text(bad, film_ingest)
    assert "E302" in codes(issues)
    ok = rows(ALL8[0], 's02,f_film@200,push_slow,hard,spotlight:"x:.5,y:.4,r:.2|clue",_', *ALL8[2:])
    _, _, issues = lint_text(ok, film_ingest)
    assert "E302" not in codes(issues), [i.render() for i in issues]


def test_quote_cap_and_commentary_gap(film_ingest):
    _, _, issues = lint_text(rows(*ALL8[:3], "_~3,f_film@350|quote:2.8,static,hard,_,_", *ALL8[3:]), film_ingest)
    assert "E303" in codes(issues)
    _, _, issues = lint_text(rows(*ALL8[:3], "_~2,f_film@350,static,hard,_,_", *ALL8[3:]), film_ingest)
    assert "W306" in codes(issues)


def test_guard_off_and_rights_mode(film_ingest):
    text = rows(ALL8[0], "s02,f_film@200,push_slow,hard,_,_", *ALL8[2:])
    _, _, issues = lint_text(text.replace("guard: strict", "guard: rights"), film_ingest)
    assert "E302" not in codes(issues)  # public-domain footage is outside the guard in rights mode
    _, _, issues = lint_text(text.replace("guard: strict", "guard: off"), film_ingest)
    assert not {"E301", "E302", "E303"} & codes(issues)
    _, _, issues = lint_text(text, film_ingest)
    assert "I305" in codes(issues)


# ------------------------------------------------------------------ transitions / sfx

@pytest.mark.parametrize("name", sorted(catalog.TRANSITIONS))
def test_transitions_go_from_a_to_b(name):
    n, H, W = 12, 36, 64
    A = np.full((n, H, W, 3), 30, np.uint8)
    B = np.full((n, H, W, 3), 220, np.uint8)
    out = fx.run(name, A, B, seed=3)
    assert out.shape == A.shape and out.dtype == np.uint8
    assert abs(float(out[0].mean()) - 30) < abs(float(out[0].mean()) - 220) or name in ("dip_white", "burn_fade")
    assert abs(float(out[-1].mean()) - 220) < 40, (name, out[-1].mean())
    assert np.array_equal(out, fx.run(name, A, B, seed=3))  # deterministic per seed


def test_sfx_anchor_is_the_peak_for_whooshes():
    from cinetoken.assets import normalize_and_anchor

    sr = 48000
    t = np.arange(int(0.8 * sr)) / sr
    env = np.exp(-((t - 0.5) ** 2) / (2 * 0.06**2))  # swell peaking at 500 ms
    x = np.random.default_rng(0).standard_normal(t.size) * env
    y, anchor_ms = normalize_and_anchor(x, "whoosh")
    assert np.abs(y).max() == pytest.approx(10 ** (-3 / 20), rel=1e-3)
    lead = (t.size - y.shape[0])  # samples trimmed from the head
    assert abs(anchor_ms + lead / sr * 1000 - 500) < 40, anchor_ms


# ------------------------------------------------------------------ OTIO / MCP

def test_otio_matches_the_compiled_timeline(film_ingest):
    otio = pytest.importorskip("opentimelineio")
    from cinetoken.otio_export import build_otio

    text = rows(*ALL8[:2], "s03,f_film@300,static,dissolve,_,_", *ALL8[3:])
    edit, tl, issues = lint_text(text, film_ingest)
    assert tl is not None, [i.render() for i in issues if i.level == "E"]
    T = build_otio(tl, edit, film_ingest)
    v1 = T.tracks[0]
    assert v1.duration().to_frames() == tl.total_frames
    assert sum(isinstance(c, otio.schema.Transition) for c in v1) == 2  # dissolve + the chapter's dip_black
    freezes = [c for c in v1 if isinstance(c, otio.schema.Clip) and any(isinstance(e, otio.schema.FreezeFrame) for e in c.effects)]
    assert freezes  # |still and parallax shots survive as freeze frames


def test_mcp_server_exposes_the_tools():
    pytest.importorskip("mcp")
    import anyio

    from cinetoken.mcp_server import build_server

    srv = build_server()
    tools = anyio.run(srv.list_tools)
    names = {t.name for t in tools}
    assert {"ct_ingest", "ct_look", "ct_find", "ct_catalog", "ct_lint", "ct_render", "ct_patch", "ct_voice", "ct_fetch", "ct_learn_style", "ct_critique", "ct_qa"} <= names
