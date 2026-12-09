"""V2: line-beat anchors, 3D mg columns, weave lint, stem DSP and critique metrics.

No browser or demucs here: Stage3D and separation run in the slow e2e path."""

from __future__ import annotations

import numpy as np
import pytest

from cinetoken import catalog, critique, dsl, stems
from cinetoken.lint import lint_text
from cinetoken.model import Ingest, Media, Sentence


@pytest.fixture
def ing() -> Ingest:
    sents, t = [], 0.3
    for i in range(1, 13):
        d = 3.0
        sents.append(Sentence(id=f"s{i:02d}", src="vo_x", start=t, end=t + d, text="words " * 8))
        t += d + 0.3
    return Ingest(media=[
        Media(id="vo_x", kind="talk", path="/nonexistent/vo.wav", fingerprint="a", dur=t + 0.5, has_video=False, has_audio=True),
        Media(id="f_film", kind="film", path="/nonexistent/film.mp4", fingerprint="b", dur=5000.0, has_video=True, has_audio=True,
              width=1440, height=1080, fps=24, scenes=[(0.0, 100.0), (100.0, 5000.0)], rights="public_domain"),
    ], sentences=sents)


HEAD = "title: t\nrig: cinemastix_3a_noir\nstage_3d: darkroom_fog_v1\nfps: 24\nguard: strict\nshots[0]{audio,vis,cam_3d,cut,mg_3d,sfx}:\n"


def rows(*r: str) -> str:
    used = {x.split(",", 1)[0] for x in r}
    drop = [f"s{i:02d}" for i in range(1, 13) if f"s{i:02d}" not in used]
    head = HEAD.replace("shots[0]", (f"drop[{len(drop)}]: {','.join(drop)}\n" if drop else "") + "shots[0]")
    return head + "".join(f"  {x}\n" for x in r)


def codes(issues):
    return {i.code for i in issues}


LINE = '@f_film@44:02~3.5,line,dolly_3d_full,hard,sub_clean:"The cellar is the strongest place.",_'
PAYOFF = 's03,f_film@2645|still,pull_to_board,hard,red_thread:"one door",hit_sub'


# ------------------------------------------------------------------ DSL

def test_line_anchor_parses_with_default_vocal_stem():
    a, iss = dsl.parse_anchor("@f_film@44:02~3.5")
    assert iss is None and a.kind == "gap" and a.seconds == 3.5
    assert a.line_media == "f_film" and a.line_in == pytest.approx(2642.0) and a.stem == "vocals"
    a, _ = dsl.parse_anchor("@f_film@44:02~3.5|stem:full")
    assert a.stem == "full"
    a, iss = dsl.parse_anchor("@f_film@44:02~3.5|stem:karaoke")
    assert a is None and iss.code == "E001"


def test_line_row_becomes_lip_synced_picture():
    shot, iss = dsl.parse_row(4, dict(zip(["at", "vis", "cam", "cut", "mg", "sfx"], dsl.split_cells(LINE))))
    assert not [i for i in iss if i.level == "E"], [i.render() for i in iss]
    assert shot.vis.id == "f_film" and shot.vis.in_s == pytest.approx(2642.0)
    assert shot.vis.line and shot.vis.quote == 3.5 and shot.vis.stem == "vocals"
    assert shot.mg.type == "sub_clean"


def test_line_picture_off_sync_warns():
    row = LINE.replace(",line,", ",f_film@44:10,")
    _, iss = dsl.parse_row(4, dict(zip(["at", "vis", "cam", "cut", "mg", "sfx"], dsl.split_cells(row))))
    assert "W309" in codes(iss)


def test_one_2d_mg_plus_any_3d_mgs():
    flat, extra, iss = dsl.parse_mgs('sub_clean:"x"+floating_tag:"01:42"+red_thread:"a"')
    assert not iss and flat.type == "sub_clean" and [m.type for m in extra] == ["floating_tag", "red_thread"]
    _, _, iss = dsl.parse_mgs('sub_clean:"x"+chapter_card:"y"')
    assert codes(iss) == {"E001"}
    flat, _, iss = dsl.parse_mgs('sub_clean:"a+b"')  # '+' inside quotes is text
    assert not iss and flat.args == ["a+b"]


def test_3d_cam_rejects_2d_modifiers():
    _, iss = dsl.parse_cam("dolly_3d_in+shake")
    assert "E001" in codes(iss)
    cam, iss = dsl.parse_cam("pull_to_board")
    assert cam == "pull_to_board" and not iss


def test_v2_catalog_is_complete():
    for c in ("dolly_3d_in", "dolly_3d_full", "pull_to_board", "whip_fly_3d", "orbit_parallax", "rack_3d_layers", "dutch_creep_3d"):
        assert c in catalog.CAM_3D or c in catalog.TRANS_3D
    assert {"sub_clean", "floating_tag", "red_thread", "doc_3d_hl"} <= set(catalog.MG)
    assert "darkroom_fog_v1" in catalog.STAGES_3D


def test_line_row_roundtrips_and_stays_short(ing):
    text = rows("s01,f_film@10|still,dolly_3d_in,hard,_,_", "s02,f_film@2630,dutch_creep_3d,hard,_,riser_short", LINE, PAYOFF)
    edit, tl, issues = lint_text(text, ing)
    assert tl is not None, [i.render() for i in issues if i.level == "E"]
    assert edit.stage_3d == "darkroom_fog_v1"
    out = dsl.emit_row(edit.shots[2])
    assert out.startswith("@f_film@44:02~3.5,line,dolly_3d_full,")
    again, _ = dsl.parse_row(9, dict(zip(["at", "vis", "cam", "cut", "mg", "sfx"], dsl.split_cells(out))))
    assert again.vis.line and again.vis.in_s == pytest.approx(2642.0)
    assert len(dsl.split_cells(out)) == 6  # token budget: one row is six short cells


# ------------------------------------------------------------------ lint: weave

def test_line_beat_cap_is_e301(ing):
    long = LINE.replace("~3.5", "~7.2")
    _, _, issues = lint_text(rows("s01,f_film@10|still,dolly_3d_in,hard,_,_", long, PAYOFF), ing)
    assert any(i.code == "E301" and "line beat" in i.msg for i in issues), [i.render() for i in issues]


def test_short_line_is_info(ing):
    _, _, issues = lint_text(rows("s01,f_film@10|still,dolly_3d_in,hard,_,_", LINE.replace("~3.5", "~1.4"), PAYOFF), ing)
    assert "I310" in codes(issues)


def test_line_without_payoff_is_w308(ing):
    _, _, issues = lint_text(rows("s01,f_film@10|still,dolly_3d_in,hard,_,_", "s02,f_film@2630|still,orbit_parallax,hard,_,_", LINE), ing)
    assert "W308" in codes(issues)
    _, _, issues = lint_text(rows("s01,f_film@10|still,dolly_3d_in,hard,_,_", LINE, PAYOFF), ing)
    assert "W308" not in codes(issues)


def test_long_narration_run_is_w312(ing):
    talk = [f"s{i:02d},f_film@{100 + 40 * i}|still,dolly_3d_in,hard,_,_" for i in range(1, 11)]  # ~33 s of narration
    _, _, issues = lint_text(rows(*talk), ing)
    assert "W312" in codes(issues)
    _, _, issues = lint_text(rows(*talk[:5], LINE, *talk[5:]), ing)  # a line beat splits the run
    assert "W312" not in codes(issues)


def test_3d_cam_on_a_colour_is_an_error(ing):
    _, _, issues = lint_text(rows("s01,black,dolly_3d_in,hard,_,_"), ing)
    assert "E002" in codes(issues)


# ------------------------------------------------------------------ stems DSP (no model)

def test_reverb_keeps_level_and_adds_a_tail():
    x = np.zeros(48000, np.float32)
    x[1000:1200] = np.sin(np.arange(200) * 0.3).astype(np.float32)
    ir = stems.room_ir()
    y = stems.reverb(x, 0.12, ir)
    assert len(y) == len(x) + len(ir) - 1
    assert abs(20 * np.log10(np.sqrt(np.mean(y[: len(x)] ** 2)) / np.sqrt(np.mean(x**2)))) < 1.5
    assert np.abs(y[5000:20000]).max() > 0  # the room rings after the dry sound stops
    assert np.abs(y[5000:20000]).max() < 0.2 * np.abs(y).max()  # ...quietly (12% wet)


def test_room_ir_decays():
    ir = stems.room_ir(rt60=0.38)
    e = lambda a, b: float(np.sum(ir[int(a * stems.SR) : int(b * stems.SR)] ** 2))
    assert e(0.012, 0.1) > 100 * e(0.35, 0.45)


# ------------------------------------------------------------------ critique metrics

def _textured(h=360, w=640, seed=0):
    rng = np.random.default_rng(seed)
    import cv2

    n = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 2.0)
    n = (n - n.min()) / (n.max() - n.min())
    return np.repeat((40 + 200 * n)[..., None], 3, 2).astype(np.uint8)


def test_flat_zoom_has_no_parallax_but_layered_motion_does():
    import cv2

    a = _textured()
    h, w = a.shape[:2]
    zoom = cv2.warpAffine(a, cv2.getRotationMatrix2D((w / 2, h / 2), 0.4, 1.03), (w, h), borderMode=cv2.BORDER_REFLECT)
    flat = critique.motion_metrics(a, zoom)
    # two depth layers moving differently: background shifts 2 px, a foreground block 9 px
    fg = _textured(seed=1)
    a2 = a.copy()
    a2[100:260, 200:440] = fg[100:260, 200:440]
    b2 = np.roll(a, 2, axis=1)
    b2[100:260, 209:449] = fg[100:260, 200:440]
    deep = critique.motion_metrics(a2, b2)
    assert flat["parallax"] < critique.PARALLAX_MIN < deep["parallax"]
    assert critique.flat_control(a2) < critique.PARALLAX_MIN
    assert deep["parallax"] / critique.flat_control(a2) > critique.LIFT_MIN


def test_layering_sees_shallow_focus():
    import cv2

    sharp = _textured(seed=2)
    assert critique.layering(sharp) < critique.LAYER_MIN
    dof = cv2.GaussianBlur(sharp, (0, 0), 6)
    dof[120:240, 220:420] = sharp[120:240, 220:420]  # one plane in focus, the rest bokeh
    assert critique.layering(dof) > critique.LAYER_MIN


def test_last_word_end_finds_the_tail():
    sr = critique.SR
    x = np.zeros(int(3 * sr), np.float32)
    t = np.arange(int(1.2 * sr)) / sr
    x[int(0.5 * sr) : int(0.5 * sr) + len(t)] = 0.3 * np.sin(2 * np.pi * 220 * t)
    x += 1e-4 * np.random.default_rng(0).standard_normal(len(x)).astype(np.float32)
    assert critique.last_word_end(x, sr) == pytest.approx(1.7, abs=0.03)


# ------------------------------------------------------------------ omni modes

def test_mode_meta_routes_and_is_honest(ing):
    edit, _, issues = lint_text(rows("s01,f_film@10|still,dolly_3d_in,hard,_,_").replace("fps: 24", "fps: 24\nmode: shorts"), ing)
    assert edit.mode == "shortform-viral" and not any(i.code == "W199" and i.field == "mode" for i in issues)  # ready since v1.5
    edit, _, issues = lint_text(rows("s01,f_film@10|still,dolly_3d_in,hard,_,_").replace("fps: 24", "fps: 24\nmode: explainer"), ing)
    assert edit.mode == "explainer-vlog" and any(i.code == "W199" and "planned" in i.msg for i in issues)
    edit, _, issues = lint_text(rows("s01,f_film@10|still,dolly_3d_in,hard,_,_").replace("fps: 24", "fps: 24\nmode: karaoke"), ing)
    assert any(i.code == "E001" and i.field == "mode" for i in issues)
    assert "mode: shortform-viral" in dsl.emit(lint_text(rows("s01,f_film@10|still,dolly_3d_in,hard,_,_").replace("fps: 24", "fps: 24\nmode: shorts"), ing)[0])


def test_board_strips_stay_inside_the_film(monkeypatch):
    from cinetoken import render
    from cinetoken.timeline import Layer, Piece, VSeg

    monkeypatch.setattr(render, "_media_dur", lambda p: 100.0)
    pc = Piece("f", "/x/film.mp4", "video", 98.0, 2.0, "bt709")
    lay = Layer(pieces=[pc], cam="dolly_3d_in", t0=0.0, shot_dur=2.0)
    tl = type("T", (), {"vsegs": [VSeg(kind="body", index=0, row=1, frames=48, layer=lay, frame_start=0)]})()
    ex = render.plan_3d_extras(tl)[0]
    assert all(0 <= s.t <= 99.0 for s in ex.strips)
