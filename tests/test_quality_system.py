"""The quality system (docs/QUALITY_SYSTEM.md): gold bands, rotation and reuse lint, flash frames,
subtitles over faces, and the stage/upload QA gate."""

from __future__ import annotations

import json
import os
import time

import numpy as np

from cinetoken import gold
from cinetoken.flash import find_flashes
from cinetoken.lint import lint_text
from cinetoken.stage import QAGateError, qa_report_for, stage_file, upload_allowed
from cinetoken.subsafe import _face_hits

HEAD = 'v: 1\nrig: docu_cold\naspect: "16:9"\npace: tight\n'


def _edit(rows: list[str], extra: str = "") -> str:
    return HEAD + extra + f"shots[{len(rows)}]{{at,vis,cam,cut,mg,sfx}}:\n" + "".join(f"  {r}\n" for r in rows)


# ---- W114 rotation / period ------------------------------------------------------------------------


def test_period_flags_a_builder_rotation_not_a_human_edit():
    cycle = ["push_slow", "pull_slow", "pan_r", "pan_l", "push_fast", "push_slow"]
    assert gold.period(cycle * 4) == 6
    human = ["push_slow", "push_slow", "pan_r", "static", "push_slow", "pull_slow", "push_fast", "push_slow",
             "pan_l", "push_slow", "static", "pull_slow", "push_slow", "pan_r", "push_slow", "push_fast", "static", "pull_slow"]
    assert gold.period(human) is None
    assert gold.period(["push_slow"] * 20) is None  # monotony is another problem, not rotation


def test_w114_fires_on_rotated_cams(ingest):
    cams = ["push_slow", "pan_r", "pull_slow"] * 4
    rows = [f"s{i + 1:03d},b_city@{(i % 3) * 4 + 0.5:.1f},{cams[i]},hard,_,_" for i in range(10)]
    _, _, issues = lint_text(_edit(rows), ingest)
    assert "W114" in [i.code for i in issues]


# ---- W116 reused footage -----------------------------------------------------------------------------


def test_w116_flags_the_same_footage_shown_twice(ingest):
    rows = ["s001,b_city@1.0,static,hard,_,_", "s002,talk,static,hard,_,_", "s003,b_city@1.0,static,hard,_,_"] + \
           [f"s{i:03d},talk,static,hard,_,_" for i in range(4, 11)]
    _, tl, issues = lint_text(_edit(rows), ingest)
    w = [i for i in issues if i.code == "W116"]
    assert w and "b_city" in w[0].msg
    assert gold.reused_footage(tl)


# ---- G1 gold bands -----------------------------------------------------------------------------------


def test_gold_passes_itself_and_catches_drift(ingest):
    good = [f"s{i:03d},b_city@{(i % 3) * 4 + 0.2:.1f},{c},hard,_,_" for i, c in
            zip(range(1, 11), ["push_slow", "static", "pan_r", "push_slow", "pull_slow", "static", "push_fast", "pan_l", "static", "push_slow"])]
    e, tl, _ = lint_text(_edit(good), ingest)
    prof = gold.make_profile("t", "gold.cine", e, tl)
    own = gold.check(e, tl, prof)
    # a gold fails itself only where it breaks a house rule (this fixture is all narration: VO 100% > 80%)
    assert [line.split()[0] for line in own.lines[1:]] == ["vo_share"]
    prof["bands"]["vo_share"] = [0.0, 1.0]
    assert gold.check(e, tl, prof).ok
    prof["bands"]["marks_per_min"] = [5.0, 999]  # a cut with no cards or sfx is the "PPT" failure
    c = gold.check(e, tl, prof)
    assert not c.ok and any("marks_per_min" in line for line in c.lines)


def test_gold_bands_are_capped_by_house_rules():
    g = {"asl_s": 3.0, "short_shot_share": 0.0, "vo_share": 0.95, "line_every_s": 60.0, "max_narration_run_s": 60.0,
         "fx_ratio": 0.2, "fx_kinds": 5, "marks_per_min": 6.0, "cards_per_min": 0.5, "reused_s": 0.0}
    b = gold.bands(g)
    assert b["vo_share"][1] <= 0.80
    assert b["line_every_s"][1] <= 30.0 and b["max_narration_run_s"][1] <= 30.0


def test_gold_meta_key_round_trips(ingest):
    e, _, issues = lint_text(_edit(["s001-s010,talk,static,hard,_,_"], extra="gold: shade_on\n"), ingest)
    assert e.gold == "shade_on" and not [i for i in issues if i.level == "E"]
    from cinetoken.dsl import emit

    assert "gold: shade_on" in emit(e)


# ---- V1 flash frames ---------------------------------------------------------------------------------


def _frames(*parts):
    return np.stack([p for part in parts for p in part])


def test_flash_detector_cases():
    rng = np.random.default_rng(1)
    A, B, C = (rng.uniform(0, 255, (18, 32, 3)).astype(np.float32) for _ in range(3))
    O = np.zeros((18, 32, 3), np.float32)
    O[..., 0], O[..., 1] = 230, 120  # the orange distributor plate
    assert find_flashes(_frames([A] * 10, [B] * 10)) == []  # a plain cut
    assert find_flashes(_frames([A] * 10, [O] * 3, [B] * 10)) == [(10, 3, "card")]
    assert find_flashes(_frames([A] * 10, [C] * 4, [B] * 10)) == [(10, 4, "micro")]
    assert find_flashes(_frames([A] * 10, [C] * 2, [A] * 10)) == []  # muzzle flash in the source
    assert find_flashes(_frames([A] * 10, [O] * 3, [B] * 10), allowed=[(8, 14)]) == []  # an effect transition
    # a card graphic may flash in, but a logo plate leaking at that moment is still caught
    assert find_flashes(_frames([A] * 10, [C] * 4, [B] * 10), allowed_micro=[(8, 14)]) == []
    assert find_flashes(_frames([A] * 10, [O] * 3, [B] * 10), allowed_micro=[(8, 14)]) == [(10, 3, "card")]


# ---- C5 subtitles on faces ---------------------------------------------------------------------------


def test_subtitle_band_over_a_face_is_flagged():
    band, text_x = (0.80, 0.90), (0.1, 0.9)
    chin_under_text = [[0.40, 0.58, 0.20, 0.30, 0.95, 0.9]]  # face 0.58-0.88: band covers its lower 27%
    face_up_high = [[0.40, 0.20, 0.20, 0.30, 0.95, 0.9]]
    off_to_the_side = [[0.92, 0.60, 0.07, 0.25, 0.95, 0.9]]
    assert _face_hits(chin_under_text, band, text_x)
    assert not _face_hits(face_up_high, band, text_x)
    assert not _face_hits(off_to_the_side, band, text_x)
    assert not _face_hits([[0.40, 0.55, 0.20, 0.30, 0.3, 0.1]], band, text_x)  # low-confidence detection


# ---- stage / upload gate -----------------------------------------------------------------------------


def _render(tmp_path, verdict: str | None, name: str = "film.final.mp4"):
    r = tmp_path / "proj" / "renders"
    (r / "qa").mkdir(parents=True)
    v = r / name
    v.write_bytes(b"\0" * 1000)
    if verdict:
        time.sleep(0.01)
        (r / "qa" / "film.json").write_text(json.dumps({"edit": "film.cine", "video": str(v), "verdict": verdict,
                                                         "checks": [{"code": "T1", "ok": verdict == "PASS", "lines": []}]}))
    return v


def test_report_path_follows_render_naming(tmp_path):
    assert qa_report_for(tmp_path / "renders" / "film.final.mp4").name == "film.json"
    assert qa_report_for(tmp_path / "renders" / "final.mp4").name == "edit.json"


def test_stage_refuses_without_pass(tmp_path):
    for verdict in (None, "FAIL"):
        v = _render(tmp_path / (verdict or "none"), verdict)
        try:
            stage_file(v, tmp_path / "out" / v.name)
            raise AssertionError("staged a video without QA PASS")
        except QAGateError:
            pass


def test_stage_refuses_a_video_edited_after_qa(tmp_path):
    v = _render(tmp_path, "PASS")
    past = time.time() - 60
    os.utime(qa_report_for(v), (past, past))
    try:
        stage_file(v, tmp_path / "out" / v.name)
        raise AssertionError("staged a stale QA")
    except QAGateError as e:
        assert "after QA" in str(e)


def test_stage_writes_sidecar_and_upload_checks_it(tmp_path):
    v = _render(tmp_path, "PASS")
    dst = tmp_path / "READY" / v.name
    stage_file(v, dst)
    assert upload_allowed(dst) == (True, "PASS")
    dst.write_bytes(b"\0" * 999)  # replaced after QA
    assert not upload_allowed(dst)[0]
    bare = tmp_path / "READY" / "other.mp4"
    bare.write_bytes(b"x")
    assert not upload_allowed(bare)[0]


def test_stage_lets_non_video_through(tmp_path):
    src = tmp_path / "thumb.png"
    src.write_bytes(b"png")
    stage_file(src, tmp_path / "READY" / "thumb.png")
    assert (tmp_path / "READY" / "thumb.png").exists()


# ---- W117 two voices at once -------------------------------------------------------------------------


def test_w117_flags_narration_over_a_film_quote(ingest):
    from cinetoken.model import Media

    ingest.media.append(Media(id="f_film", kind="film", path="/m/film.mp4", fingerprint="1:5", dur=600.0, has_video=True,
                              has_audio=True, width=1920, height=1080, fps=24))
    over = _edit(["s001,f_film@10,static,hard,_,_", "s002,f_film@40|quote:1.5,static,hard,_,_", "s003-s010,f_film@100,static,hard,_,_"],
                 extra="guard: off\n")
    _, _, issues = lint_text(over, ingest)
    assert "W117" in [i.code for i in issues]
    clean = _edit(["s001,f_film@10,static,hard,_,_", "s002,f_film@40,static,hard,_,_", "@f_film@50~2.0,line,static,hard,_,_",
                   "s003-s010,f_film@100,static,hard,_,_"], extra="guard: off\n")
    _, _, issues = lint_text(clean, ingest)
    assert "W117" not in [i.code for i in issues]


# ---- master: limiter ceiling follows the measured AAC overshoot ---------------------------------------


def test_master_lowers_ceiling_only_by_measured_overshoot(monkeypatch, tmp_path):
    from cinetoken import audio

    calls = []
    monkeypatch.setattr(audio.ffmpeg, "loudness", lambda p: {"I": -14.0, "TP": -1.8})
    monkeypatch.setattr(audio.ffmpeg, "run", lambda args: calls.append(args))
    tps = iter([-0.4, -1.3])  # first encode overshoots to -0.4 dBTP, second lands under -1
    monkeypatch.setattr(audio, "aac_true_peak", lambda p: next(tps))
    res = audio.master(tmp_path / "pre.wav", tmp_path / "out.wav")
    assert res["ceiling_db"] == round(audio.LIMIT_DBFS - (-0.4 - audio.TP_MAX) - 0.2, 2)  # -1.7 - 0.6 - 0.2 = -2.5
    assert res["TP_aac"] == -1.3


def test_master_keeps_first_ceiling_when_aac_is_clean(monkeypatch, tmp_path):
    from cinetoken import audio

    monkeypatch.setattr(audio.ffmpeg, "loudness", lambda p: {"I": -14.0, "TP": -2.0})
    monkeypatch.setattr(audio.ffmpeg, "run", lambda args: None)
    monkeypatch.setattr(audio, "aac_true_peak", lambda p: -2.0)
    assert audio.master(tmp_path / "pre.wav", tmp_path / "out.wav")["ceiling_db"] == audio.LIMIT_DBFS
