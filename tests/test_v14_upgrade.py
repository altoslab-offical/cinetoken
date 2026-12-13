"""v1.4 (2026-12-09): defects block / style advises, machine job slots, ct review, time effects,
short-form transitions + graphics + sfx, N1 variety."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np
import pytest

from cinetoken import catalog, fx, jobs, timefx
from cinetoken.critique import Check, style_score, verdict


# ---------------------------------------------------------------- QA layers

def test_style_misses_advise_and_defects_fail():
    style_miss = Check("G1", "gold bands", False, ["ASL 5.1s"])
    defect = Check("V1", "no flash frames", False, ["0:18 3f card"])
    ok = Check("T1", "tech master", True, ["ok"])
    assert verdict([ok, style_miss]) == "PASS"
    assert verdict([ok, style_miss, defect]) == "FAIL"
    assert style_miss.render().startswith("ADVISE G1") and defect.render().startswith("FAIL V1")
    assert style_score([ok, style_miss, Check("C1", "weave", True)]) == "1/2"


def test_qa_compact_prints_style_score():
    from cinetoken.qa import compact

    out = compact([Check("T1", "tech", True, ["x"]), Check("R1", "opening", False, ["slow"])])
    assert "ADVISE R1" in out and "verdict: PASS" in out and "style 0/1" in out


def test_stage_lists_only_defects_as_failed(tmp_path):
    import json

    from cinetoken.stage import qa_verdict

    v = tmp_path / "renders" / "x.final.mp4"
    v.parent.mkdir()
    v.write_bytes(b"0")
    (v.parent / "qa").mkdir()
    (v.parent / "qa" / "x.json").write_text(json.dumps({"verdict": "FAIL", "video": str(v), "checks": [
        {"code": "G1", "ok": False, "style": True}, {"code": "C5", "ok": False, "style": False}]}))
    ok, why, _ = qa_verdict(v)
    assert not ok and "C5" in why and "G1" not in why


# ---------------------------------------------------------------- machine slots + workers

def test_workers_follow_free_memory(monkeypatch):
    monkeypatch.delenv("CINETOKEN_WORKERS", raising=False)
    assert jobs.workers(1.0) == 1
    assert jobs.workers(3.0) == 2
    assert jobs.workers(64.0) == max(1, min(jobs.MAX_WORKERS, (os.cpu_count() or 4) // 2))
    monkeypatch.setenv("CINETOKEN_WORKERS", "5")
    assert jobs.workers(0.5) == 5


def test_heavy_queues_a_second_process_and_is_reentrant(tmp_path, monkeypatch):
    monkeypatch.setenv("CINETOKEN_HOME", str(tmp_path))
    code = ("import time\nfrom cinetoken import jobs\n"
            "with jobs.heavy('child', log=lambda m: None):\n print('in', flush=True); time.sleep(1.5)")
    child = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, env={**os.environ})
    assert child.stdout.readline().strip() == "in"
    t0, msgs = time.time(), []
    with jobs.heavy("parent", log=msgs.append, poll=0.1):
        with jobs.heavy("nested", log=msgs.append):  # same process: no second wait
            pass
    child.wait()
    assert time.time() - t0 >= 0.8
    # the waiting message names the holder (on Windows this read used to fail on the locked file)
    assert any("waiting for another ct job" in m and " child " in m for m in msgs), msgs


# ---------------------------------------------------------------- time effects

@pytest.mark.parametrize("code", sorted(timefx.RAMPS))
def test_ramps_keep_mean_speed_one(code):
    d = 2.4
    assert abs(timefx.src_time(code, d, d) - d) < 1e-9
    assert abs(sum(f * v for f, v in timefx.profile(code)) - 1.0) < 1e-9


def _eval_setpts(expr: str, T: float) -> float:
    # eval of an expression this package generated (digits, T, if/lt): test-only, no outside input
    py = expr.replace("if(", "_if(").replace("lt(", "_lt(")
    return eval(py, {"_if": lambda c, a, b: a if c else b, "_lt": lambda a, b: a < b, "T": T})


@pytest.mark.parametrize("code", sorted(timefx.RAMPS))
def test_setpts_inverts_the_ramp_for_any_window(code):
    d = 3.0
    for t0 in (0.0, 1.1, 2.2):
        expr = timefx.setpts_expr(code, d, t0)
        base = timefx.src_time(code, d, t0)
        for out_t in np.linspace(0, d - t0 - 1e-3, 9):
            src_t = timefx.src_time(code, d, t0 + out_t) - base
            assert abs(_eval_setpts(expr, src_t) - out_t) < 1e-6


def _video_media():
    from cinetoken.model import Media

    return Media(id="clip", kind="film", path="/x/clip.mp4", fingerprint="1:1", dur=60.0, has_video=True, has_audio=True, width=1920, height=1080, fps=24.0)


def test_freeze_and_ramp_pieces():
    from cinetoken.timeline import Content, _pieces

    c = Content("video", _video_media(), 10.0, 30.0)
    frozen = _pieces(c, [], 10.0, 12.0, 10.0, 2.0, "freeze_2s+bw")
    assert [p.kind for p in frozen] == ["still"] and frozen[0].src_in == 30.0
    half = _pieces(c, [], 10.0, 12.0, 10.0, 2.0, "freeze_end")
    assert [p.kind for p in half] == ["video", "still"] and abs(half[1].src_in - 30.9) < 1e-9
    assert abs(sum(p.span for p in half) - 2.0) < 1e-9
    a = _pieces(c, [], 10.0, 11.0, 10.0, 2.0, "ramp_spike")[0]
    b = _pieces(c, [], 11.0, 12.0, 10.0, 2.0, "ramp_spike")[0]
    assert a.ramp == "ramp_spike" and a.dur == 1.0 and abs(a.src_in + a.src_dur - b.src_in) < 1e-9
    assert abs(a.src_dur + b.src_dur - 2.0) < 1e-9


def test_look_mods_run_after_the_grade():
    from cinetoken import camera

    assert "hue=s=0" not in camera.filter_chain("push_slow+bw", 3.0, 1080, 1920)
    assert "hue=s=0" in camera.look_chain("push_slow+bw", 1080)
    assert camera.look_chain("push_slow", 1080) == ""


# ---------------------------------------------------------------- library completeness

def test_every_catalog_code_renders():
    from cinetoken.mg import COMPONENTS
    from cinetoken.synth import SFX_GEN

    assert all(t in fx.TRANSITIONS and t in catalog.TRANS_DUR for t in catalog.TRANSITIONS)
    assert all(k in COMPONENTS for k, (st, _) in catalog.MG.items() if st == "ok" and k not in catalog.MG_3D)
    assert all(k in SFX_GEN for k, (st, _) in catalog.SFX.items() if st == "ok")


@pytest.mark.parametrize("name", ["slide_up", "zoom_spin", "pixelize", "ripple", "circle_open", "shake_flash", "blink_white", "film_roll"])
def test_new_transitions_go_from_a_to_b(name):
    rng = np.random.default_rng(3)
    A = rng.integers(0, 255, (24, 96, 54, 3), dtype=np.uint8)
    B = rng.integers(0, 255, (24, 96, 54, 3), dtype=np.uint8)
    out = fx.run(name, A, B, seed=1)
    assert out.shape == A.shape and out.dtype == np.uint8
    first, last = out[0].astype(float), out[-1].astype(float)
    assert np.abs(first - A[0]).mean() < np.abs(first - B[0]).mean()
    assert np.abs(last - B[-1]).mean() < np.abs(last - A[-1]).mean()


# ---------------------------------------------------------------- N1 variety

def test_variety_advises_on_a_repeated_set(tmp_path, monkeypatch):
    from cinetoken.dsl import parse
    from cinetoken.novelty import n1_variety, record

    monkeypatch.setenv("CINETOKEN_HOME", str(tmp_path))
    text = ("v: 1\nrig: streamer_comedy\nshots[2]{at,vis,cam,cut,mg,sfx}:\n"
            "  _~2,black,punch_130+shake_hit,hard,word_pop:\"BRO\",vine_boom\n"
            "  _~2,black,ramp_slowmo,zoom_spin,emoji_pop:\"💀\",record_scratch\n")
    edit, issues = parse(text)
    assert edit is not None, issues
    assert n1_variety(edit, tmp_path / "a.cine").ok  # nothing on record yet
    for name in ("a", "b", "c"):
        record(edit, tmp_path / f"{name}.cine")
    c = n1_variety(edit, tmp_path / "d.cine")
    assert not c.ok and c.style and "100%" in c.lines[0] and "unused options" in c.lines[-1]


# ---------------------------------------------------------------- ct review

def test_review_reads_a_video_as_text_and_one_sheet(tmp_path):
    from cinetoken import ffmpeg
    from cinetoken.review import review

    v = tmp_path / "v.mp4"
    ffmpeg.run(["-f", "lavfi", "-i", "color=c=red:s=320x180:r=30:d=1", "-f", "lavfi", "-i", "color=c=blue:s=320x180:r=30:d=1",
                "-f", "lavfi", "-i", "sine=f=440:d=2", "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]", "-map", "2:a",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(v)])
    text, sheet = review(v, tmp_path / "review")
    assert "shots: 2" in text and "LUFS" in text and sheet.exists() and sheet.stat().st_size < 1_000_000
