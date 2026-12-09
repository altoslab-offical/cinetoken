"""v1.5 (2026-12-09): benchmark vs reference creators (ct bench, QA B1), word-pop captions, face moves, facecam
stack, webtoon scroll + panels, product cut-out + commerce graphics, beat snap, voice denoise, ct hype."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from test_camera_lut import ev  # noqa: E402

from cinetoken import beats, bench, camera, catalog, dsl, stills  # noqa: E402


# ---------------------------------------------------------------- DSL

def test_parse_cam_keeps_look_mods_facecam_and_zoom_to():
    assert dsl.parse_cam("push_slow+grain+teal_orange")[0] == "push_slow+grain+teal_orange"
    assert dsl.parse_cam("facecam+pop_color")[0] == "static+facecam+pop_color"
    assert dsl.parse_cam("zoom_to:0.6:0.3:2+sepia")[0] == "zoom_to:0.6:0.3:2+sepia"
    assert dsl.parse_cam("matte+push_slow+vhs")[0] == "matte+push_slow+vhs"
    cam, iss = dsl.parse_cam("zoom_to:1.4:0.2")
    assert cam is None and iss[0].code == "E001"


def test_bench_and_denoise_headers_roundtrip():
    text = 'v: 1\naspect: "9:16"\nburn_subs: pop\ndenoise: on\nbench: mrbeast_shorts\nshots[1]{at,vis,cam,cut,mg,sfx}:\n  _~2,black,static,hard,_,_\n'
    edit, issues = dsl.parse(text)
    assert not [i for i in issues if i.level == "E"]
    assert edit.denoise and edit.bench == "mrbeast_shorts" and edit.burn_subs == "pop"
    out = dsl.fmt(text)
    assert "denoise: on" in out and "bench: mrbeast_shorts" in out


def test_new_codes_are_in_the_catalog():
    for c in ("punch_face", "push_face", "zoom_to", "scroll_down", "scroll_up", "facecam", "grain", "teal_orange", "neon"):
        assert catalog.CAM[c][0] == "ok", c
    from cinetoken.mg import COMPONENTS

    for m in ("price_tag", "star_rating", "pros_cons", "buy_cta", "compare_vs", "speed_lines", "impact_burst"):
        assert catalog.MG[m][0] == "ok" and m in COMPONENTS, m


# ---------------------------------------------------------------- camera

@pytest.mark.parametrize("cam", ["zoom_to:0.9:0.1:2.2", "zoom_to:0.0:1.0", "push_face:0.95:0.05", "punch_face:0.02:0.98", "push_face"])
def test_aimed_moves_stay_inside_the_frame(cam):
    z, cx, cy = camera.exprs(cam, 2.0)
    for t in np.linspace(0, 2.0, 21):
        assert ev(z, t) >= 1.0 - 1e-9
        assert -1e-9 <= ev(cx, t) <= 1 + 1e-9 and -1e-9 <= ev(cy, t) <= 1 + 1e-9


def test_zoom_to_lands_on_its_point():
    z, cx, cy = camera.exprs("zoom_to:0.7:0.4:2", 1.0)
    zz = ev(z, 1.0)
    # the crop window's centre, in 0-1 of the unzoomed frame
    centre_x = (ev(cx, 1.0) * (zz - 1) + 0.5) / zz
    centre_y = (ev(cy, 1.0) * (zz - 1) + 0.5) / zz
    assert abs(zz - 2) < 1e-6 and abs(centre_x - 0.7) < 1e-3 and abs(centre_y - 0.4) < 1e-3


def test_look_chain_builds_every_new_look():
    for m in ("grain", "light_leak", "teal_orange", "bleach", "night_vision", "sepia", "neon"):
        assert camera.look_chain(f"static+{m}", 1080), m


# ---------------------------------------------------------------- beats

def _wav(path: Path, x: np.ndarray, sr: int) -> None:
    import wave

    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def _clicks(bpm: float, seconds: float, sr: int = 22050) -> np.ndarray:
    x = np.zeros(int(seconds * sr), np.float32)
    for t in np.arange(0.25, seconds, 60 / bpm):
        i = int(t * sr)
        x[i: i + 400] += np.hanning(400).astype(np.float32) * np.sin(np.arange(400) * 0.9).astype(np.float32)
    return x


def test_beat_grid_finds_tempo(tmp_path):
    p = tmp_path / "clicks.wav"
    _wav(p, _clicks(120, 12), 22050)
    b = beats.beat_times(p, 12)
    assert len(b) > 15 and abs(np.median(np.diff(b)) - 0.5) < 0.03


def test_snap_moves_cuts_within_window_and_keeps_fixed_ones():
    fps, b = 30, [k * 0.5 for k in range(40)]
    F = [0, 44, 76, 100, 160, 300]  # 1.467 s -> 1.5, 2.533 -> 2.5, 3.333 (too far), 5.333 (too far)
    out, moved = beats.snap_cuts(F, b, fps, fixed={2})
    assert out[1] == 45 and out[2] == 76 and out[3] == 100 and moved == 1
    out2, _ = beats.snap_cuts([0, 44, 46, 300], b, fps)
    assert out2[1] == 44  # snapping would leave a 1-frame shot


# ---------------------------------------------------------------- bench

def test_active_region_drops_a_static_template():
    rng = np.random.default_rng(1)
    f = np.full((60, 18, 32, 3), 200, np.uint8)
    f[:, :, 11:21] = rng.integers(0, 255, (60, 18, 10, 3), dtype=np.uint8)  # live 9:16 window in a fixed frame
    c = bench.active_region(f)
    assert c.shape[2] <= 12 and c.shape[1] == 18


def test_compare_uses_floor_ceiling_and_band():
    prof = {"name": "x", "metrics": {"cuts_per_min": {"min": 20, "max": 30, "mean": 25}, "asl": {"min": 2, "max": 3, "mean": 2.5},
                                      "lufs": {"min": -15, "max": -13, "mean": -14}}}
    rows = {k: ok for k, _, _, _, ok in bench.compare({"cuts_per_min": 40, "asl": 4.0, "lufs": -14.2}, prof)}
    assert rows == {"cuts_per_min": True, "asl": False}  # loudness is shown, never scored (masters differ)


def test_measure_counts_cuts_on_a_synthetic_video(tmp_path):
    v = tmp_path / "cuts.mp4"
    colors = ["red", "blue", "green", "white", "black", "yellow"]
    parts = "".join(f"color=c={c}:s=320x180:r=30:d=1.5[v{k}];" for k, c in enumerate(colors))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-filter_complex",
                    parts + "".join(f"[v{k}]" for k in range(len(colors))) + f"concat=n={len(colors)}:v=1:a=0[v]",
                    "-map", "[v]", "-map", "0:a", "-t", "9", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(v)], check=True)
    m = bench.measure(v)
    assert 4 <= m["cuts_per_min"] * m["duration"] / 60 <= 6
    assert abs(m["asl"] - 1.5) < 0.3


# ---------------------------------------------------------------- stills

def test_slice_strip_splits_at_white_gutters(tmp_path):
    rng = np.random.default_rng(2)
    W = 400
    rows = [np.full((40, W, 3), 255, np.uint8)]
    for h in (300, 500, 220):
        rows += [rng.integers(0, 255, (h, W, 3), dtype=np.uint8), np.full((40, W, 3), 255, np.uint8)]
    p = tmp_path / "strip.png"
    Image.fromarray(np.vstack(rows)).save(p)
    assert [b - a for a, b in stills.slice_strip(p)] == [300, 500, 220]
    out = stills.panels(p, tmp_path / "panels")
    assert len(out) == 3 and all(x[0].exists() for x in out)


def test_white_key_and_card(tmp_path):
    im = Image.new("RGB", (300, 300), "white")
    im.paste((30, 90, 200), (100, 80, 200, 220))
    cut = stills.white_key(im)
    a = np.asarray(cut.getchannel("A"))
    assert a[5, 5] == 0 and a[150, 150] == 255
    card = stills.card(cut, (540, 960))
    assert card.size == (540, 960)


# ---------------------------------------------------------------- captions + hype

def test_pop_entries_follow_words(tmp_path):
    from cinetoken.captions import _pop_entries

    L = {"band_h": 220, "ml": 60, "mr": 60, "fs": 80, "stroke_w": 8}
    entries = _pop_entries([(0.5, 2.0, "HE ATE EVERYTHING"), (2.2, 3.0, "WOW")], tmp_path, L, 1080, 30)
    total = sum(d for _, d in entries)
    assert abs(total - 3.0) < 0.05
    assert all(p.exists() for p, _ in entries)


def test_hype_ranks_the_loud_burst_first(tmp_path):
    from cinetoken.hype import hype

    sr = 16000
    rng = np.random.default_rng(3)
    x = rng.normal(0, 0.02, sr * 120).astype(np.float32)
    x[sr * 70: sr * 78] = rng.normal(0, 0.5, sr * 8)
    p = tmp_path / "stream.wav"
    _wav(p, x, sr)
    top = hype(p, top=3, length=10)
    assert top[0]["start"] <= 75 <= top[0]["end"]
