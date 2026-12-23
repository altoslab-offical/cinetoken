from __future__ import annotations

import math

import numpy as np
import pytest

from cinetoken import camera, catalog
from cinetoken.lut import apply_grade, lattice
from cinetoken.rigs import RIGS, Grade


def ev(expr: str, t: float) -> float:
    # eval is safe here: the input is our own constant preset strings from camera.py,
    # evaluated with no builtins, so the test checks the exact math FFmpeg will run.
    ns = {"clip": lambda x, a, b: min(max(x, a), b), "pow": pow, "cos": math.cos, "sin": math.sin, "exp": math.exp, "PI": math.pi, "max": max, "min": min, "abs": abs, "lt": lambda a, b: float(a < b), "t": t}
    return eval(expr, {"__builtins__": {}}, ns)


def bezier_y(x: float, x1=0.22, y1=1.0, x2=0.36, y2=1.0) -> float:
    def bx(s):
        return 3 * (1 - s) ** 2 * s * x1 + 3 * (1 - s) * s**2 * x2 + s**3

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bx(mid) < x else (lo, mid)
    s = (lo + hi) / 2
    return 3 * (1 - s) ** 2 * s * y1 + 3 * (1 - s) * s**2 * y2 + s**3


def test_quint_out_approximates_brief_bezier():
    err = max(abs((1 - (1 - x) ** 5) - bezier_y(x)) for x in np.linspace(0, 1, 201))
    assert err < 0.04, err


@pytest.mark.parametrize("cam", [c for c, (st, _) in catalog.CAM.items() if c != "auto"])
@pytest.mark.parametrize("dur", [0.7, 3.0, 9.0])
def test_camera_stays_inside_frame(cam, dur):
    z, cx, cy = camera.exprs(cam, dur)
    for t in np.linspace(0, dur, 61):
        assert ev(z, t) >= 1.0 - 1e-9
        if cam in catalog.CAM_MODS:  # a modifier alone (shake) may push past the margin; the crop clips it
            continue
        assert -1e-9 <= ev(cx, t) <= 1 + 1e-9 and -1e-9 <= ev(cy, t) <= 1 + 1e-9


def test_crop_always_clips_the_window():
    fc = camera.filter_chain("pan_r+shake_hit", 2.0, 1920, 1080)
    assert "clip(" in fc and "eval=frame" in fc


def test_moves_are_smooth_and_land():
    z, _, _ = camera.exprs("push_slow", 4.0)
    vals = [ev(z, t) for t in np.linspace(0, 4.0, 121)]
    assert vals[0] == pytest.approx(1.0) and vals[-1] == pytest.approx(1.07)
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))  # monotonic, no bounce
    z, _, _ = camera.exprs("push_fast", 4.0)  # expo punch lands within 0.9 s, then holds
    assert ev(z, 0.9) == pytest.approx(1.15, abs=2e-3) and ev(z, 3.9) == pytest.approx(ev(z, 0.9))
    z, _, _ = camera.exprs("push_slow", 4.0, t0=-0.5)  # transition head holds the start pose
    assert ev(z, 0.0) == pytest.approx(1.0)


def test_old_codes_are_aliases_only():
    from cinetoken import dsl

    assert dsl.parse_cam("push.s")[0] == "push_slow" and dsl.parse_cam("matte_frame+push.f")[0] == "matte+push_fast"


def test_static_is_a_no_op_filter():
    assert camera.filter_chain("static", 3.0, 1920, 1080) == ""


def test_animated_camera_is_subpixel_smooth():
    import subprocess

    fc = camera.filter_chain("push_slow", 2.0, 1080, 730)
    assert "format=yuv444p" in fc and "exact=1" in fc and "format=yuv420p" in fc
    edge_fc = camera.filter_chain("push_fast", 0.9, 600, 200)
    cmd = [
        "ffmpeg", "-v", "error", "-f", "lavfi",
        "-i", "color=black:s=600x200:r=60:d=0.4,drawbox=x=360:y=0:w=240:h=200:c=white:t=fill",
        "-vf", edge_fc, "-frames:v", "15", "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    arr = np.frombuffer(raw, np.uint8).reshape(15, 200, 600).astype(float)
    xs = np.array([arr[k, 100].sum() / 255.0 for k in range(15)])
    deltas = np.abs(np.diff(xs))
    assert (deltas < 0.05).sum() == 0, deltas


@pytest.mark.parametrize("cam,at,want", [
    ("push_fast", (320, 162), (320, 162)),  # centred push (0.45 of the height) leaves its anchor in place
    ("zoom_to:0.3:0.3:2", (192, 108), (320, 180)),  # aimed zooms bring their target to the middle
])
def test_animated_zoom_stays_on_target(cam, at, want):
    """Same landing point on every FFmpeg version (crop's iw/ih go stale before 9.0)."""
    import subprocess

    x, y = at
    src = f"color=black:s=640x360:r=30:d=1,drawbox=x={x - 6}:y={y - 6}:w=12:h=12:c=white:t=fill"
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", src, "-vf", camera.filter_chain(cam, 1.0, 640, 360),
           "-frames:v", "30", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    last = np.frombuffer(raw, np.uint8).reshape(-1, 360, 640)[-1]
    ys, xs = np.nonzero(last > 128)
    assert xs.mean() + 0.5 == pytest.approx(want[0], abs=2) and ys.mean() + 0.5 == pytest.approx(want[1], abs=2)


@pytest.mark.parametrize("cam,redo", [("push_slow", True), ("push_face:0.6:0.4", True), ("static", False), ("punch_130", False), ("pan_r", False)])
def test_only_animated_zooms_leave_the_old_segment_cache(cam, redo, monkeypatch):
    from cinetoken import render
    from cinetoken.rigs import get_rig
    from cinetoken.timeline import Layer, VSeg

    seen = {}
    real = render.json.dumps
    monkeypatch.setattr(render.json, "dumps", lambda o, **k: seen.update(o) or real(o, **k))
    seg = VSeg(index=0, row=0, frame_start=0, frames=30, layer=Layer(pieces=[], cam=cam, t0=0.0, shot_dur=1.0))
    render.seg_key(seg, render.Settings("final", 640, 360, 30, "x264", "tetrahedral"), get_rig("studio_clean"), {})
    assert ("zoom" in seen["layer"]) is redo


def test_identity_rig_is_exact():
    lat = lattice(9)
    assert np.allclose(apply_grade(lat, Grade()), lat)


@pytest.mark.parametrize("rig", [r for r in RIGS if r != "identity"])
def test_grades_keep_gray_ramp_monotonic_and_in_range(rig):
    ramp = np.repeat(np.linspace(0, 1, 256)[:, None], 3, axis=1)
    out = apply_grade(ramp, RIGS[rig].grade)
    luma = out @ np.array([0.2126, 0.7152, 0.0722])
    assert np.all(np.diff(luma) >= -1e-9)
    assert out.min() >= 0 and out.max() <= 1
