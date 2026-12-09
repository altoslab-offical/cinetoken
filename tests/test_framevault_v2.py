"""Tests for FrameVault v2 upgrades: cinema_box, ASS burn_subs, fixed transitions, and film-school lint."""

from __future__ import annotations

import numpy as np

from cinetoken import captions, dsl, fx, lint
from cinetoken.model import Ingest, Media, Sentence
from cinetoken.reframe import reframe_vertical
from cinetoken.render import Settings, _box_layout, concat, render_video, settings_for
from cinetoken.rigs import get_rig
from cinetoken.timeline import compile_timeline


def test_burn_subs_meta_roundtrip(ingest):
    src = (
        "v: 1\n"
        'title: "Test"\n'
        "rig: framevault_essay_v2\n"
        'aspect: "16:9"\n'
        "fps: 24\n"
        "pace: tight\n"
        "guard: strict\n"
        "burn_subs: cinema\n"
        "drop[8]: s003,s004,s005,s006,s007,s008,s009,s010\n"
        "shots[2]{at,vis,cam,cut,mg,sfx}:\n"
        "  s001,talk,push_slow,hard,_,_\n"
        "  s002,b_city,pull_slow,hard,_,_\n"
    )
    edit, issues = dsl.parse(src)
    assert not [i for i in issues if i.level == "E"], issues
    assert edit.burn_subs == "cinema"
    assert "burn_subs: cinema\n" in dsl.emit(edit)


def test_ass_generation_and_overlay_suppression(ingest):
    src = (
        "v: 1\n"
        "rig: framevault_trailer_short\n"
        'aspect: "9:16"\n'
        "fps: 30\n"
        "burn_subs: trailer\n"
        "drop[5]: s006,s007,s008,s009,s010\n"
        "shots[5]{at,vis,cam,cut,mg,sfx}:\n"
        '  s001,b_city,cinema_box+push_fast,hard,hook_title:"THE TRAP|2014",hit_sub\n'
        "  s002,b_city.2,cinema_box+push_slow,hard,_,_\n"
        '  s003,b_city+b_city.2,static,hard,motif_compare:"ACT I|ACT V|CALLBACK",_\n'
        '  s004,b_city,push_slow,hard,lower_third:"Director|2014",_\n'
        '  s005,black,static,hard,cta_minimal:"Watch full breakdown",_\n'
    )
    edit, tl, issues = lint.lint_text(src, ingest)
    assert not [i for i in issues if i.level == "E"], issues
    out_trailer = captions.ass(edit, tl, ingest, "trailer", 1080, 1920)
    assert "PlayResX: 1080" in out_trailer and "PlayResY: 1920" in out_trailer
    assert "MarginV" in out_trailer
    dlg_lines = [ln for ln in out_trailer.splitlines() if ln.startswith("Dialogue:")]
    assert len(dlg_lines) == 1  # suppressed by hook_title, motif_compare, lower_third, cta_minimal
    out_cinema = captions.ass(edit, tl, ingest, "cinema", 1920, 1080)
    assert "&H00EAF1F4" in out_cinema
    assert len([ln for ln in out_cinema.splitlines() if ln.startswith("Dialogue:")]) == 1


def test_cinema_box_geometry_and_reframe_skip(tmp_path):
    clip = tmp_path / "widescreen.mp4"
    clip.write_bytes(b"")
    ing = Ingest(
        media=[Media(id="f_wide", kind="film", path=str(clip), fingerprint="1", dur=10.0, has_video=True, has_audio=False, width=1920, height=1080, fps=24.0)],
        sentences=[Sentence(id="s01", src="vo", start=0.0, end=2.0, text="Test line.")],
    )
    src = (
        "v: 1\n"
        "rig: framevault_trailer_short\n"
        'aspect: "9:16"\n'
        "fps: 30\n"
        "guard: off\n"
        "shots[1]{at,vis,cam,cut,mg,sfx}:\n"
        "  s01,f_wide@1.0,cinema_box+push_slow,hard,_,_\n"
    )
    edit, tl, issues = lint.lint_text(src, ing)
    assert not [i for i in issues if i.level == "E"], issues
    moved = reframe_vertical(tl, ing, tmp_path / "cache")
    assert moved == 0
    s = settings_for(tl, "final", "x264")
    cw, ch, x, y, box_kind, split = _box_layout(tl.vsegs[0].layer, s)
    assert box_kind == "cinema_box" and not split
    assert cw == round(s.width * 0.84 / 2) * 2
    assert 1.70 <= cw / ch <= 1.85  # preserves full 16:9 widescreen aspect
    assert 0 < y < s.height - ch - 450  # leaves clean lower band above Shorts bottom UI


def test_transitions_flash_cut_and_no_zoom_reflect():
    rng = np.random.default_rng(7)
    A = np.zeros((10, 64, 64, 3), dtype=np.uint8)
    A[:, 16:48, 16:48] = [200, 120, 40]
    A[:, 0:4, 0:4] = [255, 0, 255]  # corner marker
    B = np.full((10, 64, 64, 3), 80, dtype=np.uint8)

    z = fx.run("zoom_in", A, B, seed=1)
    assert z.shape == A.shape and z.dtype == np.uint8
    # Corner marker never blooms inward as mirror-reflected magenta tiles
    assert z[2, 10:20, 10:20, 2].mean() < 80

    f = fx.run("flash_cut", A, B, seed=2)
    assert f.shape == A.shape
    assert f[4].mean() > f[0].mean() and f[4].mean() > f[-1].mean()


def test_film_school_transition_discipline_warning(ingest):
    src = (
        "v: 1\n"
        "rig: framevault_essay_v2\n"
        'aspect: "16:9"\n'
        "fps: 24\n"
        "drop[8]: s003,s004,s005,s006,s007,s008,s009,s010\n"
        "shots[2]{at,vis,cam,cut,mg,sfx}:\n"
        "  s001,talk,push_slow,hard,_,_\n"
        "  s002,b_city,pull_slow,glitch_rgb,_,_\n"
    )
    _, _, issues = lint.lint_text(src, ingest)
    assert any(i.code == "W112" for i in issues)
    assert get_rig("framevault_essay_v2").theme == "imax_gold"
    assert get_rig("framevault_trailer_short").asl == 1.8


def test_ffmpeg_ass_burn_smoke(tmp_path):
    """End-to-end tiny 360p render + ASS burn via concat to verify macOS FFmpeg libass support."""
    import subprocess
    import wave

    clip = tmp_path / "city.mp4"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", "color=c=0x223344:s=640x360:r=24:d=3.0",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    ing = Ingest(
        media=[Media(id="b_city", kind="broll", path=str(clip), fingerprint="1", dur=3.0, has_video=True, has_audio=False, width=640, height=360, fps=24.0)],
        sentences=[Sentence(id="s001", src="vo", start=0.0, end=2.0, text="Twenty-three years lost in seconds.")],
    )
    src = (
        "v: 1\n"
        "rig: framevault_trailer_short\n"
        'aspect: "9:16"\n'
        "fps: 24\n"
        "burn_subs: trailer\n"
        "shots[1]{at,vis,cam,cut,mg,sfx}:\n"
        "  s001,b_city@0.0,cinema_box+static,hard,_,_\n"
    )
    edit, tl, issues = lint.lint_text(src, ing)
    assert not [i for i in issues if i.level == "E"], issues
    s = settings_for(tl, "preview", "x264")
    paths, _ = render_video(tl, ing, s, tmp_path / "cache", workers=1)
    subs_overlay = captions.render_overlay(edit, tl, ing, "trailer", s.width, s.height, tmp_path / "subs")
    assert subs_overlay is not None
    audio_path = tmp_path / "silence.wav"
    with wave.open(str(audio_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(b"\x00" * (48000 * 4 * max(1, round(tl.duration))))
    out = tmp_path / "burned.mp4"
    concat(paths, audio_path, out, subs_overlay=subs_overlay, s=s)
    assert out.exists() and out.stat().st_size > 5000
    # Verify subtitle strip pixels actually burned bright white text into the lower band
    from cinetoken.render import frame_at
    mid_f = frame_at(out, tl.total_frames // 2, tl.fps)
    _, band_y = subs_overlay
    band_slice = mid_f[band_y : min(s.height, band_y + 120), :, :]
    assert band_slice.max() > 210
    # Verify trailer caption stays safely inside horizontal margins (no edge clipping) and is symmetrically centered
    cue_png = sorted((tmp_path / "subs").glob("cue_*.png"))[0]
    from PIL import Image
    alpha = np.array(Image.open(cue_png))[:, :, 3]
    assert alpha[:, :30].max() == 0 and alpha[:, -30:].max() == 0
    assert captions._clean_caption("Earth–and nobody  else") == "Earth, and nobody else"
    assert captions._wrap("Do not go gentle into that good night.", width=30).splitlines()[-1] != "night."
