"""Pixel- and sample-level checks of the real FFmpeg back-end (marked slow)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from cinetoken import audio, dsl, ffmpeg
from cinetoken.model import Bgm, Ingest, Media, Sentence
from cinetoken.render import render_video, settings_for
from cinetoken.timeline import compile_timeline

pytestmark = pytest.mark.slow
FPS = 30
STEP = 4  # R levels per frame (n % 50)
GSTEP = 14  # G levels per 50-frame block: coarse, so 4:2:0 + crf compression can't flip it


def frame_coded_source(path: Path, seconds: float = 20.0) -> None:
    """Solid frames whose R and G encode the frame number: R=20+4*(n%50), G=20+14*(n//50).
    (RGB, not YUV: the grade runs in RGB, so an out-of-gamut YUV code would be clipped.)"""
    geq = f"geq=r='20+{STEP}*mod(N\\,50)':g='20+{GSTEP}*mod(floor(N/50)\\,50)':b=128"
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", f"color=black:s=320x180:r={FPS}:d={seconds},format=gbrp,{geq},scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd,format=yuv444p",
                    "-f", "lavfi", "-i", f"sine=f=440:d={seconds}",
                    "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", "-g", "15", "-color_range", "tv", "-colorspace", "bt709", "-c:a", "pcm_s16le", str(path)], check=True)


def decode_ids(path: Path) -> list[int]:
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vf", "scale=32:18:in_color_matrix=bt709:in_range=tv:flags=accurate_rnd,format=rgb24", "-f", "rawvideo", "-"], capture_output=True, check=True)
    frames = np.frombuffer(p.stdout, np.uint8).reshape(-1, 18, 32, 3)
    r = frames[:, 4:14, 8:24, 0].mean(axis=(1, 2))
    g = frames[:, 4:14, 8:24, 1].mean(axis=(1, 2))
    return [int(round((a - 20) / STEP)) + 50 * int(round((b - 20) / GSTEP)) for a, b in zip(r, g)]


@pytest.fixture(scope="module")
def coded(tmp_path_factory) -> tuple[Path, Ingest]:
    d = tmp_path_factory.mktemp("coded")
    src = d / "host.mov"
    frame_coded_source(src)
    sents, t = [], 0.5
    for i in range(1, 9):
        sents.append(Sentence(id=f"s{i:03d}", src="v_host", start=t, end=t + 1.1 + 0.1 * i, text="x"))
        t += 1.1 + 0.1 * i + 0.7
    ing = Ingest(media=[Media(id="v_host", kind="talk", path=str(src), fingerprint="t", dur=20.0, has_video=True, has_audio=True, width=320, height=180, fps=FPS)], sentences=sents)
    return src, ing


def test_rendered_frames_are_the_right_source_frames(coded, tmp_path, monkeypatch):
    """Seek accuracy + lip sync on encoded pixels: each output frame shows the source
    frame the timeline says it should, through J/L cuts and internal pause cuts."""
    monkeypatch.setenv("CINETOKEN_HOME", str(tmp_path / "home"))
    src, ing = coded
    text = ("v: 1\nrig: identity\nshots[5]{at,vis,cam,cut}:\n"
            "  s001-s002,talk,static,hard\n  s003,talk,static,j.3\n  s004-s005,talk,static,l.2\n"
            "  s006,talk,static,hard\n  s007-s008,talk,static,j.2\n")
    edit, issues = dsl.parse(text)
    tl, issues = compile_timeline(edit, ing)
    assert tl is not None, [i.render() for i in issues]
    s = settings_for(tl, "preview", "x264")
    paths, stats = render_video(tl, ing, s, tmp_path / "cache", workers=2)
    got: list[int] = []
    for p in paths:
        got += decode_ids(p)
    assert len(got) == tl.total_frames
    # expected source frame for every output frame, from the voice ranges (all sync)
    expect = []
    for v in tl.vsegs:
        acc = v.frame_start / FPS
        for p in v.pieces:
            n = round(p.span * FPS)
            expect += [round((p.src_in + max(0.0, k / FPS - p.hold)) * FPS) for k in range(n)]
    expect = expect[: tl.total_frames]
    off = [g - e for g, e in zip(got, expect)]
    assert max(abs(o) for o in off) <= 1, f"frame offsets {sorted(set(off))}"
    # and against the audio clock: where voice plays, picture == voice source frame
    for f in range(0, tl.total_frames, 7):
        t = (f + 0.5) / FPS
        r = next((r for r in tl.voice if r.tl_start <= t < r.tl_end), None)
        if r:
            assert abs(got[f] - (r.src_in + t - r.tl_start) * FPS) <= 1.5, f


def test_second_render_is_fully_cached(coded, tmp_path, monkeypatch):
    monkeypatch.setenv("CINETOKEN_HOME", str(tmp_path / "home"))
    _, ing = coded
    edit, _ = dsl.parse("v: 1\nrig: identity\ndrop[6]: s003,s004,s005,s006,s007,s008\nshots[2]{at,vis,cam,cut}:\n  s001,talk,push.s,hard\n  s002,talk,punch,hard\n")
    tl, _ = compile_timeline(edit, ing)
    s = settings_for(tl, "preview", "x264")
    _, first = render_video(tl, ing, s, tmp_path / "c")
    _, second = render_video(tl, ing, s, tmp_path / "c")
    assert (first.misses, second.misses, second.hits) == (2, 0, 2)


def test_voice_splice_is_sample_exact(coded):
    src, ing = coded
    edit, _ = dsl.parse("v: 1\nshots[2]{at,vis,cam,cut}:\n  s001-s004,talk,static,hard\n  s005-s008,talk,static,hard\n")
    tl, _ = compile_timeline(edit, ing)
    voice = audio.build_voice(tl, ing)
    srcpcm = ffmpeg.decode_audio(src, sr=audio.SR)
    fade = round(audio.FADE_S * audio.SR)
    for r in tl.voice:
        a = round(r.tl_start * audio.SR) + fade
        b = min(round(r.tl_end * audio.SR), voice.size) - fade  # last range is trimmed to the frame grid
        s0 = round(r.src_in * audio.SR) + fade
        assert np.allclose(voice[a:b], srcpcm[s0 : s0 + (b - a)], atol=1e-6)
    assert voice.size == round(tl.total_frames / tl.fps * audio.SR)


def test_band_carve_ducks_mids_only(tmp_path):
    """The BGM's 300 Hz-3 kHz band drops by ~carve_db under speech; lows/highs stay."""
    v, m, out = tmp_path / "v.wav", tmp_path / "m.wav", tmp_path / "mix.wav"
    t = np.arange(10 * audio.SR) / audio.SR
    gate = (np.mod(t, 2.0) < 1.0).astype(np.float32)  # speech 1s on / 1s off
    ffmpeg.write_wav(v, (0.25 * np.sin(2 * np.pi * 150 * t) * gate).astype(np.float32))
    rng = np.random.default_rng(0)
    ffmpeg.write_wav(m, np.stack([rng.standard_normal(t.size) * 0.1] * 2, axis=1).astype(np.float32))
    graph = audio.mix_graph(10.0, Bgm(id="m", duck="carve", gain_db=0), "docu_cold", True)
    assert "[v][bed][fx]amix=inputs=3:normalize=0:duration=first[out]" in graph
    graph = graph.replace("[v][bed][fx]amix=inputs=3:normalize=0:duration=first[out]", "[v]anullsink;[fx]anullsink;[bed]anull[out]")  # bed only
    # inputs: 0 voice, 1 bgm, 2 sidechain key (= voice here), 3 fx bus (silent)
    ffmpeg.run(["-i", str(v), "-i", str(m), "-i", str(v), "-f", "lavfi", "-t", "10", "-i", "anullsrc=r=48000:cl=stereo",
                "-filter_complex", graph, "-map", "[out]", "-t", "10", "-c:a", "pcm_f32le", str(out)], timeout=60)
    bed = ffmpeg.decode_audio(out, sr=audio.SR)
    raw = ffmpeg.decode_audio(m, sr=audio.SR)

    def band_db(x, lo, hi, t0, t1):
        seg = x[int(t0 * audio.SR) : int(t1 * audio.SR)]
        spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size))) ** 2
        f = np.fft.rfftfreq(seg.size, 1 / audio.SR)
        return 10 * np.log10(spec[(f >= lo) & (f < hi)].sum())

    on, off = (4.3, 4.9), (5.4, 5.95)  # mid-speech vs. after release
    for lo, hi, expect in ((40, 150, 0.0), (700, 1800, -7.0), (6000, 12000, 0.0)):
        d_on = band_db(bed, lo, hi, *on) - band_db(raw, lo, hi, *on)
        d_off = band_db(bed, lo, hi, *off) - band_db(raw, lo, hi, *off)
        assert d_on - d_off == pytest.approx(expect, abs=1.5), (lo, hi, d_on, d_off)


@pytest.mark.parametrize("rgb", [(200, 80, 40), (30, 140, 220), (235, 235, 235)])
def test_identity_pipeline_preserves_color(rgb, tmp_path, monkeypatch):
    """Image -> segment (identity rig) -> decode with BT.709: no 601/709 matrix shift."""
    monkeypatch.setenv("CINETOKEN_HOME", str(tmp_path / "home"))
    img = tmp_path / "c.png"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=0x{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}:s=640x360", "-frames:v", "1", str(img)], check=True)
    ing = Ingest(media=[Media(id="img_c", kind="image", path=str(img), fingerprint="c", dur=0, has_video=False, has_audio=False, width=640, height=360)])
    edit, _ = dsl.parse("v: 1\nrig: identity\nshots[1]{at,vis,cam,cut}:\n  _~1,img_c,static,hard\n")
    tl, issues = compile_timeline(edit, ing)
    assert tl is not None, [i.render() for i in issues]
    paths, _ = render_video(tl, ing, settings_for(tl, "preview", "x264"), tmp_path / "c")
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(paths[0]), "-frames:v", "1",
                        "-vf", "scale=in_color_matrix=bt709:in_range=tv,format=rgb24", "-f", "rawvideo", "-"], capture_output=True, check=True)
    px = np.frombuffer(p.stdout, np.uint8).reshape(-1, 3)
    got = px[px.shape[0] // 2]
    assert np.all(np.abs(got.astype(int) - np.array(rgb)) <= 4), (got, rgb)
