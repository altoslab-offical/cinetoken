"""`ct qa` speed without weaker checks: one decode per render shared by the checks (filememo), prefetch on threads,
C4's deterministic re-separation cached by its samples, C5's cue frames decoded in parallel."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cinetoken import bench, filememo, flash, stems


def _clip(tmp_path: Path, name: str = "v.mp4", secs: float = 2.0) -> Path:
    v = tmp_path / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=160x90:r=30:d={secs}", "-f", "lavfi",
                    "-i", f"sine=f=440:d={secs}", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(v)],
                   check=True)
    return v


def test_memo_is_off_outside_a_session_and_runs_once_inside(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"1")
    calls = []

    @filememo.memo
    def measure(path, k=1):
        calls.append(k)
        return len(calls)

    assert measure(f) == 1 and measure(f) == 2  # no session: straight through, as before
    with filememo.session():
        assert measure(f) == measure(f) == 3
        assert measure(f, k=2) == 4  # other arguments, other entry
        time.sleep(0.01)
        f.write_bytes(b"22")  # the file changed (size + mtime): a new key, never a stale hit
        assert measure(f) == 5
    assert measure(f) == 6  # the session's results are dropped at the end


def test_memo_concurrent_callers_share_one_run_and_failures_are_not_kept(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"1")
    started, release, runs = threading.Event(), threading.Event(), []

    @filememo.memo
    def slow(path):
        runs.append(1)
        started.set()
        release.wait(5)
        return "done"

    fails = []

    @filememo.memo
    def flaky(path):
        fails.append(1)
        if len(fails) == 1:
            raise ValueError("first try fails")
        return "ok"

    with filememo.session():
        out = []
        t = threading.Thread(target=lambda: out.append(slow(f)))
        t.start()
        started.wait(5)
        t2 = threading.Thread(target=lambda: out.append(slow(f)))  # arrives while the first is still decoding
        t2.start()
        time.sleep(0.05)
        release.set()
        t.join(5)
        t2.join(5)
        assert out == ["done", "done"] and len(runs) == 1
        with pytest.raises(ValueError):
            flaky(f)
        assert flaky(f) == "ok" and len(fails) == 2


def test_prefetch_warms_the_memo_and_swallows_errors(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"1")
    runs = []

    @filememo.memo
    def m(path):
        runs.append(threading.current_thread().name)
        return 7

    @filememo.memo
    def boom(path):
        raise RuntimeError("decode failed")

    with filememo.session():
        with filememo.prefetch([(m, f), (boom, f)], workers=2):
            pass
        assert m(f) == 7 and len(runs) == 1 and runs[0].startswith("ct-prefetch")
        with pytest.raises(RuntimeError):  # the check that needs it sees the error itself
            boom(f)
    with filememo.prefetch([(m, f)]):  # no session: nothing to warm, nothing runs
        pass
    assert len(runs) == 1


def test_v1_and_b1_share_one_decode_with_identical_frames(tmp_path, monkeypatch):
    v = _clip(tmp_path)
    plain_v1 = flash.thumbs(v)
    plain_b1, fps = bench._frames(v, None)
    real, decodes = subprocess.run, []

    def counting(cmd, *a, **kw):
        if "rawvideo" in cmd:
            decodes.append(cmd)
        return real(cmd, *a, **kw)

    monkeypatch.setattr(flash.subprocess, "run", counting)
    monkeypatch.setattr(bench.subprocess, "run", counting)
    with filememo.session():
        shared_v1 = flash.thumbs(v)
        shared_b1, fps2 = bench._frames(v, None)
    assert len(decodes) == 1
    assert np.array_equal(plain_v1, shared_v1) and np.array_equal(plain_b1, shared_b1) and fps == fps2 == 30
    assert shared_v1.dtype == np.float32 and shared_b1.dtype == np.uint8 and not shared_b1.flags.writeable
    part, _ = bench._frames(v, 1.0)  # a duration-limited bench read keeps its own -t decode
    assert len(part) == 30


def test_loudness_is_scanned_once_per_session(tmp_path, monkeypatch):
    from cinetoken import ffmpeg

    v = _clip(tmp_path)
    real, scans = subprocess.run, []

    def counting(cmd, *a, **kw):
        if any("ebur128" in str(c) for c in cmd):
            scans.append(1)
        return real(cmd, *a, **kw)

    monkeypatch.setattr(ffmpeg.subprocess, "run", counting)
    with filememo.session():
        a, b = ffmpeg.loudness(v), ffmpeg.loudness(v)
        a["I"] = 0.0  # callers get their own dict
        assert ffmpeg.loudness(v)["I"] == b["I"] != 0.0
    assert len(scans) == 1


def test_c4_rest_db_is_cached_by_the_samples(tmp_path, monkeypatch):
    calls = []

    def fake_separate(x, sr=stems.SR_MODEL, shifts=1):
        assert shifts == 0
        calls.append(len(x))
        k = float(np.abs(x).mean())
        return {"vocals": x * 0.5, "drums": x * 0.1 * k, "bass": x * 0.05, "other": x * 0.02}

    monkeypatch.setattr(stems, "separate", fake_separate)
    x = np.random.default_rng(0).standard_normal(4410).astype(np.float32) * 0.1
    first = stems.rest_db(x, tmp_path)
    assert stems.rest_db(x.copy(), tmp_path) == first and len(calls) == 1  # same samples: no second separation
    y = x.copy()
    y[100] += 0.01
    assert stems.rest_db(y, tmp_path) != first and len(calls) == 2  # any change in the line: measured again
    for p in (tmp_path / "stems").glob("rest_*.json"):
        p.write_text("{broken")
    assert stems.rest_db(x, tmp_path) == first and len(calls) == 3  # a corrupt entry is just measured again


def test_c5_cue_frames_decode_in_parallel_in_cue_order(tmp_path, monkeypatch):
    from cinetoken import subsafe

    seen, lock, peak = [], threading.Lock(), [0, 0]

    def fake_decode(video, frame, w, h):
        with lock:
            peak[0] += 1
            peak[1] = max(peak[1], peak[0])
        time.sleep(0.02)
        with lock:
            peak[0] -= 1
            seen.append(frame)
        return np.full((h, w, 3), frame % 256, np.uint8)

    cues = [(i * 1.0, i * 1.0 + 0.5, f"cue {i}") for i in range(12)]
    monkeypatch.setattr(subsafe, "_decode", fake_decode)
    monkeypatch.setattr("cinetoken.captions.overlay_layout",
                        lambda *a: ({"band_y": 900, "band_h": 80, "ml": 100, "mr": 100, "fs": 60}, cues))
    found = {}

    def fake_detect(paths):
        found["paths"] = list(paths)
        return {}

    monkeypatch.setattr("cinetoken.thumbpick.detector", lambda: ["x"])
    monkeypatch.setattr("cinetoken.thumbpick.detect", fake_detect)
    edit = SimpleNamespace(burn_subs="cinema")
    tl = SimpleNamespace(width=1920, height=1080, fps=30, total_frames=400)
    video = tmp_path / "v.final.mp4"
    c = subsafe.c5_subs_clear(edit, tl, None, video, tmp_path)
    assert c.ok and c.lines[0] == "12 of 12 cues sampled, 0 on a face"
    assert peak[1] > 1  # decoded concurrently
    from PIL import Image

    for k, p in enumerate(found["paths"]):  # cue k's file holds cue k's frame, whatever order the decodes finished
        assert p.name == f"cue_{k:03d}.jpg"
        assert abs(int(np.asarray(Image.open(p))[0, 0, 0]) - round((k + 0.25) * 30) % 256) <= 2


def test_qa_prefetches_only_what_its_checks_read(tmp_path):
    from cinetoken import ffmpeg, retention
    from cinetoken.qa import _prefetch_calls

    v = tmp_path / "v.mp4"
    short = _prefetch_calls(SimpleNamespace(mode="variety-streamer", aspect="9:16", bench=None), v)
    assert [c[0] for c in short] == [ffmpeg.count_frames, ffmpeg._loudness, flash.thumbs_u8, retention._levels]  # Shorts get R4 too
    long_ = _prefetch_calls(SimpleNamespace(mode="variety-streamer", aspect="16:9", bench="ref_streamer"), v)
    assert [c[0] for c in long_] == [ffmpeg.count_frames, ffmpeg._loudness, flash.thumbs_u8, retention._levels,
                                     bench.vision_full, bench.pcm16k]
    nobench = _prefetch_calls(SimpleNamespace(mode="cinema-essay", aspect="16:9", bench="no_such_profile_xyz"), v)
    assert bench.vision_full not in [c[0] for c in nobench]  # B1 will not measure without a profile


# ---- C4 on stream footage: the bleed verdict only judges film lines, so non-film lines skip demucs ----------


def _c4_setup(kinds: dict[str, str]):
    from cinetoken.critique import c4_stems

    media = {mid: SimpleNamespace(id=mid, kind=k, path=f"/m/{mid}.mp4") for mid, k in kinds.items()}
    ingest = SimpleNamespace(media=list(media.values()), media_by_id=lambda: media)
    quotes = [SimpleNamespace(line=True, media=mid, src_in=10.0 + i, dur=2.0, row=i + 1, stem="full")
              for i, mid in enumerate(kinds)]
    tl = SimpleNamespace(quotes=quotes, shot_kind=[], shot_media=[], shot_dur=lambda i: 0.0)
    return c4_stems, SimpleNamespace(shots=[]), tl, ingest


def _no_demucs(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("demucs/audio must not run for stream footage")

    for name in ("separate", "stems", "dialogue_line", "rest_db"):
        monkeypatch.setattr(stems, name, boom)
    monkeypatch.setattr("cinetoken.ffmpeg.decode_audio", boom)


def test_c4_skips_demucs_on_stream_footage_and_passes(tmp_path, monkeypatch):
    c4, edit, tl, ing = _c4_setup({"v_stream": "talk", "b_cut": "broll"})
    _no_demucs(monkeypatch)
    monkeypatch.setattr(stems, "available", lambda: False)  # not even needed: nothing to measure
    c = c4(edit, tl, ing, tmp_path, [])
    assert c.ok and c.code == "C4"
    assert c.lines[0] == "skipped: stream footage (no score to bleed): 2 line beats, none from a film"
    assert c.lines[1:3] == ["r1: skipped: stream footage (no score to bleed); stem=full",
                            "r2: skipped: stream footage (no score to bleed); stem=full"]
    caps = SimpleNamespace(code="E301", render=lambda: "E301 r1: clip 5.0s > 4.5s")
    assert not c4(edit, tl, ing, tmp_path, [caps]).ok  # the clip caps are still enforced


def test_c4_film_lines_keep_the_measurement_and_verdict(tmp_path, monkeypatch):
    c4, edit, tl, ing = _c4_setup({"f_film": "film", "v_stream": "talk"})
    calls = []
    monkeypatch.setattr("cinetoken.ffmpeg.decode_audio", lambda *a, **k: np.full(96000, 0.1, np.float32))
    monkeypatch.setattr(stems, "available", lambda: True)
    rest = {"value": -50.0}
    monkeypatch.setattr(stems, "rest_db", lambda x, cache: calls.append("rest") or rest["value"])
    monkeypatch.setattr(stems, "stems", lambda *a: calls.append("orig") or
                        {"rest": np.full(10, 0.01, np.float32), "vocals": np.full(10, 0.1, np.float32)})
    c = c4(edit, tl, ing, tmp_path, [])
    assert c.ok and calls == ["rest", "orig"]  # only the film line was separated
    assert c.lines[0] == "r1: non-vocal in the mixed line -50.0 dBFS (ok); source had score/fx -20.0 dB vs dialogue; stem=full"
    assert c.lines[1] == "r2: skipped: stream footage (no score to bleed); stem=full"
    rest["value"] = -40.0
    bad = c4(edit, tl, ing, tmp_path, [])
    assert not bad.ok and "(>= -45)" in bad.lines[0]  # score bleed on a film line still fails
    monkeypatch.setattr(stems, "available", lambda: False)
    assert c4(edit, tl, ing, tmp_path, []).lines == ["demucs/torch not installed: cannot measure"]
