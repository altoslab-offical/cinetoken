from __future__ import annotations

import pytest

from cinetoken import dsl
from cinetoken.model import Ingest, Media, Sentence
from cinetoken.timeline import compile_timeline


def compile_text(text, ingest):
    edit, issues = dsl.parse(text)
    assert not [i for i in issues if i.level == "E"], [i.render() for i in issues]
    tl, issues = compile_timeline(edit, ingest)
    assert tl is not None, [i.render() for i in issues]
    return edit, tl


def test_frames_tile_the_timeline_exactly(ingest):
    rows = "\n".join(f"  s{i:03d},{'talk' if i % 2 else 'b_city'},auto,{'j.3' if i % 3 == 0 else 'hard'}" for i in range(1, 11))
    _, tl = compile_text(f"v: 1\nshots[10]{{at,vis,cam,cut}}:\n{rows}\n", ingest)
    assert tl.vsegs[0].frame_start == 0
    for a, b in zip(tl.vsegs, tl.vsegs[1:]):
        assert a.frame_start + a.frames == b.frame_start
    last = tl.vsegs[-1]
    assert last.frame_start + last.frames == tl.total_frames
    voice_total = sum(r.dur for r in tl.voice)
    assert abs(tl.total_frames / tl.fps - voice_total) <= 0.5 / tl.fps  # < half a frame of drift
    # each segment's pieces cover the segment exactly
    for v in tl.vsegs:
        assert sum(p.span for p in v.pieces) == pytest.approx(v.frames / tl.fps, abs=1e-6)


def test_no_drift_over_many_shots():
    sents, t = [], 0.37
    for i in range(1, 401):
        d = 1.0 + (i * 7919 % 1000) / 1000 * 3.0
        sents.append(Sentence(id=f"s{i:03d}", src="v", start=t, end=t + d, text="x"))
        t += d + 0.333
    ing = Ingest(media=[Media(id="v", kind="talk", path="/v.mp4", fingerprint="x", dur=t + 5, has_video=True, has_audio=True)], sentences=sents)
    rows = "\n".join(f"  s{i:03d},talk,static,{'j.2' if i % 4 == 0 else 'hard'}" for i in range(1, 401))
    _, tl = compile_text(f"v: 1\nfps: 30\nshots[400]{{at,vis,cam,cut}}:\n{rows}\n", ing)
    voice_total = sum(r.dur for r in tl.voice)
    assert abs(tl.total_frames / 30 - voice_total) <= 0.5 / 30


def test_tight_pace_cuts_pauses_and_natural_keeps_them(ingest):
    text = "v: 1\npace: {p}\nshots[1]{{at,vis,cam,cut}}:\n  s001-s010,talk,static,hard\n"
    _, tight = compile_text(text.format(p="tight"), ingest)
    _, natural = compile_text(text.format(p="natural"), ingest)
    speech = sum(s.dur for s in ingest.sentences)
    assert len(tight.voice) == 10  # 0.6s pauses are longer than merge_gap: cut out
    assert len(natural.voice) == 1  # natural keeps the breath: one continuous range
    assert speech < tight.duration < natural.duration


def test_sync_pieces_follow_audio_through_jl(ingest):
    text = "v: 1\ndrop[7]: s004,s005,s006,s007,s008,s009,s010\nshots[3]{at,vis,cam,cut}:\n  s001,talk,static,hard\n  s002,b_city,static,j.4\n  s003,talk,punch,l.3\n"
    _, tl = compile_text(text, ingest)
    v0 = tl.vsegs[0]
    # J-cut: picture of shot 1 holds 0.4s past its audio, still rolling the host camera
    assert v0.frames / tl.fps == pytest.approx(tl.shot_audio[0][1] - tl.shot_audio[0][0] + 0.4, abs=1 / 30)
    assert v0.sync and v0.pieces[0].src_in == pytest.approx(ingest.sentences[0].start - 0.06)
    # Lip sync invariant: wherever a sync segment's picture and the voice come from the
    # same camera, picture source time == audio source time (incl. J/L overhangs).
    for v in tl.vsegs:
        if not v.sync:
            continue
        t0 = v.frame_start / tl.fps
        for k in range(v.frames):
            t = t0 + (k + 0.5) / tl.fps
            r = next((r for r in tl.voice if r.tl_start <= t < r.tl_end), None)
            if r is None or r.src != v.pieces[0].media:
                continue
            acc = t0
            for p in v.pieces:
                if acc <= t < acc + p.span:
                    vid_src = p.src_in + max(0.0, t - acc - p.hold)
                    break
                acc += p.span
            assert vid_src == pytest.approx(r.src_in + (t - r.tl_start), abs=1e-6), (v.row, k)


def test_broll_cursor_avoids_reusing_footage(ingest):
    text = "v: 1\ndrop[7]: s004,s005,s006,s007,s008,s009,s010\nshots[3]{at,vis,cam,cut}:\n  s001,b_city,static,hard\n  s002,b_city,static,hard\n  s003,b_city.3,static,hard\n"
    _, tl = compile_text(text, ingest)
    p0, p1, p2 = (v.pieces[0] for v in tl.vsegs)
    assert p1.src_in == pytest.approx(p0.src_in + p0.dur)
    assert p2.src_in == 9.0  # scene 3 starts at 9s


def test_gap_shot_has_silence(ingest):
    text = "v: 1\nshots[2]{at,vis,cam,cut}:\n  s001-s010,talk,static,hard\n  _~4,b_city,push.s,hard\n"
    _, tl = compile_text(text, ingest)
    assert tl.voice[-1].src is None and tl.voice[-1].dur == 4.0
    assert tl.vsegs[1].frames == 120
