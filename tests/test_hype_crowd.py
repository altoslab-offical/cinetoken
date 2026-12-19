"""ct hype v2: the audience's replay curve decides first, then laughter and shouting."""
import json

import numpy as np

from cinetoken import ffmpeg, hype as H


def _tone(tmp_path, n=240, loud=(40, 50)):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, n * 16000).astype(np.float32)
    x[loud[0] * 16000: loud[1] * 16000] *= 20
    p = tmp_path / "clip.wav"
    ffmpeg.write_wav(p, x, sr=16000)
    return p


def test_parse_sounds_takes_the_strongest_label():
    laugh, shout = H.parse_sounds("0.00,speech=0.9;laughter=0.20;giggling=0.60\n2.00,yell=0.5\n4.00,\n", 6)
    assert list(laugh) == [0.6, 0.6, 0, 0, 0, 0] and list(shout) == [0, 0, 0.5, 0.5, 0, 0]


def test_laughter_beats_loudness(tmp_path, monkeypatch):
    laugh = np.zeros(240)
    laugh[150:160] = 0.9
    monkeypatch.setattr(H, "sounds", lambda path, n: (laugh[:n], np.zeros(n)))
    top = H.hype(_tone(tmp_path), top=1, length=10)[0]
    assert abs(top["start"] - 150) <= 2 and top["laugh"] > 0.7


def test_replay_curve_decides_and_the_opening_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "sounds", lambda path, n: None)
    p = _tone(tmp_path)
    curve = [[k * 10, k * 10 + 10, 0.1] for k in range(24)]
    curve[0][2], curve[20][2] = 1.0, 0.9
    H.replay_file(p).write_text(json.dumps(curve))
    top = H.hype(p, top=1, length=10)[0]
    assert abs(top["start"] - 200) <= 1 and "replays top" in H.why(top)


def test_without_classifier_or_curve_the_old_score_still_works(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "sounds", lambda path, n: None)
    assert 35 <= H.hype(_tone(tmp_path), top=1, length=10)[0]["start"] <= 45


def test_fetch_replay_refuses_a_bad_id(tmp_path):
    import pytest

    with pytest.raises(ValueError):
        H.fetch_replay("--exec=x", tmp_path / "a.mp4")
