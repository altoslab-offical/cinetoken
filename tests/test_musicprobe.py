import numpy as np

from cinetoken import musicprobe as mp

SR = mp.SR


def _clicks(bpm: float, secs: float = 12.0) -> np.ndarray:
    x = np.zeros(int(SR * secs), dtype=np.float32)
    step = int(SR * 60 / bpm)
    burst = (np.random.default_rng(0).standard_normal(400) * np.hanning(400)).astype(np.float32)
    for i in range(0, len(x) - 400, step):
        x[i:i + 400] += burst
    return x


def test_tempo_of_a_click_track():
    assert abs(mp.tempo(_clicks(120)) - 120) < 3
    assert abs(mp.tempo(_clicks(96)) - 96) < 3


def test_brightness_orders_low_and_high_tones():
    t = np.arange(SR * 3) / SR
    assert mp.brightness(np.sin(2 * np.pi * 200 * t)) < mp.brightness(np.sin(2 * np.pi * 4000 * t))


def test_dynamics_tells_a_flat_loop_from_a_build():
    t = np.arange(SR * 20) / SR
    tone = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    assert mp.dynamics(tone) < 1
    assert mp.dynamics(tone * np.linspace(0.05, 1, len(t))) > 5


def test_vocal_rule_uses_the_calibrated_line():
    assert mp.has_vocals({"vocal_db": -5.5})          # "Crashing Out On A Feeling (feat. bb princess)"
    assert not mp.has_vocals({"vocal_db": -12.0})     # ytal_above_the_clouds, an approved bed
    assert not mp.has_vocals({"vocal_db": None})      # demucs missing: unknown, never a false refusal
