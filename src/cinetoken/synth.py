"""Procedural sound design: the Core Open Pack's SFX and music beds, made from numpy.

Why synthesize instead of download: every sample is ours (CC0 by construction, no
attribution, no Content ID fingerprints of commercial libraries), variants are free
(seeded), and `ct init-assets` works offline. Real libraries still sound better for
foley; `ct import-pack` brings those in through the same anchor analysis.

All generators return mono or (n, 2) float32 at SR. Levels are normalised later.
"""

from __future__ import annotations

import numpy as np

SR = 48000


def _t(dur: float) -> np.ndarray:
    return np.arange(int(dur * SR)) / SR


def _noise(n: int, rng: np.random.Generator, color: str = "white") -> np.ndarray:
    x = rng.standard_normal(n).astype(np.float64)
    if color == "white":
        return x
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1] if n > 1 else 1.0
    X = np.fft.rfft(x)
    X /= np.sqrt(f) if color == "pink" else f
    y = np.fft.irfft(X, n)
    return y / (np.std(y) + 1e-12)


def _band_sweep(x: np.ndarray, centers: np.ndarray, q: float = 1.2, win: int = 2048) -> np.ndarray:
    """Time-varying band-pass by overlap-add STFT; centers[k] = centre Hz per frame hop."""
    hop = win // 4
    w = np.hanning(win)
    n = len(x)
    pad = np.concatenate([np.zeros(win), x, np.zeros(win)])
    out = np.zeros_like(pad)
    norm = np.zeros_like(pad)
    freqs = np.fft.rfftfreq(win, 1 / SR)
    frames = (len(pad) - win) // hop + 1
    for k in range(frames):
        s = k * hop
        c = centers[min(len(centers) - 1, max(0, int((s - win) / max(1, n) * len(centers))))]
        bw = c / q
        g = np.exp(-0.5 * ((freqs - c) / bw) ** 2)
        seg = np.fft.irfft(np.fft.rfft(pad[s : s + win] * w) * g, win)
        out[s : s + win] += seg * w
        norm[s : s + win] += w * w
    out /= np.maximum(norm, 1e-6)
    return out[win : win + n]


def _lowpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(x.shape[0], 1 / SR)
    g = 1 / np.sqrt(1 + (f / cutoff) ** 8)
    return np.fft.irfft(X * (g[:, None] if x.ndim == 2 else g), x.shape[0], axis=0)


def _highpass(x: np.ndarray, cutoff: float) -> np.ndarray:
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(x.shape[0], 1 / SR)
    g = 1 - 1 / np.sqrt(1 + (f / cutoff) ** 8)
    return np.fft.irfft(X * (g[:, None] if x.ndim == 2 else g), x.shape[0], axis=0)


def _env(t: np.ndarray, peak_at: float, attack_pow: float = 2.0, release: float = 0.12) -> np.ndarray:
    up = np.clip(t / max(peak_at, 1e-3), 0, 1) ** attack_pow
    down = np.exp(-np.clip(t - peak_at, 0, None) / release)
    return np.where(t <= peak_at, up, down)


def _pan(x: np.ndarray, pos: np.ndarray | float) -> np.ndarray:
    p = np.clip((np.asarray(pos) + 1) / 2, 0, 1) * np.pi / 2
    return np.stack([x * np.cos(p), x * np.sin(p)], axis=1)


def _reverb(x: np.ndarray, rng: np.random.Generator, seconds: float = 2.2, mix: float = 0.25) -> np.ndarray:
    """Convolution with a decaying-noise IR (decorrelated L/R)."""
    n = int(seconds * SR)
    tt = np.arange(n) / SR
    mono = x if x.ndim == 1 else x.mean(axis=1)
    out = []
    for ch in range(2):
        ir = rng.standard_normal(n) * np.exp(-tt * 6.9 / seconds)
        ir = _lowpass(ir, 6000)
        ir /= np.sqrt(np.sum(ir**2)) + 1e-12
        m = len(mono) + n
        size = 1 << (m - 1).bit_length()
        wet = np.fft.irfft(np.fft.rfft(mono, size) * np.fft.rfft(ir, size), size)[: len(mono)]
        out.append(wet)
    wet = np.stack(out, axis=1)
    dry = x if x.ndim == 2 else np.stack([x, x], axis=1)
    return dry * (1 - mix) + wet * mix


def _saw(f: np.ndarray, n_harm: int = 24) -> np.ndarray:
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.zeros_like(ph)
    for k in range(1, n_harm + 1):
        y += np.sin(k * ph) / k * (f * k < SR / 2.2)
    return y


# ---------------------------------------------------------------- SFX

def whoosh(rng, heavy=False):
    dur = (1.25 if heavy else 0.75) * rng.uniform(0.9, 1.1)
    t = _t(dur)
    peak = dur * rng.uniform(0.52, 0.62)
    lo, hi = (140, 1300) if heavy else (380, 3200)
    hops = 200
    tt = np.linspace(0, dur, hops)
    centers = lo + (hi - lo) * np.exp(-((tt - peak) / (dur * 0.28)) ** 2)
    x = _band_sweep(_noise(len(t), rng, "pink"), centers, q=0.9 if heavy else 1.4)
    x *= _env(t, peak, 2.6, 0.09 if not heavy else 0.16)
    return _pan(x, np.linspace(-0.7, 0.7, len(t)) * rng.choice([-1, 1]))


def hit_sub(rng):
    dur = 1.6
    t = _t(dur)
    f = 38 + 62 * np.exp(-t / 0.07)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / rng.uniform(0.3, 0.45))
    click = _lowpass(_noise(len(t), rng), 3500) * np.exp(-t / 0.006) * 0.6
    thump = _lowpass(_noise(len(t), rng), 180) * np.exp(-t / 0.04) * 1.2
    x = np.tanh(1.6 * (body + click + thump))
    return _reverb(np.stack([x, x], 1), rng, 1.6, 0.18)


def braam(rng):
    dur = 2.8
    t = _t(dur)
    f0 = rng.choice([49.0, 55.0, 58.3])
    x = sum(_saw(np.full(len(t), f0 * r * (1 + d))) for r, d in ((1, 0), (1, 0.006), (1.5, -0.004), (2, 0.003)))
    env = np.clip(t / 0.08, 0, 1) * np.exp(-np.clip(t - 0.4, 0, None) / 0.9)
    cutoff_env = 250 + 1800 * np.exp(-t / 0.5)
    # crude time-varying low-pass: blend two fixed filters by the envelope
    bright = _lowpass(x, 2000)
    dark = _lowpass(x, 300)
    k = (cutoff_env - 250) / 1800
    y = np.tanh(1.4 * (bright * k + dark * (1 - k)) * env)
    return _reverb(np.stack([y, y], 1), rng, 2.8, 0.3)


def riser(rng, dur=1.8):
    t = _t(dur)
    p = t / dur
    f = 180 * (12 ** (p**1.3))
    tone = np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.35 + np.sin(2 * np.pi * np.cumsum(f * 1.5) / SR) * 0.2
    centers = 300 + 5000 * np.linspace(0, 1, 200) ** 2
    air = _band_sweep(_noise(len(t), rng, "pink"), centers, q=1.0)
    x = (tone + air) * (p**2.4)
    x[-int(0.004 * SR) :] *= np.linspace(1, 0, int(0.004 * SR))
    return _reverb(_pan(x, np.sin(2 * np.pi * 1.3 * t) * 0.3), rng, 1.8, 0.22)


def sub_drop(rng):
    dur = 1.4
    t = _t(dur)
    f = 30 + 90 * np.exp(-t / 0.35)
    x = np.tanh(1.3 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.6) * np.clip(t / 0.01, 0, 1))
    return np.stack([x, x], 1)


def pop_soft(rng):
    dur = 0.16
    t = _t(dur)
    f = 520 + 520 * np.exp(-t / 0.02)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.035) + _highpass(_noise(len(t), rng), 3000) * np.exp(-t / 0.003) * 0.2
    return _pan(x, rng.uniform(-0.2, 0.2))


def ui_click(rng):
    dur = 0.06
    t = _t(dur)
    x = _band_sweep(_noise(len(t), rng), np.full(10, rng.uniform(2500, 4000)), q=3) * np.exp(-t / 0.004)
    return _pan(x, 0.0)


def shutter(rng):
    dur = 0.32
    t = _t(dur)
    x = np.zeros(len(t))
    for at, g in ((0.0, 1.0), (rng.uniform(0.1, 0.14), 0.7)):
        tt = np.clip(t - at, 0, None)
        x += (_highpass(_noise(len(t), rng), 1500) * np.exp(-tt / 0.008) + np.sin(2 * np.pi * 1900 * tt) * np.exp(-tt / 0.01) * 0.4) * (t >= at) * g
    return _pan(x, 0.0)


def tick_clock(rng):
    dur = 4.0
    t = _t(dur)
    x = np.zeros(len(t))
    for k in range(8):
        at = k * 0.5
        tt = np.clip(t - at, 0, None)
        tone = 3200 if k % 2 == 0 else 2700
        x += np.sin(2 * np.pi * tone * tt) * np.exp(-tt / 0.006) * (t >= at)
    return _reverb(np.stack([x, x], 1), rng, 0.8, 0.15)


def foley_paper(rng):
    dur = 0.9
    t = _t(dur)
    n = _highpass(_noise(len(t), rng), 1800)
    am = np.zeros(len(t))
    for _ in range(int(rng.integers(14, 24))):
        at = rng.uniform(0, dur * 0.85)
        am += np.exp(-np.clip(t - at, 0, None) / rng.uniform(0.01, 0.04)) * (t >= at) * rng.uniform(0.3, 1)
    x = n * am * (0.6 + 0.4 * np.sin(np.pi * t / dur))
    return _pan(x, rng.uniform(-0.3, 0.3))


def glitch_zap(rng):
    dur = 0.3
    n = int(dur * SR)
    x = np.zeros(n)
    pos = 0
    while pos < n:
        seg = int(rng.uniform(0.008, 0.03) * SR)
        f = rng.uniform(120, 2400)
        tt = np.arange(seg) / SR
        x[pos : pos + seg] = np.sign(np.sin(2 * np.pi * f * tt))[: max(0, min(seg, n - pos))] * rng.uniform(0.3, 1)
        pos += seg
    x = np.round(x * 6) / 6 * np.exp(-np.arange(n) / SR / 0.15)
    return _pan(_lowpass(x, 7000), rng.uniform(-0.5, 0.5))


def vine_boom(rng):
    """Comedic sub-bass thump (punchline slam)."""
    t = _t(0.9)
    f = 48.0 - 16.0 * (1 - np.exp(-t / 0.18))
    sub = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.24)
    snap = _lowpass(_noise(len(t), rng), 260) * np.exp(-t / 0.025) * 0.45
    return _pan(np.tanh(1.6 * (sub + snap)), 0.0)


def record_scratch(rng):
    """Vinyl scratch needle-rip stop."""
    t = _t(0.45)
    chirp = 900.0 + 1800.0 * np.sin(2 * np.pi * 6.5 * t) * np.exp(-t / 0.18)
    raw = _saw(np.maximum(120.0, chirp), 8) + _lowpass(_noise(len(t), rng), 3200) * 0.35
    x = raw * np.exp(-t / 0.16) * np.minimum(1.0, t / 0.008)
    return _pan(_lowpass(x, 4500), rng.uniform(-0.2, 0.2))


def boing_pop(rng):
    """Springy cartoon FM pitch-bend pop."""
    t = _t(0.55)
    f = 220.0 + 380.0 * np.exp(-t / 0.09) + 35.0 * np.sin(2 * np.pi * 24 * t) * np.exp(-t / 0.22)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.20)
    return _pan(x * 0.85, rng.uniform(-0.25, 0.25))


def ding_bell(rng):
    """Bright game-show bell ding."""
    t = _t(0.7)
    x = sum((0.45 ** k) * np.sin(2 * np.pi * 1568.0 * (k + 1) * t) * np.exp(-t / (0.28 / (k + 1))) for k in range(4))
    return _pan(x * np.minimum(1.0, t / 0.004) * 0.75, 0.0)


def bruh_drop(rng):
    """Comedic descending tuba/brass L-drop slide."""
    t = _t(0.85)
    f = np.linspace(130.0, 52.0, len(t)) + 4.0 * np.sin(2 * np.pi * 9 * t)
    x = _lowpass(_saw(f, 10), 680) * np.exp(-t / 0.38) * np.minimum(1.0, t / 0.015)
    return _pan(np.tanh(1.3 * x) * 0.85, 0.0)


def _formant(x: np.ndarray, formants: list[tuple[float, float, float]]) -> np.ndarray:
    """Static vowel filter: sum of gaussian bands (centre Hz, bandwidth Hz, gain) on a buzz source."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    g = sum(a * np.exp(-0.5 * ((f - c) / bw) ** 2) for c, bw, a in formants)
    return np.fft.irfft(X * g, len(x))


def fahhh(rng):
    """Despairing falling 'faaah' groan: a voiced glide 330 -> 150 Hz through an open /a/, breathy onset."""
    t = _t(1.35)
    f0 = 150.0 + 180.0 * np.exp(-t / 0.5) + 6.0 * np.sin(2 * np.pi * 5.5 * t) * np.minimum(1.0, t / 0.4)
    buzz = _saw(f0, 24)
    v = _formant(buzz, [(760, 110, 1.0), (1250, 140, 0.55), (2600, 220, 0.25)])
    breath = _highpass(_noise(len(t), rng), 1800) * np.exp(-t / 0.12) * 0.5  # the 'f'
    env = np.minimum(1.0, np.maximum(0.0, t - 0.06) / 0.07) * np.exp(-np.maximum(0.0, t - 0.6) / 0.35)
    return _pan(np.tanh(1.4 * (v * env + breath)) * 0.9, 0.0)


def metal_pipe(rng):
    """Dropped steel pipe clang: inharmonic bar partials with long ringing decay and a bright strike."""
    t = _t(2.2)
    base = rng.uniform(470, 530)
    ratios = (1.0, 2.76, 5.40, 8.93, 13.34)
    x = sum((0.8 ** k) * np.sin(2 * np.pi * base * r * t + rng.uniform(0, 6.28)) * np.exp(-t / (1.1 / (1 + 0.6 * k))) for k, r in enumerate(ratios))
    strike = _highpass(_noise(len(t), rng), 2500) * np.exp(-t / 0.012) * 1.2
    bounce = np.zeros(len(t))
    for d, a in ((0.32, 0.5), (0.55, 0.25)):  # it bounces twice
        i = int(d * SR)
        bounce[i:] += a * np.roll(x, i)[i:] * np.exp(-(t[i:] - d) / 0.25)
    y = x + strike + bounce
    return _pan(np.tanh(1.2 * y) * 0.8, rng.uniform(-0.2, 0.2))


def boowomp(rng):
    """Sad two-note 'boo-womp' (low brass, second note lower and bent down)."""
    t1, t2 = _t(0.22), _t(0.6)
    n1 = _lowpass(_saw(np.full(len(t1), 155.0), 12), 900) * np.minimum(1.0, t1 / 0.02) * np.exp(-t1 / 0.3)
    f2 = 116.0 - 22.0 * (1 - np.exp(-t2 / 0.25))
    n2 = _band_sweep(_saw(f2, 12), np.linspace(1100, 380, 64), q=1.4) * np.minimum(1.0, t2 / 0.02) * np.exp(-t2 / 0.45)
    gap = np.zeros(int(0.05 * SR))
    return _pan(np.tanh(1.5 * np.concatenate([n1, gap, n2])) * 0.85, 0.0)


def bruh_real(rng):
    """Flat deadpan 'bruh': plosive b, low voiced /ʌ/ at ~105 Hz, falling, with an r-colour glide."""
    t = _t(0.62)
    f0 = 112.0 - 14.0 * t / t[-1]
    buzz = _saw(f0, 30)
    a = _formant(buzz, [(640, 90, 1.0), (1190, 120, 0.5), (2390, 200, 0.2)])
    r = _formant(buzz, [(500, 90, 1.0), (1300, 120, 0.5), (1600, 160, 0.35)])
    mix = np.clip((t - 0.05) / 0.12, 0, 1)
    v = r * (1 - mix) + a * mix
    plosive = _lowpass(_noise(len(t), rng), 500) * np.exp(-t / 0.01) * 0.9
    env = np.minimum(1.0, t / 0.02) * np.exp(-np.maximum(0.0, t - 0.32) / 0.12)
    return _pan(np.tanh(1.6 * (v * env + plosive)) * 0.9, 0.0)


def cartoon_slip(rng):
    """Banana-peel slip: fast rising zip, a beat of air, then a soft thud."""
    t = _t(0.28)
    f = 300.0 * np.exp(np.log(2400 / 300) * t / t[-1])
    zip_ = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.minimum(1.0, t / 0.01) * (1 - t / t[-1]) ** 0.3
    air = np.zeros(int(0.16 * SR))
    td = _t(0.4)
    thud = np.sin(2 * np.pi * np.cumsum(90.0 - 40.0 * td / td[-1]) / SR) * np.exp(-td / 0.09) + _lowpass(_noise(len(td), rng), 400) * np.exp(-td / 0.03)
    return _pan(np.concatenate([zip_ * 0.7, air, np.tanh(1.5 * thud) * 0.9]), rng.uniform(-0.2, 0.2))


# ---------------------------------------------------------------- v1.5.2 streamer comedy kit (Ray)

def _envd(t, a=0.005, d=0.3):
    return np.minimum(1.0, t / a) * np.exp(-t / d)


def _tone(f, t, harm=((1, 1.0),)):
    ph = 2 * np.pi * np.cumsum(np.broadcast_to(f, t.shape)) / SR
    return sum(a * np.sin(k * ph) for k, a in harm)


def _seq(parts, gap=0.0):
    g = np.zeros(int(gap * SR))
    out = []
    for p in parts:
        out += [p, g]
    return np.concatenate(out[:-1] if gap else out)


def sad_trombone(rng):
    """'Wah wah wah waaah': four falling muted-brass notes, the last one wobbling down."""
    notes = []
    for k, (f, d) in enumerate(((233, 0.36), (220, 0.36), (208, 0.36), (196, 1.1))):
        t = _t(d)
        ff = f * (1 - 0.06 * (t / d) ** 2) if k == 3 else np.full(len(t), float(f))
        if k == 3:
            ff = ff + 7 * np.sin(2 * np.pi * 6 * t) * np.minimum(1, t / 0.3)
        wah = np.linspace(500, 1500, 32) if k < 3 else np.concatenate([np.linspace(500, 1500, 16), np.linspace(1500, 400, 16)])
        x = _band_sweep(_saw(ff, 14), wah, q=1.1) * np.minimum(1, t / 0.03) * np.minimum(1, (d - t) / 0.06 + 0.02)
        notes.append(x)
    return _pan(np.tanh(1.6 * _seq(notes, 0.04)) * 0.8, 0.0)


def rimshot(rng):
    """Ba-dum-tss: two tom hits and a crash."""
    def tom(f):
        t = _t(0.22)
        return np.sin(2 * np.pi * np.cumsum(f * (1 + 0.5 * np.exp(-t / 0.02))) / SR) * _envd(t, 0.002, 0.09)
    t = _t(1.1)
    crash = _highpass(_noise(len(t), rng), 4000) * _envd(t, 0.002, 0.35) * 0.6
    snare = _highpass(_noise(int(0.12 * SR), rng), 1500) * _envd(_t(0.12), 0.001, 0.04) * 0.5
    a, b = tom(180), tom(120)
    b[: len(snare)] += snare
    return _pan(np.tanh(1.2 * _seq([a, b, crash], 0.03)) * 0.8, 0.0)


def crickets(rng, dur=2.4):
    """Awkward-silence crickets: bursts of 4.4 kHz chirps."""
    t = _t(dur)
    x = np.zeros(len(t))
    for start in np.arange(0.1, dur - 0.3, 0.55) + rng.uniform(-0.05, 0.05, int(np.ceil((dur - 0.4) / 0.55))):
        for k in range(3):
            i = int((start + k * 0.045) * SR)
            n = int(0.03 * SR)
            if i + n < len(x):
                tt = np.arange(n) / SR
                x[i:i + n] += np.sin(2 * np.pi * 4400 * tt) * np.sin(np.pi * tt / 0.03) ** 2
    st = np.stack([x, np.roll(x, int(0.21 * SR)) * 0.6], 1)
    return st * 0.5


def clown_honk(rng):
    """Bicycle/clown horn honk-honk."""
    def honk():
        t = _t(0.22)
        return _formant(_saw(np.full(len(t), 370.0), 30), [(900, 200, 1.0), (2200, 300, 0.6)]) * _envd(t, 0.01, 0.2)
    return _pan(np.tanh(2.0 * _seq([honk(), honk()], 0.08)) * 0.7, 0.0)


def bonk(rng):
    """Cartoon head bonk: hollow wood knock with a pitch drop."""
    t = _t(0.35)
    f = 620 * np.exp(-t / 0.25)
    x = _tone(f, t, ((1, 1.0), (2.7, 0.4))) * _envd(t, 0.001, 0.07) + _lowpass(_noise(len(t), rng), 2500) * _envd(t, 0.001, 0.01)
    return _pan(np.tanh(1.5 * x) * 0.85, 0.0)


def slap(rng):
    """Face slap: sharp skin crack, short room."""
    t = _t(0.3)
    x = _band_sweep(_noise(len(t), rng), np.full(8, 2600.0), q=0.8) * _envd(t, 0.0008, 0.03)
    x += np.sin(2 * np.pi * 160 * t) * _envd(t, 0.001, 0.03) * 0.4
    return _pan(np.tanh(2.2 * x) * 0.9, rng.uniform(-0.2, 0.2))


def punch_cartoon(rng):
    """Cartoon punch: whoosh-in and a meaty low thwack."""
    t1, t2 = _t(0.12), _t(0.35)
    w = _band_sweep(_noise(len(t1), rng), np.linspace(800, 3000, 8), q=1.5) * np.linspace(0, 1, len(t1)) * 0.5
    h = np.sin(2 * np.pi * np.cumsum(140 * np.exp(-t2 / 0.08) + 50) / SR) * _envd(t2, 0.001, 0.09)
    h += _lowpass(_noise(len(t2), rng), 1800) * _envd(t2, 0.001, 0.02) * 0.8
    return _pan(np.tanh(1.8 * np.concatenate([w, h])) * 0.9, 0.0)


def whip_crack(rng):
    """Whip crack: rising swish into a sharp snap."""
    t1 = _t(0.18)
    sw = _band_sweep(_noise(len(t1), rng), np.linspace(600, 5000, 8), q=1.2) * np.linspace(0, 1, len(t1)) ** 2 * 0.5
    t2 = _t(0.25)
    snap = _highpass(_noise(len(t2), rng), 2500) * _envd(t2, 0.0005, 0.015) * 1.4
    return _pan(np.concatenate([sw, snap]), 0.1)


def fart(rng):
    """Cartoon fart: low buzzy flutter with a falling pitch."""
    t = _t(0.7)
    f = 95 - 30 * t / t[-1] + 12 * np.sin(2 * np.pi * 23 * t)
    x = _lowpass(_saw(f, 20), 900) * (0.6 + 0.4 * np.sign(np.sin(2 * np.pi * 31 * t))) * _envd(t, 0.01, 0.5)
    return _pan(np.tanh(2.0 * x) * 0.8, 0.0)


def squeak(rng):
    """Rubber-toy squeak (up-down)."""
    t = _t(0.25)
    f = 1800 + 900 * np.sin(np.pi * t / t[-1])
    return _pan(_tone(f, t, ((1, 1.0), (2, 0.3))) * np.sin(np.pi * t / t[-1]) * 0.6, 0.0)


def tada(rng):
    """Ta-da! short major brass stab."""
    def chord(d, freqs):
        t = _t(d)
        return sum(_lowpass(_saw(np.full(len(t), f), 16), 3000) for f in freqs) * np.minimum(1, t / 0.01) * np.exp(-t / (d * 0.8))
    return _pan(np.tanh(0.7 * _seq([chord(0.14, (392, 494, 587)), chord(0.9, (523, 659, 784))], 0.02)) * 0.8, 0.0)


def _chip(notes, step=0.09, duty=0.5):
    out = []
    for f in notes:
        t = _t(step)
        out.append(np.sign(np.sin(2 * np.pi * f * t) - (1 - 2 * duty)) * np.exp(-t / 0.2) * 0.35)
    return np.concatenate(out)


def game_over(rng):
    """8-bit game-over: falling chiptune run."""
    return _pan(_lowpass(_chip((523, 494, 466, 440, 415, 392, 330, 262), 0.12), 6000), 0.0)


def victory_jingle(rng):
    """8-bit victory: rising arpeggio and a held top note."""
    x = np.concatenate([_chip((523, 659, 784, 1047), 0.08), _chip((1047,), 0.5)])
    return _pan(_lowpass(x, 7000), 0.0)


def alert_bang(rng):
    """Stealth-game style '!' alert: bright two-tone stab (generic, not any game's sample)."""
    t = _t(0.5)
    x = _tone(np.full(len(t), 1318.0), t, ((1, 1.0), (1.5, 0.6), (2, 0.3))) * _envd(t, 0.002, 0.18)
    return _pan(np.tanh(1.5 * x) * 0.7, 0.0)


def wrong_chord(rng):
    """Generic computer 'error' chord: two short dissonant beeps."""
    def beep(fs, d=0.16):
        t = _t(d)
        return sum(np.sin(2 * np.pi * f * t) for f in fs) * np.minimum(1, t / 0.005) * np.minimum(1, (d - t) / 0.02)
    return _pan(_seq([beep((622, 659)), beep((466, 494), 0.3)], 0.05) * 0.35, 0.0)


def drumroll(rng, dur=2.2):
    """Snare roll building to a crash."""
    t = _t(dur)
    rate = 18 + 10 * t / dur
    hits = (np.sin(2 * np.pi * np.cumsum(rate) / SR) > 0.95).astype(float)
    x = _band_sweep(_noise(len(t), rng), np.full(16, 2200.0), q=0.7) * np.convolve(hits, np.exp(-np.arange(400) / 80), "same") * (0.4 + 0.6 * t / dur)
    tc = _t(1.0)
    crash = _highpass(_noise(len(tc), rng), 3500) * _envd(tc, 0.002, 0.4)
    return _pan(np.concatenate([x * 0.6, crash * 0.8]), 0.0)


def gong(rng):
    """Big gong: inharmonic shimmer swelling and ringing."""
    t = _t(3.0)
    x = sum(np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) * np.exp(-t / dcy) for f, dcy in ((110, 2.5), (173, 2.0), (247, 1.6), (331, 1.2), (523, 0.9), (811, 0.6)))
    x *= np.minimum(1, t / 0.02) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
    return _pan(np.tanh(0.6 * x) * 0.8, 0.0)


def fanfare(rng):
    """Short royal brass fanfare (winner, reveal)."""
    def note(f, d):
        t = _t(d)
        return _lowpass(_saw(np.full(len(t), f), 18), 3500) * np.minimum(1, t / 0.015) * np.minimum(1, (d - t) / 0.03 + 0.05)
    x = _seq([note(392, 0.12), note(392, 0.12), note(392, 0.12), note(523, 0.7)], 0.03)
    return _pan(np.tanh(0.8 * x) * 0.75, 0.0)


def harp_heaven(rng):
    """Heaven's gates: rising harp glissando over a soft choir-like pad."""
    notes = 262 * 2 ** (np.array([0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24]) / 12)
    t = _t(2.2)
    x = np.zeros(len(t))
    for k, f in enumerate(notes):
        i = int(k * 0.06 * SR)
        tt = t[: len(t) - i]
        x[i:] += np.sin(2 * np.pi * f * tt) * np.exp(-tt / 0.9) * 0.4
    pad = sum(np.sin(2 * np.pi * f * t) for f in (523, 659, 784)) * np.sin(np.pi * t / t[-1]) * 0.12
    return _pan(x + pad, 0.0) * 0.7


def sparkle(rng):
    """Magic twinkle: a shower of high bell pings."""
    t = _t(1.2)
    x = np.zeros(len(t))
    for k in range(14):
        i = int(rng.uniform(0, 0.7) * SR)
        f = rng.uniform(2500, 6000)
        tt = t[: len(t) - i]
        x[i:] += np.sin(2 * np.pi * f * tt) * np.exp(-tt / 0.15) * 0.25
    return np.stack([x, np.roll(x, 300)], 1)


def siren(rng, dur=2.0):
    """Police-style wail (generic two-tone sweep)."""
    t = _t(dur)
    f = 900 + 500 * np.sin(2 * np.pi * 1.2 * t)
    return _pan(np.tanh(1.2 * _tone(f, t, ((1, 1.0), (2, 0.3)))) * 0.35 * np.minimum(1, t / 0.1) * np.minimum(1, (dur - t) / 0.2), 0.0)


def alarm_nuke(rng, dur=2.4):
    """Klaxon alarm: buzzy rising 'whoop' pulses."""
    t = _t(dur)
    ph = (t % 0.6) / 0.6
    f = 300 + 500 * ph
    x = np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * (ph < 0.85) * 0.3
    return _pan(_lowpass(x, 3000) * np.minimum(1, (dur - t) / 0.1), 0.0)


def bass_boost(rng):
    """808 bass-boost boom: distorted sub that rings out (the 'bass boosted' meme hit)."""
    t = _t(1.4)
    f = 55 + 90 * np.exp(-t / 0.03)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * _envd(t, 0.001, 0.7)
    return _pan(np.tanh(4.0 * x) * 0.9, 0.0)


def explosion(rng):
    """Explosion: noise burst with a sub thump and a long rumble."""
    t = _t(2.5)
    x = _lowpass(_noise(len(t), rng, "pink"), 1800) * _envd(t, 0.003, 0.7)
    x += np.sin(2 * np.pi * np.cumsum(60 * np.exp(-t / 0.3) + 25) / SR) * _envd(t, 0.002, 0.5)
    return _pan(np.tanh(1.5 * x) * 0.9, 0.0)


def glass_break(rng):
    """Glass shatter: bright crack and tinkling shards."""
    t = _t(1.4)
    x = _highpass(_noise(len(t), rng), 3000) * _envd(t, 0.001, 0.05)
    for k in range(30):
        i = int(rng.uniform(0.02, 0.9) * SR)
        f = rng.uniform(3000, 9000)
        tt = t[: len(t) - i]
        x[i:] += np.sin(2 * np.pi * f * tt) * np.exp(-tt / 0.05) * rng.uniform(0.05, 0.3)
    return _pan(x * 0.7, rng.uniform(-0.3, 0.3))


def applause(rng, dur=3.0):
    """Crowd applause: many random hand claps, swelling and fading."""
    t = _t(dur)
    x = np.zeros(len(t))
    clap = _band_sweep(_noise(int(0.02 * SR), rng), np.full(4, 1800.0), q=0.6) * np.exp(-np.arange(int(0.02 * SR)) / 150)
    for i in rng.integers(0, len(t) - len(clap), int(dur * 220)):
        x[i:i + len(clap)] += clap * rng.uniform(0.2, 1.0)
    shape = np.minimum(1, t / 0.4) * np.minimum(1, (dur - t) / 0.8)
    st = np.stack([x, np.roll(x, 1777)], 1) * shape[:, None]
    return st / (np.abs(st).max() + 1e-9) * 0.7


def rizz_shimmer(rng):
    """'Rizz' hit: deep bass bwamp under a bright shimmering chord swell."""
    t = _t(1.6)
    sub = np.sin(2 * np.pi * np.cumsum(70 + 40 * np.exp(-t / 0.05)) / SR) * _envd(t, 0.003, 0.5)
    sh = sum(np.sin(2 * np.pi * f * t + 3 * np.sin(2 * np.pi * 5.5 * t)) for f in (880, 1109, 1319, 1760)) * np.minimum(1, t / 0.08) * np.exp(-t / 0.7) * 0.15
    x = np.tanh(2.0 * sub) * 0.7 + sh
    return np.stack([x, x + np.roll(sh, 400) * 0.3], 1) * 0.8


def deep_bong(rng):
    """Deep single bell 'bong' (dramatic beat, generic chime, not any brand's)."""
    t = _t(2.2)
    x = sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t / d) for f, a, d in ((98, 1.0, 1.4), (196, 0.5, 1.0), (247, 0.35, 0.8), (392, 0.25, 0.5), (587, 0.15, 0.3)))
    x *= np.minimum(1, t / 0.004)
    return _pan(np.tanh(1.3 * x) * 0.85, 0.0)


def _crowd_voice(rng, t, f0, formants, gate):
    f = f0 * (1 + 0.03 * np.sin(2 * np.pi * rng.uniform(4, 7) * t + rng.uniform(0, 6)))
    return _formant(_saw(f, 20), formants) * gate


def crowd_ooh(rng, dur=2.6):
    """Fallback crowd 'ooooh': many detuned voices on an 'oo' vowel, swelling then falling."""
    t = _t(dur)
    shape = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 1.5
    x = sum(_crowd_voice(rng, t, rng.uniform(110, 260) * (1 - 0.12 * t / dur), [(320, 120, 1.0), (800, 200, 0.4)], 1.0) for _ in range(14))
    x = x * shape + _lowpass(_noise(len(t), rng, "pink"), 1500) * shape * 0.15
    x = x / (np.abs(x).max() + 1e-9)
    return np.stack([x, np.roll(x, 900)], 1) * 0.8


def crowd_laugh(rng, dur=3.0):
    """Fallback audience laugh: voices pulsing 'ha' at 4-6 Hz, staggered, with a decaying tail."""
    t = _t(dur)
    x = np.zeros(len(t))
    for _ in range(12):
        rate, ph = rng.uniform(4, 6.5), rng.uniform(0, 6)
        gate = np.clip(np.sin(2 * np.pi * rate * t + ph), 0, None) ** 2
        start = rng.uniform(0, 0.4)
        gate *= (t > start) * np.exp(-np.clip(t - start, 0, None) / rng.uniform(1.0, 2.2))
        x += _crowd_voice(rng, t, rng.uniform(160, 330), [(750, 150, 1.0), (1250, 200, 0.6)], gate)
    x += _highpass(_noise(len(t), rng), 2000) * np.exp(-t / 1.5) * 0.05
    x = x / (np.abs(x).max() + 1e-9)
    return np.stack([x, np.roll(x, 1100)], 1) * 0.8


def amb_rain(rng, dur=20.0):
    t = _t(dur)
    bed = _lowpass(_noise(len(t), rng, "pink"), 5000) * 0.5
    drops = np.zeros(len(t))
    idx = rng.integers(0, len(t) - 400, int(dur * 120))
    for i in idx:
        drops[i : i + 200] += np.exp(-np.arange(200) / 30) * rng.uniform(0.05, 0.3) * rng.choice([-1, 1])
    x = bed + _highpass(drops, 2000)
    st = np.stack([x, np.roll(x, 2400)], 1)
    return _loopify(st)


# ---------------------------------------------------------------- music beds

def _loopify(x: np.ndarray, xf: float = 1.5) -> np.ndarray:
    """Crossfade the head into the tail so `-stream_loop` is seamless at the wrap."""
    n = int(xf * SR)
    if len(x) <= 2 * n:
        return x
    out = x[n:].copy()
    fade = np.linspace(0, 1, n)
    fade = fade[:, None] if x.ndim == 2 else fade
    out[-n:] = out[-n:] * (1 - fade) + x[:n] * fade
    return out


def drone(rng, dur=64.0, mood="dark"):
    t = _t(dur)
    roots = {"dark": [73.42, 110.0, 146.83, 87.31], "tense": [61.74, 92.5, 123.47, 130.81], "warm": [65.41, 98.0, 130.81, 164.81]}[mood]
    voices = []
    for k, f0 in enumerate(roots):
        lfo_p = dur / (2 + k)  # periods divide the loop: seamless
        amp = 0.55 + 0.45 * np.sin(2 * np.pi * t / lfo_p + rng.uniform(0, 6.28))
        if k == 3:  # the colour note breathes in and out
            amp *= 0.5 + 0.5 * np.sin(2 * np.pi * t / dur * 2 - np.pi / 2)
        f = f0 * (1 + 0.002 * np.sin(2 * np.pi * t / (dur / 3) + k))
        v = _saw(f, 12) * 0.5 + np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.8
        voices.append(_lowpass(v, 700 + 250 * k) * amp)
    pad = sum(voices) / len(voices)
    wind = _band_sweep(_noise(len(t), rng, "pink"), 500 + 300 * np.sin(np.linspace(0, 4 * np.pi, 400)), q=0.8) * 0.12
    if mood == "tense":  # slow 70 bpm pulse under the cluster
        beat = 60 / 70
        tt = np.mod(t, beat)
        pad += np.sin(2 * np.pi * 52 * tt) * np.exp(-tt / 0.18) * 0.7
    x = _reverb(np.stack([pad + wind, pad * 0.97 + np.roll(wind, 1200)], 1), rng, 3.0, 0.35)
    return _loopify(x)


def pulse_low(rng, dur=64.0):
    t = _t(dur)
    beat = 60 / 68
    tt = np.mod(t, beat)
    tt2 = np.mod(t - 0.28, beat)
    kick = np.sin(2 * np.pi * (45 + 40 * np.exp(-tt / 0.03)) * tt) * np.exp(-tt / 0.22)
    kick2 = np.sin(2 * np.pi * (45 + 40 * np.exp(-tt2 / 0.03)) * tt2) * np.exp(-tt2 / 0.15) * 0.55 * (t >= 0.28)
    sub = np.sin(2 * np.pi * 36.7 * t) * 0.25 * (0.6 + 0.4 * np.sin(2 * np.pi * t / dur * 4))
    x = np.tanh(1.2 * (kick + kick2 + sub))
    return _loopify(_reverb(np.stack([x, x], 1), rng, 1.5, 0.15))


def _pluck(f: float, n: int, decay: float = 1.6, bright: float = 0.35) -> np.ndarray:
    """A soft piano-ish note: a few decaying partials, hammer-soft attack."""
    t = np.arange(n) / SR
    x = sum((bright ** (h - 1)) * np.sin(2 * np.pi * f * h * t * (1 + 0.0004 * h * h)) * np.exp(-t * h / decay)
            for h in range(1, 6))
    return x * np.minimum(1.0, t / 0.006)


def _place(out: np.ndarray, x: np.ndarray, at: int) -> None:
    """Add x at sample `at`, wrapping round the loop so the tail of the last note lands at the head."""
    n = len(out)
    for k in range(0, len(x), n):
        seg = x[k:k + n]
        a = (at + k) % n
        first = min(len(seg), n - a)
        out[a:a + first] += seg[:first]
        if first < len(seg):
            out[: len(seg) - first] += seg[first:]


def piano_sparse(rng, dur=64.0):
    """Melancholy explainer bed: one soft note every 1-2 bars over a low A minor fifth (the 'sad recap' colour)."""
    n = int(dur * SR)
    out = np.zeros(n)
    scale = [220.0, 261.63, 293.66, 329.63, 392.0, 440.0, 523.25]
    beat = dur / 48  # 45 bpm-ish grid that divides the loop
    k = 0
    while k < 48:
        f = scale[int(rng.integers(0, len(scale)))]
        _place(out, _pluck(f, int(4.5 * SR)) * rng.uniform(0.45, 0.8), int(k * beat * SR))
        if rng.random() < 0.3:  # a quiet fifth below, sometimes
            _place(out, _pluck(f / 1.5, int(4.0 * SR), 2.0, 0.2) * 0.35, int(k * beat * SR))
        k += int(rng.choice([2, 3, 4]))
    t = _t(dur)
    pad = (np.sin(2 * np.pi * 55 * t) + 0.6 * np.sin(2 * np.pi * 82.41 * t)) * 0.18 * (0.7 + 0.3 * np.sin(2 * np.pi * t / dur * 2))
    x = out * 0.6 + pad
    return _loopify(_reverb(np.stack([x, np.roll(x, 900)], 1), rng, 3.5, 0.45))


def tick_suspense(rng, dur=64.0):
    """Investigation bed: a dry clock tick (60 bpm, every 4th accented) over a low, slowly beating string cluster."""
    t = _t(dur)
    tt = np.mod(t, 1.0)
    acc = np.where(np.mod(np.floor(t), 4) == 0, 1.0, 0.55)
    tick = _highpass(np.sin(2 * np.pi * 2400 * tt) * np.exp(-tt / 0.006), 1500) * acc * 0.5
    cluster = sum(_saw(np.full(len(t), f) * (1 + 0.003 * np.sin(2 * np.pi * t / (dur / (k + 2)))), 10)
                  for k, f in enumerate([58.27, 61.74, 87.31]))
    cl = _lowpass(cluster, 520) * 0.18 * (0.6 + 0.4 * np.sin(2 * np.pi * t / dur * 2))
    x = tick + cl
    return _loopify(_reverb(np.stack([x, np.roll(x, 600)], 1), rng, 1.8, 0.2))


def arp_mystery(rng, dur=64.0):
    """Reveal/mystery bed: a slow minor-seventh arpeggio (eighths at 90 bpm), dark low-passed, sub note per bar."""
    n = int(dur * SR)
    out = np.zeros(n)
    step = 60 / 90 / 2
    chords = [[110.0, 130.81, 164.81, 196.0], [98.0, 116.54, 146.83, 174.61], [87.31, 110.0, 130.81, 164.81], [82.41, 98.0, 123.47, 146.83]]
    steps = int(round(dur / step))
    for k in range(steps):
        ch = chords[(k // 16) % len(chords)]
        f = ch[[0, 1, 2, 3, 2, 1, 2, 3][k % 8]] * 2
        _place(out, _pluck(f, int(1.4 * SR), 0.9, 0.5) * (0.5 if k % 2 else 0.7), int(k * step * SR))
        if k % 16 == 0:
            _place(out, _pluck(ch[0] / 2, int(5.0 * SR), 3.0, 0.15) * 0.8, int(k * step * SR))
    x = _lowpass(out, 1800)
    return _loopify(_reverb(np.stack([x, np.roll(x, 1500)], 1), rng, 2.6, 0.4))


def strings_swell(rng, dur=64.0):
    """Climax/emotion bed: detuned string pad that swells over 8 s phrases through i - VI - III - VII in D minor."""
    t = _t(dur)
    phrase = dur / 8
    chords = [[73.42, 110.0, 146.83, 174.61], [58.27, 87.31, 116.54, 146.83], [87.31, 130.81, 174.61, 220.0], [65.41, 98.0, 130.81, 164.81]]
    x = np.zeros(len(t))
    idx = (np.floor(t / phrase).astype(int)) % len(chords)
    env = np.sin(np.pi * np.mod(t, phrase) / phrase) ** 1.5
    for v in range(4):
        f = np.array([c[v] for c in chords])[idx]
        for det in (-0.004, 0.0, 0.0045):
            x += _saw(f * (1 + det), 8)
    x = _lowpass(x, 1200) * env * 0.12
    return _loopify(_reverb(np.stack([x, np.roll(x, 2000)], 1), rng, 3.5, 0.5))


def comedy_bounce(rng, dur=64.0):
    """Upbeat bouncy major-key pizzicato comedy groove (112 bpm, loops cleanly)."""
    n = int(dur * SR)
    out = np.zeros(n)
    bass_prog = [130.81, 196.00, 164.81, 146.83]  # C - G - E - D bouncy bass
    lead = [523.25, 659.25, 783.99, 659.25, 587.33, 659.25, 523.25, 392.00]
    step = dur / 128
    for k in range(128):
        at = int(k * step * SR)
        if k % 2 == 0:
            bf = bass_prog[(k // 8) % len(bass_prog)]
            _place(out, _pluck(bf, int(0.38 * SR), 0.35, 0.25) * 0.65, at)
        if k % 2 == 1 or k % 4 == 0:
            lf = lead[k % len(lead)]
            _place(out, _pluck(lf, int(0.28 * SR), 0.24, 0.50) * (0.45 if k % 2 else 0.32), at)
    x = _lowpass(out, 2800)
    return _loopify(_reverb(np.stack([x, np.roll(x, 750)], 1), rng, 1.2, 0.16))


# ---- short-form / streamer / product set (2026-12-09): synthesized here, so CC0 and Content-ID clean


def bleep(rng):
    """Broadcast censor bleep, 1 kHz, 0.5 s with soft edges."""
    t = _t(0.5)
    return _pan(np.sin(2 * np.pi * 1000.0 * t) * np.minimum(1.0, np.minimum(t, 0.5 - t) / 0.006) * 0.55, 0.0)


def airhorn(rng):
    """Stadium air horn: stacked detuned saws, three blasts."""
    t = _t(1.1)
    f = np.full_like(t, 440.0) * (1 + 0.004 * np.sin(2 * np.pi * 5 * t))
    x = sum(_saw(f * m, 14) for m in (1.0, 1.006, 1.5, 0.5)) / 3
    gate = sum(((t >= a) & (t < a + d)).astype(float) for a, d in ((0.0, 0.16), (0.22, 0.16), (0.44, 0.62)))
    gate = _lowpass(gate, 60)
    return _pan(np.tanh(_lowpass(x, 3800) * gate * 1.6) * 0.8, 0.0)


def cash_register(rng):
    """Ka-ching: drawer clack + two bright bell partials (deals, prices)."""
    t = _t(0.9)
    clack = _highpass(_noise(len(t), rng), 1500) * np.exp(-t / 0.02)
    bell = sum(np.sin(2 * np.pi * f * t) * np.exp(-np.maximum(t - 0.08, 0) / 0.35) * (t >= 0.08) for f in (2637.0, 3520.0, 5274.0))
    return _pan(clack * 0.8 + bell * 0.32, 0.1)


def slide_whistle_up(rng):
    """Comic rising slide whistle."""
    t = _t(0.6)
    f = 500.0 * 2 ** (2.2 * (t / 0.6) ** 1.4)
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.minimum(1.0, t / 0.03) * np.exp(-np.maximum(t - 0.5, 0) / 0.05)
    return _pan(x * 0.7, 0.0)


def slide_whistle_down(rng):
    """Comic falling slide whistle (fail, deflate)."""
    return slide_whistle_up(rng)[::-1].copy()


def dun_dun(rng):
    """Two low dramatic stabs (reveal, 'uh oh')."""
    t = _t(1.6)
    def stab(f, at):
        u = np.maximum(t - at, 0)
        return (t >= at) * (_saw(np.full_like(t, f), 10) * 0.6 + np.sin(2 * np.pi * f / 2 * t)) * np.exp(-u / 0.45) * np.minimum(1.0, u / 0.01)
    return _pan(_lowpass(stab(98.0, 0.0) + stab(92.5, 0.55), 1800) * 0.7, 0.0)


def error_buzz(rng):
    """Game-show wrong-answer buzzer."""
    t = _t(0.7)
    x = np.sign(np.sin(2 * np.pi * 110 * t)) * 0.5 + np.sign(np.sin(2 * np.pi * 116 * t)) * 0.5
    return _pan(_lowpass(x, 2400) * np.minimum(1.0, t / 0.01) * np.exp(-np.maximum(t - 0.55, 0) / 0.04) * 0.5, 0.0)


def level_up(rng):
    """8-bit level-up arpeggio (win, upgrade, unlock)."""
    t = _t(0.62)
    notes = [523.25, 659.25, 783.99, 1046.5]
    f = np.array([notes[min(3, int(x / 0.11))] for x in t])
    x = np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * 0.35 * np.exp(-np.maximum(t - 0.44, 0) / 0.08)
    return _pan(x, 0.0)


def coin(rng):
    """8-bit coin pickup."""
    t = _t(0.35)
    f = np.where(t < 0.06, 987.77, 1318.5)
    return _pan(np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * 0.32 * np.exp(-np.maximum(t - 0.06, 0) / 0.12), 0.0)


def notif_ping(rng):
    """Phone notification ping (chat, DM, alert)."""
    t = _t(0.5)
    x = np.sin(2 * np.pi * 1760 * t) * np.exp(-t / 0.12) + 0.6 * np.sin(2 * np.pi * 2637 * t) * np.exp(-np.maximum(t - 0.09, 0) / 0.1) * (t >= 0.09)
    return _pan(x * 0.5 * np.minimum(1.0, t / 0.003), 0.0)


def heartbeat(rng):
    """Two low thumps (tension, close call)."""
    t = _t(0.9)
    def th(at):
        u = np.maximum(t - at, 0)
        return (t >= at) * np.sin(2 * np.pi * (55 + 30 * np.exp(-u / 0.03)) * u) * np.exp(-u / 0.09)
    return _pan(th(0.0) + 0.8 * th(0.24), 0.0)


def typing(rng):
    """Keyboard typing burst (chat, search, writing)."""
    t = _t(1.2)
    x = np.zeros_like(t)
    at = 0.0
    while at < 1.1:
        i = int(at * SR)
        n = min(len(t) - i, int(0.03 * SR))
        x[i : i + n] += _highpass(_noise(n, rng), 2000) * np.exp(-np.arange(n) / (0.006 * SR)) * rng.uniform(0.5, 1.0)
        at += rng.uniform(0.06, 0.14)
    return _pan(x * 0.6, rng.uniform(-0.2, 0.2))


def swish_up(rng):
    """Short rising swish for vertical swipes (slide_up)."""
    t = _t(0.35)
    n = _band_sweep(_noise(len(t), rng, "pink"), np.linspace(600, 6000, 64), q=1.6)
    return _pan(n * np.sin(np.pi * t / 0.35) ** 2 * 0.9, 0.0)

SFX_GEN = {
    "whoosh_fast": lambda r: whoosh(r, False),
    "whoosh_heavy": lambda r: whoosh(r, True),
    "hit_sub": hit_sub,
    "braam": braam,
    "riser_short": lambda r: riser(r, 1.8),
    "riser_vacuum": lambda r: riser(r, 2.0),
    "sub_drop": sub_drop,
    "pop_soft": pop_soft,
    "ui_click": ui_click,
    "shutter": shutter,
    "tick_clock": tick_clock,
    "foley_paper": foley_paper,
    "glitch_zap": glitch_zap,
    "vine_boom": vine_boom,
    "record_scratch": record_scratch,
    "boing_pop": boing_pop,
    "ding_bell": ding_bell,
    "bruh_drop": bruh_drop,
    "fahhh": fahhh,
    "metal_pipe": metal_pipe,
    "boowomp": boowomp,
    "bruh_real": bruh_real,
    "cartoon_slip": cartoon_slip,
    "sad_trombone": sad_trombone,
    "rimshot": rimshot,
    "crickets": crickets,
    "clown_honk": clown_honk,
    "bonk": bonk,
    "slap": slap,
    "punch_cartoon": punch_cartoon,
    "whip_crack": whip_crack,
    "fart": fart,
    "squeak": squeak,
    "tada": tada,
    "game_over": game_over,
    "victory_jingle": victory_jingle,
    "alert_bang": alert_bang,
    "wrong_chord": wrong_chord,
    "drumroll": drumroll,
    "gong": gong,
    "fanfare": fanfare,
    "harp_heaven": harp_heaven,
    "sparkle": sparkle,
    "siren": siren,
    "alarm_nuke": alarm_nuke,
    "bass_boost": bass_boost,
    "explosion": explosion,
    "glass_break": glass_break,
    "applause": applause,
    "rizz_shimmer": rizz_shimmer,
    "deep_bong": deep_bong,
    "crowd_ooh": crowd_ooh,
    "crowd_laugh": crowd_laugh,
    "amb_drone": lambda r: drone(r, 20.0, "dark"),
    "amb_rain": amb_rain,
    "bleep": bleep,
    "airhorn": airhorn,
    "cash_register": cash_register,
    "slide_whistle_up": slide_whistle_up,
    "slide_whistle_down": slide_whistle_down,
    "dun_dun": dun_dun,
    "error_buzz": error_buzz,
    "level_up": level_up,
    "coin": coin,
    "notif_ping": notif_ping,
    "heartbeat": heartbeat,
    "typing": typing,
    "swish_up": swish_up,
}

MUSIC_GEN = {
    "drone_dark": lambda r: drone(r, 64.0, "dark"),
    "drone_tense": lambda r: drone(r, 64.0, "tense"),
    "drone_warm": lambda r: drone(r, 64.0, "warm"),
    "pulse_low": pulse_low,
    "piano_sparse": piano_sparse,
    "tick_suspense": tick_suspense,
    "arp_mystery": arp_mystery,
    "strings_swell": strings_swell,
    "comedy_bounce": comedy_bounce,
}
