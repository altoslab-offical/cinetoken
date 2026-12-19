"""Dialogue stems: lift an actor's line out of the film's mix (score and effects removed).

Model: HTDemucs (Rouard, Massa, Defossez 2023) via the `demucs` package. Licence status,
checked 2026-12-05: the code is MIT; the official repo states "Demucs is released under
the MIT license" and the author's Hugging Face card for the weights says MIT; the
weights were trained on MUSDB-HQ (a research dataset) plus internal data. No separate
non-commercial weight licence is published, unlike several later separation models.
This is a mixing tool for dialogue clarity. It does not make a use fair, and a separated
line is still the film's audio: Content ID can still match it.

Speech is not singing, but HTDemucs' "vocals" source holds film dialogue well; the
other three sources (drums, bass, other) carry score and most effects. The line is
separated with 2 s of context on each side (separation is worse at the edges), cached
as float32 .npy keyed by source file, window and model.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import ffmpeg

MODEL = "htdemucs"
PAD = 2.0
SR_MODEL = 44100
SR = 48000
_model = None


def available() -> bool:
    from importlib.util import find_spec

    return find_spec("demucs") is not None and find_spec("torch") is not None


def _device():
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def _get_model():
    global _model
    if _model is None:
        from demucs.pretrained import get_model

        _model = get_model(MODEL)
        _model.eval()
        try:  # keep the weights on the device: apply_model otherwise copies them there and back on every call
            _model.to(_device())
        except Exception:
            pass
    return _model


def separate(x: np.ndarray, sr: int = SR_MODEL, shifts: int = 1) -> dict[str, np.ndarray]:
    """x: float32 (n, 2) at 44.1 kHz -> {source: (n, 2)}. shifts=0 is deterministic (use it to measure);
    shifts=1 adds one random time shift (slightly cleaner, but the output differs run to run)."""
    import torch
    from demucs.apply import apply_model

    m = _get_model()
    wav = torch.from_numpy(np.ascontiguousarray(x.T)).float()
    ref = wav.mean(0)
    mu, sd = ref.mean(), ref.std() + 1e-8
    wav = (wav - mu) / sd
    with torch.no_grad():
        for dev in (_device(), "cpu"):
            try:
                out = apply_model(m, wav[None], device=dev, split=True, overlap=0.25, shifts=shifts, progress=False)[0]
                break
            except Exception:  # some MPS builds miss an op: fall back to CPU
                if dev == "cpu":
                    raise
    out = out * sd + mu
    return {name: out[i].cpu().numpy().T.astype(np.float32) for i, name in enumerate(m.sources)}


def rest_db(x: np.ndarray, cache: Path) -> float:
    """Non-vocal (drums + bass + other) RMS in dBFS of a mono 44.1 kHz clip re-separated with shifts=0 (C4's
    measurement). Deterministic, so the number is cached under a hash of the model and the exact samples: a cut
    re-checked after a patch only separates the lines whose audio changed."""
    import json

    x = np.ascontiguousarray(x, dtype=np.float32)
    key = hashlib.sha256(f"{MODEL}|rest_db|shifts=0|{x.shape}|".encode() + x.tobytes()).hexdigest()[:24]
    f = cache / "stems" / f"rest_{key}.json"
    try:
        return float(json.loads(f.read_text())["rest_db"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    src = separate(np.stack([x, x], 1), shifts=0)
    rest = sum(v for k, v in src.items() if k != "vocals").mean(1)
    db = 20 * np.log10(float(np.sqrt(np.mean(rest.astype(np.float64) ** 2))) + 1e-12)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"rest_db": db}))
    return db


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    n_out = int(round(len(x) * sr_out / sr_in))
    t_in = np.arange(len(x)) / sr_in
    t_out = np.arange(n_out) / sr_out
    return np.stack([np.interp(t_out, t_in, x[:, c]) for c in range(x.shape[1])], 1).astype(np.float32)


def stems(path: str, t: float, dur: float, cache: Path) -> dict[str, np.ndarray]:
    """{'vocals', 'rest', 'mix'}: stereo float32 at 48 kHz for [t, t + dur] of the file."""
    key = hashlib.sha256(repr((MODEL, path, Path(path).stat().st_mtime_ns, round(t, 4), round(dur, 4))).encode()).hexdigest()[:20]
    d = cache / "stems"
    f = d / f"{key}.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    d.mkdir(parents=True, exist_ok=True)
    a = max(0.0, t - PAD)
    lead = t - a
    x = ffmpeg.decode_audio(path, sr=SR_MODEL, mono=False, start=a, dur=dur + lead + PAD)
    src = separate(x)
    voc = src["vocals"]
    rest = sum(v for k, v in src.items() if k != "vocals")
    i0, n = int(round(lead * SR_MODEL)), int(round(dur * SR_MODEL))
    out = {k: _resample(v[i0 : i0 + n], SR_MODEL, SR) for k, v in (("vocals", voc), ("rest", rest), ("mix", x))}
    np.savez(f, **out)
    return out


def room_ir(rt60: float = 0.38, predelay: float = 0.012, sr: int = SR, seed: int = 3) -> np.ndarray:
    """A small, dark synthetic room: exponentially decaying noise, low-passed tail."""
    n = int(sr * (predelay + rt60 * 1.2))
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sr
    ir = rng.standard_normal(n) * np.exp(-6.91 * np.maximum(t - predelay, 0) / rt60)
    ir[: int(predelay * sr)] = 0
    # one-pole low-pass that closes over time (air absorption)
    y = np.zeros(n)
    acc = 0.0
    for i in range(n):
        a = 0.35 + 0.55 * min(1.0, t[i] / rt60)
        acc = acc * a + ir[i] * (1 - a)
        y[i] = acc
    return (y / (np.sqrt(np.sum(y**2)) + 1e-12)).astype(np.float32)


def reverb(x: np.ndarray, wet: float = 0.12, ir: np.ndarray | None = None) -> np.ndarray:
    """Mono convolution reverb, equal-loudness wet/dry, tail kept (len grows by the IR)."""
    ir = room_ir() if ir is None else ir
    n = len(x) + len(ir) - 1
    nf = 1 << (n - 1).bit_length()
    w = np.fft.irfft(np.fft.rfft(x, nf) * np.fft.rfft(ir, nf), nf)[:n].astype(np.float32)
    dry = np.concatenate([x, np.zeros(len(ir) - 1, np.float32)])
    rms_d = np.sqrt(np.mean(x**2)) + 1e-9
    rms_w = np.sqrt(np.mean(w[: len(x)] ** 2)) + 1e-9
    return (np.sqrt(1 - wet) * dry + np.sqrt(wet) * w * (rms_d / rms_w)).astype(np.float32)


def dialogue_line(path: str, t: float, dur: float, cache: Path, wet: float = 0.12) -> np.ndarray:
    """Mono 48 kHz dialogue for a line beat: separated, high-passed, light room reverb."""
    s = stems(path, t, dur, cache)
    v = s["vocals"].mean(1)
    import torch
    import torchaudio.functional as AF

    y = AF.highpass_biquad(torch.from_numpy(np.ascontiguousarray(v)), SR, 90.0).numpy()  # rumble the separation leaves
    return reverb(y.astype(np.float32), wet)
