"""Transition shaders in numpy (+ OpenCV for warps): frame = f(A, B, p).

The gl-transitions idea (a pure function of two frames and progress) without an OpenGL
context: headless GL on macOS/CI is the fragile part of that stack, and at ≤ 24 frames
per transition numpy is fast enough (whip with 12-tap motion blur ≈ 60 ms/frame at
1080p on an M3). Every transition eases progress; none is linear.

A, B: float32 (H, W, 3) in [0, 1]. p in [0, 1]. Deterministic for a given seed.
"""

from __future__ import annotations

import numpy as np


def ease_inout(p: float) -> float:
    return 0.5 - 0.5 * np.cos(np.pi * min(max(p, 0.0), 1.0))


def ease_inout_quint(p: float) -> float:
    p = min(max(p, 0.0), 1.0)
    return 16 * p**5 if p < 0.5 else 1 - (-2 * p + 2) ** 5 / 2


def _smooth(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def dissolve(A, B, p, rng):
    e = ease_inout(p)
    return A * (1 - e) + B * e


def dip(A, B, p, rng, color=0.0):
    if p < 0.5:
        e = ease_inout(p * 2)
        return A * (1 - e) + color * e
    e = ease_inout((p - 0.5) * 2)
    return color * (1 - e) + B * e


def whip(A, B, p, rng, direction=-1, taps=12):
    """Both frames slide as one strip; blur = average over the frame's shutter interval."""
    H, W, _ = A.shape
    strip = np.concatenate([A, B], axis=1) if direction < 0 else np.concatenate([B, A], axis=1)
    acc = np.zeros_like(A)
    dp = 0.5 / 10  # shutter: half of a frame interval at ~10 frames per whip
    for k in range(taps):
        q = min(max(p + (k / (taps - 1) - 0.5) * dp * 2, 0.0), 1.0)
        o = int(round(ease_inout_quint(q) * W))
        if direction > 0:
            o = W - o
        acc += strip[:, o : o + W]
    return acc / taps


def zoom_in(A, B, p, rng, taps=8):
    import cv2

    H, W, _ = A.shape
    e = ease_inout_quint(p)
    src, s0 = (A, 1 + 0.6 * e) if e < 0.5 else (B, 1.6 - 0.6 * e)
    strength = np.sin(np.pi * e) * 0.18
    acc = np.zeros_like(A)
    for k in range(taps):
        s = s0 * (1 + strength * k / taps)
        M = np.float32([[s, 0, (1 - s) * W / 2], [0, s, (1 - s) * H / 2]])
        acc += cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    out = acc / taps
    flash = np.exp(-((e - 0.5) / 0.08) ** 2) * 0.25
    return np.clip(out + flash, 0, 1)


def luma_fade(A, B, p, rng):
    lum = A @ np.float32([0.2126, 0.7152, 0.0722])
    e = ease_inout(p)
    edge = 1.15 * e - 0.1
    m = (1 - _smooth(edge - 0.08, edge + 0.08, lum))[..., None]  # a pixel flips once the edge passes its luma: darks melt first
    return A * (1 - m) + B * m


def burn_fade(A, B, p, rng):
    H, W, _ = A.shape
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    leak = np.zeros((H, W), np.float32)
    r = np.random.default_rng(int(rng.integers(1 << 30)))  # fixed blobs per transition
    for _ in range(4):
        cx, cy = r.uniform(0.1, 0.9) * W, r.uniform(0.1, 0.9) * H
        vx = r.uniform(-0.3, 0.3) * W
        rad = r.uniform(0.25, 0.5) * W
        leak += np.exp(-(((x - (cx + vx * p)) ** 2 + (y - cy) ** 2) / (rad * rad)))
    inten = np.sin(np.pi * min(max(p, 0), 1)) ** 0.8 * 1.8
    glow = np.clip(leak * inten, 0, None)[..., None]
    color = np.float32([1.0, 0.55, 0.22])
    base = A if p < 0.5 else B
    hot = 1 - (1 - base) * (1 - np.clip(glow * color, 0, 1))  # screen blend
    white = np.clip(glow - 1.0, 0, 1) * 0.8
    return np.clip(hot + white, 0, 1)


def glitch_rgb(A, B, p, rng):
    H, W, _ = A.shape
    base = (A if p < 0.5 else B).copy()
    amt = np.sin(np.pi * p)
    sh = int(amt * W * 0.02)
    out = base.copy()
    out[..., 0] = np.roll(base[..., 0], sh, axis=1)
    out[..., 2] = np.roll(base[..., 2], -sh, axis=1)
    for _ in range(int(3 + amt * 10)):
        y0 = int(rng.integers(0, H - 8))
        h = int(rng.integers(4, max(5, int(H * 0.06))))
        dx = int(rng.normal(0, W * 0.05 * amt))
        out[y0 : y0 + h] = np.roll(out[y0 : y0 + h], dx, axis=1)
    return out


TRANSITIONS = {
    "dissolve": dissolve,
    "dip_black": lambda A, B, p, r: dip(A, B, p, r, 0.0),
    "dip_white": lambda A, B, p, r: dip(A, B, p, r, 1.0),
    "whip_l": lambda A, B, p, r: whip(A, B, p, r, -1),
    "whip_r": lambda A, B, p, r: whip(A, B, p, r, 1),
    "zoom_in": zoom_in,
    "luma_fade": luma_fade,
    "burn_fade": burn_fade,
    "glitch_rgb": glitch_rgb,
    # 2D stand-in, used only if a 3D transition reaches the numpy path (Stage3D renders it normally)
    "whip_fly_3d": lambda A, B, p, r: whip(A, B, p, r, -1),
}


def run(name: str, A: np.ndarray, B: np.ndarray, seed: int) -> np.ndarray:
    """A, B: uint8 (n, H, W, 3) -> uint8 (n, H, W, 3). Frame k uses p = (k + .5) / n."""
    n = A.shape[0]
    fn = TRANSITIONS[name]
    rng = np.random.default_rng(seed)
    out = np.empty_like(A)
    for k in range(n):
        p = (k + 0.5) / n
        a = A[k].astype(np.float32) / 255
        b = B[k].astype(np.float32) / 255
        out[k] = np.clip(fn(a, b, p, rng) * 255 + 0.5, 0, 255).astype(np.uint8)
    return out
