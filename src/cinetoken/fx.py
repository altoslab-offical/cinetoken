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


def whip(A, B, p, rng, direction=-1, taps=14):
    """Both frames slide as one strip with high-velocity shutter blur and subtle seam dip."""
    H, W, _ = A.shape
    strip = np.concatenate([A, B], axis=1) if direction < 0 else np.concatenate([B, A], axis=1)
    acc = np.zeros_like(A)
    dp = 0.65 / 8  # wide motion-blur shutter window
    for k in range(taps):
        q = min(max(p + (k / (taps - 1) - 0.5) * dp * 2, 0.0), 1.0)
        o = int(round(ease_inout_quint(q) * W))
        if direction > 0:
            o = W - o
        acc += strip[:, o : o + W]
    seam_dip = 1.0 - 0.16 * np.exp(-((p - 0.5) / 0.14) ** 2)
    return np.clip((acc / taps) * seam_dip, 0.0, 1.0)


def zoom_in(A, B, p, rng, taps=10):
    import cv2

    H, W, _ = A.shape
    e = ease_inout_quint(p)
    # Always scale >= 1.0 with BORDER_REPLICATE so edges never reflect/tile into the frame
    if e < 0.5:
        src = A
        s0 = 1.0 + 0.36 * (e * 2.0)
    else:
        src = B
        s0 = 1.0 + 0.36 * ((1.0 - e) * 2.0)
    spread = (s0 - 1.0) * 0.28
    acc = np.zeros_like(A)
    for k in range(taps):
        s = max(1.0, s0 + spread * (k / max(taps - 1, 1) - 0.5))
        M = np.float32([[s, 0, (1 - s) * W / 2], [0, s, (1 - s) * H / 2]])
        acc += cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = acc / taps
    flash = np.exp(-((e - 0.5) / 0.07) ** 2) * 0.18
    return np.clip(out + flash, 0, 1)


def flash_cut(A, B, p, rng):
    """Brief warm optical halation flash for trailer hits and reveal beats."""
    base = A if p < 0.42 else B
    flash = np.exp(-((p - 0.42) / 0.14) ** 2) * 0.65
    tint = np.float32([1.0, 0.94, 0.84])
    return np.clip(base + flash * tint * (1.0 - base * 0.45), 0.0, 1.0)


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


def speed_whip(A, B, p, rng, direction=-1, taps=16):
    """Marvel kinetic speed-ramp whip with directional motion-streak blur and micro-chroma punch."""
    import cv2

    H, W, _ = A.shape
    strip = np.concatenate([A, B], axis=1) if direction < 0 else np.concatenate([B, A], axis=1)
    acc = np.zeros_like(A)
    dp = 0.72 / 8
    for k in range(taps):
        q = min(max(p + (k / (taps - 1) - 0.5) * dp * 2, 0.0), 1.0)
        ramp = 4 * q**3 if q < 0.5 else 1 - (-2 * q + 2) ** 3 / 2
        o = int(round(ramp * W))
        if direction > 0:
            o = W - o
        acc += strip[:, o : o + W]
    out = acc / taps
    vel = float(np.sin(np.pi * min(max(p, 0.0), 1.0)) ** 2)
    kx = max(1, int(round(W * 0.06 * vel)) | 1)
    if kx > 1:
        out = cv2.blur(out, (kx, 1), borderType=cv2.BORDER_REPLICATE)
    sz = 1.0 + 0.08 * vel
    if sz > 1.001:
        M = np.float32([[sz, 0, (1 - sz) * W / 2], [0, sz, (1 - sz) * H / 2]])
        out = cv2.warpAffine(out, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    shift = int(round(max(1, W * 0.0025) * vel))
    if shift > 0 and shift < W:
        r = out[..., 0].copy()
        b = out[..., 2].copy()
        out[:, shift:, 0] = r[:, :-shift]
        out[:, :shift, 0] = r[:, :1]
        out[:, :-shift, 2] = b[:, shift:]
        out[:, -shift:, 2] = b[:, -1:]
    pop = 1.0 + 0.14 * np.exp(-((p - 0.5) / 0.16) ** 2)
    return np.clip(out * pop, 0.0, 1.0)


def comic_wipe(A, B, p, rng):
    """Spider-Verse diagonal comic-gutter slash wipe with gold trailing ink accent."""
    if p <= 0.0:
        return A
    if p >= 1.0:
        return B
    H, W, _ = A.shape
    e = ease_inout_quint(p)
    x = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    diag = x * 0.72 + y * 0.28
    front = 1.24 * e - 0.12
    mask_b = (1.0 - _smooth(front - 0.012, front + 0.012, diag))[..., None]
    base = A * (1.0 - mask_b) + B * mask_b
    # Crisp charcoal comic gutter + warm gold leading highlight faded cleanly at endpoints
    edge_env = float(np.sin(np.pi * min(max(p, 0.0), 1.0)))
    gutter = (np.exp(-(((diag - front) / 0.016) ** 2)) * edge_env)[..., None]
    gold_edge = (np.exp(-(((diag - (front - 0.022)) / 0.008) ** 2)) * edge_env)[..., None]
    gold = np.float32([0.90, 0.66, 0.24])
    return np.clip(base * (1.0 - gutter * 0.92) + gold_edge * gold * 0.95, 0.0, 1.0)


def luma_wipe(A, B, p, rng):
    """Directional feathered light-sweep wipe for psychological shifts."""
    if p <= 0.0:
        return A
    if p >= 1.0:
        return B
    H, W, _ = A.shape
    e = ease_inout(p)
    x = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    sweep = x * 0.80 + y * 0.20
    front = 1.28 * e - 0.14
    mask_b = (1.0 - _smooth(front - 0.11, front + 0.11, sweep))[..., None]
    crest = np.exp(-(((sweep - front) / 0.065) ** 2))[..., None]
    warm = np.float32([1.0, 0.91, 0.72])
    return np.clip(A * (1.0 - mask_b) + B * mask_b + crest * warm * 0.28 * np.sin(np.pi * p), 0.0, 1.0)


def match_cut(A, B, p, rng, taps=8):
    """Fast optical match-cut bridge: 8-tap radial zoom-blur punch into brief warm crest."""
    import cv2

    H, W, _ = A.shape
    e = ease_inout(p)
    src = A if e < 0.5 else B
    s0 = 1.0 + 0.24 * (e * 2.0 if e < 0.5 else (1.0 - e) * 2.0)
    spread = (s0 - 1.0) * 0.26
    acc = np.zeros_like(A)
    for k in range(taps):
        s = max(1.0, s0 + spread * (k / max(taps - 1, 1) - 0.5))
        M = np.float32([[s, 0, (1 - s) * W / 2], [0, s, (1 - s) * H / 2]])
        acc += cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warped = acc / taps
    bridge = np.exp(-((p - 0.5) / 0.11) ** 2) * 0.42
    tint = np.float32([1.0, 0.95, 0.86])
    return np.clip(warped + bridge * tint * (1.0 - warped * 0.4), 0.0, 1.0)


def trailer_slam(A, B, p, rng, taps=8):
    """IMAX trailer impact slam: outgoing zoom blur -> deep blackout dip -> snapping settle."""
    import cv2

    H, W, _ = A.shape
    p = min(max(float(p), 0.0), 1.0)
    if p < 0.46:
        t = ease_inout_quint(p / 0.46)
        s0 = 1.0 + 0.18 * t
        src = A
        dy = 0.0
    else:
        t = 1.0 - (1.0 - min(max((p - 0.46) / 0.54, 0.0), 1.0)) ** 4
        s0 = 1.0 + 0.15 * (1.0 - t)
        src = B
        u = (p - 0.46) / 0.54
        dy = float(np.sin(np.pi * u) * np.exp(-5.0 * u) * max(1, H // 180))

    spread = (s0 - 1.0) * 0.24
    acc = np.zeros_like(A)
    for k in range(taps):
        s = max(1.0, s0 + spread * (k / max(taps - 1, 1) - 0.5))
        M = np.float32([[s, 0, (1 - s) * W / 2], [0, s, (1 - s) * H / 2 + dy]])
        acc += cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = acc / taps
    black_dip = 1.0 - 0.97 * float(np.exp(-((p - 0.46) / 0.11) ** 4))
    kick = float(np.exp(-((p - 0.59) / 0.08) ** 2)) * 0.18
    tint = np.float32([1.0, 0.92, 0.78])
    return np.clip(out * black_dip + kick * tint * (1.0 - out * 0.4), 0.0, 1.0)


def trailer_zoom(A, B, p, rng, taps=14):
    """Aggressive 14-tap optical zoom-blur punch through the cut with radial RGB dispersion."""
    import cv2

    H, W, _ = A.shape
    p = min(max(float(p), 0.0), 1.0)
    e = ease_inout_quint(p)
    if e < 0.5:
        src = A
        s0 = 1.0 + 0.72 * (e * 2.0)
    else:
        src = B
        s0 = 1.0 + 0.62 * ((1.0 - e) * 2.0)
    spread = (s0 - 1.0) * 0.30
    acc = np.zeros_like(A)
    for k in range(taps):
        s = max(1.0, s0 + spread * (k / max(taps - 1, 1) - 0.5))
        M = np.float32([[s, 0, (1 - s) * W / 2], [0, s, (1 - s) * H / 2]])
        acc += cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = acc / taps

    vel = float(np.sin(np.pi * p) ** 2)
    disp = 0.028 * vel
    if disp > 0.002:
        sr, sb = 1.0 + disp, 1.0 / (1.0 + disp)
        Mr = np.float32([[sr, 0, (1 - sr) * W / 2], [0, sr, (1 - sr) * H / 2]])
        Mb = np.float32([[sb, 0, (1 - sb) * W / 2], [0, sb, (1 - sb) * H / 2]])
        out[..., 0] = cv2.warpAffine(out[..., 0], Mr, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[..., 2] = cv2.warpAffine(out[..., 2], Mb, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    bloom = float(np.exp(-((p - 0.5) / 0.09) ** 2)) * 0.28
    tint = np.float32([1.0, 0.90, 0.70]) * bloom
    return np.clip(1.0 - (1.0 - out) * (1.0 - tint), 0.0, 1.0)


def anamorphic_flash(A, B, p, rng):
    """35mm optical anamorphic lens-flare streak + 2-frame exposure swell + film-gate jolt."""
    import cv2

    H, W, _ = A.shape
    p = min(max(float(p), 0.0), 1.0)
    base = A if p < 0.46 else B
    if 0.41 <= p <= 0.52:
        jolt = float(np.sin(p * 75.0) * max(1, H // 240))
        M = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, jolt]])
        base = cv2.warpAffine(base, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    env = float(np.exp(-((p - 0.46) / 0.11) ** 2))
    if env < 0.002:
        return base
    yn = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    xn = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    vy = np.exp(-((yn - 0.48) / 0.032) ** 2) + 0.35 * np.exp(-((yn - 0.48) / 0.13) ** 2)
    hx = np.exp(-((xn - 0.50) / 0.58) ** 2)
    streak = (vy * hx)[..., None] * (0.85 * env) + 0.28 * env
    glow = np.clip(streak * np.float32([1.0, 0.84, 0.56]), 0.0, 0.96)
    return np.clip(1.0 - (1.0 - base) * (1.0 - glow), 0.0, 1.0)


def whip_streak(A, B, p, rng, direction=-1, taps=14):
    """Physical camera whip-pan with velocity-coupled horizontal streak blur and 1.14x optical squeeze."""
    import cv2

    H, W, _ = A.shape
    p = min(max(float(p), 0.0), 1.0)
    strip = np.concatenate([A, B], axis=1) if direction < 0 else np.concatenate([B, A], axis=1)
    acc = np.zeros_like(A)
    dp = 0.68 / 8
    for k in range(taps):
        q = min(max(p + (k / (taps - 1) - 0.5) * dp * 2, 0.0), 1.0)
        o = int(round(ease_inout_quint(q) * W))
        if direction > 0:
            o = W - o
        acc += strip[:, o : o + W]
    out = acc / taps

    vel = float(np.sin(np.pi * p) ** 2)
    kx = max(1, int(round(W * 0.12 * vel)) | 1)
    if kx > 1:
        out = cv2.blur(out, (kx, 1), borderType=cv2.BORDER_REPLICATE)
    sz = 1.0 + 0.14 * vel
    if sz > 1.001:
        M = np.float32([[sz, 0, (1 - sz) * W / 2], [0, sz, (1 - sz) * H / 2]])
        out = cv2.warpAffine(out, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    shift = int(round(max(1, W * 0.004) * vel))
    if shift > 0 and shift < W:
        r = out[..., 0].copy()
        b = out[..., 2].copy()
        out[:, shift:, 0] = r[:, :-shift]
        out[:, :shift, 0] = r[:, :1]
        out[:, :-shift, 2] = b[:, shift:]
        out[:, -shift:, 2] = b[:, -1:]
    seam_dip = 1.0 - 0.18 * float(np.exp(-((p - 0.5) / 0.14) ** 2))
    return np.clip(out * seam_dip, 0.0, 1.0)


def shadow_dissolve(A, B, p, rng):
    """Optical luminance shadow-melt: shadows transition first while highlights linger briefly."""
    import cv2

    H, W, _ = A.shape
    p = min(max(float(p), 0.0), 1.0)
    lum = A @ np.float32([0.2126, 0.7152, 0.0722])
    lum_blur = cv2.GaussianBlur(lum, (0, 0), sigmaX=max(1.0, W * 0.008))
    e = ease_inout(p)
    edge = 1.24 * e - 0.12
    m = (1.0 - _smooth(edge - 0.12, edge + 0.12, lum_blur))[..., None]
    mixed = A * (1.0 - m) + B * m

    vel = float(np.sin(np.pi * p))
    s = 1.0 + 0.04 * vel
    if s > 1.001:
        M = np.float32([[s, 0, (1 - s) * W / 2], [0, s, (1 - s) * H / 2]])
        mixed = cv2.warpAffine(mixed, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    crest = (np.exp(-((lum_blur - edge) / 0.09) ** 2) * (0.18 * vel))[..., None]
    tint = np.float32([1.0, 0.88, 0.68])
    return np.clip(mixed + crest * tint * (1.0 - mixed * 0.45), 0.0, 1.0)


# ---- short-form / streamer set (2026-12-09). Own implementations of common edit-app transition ideas.

def slide_up(A, B, p, rng, taps=12):
    """Feed-style vertical swipe: B pushes A up with motion blur (Shorts/TikTok scroll feel)."""
    H, W, _ = A.shape
    strip = np.concatenate([A, B], axis=0)
    acc = np.zeros_like(A)
    dp = 0.07
    for k in range(taps):
        q = min(max(p + (k / (taps - 1) - 0.5) * dp * 2, 0.0), 1.0)
        o = int(round(ease_inout_quint(q) * H))
        acc += strip[o : o + H]
    return np.clip(acc / taps, 0, 1)


def zoom_spin(A, B, p, rng, taps=10):
    """Spin + zoom through the cut with rotational blur (hype, transformation beats)."""
    import cv2

    H, W, _ = A.shape
    e = ease_inout_quint(p)
    src, k = (A, e * 2) if e < 0.5 else (B, (1 - e) * 2)
    sign = 1 if e < 0.5 else -1
    acc = np.zeros_like(A)
    for i in range(taps):
        kk = max(0.0, k - 0.10 * i / taps)
        ang = sign * 180.0 * kk ** 2
        sc = 1.0 + 0.55 * kk
        M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, sc)
        acc += cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return np.clip(acc / taps, 0, 1)


def pixelize(A, B, p, rng):
    """Blocks grow to a coarse mosaic, swap, resolve (game / glitch / reveal)."""
    import cv2

    H, W, _ = A.shape
    k = 1 - abs(2 * p - 1)
    src = A if p < 0.5 else B
    cells = max(1, int(round(2 + 70 * (1 - k) ** 3)))  # 72 -> 2 cells across at the midpoint
    if cells >= 72:
        return src
    small = cv2.resize(src, (cells, max(1, round(cells * H / W))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)


def ripple(A, B, p, rng):
    """Radial water ripple carrying a dissolve (dream, memory, 'wait what')."""
    import cv2

    H, W, _ = A.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W / 2, H / 2
    dx, dy = xx - cx, yy - cy
    r = np.sqrt(dx * dx + dy * dy) + 1e-3
    amp = 0.022 * max(W, H) * np.sin(np.pi * p)
    off = amp * np.sin(r / (0.035 * max(W, H)) - p * 18)
    mx, my = (xx + dx / r * off).astype(np.float32), (yy + dy / r * off).astype(np.float32)
    e = ease_inout(p)
    a = cv2.remap(A, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    b = cv2.remap(B, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return a * (1 - e) + b * e


def circle_open(A, B, p, rng):
    """Iris opens from the centre onto B with a soft edge (cartoon / reveal / 'meanwhile')."""
    H, W, _ = A.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt((xx - W / 2) ** 2 + (yy - H / 2) ** 2) / np.hypot(W / 2, H / 2)
    edge = 0.04
    m = 1 - _smooth(ease_inout_quint(p) * (1 + edge) - edge, ease_inout_quint(p) * (1 + edge), r)
    return A * (1 - m[..., None]) + B * m[..., None]


def shake_flash(A, B, p, rng):
    """Impact cut: hard shake on both sides of a white pop (reaction hits, 'BRO')."""
    import cv2

    H, W, _ = A.shape
    src = A if p < 0.5 else B
    amp = 0.035 * W * np.exp(-6 * abs(p - 0.5))
    dx, dy = amp * np.sin(p * 61.0), amp * 0.7 * np.cos(p * 47.0)
    M = np.float32([[1.06, 0, -0.03 * W + dx], [0, 1.06, -0.03 * H + dy]])
    out = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return np.clip(out + 0.85 * np.exp(-((p - 0.5) / 0.06) ** 2), 0, 1)


def blink_white(A, B, p, rng):
    """Two-frame camera-flash blink (photo moment, beat drop); keeps the cut hard."""
    src = A if p < 0.5 else B
    return np.clip(src + np.exp(-((p - 0.5) / 0.18) ** 2), 0, 1)


def film_roll(A, B, p, rng, taps=10):
    """Projector frame slip: A rolls out the top past a frame line, B rolls in (retro, time jump)."""
    H, W, _ = A.shape
    bar = np.zeros((max(2, H // 30), W, 3), np.float32)
    strip = np.concatenate([A, bar, B], axis=0)
    acc = np.zeros_like(A)
    span = strip.shape[0] - H
    for k in range(taps):
        q = min(max(p + (k / (taps - 1) - 0.5) * 0.12, 0.0), 1.0)
        o = int(round(ease_inout(q) * span))
        acc += strip[o : o + H]
    flicker = 1.0 - 0.10 * np.sin(np.pi * p) * (0.5 + 0.5 * np.sin(p * 90))
    return np.clip(acc / taps * flicker, 0, 1)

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
    "flash_cut": flash_cut,
    "speed_whip": speed_whip,
    "comic_wipe": comic_wipe,
    "luma_wipe": luma_wipe,
    "match_cut": match_cut,
    "trailer_slam": trailer_slam,
    "trailer_zoom": trailer_zoom,
    "anamorphic_flash": anamorphic_flash,
    "whip_streak": whip_streak,
    "shadow_dissolve": shadow_dissolve,
    # 2D stand-in, used only if a 3D transition reaches the numpy path (Stage3D renders it normally)
    "whip_fly_3d": lambda A, B, p, r: whip(A, B, p, r, -1),
    "slide_up": slide_up,
    "zoom_spin": zoom_spin,
    "pixelize": pixelize,
    "ripple": ripple,
    "circle_open": circle_open,
    "shake_flash": shake_flash,
    "blink_white": blink_white,
    "film_roll": film_roll,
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
