"""Virtual camera moves as FFmpeg per-frame expressions.

A cam cell is a chain: `[matte+]<move>[+dutch_3deg][+shake_hit]`. The move gives three
expressions of shot time T and shot length D: zoom Z >= 1 and the crop-window centre
CX, CY in [0, 1] of the spare margin. Rendering: scale by Z (eval=frame), crop back.

T = t + t0: a segment may start inside its shot (transition windows split a shot into
body + overlap), so expressions are always written against *shot* time, never segment
time; `clip()` makes T < 0 (a transition head) and T > D (a tail) hold the end poses.

Easing: `_out` (quintic ease-out) approximates cubic-bezier(0.22,1,0.36,1) within 0.04;
`_expo` is the brief's expo punch; `_inout` is sinusoidal ease-in-out.
"""

from __future__ import annotations

import math


def _p(T: str, d: float) -> str:
    return f"clip({T}/{max(d, 1e-3):.6f},0,1)"


def _out(p: str) -> str:
    return f"(1-pow(1-{p},5))"


def _expo(p: str) -> str:
    return f"(1-pow(2,-10*{p}))"


def _inout(p: str) -> str:
    return f"((1-cos(PI*{p}))/2)"


def split_chain(cam: str) -> tuple[str, set[str]]:
    parts = cam.split("+")
    mods = {p for p in parts if p in ("matte", "cinema_box", "shake_hit", "dutch_3deg")}
    move = next((p for p in parts if p not in mods), "static")
    return move, mods


def exprs(cam: str, dur: float, t0: float = 0.0) -> tuple[str, str, str]:
    """(Z, CX, CY) for a cam chain (matte/dutch are applied elsewhere)."""
    move, mods = split_chain(cam)
    T = f"(t+{t0:.6f})" if t0 else "t"
    d = max(dur, 1e-3)
    s = _inout(_p(T, d))
    table = {
        "static": ("1", "0.5", "0.5"),
        "push_slow": (f"(1+0.07*{s})", "0.5", "0.45"),
        "push_fast": (f"(1+0.15*{_expo(_p(T, min(0.9, d)))})", "0.5", "0.45"),
        "pull_slow": (f"(1.08-0.08*{s})", "0.5", "0.45"),
        "pull_fast": (f"(1.18-0.18*{_out(_p(T, min(1.1, d)))})", "0.5", "0.45"),
        "pan_l": ("1.12", f"(0.85-0.7*{s})", "0.5"),
        "pan_r": ("1.12", f"(0.15+0.7*{s})", "0.5"),
        "tilt_u": ("1.12", "0.5", f"(0.85-0.7*{s})"),
        "tilt_d": ("1.12", "0.5", f"(0.15+0.7*{s})"),
        "punch_115": ("1.15", "0.5", "0.35"),  # upper-third bias: faces sit high
        "punch_130": ("1.3", "0.5", "0.3"),
        "drift": (
            "1.045",
            f"(0.5+0.3*(0.6*sin(2*PI*0.21*{T}+1.3)+0.4*sin(2*PI*0.47*{T}+0.4)))",
            f"(0.5+0.3*(0.6*sin(2*PI*0.17*{T}+2.1)+0.4*sin(2*PI*0.53*{T}+0.9)))",
        ),
        # parallax is rendered from a depth map upstream; the crop only adds a slow push
        "parallax_3d": ("1", "0.5", "0.5"),
        "rack_focus": (f"(1+0.07*{s})", "0.5", "0.45"),
        "freeze_2s": ("1", "0.5", "0.5"),
        "ramp_spike": (f"(1+0.15*{_expo(_p(T, min(0.9, d)))})", "0.5", "0.45"),
    }
    z, cx, cy = table.get(move, table["static"])
    if "shake_hit" in mods:  # damped impact: needs crop margin, so zoom at least 1.06
        z = f"max({z},1.06)" if z != "1" else "1.06"
        cx = f"({cx}+0.42*exp(-9*max({T},0))*sin(2*PI*12*{T})*lt({T},0.6))"
        cy = f"({cy}+0.42*exp(-9*max({T},0))*sin(2*PI*14*{T}+1.1)*lt({T},0.6))"
    return z, cx, cy


def _esc(e: str) -> str:
    return e.replace(",", r"\,")


DUTCH_RAD = 3 * math.pi / 180


def filter_chain(cam: str, dur: float, w: int, h: int, t0: float = 0.0) -> str:
    """Filter chain text (no labels). Empty string when the frame stays locked."""
    z, cx, cy = exprs(cam, dur, t0)
    _, mods = split_chain(cam)
    parts = []
    if not (z == "1" and cx == "0.5" and cy == "0.5"):
        const_zoom = all(c not in z for c in ("t", "PI", "max"))
        if const_zoom:
            zw, zh = round(w * float(z) / 2) * 2, round(h * float(z) / 2) * 2
            parts.append(f"scale={zw}:{zh}:flags=bicubic")
        else:
            parts.append(f"scale=w='{_esc(f'trunc({w}*{z}/2)*2')}':h='{_esc(f'trunc({h}*{z}/2)*2')}':eval=frame:flags=bicubic")
        parts.append(f"crop={w}:{h}:x='{_esc(f'(iw-{w})*clip({cx},0,1)')}':y='{_esc(f'(ih-{h})*clip({cy},0,1)')}'")
    if "dutch_3deg" in mods:
        k = math.cos(DUTCH_RAD) + max(w / h, h / w) * math.sin(DUTCH_RAD)  # zoom that hides the corners
        zw, zh = round(w * k / 2) * 2 + 2, round(h * k / 2) * 2 + 2
        parts.append(f"scale={zw}:{zh}:flags=bicubic,rotate={DUTCH_RAD:.5f}:ow={w}:oh={h}:c=black")
    return ",".join(parts)
