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
    from .catalog import CAM_MODS

    mods = {p for p in parts if p in CAM_MODS}
    move = next((p for p in parts if p not in mods), "static")
    return move, mods


def _face_center(move: str) -> tuple[str, float, float]:
    """'punch_face:0.62:0.31' -> ('punch_face', 0.62, 0.31); unaimed face moves aim at the upper third."""
    name, *xy = move.split(":")
    if len(xy) == 2:
        return name, float(xy[0]), float(xy[1])
    return name, 0.5, 0.36


FACE_EYE_Y = 0.40  # face moves put the eyes here (upper third: headroom, and clear of the caption band below)


def _aim(u: float, z: float, at: float = 0.5) -> str:
    """Crop position (0-1 of the spare margin) that puts canvas point u at screen position `at` under zoom z."""
    return f"clip(({u:.4f}*{z}-{at})/max({z}-1,0.0001),0,1)"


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
        # time effects (timefx): the picture is retimed upstream; these add the matching push
        "freeze_2s": (f"(1+0.08*{s})", "0.5", "0.4"),
        "freeze_end": (f"(1+0.14*{_expo(f'clip(({T}-{0.45 * d:.6f})/0.22,0,1)')})", "0.5", "0.38"),
        "ramp_spike": (f"(1+0.15*{_expo(_p(T, min(0.9, d)))})", "0.5", "0.45"),
        "ramp_slowmo": (f"(1+0.12*{_inout(f'clip(({T}-{0.5 * d:.6f})/{0.5 * d:.6f},0,1)')})", "0.5", "0.4"),
        "ramp_rush": ("1.04", "0.5", "0.5"),
    }
    if move.startswith("zoom_to:"):
        _, zx, zy, *zz = move.split(":")
        zmax = float(zz[0]) if zz else 1.8
        zq = f"(1+{zmax - 1:.4f}*{s})"
        table[move] = (zq, _aim(float(zx), zq), _aim(float(zy), zq))
    if move.split(":")[0] in ("punch_face", "push_face"):
        name, fx, fy = _face_center(move)
        if name == "punch_face":
            table[move] = ("1.35", _aim(fx, "1.35"), _aim(fy, "1.35", FACE_EYE_Y))
        else:
            zz = f"(1+0.28*{s})"
            table[move] = (zz, _aim(fx, zz), _aim(fy, zz, FACE_EYE_Y))
    z, cx, cy = table.get(move, table["static"])
    if "shake_hit" in mods:  # damped impact: needs crop margin, so zoom at least 1.06
        z = f"max({z},1.06)" if z != "1" else "1.06"
        cx = f"({cx}+0.42*exp(-9*max({T},0))*sin(2*PI*12*{T})*lt({T},0.6))"
        cy = f"({cy}+0.42*exp(-9*max({T},0))*sin(2*PI*14*{T}+1.1)*lt({T},0.6))"
    return z, cx, cy


def _esc(e: str) -> str:
    return e.replace(",", r"\,")


DUTCH_RAD = 3 * math.pi / 180


def filter_chain(
    cam: str,
    dur: float,
    w: int,
    h: int,
    t0: float = 0.0,
    track_x: tuple[float, float] | None = None,
) -> str:
    """Filter chain text (no labels). Empty string when the frame stays locked."""
    z, cx, cy = exprs(cam, dur, t0)
    _, mods = split_chain(cam)
    if track_x is not None and cx == "0.5":
        u0, u1 = max(0.0, min(1.0, float(track_x[0]))), max(0.0, min(1.0, float(track_x[1])))
        T = f"(t+{t0:.6f})" if t0 else "t"
        s = _inout(_p(T, max(dur, 1e-3)))
        cx = f"({u0:.4f}+({u1 - u0:.4f})*{s})"
    parts = []
    if not (z == "1" and cx == "0.5" and cy == "0.5"):
        const_zoom = all(c not in z for c in ("t", "PI", "max"))
        animated = any(c in (z + cx + cy) for c in ("t", "PI", "max"))
        if animated:
            # Sizes are spelled out instead of read from crop's iw/ih: before FFmpeg 9 those keep the first frame's
            # value, so every animated zoom slid toward the lower right. Even sizes keep the centre offset whole.
            w2, h2 = w * 2, h * 2
            if const_zoom:
                zw, zh = (str(max(n, round(n * float(z) / 2) * 2)) for n in (w2, h2))
                parts.append(f"format=yuv444p,scale={zw}:{zh}:flags=bicubic")
            else:
                zw, zh = (f"max({n},2*round({n // 2}*{z}))" for n in (w2, h2))
                parts.append(f"format=yuv444p,scale=w='{_esc(zw)}':h='{_esc(zh)}':eval=frame:flags=bilinear")
            parts.append(
                f"crop={w2}:{h2}:x='{_esc(f'({zw}-{w2})*clip({cx},0,1)')}'"
                f":y='{_esc(f'({zh}-{h2})*clip({cy},0,1)')}':exact=1"
            )
            parts.append(f"scale={w}:{h}:flags=bicubic,format=yuv420p")
        else:
            zw, zh = round(w * float(z) / 2) * 2, round(h * float(z) / 2) * 2
            parts.append(f"scale={zw}:{zh}:flags=bicubic")
            parts.append(f"crop={w}:{h}:x='{_esc(f'(iw-{w})*clip({cx},0,1)')}':y='{_esc(f'(ih-{h})*clip({cy},0,1)')}'")
    if "dutch_3deg" in mods:
        k = math.cos(DUTCH_RAD) + max(w / h, h / w) * math.sin(DUTCH_RAD)  # zoom that hides the corners
        zw, zh = round(w * k / 2) * 2 + 2, round(h * k / 2) * 2 + 2
        parts.append(f"scale={zw}:{zh}:flags=bicubic,rotate={DUTCH_RAD:.5f}:ow={w}:oh={h}:c=black")
    return ",".join(parts)


LOOK_MODS = ("bright", "vivid", "rgb_split", "vhs", "bw", "pop_color", "grain", "light_leak", "teal_orange", "bleach", "night_vision", "sepia", "neon")


def look_chain(cam: str, w: int) -> str:
    """Look modifiers, applied after the rig's grade (so bw stays black and white). Empty when none."""
    _, mods = split_chain(cam)
    parts: list[str] = []
    off = max(2, round(w / 240))
    if "rgb_split" in mods:  # chromatic split that breathes (hype / glitchy beats)
        parts.append(f"rgbashift=rh=-{off}:bh={off}:rv={off // 2}:bv=-{off // 2}:edge=smear")
    if "vhs" in mods:  # tape look: soft, chroma bleed, line noise, lifted blacks
        parts.append(f"gblur=sigma=0.8,rgbashift=rh={off}:bh=-{off}:edge=smear,noise=alls=14:allf=t,eq=saturation=1.25:contrast=0.92:brightness=0.03,"
                     f"drawgrid=w=iw:h=3:t=1:c=black@0.18")
    if "bw" in mods:  # meme / flashback mono with punch
        parts.append("hue=s=0,eq=contrast=1.18")
    if "bright" in mods:  # dark stream footage (car at night, dim room): lift mids, keep blacks (ref_zylok brightness 0.54)
        parts.append("eq=gamma=1.5:brightness=0.035:saturation=1.32:contrast=1.05")
    if "vivid" in mods:  # clip-channel grade (ref_hits: brightness 0.56, saturation 0.33): bright, saturated, crisp
        parts.append("eq=gamma=1.6:brightness=0.05:saturation=1.85:contrast=1.08,unsharp=5:5:0.7")
    if "pop_color" in mods:  # short-form saturation pop
        parts.append("eq=saturation=1.35:contrast=1.06,unsharp=5:5:0.6")
    if "teal_orange" in mods:  # blockbuster split-tone: cool shadows, warm skin
        parts.append("colorbalance=rs=-0.10:gs=0.02:bs=0.12:rh=0.10:gh=0.03:bh=-0.10,eq=saturation=1.12:contrast=1.05")
    if "bleach" in mods:  # bleach bypass: desaturated, hard contrast (war, gritty)
        parts.append("eq=saturation=0.45:contrast=1.30:gamma=0.95")
    if "sepia" in mods:  # old photo / period flashback
        parts.append("colorchannelmixer=.393:.769:.189:0:.349:.686:.168:0:.272:.534:.131,eq=contrast=1.05")
    if "night_vision" in mods:  # green NV, noise, vignette (spy, found footage)
        parts.append("hue=s=0,colorchannelmixer=rr=0.15:gg=1.0:bb=0.15,eq=brightness=0.04:contrast=1.2,noise=alls=18:allf=t,vignette=PI/4")
    if "neon" in mods:  # cyberpunk magenta/cyan push
        parts.append("colorbalance=rs=0.10:bs=0.16:rh=0.06:gh=-0.06:bh=0.10,eq=saturation=1.35:contrast=1.08")
    if "light_leak" in mods:  # warm film leak drifting across the frame
        parts.append("geq=r='clip(r(X,Y)+70*exp(-pow((X-W*(0.15+0.5*sin(T*0.9)))/(W*0.35),2)),0,255)':"
                     "g='clip(g(X,Y)+34*exp(-pow((X-W*(0.15+0.5*sin(T*0.9)))/(W*0.35),2)),0,255)':b='b(X,Y)'")
    if "grain" in mods:  # 35 mm grain + gentle vignette (film look on clean digital)
        parts.append("noise=c0s=10:c0f=t+u:c1s=4:c1f=t+u:c2s=4:c2f=t+u,vignette=PI/5")
    return ",".join(parts)
