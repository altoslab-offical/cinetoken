"""Time effects for camera codes: speed ramps and freeze frames (short-form / streamer staples).

A ramp is a piecewise-constant speed profile over the shot whose mean speed is exactly 1, so a ramped shot uses
the same amount of source as a plain one: the timeline, audio ranges, reuse checks and clip caps stay valid.
R(t) maps shot time -> source time (R(0) = 0, R(D) = D); the renderer feeds each window's source through
setpts = Rinv(R(t0) + T) - t0 and resamples to the output fps.

Freeze codes turn the picture into a held frame: freeze_2s from the first frame, freeze_end plays to
FREEZE_AT of the shot and holds that frame (meme freeze before the punchline).
"""

from __future__ import annotations

# code -> [(share of shot time, speed)]; one None speed is solved so the mean speed is 1
_SPEC: dict[str, list[tuple[float, float | None]]] = {
    "ramp_spike": [(0.40, 1.0), (0.15, 3.2), (0.45, None)],   # 100% -> 320% -> ~27% slow-mo tail
    "ramp_slowmo": [(0.50, None), (0.50, 0.35)],              # ~165% rush into a 35% reaction slow-mo
    "ramp_rush": [(0.30, 0.6), (0.40, None), (0.30, 0.6)],    # 60% -> ~160% burst -> 60%
}
RAMPS = frozenset(_SPEC)
FREEZES = frozenset({"freeze_2s", "freeze_end"})
FREEZE_AT = 0.45


def profile(code: str) -> list[tuple[float, float]]:
    spec = _SPEC[code]
    known = sum(f * v for f, v in spec if v is not None)
    free = sum(f for f, v in spec if v is None)
    solved = (1.0 - known) / free
    return [(f, v if v is not None else solved) for f, v in spec]


def _knots(code: str, d: float) -> list[tuple[float, float, float]]:
    """[(shot time start, source time start, speed)] per segment."""
    out, t, s = [], 0.0, 0.0
    for f, v in profile(code):
        out.append((t, s, v))
        t += f * d
        s += f * d * v
    return out


def src_time(code: str, d: float, t: float) -> float:
    """R(t): source seconds consumed by shot time t."""
    t = min(max(t, 0.0), d)
    ks = _knots(code, d)
    t0, s0, v = next(k for k in reversed(ks) if k[0] <= t + 1e-9)
    return s0 + (t - t0) * v


def setpts_expr(code: str, d: float, t0: float) -> str:
    """ffmpeg setpts expression (seconds, before /TB) mapping input time T of a window that starts at shot time t0
    (and source R(t0)) to output time: Rinv(R(t0) + T) - t0."""
    base = src_time(code, d, t0)
    ks = _knots(code, d)
    expr = ""
    for k in reversed(range(len(ks))):
        t_k, s_k, v = ks[k]
        seg = f"({t_k:.9f}+(({base:.9f}+T)-{s_k:.9f})/{v:.9f}-{t0:.9f})"
        expr = seg if not expr else f"if(lt({base:.9f}+T,{ks[k + 1][1]:.9f}),{seg},{expr})"
    return expr
