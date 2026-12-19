"""A1 voice clarity: on a finished streamer Short, is the voice clearly above the game and the music?

A viewer said a GTA Short had "no Ray voice" (2026-12-13). Three of the next four Shorts still had the voice level with
the background, and every check passed them: they looked at the spec, not at the sound. This one separates the final
file and compares both parts only while a caption is up, so sung lyrics in the music are not taken for the streamer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .critique import Check
from .model import Edit
from .timeline import Timeline

FLOOR_DB = 4.0  # the weakest market GTA hit with a voice (demucs, 8 hits: +4 to +32, median +16.6)
NAME = "voice clarity"


def voice_over_rest(voc: np.ndarray, rest: np.ndarray, spans: list[tuple[float, float]], sr: int) -> float | None:
    """Median dB of the voice over everything else, in 0.1 s steps inside `spans` (None: nothing to measure)."""
    n = sr // 10
    k = min(len(voc), len(rest)) // n
    if not k:
        return None
    ev, er = (10 * np.log10(np.mean(x[: k * n].astype(np.float64).reshape(k, n) ** 2, 1) + 1e-10) for x in (voc, rest))
    mid = (np.arange(k) + 0.5) / 10
    on = np.zeros(k, bool)
    for a, b in spans:
        on |= (mid >= a) & (mid <= b)
    return float(np.median((ev - er)[on])) if on.any() else None


def a1_voice(edit: Edit, tl: Timeline, ingest, video: Path) -> Check | None:
    """None when the check does not apply: not a streamer Short that plays the stream's sound."""
    from . import ffmpeg, stems
    from .audio import lifts_voice
    from .captions import overlay_layout

    if not any(lifts_voice(tl, q) for q in tl.quotes) or edit.burn_subs == "none":
        return None
    _, active = overlay_layout(edit, tl, ingest, edit.burn_subs, tl.width, tl.height)
    x = ffmpeg.decode_audio(str(video), sr=stems.SR_MODEL, mono=False)
    src = stems.separate(x)
    rest = sum(v for k, v in src.items() if k != "vocals").mean(1)
    got = voice_over_rest(src["vocals"].mean(1), rest, [(a, b) for a, b, *_ in active], stems.SR_MODEL)
    if got is None:
        return Check("A1", NAME, True, ["no captioned speech to measure"])
    line = f"voice {got:+.1f} dB over the game and music while he talks (floor {FLOOR_DB:+.0f}, market median +16.6)"
    if got >= FLOOR_DB:
        return Check("A1", NAME, True, [line])
    return Check("A1", NAME, False, [line, "fix: a quieter bgm (bgm: id|gain=-24), or a moment where he speaks up"])
