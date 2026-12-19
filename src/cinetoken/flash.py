"""V1: no flash frames. A 1-6 frame picture that differs sharply from both sides while the two sides
match each other: a distributor logo or source cut leaking into a clip (the Dune 0:18 orange flash),
or a sub-quarter-second shot. Effect transitions (flash_cut, anamorphic_flash, dip_white...) are
excluded: those flashes are on purpose.

Reads the whole render once at 32x18 (fast: decode bound, ~20-40 s for a 10 minute 1080p master).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from . import ffmpeg
from .filememo import memo
from .critique import Check
from .timeline import Timeline

GW, GH = 32, 18
MAX_RUN = 6
BIG = 38.0  # mean abs RGB difference (0-255) that reads as a hard change
SAME = 22.0  # the two sides of the run look like one picture
FLAT = 14.0  # per-channel spatial std under this: a flat card (logo plate, color frame)


@memo
def thumbs_u8(video: Path) -> np.ndarray:
    """Every frame at 32x18 RGB, uint8, read-only. One decode per render in a `ct qa` run: B1 (bench) reads the
    same frames."""
    p = subprocess.run([ffmpeg._bin("ffmpeg"), "-nostdin", "-v", "error", "-i", str(video), "-an", "-vf",
                        f"scale={GW}:{GH}:flags=area,format=rgb24", "-f", "rawvideo", "-"], capture_output=True)
    n = len(p.stdout) // (GW * GH * 3)
    a = np.frombuffer(p.stdout[: n * GW * GH * 3], np.uint8).reshape(n, GH, GW, 3)
    a.flags.writeable = False
    return a


def thumbs(video: Path) -> np.ndarray:
    return thumbs_u8(video).astype(np.float32)


def find_flashes(f: np.ndarray, allowed: list[tuple[int, int]] | None = None,
                 allowed_micro: list[tuple[int, int]] | None = None,
                 allowed_white: list[tuple[int, int]] | None = None) -> list[tuple[int, int, str]]:
    """(first frame, length, kind) of 1-6 frame runs cut off from both neighbours by a hard change.

    kind 'card': the run is a flat picture (logo, color frame) - always a leak.
    kind 'micro': three different pictures (before, run, after) - a shot too short to read.
    A run between two matching sides with real texture (muzzle flash, lightning) is source action: ignored.
    `allowed` windows skip everything; `allowed_micro` windows (graphic cards flashing in) skip only 'micro',
    so a flat logo plate leaking in at a card shot is still caught. `allowed_white` windows (a chapter card's own
    paper-white flash-in) also skip a flat run that is that near-white paper colour, and only that.
    """
    if len(f) < 3:
        return []
    d = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2, 3))  # d[i]: frame i -> i+1
    big = np.flatnonzero(d >= BIG)
    allowed = allowed or []
    allowed_micro = allowed_micro or []
    allowed_white = allowed_white or []
    out: list[tuple[int, int, str]] = []
    last_end = -1
    for k in range(len(big) - 1):
        start, end = big[k] + 1, big[k + 1] + 1  # run = frames [start, end)
        n = end - start
        if n > MAX_RUN or start < last_end or end >= len(f) or any(a <= start <= b for a, b in allowed):
            continue
        run = f[start:end]
        flat = float(run.std(axis=(1, 2)).mean()) < FLAT
        sides_same = float(np.abs(f[start - 1] - f[end]).mean()) < SAME
        kind = "card" if flat else ("micro" if not sides_same else "")
        if kind == "micro" and any(a <= start <= b for a, b in allowed_micro):
            kind = ""
        if kind == "card" and any(a <= start <= b for a, b in allowed_white):
            rgb = run.mean(axis=(0, 1, 2))
            if rgb.min() > 205 and rgb.max() - rgb.min() < 28:  # the card's #f6f3ea paper flash, not a logo plate
                kind = ""
        if kind:
            out.append((int(start), int(n), kind))
            last_end = end
    return out


CARD_IN = {"location_slam", "chapter_card", "hook_title", "stamp", "freeze_callout", "kw_pop", "comedy_pop"}


def effect_windows(tl: Timeline, designed: set[str] = frozenset(), pad: int = 3) -> list[tuple[int, int]]:
    """Frames where a flash is on purpose: effect transitions, and shots of designed material
    (brand intro, bumpers: b-roll and images, not film) which may strobe by design."""
    out = [(v.frame_start - pad, v.frame_start + v.frames + pad) for v in tl.vsegs if v.kind == "trans"]
    for i, mid in enumerate(tl.shot_media):
        if mid in designed and i < len(tl.shot_frames):
            a, b = tl.shot_frames[i]
            out.append((a - pad, b + pad))
    return out


def card_windows(tl: Timeline, card_rows: set[int], pad: int = 3) -> list[tuple[int, int]]:
    """A graphic card may flash in by design during its first half second (chapter_card: its first 5.5 %, which is
    longer than half a second on a card held over 9 s)."""
    return [(v.frame_start - pad, v.frame_start + max(round(0.5 * tl.fps), int(0.06 * v.frames) + 1) + pad)
            for v in tl.vsegs if v.row in card_rows and v.kind == "body"]


WHITE_FLASH = {"chapter_card"}


def v1_flash(tl: Timeline, video: Path, ingest=None, edit=None) -> Check:
    designed = {m.id for m in ingest.media if m.kind != "film"} if ingest is not None else set()
    cards = {s.row for s in edit.shots if s.mg and s.mg.type in CARD_IN} if edit is not None else set()
    white = {s.row for s in edit.shots if s.mg and s.mg.type in WHITE_FLASH} if edit is not None else set()
    f = thumbs(video)
    hits = find_flashes(f, effect_windows(tl, designed), card_windows(tl, cards), card_windows(tl, white))
    fps = tl.fps or 24
    lines = [f"{len(hits)} flash frame runs in {len(f)} frames"]
    for start, n, kind in hits[:12]:
        t = start / fps
        what = "flat card/logo frame leaking in" if kind == "card" else "shot too short to read"
        lines.append(f"{int(t // 60)}:{t % 60:05.2f} {n} frame(s): {what}; move the in/out point off the source cut")
    return Check("V1", "no flash frames", not hits, lines)
