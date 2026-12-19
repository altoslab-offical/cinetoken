"""C5: burned subtitles never sit on a face.

Samples the rendered video at the middle of each subtitle cue (up to MAX_SAMPLES, spread evenly),
runs the face detector (Apple Vision, else OpenCV YuNet) and fails any cue whose text band covers
a face. The text can hide the lower half of a face, so a face is flagged when the band covers
>= OVERLAP of its detected box; the detector still finds a face with the mouth covered in practice.
Unverified limit: a face fully under the band is not detected, so a miss is possible, never a false alarm
from that case.
"""

from __future__ import annotations

from pathlib import Path

from .critique import Check, _decode
from .model import Edit, Ingest
from .timeline import Timeline

MAX_SAMPLES = 80
OVERLAP = 0.2  # share of the face box height covered by the band
MIN_CONF = 0.6
SAMPLE_W = 640
POS_SAMPLES = (0.25, 0.5, 0.75)  # where in a cue the slot picker looks for faces
DECODE_WORKERS = 4  # cue frames decoded in parallel (up to MAX_SAMPLES seeks on a long render)


def _face_cover(faces: list[list[float]], band: tuple[float, float], text_x: tuple[float, float], min_conf: float = MIN_CONF) -> float:
    """The largest share of a face's height the text band covers (0 = clear)."""
    best = 0.0
    for f in faces:
        x, y, w, h, conf = f[:5]
        if conf >= min_conf and h > 0 and min(x + w, text_x[1]) - max(x, text_x[0]) > 0:
            best = max(best, (min(y + h, band[1]) - max(y, band[0])) / h)
    return best


def _face_hits(faces: list[list[float]], band: tuple[float, float], text_x: tuple[float, float], limit: float = OVERLAP, min_conf: float = MIN_CONF) -> bool:
    b0, b1 = band
    for f in faces:
        x, y, w, h, conf = f[:5]
        if conf < min_conf or h <= 0:
            continue
        v = min(y + h, b1) - max(y, b0)
        hx = min(x + w, text_x[1]) - max(x, text_x[0])
        if v / h >= limit and hx > 0:
            return True
    return False



def cue_zones(edit: Edit, tl: Timeline, starts: list[int], a: float, b: float, W: int, H: int) -> tuple:
    """Graphic bands over the whole cue [a, b] s: every shot it overlaps, not only the one at its middle.
    Why (2026-12-12): a caption that started before the end card and ran into it took the card's band
    ("MIRROR BRO. I'M" under "SAFE OR CRAZY?" in a Ray Short), because only the cue's middle shot was checked."""
    from .captions import mg_zones

    f0, f1 = round(a * tl.fps), max(round(a * tl.fps), round(b * tl.fps) - 1)
    zones = []
    for j, st in enumerate(starts):
        v = tl.vsegs[j]
        if st > f1 or st + v.frames <= f0:
            continue
        sh = edit.shots[v.index] if v.index < len(edit.shots) else None
        if sh and sh.mg:
            zones += [z for m in [sh.mg] + list(sh.mg3) for z in mg_zones(m, W, H)]
    return tuple(dict.fromkeys(zones))

def pop_slots(edit: Edit, tl: Timeline, ingest: Ingest, seg_paths: list[Path], W: int, H: int, work: Path, save: Path) -> list[float] | None:
    """Pop captions dodge faces: per cue, the frame at its middle (from the caption-free segments) is checked for
    faces and the cue takes the first slot (captions.POP_SLOTS) that covers none. Saved for C5. None: no detector."""
    import json
    import subprocess

    from .captions import choose_slots, is_pop_style, overlay_layout
    from .thumbpick import detect, detector

    from .captions import mg_zones

    L, active = overlay_layout(edit, tl, ingest, edit.burn_subs if is_pop_style(edit.burn_subs) else "pop", W, H)
    if not active:
        return None
    starts, acc = [], 0
    for v in tl.vsegs:
        starts.append(acc)
        acc += v.frames
    blocked, stacked = [], []
    for a, b, _t in active:
        f = min(tl.total_frames - 1, round(0.5 * (a + b) * tl.fps))
        v = tl.vsegs[max(j for j, st in enumerate(starts) if st <= f)]
        blocked.append(cue_zones(edit, tl, starts, a, b, W, H))
        stacked.append("facecam" in v.layer.cam.split("+"))
    if detector() is None:
        return choose_slots(active, L, W, H, [[] for _ in active], blocked, stacked)
    work.mkdir(parents=True, exist_ok=True)
    paths: list[list[Path]] = []
    for k, (a, b, _t) in enumerate(active):  # a cue lasts 0.5-1 s and a handheld face moves: dodge it at 3 points
        ps = []
        for n, q in enumerate(POS_SAMPLES):
            f = min(tl.total_frames - 1, round((a + q * (b - a)) * tl.fps))
            i = max(j for j, st in enumerate(starts) if st <= f)
            p = work / f"pos_{k:04d}_{n}.jpg"
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{(f - starts[i]) / tl.fps:.3f}", "-i", str(seg_paths[i]),
                            "-frames:v", "1", "-vf", f"scale={SAMPLE_W}:-2", "-q:v", "4", str(p)], capture_output=True)
            ps.append(p)
        paths.append(ps)
    flat = [p for ps in paths for p in ps]
    found = detect([p for p in flat if p.exists()]) or {}
    slots = choose_slots(active, L, W, H, [[f for p in ps for f in found.get(str(p), [])] for ps in paths], blocked, stacked)
    for p in flat:
        p.unlink(missing_ok=True)
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(json.dumps({"cues": [[round(a, 3), c] for (a, _b, _t), c in zip(active, slots)]}))
    return slots


def _slots_for(video: Path) -> list[tuple[float, float]]:
    """The saved slot per cue, in cue order (cues can share a start time, so never key them by it)."""
    import json

    p = video.with_name(video.name.replace(".final.mp4", ".final").replace(".mp4", "") + ".subpos.json")
    if not p.exists():
        return []
    return [(a, c) for a, c in json.loads(p.read_text(encoding="utf-8")).get("cues", [])]


def _slot_of(slots: list[tuple[float, float]], k: int, a: float, n: int) -> float | None:
    if len(slots) == n:  # saved for exactly these cues: index k is this cue
        return slots[k][1] if abs(slots[k][0] - round(a, 3)) < 0.002 else None
    return next((c for t, c in slots if abs(t - round(a, 3)) < 0.002), None)


def _text_x(txt: str, L: dict, W: int) -> tuple[float, float]:
    """Pop captions are a few centred words, not a full-width block: judge the face overlap on the
    text's own width (bold caps ~0.62 em a character, +0.5 em of stroke), capped at the margins."""
    longest = max((len(x) for x in _wrap(txt, L.get("wrap_w", 11))), default=0)
    half = min(0.5 - L["ml"] / W, (longest * 0.62 + 0.5) * L["fs"] / W / 2)
    return (0.5 - half, 0.5 + half)


def _wrap(txt: str, w: int) -> list[str]:
    lines, cur = [], ""
    for word in txt.split():
        if cur and len(cur) + 1 + len(word) > w:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    return lines + ([cur] if cur else [])


def c5_subs_clear(edit: Edit, tl: Timeline, ingest: Ingest, video: Path, out_dir: Path) -> Check:
    from .captions import is_pop_style, overlay_layout, side_x, slot_parts
    from .thumbpick import detect, detector

    W, H = tl.width, tl.height
    L, active = overlay_layout(edit, tl, ingest, edit.burn_subs, W, H)
    if not active:
        return Check("C5", "subs clear of faces", True, ["no burned cues"])
    if detector() is None:
        return Check("C5", "subs clear of faces", False, ["no face detector: ct setup (Apple Vision on macOS, else the YuNet model)"])
    step = max(1, len(active) // MAX_SAMPLES)
    picks = active[::step][:MAX_SAMPLES]
    sw, sh = SAMPLE_W, round(SAMPLE_W * H / W) // 2 * 2
    d = out_dir / f"subsafe_{video.stem}"
    d.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    from concurrent.futures import ThreadPoolExecutor

    frames = [min(tl.total_frames - 1, round(0.5 * (a + b) * tl.fps)) for a, b, _txt in picks]
    paths = [d / f"cue_{k:03d}.jpg" for k in range(len(picks))]
    with ThreadPoolExecutor(max_workers=DECODE_WORKERS) as pool:  # each is an independent seek + one frame
        for p, img in zip(paths, pool.map(lambda f: _decode(video, f, sw, sh), frames)):
            Image.fromarray(img).save(p, quality=88)
    found = detect(paths) or {}
    band = (L["band_y"] / H, (L["band_y"] + L["band_h"]) / H)
    text_x = (L["ml"] / W, 1 - L["mr"] / W)
    slots = _slots_for(video) if is_pop_style(edit.burn_subs) else []
    bad = []
    for j, ((a, _b, txt), p) in enumerate(zip(picks, paths)):
        c = _slot_of(slots, j * step, a, len(active))
        side = 0
        if c is not None:
            c, side = slot_parts(c)
        bnd = (c - L["band_h"] / H / 2, c + L["band_h"] / H / 2) if c is not None else band
        if _face_hits(found.get(str(p), []), bnd, side_x(_text_x(txt, L, W), side, L, W) if slots else text_x):
            m, s = divmod(a, 60)
            bad.append(f"{int(m)}:{s:04.1f} \"{txt[:40]}\" covers a face ({p.name})")
    out = [f"{len(picks)} of {len(active)} cues sampled, {len(bad)} on a face"] + bad[:10]
    if bad:
        out.append("fix: pick a wider shot for those lines, or a frame where the face sits higher")
    return Check("C5", "subs clear of faces", not bad, out)


def _shot_collisions(row: int, zones: list[tuple[str, tuple[tuple[float, float], ...]]]) -> list[str]:
    hits: list[str] = []
    for i in range(len(zones)):
        t1, z1s = zones[i]
        for j in range(i + 1, len(zones)):
            t2, z2s = zones[j]
            ratios = [
                (min(a1, b1) - max(a0, b0)) / max(1e-4, min(a1 - a0, b1 - b0))
                for a0, a1 in z1s for b0, b1 in z2s
            ]
            worst = max(ratios, default=0.0)
            if worst >= 0.35:
                hits.append(f"r{row} {t1} overlaps {t2} ({worst:.0%})")
    return hits


def c6_layout_clear(edit: Edit, tl: Timeline) -> Check:
    """C6: no two graphics overlap on the same shot, and non-low cards do not cover a facecam webcam."""
    from .captions import mg_zones

    W, H = tl.width, tl.height
    vertical = H > W
    bad: list[str] = []
    checked = 0
    for v in tl.vsegs:
        if v.kind != "body" or v.index >= len(edit.shots):
            continue
        sh = edit.shots[v.index]
        mgs = ([sh.mg] if sh.mg else []) + list(sh.mg3)
        if not mgs:
            continue
        checked += 1
        zones = [(m.type, mg_zones(m, W, H)) for m in mgs]
        bad.extend(_shot_collisions(v.row, zones))
        if not (vertical and "facecam" in v.layer.cam.split("+")):
            continue
        for mtype, zlist in zones:
            if mtype in ("action_tag", "chapter_pill"):
                continue
            hit = next(((z0, z1) for z0, z1 in zlist if z0 < 0.30 and (min(z1, 0.36) - max(z0, 0.0)) >= 0.12), None)
            if hit is not None:
                bad.append(f"r{v.row} {mtype} covers facecam top frame ({hit[0]:.2f}-{hit[1]:.2f})")
    lines = [f"{checked} shots with graphics checked, {len(bad)} collisions"] + bad[:10]
    if bad:
        lines.append("fix: separate overlapping graphics or add `low` flag on facecam cards")
    return Check("C6", "layout clear", not bad, lines)
