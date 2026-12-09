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


def _face_hits(faces: list[list[float]], band: tuple[float, float], text_x: tuple[float, float]) -> bool:
    b0, b1 = band
    for f in faces:
        x, y, w, h, conf = f[:5]
        if conf < MIN_CONF or h <= 0:
            continue
        v = min(y + h, b1) - max(y, b0)
        hx = min(x + w, text_x[1]) - max(x, text_x[0])
        if v / h >= OVERLAP and hx > 0:
            return True
    return False


def pop_slots(edit: Edit, tl: Timeline, ingest: Ingest, seg_paths: list[Path], W: int, H: int, work: Path, save: Path) -> list[float] | None:
    """Pop captions dodge faces: per cue, the frame at its middle (from the caption-free segments) is checked for
    faces and the cue takes the first slot (captions.POP_SLOTS) that covers none. Saved for C5. None: no detector."""
    import json
    import subprocess

    from .captions import choose_slots, overlay_layout
    from .thumbpick import detect, detector

    from .captions import MG_ZONES

    L, active = overlay_layout(edit, tl, ingest, "pop", W, H)
    if not active:
        return None
    starts, acc = [], 0
    for v in tl.vsegs:
        starts.append(acc)
        acc += v.frames
    blocked = []
    for a, b, _t in active:
        f = min(tl.total_frames - 1, round(0.5 * (a + b) * tl.fps))
        v = tl.vsegs[max(j for j, st in enumerate(starts) if st <= f)]
        sh = edit.shots[v.index] if v.index < len(edit.shots) else None
        blocked.append(MG_ZONES.get(sh.mg.type, ()) if (sh and sh.mg and H > W) else ())
    if detector() is None:
        return choose_slots(active, L, W, H, [[] for _ in active], blocked)
    work.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, (a, b, _t) in enumerate(active):
        f = min(tl.total_frames - 1, round(0.5 * (a + b) * tl.fps))
        i = max(j for j, st in enumerate(starts) if st <= f)
        p = work / f"pos_{k:04d}.jpg"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{(f - starts[i]) / tl.fps:.3f}", "-i", str(seg_paths[i]),
                        "-frames:v", "1", "-vf", f"scale={SAMPLE_W}:-2", "-q:v", "4", str(p)], capture_output=True)
        paths.append(p)
    found = detect([p for p in paths if p.exists()]) or {}
    slots = choose_slots(active, L, W, H, [found.get(str(p), []) for p in paths], blocked)
    for p in paths:
        p.unlink(missing_ok=True)
    save.write_text(json.dumps({"cues": [[round(a, 3), c] for (a, _b, _t), c in zip(active, slots)]}))
    return slots


def _slots_for(video: Path) -> dict[float, float]:
    import json

    p = video.with_name(video.name.replace(".final.mp4", ".final").replace(".mp4", "") + ".subpos.json")
    if not p.exists():
        return {}
    return {a: c for a, c in json.loads(p.read_text(encoding="utf-8")).get("cues", [])}


def c5_subs_clear(edit: Edit, tl: Timeline, ingest: Ingest, video: Path, out_dir: Path) -> Check:
    from .captions import overlay_layout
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

    paths: list[Path] = []
    for k, (a, b, _txt) in enumerate(picks):
        frame = min(tl.total_frames - 1, round(0.5 * (a + b) * tl.fps))
        p = d / f"cue_{k:03d}.jpg"
        Image.fromarray(_decode(video, frame, sw, sh)).save(p, quality=88)
        paths.append(p)
    found = detect(paths) or {}
    band = (L["band_y"] / H, (L["band_y"] + L["band_h"]) / H)
    text_x = (L["ml"] / W, 1 - L["mr"] / W)
    slots = _slots_for(video) if edit.burn_subs == "pop" else {}
    bad = []
    for (a, _b, txt), p in zip(picks, paths):
        c = slots.get(round(a, 3))
        bnd = (c - L["band_h"] / H / 2, c + L["band_h"] / H / 2) if c is not None else band
        if _face_hits(found.get(str(p), []), bnd, text_x):
            m, s = divmod(a, 60)
            bad.append(f"{int(m)}:{s:04.1f} \"{txt[:40]}\" covers a face ({p.name})")
    out = [f"{len(picks)} of {len(active)} cues sampled, {len(bad)} on a face"] + bad[:10]
    if bad:
        out.append("fix: pick a wider shot for those lines, or a frame where the face sits higher")
    return Check("C5", "subs clear of faces", not bad, out)
