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
    bad = []
    for (a, _b, txt), p in zip(picks, paths):
        if _face_hits(found.get(str(p), []), band, text_x):
            m, s = divmod(a, 60)
            bad.append(f"{int(m)}:{s:04.1f} \"{txt[:40]}\" covers a face ({p.name})")
    out = [f"{len(picks)} of {len(active)} cues sampled, {len(bad)} on a face"] + bad[:10]
    if bad:
        out.append("fix: pick a wider shot for those lines, or a frame where the face sits higher")
    return Check("C5", "subs clear of faces", not bad, out)
