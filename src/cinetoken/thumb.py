"""`ct thumb`: a 1280x720 YouTube thumbnail from one frame + at most 3 words (craft/packaging.md, gate P4).

The agent proxy run found no way to put text on a thumbnail (this ffmpeg build has no drawtext), so thumbnails
shipped as bare frames. This draws the words with Pillow: heavy type, a dark gradient behind it, under 2 MB.
"""

from __future__ import annotations

import io
import subprocess
from pathlib import Path

W, H = 1280, 720
MAX_WORDS = 3
MAX_BYTES = 2 * 1024 * 1024
MONO = ["/System/Library/Fonts/Menlo.ttc", "C:/Windows/Fonts/consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]
FONTS = ["/System/Library/Fonts/Supplemental/Impact.ttf", "/System/Library/Fonts/Supplemental/Arial Black.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/impact.ttf"]


def _frame(path: str, t: float):
    from PIL import Image

    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
                        "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
    if p.returncode != 0 or not p.stdout:
        raise ValueError(f"no frame at {t:.2f}s in {path}: {p.stderr.decode(errors='replace')[-200:]}")
    return Image.open(io.BytesIO(p.stdout)).convert("RGB")


def _font(size: int):
    from PIL import ImageFont

    for f in FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size=size)


def make_thumb(src: str, t: float, text: str, out: Path, crop: tuple[int, int, int, int] | None = None,
               face: tuple[float, float, float, float] | None = None, others: list | None = None) -> Path:
    """src: a video file; t: seconds; crop: active picture (w, h, x, y) to drop black bars.
    face: (x, y, w, h) 0-1 in the cropped frame (thumbpick.py). The words go on the side away from the face and stop
    short of it: text over the eyes is the most common way a thumbnail loses its face. others: the remaining face
    boxes; the words move to the top or bottom when centred type would cover one (found on candidate 2 of the
    notld cut: Tom behind Ben's shoulder lost his head to "TRAP.")."""
    from PIL import Image, ImageDraw, ImageOps

    words = text.split()
    if len(words) > MAX_WORDS:
        raise ValueError(f"thumbnail text has {len(words)} words; keep <= {MAX_WORDS} (craft/packaging.md)")
    img = _frame(src, t)
    if crop:
        w, h, x, y = crop
        img = img.crop((x, y, x + w, y + h))
    sw, sh = img.size
    img = ImageOps.fit(img, (W, H), method=Image.Resampling.LANCZOS)
    right = False
    room = W * 0.56
    sc = max(W / sw, H / sh)
    ox, oy = (sw * sc - W) / 2, (sh * sc - H) / 2
    boxes = [(b[0] * sw * sc - ox, b[1] * sh * sc - oy, (b[0] + b[2]) * sw * sc - ox, (b[1] + b[3]) * sh * sc - oy)
             for b in ([face] if face else []) + list(others or [])]  # face boxes mapped through ImageOps.fit's crop
    if face:
        fx0, fx1 = boxes[0][0], boxes[0][2]
        right = (fx0 + fx1) / 2 < W / 2  # face on the left: words on the right
        room = max(W * 0.34, min(W * 0.56, (W - fx1 if right else fx0) - 64 - 24))
    if words:
        shade = Image.new("L", (W, H))
        sd = ImageDraw.Draw(shade)
        for x in range(W // 2):  # dark on the words' side, fading out by the middle: readable on any frame
            sd.line([(W - 1 - x if right else x, 0), (W - 1 - x if right else x, H)], fill=int(170 * (1 - x / (W // 2)) ** 1.4))
        img = Image.composite(Image.new("RGB", (W, H)), img, shade)
        d = ImageDraw.Draw(img)
        lines = [text]
        if len(words) >= 2 and (len(text) > 14 or room < W * 0.45):  # two lines rather than tiny type
            k = 2 if len(words) == 3 and len(" ".join(words[:2])) <= len(" ".join(words[1:])) + 4 else 1
            lines = [" ".join(words[:k]), " ".join(words[k:])]
        size = 190
        while size > 60:
            f = _font(size)
            if max(d.textlength(ln.upper(), font=f) for ln in lines) <= room:
                break
            size -= 8
        f = _font(size)
        y = _text_y(lines, size, f, d, right, boxes)
        for ln in lines:
            x = W - 64 - d.textlength(ln.upper(), font=f) if right else 64
            d.text((x, y), ln.upper(), font=f, fill=(255, 255, 255), stroke_width=max(3, size // 26), stroke_fill=(0, 0, 0))
            y += size * 1.02
    out.parent.mkdir(parents=True, exist_ok=True)
    q = 92
    while True:
        img.save(out, "JPEG", quality=q, optimize=True)
        if out.stat().st_size < MAX_BYTES or q <= 60:
            return out
        q -= 8


def _text_y(lines, size, f, d, right, boxes) -> float:
    """Top of the text block: centred unless that covers a face; then top or bottom, whichever covers least."""
    bh = len(lines) * size * 1.02
    tw = max(d.textlength(ln.upper(), font=f) for ln in lines)
    x0, x1 = (W - 64 - tw, W - 64) if right else (64, 64 + tw)

    def covered(y):
        return sum(max(0.0, min(x1, b[2] + 12) - max(x0, b[0] - 12)) * max(0.0, min(y + bh, b[3] + 12) - max(y, b[1] - 12))
                   for b in boxes)

    spots = [(H - bh) / 2, 48.0, H - 48 - bh]
    return min(spots, key=lambda y: (covered(y), spots.index(y)))


def mono_font(size: int):
    """Labels on contact sheets: Menlo (macOS), Consolas (Windows), DejaVu Sans Mono (Linux), else PIL's default."""
    from PIL import ImageFont

    for f in MONO:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()
