"""`ct thumb`: a 1280x720 YouTube thumbnail from one frame + at most 3 words (craft/packaging.md, gate P4).

The agent proxy run found no way to put text on a thumbnail (this ffmpeg build has no drawtext), so thumbnails
shipped as bare frames. This draws the words with Pillow: heavy type, a dark gradient behind it, under 2 MB.
"""

from __future__ import annotations

import io
import subprocess
import tempfile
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


def _auto_crop_bars(img):
    """Strip flat horizontal letterbox bars so thumbnails fill 16:9 edge-to-edge."""
    w, h = img.size
    if h < 120:
        return None
    lum = img.convert("L").resize((48, h))
    px = lum.load()
    max_bar = int(h * 0.24)
    top = 0
    while top < max_bar and max(px[x, top] for x in range(48)) < 18:
        top += 1
    bot = h
    while h - bot < max_bar and max(px[x, bot - 1] for x in range(48)) < 18:
        bot -= 1
    if top == 0 and bot == h:
        return None
    if bot - top < int(h * 0.5):
        return None
    return (w, bot - top, 0, top)


def _maybe_upscale(img):
    """Upscale sub-720p source frames (< 1280x720) via realesrgan-ncnn-vulkan when available."""
    from PIL import Image

    if img.width >= 1280 and img.height >= 720:
        return img
    exe = Path.home() / ".cinetoken" / "tools" / "realesrgan" / "realesrgan-ncnn-vulkan"
    if not exe.exists():
        return img
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.png"
        outp = Path(td) / "out.png"
        img.save(inp, "PNG")
        try:
            res = subprocess.run(
                [str(exe), "-i", str(inp), "-o", str(outp), "-m", str(exe.parent / "models"), "-n", "realesrgan-x4plus", "-s", "4"],
                capture_output=True,
                timeout=25,
            )
            if res.returncode == 0 and outp.exists() and outp.stat().st_size > 0:
                return Image.open(outp).convert("RGB")
        except (OSError, subprocess.SubprocessError):
            return img
    return img


def _remap_box(box: tuple[float, float, float, float], crop_box: tuple[int, int, int, int], full_w: int, full_h: int):
    cw, ch, cx, cy = crop_box
    x0 = (box[0] * full_w - cx) / cw
    y0 = (box[1] * full_h - cy) / ch
    w0 = box[2] * full_w / cw
    h0 = box[3] * full_h / ch
    return (x0, y0, w0, h0)


def _draw_headline(img, text: str, words: list[str], right: bool, room: float, boxes: list, theme: dict):
    """Apply darkroom scrim, soft drop shadow, two-tone title lines, and aligned bottom accent rule."""
    from PIL import Image, ImageDraw, ImageFilter

    shade = Image.new("L", (W, H))
    sd = ImageDraw.Draw(shade)
    for x in range(W // 2):  # dark on the words' side, fading out by the middle: readable on any frame
        sd.line([(W - 1 - x if right else x, 0), (W - 1 - x if right else x, H)], fill=int(208 * (1 - x / (W // 2)) ** 1.3))
    img = Image.composite(Image.new("RGB", (W, H)), img, shade)
    lines = [text]
    if len(words) >= 2 and (len(text) > 12 or room < W * 0.45):  # two lines rather than tiny type
        k = 2 if len(words) == 3 and len(" ".join(words[:2])) <= len(" ".join(words[1:])) + 4 else 1
        lines = [" ".join(words[:k]), " ".join(words[k:])]
    size = 190
    d_probe = ImageDraw.Draw(img)
    while size > 60:
        f = _font(size)
        if max(d_probe.textlength(ln.upper(), font=f) for ln in lines) <= room:
            break
        size -= 8
    f = _font(size)
    y = _text_y(lines, size, f, d_probe, right, boxes)
    shadow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sdw = ImageDraw.Draw(shadow)
    sy = y
    last_w = 0.0
    for ln in lines:
        up = ln.upper()
        tw = d_probe.textlength(up, font=f)
        lx = W - 64 - tw if right else 64
        sdw.text((lx + 4, sy + 6), up, font=f, fill=(4, 4, 6, 210))
        last_w = tw
        sy += size * 1.02
    img = Image.alpha_composite(img.convert("RGBA"), shadow.filter(ImageFilter.GaussianBlur(8))).convert("RGB")
    d = ImageDraw.Draw(img)
    for idx, ln in enumerate(lines):
        up = ln.upper()
        x = W - 64 - d.textlength(up, font=f) if right else 64
        fill_c = theme["ink"] if idx == 0 else theme["accent"]
        d.text((x, y), up, font=f, fill=fill_c, stroke_width=max(2, size // 44), stroke_fill=(6, 6, 8))
        y += size * 1.02
    bar_w = max(140, int(last_w))
    bx0 = (W - 64 - bar_w) if right else 64
    d.rectangle([bx0, int(y + 12), bx0 + bar_w, int(y + 20)], fill=theme["warn"])
    return img


def make_thumb(src: str, t: float, text: str, out: Path, crop: tuple[int, int, int, int] | None = None,
               face: tuple[float, float, float, float] | None = None, others: list | None = None,
               style: str = "imax_gold") -> Path:
    """src: a video file; t: seconds; crop: active picture (w, h, x, y) to drop black bars.
    face: (x, y, w, h) 0-1 in the cropped frame (thumbpick.py). The words go on the side away from the face and stop
    short of it; two-tone genre-styled typography + crisp accent rule boost mobile readability without clutter."""
    from PIL import Image, ImageEnhance, ImageOps
    from .mg import THEMES

    theme = THEMES.get(style, THEMES["imax_gold"])
    words = text.split()
    if len(words) > MAX_WORDS:
        raise ValueError(f"thumbnail text has {len(words)} words; keep <= {MAX_WORDS} (craft/packaging.md)")
    img = _frame(src, t)
    orig_w, orig_h = img.size
    if crop is None:
        auto = _auto_crop_bars(img)
        if auto:
            crop = auto
            if face is not None:
                face = _remap_box(face, crop, orig_w, orig_h)
            if others:
                others = [_remap_box(b, crop, orig_w, orig_h) for b in others]
    if crop:
        w, h, x, y = crop
        img = img.crop((x, y, x + w, y + h))
    img = _maybe_upscale(img)
    sw, sh = img.size
    img = ImageOps.fit(img, (W, H), method=Image.Resampling.LANCZOS)
    img = ImageEnhance.Contrast(img).enhance(1.12)
    img = ImageEnhance.Sharpness(img).enhance(1.18)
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
        img = _draw_headline(img, text, words, right, room, boxes, theme)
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
