"""Image prep for genres built from pictures instead of footage.

`ct panels <strip or folder>`  manhwa / webtoon: cut a long vertical strip into panels at its blank gutters,
                               so each panel becomes a shot (tall ones scroll, wide ones push).
`ct cutout <image>`            affiliate / product: subject cut-out (Apple Vision on macOS 14+, else a white-
                               background key, the norm for official store images) composed onto a clean
                               gradient card with a soft shadow, ready as a shot.
Both write PNGs into the project's media/img folder (or --out) and print one line per file, so an agent can use
them as `vis` ids after `ct ingest`.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

SWIFT_SRC = Path(__file__).with_name("cutout.swift")
GUTTER_STD = 6.0      # a row this uniform (std of luma) is gutter, not art
MIN_GUTTER = 0.025    # of the strip width: shorter blank runs are inside a panel (sky, speech-bubble gaps)
MIN_PANEL = 0.30      # of the width: shorter slices are gutter debris


def _rows_blank(a: np.ndarray) -> np.ndarray:
    """Gutter rows: flat AND paper-white or ink-black (a flat sky or wall inside a panel is neither)."""
    m = a.mean(axis=1)
    return (a.std(axis=1) < GUTTER_STD) & ((m > 232) | (m < 22))


def slice_strip(path: Path) -> list[tuple[int, int]]:
    """[(top, bottom)] panel rows of a webtoon strip."""
    im = Image.open(path).convert("L")
    a = np.asarray(im, np.float32)
    h, w = a.shape
    blank = _rows_blank(a)
    min_gap, min_panel = max(8, int(w * MIN_GUTTER)), max(40, int(w * MIN_PANEL))
    cuts, run = [], 0
    for y in range(h):
        if blank[y]:
            run += 1
            continue
        if run >= min_gap:
            cuts.append((y - run, y))
        run = 0
    if run:
        cuts.append((h - run, h))
    panels: list[tuple[int, int]] = []
    top = 0
    for g0, g1 in cuts + [(h, h)]:
        if g0 - top >= min_panel:
            panels.append((top, g0))
        elif g0 > top and panels and top - panels[-1][1] < min_gap * 3:  # a sliver right under a panel belongs to it
            panels[-1] = (panels[-1][0], g0)
        top = g1
    return panels or [(0, h)]


def panels(src: Path, out: Path, prefix: str = "panel") -> list[tuple[Path, int, int]]:
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")) if src.is_dir() else [src]
    out.mkdir(parents=True, exist_ok=True)
    res, n = [], 0
    for f in files:
        im = Image.open(f).convert("RGB")
        for a, b in slice_strip(f):
            n += 1
            p = out / f"{prefix}_{n:03d}.png"
            im.crop((0, a, im.width, b)).save(p)
            res.append((p, im.width, b - a))
    return res


def cutout_bin() -> Path | None:
    from .project import home

    out = home() / "bin" / "ctcutout"
    if out.exists() and out.stat().st_mtime >= SWIFT_SRC.stat().st_mtime:
        return out
    if not shutil.which("swiftc"):
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(["swiftc", "-O", str(SWIFT_SRC), "-o", str(out)], capture_output=True)
    return out if p.returncode == 0 and out.exists() else None


def white_key(im: Image.Image, tol: int = 18) -> Image.Image:
    """Alpha from a flood fill of near-white pixels connected to the border (store images on white)."""
    import cv2

    a = np.asarray(im.convert("RGB"), np.int16)
    near = (255 - a).max(axis=2) <= tol
    _, lab = cv2.connectedComponents(near.astype(np.uint8), connectivity=4)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    bg = np.isin(lab, list(edge))
    alpha = np.where(bg, 0, 255).astype(np.uint8)
    m = Image.fromarray(alpha).filter(ImageFilter.GaussianBlur(1.2))
    out = im.convert("RGBA")
    out.putalpha(m)
    return out


def cut(src: Path, tmp: Path) -> tuple[Image.Image, str]:
    b = cutout_bin()
    if b is not None:
        o = tmp / (src.stem + "_cut.png")
        p = subprocess.run([str(b), str(src), str(o)], capture_output=True, text=True)
        if p.stdout.strip() == "ok" and o.exists():
            return Image.open(o).convert("RGBA"), "vision"
    try:
        return white_key(Image.open(src)), "white-key"
    except ImportError:
        return Image.open(src).convert("RGBA"), "none"


def card(obj: Image.Image, size: tuple[int, int], colors: tuple[str, str] = ("#1d2b64", "#f8cdda")) -> Image.Image:
    """Cut-out centred on a diagonal gradient, 72 % of the short side, soft contact shadow."""
    W, H = size
    c0, c1 = (np.array(Image.new("RGB", (1, 1), c).getpixel((0, 0)), np.float32) for c in colors)
    yy, xx = np.mgrid[0:H, 0:W]
    t = ((xx / W) * 0.5 + (yy / H) * 0.5)[..., None]
    bg = Image.fromarray((c0 * (1 - t) + c1 * t).astype(np.uint8))
    bb = obj.getbbox() or (0, 0, obj.width, obj.height)
    obj = obj.crop(bb)
    k = min(W, H) * 0.72 / max(obj.width, obj.height)
    obj = obj.resize((max(1, round(obj.width * k)), max(1, round(obj.height * k))), Image.LANCZOS)
    x, y = (W - obj.width) // 2, (H - obj.height) // 2
    sh = Image.new("L", (W, H), 0)
    sh.paste(obj.getchannel("A").point(lambda v: v * 0.55), (x + round(W * 0.012), y + round(H * 0.03)))
    sh = sh.filter(ImageFilter.GaussianBlur(min(W, H) * 0.025))
    bg.paste((10, 10, 20), (0, 0), sh)
    bg.paste(obj, (x, y), obj)
    return bg


def cutout(src: Path, out: Path, size: tuple[int, int], tmp: Path) -> tuple[Path, Path, str]:
    obj, how = cut(src, tmp)
    out.mkdir(parents=True, exist_ok=True)
    png = out / f"{src.stem}_cut.png"
    obj.save(png)
    cardp = out / f"{src.stem}_card.png"
    card(obj, size).save(cardp)
    return png, cardp, how
