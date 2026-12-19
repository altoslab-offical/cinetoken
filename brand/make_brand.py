"""Writes the CineToken mark and wordmark SVGs. Usage: python make_brand.py <out_dir> <Inter variable .ttf> (needs fonttools).
Inter: github.com/google/fonts/tree/main/ofl/inter (SIL OFL 1.1)."""

import sys
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from pathlib import Path
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
INK, ACCENT, PAPER = "#111113", "#FF5A36", "#FFFFFF"

def bars(fg, accent, x0=44, unit=1.0):
    """Five rounded bars whose lengths draw a right-pointing triangle: lines of text that play."""
    h, gap, y = 10, 4, 31
    out = []
    for i, w in enumerate((20, 40, 60, 40, 20)):
        out.append(f'<rect x="{x0}" y="{y + i*(h+gap)}" width="{w}" height="{h}" rx="5" fill="{accent if i == 2 else fg}"/>')
    return "".join(out)

def mark(bg, fg, accent):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128">'
            f'<rect width="128" height="128" rx="28" fill="{bg}"/>{bars(fg, accent)}</svg>')

font = instantiateVariableFont(TTFont(sys.argv[2] if len(sys.argv) > 2 else "Inter.ttf"), {"wght": 700, "opsz": 32})
gs, cmap, upm = font.getGlyphSet(), font.getBestCmap(), font["head"].unitsPerEm
def word(text, size, x, y, fill, tracking=-0.02):
    s = size / upm; paths = []; cx = 0
    for ch in text:
        g = cmap[ord(ch)]; pen = SVGPathPen(gs)
        gs[g].draw(TransformPen(pen, (s, 0, 0, -s, x + cx, y)))
        paths.append(pen.getCommands()); cx += gs[g].width * s + tracking * size
    return f'<path d="{" ".join(paths)}" fill="{fill}"/>', cx

def lockup(dark):
    bg, fg, ink = (INK, PAPER, PAPER) if dark else (PAPER, INK, INK)
    w1, l1 = word("Cine", 64, 150, 86, ink); w2, l2 = word("Token", 64, 150 + l1, 86, ACCENT)
    W = int(150 + l1 + l2 + 24)
    icon = f'<g><rect width="128" height="128" rx="28" fill="{INK}"/>{bars(PAPER, ACCENT)}</g>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} 128" width="{W}" height="128">'
            f'<rect width="{W}" height="128" fill="{bg}"/>{icon}{w1}{w2}</svg>')

(OUT / "mark.svg").write_text(mark(INK, PAPER, ACCENT))
(OUT / "mark-light.svg").write_text(mark(PAPER, INK, ACCENT))
(OUT / "logo-dark.svg").write_text(lockup(True))
(OUT / "logo-light.svg").write_text(lockup(False))
print("ok")
