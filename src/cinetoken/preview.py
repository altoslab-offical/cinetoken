"""Contact sheets: one image per <=24 shots, so an agent reviews a cut with one look.

Each tile is the middle frame of a shot, labelled `r<row> <cam> <cut> <dur>s`.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import ffmpeg
from .model import Edit
from .timeline import Timeline

COLS = 4
TILE_W = 320
PER_SHEET = 24


def contact_sheets(video: Path, tl: Timeline, edit: Edit, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("sheet_*.png"):
        old.unlink()
    mids = [v.frame_start + v.frames // 2 for v in tl.vsegs]
    with tempfile.TemporaryDirectory() as td:
        sel = "+".join(f"eq(n\\,{n})" for n in mids)
        ffmpeg.run(["-i", str(video), "-vf", f"select='{sel}',scale={TILE_W}:-2", "-fps_mode", "passthrough", "-frames:v", str(len(mids)), f"{td}/f_%04d.png"])
        frames = sorted(Path(td).glob("f_*.png"))
        tiles = [Image.open(f).convert("RGB") for f in frames]
    if not tiles:
        return []
    th = tiles[0].height
    font = ImageFont.load_default()
    label_h = 16
    sheets = []
    for sheet_i in range(0, len(tiles), PER_SHEET):
        chunk = list(zip(tiles[sheet_i : sheet_i + PER_SHEET], tl.vsegs[sheet_i : sheet_i + PER_SHEET]))
        rows = (len(chunk) + COLS - 1) // COLS
        img = Image.new("RGB", (COLS * TILE_W, rows * (th + label_h)), (12, 12, 12))
        draw = ImageDraw.Draw(img)
        for k, (tile, v) in enumerate(chunk):
            x, y = (k % COLS) * TILE_W, (k // COLS) * (th + label_h)
            img.paste(tile, (x, y + label_h))
            shot = edit.shots[v.index]
            cut = shot.cut.kind + (f".{round(abs(shot.cut.offset) * 10)}" if shot.cut.kind in ("j", "l") else "")
            draw.text((x + 4, y + 2), f"r{v.row} {v.cam} {cut} {v.frames / tl.fps:.1f}s{' S' if v.sync else ''}", fill=(235, 235, 235), font=font)
        p = out_dir / f"sheet_{sheet_i // PER_SHEET + 1:02d}.png"
        img.save(p, optimize=True)
        sheets.append(p)
    return sheets
