"""Procedural 3D LUTs: every look is generated from math, so its license is ours.

The grade operates on display-referred (gamma-encoded) RGB in [0, 1]:
white balance -> exposure -> S-curve contrast -> tanh highlight shoulder -> lift ->
saturation around Rec.709 luma -> shadow/highlight split toning.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .rigs import Grade

SIZE = 33
LUMA = np.array([0.2126, 0.7152, 0.0722])


def apply_grade(rgb: np.ndarray, g: Grade) -> np.ndarray:
    x = rgb * np.asarray(g.wb) + g.exposure
    xc = np.clip(x, 0.0, 1.0)
    x = x + g.contrast * (xc * xc * (3.0 - 2.0 * xc) - xc)
    if g.shoulder > 0:
        k = 1.0 - 0.35 * g.shoulder
        over = np.maximum(x - k, 0.0)
        x = np.where(x > k, k + (1.0 - k) * np.tanh(over / (1.0 - k)), x)
    x = g.lift + (1.0 - g.lift) * x
    lum = (x * LUMA).sum(axis=-1, keepdims=True)
    x = lum + g.saturation * (x - lum)
    lum = np.clip((x * LUMA).sum(axis=-1, keepdims=True), 0.0, 1.0)
    x = x + (1.0 - lum) ** 2 * np.asarray(g.shadow_tint) + lum**2 * np.asarray(g.highlight_tint)
    return np.clip(x, 0.0, 1.0)


def lattice(size: int = SIZE) -> np.ndarray:
    """(size^3, 3) RGB lattice in .cube order: red varies fastest, then green, then blue."""
    v = np.linspace(0.0, 1.0, size)
    b, g, r = np.meshgrid(v, v, v, indexing="ij")
    return np.stack([r.ravel(), g.ravel(), b.ravel()], axis=-1)


def write_cube(path: Path, g: Grade, title: str, size: int = SIZE) -> Path:
    out = apply_grade(lattice(size), g)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        f.write(f'TITLE "{title} (CineToken procedural)"\nLUT_3D_SIZE {size}\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n')
        np.savetxt(f, out, fmt="%.6f")
    tmp.replace(path)  # atomic: parallel renders never see a half-written LUT
    return path
