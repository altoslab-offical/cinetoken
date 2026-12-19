"""Asset library: `ct init-assets`, `ct import-pack`, and the registry the mixer reads.

Layout (~/.cinetoken/assets, override with CINETOKEN_HOME):
  luts/<rig>.cube           procedural LUTs (ours)
  sfx/<cat>/<cat>_NN.wav    Core Open Pack: synthesized, CC0 by construction
  music/<id>.wav            synthesized beds (seamless loops)
  pro/<pack>/...            Local Pro: imported packs; never committed, never redistributed
  registry.toon             one row per sample with its anchor

Every sample is normalised the same way (the brief's spec): head/tail silence trimmed
with a threshold *relative to the peak* (an absolute -50 dB gate ate whoosh swells in
the research run), peak -> -3 dBFS, then the anchor is measured on the trimmed file:
  peak  (whoosh, riser, braam): 30 ms RMS envelope maximum -> lands on the cut
  onset (hit, pop, click, ...): first 5 ms RMS above -10.5 dB re peak -> lands on the cut
"""

from __future__ import annotations

import functools
import zlib
import re
import shutil
from pathlib import Path

import numpy as np
import toon_format

from . import ffmpeg
from .lut import write_cube
from .project import assets_dir
from .rigs import RIGS
from .synth import MUSIC_GEN, SFX_GEN, SR

PEAK_CATS = {"whoosh_fast", "whoosh_heavy", "riser_short", "riser_vacuum", "braam"}
LOOP_CATS = {"amb_drone", "amb_rain", "tick_clock"}
VARIANTS = 6
TRIM_REL_DB = -45.0
NORM_PEAK_DB = -3.0

# filename keyword -> category, for import-pack
_KEYWORDS = [
    (r"whoosh|swoosh|swish|whip|swipe", "whoosh_fast"),
    (r"riser|rise|build|uplifter|tension", "riser_short"),
    (r"braam|brahm|horn|blast", "braam"),
    (r"drop|downer|sub.?boom", "sub_drop"),
    (r"impact|hit|boom|thud|slam|punch", "hit_sub"),
    (r"shutter|camera", "shutter"),
    (r"tick|clock", "tick_clock"),
    (r"paper|page|book", "foley_paper"),
    (r"glitch|zap|digital|static", "glitch_zap"),
    (r"pop|bubble", "pop_soft"),
    (r"click|ui|button", "ui_click"),
    (r"rain", "amb_rain"),
    (r"drone|ambien|atmos|room.?tone", "amb_drone"),
]


def _rms(x: np.ndarray, win: int) -> np.ndarray:
    m = x if x.ndim == 1 else np.abs(x).max(axis=1)
    k = np.ones(max(1, win)) / max(1, win)
    return np.sqrt(np.convolve(m.astype(np.float64) ** 2, k, mode="same"))


def normalize_and_anchor(x: np.ndarray, cat: str, loop: bool = False) -> tuple[np.ndarray, int]:
    """Trim (peak-relative), peak-normalise to -3 dBFS, return (audio, anchor_ms)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = np.stack([x, x], axis=1)
    peak = float(np.abs(x).max()) or 1.0
    if not loop:
        env = _rms(x, int(0.005 * SR))
        thr = env.max() * 10 ** (TRIM_REL_DB / 20)
        idx = np.nonzero(env > thr)[0]
        if idx.size:
            a = max(0, idx[0] - int(0.004 * SR))
            b = min(len(x), idx[-1] + int(0.02 * SR))
            x = x[a:b].copy()
            n = min(len(x) // 4, int(0.01 * SR))
            if n:
                x[-n:] *= np.linspace(1, 0, n)[:, None]
    x *= 10 ** (NORM_PEAK_DB / 20) / peak
    if cat in PEAK_CATS:
        anchor = int(np.argmax(_rms(x, int(0.03 * SR))))
    else:
        env = _rms(x, int(0.005 * SR))
        over = np.nonzero(env >= env.max() * 10 ** (-10.5 / 20))[0]
        anchor = int(over[0]) if over.size else 0
    return x.astype(np.float32), round(anchor * 1000 / SR)


def _write(path: Path, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.wav")
    ffmpeg.run(["-f", "f32le", "-ar", str(SR), "-ac", str(x.shape[1] if x.ndim == 2 else 1), "-i", "-", "-c:a", "pcm_s24le", str(tmp)],
               input=np.ascontiguousarray(x, dtype=np.float32).tobytes())
    tmp.replace(path)


def init_assets(force: bool = False, log=print) -> list[str]:
    root = assets_dir()
    made: list[str] = []
    for name, rig in RIGS.items():
        if name == "identity":
            continue
        p = root / "luts" / f"{name}.cube"
        if force or not p.exists():
            write_cube(p, rig.grade, name)
            made.append(str(p))
    rows = _load_rows(root)
    rows = [r for r in rows if r.get("pack") != "core"]  # rebuild core rows, keep imported packs
    for cat, gen in SFX_GEN.items():
        n = 2 if cat in LOOP_CATS else VARIANTS
        for k in range(1, n + 1):
            rel = f"sfx/{cat}/{cat}_{k:02d}.wav"
            p = root / rel
            if force or not p.exists():
                x, anchor = normalize_and_anchor(gen(np.random.default_rng(1000 * k + zlib.crc32(cat.encode()) % 997)), cat, cat in LOOP_CATS)
                _write(p, x)
                made.append(rel)
            else:
                x = ffmpeg.decode_audio(p, sr=SR, mono=False)
                _, anchor = normalize_and_anchor(x, cat, cat in LOOP_CATS)
            dur = round(len(ffmpeg.decode_audio(p, sr=SR, mono=True)) * 1000 / SR)
            rows.append({"id": f"{cat}_{k:02d}", "cat": cat, "file": rel, "anchor_ms": anchor, "dur_ms": dur, "pack": "core", "license": "CC0 (synthesized)"})
    for mid, gen in MUSIC_GEN.items():
        rel = f"music/{mid}.wav"
        p = root / rel
        if force or not p.exists():
            log(f"  synthesizing bed {mid}")
            x = gen(np.random.default_rng(zlib.crc32(mid.encode())))
            x = x / (np.abs(x).max() + 1e-9) * 10 ** (-3 / 20)
            _write(p, x)
            made.append(rel)
    (root / "pro").mkdir(parents=True, exist_ok=True)
    _save_rows(root, rows)
    made.append("registry.toon")
    registry.cache_clear()
    return made


def _load_rows(root: Path) -> list[dict]:
    reg = root / "registry.toon"
    if not reg.exists():
        return []
    doc = toon_format.decode(reg.read_text())
    return list(doc.get("sfx", []) if isinstance(doc, dict) else [])


def _save_rows(root: Path, rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda r: (r["cat"], r["id"]))
    music = [{"id": p.stem, "file": f"music/{p.name}"} for p in sorted((root / "music").glob("*.wav"))]
    text = "# CineToken asset registry (generated by ct init-assets / ct import-pack)\n" + toon_format.encode({"v": 1, "sfx": rows, "music": music}) + "\n"
    tmp = root / "registry.toon.part"
    tmp.write_text(text)
    tmp.replace(root / "registry.toon")


def guess_cat(name: str, dur_s: float) -> str | None:
    low = name.lower()
    for pat, cat in _KEYWORDS:
        if re.search(pat, low):
            if cat == "whoosh_fast" and dur_s > 1.0:
                return "whoosh_heavy"
            return cat
    return None


def import_pack(src: Path, pack: str | None = None, cat: str | None = None, log=print, license: str = "local-pro (no redistribution)") -> dict:
    """Copy a royalty-free pack into assets/pro/<pack>, normalised, with anchors.

    The originals stay where they are; the processed copies stay local (assets/pro is
    never part of the open pack), which keeps "no redistribution" licenses honest.
    """
    from .catalog import SFX

    root = assets_dir()
    pack = pack or re.sub(r"[^a-z0-9]+", "_", src.name.lower()).strip("_") or "pack"
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in (".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg") and not p.name.startswith("."))

    def folder_cat(f: Path) -> str | None:  # pack/fahhh/take_1.wav -> fahhh
        for d in f.relative_to(src).parents:
            name = re.sub(r"[^a-z0-9]+", "_", d.name.lower()).strip("_")
            if name in SFX:
                return name
        return None

    plan: list[tuple[Path, str | None]] = [(f, cat or folder_cat(f)) for f in files]
    # Additive by category: re-importing a pack replaces only the categories this import brings, so
    # `--name memes --cat fahhh` then `--name memes --cat metal_pipe` keeps both. A plain re-import of the
    # whole folder (no --cat, no category folders) replaces the pack as before.
    whole = cat is None and not any(c for _, c in plan)
    replaced = None if whole else {c or guess_cat(f.stem, 0.5) for f, c in plan} - {None}
    if replaced and "whoosh_fast" in replaced:
        replaced.add("whoosh_heavy")  # the guess depends on length, known only after decoding
    rows = [r for r in _load_rows(root) if r.get("pack") != pack or (replaced is not None and r.get("cat") not in replaced)]
    if whole:
        shutil.rmtree(root / "pro" / pack, ignore_errors=True)
    else:
        for c in replaced:
            shutil.rmtree(root / "pro" / pack / c, ignore_errors=True)
    added, skipped = 0, []
    for k, (f, c) in enumerate(plan, start=1):
        try:
            x = ffmpeg.decode_audio(f, sr=SR, mono=False)
        except ffmpeg.FFmpegError:
            skipped.append(f.name)
            continue
        c = c or guess_cat(f.stem, len(x) / SR)
        if c is None or (replaced is not None and c not in replaced):
            skipped.append(f.name)
            continue
        y, anchor = normalize_and_anchor(x, c, c in LOOP_CATS)
        rel = f"pro/{pack}/{c}/{k:04d}_{re.sub(r'[^A-Za-z0-9]+', '_', f.stem)[:40]}.wav"
        _write(root / rel, y)
        rows.append({"id": f"{pack}_{c}_{k:04d}", "cat": c, "file": rel, "anchor_ms": anchor, "dur_ms": round(len(y) * 1000 / SR), "pack": pack, "license": license})
        added += 1
    _save_rows(root, rows)
    registry.cache_clear()
    log(f"imported {added} samples into pro/{pack}; skipped {len(skipped)} (no category: rename or pass --cat)")
    return {"pack": pack, "added": added, "skipped": skipped[:20]}


@functools.cache
def registry() -> dict:
    root = assets_dir()
    if not (root / "registry.toon").exists():
        init_assets()
    doc = toon_format.decode((root / "registry.toon").read_text())
    core = {r["cat"] for r in doc.get("sfx", []) if r.get("pack") == "core"}
    if set(SFX_GEN) - core:  # an upgrade added sound codes: synthesize just those (existing files are reused)
        init_assets()
        doc = toon_format.decode((root / "registry.toon").read_text())
    by_cat: dict[str, list[dict]] = {}
    for r in doc.get("sfx", []):
        by_cat.setdefault(r["cat"], []).append(r)
    # Local Pro samples win over the synthesized core when both exist
    for cat, rs in by_cat.items():
        pro = [r for r in rs if r.get("pack") != "core"]
        by_cat[cat] = pro or rs
    return {"sfx": by_cat, "music": {m["id"]: m["file"] for m in doc.get("music", [])}}


def music_ids() -> list[str]:
    try:
        return list(registry()["music"])
    except Exception:
        return list(MUSIC_GEN)


def music_path(mid: str) -> Path | None:
    if mid not in MUSIC_GEN and mid not in music_ids():
        return None
    rel = registry()["music"].get(mid)
    return assets_dir() / rel if rel else None


def remove_pack(pack: str) -> None:
    root = assets_dir()
    shutil.rmtree(root / "pro" / pack, ignore_errors=True)
    _save_rows(root, [r for r in _load_rows(root) if r.get("pack") != pack])
    registry.cache_clear()
