"""M3 — anime glass-pill + corner banner cleaner v4 (replaces pill_dual's unblend/Telea/LaMa path).

The pill moves continuously (~2-3 px/frame, verified on 18149), so for every pixel under the capsule a
true background sample exists elsewhere in the shot; temporal ProPainter on a long same-shot clip
propagates those real pixels (static camera == exact donor). No Telea (smear), no single-frame LaMa
(flicker), no physical unblend as a final stage (4:2:0 edge flicker). Banner and pill are filled in
separate passes so each crop stays near native resolution.
"""

from __future__ import annotations

from dataclasses import fields
from zipfile import BadZipFile
import hashlib
from collections.abc import Iterator, Mapping
from pathlib import Path

import cv2
import numpy as np

from vidclean.probe import VideoInfo


_TRACK_CACHE_VERSION = 2


class LazyFrameMasks(Mapping[int, np.ndarray]):
    """Dictionary-compatible frame masks without retaining one full-frame array per frame.

    The old implementation allocated a 1280x720 mask for every frame.  This class keeps one
    local template and trajectory coordinates, then materializes a full-frame uint8 mask only
    when a consumer asks for that frame.  Callers can continue using ``get``, ``items``,
    membership, and iteration exactly as with the old dict.
    """

    def __init__(
        self,
        height: int,
        width: int,
        frame_positions: Mapping[int, tuple[int, int]],
        template: np.ndarray | None = None,
        static_mask: np.ndarray | None = None,
    ) -> None:
        if template is not None and template.ndim != 2:
            raise ValueError("template must be a 2D uint8 mask")
        if template is not None and template.dtype != np.uint8:
            template = np.asarray(template, dtype=np.uint8)
        if static_mask is not None:
            static_mask = np.asarray(static_mask, dtype=np.uint8)
            if static_mask.shape != (height, width):
                raise ValueError("static_mask must match frame dimensions")
        self.height = int(height)
        self.width = int(width)
        self._positions = dict(frame_positions)
        self._template = template.copy() if template is not None else None
        self._static = static_mask.copy() if static_mask is not None else None

    def __len__(self) -> int:
        return len(self._positions) if self._static is None else len(self._positions)

    def __iter__(self) -> Iterator[int]:
        return iter(self._positions)

    def __contains__(self, key: object) -> bool:
        return key in self._positions

    def __getitem__(self, t: int) -> np.ndarray:
        if t not in self._positions:
            raise KeyError(t)
        if self._static is not None:
            return self._static.copy()
        if self._template is None:
            raise KeyError(t)
        x, y = self._positions[t]
        out = np.zeros((self.height, self.width), dtype=np.uint8)
        th, tw = self._template.shape
        xa, ya = max(0, int(x)), max(0, int(y))
        xb, yb = min(self.width, int(x) + tw), min(self.height, int(y) + th)
        if xb > xa and yb > ya:
            out[ya:yb, xa:xb] = self._template[ya - int(y) : yb - int(y), xa - int(x) : xb - int(x)]
        return out

    @property
    def template_bytes(self) -> int:
        return int(0 if self._template is None else self._template.nbytes)

    @property
    def resident_bytes(self) -> int:
        return int((self._template.nbytes if self._template is not None else 0) + (self._static.nbytes if self._static is not None else 0))


class _SideAwareLazyMasks(LazyFrameMasks):
    """Lazy mask mapping for trajectories whose compact template changes by side."""

    def __init__(self, height: int, width: int, traj: Mapping[str, object], templates: Mapping[str, np.ndarray], positions: Mapping[int, tuple[int, int]], *, side_key: str = "pill_side") -> None:
        super().__init__(height, width, positions)
        self._templates = {str(k): np.asarray(v, dtype=np.uint8).copy() for k, v in templates.items()}
        sides = traj.get(side_key, traj.get("side", []))
        self._sides = {int(t): str(sides[t]) for t in positions if int(t) < len(sides)}

    def __getitem__(self, t: int) -> np.ndarray:
        if t not in self._positions:
            raise KeyError(t)
        template = self._templates.get(self._sides.get(t, ""))
        if template is None and self._templates:
            template = next(iter(self._templates.values()))
        if template is None:
            raise KeyError(t)
        x, y = self._positions[t]
        out = np.zeros((self.height, self.width), dtype=np.uint8)
        th, tw = template.shape
        xa, ya = max(0, int(x)), max(0, int(y))
        xb, yb = min(self.width, int(x) + tw), min(self.height, int(y) + th)
        if xb > xa and yb > ya:
            out[ya:yb, xa:xb] = template[ya - int(y) : yb - int(y), xa - int(x) : xb - int(x)]
        return out

    @property
    def resident_bytes(self) -> int:
        return int(sum(v.nbytes for v in self._templates.values()))


def _cache_signature(src: Path, info: VideoInfo) -> str:
    st = src.stat()
    # Include small content sentinels as well as stat metadata. This invalidates a copied-over
    # video that preserves size and timestamps, while avoiding a full multi-GB hash before every run.
    with src.open("rb") as fh:
        head = fh.read(65536)
        if st.st_size > 65536:
            fh.seek(max(0, st.st_size - 65536))
        tail = fh.read(65536)
    content = hashlib.sha256(head + tail).hexdigest()[:16]
    payload = f"{_TRACK_CACHE_VERSION}|{st.st_size}|{st.st_mtime_ns}|{content}|{info.width}x{info.height}|{info.r_frame_rate}"
    return hashlib.sha256(payload.encode()).hexdigest()[:20]


def _save_track(cache, sig, banners, pills, traj):
    data={"signature":np.asarray(sig)}
    for kind,items in (("banner",banners),("pill",pills)):
        for side,obj in items.items():
            for field in fields(obj):
                value=getattr(obj,field.name)
                if value is not None:
                    data[f"{kind}/{side}/{field.name}"]=np.asarray(value)
    for name,value in traj.items():
        arr=np.asarray(value)
        if arr.dtype.hasobject:
            if name not in ("side","pill_side"):
                raise TypeError(f"Unsupported trajectory dtype: {name}")
            arr=arr.astype(str)
        data[f"traj/{name}"]=arr
    tmp=cache.with_suffix(".partial.npz")
    np.savez(tmp,**data)
    tmp.replace(cache)


def _read_track(cache, sig=None):
    from vidclean.engines.pill_dual import PillBanner,PillTemplate
    with np.load(cache,allow_pickle=False) as z:
        if sig is not None and z["signature"].item()!=sig:
            raise ValueError("Stale trajectory")
        def load(kind,cls):
            out={}
            for side in ("L","R"):
                prefix=f"{kind}/{side}/"
                values={}
                for key in z.files:
                    if key.startswith(prefix):
                        arr=z[key]
                        values[key[len(prefix):]]=arr.item() if arr.ndim==0 else arr
                if values:
                    out[side]=cls(**values)
            return out
        return load("banner",PillBanner),load("pill",PillTemplate),{k[5:]:z[k] for k in z.files if k.startswith("traj/")}


def _track(src: Path, info: VideoInfo, work: Path):
    from vidclean.engines.pill_dual import calibrate_pill_assets, track_pill_video
    cache=work/"pill_track.npz"
    sig=_cache_signature(src,info)
    if cache.is_file():
        try:
            return _read_track(cache,sig)
        except (OSError,EOFError,ValueError,TypeError,BadZipFile,KeyError):
            pass
    banners,pills=calibrate_pill_assets(src,info)
    traj=track_pill_video(src,info,banners,pills)
    _save_track(cache,sig,banners,pills,traj)
    return banners,pills,traj


def _capsule_bounds(src: Path, info: VideoInfo, traj: dict, pills: dict) -> dict[str, np.ndarray]:
    """Tight per-side capsule masks (rim + glass + text), from the gradient median of tracked crops."""
    from vidclean.engines.pill_dual import _build_tight_capsule_mask, _tight_pill_bounds

    cap = cv2.VideoCapture(str(src))
    out = {}
    try:
        for side, pl in pills.items():
            b = _tight_pill_bounds(cap, traj, side, pl, info.height)
            out[side] = _build_tight_capsule_mask(pl.w, pl.h, b)
    finally:
        cap.release()
    return out


def _complete_banner_box(bn, w: int, h: int, banner_grow: int = 4) -> np.ndarray:
    """Fill internal holes of the corner banner and extend to the frame edge to cover scrolling marquees."""
    m = np.zeros((h, w), np.uint8)
    m[bn.y : bn.y + bn.h, bn.x : bn.x + bn.w] = bn.mask
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return m
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    if bn.side == "L" and x1 <= 24:
        x1 = 0
    if bn.side == "R" and x2 >= w - 48:
        x2 = w
    by1 = max(0, y1 - banner_grow)
    by2 = min(h, y2 + banner_grow)
    bx1 = max(0, x1 - (0 if x1 == 0 else banner_grow))
    bx2 = min(w, x2 + (0 if x2 == w else banner_grow))
    out = np.zeros((h, w), np.uint8)
    r = min(14, (by2 - by1) // 4, (bx2 - bx1) // 4)
    cv2.rectangle(out, (bx1 + r, by1), (bx2 - r - 1, by2 - 1), 255, -1)
    cv2.rectangle(out, (bx1, by1 + r), (bx2 - 1, by2 - r - 1), 255, -1)
    for cx, cy in ((bx1 + r, by1 + r), (bx2 - r - 1, by1 + r), (bx1 + r, by2 - r - 1), (bx2 - r - 1, by2 - r - 1)):
        cv2.circle(out, (cx, cy), r, 255, -1)
    return out


def pill_and_banner_masks(src: Path, info: VideoInfo, work: Path, *, pill_grow: int = 6, banner_grow: int = 4):
    banners, pills, traj = _track(src, info, work)
    caps = _capsule_bounds(src, info, traj, pills)
    kp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pill_grow + 1,) * 2)
    h, w = info.height, info.width
    completed_banners = {side: _complete_banner_box(bn, w, h, banner_grow=banner_grow) for side, bn in banners.items()}
    chosen_sides = {}
    pill_positions: dict[int, tuple[int, int]] = {}
    ban_positions: dict[int, tuple[int, int]] = {}
    n = len(traj["x"])
    for t in range(n):
        side = str(traj["side"][t])
        bm = completed_banners.get(side)
        if bm is not None:
            # Coordinates are irrelevant for static frame masks, but retaining the frame set
            # keeps dictionary membership semantics for shot-local consumers.
            ban_positions[t] = (0, 0)
        ps = side if side in caps else str(traj["pill_side"][t])
        chosen_sides[t] = ps
        cm = caps.get(ps)
        if cm is None or float(traj["score"][t]) < 0.0:
            continue
        x, y = int(traj["x"][t]), int(traj["y"][t])
        ph, pw = cm.shape
        if max(0, x) < min(w, x + pw) and max(0, y) < min(h, y + ph):
            # Store only the tracked origin. Dilation is applied once to a compact padded
            # template below. Padding preserves the old full-frame dilation halo at edges.
            pill_positions[t] = (x - pill_grow, y - pill_grow)
    pill_templates: dict[str, np.ndarray] = {}
    for side, cm in caps.items():
        padded = cv2.copyMakeBorder(cm, pill_grow, pill_grow, pill_grow, pill_grow, cv2.BORDER_CONSTANT, value=0)
        pill_templates[side] = cv2.dilate(padded, kp)
    # Side-aware mapping retains only compact templates and tracked origins.
    pill_m = _SideAwareLazyMasks(h, w, {"pill_side": chosen_sides}, pill_templates, pill_positions)
    # Keep side-specific corner masks. Unioning left and right banners would over-mask a frame
    # where only one side is present and can damage real scene detail.
    ban_m = _SideAwareLazyMasks(h, w, traj, completed_banners, ban_positions, side_key="side")
    meta = {
        "banners": {k: [b.x, b.y, b.w, b.h] for k, b in banners.items()},
        "pills": {k: [p.w, p.h] for k, p in pills.items()},
        "anchor_ratio": float(traj["anchor_ratio"][0]),
    }
    return pill_m, ban_m, traj, meta


def _glyph_map(bgr: np.ndarray) -> np.ndarray:
    """Opaque subtitle glyph pixels: jet-black-outlined pure white core (CC area>=6) + dark outline."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dark_core = (hsv[:, :, 2] < 45).astype(np.uint8)
    core = ((hsv[:, :, 1] < 35) & (hsv[:, :, 2] > 218)).astype(np.uint8) & cv2.dilate(dark_core, k5)
    n, lbl, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    core_clean = np.zeros_like(core)
    for j in range(1, n):
        if int(st[j, cv2.CC_STAT_AREA]) >= 6:
            core_clean[lbl == j] = 1
    ring = cv2.dilate(core_clean, k5) & (hsv[:, :, 2] < 55).astype(np.uint8)
    return (core_clean | ring).astype(bool)


def _restore_direct_glyphs(
    t: int, orig: dict[int, np.ndarray], filled: dict[int, np.ndarray], band_y: int,
    reg: np.ndarray, g_t: np.ndarray, outside: np.ndarray,
) -> bool:
    """Fallback when subtitles sit on top of the translucent pill across its entire lifetime."""
    g_in = g_t & reg
    if int(g_in.sum()) < 40:
        return False
    ok = int((g_t & outside).sum()) >= 40
    if not ok:
        for ref in (t - 2, t + 2):
            if ref not in orig:
                continue
            g_r = _glyph_map(orig[ref][band_y:]) & reg
            un = int((g_in | g_r).sum())
            if un and int((g_in & g_r).sum()) / un >= 0.75:
                ok = True
                break
    if not ok:
        return False
    v_orig = cv2.cvtColor(orig[t][band_y:], cv2.COLOR_BGR2HSV)[:, :, 2]
    paste = cv2.dilate(g_in.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & reg & ((v_orig > 185) | (v_orig < 65))
    filled[t][band_y:][paste] = orig[t][band_y:][paste]
    return True


def _find_sub_donor(
    t: int, orig: dict[int, np.ndarray], masks: dict[int, np.ndarray], band_y: int,
    reg: np.ndarray, g_t: np.ndarray, outside: np.ndarray, cuts: set[int], search: int,
) -> int | None:
    best, best_iou = None, 0.0
    k9 = np.ones((9, 9), np.uint8)
    for dt in sorted(range(-search, search + 1), key=abs):
        s = t + dt
        if dt == 0 or s not in orig:
            continue
        lo, hi = (s, t) if s < t else (t, s)
        if any(c in cuts for c in range(lo + 1, hi + 1)):
            continue
        ms = masks.get(s)
        reg_s = (ms[band_y:] > 0) if ms is not None else np.zeros_like(reg)
        if (reg_s & reg).any():
            continue
        g_s = _glyph_map(orig[s][band_y:])
        cmp = outside & ~cv2.dilate(reg_s.astype(np.uint8), k9).astype(bool)
        a, b = g_t & cmp, g_s & cmp
        un = int((a | b).sum())
        iou = (int((a & b).sum()) / un) if un else 0.0
        if iou > best_iou:
            best, best_iou = s, iou
        if best_iou >= 0.93:
            break
    return best if (best is not None and best_iou >= 0.85) else None


def _find_sub_donor_short(
    t: int, orig: dict[int, np.ndarray], masks: dict[int, np.ndarray], band_y: int, reg: np.ndarray,
    cuts: set[int], search: int = 48,
) -> int | None:
    """When the pill hides nearly the whole subtitle line, pick a same-shot unoccluded donor frame whose
    subtitle glyphs inside `reg` are stable (IoU >= 0.85 with s±3)."""
    for dt in sorted(range(-search, search + 1), key=abs):
        s = t + dt
        if dt == 0 or s not in orig:
            continue
        lo, hi = (s, t) if s < t else (t, s)
        if any(c in cuts for c in range(lo + 1, hi + 1)):
            continue
        ms = masks.get(s)
        reg_s = (ms[band_y:] > 0) if ms is not None else np.zeros_like(reg)
        if (reg_s & reg).any():
            continue
        gs = _glyph_map(orig[s][band_y:]) & reg
        if int(gs.sum()) < 25:
            continue
        ok_stable = False
        for ref_s in (s - 3, s + 3):
            if ref_s not in orig:
                continue
            gr = _glyph_map(orig[ref_s][band_y:]) & reg
            un = int((gs | gr).sum())
            if un and int((gs & gr).sum()) / un >= 0.85:
                ok_stable = True
                break
        if ok_stable:
            return s
    return None


def restore_subtitles(
    filled: dict[int, np.ndarray], orig: dict[int, np.ndarray], masks: dict[int, np.ndarray], band_y: int,
    *, search: int = 60, cuts: set[int] | None = None, target_frames: set[int] | None = None,
) -> dict:
    """Re-paste opaque subtitle glyphs that the pill fill destroyed, copied verbatim from a frame of the
    SAME subtitle line where the pill was elsewhere (donor checks always consult the full `masks`)."""
    cuts = cuts or set()
    stats = {"frames": 0, "restored": 0, "direct_restored": 0, "unresolved": []}
    k9 = np.ones((9, 9), np.uint8)
    iter_keys = sorted(target_frames) if target_frames is not None else sorted(masks)
    for t in iter_keys:
        m = masks.get(t)
        if m is None or t not in filled or t not in orig:
            continue
        reg = m[band_y:] > 0
        if not reg.any():
            continue
        stats["frames"] += 1
        g_t = _glyph_map(orig[t][band_y:])
        outside = ~cv2.dilate(reg.astype(np.uint8), k9).astype(bool)
        if int((g_t & outside).sum()) < 20:
            best = _find_sub_donor_short(t, orig, masks, band_y, reg, cuts)
        else:
            best = _find_sub_donor(t, orig, masks, band_y, reg, g_t, outside, cuts, search)
        if best is None:
            if _restore_direct_glyphs(t, orig, filled, band_y, reg, g_t, outside):
                stats["restored"] += 1
                stats["direct_restored"] += 1
            elif int((g_t & reg).sum()) >= 30:
                stats["unresolved"].append(t)
            continue
        g_d = _glyph_map(orig[best][band_y:]) & reg
        g_d = cv2.dilate(g_d.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & reg
        filled[t][band_y:][g_d] = orig[best][band_y:][g_d]
        stats["restored"] += 1
    stats["unresolved"] = stats["unresolved"][:50]
    return stats


def _pill_prop_masks(
    masks: dict[int, np.ndarray], orig_buf: dict[int, np.ndarray],
    core_lo: int, core_hi: int, ctx: int, band_y: int,
) -> dict[int, np.ndarray]:
    """Union subtitle glyphs inside the pill sweep into propagation masks so neighbouring subtitle text
    cannot bleed across frames into a pill hole (keeps ProPainter crop tight around the pill)."""
    sub_m = {t: masks[t] for t in range(core_lo, core_hi + ctx + 1) if t in masks and t in orig_buf}
    if not sub_m:
        return sub_m
    sample = next(iter(sub_m.values()))
    bh, bw = sample.shape[0] - band_y, sample.shape[1]
    any_band = np.zeros((bh, bw), dtype=np.uint8)
    for m in sub_m.values():
        any_band |= (m[band_y:] > 0).astype(np.uint8)
    if not any_band.any():
        return sub_m
    sweep_band = cv2.dilate(any_band, np.ones((17, 17), np.uint8)) > 0
    k5 = np.ones((5, 5), np.uint8)
    prop_m: dict[int, np.ndarray] = {}
    for t in range(core_lo - ctx, core_hi + ctx + 1):
        if t not in orig_buf:
            continue
        g = cv2.dilate(_glyph_map(orig_buf[t][band_y:]).astype(np.uint8) * 255, k5)
        g[~sweep_band] = 0
        if t in sub_m:
            m_copy = sub_m[t].copy()
            m_copy[band_y:] = np.maximum(m_copy[band_y:], g)
            prop_m[t] = m_copy
        elif t < core_lo and np.any(g):
            m_zero = np.zeros_like(sample)
            m_zero[band_y:] = g
            prop_m[t] = m_zero
    return prop_m


def _flush_pill_batch(
    pp, proc_stdin, frames: dict[int, np.ndarray], orig_buf: dict[int, np.ndarray],
    masks: dict[int, np.ndarray], core: list[int], cuts: set[int], band_y: int,
    *, chunk: int, ctx: int, max_side: int, sub_stats: dict,
) -> None:
    from vidclean.v4.fill import fill_masked

    core_set = set(core)
    prop_m = _pill_prop_masks(masks, orig_buf, core[0], core[-1], ctx, band_y)
    if prop_m:
        fill_masked(pp, frames, prop_m, cuts, chunk=chunk, ctx=ctx, max_side=max_side, only_frames=core_set)
        for t in core:
            if t not in frames or t not in orig_buf:
                continue
            pm = masks.get(t)
            keep_orig = np.ones(frames[t][band_y:].shape[:2], dtype=bool) if pm is None else ~(pm[band_y:] > 0)
            frames[t][band_y:][keep_orig] = orig_buf[t][band_y:][keep_orig]
        st = restore_subtitles(frames, orig_buf, masks, band_y, cuts=cuts, target_frames=core_set)
        sub_stats["frames"] += st["frames"]
        sub_stats["restored"] += st["restored"]
        sub_stats["direct_restored"] += st.get("direct_restored", 0)
        sub_stats["unresolved"].extend(st["unresolved"])
    for t in core:
        if t in frames and t in core_set:
            proc_stdin.write(frames[t].tobytes())


def fill_pill_stage(
    pp, stage_in: Path, stage_out: Path, info: VideoInfo, masks: dict[int, np.ndarray], cuts: set[int],
    *, batch: int = 120, ctx: int = 48, chunk: int = 24, fill_ctx: int = 10, max_side: int = 576,
) -> dict:
    """Single-pass streaming decode -> rolling window fill + subtitle restore -> lossless FFV1 pipe."""
    import subprocess

    from vidclean import encode as enc
    from vidclean.v4.fill import _release_mps
    from vidclean.v4.io import iter_frames

    stage_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = stage_out.with_name(stage_out.stem + ".partial" + stage_out.suffix)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{info.width}x{info.height}", "-r", info.r_frame_rate,
        "-i", "pipe:0", "-i", str(stage_in), "-map", "0:v:0", "-map", "1:a?",
        *enc.build_encode_vf(info), *enc.build_video_encode_args(info, hw=False),
        *enc.build_audio_copy_args(info), str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    band_y = int(round(info.height * 0.78))
    sub_stats: dict = {"frames": 0, "restored": 0, "direct_restored": 0, "unresolved": []}
    frames: dict[int, np.ndarray] = {}
    orig_buf: dict[int, np.ndarray] = {}
    next_emit = 0
    try:
        for t, fr in iter_frames(stage_in, info):
            frames[t] = fr
            orig_buf[t] = fr.copy()
            if t - next_emit + 1 >= batch + ctx:
                core = list(range(next_emit, next_emit + batch))
                _flush_pill_batch(
                    pp, proc.stdin, frames, orig_buf, masks, core, cuts, band_y,
                    chunk=chunk, ctx=fill_ctx, max_side=max_side, sub_stats=sub_stats,
                )
                next_emit += batch
                drop_before = next_emit - ctx
                for k in [k for k in frames if k < drop_before]:
                    del frames[k]
                    del orig_buf[k]
                _release_mps()
        last_t = max(frames) if frames else -1
        while next_emit <= last_t:
            end_t = min(last_t + 1, next_emit + batch)
            core = list(range(next_emit, end_t))
            _flush_pill_batch(
                pp, proc.stdin, frames, orig_buf, masks, core, cuts, band_y,
                chunk=chunk, ctx=fill_ctx, max_side=max_side, sub_stats=sub_stats,
            )
            next_emit = end_t
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"fill_pill_stage encode failed rc={proc.returncode}")
    tmp.replace(stage_out)
    sub_stats["unresolved"] = sub_stats["unresolved"][:60]
    return sub_stats
