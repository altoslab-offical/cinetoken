"""Thin-mask temporal ProPainter filler for moving overlays (orbs, drifting watermarks, heal passes).

Native-resolution crops that follow the mask, shot-cut aware, chunked with clean context, and
composited ONLY inside a 1-2px feathered mask (pixels outside the mask are byte-identical).
"""

from __future__ import annotations

import cv2
import numpy as np
import hashlib

from vidclean.v4.io import Patch


def _runs(idxs: list[int], max_gap: int = 2) -> list[list[int]]:
    runs: list[list[int]] = []
    for i in sorted(idxs):
        if runs and i - runs[-1][-1] <= max_gap:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def _shot_ids(idxs: list[int], cuts: set[int]) -> dict[int, int]:
    sid, out = 0, {}
    prev = None
    for i in sorted(idxs):
        if prev is not None and (i in cuts or i != prev + 1):
            # a gap in the loaded range is treated as a potential cut
            if i in cuts or i - prev > 1:
                sid += 1
        out[i] = sid
        prev = i
    return out


def _release_mps() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def _split_and_crossfade(pp, crops: list[np.ndarray], mks: list[np.ndarray]) -> list[np.ndarray]:
    mid, ov = len(crops) // 2, 6
    a = _inpaint_with_backoff(pp, crops[: mid + ov], mks[: mid + ov])
    b = _inpaint_with_backoff(pp, crops[mid - ov :], mks[mid - ov :])
    out = a[: mid - ov]
    for i in range(2 * ov):
        wb = (i + 0.5) / (2 * ov)
        out.append(np.clip(a[mid - ov + i].astype(np.float32) * (1 - wb) + b[i].astype(np.float32) * wb, 0, 255).astype(np.uint8))
    out.extend(b[2 * ov :])
    return out


def _retry_nan(pp, crops: list[np.ndarray], mks: list[np.ndarray]) -> list[np.ndarray]:
    """Recover from rare MPS fp/conv NaN (e.g. near-black/flat or tiny crops) via pad, open, split, or +16px resize."""
    h, w = crops[0].shape[:2]
    ph, pw = max(0, 128 - h), max(0, 128 - w)
    if ph or pw:
        pad_c = [cv2.copyMakeBorder(c, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) for c in crops]
        pad_m = [cv2.copyMakeBorder(m, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0) for m in mks]
        try:
            res = pp.inpaint_clip(pad_c, pad_m, raft_iters=4, neighbor_len=8, neighbor_stride=4, ref_stride=10)
            return [r[:h, :w] for r in res]
        except RuntimeError as exc:
            if "non-finite" not in str(exc).lower():
                raise
    clean_m = [cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) for m in mks]
    if not any(np.any(m) for m in clean_m):
        return [c.copy() for c in crops]
    try:
        return pp.inpaint_clip(crops, clean_m, raft_iters=4, neighbor_len=8, neighbor_stride=4, ref_stride=10)
    except RuntimeError as exc:
        if "non-finite" not in str(exc).lower():
            raise
    if len(crops) >= 20:
        return _split_and_crossfade(pp, crops, mks)
    # Last resort for short clip NaN on Metal: +16px jitter; if still NaN, raise instead of Telea blur
    nw, nh = ((w + 16 + 7) // 8) * 8, ((h + 16 + 7) // 8) * 8
    sc_c = [cv2.resize(c, (nw, nh), interpolation=cv2.INTER_CUBIC) for c in crops]
    sc_m = [(cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8) * 255 for m in clean_m]
    res = pp.inpaint_clip(sc_c, sc_m, raft_iters=4, neighbor_len=6, neighbor_stride=3, ref_stride=8)
    return [cv2.resize(r, (w, h), interpolation=cv2.INTER_AREA) for r in res]


def _inpaint_params() -> dict[str, int]:
    """Device-tuned ProPainter params (CUDA keeps full 8/8; 16GB MPS/CPU uses 6/6 to avoid swap thrash)."""
    try:
        import torch

        if torch.cuda.is_available():
            return {"raft_iters": 8, "neighbor_len": 8, "neighbor_stride": 4, "ref_stride": 10}
    except Exception:
        pass
    return {"raft_iters": 6, "neighbor_len": 6, "neighbor_stride": 4, "ref_stride": 10}


def _inpaint_with_backoff(pp, crops: list[np.ndarray], mks: list[np.ndarray]) -> list[np.ndarray]:
    """One temporal clip; retry on MPS OOM or rare MPS NaN (exit `except` first so tensors release)."""
    if not any(np.any(m) for m in mks):
        return [c.copy() for c in crops]
    err_kind = ""
    try:
        return pp.inpaint_clip(crops, mks, **_inpaint_params())
    except RuntimeError as exc:
        msg = str(exc).lower()
        if "non-finite" in msg:
            err_kind = "nan"
        elif "memory" in msg or "mps" in msg:
            err_kind = "oom"
        else:
            raise
    _release_mps()
    if err_kind == "nan":
        return _retry_nan(pp, crops, mks)
    if len(crops) >= 20:
        return _split_and_crossfade(pp, crops, mks)
    h, w = crops[0].shape[:2]
    if max(h, w) <= 320:
        raise RuntimeError(f"MPS OOM after backoff (len={len(crops)}, size={w}x{h})")
    sc = 0.78
    nw, nh = max(64, int(round(w * sc / 8.0)) * 8), max(64, int(round(h * sc / 8.0)) * 8)
    sc_c = [cv2.resize(c, (nw, nh), interpolation=cv2.INTER_AREA) for c in crops]
    sc_m = [(cv2.resize(m, (nw, nh), interpolation=cv2.INTER_LINEAR) > 40).astype(np.uint8) * 255 for m in mks]
    res = _inpaint_with_backoff(pp, sc_c, sc_m)
    return [cv2.resize(r, (w, h), interpolation=cv2.INTER_CUBIC) for r in res]


def _composite_core_frames(
    frames: dict[int, np.ndarray],
    masks: dict[int, np.ndarray],
    clip: list[int],
    core: list[int],
    results: list[np.ndarray],
    box: tuple[int, int, int, int],
    feather: float,
    out: dict[int, list[Patch]],
    done: set[int],
) -> None:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    core_set = set(core)
    for t, r in zip(clip, results):
        if t not in core_set:
            continue
        m = masks[t][y1:y2, x1:x2]
        if not np.any(m):
            continue
        if r.shape[:2] != (bh, bw):
            r = cv2.resize(r, (bw, bh), interpolation=cv2.INTER_CUBIC)
        orig = frames[t][y1:y2, x1:x2].astype(np.float32)
        mf = (m > 0).astype(np.float32)
        f = np.clip(np.maximum(cv2.GaussianBlur(mf, (0, 0), feather), mf), 0.0, 1.0)[:, :, None]
        comp = np.clip(r.astype(np.float32) * f + orig * (1.0 - f), 0, 255).astype(np.uint8)
        yy, xx = np.nonzero(f[:, :, 0] > 0.004)
        py1, py2, px1, px2 = int(yy.min()), int(yy.max()) + 1, int(xx.min()), int(xx.max()) + 1
        region = frames[t][y1 + py1 : y1 + py2, x1 + px1 : x1 + px2]
        sub_f = f[py1:py2, px1:px2]
        pasted = np.where(sub_f > 0.004, comp[py1:py2, px1:px2], region)
        frames[t][y1 + py1 : y1 + py2, x1 + px1 : x1 + px2] = pasted
        out.setdefault(t, []).append((x1 + px1, y1 + py1, pasted.copy()))
    done.update(core)


def _is_static_outside_union(
    frames: dict[int, np.ndarray], clip: list[int], box: tuple[int, int, int, int], union_crop: np.ndarray,
) -> bool:
    x1, y1, x2, y2 = box
    outside = cv2.dilate(union_crop, np.ones((3, 3), np.uint8)) == 0
    if int(outside.sum()) < 50 or len(clip) < 3:
        return False
    ref = frames[clip[0]][y1:y2, x1:x2][outside].astype(np.int16)
    step = max(1, len(clip) // 8)
    samples = sorted(set(clip[::step] + [clip[-1]]))
    for t in samples[1:]:
        diff = np.abs(frames[t][y1:y2, x1:x2][outside].astype(np.int16) - ref)
        if float(np.median(diff)) >= 2.0 or float(np.percentile(diff, 95)) >= 6.0:
            return False
    return True


def _try_static_donor_fill(
    frames: dict[int, np.ndarray],
    masks: dict[int, np.ndarray],
    clip: list[int],
    core: list[int],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    feather: float,
    out: dict[int, list[Patch]],
    done: set[int],
) -> bool:
    """Bypass ProPainter on static shots when >=99% of core masked pixels have >=3 unmasked donors."""
    bh, bw = y2 - y1, x2 - x1
    union_c = np.zeros((bh, bw), np.uint8)
    core_m = np.zeros((bh, bw), bool)
    for t in clip:
        m = None if t in done else masks.get(t)
        if m is not None:
            union_c = np.maximum(union_c, m[y1:y2, x1:x2])
    for t in core:
        if t in masks:
            core_m |= masks[t][y1:y2, x1:x2] > 0
    if not np.any(core_m) or not _is_static_outside_union(frames, clip, (x1, y1, x2, y2), union_c):
        return False

    valid = np.stack(
        [(np.ones((bh, bw), bool) if masks.get(t) is None else (masks[t][y1:y2, x1:x2] == 0)) for t in clip],
        axis=0,
    )
    donor_cnt = valid.sum(axis=0)
    covered = float((donor_cnt[core_m] >= 3).sum()) / float(core_m.sum())
    if covered < 0.99:
        return False
    stack = np.stack([frames[t][y1:y2, x1:x2].astype(np.float32) for t in clip], axis=0)
    stack[~valid] = np.nan
    with np.errstate(all="ignore"):
        med = np.nanmedian(stack, axis=0)
    hole = core_m & (donor_cnt < 3)
    if np.any(hole):
        med_u8 = np.nan_to_num(med, nan=0.0).clip(0, 255).astype(np.uint8)
        med_u8 = cv2.inpaint(med_u8, hole.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA)
    else:
        med_u8 = np.nan_to_num(med, nan=0.0).clip(0, 255).astype(np.uint8)
    _composite_core_frames(frames, masks, clip, core, [med_u8] * len(clip), (x1, y1, x2, y2), feather, out, done)
    return True


def _static_reuse_key(
    frames: dict[int, np.ndarray], masks: dict[int, np.ndarray], clip: list[int],
    core: list[int], box: tuple[int, int, int, int],
) -> tuple | None:
    """Return a cache key only for a fixed, stable overlay on a static shot.

    Reusing a generated patch is deliberately stricter than the donor median path.
    The mask geometry must be identical throughout the clip and the pixels next to
    the mask must be stable. This keeps moving people and shot transitions on the
    temporal model path.
    """
    if len(clip) < 5 or not core:
        return None
    x1, y1, x2, y2 = box
    local = []
    for t in clip:
        m = masks.get(t)
        if m is None:
            return None
        local.append(m[y1:y2, x1:x2] > 0)
    ref = local[0]
    if not ref.any() or any(np.count_nonzero(m ^ ref) > max(4, int(ref.size * 0.0005)) for m in local[1:]):
        return None
    # Check a narrow ring around the watermark. It catches a hand/face crossing
    # the hidden area even when a distant background is static.
    ring = cv2.dilate(ref.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ring &= ~ref
    if int(ring.sum()) < 50:
        return None
    # Earlier context frames may already contain the composited result from a
    # previous chunk. Compare only the new core frames so the cache remains
    # reusable without ever trusting a modified frame as evidence.
    first = frames[core[0]][y1:y2, x1:x2].astype(np.int16)
    for t in core[1:]:
        cur = frames[t][y1:y2, x1:x2].astype(np.int16)
        d = np.abs(cur - first)
        if (float(np.mean(d[ring])) >= 1.0 or float(np.median(d[ring])) >= 2.0
                or float(np.percentile(d[ring], 95)) >= 8.0):
            return None
    digest = hashlib.blake2b(ref.tobytes(), digest_size=12).hexdigest()
    # A still camera can jump between two individually static backgrounds.
    # Include the unmasked context in the key, not only the logo geometry.
    context = hashlib.blake2b(first[ring].tobytes(), digest_size=12).hexdigest()
    return (x1, y1, x2, y2, digest, context)


def _reuse_static_patch(
    frames: dict[int, np.ndarray], masks: dict[int, np.ndarray], clip: list[int], core: list[int],
    result: np.ndarray, box: tuple[int, int, int, int], feather: float,
    out: dict[int, list[Patch]], done: set[int],
) -> None:
    """Composite one temporally generated background patch over all core frames."""
    _composite_core_frames(frames, masks, clip, core, [result] * len(clip), box, feather, out, done)


def _fill_chunk(
    pp,
    frames: dict[int, np.ndarray],
    masks: dict[int, np.ndarray],
    clip: list[int],
    core: list[int],
    *,
    max_side: int,
    pad: int,
    feather: float,
    out: dict[int, list[Patch]],
    done: set[int] | None = None,
    static_cache: dict[tuple, np.ndarray] | None = None,
    stats: dict[str, int] | None = None,
) -> None:
    h, w = next(iter(frames.values())).shape[:2]
    done = done if done is not None else set()
    union = np.zeros((h, w), np.uint8)
    for t in clip:
        if t in masks and t not in done:
            union = np.maximum(union, masks[t])
    ys, xs = np.nonzero(union)
    if len(ys) == 0:
        return
    x1 = max(0, (int(xs.min()) - pad) // 8 * 8)
    y1 = max(0, (int(ys.min()) - pad) // 8 * 8)
    x2 = min(w, -(-(int(xs.max()) + pad) // 8) * 8)
    y2 = min(h, -(-(int(ys.max()) + pad) // 8) * 8)
    if _try_static_donor_fill(frames, masks, clip, core, x1, y1, x2, y2, feather, out, done):
        if stats is not None:
            stats["static_donor_chunks"] = stats.get("static_donor_chunks", 0) + 1
        return
    bw, bh = x2 - x1, y2 - y1
    sc = min(1.0, max_side / float(max(bw, bh)))
    dw = max(64, int(round(bw * sc / 8.0)) * 8)
    dh = max(64, int(round(bh * sc / 8.0)) * 8)
    crops, mks = [], []
    for t in clip:
        c = frames[t][y1:y2, x1:x2]
        m = None if t in done else masks.get(t)
        m = m[y1:y2, x1:x2] if m is not None else np.zeros((bh, bw), np.uint8)
        if (dw, dh) != (bw, bh):
            c = cv2.resize(c, (dw, dh), interpolation=cv2.INTER_AREA)
            m = (cv2.resize(m, (dw, dh), interpolation=cv2.INTER_LINEAR) > 40).astype(np.uint8) * 255
            m = cv2.dilate(m, np.ones((3, 3), np.uint8))
        crops.append(np.ascontiguousarray(c))
        mks.append(m)
    reuse_key = _static_reuse_key(frames, masks, clip, core, (x1, y1, x2, y2)) if static_cache is not None else None
    if reuse_key is not None and reuse_key in static_cache:
        _reuse_static_patch(frames, masks, clip, core, static_cache[reuse_key], (x1, y1, x2, y2), feather, out, done)
        if stats is not None:
            stats["static_reuse_chunks"] = stats.get("static_reuse_chunks", 0) + 1
        return
    res = _inpaint_with_backoff(pp, crops, mks)
    if reuse_key is not None and static_cache is not None:
        # Temporal median of only the core frames removes model noise before the
        # patch is reused. Do not cache context frames or a partial mask result.
        start = max(0, clip.index(core[0]))
        vals = res[start : start + len(core)]
        if vals:
            static_cache[reuse_key] = np.median(np.stack(vals, axis=0), axis=0).astype(np.uint8)
            if stats is not None:
                stats["static_reuse_seeds"] = stats.get("static_reuse_seeds", 0) + 1
    if stats is not None:
        stats["propainter_chunks"] = stats.get("propainter_chunks", 0) + 1
    _composite_core_frames(frames, masks, clip, core, res, (x1, y1, x2, y2), feather, out, done)
    _release_mps()


def fill_masked(
    pp,
    frames: dict[int, np.ndarray],
    masks: dict[int, np.ndarray],
    cuts: set[int],
    *,
    chunk: int = 24,
    ctx: int = 6,
    max_side: int = 640,
    pad: int = 20,
    feather: float = 1.2,
    only_frames: set[int] | None = None,
    stats: dict[str, int] | None = None,
) -> dict[int, list[Patch]]:
    """Fill `masks` (full-frame uint8) in `frames` (modified in place). Returns pasted patches per frame.

    When `only_frames` is set, only those frames are queued/composited, while `masks` for lookahead
    context frames inside `clip` still mask uncleaned future overlays so they cannot propagate backward.
    """
    if not masks:
        return {}
    sid = _shot_ids(list(frames), cuts)
    out: dict[int, list[Patch]] = {}
    masked = [
        t for t, m in masks.items()
        if t in frames and (only_frames is None or t in only_frames) and np.any(m)
    ]
    groups: list[list[int]] = []
    for run in _runs(masked):
        cur: list[int] = []
        for t in run:
            if cur and sid[t] != sid[cur[-1]]:
                groups.append(cur)
                cur = []
            cur.append(t)
        if cur:
            groups.append(cur)

    done: set[int] = set()
    static_cache: dict[tuple, np.ndarray] = {}
    for grp in groups:
        shot = sid[grp[0]]
        # A cache never crosses a discontinuity in the requested mask run. This
        # is a conservative guard for cuts and for disjoint rework windows that
        # happen to share the same crop geometry.
        static_cache = {}
        for c0 in range(0, len(grp), chunk):
            core = grp[c0 : c0 + chunk]
            lo, hi = core[0], core[-1]
            clip = [t for t in range(lo - ctx, hi + ctx + 1) if t in frames and sid.get(t) == shot]
            if len(clip) < 2:
                continue
            _fill_chunk(pp, frames, masks, clip, core, max_side=max_side, pad=pad, feather=feather,
                        out=out, done=done, static_cache=static_cache, stats=stats)
    if stats is not None:
        stats.setdefault("static_donor_chunks", 0)
        stats.setdefault("static_reuse_seeds", 0)
        stats.setdefault("static_reuse_chunks", 0)
        stats.setdefault("propainter_chunks", 0)
        stats["static_cache_entries"] = len(static_cache)
    return out
