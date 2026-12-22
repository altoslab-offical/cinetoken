"""Bounded, frame-exact incremental repair for V4 gate failures.

This module intentionally returns crop patches instead of a rewritten video. The
caller can merge the patches into its existing lossless stage and encode once.
Only the requested frame window plus a small same-shot context is decoded, so a
multi-hour source never becomes a full-video NumPy array.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import cv2

from vidclean import encode as enc
from vidclean.probe import VideoInfo
from vidclean.v4.fill import fill_masked
from vidclean.v4.io import Patch


REPAIR_VERSION = "repair-v1"


class RepairError(RuntimeError):
    """Raised when exact window repair cannot be proven safe."""


def _source_fingerprint(stage: Path) -> str:
    st = stage.stat()
    h = hashlib.blake2b(digest_size=16)
    h.update(str(stage.resolve()).encode())
    h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
    with stage.open("rb") as fh:
        h.update(fh.read(1 << 20))
        if st.st_size > (1 << 20):
            fh.seek(max(0, st.st_size - (1 << 20)))
            h.update(fh.read(1 << 20))
    return h.hexdigest()


def _probe_cfr(stage: Path) -> bool:
    """Reject VFR/timebase ambiguity before any frame-index based patching."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,avg_frame_rate,r_frame_rate:packet=duration_time",
        "-read_intervals",
        "%+#48",
        "-of",
        "json",
        str(stage),
    ]
    try:
        raw = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        data = json.loads(raw)
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError):
        return False
    stream = (data.get("streams") or [{}])[0]
    avg, rate = str(stream.get("avg_frame_rate", "")), str(stream.get("r_frame_rate", ""))
    if not avg or not rate or avg == "0/0" or rate == "0/0":
        return False
    try:
        from fractions import Fraction

        if abs(float(Fraction(avg)) - float(Fraction(rate))) > 1e-4:
            return False
    except (ValueError, ZeroDivisionError):
        return False
    vals: list[float] = []
    for p in data.get("packets", []):
        try:
            v = float(p.get("duration_time", "nan"))
        except (TypeError, ValueError):
            continue
        if np.isfinite(v) and v > 0:
            vals.append(v)
    if len(vals) >= 3:
        med = float(np.median(vals))
        if max(abs(v - med) for v in vals) > max(1e-4, med * 1e-3):
            return False
    return True


def _codec_name(stage: Path) -> str:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=nk=1:nw=1",
            str(stage),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip().lower()


def _frame_count(stage: Path) -> int:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_packets",
            "-show_entries",
            "stream=nb_read_packets",
            "-of",
            "csv=p=0",
            str(stage),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return int(result.stdout.strip().split(",")[0])
    except (ValueError, IndexError):
        return 0


def _read_window(stage: Path, info: VideoInfo, lo: int, hi: int) -> dict[int, np.ndarray]:
    """Decode exactly `[lo, hi]` by frame number using FFmpeg's frame select."""
    if lo < 0 or hi < lo:
        return {}
    expected = hi - lo + 1
    seek = lo / float(info.fps)
    codec = _codec_name(stage)
    if codec in {"ffv1", "rawvideo", "png"}:
        command = ["ffmpeg", "-v", "error", "-ss", f"{seek:.9f}", "-i", str(stage)]
    else:
        command = ["ffmpeg", "-v", "error", "-i", str(stage), "-ss", f"{seek:.9f}"]
    cmd = [
        *command,
        "-frames:v",
        str(expected),
        *enc.build_decode_vf(info),
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RepairError(f"exact frame decode failed rc={proc.returncode} window={lo}:{hi}")
    fb = info.width * info.height * 3
    if len(proc.stdout) != expected * fb:
        raise RepairError(
            f"exact frame decode count mismatch window={lo}:{hi} expected={expected} bytes={len(proc.stdout)}"
        )
    return {
        lo + i: np.frombuffer(proc.stdout[i * fb : (i + 1) * fb], dtype=np.uint8)
        .reshape(info.height, info.width, 3)
        .copy()
        for i in range(expected)
    }


def _mask_fingerprint(masks: dict[int, np.ndarray], frames: list[int]) -> str:
    h = hashlib.blake2b(digest_size=16)
    for t in frames:
        m = np.ascontiguousarray(masks[t])
        h.update(str(t).encode())
        h.update(str(m.shape).encode())
        h.update(m.tobytes())
    return h.hexdigest()


def _cache_key(
    source: str,
    masks: dict[int, np.ndarray],
    core: list[int],
    cuts: set[int],
    lo: int,
    hi: int,
    ctx: int,
    params: dict[str, Any],
) -> str:
    payload = {
        "v": REPAIR_VERSION,
        "source": source,
        "core": core,
        "cuts": sorted(cuts),
        "lo": lo,
        "hi": hi,
        "ctx": ctx,
        "mask": _mask_fingerprint(masks, [t for t in range(lo, hi + 1) if t in masks]),
        "params": params,
    }
    return hashlib.blake2b(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(), digest_size=20
    ).hexdigest()


def _load_cache(path: Path, key: str) -> dict[int, list[Patch]] | None:
    try:
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["version"].item()) != REPAIR_VERSION or str(archive["key"].item()) != key:
                return None
            meta = json.loads(str(archive["meta"].item()))
            out: dict[int, list[Patch]] = {}
            for item in meta:
                t = int(item["t"])
                out[t] = []
                for j, shape in enumerate(item["shapes"]):
                    x, y = int(item["xy"][j][0]), int(item["xy"][j][1])
                    out[t].append((x, y, np.asarray(archive[f"p_{t}_{j}"], dtype=np.uint8).reshape(shape)))
            return out
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _save_cache(path: Path, key: str, patches: dict[int, list[Patch]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = []
    arrays: dict[str, np.ndarray] = {}
    for t, plist in sorted(patches.items()):
        item = {"t": int(t), "xy": [], "shapes": []}
        for j, (x, y, crop) in enumerate(plist):
            arr = np.ascontiguousarray(crop, dtype=np.uint8)
            item["xy"].append([int(x), int(y)])
            item["shapes"].append(list(arr.shape))
            arrays[f"p_{int(t)}_{j}"] = arr
        meta.append(item)
    tmp = path.with_suffix(path.suffix + ".partial")
    np.savez_compressed(
        tmp,
        version=np.array(REPAIR_VERSION),
        key=np.array(key),
        meta=np.array(json.dumps(meta, separators=(",", ":"))),
        **arrays,
    )
    generated = Path(str(tmp) + ".npz") if not str(tmp).endswith(".npz") else tmp
    generated.replace(path)


def validate_patches(
    frames: dict[int, np.ndarray],
    patches: dict[int, list[Patch]],
    masks: dict[int, np.ndarray],
) -> dict[str, Any]:
    """Local, zero-token validation for a returned patch set.

    It verifies that every requested frame has a patch, that pixels outside the
    requested mask remain byte-identical, and reports the number of changed mask
    pixels. It does not judge whether a generated texture is visually correct.
    """
    failed: list[int] = []
    changed = 0
    outside_changed = 0
    checked = 0
    for t, mask in masks.items():
        if not np.any(mask):
            continue
        plist = patches.get(t)
        if not plist or t not in frames:
            failed.append(t)
            continue
        before = frames[t]
        after = before.copy()
        for x, y, crop in plist:
            after[y : y + crop.shape[0], x : x + crop.shape[1]] = crop
        changed_mask = np.any(after != before, axis=2)
        # fill_masked applies a small feather around the binary mask. The
        # feather is part of the intended patch, so permit its three-pixel
        # support while still catching unrelated frame changes.
        inside = cv2.dilate((mask > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        changed += int(np.count_nonzero(changed_mask & inside))
        outside_changed += int(np.count_nonzero(changed_mask & ~inside))
        checked += 1
    return {
        "passed": not failed and outside_changed == 0,
        "checked_frames": checked,
        "changed_mask_pixels": changed,
        "outside_changed_pixels": outside_changed,
        "failed_frames": failed,
    }


def _groups(mask_frames: list[int], cuts: set[int], max_gap: int = 1) -> list[list[int]]:
    out: list[list[int]] = []
    for t in sorted(set(mask_frames)):
        if not out or t - out[-1][-1] > max_gap or t in cuts:
            out.append([t])
        else:
            out[-1].append(t)
    return out


def repair_windows(
    pp,
    stage: Path,
    info: VideoInfo,
    masks: dict[int, np.ndarray],
    cuts: set[int],
    cache_dir: Path,
    *,
    context: int = 6,
    chunk: int = 24,
    max_side: int = 640,
    pad: int = 20,
    feather: float = 1.2,
) -> dict[int, list[Patch]]:
    """Repair only masked frame windows and return global-frame crop patches.

    The stage must have stable frame indexing. A VFR source, malformed mask, or
    failed exact decode raises :class:`RepairError` so callers can safely fall
    back to their full-stage path instead of silently emitting a partial result.
    """
    stage = Path(stage)
    if not stage.is_file():
        raise RepairError(f"stage not found: {stage}")
    if not _probe_cfr(stage):
        raise RepairError(f"incremental repair requires CFR stage: {stage}")
    if not masks:
        return {}
    if chunk < 1 or context < 0:
        raise RepairError("invalid chunk or context")
    valid: dict[int, np.ndarray] = {}
    for t, mask in masks.items():
        if (
            not isinstance(t, int)
            or not isinstance(mask, np.ndarray)
            or mask.ndim != 2
            or mask.shape != (info.height, info.width)
        ):
            raise RepairError(f"invalid mask at frame {t}")
        if np.any(mask):
            valid[t] = (mask > 0).astype(np.uint8) * 255
    if not valid:
        return {}

    cache_dir = Path(cache_dir)
    source = _source_fingerprint(stage)
    n_frames = _frame_count(stage)
    if n_frames <= 0:
        raise RepairError(f"cannot determine frame count: {stage}")
    params = {"context": context, "chunk": chunk, "max_side": max_side, "pad": pad, "feather": feather}
    result: dict[int, list[Patch]] = {}
    for group in _groups(list(valid), cuts):
        for start in range(0, len(group), chunk):
            core = group[start : start + chunk]
            lo = max(0, core[0] - context)
            hi = min(n_frames - 1, core[-1] + context)
            # Never load context across a known edit boundary.
            lo = max([lo] + [c for c in cuts if lo < c <= core[0]])
            hi = min([hi] + [c - 1 for c in cuts if core[-1] < c <= hi])
            local_cuts = {c for c in cuts if lo <= c <= hi}
            key = _cache_key(source, valid, core, local_cuts, lo, hi, context, params)
            cached = _load_cache(cache_dir / f"{key}.npz", key)
            if cached is not None and set(cached) == set(core) and all(cached.values()):
                result.update(cached)
                continue
            frames = _read_window(stage, info, lo, hi)
            local_masks = {t: valid[t] for t in range(lo, hi + 1) if t in valid}
            if not local_masks:
                continue
            patches = fill_masked(
                pp,
                frames,
                local_masks,
                local_cuts,
                chunk=len(core),
                ctx=context,
                max_side=max_side,
                pad=pad,
                feather=feather,
                only_frames=set(core),
            )
            # A successful repair must have produced a patch for every requested
            # frame. Empty or partial output is a safe failure for the caller.
            missing = [t for t in core if t not in patches]
            if missing:
                raise RepairError(f"repair produced no patch for frames {missing[:8]}")
            _save_cache(cache_dir / f"{key}.npz", key, patches)
            result.update(patches)
    return result
