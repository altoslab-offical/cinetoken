"""Fast detection, mask calibration, and outside-in ProPainter removal of animated center bumpers."""

from __future__ import annotations

import gc
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from vidclean.encode import build_audio_copy_args, build_video_encode_args
from vidclean.engines.roi_inpaint import harmonize_inpaint_patch
from vidclean.engines.tracked_dual import _BatchedLamaMPS, _MovingProPainterRunner, _round64_clamped
from vidclean.probe import VideoInfo


def _remove_small_cc(mask_u8: np.ndarray, min_area: int) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    out = np.zeros_like(mask_u8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[labels == i] = 255
    return out


def _fill_holes(mask_u8: np.ndarray) -> np.ndarray:
    if not np.any(mask_u8):
        return mask_u8
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask_u8)
    cv2.drawContours(out, cnts, -1, 255, thickness=cv2.FILLED)
    return out


def _yg_mask(bgr: np.ndarray, s_y: int = 160, v_y: int = 175, s_g: int = 125, v_g: int = 105) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    ym = (h >= 14) & (h <= 38) & (s >= s_y) & (v >= v_y)
    gm = (h >= 36) & (h <= 86) & (s >= s_g) & (v >= v_g)
    return (ym | gm).astype(np.uint8) * 255


def _clear_mps() -> None:
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def plan_outside_in_chunks(masked_indices: list[int], total_len: int, max_chunk: int = 18) -> list[tuple[int, int]]:
    """Plan contiguous [i0, i1) sub-clip ranges covering masked_indices outside-in, each <= max_chunk."""
    if not masked_indices or total_len < 2:
        return []
    pending = sorted(set(i for i in masked_indices if 0 <= i < total_len))
    chunks: list[tuple[int, int]] = []
    ctx = min(4, max(2, max_chunk // 4))
    keep = max(4, max_chunk - ctx)
    while pending:
        lo, hi = pending[0], pending[-1]
        if hi - lo + 1 <= max_chunk - ctx * 2:
            i0 = max(0, lo - ctx)
            i1 = min(total_len, hi + ctx + 1)
            if i1 - i0 > max_chunk:
                i1 = i0 + max_chunk
            chunks.append((i0, i1))
            pending = [p for p in pending if not (i0 <= p < i1)]
            break
        # Left chunk anchored on clean pre-context
        l0 = max(0, lo - ctx)
        l1 = min(total_len, l0 + min(max_chunk, keep + ctx))
        chunks.append((l0, l1))
        pending = [p for p in pending if not (l0 <= p < l1)]
        if not pending:
            break
        # Right chunk anchored on clean post-context
        hi = pending[-1]
        r1 = min(total_len, hi + ctx + 1)
        r0 = max(0, r1 - min(max_chunk, keep + ctx))
        chunks.append((r0, r1))
        pending = [p for p in pending if not (r0 <= p < r1)]
    return chunks


def _has_bumper_cluster(bgr: np.ndarray, min_yellow_frac: float = 0.008) -> bool:
    """Return True if center band contains a large saturated yellow block with adjacent green leaf."""
    h, w = bgr.shape[:2]
    roi = bgr[int(h * 0.12) : int(h * 0.80), int(w * 0.22) : int(w * 0.78)]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    ym = ((hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] >= 180) & (hsv[:, :, 2] >= 195)).astype(np.uint8)
    gm = ((hsv[:, :, 0] >= 36) & (hsv[:, :, 0] <= 84) & (hsv[:, :, 1] >= 140) & (hsv[:, :, 2] >= 120)).astype(np.uint8)
    area = float(roi.shape[0] * roi.shape[1])
    if float(ym.sum()) < max(400.0, area * min_yellow_frac) or int(gm.sum()) < 40:
        return False
    gd = cv2.dilate(gm, np.ones((21, 21), np.uint8))
    return int((ym & gd).sum()) >= 30


def detect_center_bumpers(
    video_path: Path,
    fps: float,
    total_frames: int,
    sample_step: int = 15,
) -> list[tuple[int, int]]:
    """Probe video fast for yellow+green animated center bumpers; returns merged (start_f, end_f) windows."""
    if total_frames <= 0 or not video_path.exists():
        return []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    hits: list[int] = []
    step = max(1, sample_step)
    scale_cap = 960
    idx = 0
    while True:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, fr = cap.retrieve()
            if ok and fr is not None:
                h, w = fr.shape[:2]
                if max(h, w) > scale_cap:
                    sc = scale_cap / float(max(h, w))
                    fr = cv2.resize(fr, (int(w * sc), int(h * sc)), interpolation=cv2.INTER_AREA)
                if _has_bumper_cluster(fr):
                    hits.append(idx)
        idx += 1
    cap.release()
    if not hits:
        return []
    # A full-video yellow+green scene (e.g. testbars/wallpaper) is not an injected bumper
    total_sampled = max(1, (total_frames + step - 1) // step)
    if total_sampled >= 8 and (len(hits) / float(total_sampled)) > 0.70:
        return []

    gap = max(step * 2 + 5, int(round((fps or 30.0) * 1.2)))
    windows: list[tuple[int, int]] = []
    s = e = hits[0]
    for f in hits[1:]:
        if f - e <= gap:
            e = f
        else:
            windows.append((max(0, s - step), min(total_frames - 1, e + step)))
            s = e = f
    windows.append((max(0, s - step), min(total_frames - 1, e + step)))

    # Keep genuine transient bumper occurrences (not full-video colorbars/wallpapers)
    max_single_dur = max(int(round((fps or 30.0) * 8.0)), int(total_frames * 0.55)) if total_frames < 300 else int(round((fps or 30.0) * 10.0))
    valid: list[tuple[int, int]] = []
    for a, b in windows:
        dur_w = b - a
        if max(20, step) <= dur_w <= max_single_dur:
            valid.append((a, b))
    # Reject permanent background hits covering >85% of short clips
    if total_frames > 0 and sum(b - a + 1 for a, b in valid) > total_frames * 0.85:
        return []
    if len(valid) >= 2:
        # Check consistent periodic spacing and keep all matching slots (catches partial misses)
        starts = [a for a, _ in valid]
        diffs = [starts[i + 1] - starts[i] for i in range(len(starts) - 1)]
        med_p = int(round(float(np.median(diffs))))
        if med_p >= int(round((fps or 30.0) * 10.0)):
            consistent = sum(1 for d in diffs if abs(d - med_p) <= max(6, step))
            if consistent >= 1 and consistent >= len(diffs) // 2:
                dur = int(round(float(np.median([b - a for a, b in valid]))))
                phase = int(round(float(np.median([a % med_p for a in starts]))))
                expanded: list[tuple[int, int]] = []
                pos = phase
                while pos < total_frames:
                    end = min(total_frames - 1, pos + dur)
                    if end > pos:
                        expanded.append((max(0, pos), end))
                    pos += med_p
                return expanded
    return valid


def _detect_bbox_for_window(frames: dict[int, np.ndarray], f0: int, f1: int, h: int, w: int) -> tuple[int, int, int, int]:
    """Compute 8-aligned ROI bbox around the union of detected bumper pixels inside a window."""
    y_min, y_max, x_min, x_max = h, 0, w, 0
    sx1, sy1, sx2, sy2 = int(w * 0.16), int(h * 0.10), int(w * 0.84), int(h * 0.82)
    found = False
    for f in range(f0, f1 + 1, 2):
        fr = frames.get(f)
        if fr is None:
            continue
        m = _yg_mask(fr[sy1:sy2, sx1:sx2], s_y=170, v_y=185, s_g=130, v_g=110)
        m = _remove_small_cc(m, 120)
        ys, xs = np.where(m > 0)
        if len(ys) > 80:
            found = True
            y_min = min(y_min, sy1 + int(ys.min()))
            y_max = max(y_max, sy1 + int(ys.max()))
            x_min = min(x_min, sx1 + int(xs.min()))
            x_max = max(x_max, sx1 + int(xs.max()))
    if not found:
        return int(w * 0.20), int(h * 0.22), int(w * 0.82), int(h * 0.74)
    pad_x, pad_y = int(w * 0.06), int(h * 0.08)
    bx1 = max(0, ((x_min - pad_x) // 8) * 8)
    by1 = max(0, ((y_min - pad_y) // 8) * 8)
    bx2 = min((w // 8) * 8, ((x_max + pad_x + 7) // 8) * 8)
    by2 = min((h // 8) * 8, ((y_max + pad_y + 7) // 8) * 8)
    return bx1, by1, max(bx1 + 64, bx2), max(by1 + 64, by2)


def calibrate_bumper_masks_multi(
    raw_by_occ: list[dict[int, np.ndarray]],
    rel_len: int,
    roi: tuple[int, int, int, int],
) -> list[np.ndarray]:
    """Build per-offset uint8 (BH, BW) masks using cross-occurrence RGB std consensus."""
    bx1, by1, bx2, by2 = roi
    bw, bh = bx2 - bx1, by2 - by1
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k35 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))

    # Reference static mask from occurrence midpoints
    mid = rel_len // 2
    mid_arrs = [d[mid][by1:by2, bx1:bx2].astype(np.float32) for d in raw_by_occ if mid in d]
    if len(mid_arrs) >= 3:
        st_mid = np.stack(mid_arrs, axis=0).std(axis=0).mean(axis=2)
        ref_dil = cv2.dilate(_remove_small_cc((st_mid < 22.0).astype(np.uint8) * 255, 25), k35)
    else:
        ref_dil = np.full((bh, bw), 255, dtype=np.uint8)

    masks: list[np.ndarray] = []
    for dt in range(rel_len):
        arrs = [d[dt][by1:by2, bx1:bx2].astype(np.float32) for d in raw_by_occ if dt in d]
        if len(arrs) < 3:
            masks.append(np.zeros((bh, bw), dtype=np.uint8))
            continue
        st = np.stack(arrs, axis=0).std(axis=0).mean(axis=2)
        m = cv2.bitwise_and((st < 22.0).astype(np.uint8) * 255, ref_dil)
        m = _remove_small_cc(m, 30)
        if np.any(m):
            m = cv2.dilate(_fill_holes(m) if int((m > 0).sum()) < 8000 else m, k15)
        masks.append(m)
    return masks


def calibrate_bumper_masks_single(
    frames: list[np.ndarray],
    roi: tuple[int, int, int, int],
) -> list[np.ndarray]:
    """Fallback mask calibration for 1-2 occurrences using tight HSV yellow+green+adjacent-white silhouette."""
    bx1, by1, bx2, by2 = roi
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    masks: list[np.ndarray] = []
    for fr in frames:
        crop = fr[by1:by2, bx1:bx2]
        yg = _remove_small_cc(_yg_mask(crop, s_y=165, v_y=175, s_g=125, v_g=105), 35)
        if not np.any(yg):
            masks.append(np.zeros(crop.shape[:2], dtype=np.uint8))
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        white = ((hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 210)).astype(np.uint8) * 255
        near = cv2.dilate(yg, k25)
        m = np.maximum(yg, _remove_small_cc(cv2.bitwise_and(white, near), 20))
        masks.append(cv2.dilate(m, k15))
    return masks


def _split_same_shot(frames: list[np.ndarray], thresh: float = 20.0) -> list[tuple[int, int]]:
    if len(frames) <= 1:
        return [(0, len(frames))]
    w = frames[0].shape[1]
    side_w = max(32, int(w * 0.16))
    top_y = int(frames[0].shape[0] * 0.15)
    cuts = [0]
    for i in range(1, len(frames)):
        a = np.hstack([frames[i - 1][top_y:, :side_w], frames[i - 1][top_y:, -side_w:]])
        b = np.hstack([frames[i][top_y:, :side_w], frames[i][top_y:, -side_w:]])
        if float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32)))) > thresh:
            cuts.append(i)
    cuts.append(len(frames))
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def _inpaint_window_outside_in(
    pp: _MovingProPainterRunner,
    frames: list[np.ndarray],
    masks_full: list[np.ndarray],
    roi: tuple[int, int, int, int],
    max_chunk: int = 18,
) -> None:
    bx1, by1, bx2, by2 = roi
    bw, bh = bx2 - bx1, by2 - by1
    dw = max(128, min(624, ((bw // 2 + 7) // 8) * 8))
    dh = max(128, min(272, ((bh // 2 + 7) // 8) * 8))
    k11 = (11, 11)
    ms_work = [m.copy() for m in masks_full]

    for sa, sb in _split_same_shot(frames):
        sub_masked = [i - sa for i in range(sa, sb) if np.any(ms_work[i])]
        if not sub_masked or (sb - sa) < 2:
            continue
        for c0, c1 in plan_outside_in_chunks(sub_masked, sb - sa, max_chunk=max_chunk):
            i0, i1 = sa + c0, sa + c1
            crops_sm = [cv2.resize(frames[p][by1:by2, bx1:bx2], (dw, dh), interpolation=cv2.INTER_AREA) for p in range(i0, i1)]
            ms_sm = [(cv2.resize(ms_work[p], (dw, dh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255 for p in range(i0, i1)]
            res_sm = pp.inpaint_clip(crops_sm, ms_sm, raft_iters=6, neighbor_len=5, neighbor_stride=4, ref_stride=10)
            for ii, p in enumerate(range(i0, i1)):
                m_u8 = ms_work[p]
                if not np.any(m_u8):
                    continue
                orig_c = frames[p][by1:by2, bx1:bx2]
                rep_full = cv2.resize(res_sm[ii], (bw, bh), interpolation=cv2.INTER_CUBIC)
                rep_h = harmonize_inpaint_patch(orig_c.astype(np.float32), rep_full.astype(np.float32), m_u8)
                fth = cv2.GaussianBlur((m_u8 > 0).astype(np.float32), k11, 2.5)
                fth = np.clip(np.maximum(fth, (m_u8 > 0).astype(np.float32) * 0.90), 0.0, 1.0)
                frames[p][by1:by2, bx1:bx2] = np.clip(rep_h * fth[:, :, None] + orig_c.astype(np.float32) * (1.0 - fth[:, :, None]), 0, 255).astype(np.uint8)
                ms_work[p] = np.zeros((bh, bw), dtype=np.uint8)
            _clear_mps()


def _stream_replace(clean_path: Path, info: VideoInfo, patched: dict[int, np.ndarray], tmp_path: Path) -> None:
    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(clean_path), "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
        stdout=subprocess.PIPE,
    )
    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{info.width}x{info.height}", "-r", info.r_frame_rate,
            "-i", "pipe:0", "-i", str(clean_path), "-map", "0:v:0", "-map", "1:a?",
            *build_video_encode_args(info, hw=False), *build_audio_copy_args(info),
            "-movflags", "+faststart", str(tmp_path),
        ],
        stdin=subprocess.PIPE,
    )
    frame_bytes = info.width * info.height * 3
    idx = 0
    try:
        while True:
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            enc.stdin.write(patched[idx].tobytes() if idx in patched else buf)
            idx += 1
    finally:
        if enc.stdin:
            enc.stdin.close()
        dec.wait()
        enc.wait()
    if dec.returncode != 0 or enc.returncode != 0:
        raise RuntimeError(f"ffmpeg bumper rewrite failed: dec={dec.returncode}, enc={enc.returncode}")


def remove_center_bumpers(
    src_raw: Path,
    clean_path: Path,
    info: VideoInfo,
    work_dir: Path,
    *,
    start_time: float = 0.0,
    duration_limit: float | None = None,
) -> bool:
    """Detect and cleanly remove animated center bumpers from `clean_path` atomically."""
    if start_time > 0.0 or duration_limit is not None:
        return False
    cap_p = cv2.VideoCapture(str(src_raw))
    total = int(cap_p.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap_p.release()
    windows = detect_center_bumpers(src_raw, info.fps, total)
    if not windows:
        return False
    t0 = time.time()
    print(f"[vidclean:bumper] Detected {len(windows)} center bumper window(s): {windows[:6]}")

    cap_c = cv2.VideoCapture(str(clean_path))
    padded_wins = [(max(0, a - 12), min(total - 1, b + 12)) for a, b in windows]
    raw_by_occ: list[dict[int, np.ndarray]] = []
    cap_r = cv2.VideoCapture(str(src_raw))
    rel_len = max(b - a + 1 for a, b in padded_wins)
    for a, b in padded_wins:
        cap_r.set(cv2.CAP_PROP_POS_FRAMES, a)
        occ: dict[int, np.ndarray] = {}
        for f in range(a, b + 1):
            ok, fr = cap_r.read()
            if ok and fr is not None:
                occ[f - a] = fr
        raw_by_occ.append(occ)
    cap_r.release()

    roi = _detect_bbox_for_window(raw_by_occ[0], 0, rel_len - 1, info.height, info.width)
    use_multi = len(raw_by_occ) >= 3
    multi_masks = calibrate_bumper_masks_multi(raw_by_occ, rel_len, roi) if use_multi else None
    del raw_by_occ

    pp = _MovingProPainterRunner()
    patched: dict[int, np.ndarray] = {}
    fallback_single: list[tuple[int, np.ndarray]] = []
    for a, b in padded_wins:
        cap_c.set(cv2.CAP_PROP_POS_FRAMES, a)
        fids = list(range(a, b + 1))
        frames: list[np.ndarray] = []
        for _ in fids:
            ok, fr = cap_c.read()
            if not ok or fr is None:
                break
            frames.append(fr)
        if not frames:
            continue
        masks = [multi_masks[i] for i in range(len(frames))] if multi_masks is not None else calibrate_bumper_masks_single(frames, roi)
        if len(frames) == 1 and np.any(masks[0]):
            fallback_single.append((fids[0], masks[0]))
        else:
            _inpaint_window_outside_in(pp, frames, masks, roi)
        for fid, fr, m in zip(fids, frames, masks):
            if np.any(m):
                patched[fid] = fr
    cap_c.release()
    del pp
    _clear_mps()

    if fallback_single:
        lama = _BatchedLamaMPS(target_hw=(_round64_clamped((roi[3] - roi[1]) * 0.6, 512), _round64_clamped((roi[2] - roi[0]) * 0.6, 640)))
        for fid, m in fallback_single:
            fr = patched.get(fid)
            if fr is None:
                continue
            bx1, by1, bx2, by2 = roi
            orig_c = fr[by1:by2, bx1:bx2]
            rep_c = lama.inpaint_batch([orig_c], (m > 0).astype(np.float32), max_subbatch=1)[0]
            rep_h = harmonize_inpaint_patch(orig_c.astype(np.float32), rep_c.astype(np.float32), m)
            fth = cv2.GaussianBlur((m > 0).astype(np.float32), (11, 11), 2.5)
            fr[by1:by2, bx1:bx2] = np.clip(rep_h * fth[:, :, None] + orig_c.astype(np.float32) * (1.0 - fth[:, :, None]), 0, 255).astype(np.uint8)
        del lama
        _clear_mps()

    if not patched:
        return False
    tmp = work_dir / f"{clean_path.stem}.bumper_tmp.mp4"
    _stream_replace(clean_path, info, patched, tmp)
    tmp.replace(clean_path)
    print(f"[vidclean:bumper] Removed {len(patched)} bumper frames across {len(padded_wins)} window(s) in {time.time() - t0:.1f}s")
    return True
