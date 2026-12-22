"""Fast detection, mask calibration, and outside-in ProPainter removal of animated center bumpers."""

from __future__ import annotations

import gc
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from vidclean.encode import build_audio_copy_args, build_decode_vf, build_encode_vf, build_video_encode_args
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


def _has_bumper_cluster(bgr: np.ndarray, min_yellow_frac: float = 0.012) -> bool:
    """Return True if center band contains a large saturated animated yellow+green bumper overlay."""
    h, w = bgr.shape[:2]
    roi = bgr[int(h * 0.12) : int(h * 0.80), int(w * 0.22) : int(w * 0.78)]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    ym = ((hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] >= 195) & (hsv[:, :, 2] >= 210)).astype(np.uint8)
    gm = ((hsv[:, :, 0] >= 36) & (hsv[:, :, 0] <= 84) & (hsv[:, :, 1] >= 145) & (hsv[:, :, 2] >= 125)).astype(np.uint8)
    area = float(roi.shape[0] * roi.shape[1])
    if float(ym.sum()) < max(450.0, area * min_yellow_frac) or int(gm.sum()) < 45:
        return False
    gd = cv2.dilate(gm, np.ones((21, 21), np.uint8))
    return int((ym & gd).sum()) >= 35


def _ffmpeg_sample_2fps(video_path: Path, target_w: int = 640) -> list[tuple[int, np.ndarray]] | None:
    """Fast FFmpeg 2fps scaled rawvideo pipe (~4s vs ~55s OpenCV full-res decode)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    tw = min(w0, target_w)
    th = max(2, (int(round(h0 * tw / float(max(1, w0)))) // 2) * 2)
    proc = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-i", str(video_path),
            "-vf", f"fps=2,scale={tw}:{th}", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None
    fb = tw * th * 3
    out: list[tuple[int, np.ndarray]] = []
    k = 0
    while True:
        buf = proc.stdout.read(fb)
        if len(buf) < fb:
            break
        out.append((int(round(k * fps / 2.0)), np.frombuffer(buf, dtype=np.uint8).reshape(th, tw, 3).copy()))
        k += 1
    proc.wait()
    return out if proc.returncode == 0 and out else None


def detect_center_bumpers(
    video_path: Path,
    fps: float,
    total_frames: int,
    sample_step: int = 15,
) -> list[tuple[int, int]]:
    """Probe video fast for yellow+green animated center bumpers; returns merged (start_f, end_f) windows."""
    if total_frames <= 0 or not video_path.exists():
        return []
    eff_fps = fps or 30.0
    hits: list[int] = []
    total_sampled = 0
    # Use fast FFmpeg 2fps pipe on longer videos (or default step=15); fall back to OpenCV for tiny tests
    if sample_step >= 12 and total_frames >= 180:
        samples = _ffmpeg_sample_2fps(video_path, target_w=640)
        if samples is not None:
            total_sampled = len(samples)
            for fidx, fr in samples:
                if fidx < total_frames and _has_bumper_cluster(fr):
                    hits.append(fidx)
    if total_sampled == 0:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return []
        step = max(1, sample_step)
        scale_cap = 640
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
        total_sampled = max(1, (total_frames + step - 1) // step)

    if not hits:
        return []
    if total_sampled >= 8 and (len(hits) / float(total_sampled)) > 0.70:
        return []

    gap = max(sample_step * 2 + 5, int(round(eff_fps * 1.2)))
    windows: list[tuple[int, int]] = []
    s = e = hits[0]
    for f in hits[1:]:
        if f - e <= gap:
            e = f
        else:
            windows.append((max(0, s - sample_step), min(total_frames - 1, e + sample_step)))
            s = e = f
    windows.append((max(0, s - sample_step), min(total_frames - 1, e + sample_step)))

    max_single_dur = max(int(round(eff_fps * 8.0)), int(total_frames * 0.55)) if total_frames < 300 else int(round(eff_fps * 10.0))
    valid = [(a, b) for a, b in windows if max(20, sample_step) <= (b - a) <= max_single_dur]
    if total_frames > 0 and sum(b - a + 1 for a, b in valid) > total_frames * 0.85:
        return []
    if len(valid) >= 3:
        # Find dominant periodic spacing P >= 15s (filters out stray wall-sign windows!)
        starts = [a for a, _ in valid]
        min_p = int(round(eff_fps * 15.0))
        tol = max(12, sample_step + 6)
        best_cluster: list[tuple[int, int]] = []
        cand_ps: set[int] = set()
        for i in range(len(starts)):
            for j in range(i + 1, min(len(starts), i + 5)):
                d = starts[j] - starts[i]
                if d >= min_p:
                    cand_ps.add(d)
        for p in sorted(cand_ps):
            # Greedy chain of windows spaced at integer multiples of p (±tol)
            for seed_idx, seed_s in enumerate(starts[:4]):
                matched = [w for w in valid if min((w[0] - seed_s) % p, p - ((w[0] - seed_s) % p)) <= tol]
                if len(matched) > len(best_cluster):
                    best_cluster = matched
    # Periodic cluster is used only to prioritize/calibrate, never to discard valid short/offset bumpers.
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
        m = _yg_mask(fr[sy1:sy2, sx1:sx2], s_y=110, v_y=155, s_g=110, v_g=95)
        m = _remove_small_cc(m, 60)
        ys, xs = np.where(m > 0)
        if len(ys) > 40:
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

    # Precompute clean per-occurrence baseline (dt=0..2 median) to catch low-sat fade-in bouncing dots
    baselines: list[np.ndarray | None] = []
    for d in raw_by_occ:
        base_arrs = [d[k][by1:by2, bx1:bx2].astype(np.float32) for k in range(min(3, rel_len)) if k in d]
        baselines.append(np.median(np.stack(base_arrs, axis=0), axis=0) if base_arrs else None)

    masks: list[np.ndarray] = []
    for dt in range(rel_len):
        arrs = [d[dt][by1:by2, bx1:bx2].astype(np.float32) for d in raw_by_occ if dt in d]
        if len(arrs) < 3:
            masks.append(np.zeros((bh, bw), dtype=np.uint8))
            continue
        stacked = np.stack(arrs, axis=0)
        st = stacked.std(axis=0).mean(axis=2)
        m_static = cv2.bitwise_and((st < 22.0).astype(np.uint8) * 255, ref_dil)
        m_static = _remove_small_cc(m_static, 30)

        # Cross-occurrence warm/yellow fade-in bouncing dot outside midpoint static footprint
        dot_votes = np.zeros((bh, bw), dtype=np.int32)
        dot_n = 0
        for occ_i, d in enumerate(raw_by_occ):
            if dt not in d or baselines[occ_i] is None:
                continue
            crop_f = d[dt][by1:by2, bx1:bx2].astype(np.float32)
            diff_b = np.mean(np.abs(crop_f - baselines[occ_i]), axis=2)  # type: ignore[operator]
            crop_u8 = np.clip(crop_f, 0, 255).astype(np.uint8)
            hsv = cv2.cvtColor(crop_u8, cv2.COLOR_BGR2HSV)
            warm_rgb = (crop_f[:, :, 0] < crop_f[:, :, 2] - 15.0) & (crop_f[:, :, 1] > crop_f[:, :, 0] + 10.0)
            warm_hsv = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 42) & (hsv[:, :, 1] >= 65) & (hsv[:, :, 2] >= 135)
            white_swirl = (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 185)
            cand = (diff_b > 16.0) & (warm_rgb | warm_hsv | white_swirl)
            dot_votes += cand.astype(np.int32)
            dot_n += 1
        m_dot = np.zeros((bh, bw), dtype=np.uint8)
        if dot_n >= 3:
            need = max(2, int(np.ceil(0.55 * dot_n)))
            m_dot = ((dot_votes >= need) & (st < 72.0)).astype(np.uint8) * 255
            m_dot = _remove_small_cc(m_dot, 12)

        m = m_static if int((m_static > 0).sum()) >= 500 else cv2.bitwise_or(m_static, m_dot)
        masks.append(m)

    # Exit-envelope lock: OR the first 3 and last 3 active frames with the dilated union of all active masks
    # so entry/exit leaf/edge bounces (e.g. f=117 lace bumper exit) can never escape the mask!
    k17 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    k21 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    out_masks: list[np.ndarray] = []
    for dt in range(len(masks)):
        m = masks[dt]
        area_m = int((m > 0).sum())
        if 0 < area_m < 12000:
            if dt > 0 and int((masks[dt - 1] > 0).sum()) < 15000:
                m = cv2.bitwise_or(m, masks[dt - 1])
            if dt + 1 < len(masks) and int((masks[dt + 1] > 0).sum()) < 15000:
                m = cv2.bitwise_or(m, masks[dt + 1])
        if np.any(m):
            m = cv2.dilate(_fill_holes(m) if area_m < 25000 else m, k17)
        out_masks.append(m)

    active_dts = [dt for dt, m in enumerate(out_masks) if np.any(m)]
    if active_dts:
        union_all = np.zeros((bh, bw), dtype=np.uint8)
        for dt in active_dts:
            union_all = cv2.bitwise_or(union_all, out_masks[dt])
        # Never stamp a giant full-frame envelope across actor faces when bumper area is large
        if int((union_all > 0).sum()) <= 95000:
            max_env = cv2.dilate(union_all, k21)
            edge_dts = set(active_dts[:3]) | set(active_dts[-3:])
            for dt in edge_dts:
                out_masks[dt] = cv2.bitwise_or(out_masks[dt], max_env)
    return out_masks


def calibrate_bumper_masks_single(
    frames: list[np.ndarray],
    roi: tuple[int, int, int, int],
) -> list[np.ndarray]:
    """Fallback mask calibration for 1-2 occurrences using HSV yellow+green+adjacent bumper silhouette."""
    bx1, by1, bx2, by2 = roi
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k17 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    k29 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
    crops = [fr[by1:by2, bx1:bx2] for fr in frames]
    yg_raw: list[np.ndarray] = []
    clean_idxs: list[int] = []
    for i, crop in enumerate(crops):
        yg = _remove_small_cc(_yg_mask(crop, s_y=165, v_y=175, s_g=125, v_g=105), 35)
        bm = yg_bouncing_mango_mask(crop, dilate_px=3)
        comb = np.maximum(yg, bm)
        yg_raw.append(comb)
        if not np.any(comb):
            clean_idxs.append(i)

    seg_of = [0] * len(frames)
    for seg_i, (sa, sb) in enumerate(_split_same_shot(frames)):
        for i in range(sa, sb):
            seg_of[i] = seg_i

    masks: list[np.ndarray] = []
    for i, (crop, yg) in enumerate(zip(crops, yg_raw)):
        yc = int(cv2.countNonZero(yg))
        if yc == 0:
            masks.append(np.zeros(crop.shape[:2], dtype=np.uint8))
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        white = ((ss < 55) & (vv > 210)).astype(np.uint8) * 255
        if yc >= 200:
            # Tight horizontal band around the mango icon so moving actors' faces above are NEVER masked
            ys_y = np.where(yg > 0)[0]
            y_band = np.zeros_like(yg)
            if len(ys_y) > 0:
                y_band[max(0, int(ys_y.min()) - 18) : min(yg.shape[0], int(ys_y.max()) + 24), :] = 255
            bumper_cand = (
                (((ss < 55) & (vv > 205)) | ((hh >= 12) & (hh <= 42) & (ss >= 80) & (vv >= 105)))
                & (y_band > 0)
            ).astype(np.uint8) * 255
            near = cv2.dilate(yg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (145, 55)))
            # Also restrict horizontal span tightly around the mango (yellow text right beside mango)
            m = np.maximum(yg, _remove_small_cc(cv2.bitwise_and(bumper_cand, near), 18))
            area_m = int(cv2.countNonZero(m))
            if 0 < area_m < 25000:
                m = _fill_holes(m)
            masks.append(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))))
        else:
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


def _try_donor_fill_bumper_seg(
    frames: list[np.ndarray],
    ms_work: list[np.ndarray],
    sa: int,
    sb: int,
    roi: tuple[int, int, int, int],
) -> None:
    """Tier-1 same-shot DIS-flow clean donor fill (0.01s/frame, razor-sharp faces)."""
    clean_local = [k for k in range(sa, sb) if not np.any(ms_work[k])]
    if not clean_local:
        return
    bx1, by1, bx2, by2 = roi
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    bh, bw = by2 - by1, bx2 - bx1
    gx, gy = np.meshgrid(np.arange(bw, dtype=np.float32), np.arange(bh, dtype=np.float32))
    for i in range(sa, sb):
        if not np.any(ms_work[i]):
            continue
        ref_k = min(clean_local, key=lambda k: abs(k - i))
        ci = frames[i][by1:by2, bx1:bx2]
        cj = frames[ref_k][by1:by2, bx1:bx2]
        fl = dis.calc(cv2.cvtColor(ci, cv2.COLOR_BGR2GRAY), cv2.cvtColor(cj, cv2.COLOR_BGR2GRAY), None)
        wj = cv2.remap(cj, gx + fl[:, :, 0], gy + fl[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        m_u8 = ms_work[i]
        ring = cv2.dilate((m_u8 > 0).astype(np.uint8), np.ones((11, 11), np.uint8)) == 0
        if int(ring.sum()) < 64:
            continue
        if float(np.mean(np.abs(wj[ring] - ci.astype(np.float32)[ring]))) >= 5.5:
            continue
        mf = (m_u8 > 0).astype(np.float32)
        fth = np.clip(np.maximum(cv2.GaussianBlur(mf, (9, 9), 2.2), mf), 0.0, 1.0)[:, :, None]
        frames[i][by1:by2, bx1:bx2] = np.clip(wj * fth + ci.astype(np.float32) * (1.0 - fth), 0, 255).astype(np.uint8)
        ms_work[i][:] = 0


def _inpaint_window_outside_in(
    pp: _MovingProPainterRunner,
    frames: list[np.ndarray],
    masks_full: list[np.ndarray],
    roi: tuple[int, int, int, int],
    max_chunk: int = 18,
) -> None:
    bx1, by1, bx2, by2 = roi
    bw, bh = bx2 - bx1, by2 - by1
    sc = min(1.0, 320.0 / float(max(bw, bh, 1)))
    dw = max(128, int(round(bw * sc / 8.0)) * 8)
    dh = max(128, int(round(bh * sc / 8.0)) * 8)
    k11 = (11, 11)
    ms_work = [m.copy() for m in masks_full]
    dis = None
    grid_x = grid_y = None

    for sa, sb in _split_same_shot(frames):
        _try_donor_fill_bumper_seg(frames, ms_work, sa, sb, roi)
        sub_masked = [i - sa for i in range(sa, sb) if np.any(ms_work[i])]
        if not sub_masked or (sb - sa) < 2:
            continue
        if hasattr(pp, "inpaint_batch"):
            act_idxs = [sa + off for off in sub_masked]
            crops_b = [frames[p][by1:by2, bx1:bx2] for p in act_idxs]
            masks_b = [(ms_work[p] > 0).astype(np.float32) for p in act_idxs]
            reps_b = pp.inpaint_batch(crops_b, masks_b, target_hw=(192, 384), max_subbatch=6)
            prev_p = -99
            prev_rep: np.ndarray | None = None
            for p, orig_c, rep_u8 in zip(act_idxs, crops_b, reps_b):
                m_u8 = ms_work[p]
                rep_h = harmonize_inpaint_patch(orig_c.astype(np.float32), rep_u8.astype(np.float32), m_u8)
                if prev_rep is not None and p == prev_p + 1:
                    rep_h = 0.25 * prev_rep + 0.75 * rep_h
                fth = cv2.GaussianBlur((m_u8 > 0).astype(np.float32), (7, 7), 1.8)
                fth = np.clip(np.maximum(fth, (m_u8 > 0).astype(np.float32)), 0.0, 1.0)[:, :, None]
                frames[p][by1:by2, bx1:bx2] = np.clip(rep_h * fth + orig_c.astype(np.float32) * (1.0 - fth), 0, 255).astype(np.uint8)
                ms_work[p] = np.zeros((bh, bw), dtype=np.uint8)
                prev_p, prev_rep = p, rep_h
            _clear_mps()
            continue
        use_stride2 = False
        for c0, c1 in plan_outside_in_chunks(sub_masked, sb - sa, max_chunk=max_chunk):
            i0, i1 = sa + c0, sa + c1
            c_len = i1 - i0
            if use_stride2 and c_len >= 5:
                kf_set = set(range(0, c_len, 2))
                kf_set.add(c_len - 1)
                # Always include exact first & last active masked frames so exit frame (e.g. f=117)
                # is directly inpainted by ProPainter and never optical-flow blurred!
                active_c = [k for k in range(c_len) if np.any(ms_work[i0 + k])]
                if active_c:
                    kf_set.add(active_c[0])
                    kf_set.add(active_c[-1])
                kf = sorted(kf_set)
            else:
                kf = list(range(c_len))

            crops_sm = [cv2.resize(frames[i0 + k][by1:by2, bx1:bx2], (dw, dh), interpolation=cv2.INTER_AREA) for k in kf]
            ms_sm = [(cv2.resize(ms_work[i0 + k], (dw, dh), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255 for k in kf]
            res_sm = pp.inpaint_clip(crops_sm, ms_sm, raft_iters=2, neighbor_len=6, neighbor_stride=6, ref_stride=12)

            kf_out: dict[int, np.ndarray] = {}
            for k, r_s in zip(kf, res_sm):
                p = i0 + k
                orig_c = frames[p][by1:by2, bx1:bx2].astype(np.float32)
                rep_full = cv2.resize(r_s, (bw, bh), interpolation=cv2.INTER_CUBIC).astype(np.float32)
                kf_out[k] = harmonize_inpaint_patch(orig_c, rep_full, ms_work[p]) if np.any(ms_work[p]) else orig_c

            # Interpolate skipped odd frames via bidirectional DIS optical flow (~2x faster, buttery smooth)
            reps: dict[int, np.ndarray] = dict(kf_out)
            for seg_i in range(len(kf) - 1):
                k0, k1 = kf[seg_i], kf[seg_i + 1]
                if k1 - k0 <= 1:
                    continue
                if dis is None:
                    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
                    grid_x, grid_y = np.meshgrid(np.arange(bw, dtype=np.float32), np.arange(bh, dtype=np.float32))
                fw, fh = max(64, bw // 2), max(64, bh // 2)
                g0 = cv2.resize(cv2.cvtColor(np.clip(kf_out[k0], 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
                g1 = cv2.resize(cv2.cvtColor(np.clip(kf_out[k1], 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
                fl_f = cv2.resize(dis.calc(g0, g1, None), (bw, bh), interpolation=cv2.INTER_LINEAR)
                fl_b = cv2.resize(dis.calc(g1, g0, None), (bw, bh), interpolation=cv2.INTER_LINEAR)
                sx, sy = float(bw) / float(fw), float(bh) / float(fh)
                fl_f[:, :, 0] *= sx; fl_f[:, :, 1] *= sy
                fl_b[:, :, 0] *= sx; fl_b[:, :, 1] *= sy
                assert grid_x is not None and grid_y is not None
                for kk in range(k0 + 1, k1):
                    t = (kk - k0) / float(k1 - k0)
                    w0 = cv2.remap(kf_out[k0], grid_x - t * fl_f[:, :, 0], grid_y - t * fl_f[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    w1 = cv2.remap(kf_out[k1], grid_x - (1.0 - t) * fl_b[:, :, 0], grid_y - (1.0 - t) * fl_b[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    p = i0 + kk
                    reps[kk] = harmonize_inpaint_patch(frames[p][by1:by2, bx1:bx2].astype(np.float32), (1.0 - t) * w0 + t * w1, ms_work[p]) if np.any(ms_work[p]) else (1.0 - t) * w0 + t * w1

            for ii in range(c_len):
                p = i0 + ii
                m_u8 = ms_work[p]
                if not np.any(m_u8):
                    # Clean passthrough: never blend bumper residuals into clean frames (e.g. f=118)
                    continue
                orig_c = frames[p][by1:by2, bx1:bx2]
                rep_h = reps[ii]
                fth = cv2.GaussianBlur((m_u8 > 0).astype(np.float32), k11, 2.5)
                fth = np.clip(np.maximum(fth, (m_u8 > 0).astype(np.float32) * 0.90), 0.0, 1.0)
                frames[p][by1:by2, bx1:bx2] = np.clip(rep_h * fth[:, :, None] + orig_c.astype(np.float32) * (1.0 - fth[:, :, None]), 0, 255).astype(np.uint8)
                ms_work[p] = np.zeros((bh, bw), dtype=np.uint8)
            _clear_mps()


def yg_bouncing_mango_mask(
    crop_bgr: np.ndarray,
    *,
    dilate_px: int = 27,
    max_area_px: int = 65000,
    prox_px: int = 29,
) -> np.ndarray:
    """Detect ENTIRE bright mango yellow blob(s) touching a green leaf (never leaves bottom half of bouncing icon)."""
    ch, cw = crop_bgr.shape[:2]
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    yellow = ((hh >= 12) & (hh <= 40) & (ss >= 130) & (vv >= 145)).astype(np.uint8) * 255
    green = ((hh >= 35) & (hh <= 88) & (ss >= 90) & (vv >= 80)).astype(np.uint8) * 255
    if int(cv2.countNonZero(yellow)) < 35 or int(cv2.countNonZero(green)) < 8:
        return np.zeros((ch, cw), dtype=np.uint8)
    pk = max(3, prox_px | 1)
    p_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (pk, pk))
    g_dil = cv2.dilate(green, p_kern)
    y_dil = cv2.dilate(yellow, p_kern)
    # Keep ENTIRE connected yellow component if ANY pixel of it touches the dilated green leaf
    comb = np.zeros((ch, cw), dtype=np.uint8)
    n_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(yellow, connectivity=8)
    kept_y = np.zeros((ch, cw), dtype=np.uint8)
    for lb in range(1, n_lbl):
        if int(stats[lb, cv2.CC_STAT_AREA]) < 35:
            continue
        cm = lbl_map == lb
        if np.any(cm & (g_dil > 0)):
            kept_y[cm] = 255
    if int(cv2.countNonZero(kept_y)) < 35:
        return np.zeros((ch, cw), dtype=np.uint8)
    g_near_y = cv2.bitwise_and(green, y_dil)
    comb = _remove_small_cc(cv2.bitwise_or(kept_y, g_near_y), 35)
    dk = max(3, dilate_px | 1)
    md = cv2.dilate(comb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk)))
    if max_area_px > 0 and int(cv2.countNonZero(md)) > max_area_px:
        return np.zeros((ch, cw), dtype=np.uint8)
    return md


def temporal_popin_orb_mask(
    frames: list[np.ndarray],
    roi: tuple[int, int, int, int],
    *,
    k_seps: tuple[int, ...] = (3, 6),
    diff_thresh: float = 18.0,
    bg_stable_thresh: float = 18.0,
    dilate_px: int = 21,
    max_area_px: int = 45000,
) -> list[np.ndarray]:
    """Detect transient pure-yellow orbs (0 green pixels required) and bright flashes via temporal pop-in excess."""
    n = len(frames)
    bx1, by1, bx2, by2 = roi
    bw, bh = bx2 - bx1, by2 - by1
    out: list[np.ndarray] = [np.zeros((bh, bw), dtype=np.uint8) for _ in range(n)]
    if n < 3 or bw <= 0 or bh <= 0:
        return out
    crops_f = [fr[by1:by2, bx1:bx2].astype(np.float32) for fr in frames]
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dk = max(3, dilate_px | 1)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk))

    for sa, sb in _split_same_shot(frames):
        if sb - sa < 3:
            continue
        for i in range(sa, sb):
            c = crops_f[i]
            best_pop = np.zeros((bh, bw), dtype=np.float32)
            has_ref = False
            for k in k_seps:
                if i - k < sa or i + k >= sb:
                    continue
                p = crops_f[i - k]
                n_fr = crops_f[i + k]
                bg_diff = np.mean(np.abs(n_fr - p), axis=2)
                if float(np.mean(bg_diff)) >= 15.0:
                    continue
                has_ref = True
                pop = np.maximum(0.0, np.mean(np.abs(c - 0.5 * (p + n_fr)), axis=2) - 0.80 * bg_diff)
                best_pop = np.maximum(best_pop, np.where(bg_diff < bg_stable_thresh, pop, 0.0))
            if not has_ref:
                continue
            hsv = cv2.cvtColor(frames[i][by1:by2, bx1:bx2], cv2.COLOR_BGR2HSV)
            hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
            # Neon yellow only (S>=165, V>=180) so warm human skin tones are never masked as bouncing orbs
            warm = (hh >= 16) & (hh <= 40) & (ss >= 165) & (vv >= 180)
            bright = (ss <= 65) & (vv >= 165) & (best_pop >= diff_thresh + 6.0)
            cand = ((warm & (best_pop >= diff_thresh)) | bright).astype(np.uint8) * 255
            cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k_open)
            if not np.any(cand):
                continue
            n_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
            kept = np.zeros((bh, bw), dtype=np.uint8)
            for lb in range(1, n_lbl):
                area = int(stats[lb, cv2.CC_STAT_AREA])
                cw_c = max(1, int(stats[lb, cv2.CC_STAT_WIDTH]))
                ch_c = max(1, int(stats[lb, cv2.CC_STAT_HEIGHT]))
                aspect = max(cw_c, ch_c) / float(min(cw_c, ch_c))
                if 45 <= area <= 22000 and aspect <= 4.5:
                    kept[lbl_map == lb] = 255
            if not np.any(kept):
                continue
            md = cv2.dilate(kept, k_dil)
            if max_area_px > 0 and int(cv2.countNonZero(md)) > max_area_px:
                continue
            out[i] = md
    return out


def clean_bumper_entry_swirls(
    pp: _MovingProPainterRunner,
    frames: list[np.ndarray],
    roi: tuple[int, int, int, int],
    *,
    start_off: int = 8,
    end_off: int = 23,
    dilate_px: int = 21,
    max_area_px: int = 95000,
    touched_out: set[int] | None = None,
) -> int:
    """Erase animated white/yellow/green entry swirls strictly on `frames[start_off:end_off]` using neighboring clean anchors."""
    n = len(frames)
    sa = max(0, int(start_off))
    sb = min(n, int(end_off))
    if sb <= sa:
        return 0
    bx1, by1, bx2, by2 = roi
    bw, bh = bx2 - bx1, by2 - by1
    k = max(3, dilate_px | 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    masks: list[np.ndarray] = [np.zeros((bh, bw), dtype=np.uint8) for _ in range(n)]
    active = 0
    for i in range(sa, sb):
        crop = frames[i][by1:by2, bx1:bx2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        warm = (hh >= 12) & (hh <= 42) & (ss >= 65) & (vv >= 95)
        green = (hh >= 35) & (hh <= 88) & (ss >= 60) & (vv >= 70)
        white = (ss < 62) & (vv > 188)
        m = np.where(warm | green | white, 255, 0).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        if int(cv2.countNonZero(m)) > 0:
            md = cv2.dilate(m, kern)
            if max_area_px > 0 and int(cv2.countNonZero(md)) > max_area_px:
                continue
            masks[i] = md
            active += 1
            if touched_out is not None:
                touched_out.add(i)
    if active == 0:
        return 0
    ctx_a, ctx_b = max(0, sa - 5), min(n, sb + 5)
    sub_frames = frames[ctx_a:ctx_b]
    sub_masks = masks[ctx_a:ctx_b]
    _inpaint_window_outside_in(pp, sub_frames, sub_masks, roi, max_chunk=18)
    frames[ctx_a:ctx_b] = sub_frames
    return active


def _stream_replace(clean_path: Path, info: VideoInfo, patched: dict[int, np.ndarray], tmp_path: Path) -> None:
    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(clean_path), *build_decode_vf(info), "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
        stdout=subprocess.PIPE,
    )
    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{info.width}x{info.height}", "-r", info.r_frame_rate,
            "-i", "pipe:0", "-i", str(clean_path), "-map", "0:v:0", "-map", "1:a?",
            *build_encode_vf(info),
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
    cap_p = cv2.VideoCapture(str(src_raw))
    total = int(cap_p.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap_p.release()
    cap_cn = cv2.VideoCapture(str(clean_path))
    n_clean = int(cap_cn.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap_cn.release()
    if total <= 0 or n_clean <= 0:
        return False
    if duration_limit is None and start_time == 0.0 and abs(n_clean - total) > 2:
        print(f"[vidclean:bumper] WARN frame count delta raw={total} clean={n_clean}; clamping to clean length")
    windows = detect_center_bumpers(src_raw, info.fps, total)
    if not windows:
        return False
    start_off = int(round(start_time * (info.fps or 30.0)))
    end_off = start_off + n_clean
    # Filter to windows overlapping the active slice [start_off, end_off)
    active_wins = [(a, b) for a, b in windows if b >= start_off and a < end_off]
    if not active_wins:
        return False
    t0 = time.time()
    print(f"[vidclean:bumper] Detected {len(windows)} center bumper window(s) ({len(active_wins)} active): {active_wins[:6]}")

    cap_c = cv2.VideoCapture(str(clean_path))
    pad_pre = 12
    all_padded = [(max(0, a - pad_pre), min(total - 1, b + 12)) for a, b in windows]
    active_padded = [(max(0, a - pad_pre), min(total - 1, b + 12)) for a, b in active_wins]
    raw_by_occ: list[dict[int, np.ndarray]] = []
    cap_r = cv2.VideoCapture(str(src_raw))
    rel_len = max(b - a + 1 for a, b in all_padded)
    for a, b in all_padded:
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
    for a, b in active_padded:
        la = max(0, a - start_off)
        lb = min(n_clean - 1, b - start_off)
        if lb < la:
            continue
        cap_c.set(cv2.CAP_PROP_POS_FRAMES, la)
        fids = list(range(la, lb + 1))
        rel_offsets = [start_off + fid - a for fid in fids]
        frames: list[np.ndarray] = []
        for _ in fids:
            ok, fr = cap_c.read()
            if not ok or fr is None:
                break
            frames.append(fr)
        if not frames:
            continue
        if multi_masks is not None:
            bx1, by1, bx2, by2 = roi
            masks = []
            # Guard against 1-5f periodic phase shifts strictly inside inner center zone (never touch corner banners)
            iy1 = max(by1, int(info.height * 0.25)) - by1
            iy2 = min(by2, int(info.height * 0.78)) - by1
            ix1 = max(bx1, int(info.width * 0.18)) - bx1
            ix2 = min(bx2, int(info.width * 0.82)) - bx1
            k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
            for fr_i, ro in zip(frames, rel_offsets[: len(frames)]):
                base_m = (
                    multi_masks[ro].copy()
                    if 0 <= ro < len(multi_masks)
                    else np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
                )
                if iy2 > iy1 and ix2 > ix1:
                    inner = fr_i[by1 + iy1 : by1 + iy2, bx1 + ix1 : bx1 + ix2]
                    yg = _yg_mask(inner, s_y=185, v_y=195, s_g=140, v_g=115)
                    yg = cv2.morphologyEx(yg, cv2.MORPH_OPEN, k_open)
                    if int(cv2.countNonZero(yg)) >= 450:
                        yg_d = cv2.dilate(yg, k_dil)
                        base_m[iy1:iy2, ix1:ix2] = np.maximum(base_m[iy1:iy2, ix1:ix2], yg_d)
                bm = yg_bouncing_mango_mask(fr_i[by1:by2, bx1:bx2])
                if np.any(bm):
                    base_m = np.maximum(base_m, bm)
                # Face guard: when large center yellow logo is present, clamp mask vertically to logo band
                yg_full = _yg_mask(fr_i[by1:by2, bx1:bx2], s_y=165, v_y=175, s_g=125, v_g=105)
                if int(cv2.countNonZero(yg_full)) >= 400:
                    ys_yf = np.where(yg_full > 0)[0]
                    clamp_m = np.zeros_like(base_m)
                    clamp_m[max(0, int(ys_yf.min()) - 24) : min(base_m.shape[0], int(ys_yf.max()) + 32), :] = 255
                    base_m = cv2.bitwise_and(base_m, clamp_m)
                masks.append(base_m)
        else:
            masks = calibrate_bumper_masks_single(frames, roi)
        pop1 = temporal_popin_orb_mask(frames, roi)
        for idx_p in range(len(masks)):
            if np.any(pop1[idx_p]):
                masks[idx_p] = np.maximum(masks[idx_p], pop1[idx_p])
        swirl_touched: set[int] = set()
        if len(frames) == 1 and np.any(masks[0]):
            fallback_single.append((fids[0], masks[0]))
        else:
            first_active = next((i for i, m in enumerate(masks) if np.any(m)), None)
            _inpaint_window_outside_in(pp, frames, masks, roi)
            if first_active is not None and len(frames) >= 20 and hasattr(pp, "inpaint_clip"):
                sw_start = max(0, first_active - 8)
                sw_end = min(len(frames), first_active + 1)
                clean_bumper_entry_swirls(
                    pp, frames, roi,
                    start_off=sw_start, end_off=sw_end, dilate_px=21,
                    touched_out=swirl_touched,
                )
            pop2 = temporal_popin_orb_mask(frames, roi)
            if any(np.any(m) for m in pop2):
                _inpaint_window_outside_in(pp, frames, pop2, roi)
                for idx_p, mp in enumerate(pop2):
                    if np.any(mp):
                        swirl_touched.add(idx_p)
        for idx_in_win, (fid, fr, m) in enumerate(zip(fids, frames, masks)):
            if np.any(m) or idx_in_win in swirl_touched:
                patched[fid] = fr
    cap_c.release()
    del pp
    _clear_mps()

    if fallback_single:
        from vidclean.engines.tracked_dual import _BatchedLamaMPS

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
    print(f"[vidclean:bumper] Removed {len(patched)} bumper frames across {len(active_padded)} window(s) in {time.time() - t0:.1f}s")
    return True
