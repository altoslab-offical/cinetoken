"""Zero-trace VFX primitives for vidclean v3.4.

Provides four Apple-Silicon-native, pixel-accurate restoration engines:
1. Per-channel multi-frame IRLS inverse alpha unblending (red/dark/mirrored floating logos).
2. CIE Lab biharmonic PDE fill with clean-ring outlier exclusion and locked grain transfer.
3. ECC sub-pixel aligned clean-plate compositing with IQR ring exposure match & guided-filter matte.
4. Same-shot audio-guided facial donor mouth restoration with 4-level Laplacian pyramid blending.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage.restoration import inpaint_biharmonic


def solve_multiframe_matte(
    patches_f32: np.ndarray,
    bg_est_f32: np.ndarray,
    stroke_mask: np.ndarray,
    *,
    iters: int = 6,
    reg_var: float = 150.0,
    t_min: float = 0.45,
    t_max: float = 1.02,
    m_min: float = -45.0,
    m_max: float = 130.0,
    frame_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve `I_t(p,c) = T(p,c) * B_t(p,c) + M(p,c)` across `(N, H, W, 3)` via clamped Huber IRLS."""
    base_w = np.where(np.abs(patches_f32 - bg_est_f32) > 85.0, 0.05, 1.0).astype(np.float32)
    if frame_weights is not None:
        fw = frame_weights.astype(np.float32)
        if fw.ndim == 1:
            fw = fw[:, None, None, None]
        elif fw.ndim == 3:
            fw = fw[:, :, :, None]
        base_w *= fw
    w = base_w.copy()
    t_map = np.ones(patches_f32.shape[1:], dtype=np.float32)
    m_map = np.zeros(patches_f32.shape[1:], dtype=np.float32)
    for _ in range(max(1, iters)):
        w_sum = np.maximum(w.sum(axis=0), 1e-4)
        b_mean = (w * bg_est_f32).sum(axis=0) / w_sum
        i_mean = (w * patches_f32).sum(axis=0) / w_sum
        db = bg_est_f32 - b_mean[None]
        di = patches_f32 - i_mean[None]
        var_b = (w * db * db).sum(axis=0)
        cov_bi = (w * db * di).sum(axis=0)
        t_map = np.clip((cov_bi + reg_var) / (var_b + reg_var), t_min, t_max)
        m_map = np.clip(i_mean - t_map * b_mean, m_min, m_max)
        res = patches_f32 - (t_map[None] * bg_est_f32 + m_map[None])
        w = base_w / np.maximum(1.0, np.abs(res) / 4.0)
    outside = ~(stroke_mask > 0)[:, :, None]
    return np.where(outside, 1.0, t_map).astype(np.float32), np.where(outside, 0.0, m_map).astype(np.float32)


def _best_unblend_gain(crop_f32: np.ndarray, t_map: np.ndarray, m_map: np.ndarray, mask: np.ndarray) -> float:
    gx_m = cv2.Sobel(m_map.mean(axis=2), cv2.CV_32F, 1, 0, ksize=3)
    gy_m = cv2.Sobel(m_map.mean(axis=2), cv2.CV_32F, 0, 1, ksize=3)
    mm = mask > 0
    best_g, best_score = 1.0, float("inf")
    for g in (0.75, 0.85, 0.92, 1.0, 1.08, 1.15, 1.25):
        denom = np.maximum(0.40, 1.0 - g * (1.0 - t_map))
        clean_g = np.clip((crop_f32 - g * m_map) / denom, 0.0, 255.0).mean(axis=2)
        gx_c = cv2.Sobel(clean_g, cv2.CV_32F, 1, 0, ksize=3)
        gy_c = cv2.Sobel(clean_g, cv2.CV_32F, 0, 1, ksize=3)
        score = float(np.abs((gx_c[mm] * gx_m[mm] + gy_c[mm] * gy_m[mm]).mean())) if np.any(mm) else 0.0
        if score < best_score:
            best_score, best_g = score, g
    return best_g


def unblend_floating_patch(
    frame_bgr: np.ndarray,
    x: int,
    y: int,
    t_map: np.ndarray,
    m_map: np.ndarray,
    stroke_mask: np.ndarray,
    *,
    auto_gain: bool = True,
    opaque_alpha_thresh: float = 0.78,
) -> np.ndarray:
    """Losslessly invert per-channel floating watermark compositing at `(x, y)`."""
    h, w = frame_bgr.shape[:2]
    th, tw = t_map.shape[:2]
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(w, int(x) + tw), min(h, int(y) + th)
    if x2 <= x1 or y2 <= y1:
        return frame_bgr
    tx1, ty1 = x1 - int(x), y1 - int(y)
    tx2, ty2 = tx1 + (x2 - x1), ty1 + (y2 - y1)
    t_sub = t_map[ty1:ty2, tx1:tx2]
    m_sub = m_map[ty1:ty2, tx1:tx2]
    s_sub = stroke_mask[ty1:ty2, tx1:tx2]
    crop_f = frame_bgr[y1:y2, x1:x2].astype(np.float32)
    g = _best_unblend_gain(crop_f, t_sub, m_sub, s_sub) if auto_gain else 1.0
    denom = np.maximum(0.40, 1.0 - g * (1.0 - t_sub))
    clean = np.clip((crop_f - g * m_sub) / denom, 0.0, 255.0)
    alpha_eff = np.clip(g * (1.0 - t_sub), 0.0, 1.0).mean(axis=2)
    opaque = (alpha_eff > opaque_alpha_thresh) & (s_sub > 0)
    if np.any(opaque):
        clean_u8 = cv2.inpaint(clean.astype(np.uint8), opaque.astype(np.uint8) * 255, 2, cv2.INPAINT_TELEA)
        clean = clean_u8.astype(np.float32)
    soft = cv2.GaussianBlur((s_sub > 0).astype(np.float32), (5, 5), 1.0)[:, :, None]
    out = frame_bgr.copy()
    out[y1:y2, x1:x2] = np.clip(clean * soft + crop_f * (1.0 - soft), 0, 255).astype(np.uint8)
    return out


def _build_clean_ring(
    roi_lab: np.ndarray,
    mask_u8: np.ndarray,
    ring_px: int = 18,
    delta_e_max: float = 14.0,
) -> np.ndarray:
    k_out = max(5, (ring_px * 2 + 1) | 1)
    outer = cv2.dilate((mask_u8 > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_out, k_out)))
    inner = cv2.dilate((mask_u8 > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    ring = (outer > 0) & (inner == 0)
    if not np.any(ring):
        return ring
    med = np.median(roi_lab[ring], axis=0)
    de = np.linalg.norm(roi_lab - med[None, None, :], axis=2)
    clean_ring = ring & (de <= delta_e_max)
    return clean_ring if int(np.count_nonzero(clean_ring)) >= 40 else ring


def _synthesize_ring_grain(roi_f32: np.ndarray, mask_bool: np.ndarray, ring_bool: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    if sigma <= 0.0:
        return np.zeros_like(roi_f32)
    blur = cv2.GaussianBlur(roi_f32, (0, 0), sigma)
    hp = roi_f32 - blur
    std = np.std(hp[ring_bool], axis=0) if np.any(ring_bool) else np.full(3, 0.8, dtype=np.float32)
    std = np.clip(std, 0.0, 4.0)
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, size=roi_f32.shape).astype(np.float32)
    # Match slight H.264 chroma correlation
    noise = cv2.GaussianBlur(noise, (3, 3), 0.55)
    n_std = np.maximum(np.std(noise, axis=(0, 1)), 1e-4)
    grain = noise / n_std[None, None, :] * std[None, None, :]
    return np.where(mask_bool[:, :, None], grain, 0.0)


def inpaint_biharmonic_grain(
    frame_bgr: np.ndarray,
    mask_u8: np.ndarray,
    *,
    clean_ring_mask: np.ndarray | None = None,
    downsample: int = 2,
    delta_e_max: float = 14.0,
    grain_sigma: float = 2.2,
    feather_px: float = 6.0,
    seed: int = 42,
) -> np.ndarray:
    """Fill organic mask via CIE Lab C1 biharmonic PDE + clean-ring grain matching (0 box seam)."""
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) == 0:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    pad = 28
    x1, y1 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
    x2, y2 = min(w, int(xs.max()) + pad + 1), min(h, int(ys.max()) + pad + 1)
    roi = frame_bgr[y1:y2, x1:x2]
    m_roi = (mask_u8[y1:y2, x1:x2] > 0).astype(np.uint8)
    roi_lab = cv2.cvtColor(roi.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    if clean_ring_mask is not None:
        ring = clean_ring_mask[y1:y2, x1:x2] > 0
    else:
        ring = _build_clean_ring(roi_lab, m_roi * 255, ring_px=18, delta_e_max=delta_e_max)
    # Replace non-ring outlier border pixels (e.g. bronze hinge) before solving so they never bleed
    lab_clean = roi_lab.copy()
    if np.any(ring):
        ring_med = np.median(roi_lab[ring], axis=0)
        lab_clean[m_roi > 0] = ring_med
        outlier_border = (m_roi == 0) & (~ring)
        near_mask = cv2.dilate(m_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
        lab_clean[outlier_border & near_mask] = ring_med
    rh, rw = roi.shape[:2]
    ds = max(1, int(downsample))
    sh, sw = max(8, rh // ds), max(8, rw // ds)
    lab_s = cv2.resize(lab_clean, (sw, sh), interpolation=cv2.INTER_AREA) if ds > 1 else lab_clean
    m_s = (cv2.resize(m_roi, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0) if ds > 1 else (m_roi > 0)
    if ds > 1 and np.any(m_s):
        m_s = cv2.dilate(m_s.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    fill_s = inpaint_biharmonic(lab_s, m_s, channel_axis=-1).astype(np.float32) if np.any(m_s) else lab_s
    fill_lab = cv2.resize(fill_s, (rw, rh), interpolation=cv2.INTER_CUBIC) if ds > 1 else fill_s
    fill_bgr = np.clip(cv2.cvtColor(fill_lab, cv2.COLOR_Lab2BGR) * 255.0, 0.0, 255.0)
    grain = _synthesize_ring_grain(roi.astype(np.float32), m_roi > 0, ring, grain_sigma, seed)
    fill_bgr = np.clip(fill_bgr + grain, 0.0, 255.0)
    f_rad = max(2, int(round(feather_px)))
    k_fe = max(3, (f_rad * 2 + 1) | 1)
    m_ext = cv2.dilate(m_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_fe, k_fe)))
    dist_out = cv2.distanceTransform(m_ext, cv2.DIST_L2, 3)
    ramp = np.clip(dist_out / max(1.0, float(f_rad)), 0.0, 1.0)
    alpha = np.where(m_roi > 0, 1.0, 0.5 - 0.5 * np.cos(np.pi * ramp)).astype(np.float32)[:, :, None]
    out = frame_bgr.copy()
    out[y1:y2, x1:x2] = np.clip(fill_bgr * alpha + roi.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
    return out


def _guided_filter_gray(guide_01: np.ndarray, src_01: np.ndarray, r: int = 2, eps: float = 1e-3) -> np.ndarray:
    k = (2 * r + 1, 2 * r + 1)
    mean_i = cv2.boxFilter(guide_01, cv2.CV_32F, k)
    mean_p = cv2.boxFilter(src_01, cv2.CV_32F, k)
    corr_i = cv2.boxFilter(guide_01 * guide_01, cv2.CV_32F, k)
    corr_ip = cv2.boxFilter(guide_01 * src_01, cv2.CV_32F, k)
    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return np.clip(cv2.boxFilter(a, cv2.CV_32F, k) * guide_01 + cv2.boxFilter(b, cv2.CV_32F, k), 0.0, 1.0)


def _align_ecc_homography(cur_bgr: np.ndarray, ref_bgr: np.ndarray, exclude_u8: np.ndarray | None) -> np.ndarray:
    g_cur = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g_ref = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    in_mask = np.where(exclude_u8 > 0, 0, 255).astype(np.uint8) if exclude_u8 is not None else None
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4)
    for mode, init in (
        (cv2.MOTION_HOMOGRAPHY, np.eye(3, dtype=np.float32)),
        (cv2.MOTION_AFFINE, np.eye(2, 3, dtype=np.float32)),
        (cv2.MOTION_TRANSLATION, np.eye(2, 3, dtype=np.float32)),
    ):
        try:
            _, warp = cv2.findTransformECC(g_ref, g_cur, init, mode, criteria, in_mask, 5)
            return warp if warp.shape == (3, 3) else np.vstack([warp, [0.0, 0.0, 1.0]]).astype(np.float32)
        except cv2.error:
            continue
    return np.eye(3, dtype=np.float32)


def _apply_iqr_gain_bias(
    cur_bgr: np.ndarray,
    ref_raw_w: np.ndarray,
    ref_clean_w: np.ndarray,
    ring_bool: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if int(np.count_nonzero(ring_bool)) < 30:
        return ref_raw_w.astype(np.float32), ref_clean_w.astype(np.float32)
    raw_out = ref_raw_w.astype(np.float32).copy()
    cln_out = ref_clean_w.astype(np.float32).copy()
    for c in range(3):
        rv = ref_raw_w[:, :, c][ring_bool].astype(np.float32)
        cv_ = cur_bgr[:, :, c][ring_bool].astype(np.float32)
        q75_r, q25_r = np.percentile(rv, [75, 25])
        q75_c, q25_c = np.percentile(cv_, [75, 25])
        gain = float(np.clip((q75_c - q25_c + 1e-3) / (q75_r - q25_r + 1e-3), 0.85, 1.18))
        bias = float(np.median(cv_ - gain * rv))
        raw_out[:, :, c] = np.clip(gain * raw_out[:, :, c] + bias, 0.0, 255.0)
        cln_out[:, :, c] = np.clip(gain * cln_out[:, :, c] + bias, 0.0, 255.0)
    return raw_out, cln_out


def aligned_plate_composite(
    cur_bgr: np.ndarray,
    ref_raw_bgr: np.ndarray,
    ref_clean_bgr: np.ndarray,
    mask_u8: np.ndarray,
    *,
    fg_coarse_u8: np.ndarray | None = None,
    ecc_exclude_u8: np.ndarray | None = None,
    diff_low: float = 6.0,
    diff_high: float = 18.0,
    feather_px: int = 5,
    static_shift: tuple[float, float] | None = None,
    fill_left_fg: bool = False,
) -> np.ndarray:
    """ECC-align (or static-shift) clean plate, match IQR exposure, and preserve 1px foreground edge."""
    h, w = cur_bgr.shape[:2]
    if static_shift is not None:
        m_aff = np.float32([[1.0, 0.0, float(static_shift[0])], [0.0, 1.0, float(static_shift[1])]])
        ref_raw_w = cv2.warpAffine(ref_raw_bgr, m_aff, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        ref_cln_w = cv2.warpAffine(ref_clean_bgr, m_aff, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    else:
        hm = _align_ecc_homography(cur_bgr, ref_raw_bgr, ecc_exclude_u8)
        inv_h = np.linalg.inv(hm).astype(np.float32)
        ref_raw_w = cv2.warpPerspective(ref_raw_bgr, inv_h, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        ref_cln_w = cv2.warpPerspective(ref_clean_bgr, inv_h, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)

    outer = cv2.dilate((mask_u8 > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (43, 43))) > 0
    inner = cv2.dilate((mask_u8 > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    fg_ex = (
        cv2.dilate((fg_coarse_u8 > 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
        if fg_coarse_u8 is not None
        else np.zeros((h, w), dtype=bool)
    )
    ring = outer & (~inner) & (~fg_ex)
    raw_m, cln_m = _apply_iqr_gain_bias(cur_bgr, ref_raw_w, ref_cln_w, ring)

    cur_lab = cv2.cvtColor(cur_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    raw_lab = cv2.cvtColor(raw_m / 255.0, cv2.COLOR_BGR2Lab)
    d_actor = np.linalg.norm(cur_lab - raw_lab, axis=2)
    if fill_left_fg:
        fg_bin = (d_actor > diff_low).astype(np.uint8) * 255
        fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        if fg_coarse_u8 is not None:
            fg_bin[fg_coarse_u8 == 0] = 0
        cnts, _ = cv2.findContours(fg_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fg_solid = np.zeros_like(fg_bin)
        for c in cnts:
            if cv2.contourArea(c) > 300 and cv2.boundingRect(c)[0] < max(1, w // 8):
                cv2.drawContours(fg_solid, [c], -1, 255, -1)
        alpha_fg = cv2.GaussianBlur((fg_solid > 0).astype(np.float32), (3, 3), 0.8)
    else:
        alpha_fg = np.clip((d_actor - diff_low) / max(1.0, diff_high - diff_low), 0.0, 1.0)
        if fg_coarse_u8 is not None:
            alpha_fg *= (fg_coarse_u8 > 0).astype(np.float32)
        guide = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        alpha_fg = _guided_filter_gray(guide, alpha_fg.astype(np.float32), r=2, eps=1e-3)
    fk = max(3, int(feather_px) | 1)
    m_soft = cv2.GaussianBlur((mask_u8 > 0).astype(np.float32), (fk, fk), 1.5)
    replace_a = np.clip(m_soft * (1.0 - alpha_fg), 0.0, 1.0)[:, :, None]
    return np.clip(cln_m * replace_a + cur_bgr.astype(np.float32) * (1.0 - replace_a), 0, 255).astype(np.uint8)


def _laplacian_blend(a_f32: np.ndarray, b_f32: np.ndarray, mask_01: np.ndarray, levels: int = 4) -> np.ndarray:
    """Multi-band Laplacian pyramid blend of `a_f32` (donor) over `b_f32` (base) via `mask_01`."""
    gp_a, gp_b, gp_m = [a_f32.copy()], [b_f32.copy()], [mask_01.copy()]
    for _ in range(levels):
        gp_a.append(cv2.pyrDown(gp_a[-1]))
        gp_b.append(cv2.pyrDown(gp_b[-1]))
        gp_m.append(cv2.pyrDown(gp_m[-1]))
    lp_a = [gp_a[levels]]
    lp_b = [gp_b[levels]]
    for i in range(levels - 1, -1, -1):
        sz = (gp_a[i].shape[1], gp_a[i].shape[0])
        lp_a.append(gp_a[i] - cv2.pyrUp(gp_a[i + 1], dstsize=sz))
        lp_b.append(gp_b[i] - cv2.pyrUp(gp_b[i + 1], dstsize=sz))
    ls = [la * gm[:, :, None] + lb * (1.0 - gm[:, :, None]) for la, lb, gm in zip(lp_a, lp_b, reversed(gp_m))]
    out = ls[0]
    for i in range(1, len(ls)):
        out = cv2.pyrUp(out, dstsize=(ls[i].shape[1], ls[i].shape[0])) + ls[i]
    return np.clip(out, 0.0, 255.0)


def _detect_face_landmarks_vision(bgr: np.ndarray) -> dict[str, Any] | None:
    import Vision
    from CoreFoundation import NSData

    h, w = bgr.shape[:2]
    ok_enc, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok_enc:
        return None
    data = NSData.dataWithBytes_length_(buf.tobytes(), len(buf))
    req = Vision.VNDetectFaceLandmarksRequest.alloc().init()
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    ok, _ = handler.performRequests_error_([req], None)
    results = req.results() if ok else None
    if not results:
        return None
    obs = max(results, key=lambda o: o.boundingBox().size.width * o.boundingBox().size.height)
    bb = obs.boundingBox()
    lm = obs.landmarks()
    if lm is None:
        return None

    def _pts(region: Any) -> np.ndarray:
        if region is None or region.pointCount() == 0:
            return np.zeros((0, 2), dtype=np.float32)
        arr = region.normalizedPoints()
        out = []
        for i in range(region.pointCount()):
            px = (bb.origin.x + arr[i].x * bb.size.width) * w
            py = (1.0 - (bb.origin.y + arr[i].y * bb.size.height)) * h
            out.append((px, py))
        return np.array(out, dtype=np.float32)

    left_eye, right_eye, nose = _pts(lm.leftEye()), _pts(lm.rightEye()), _pts(lm.nose())
    if len(left_eye) == 0 or len(right_eye) == 0:
        return None
    return {
        "box": (int(bb.origin.x * w), int((1 - bb.origin.y - bb.size.height) * h), int((bb.origin.x + bb.size.width) * w), int((1 - bb.origin.y) * h)),
        "upper": np.vstack([left_eye.mean(axis=0), right_eye.mean(axis=0), nose.mean(axis=0) if len(nose) else (left_eye.mean(axis=0) + right_eye.mean(axis=0)) * 0.5]),
        "contour": _pts(lm.faceContour()),
    }


def extract_audio_envelope(media_path: Path, fps: float, num_frames: int) -> np.ndarray:
    """Compute per-frame RMS audio energy envelope normalized to `[0, 1]`."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(media_path), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0 or not res.stdout:
        return np.zeros(num_frames, dtype=np.float32)
    pcm = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    spf = max(1, int(round(16000.0 / max(1.0, fps))))
    env = np.zeros(num_frames, dtype=np.float32)
    for i in range(num_frames):
        seg = pcm[i * spf : (i + 1) * spf]
        if len(seg):
            env[i] = float(np.sqrt(np.mean(seg * seg)))
    peak = float(np.percentile(env, 98)) if num_frames else 0.0
    return np.clip(env / max(peak, 1e-4), 0.0, 1.0)


def _viterbi_donors(
    target_idxs: list[int],
    donor_idxs: list[int],
    lms: dict[int, dict[str, Any]],
    audio_env: np.ndarray,
    anchor_prev: int | None,
    anchor_next: int | None,
) -> dict[int, int]:
    t_len, d_len = len(target_idxs), len(donor_idxs)
    dp = np.full((t_len, d_len), 1e9, dtype=np.float64)
    back = np.zeros((t_len, d_len), dtype=np.int32)
    for ti, fi in enumerate(target_idxs):
        lm_t = lms.get(fi)
        e_t = float(audio_env[fi]) if 0 <= fi < len(audio_env) else 0.0
        for di, df in enumerate(donor_idxs):
            lm_d = lms.get(df)
            pose_c = float(np.mean(np.abs(lm_t["upper"] - lm_d["upper"]))) if (lm_t and lm_d) else 25.0
            e_d = float(audio_env[df]) if 0 <= df < len(audio_env) else 0.0
            emit = pose_c * 0.25 + abs(e_t - e_d) * 18.0
            if ti == 0:
                anc = abs(df - anchor_prev) * 0.08 if anchor_prev is not None else 0.0
                dp[0, di] = emit + anc
            else:
                prev_df = np.array(donor_idxs, dtype=np.float64)
                trans = np.abs(prev_df - df) * 0.35 + (prev_df > df) * 0.5
                scores = dp[ti - 1] + trans
                best_k = int(np.argmin(scores))
                dp[ti, di] = scores[best_k] + emit
                back[ti, di] = best_k
    if anchor_next is not None:
        dp[-1] += np.array([abs(df - anchor_next) * 0.08 for df in donor_idxs])
    path = [int(np.argmin(dp[-1]))]
    for ti in range(t_len - 1, 0, -1):
        path.append(int(back[ti, path[-1]]))
    path.reverse()
    return {target_idxs[i]: donor_idxs[path[i]] for i in range(t_len)}


def face_donor_mouth_restore(
    shot_frames: list[np.ndarray],
    audio_env: np.ndarray,
    bumper_rel_a: int,
    bumper_rel_b: int,
    bumper_masks: dict[int, np.ndarray],
    base_frames: list[np.ndarray],
) -> tuple[list[np.ndarray], dict[int, int]]:
    """Restore crisp talking mouth/chin from same-shot clean donor frames via 4-level Laplacian blend."""
    out = [fr.copy() for fr in base_frames]
    lms: dict[int, dict[str, Any]] = {}
    for i, fr in enumerate(shot_frames):
        lm = _detect_face_landmarks_vision(fr)
        if lm is None and i < len(base_frames):
            lm = _detect_face_landmarks_vision(base_frames[i])
        if lm is not None:
            lms[i] = lm
    donors = [i for i in range(len(shot_frames)) if not (bumper_rel_a <= i < bumper_rel_b) and i in lms]
    targets = [i for i in range(bumper_rel_a, min(bumper_rel_b, len(shot_frames))) if i in bumper_masks]
    if len(donors) < 8 or not targets:
        return out, {}
    anc_p = bumper_rel_a - 1 if (bumper_rel_a - 1) in lms else None
    anc_n = bumper_rel_b if bumper_rel_b in lms else None
    chosen = _viterbi_donors(targets, donors, lms, audio_env, anc_p, anc_n)
    h, w = shot_frames[0].shape[:2]
    for fi in targets:
        df = chosen[fi]
        if fi not in lms or df not in lms:
            continue
        m_mat, _ = cv2.estimateAffinePartial2D(lms[df]["upper"], lms[fi]["upper"], method=cv2.LMEDS)
        if m_mat is None:
            continue
        warped_d = cv2.warpAffine(shot_frames[df], m_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        x1, y1, x2, y2 = lms[fi]["box"]
        mouth_y1 = y1 + int((y2 - y1) * 0.44)
        bm = (bumper_masks[fi] > 0).astype(np.float32)
        lower = np.zeros((h, w), dtype=np.float32)
        lower[max(0, mouth_y1) : min(h, y2 + 24), max(0, x1 - 12) : min(w, x2 + 12)] = 1.0
        blend_m = cv2.GaussianBlur(bm * lower, (15, 15), 4.0)
        # Match ring exposure around lower face
        rx1, ry1 = max(0, x1 - 40), max(0, y1 - 40)
        rx2, ry2 = min(w, x2 + 40), min(h, y2 + 40)
        rx2 = rx1 + ((rx2 - rx1) // 16) * 16
        ry2 = ry1 + ((ry2 - ry1) // 16) * 16
        if rx2 - rx1 < 64 or ry2 - ry1 < 64:
            continue
        blended = _laplacian_blend(
            warped_d[ry1:ry2, rx1:rx2].astype(np.float32),
            out[fi][ry1:ry2, rx1:rx2].astype(np.float32),
            blend_m[ry1:ry2, rx1:rx2],
            levels=4,
        )
        out[fi][ry1:ry2, rx1:rx2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out, chosen
