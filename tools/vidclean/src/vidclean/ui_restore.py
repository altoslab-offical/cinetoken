"""High-fidelity UI-overlap restoration using Gemini Nano Banana (hard-mask PNG editing + DIS flow)."""

from __future__ import annotations

import base64

import cv2
import numpy as np

from vidclean.engines.roi_inpaint import harmonize_inpaint_patch
from vidclean.vlm_detect import make_gemini_client

DEFAULT_UI_EDIT_MODELS = ("gemini-nano-banana-3", "gemini-nano-banana-2.1")


def _crop_16_9_around_box(
    frame_bgr: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    pad_frac: float = 0.55,
) -> tuple[int, int, int, int]:
    """Compute a clean 16:9 crop rectangle centered on `box` clamped inside the frame."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = max(64, x2 - x1), max(64, y2 - y1)
    cw = min(w, max(640, int(round(bw * (1.0 + 2.0 * pad_frac)))))
    ch = min(h, max(360, int(round(bh * (1.0 + 2.0 * pad_frac)))))
    # Adjust to ~16:9 aspect ratio within frame bounds
    target_cw = min(w, max(cw, int(round(ch * 16.0 / 9.0))))
    target_ch = min(h, max(ch, int(round(target_cw * 9.0 / 16.0))))
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    rx1 = max(0, min(w - target_cw, cx - target_cw // 2))
    ry1 = max(0, min(h - target_ch, cy - target_ch // 2))
    return rx1, ry1, rx1 + target_cw, ry1 + target_ch


def _b64_png(arr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise RuntimeError("Failed to encode PNG for Nano Banana")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def restore_ui_frame_nano_banana(
    crop_bgr: np.ndarray,
    mask_u8: np.ndarray,
    *,
    models: tuple[str, ...] = DEFAULT_UI_EDIT_MODELS,
    client=None,
) -> tuple[np.ndarray, str]:
    """Edit a single UI-overlap crop to erase yellow brand watermark while preserving crisp UI text."""
    ch, cw = crop_bgr.shape[:2]
    cl = client if client is not None else make_gemini_client(api_version="v1beta", timeout_ms=120_000)
    base_b64 = _b64_png(crop_bgr)
    mask_bin = np.where(mask_u8 > 127, 255, 0).astype(np.uint8)
    mask_rgb = cv2.cvtColor(mask_bin, cv2.COLOR_GRAY2BGR)
    mask_b64 = _b64_png(mask_rgb)

    prompt = (
        "Remove ALL yellow mango logo, green leaf icon, yellow '黄果短剧' characters, "
        "and 'huangguoai.com' / 'hgai6.com' watermark text completely inside the masked region. "
        "Reconstruct the translucent holographic UI dialog box background AND KEEP EVERY original "
        "Chinese/English mission/dialog character razor-sharp, complete, and perfectly readable. "
        "Do NOT alter anything outside the masked watermark area, do NOT shift framing, and do NOT invent new text."
    )

    last_err: Exception | None = None
    for mdl in models:
        try:
            if mdl == "gemini-nano-banana-3":
                resp = cl.interactions.create(
                    model=mdl,
                    input=[
                        {
                            "type": "image",
                            "mime_type": "image/png",
                            "data": base_b64,
                            "annotations": [{"type": "image_metadata", "reference_type": "base_image"}],
                        },
                        {
                            "type": "image",
                            "mime_type": "image/png",
                            "data": mask_b64,
                            "annotations": [{"type": "image_metadata", "reference_type": "mask"}],
                        },
                        {"type": "text", "text": prompt},
                    ],
                    response_modalities=["image"],
                    response_format={"type": "image", "mime_type": "image/png", "image_size": "1K", "aspect_ratio": "16:9"},
                    generation_config={"thinking_level": "medium"},
                    store=False,
                )
            else:
                resp = cl.interactions.create(
                    model=mdl,
                    input=[
                        {"type": "image", "mime_type": "image/png", "data": base_b64},
                        {"type": "text", "text": prompt},
                    ],
                    response_modalities=["image"],
                    response_format={"type": "image", "mime_type": "image/png", "image_size": "1K", "aspect_ratio": "16:9"},
                    store=False,
                )
            if not resp.output_image or not resp.output_image.data:
                raise RuntimeError(f"{mdl} returned empty output_image")
            out_bytes = base64.b64decode(resp.output_image.data)
            arr = np.frombuffer(out_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"{mdl} returned unreadable image bytes")
            if img.shape[:2] != (ch, cw):
                img = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_CUBIC)
            return img, mdl
        except Exception as exc:
            last_err = exc
            continue
    assert last_err is not None
    raise last_err


def _glyph_preserving_lama_fallback(
    frames: list[np.ndarray],
    masks_full: list[np.ndarray],
    rx1: int,
    ry1: int,
    rx2: int,
    ry2: int,
    active: list[int],
) -> tuple[int, str]:
    """Free-tier fallback: borrow clean UI from adjacent unoccluded boundary frames, else protect crisp glyphs + LaMa."""
    from vidclean.engines.tracked_dual import _BatchedLamaMPS, _round64_clamped

    bw, bh = rx2 - rx1, ry2 - ry1
    first_a, last_a = active[0], active[-1]

    # Strategy 1: Scan [-25, +35] frames around [first_a, last_a] for clean unmasked same-shot UI reference frames!
    clean_refs: list[int] = []
    search_cands = list(range(max(0, first_a - 25), first_a)) + list(range(last_a + 1, min(len(frames), last_a + 36)))
    for cand in search_cands:
        if 0 <= cand < len(frames) and not np.any(masks_full[cand]):
            ref_fr = frames[cand][ry1:ry2, rx1:rx2].astype(np.float32)
            adj_fr = frames[first_a if cand < first_a else last_a][ry1:ry2, rx1:rx2].astype(np.float32)
            b_mad = float(np.mean(np.abs(ref_fr[:16, :] - adj_fr[:16, :])))
            if b_mad < 14.0:
                clean_refs.append(cand)

    if clean_refs:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        gx, gy = np.meshgrid(np.arange(bw, dtype=np.float32), np.arange(bh, dtype=np.float32))
        fw, fh = max(64, bw // 2), max(64, bh // 2)
        sx, sy = float(bw) / float(fw), float(bh) / float(fh)
        pre_ref = max((c for c in clean_refs if c < first_a), default=None)
        post_ref = min((c for c in clean_refs if c > last_a), default=None)
        for i in active:
            ref_i = pre_ref if (pre_ref is not None and (post_ref is None or abs(i - pre_ref) <= abs(post_ref - i))) else post_ref
            assert ref_i is not None
            src_c = frames[ref_i][ry1:ry2, rx1:rx2]
            dst_c = frames[i][ry1:ry2, rx1:rx2]
            # Warp only if there is camera motion; otherwise direct copy keeps text 100% razor sharp!
            b_diff = float(np.mean(np.abs(src_c[:16, :].astype(np.float32) - dst_c[:16, :].astype(np.float32))))
            if b_diff < 1.5:
                rep_c = src_c.astype(np.float32)
            else:
                g0 = cv2.resize(cv2.cvtColor(src_c, cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
                g1 = cv2.resize(cv2.cvtColor(dst_c, cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
                fl = cv2.resize(dis.calc(g1, g0, None), (bw, bh), interpolation=cv2.INTER_LINEAR)
                fl[:, :, 0] *= sx; fl[:, :, 1] *= sy
                rep_c = cv2.remap(src_c.astype(np.float32), gx + fl[:, :, 0], gy + fl[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            m_c = masks_full[i][ry1:ry2, rx1:rx2]
            rep_h = harmonize_inpaint_patch(dst_c.astype(np.float32), rep_c, m_c)
            fth = cv2.GaussianBlur((m_c > 0).astype(np.float32), (13, 13), 2.5)
            fth = np.clip(np.maximum(fth, (m_c > 0).astype(np.float32) * 0.96), 0.0, 1.0)[:, :, None]
            frames[i][ry1:ry2, rx1:rx2] = np.clip(rep_h * fth + dst_c.astype(np.float32) * (1.0 - fth), 0, 255).astype(np.uint8)
        return len(active), "temporal_clean_ref"

    # Strategy 2: Full-mask LaMa inpainting (never exempt white/dark pixels inside a brand bumper mask!)
    lama = _BatchedLamaMPS(target_hw=(_round64_clamped(bh * 0.65, 384), _round64_clamped(bw * 0.65, 512)))
    crops_orig, full_m = [], []
    for i in active:
        c = frames[i][ry1:ry2, rx1:rx2]
        m_c = masks_full[i][ry1:ry2, rx1:rx2]
        eff_m = (m_c > 0).astype(np.float32)
        crops_orig.append(c.copy())
        full_m.append(eff_m)
    reps = lama.inpaint_batch(crops_orig, full_m, max_subbatch=4)
    for i, c, eff_m, rep in zip(active, crops_orig, full_m, reps):
        m_u8 = (eff_m > 0.5).astype(np.uint8) * 255
        rep_h = harmonize_inpaint_patch(c.astype(np.float32), rep.astype(np.float32), m_u8)
        fth = cv2.GaussianBlur(eff_m, (9, 9), 2.0)[:, :, None]
        frames[i][ry1:ry2, rx1:rx2] = np.clip(rep_h * fth + c.astype(np.float32) * (1.0 - fth), 0, 255).astype(np.uint8)
    del lama
    return len(active), "full_mask_lama"


def restore_ui_overlap_clip(
    frames: list[np.ndarray],
    masks_full: list[np.ndarray],
    *,
    kf_step: int = 6,
    models: tuple[str, ...] = DEFAULT_UI_EDIT_MODELS,
) -> tuple[int, str]:
    """Restore keyframes of a UI-overlap clip via Nano Banana (or temporal/glyph fallback on Free Tier)."""
    active = [i for i, m in enumerate(masks_full) if np.any(m)]
    if not active:
        return 0, "none"

    ys_all, xs_all = [], []
    for i in active:
        ys, xs = np.where(masks_full[i] > 0)
        ys_all.extend([int(ys.min()), int(ys.max())])
        xs_all.extend([int(xs.min()), int(xs.max())])
    union_box = (min(xs_all), min(ys_all), max(xs_all) + 1, max(ys_all) + 1)
    rx1, ry1, rx2, ry2 = _crop_16_9_around_box(frames[active[0]], union_box, pad_frac=0.55)
    bw, bh = rx2 - rx1, ry2 - ry1

    kf = sorted(set(active[::kf_step] + [active[0], active[-1]]))
    cl = make_gemini_client(api_version="v1beta", timeout_ms=45_000)
    kf_out: dict[int, np.ndarray] = {}
    used_model = "none"
    try:
        for idx in kf:
            crop = frames[idx][ry1:ry2, rx1:rx2]
            m_crop = masks_full[idx][ry1:ry2, rx1:rx2]
            rep, used_model = restore_ui_frame_nano_banana(crop, m_crop, models=models, client=cl)
            kf_out[idx] = harmonize_inpaint_patch(crop.astype(np.float32), rep.astype(np.float32), m_crop)
    except Exception as exc:
        print(f"[vidclean:ui_restore] Nano Banana unavailable ({str(exc)[:100]}); using Free-Tier UI-preserving fallback")
        return _glyph_preserving_lama_fallback(frames, masks_full, rx1, ry1, rx2, ry2, active)

    # Interpolate intermediate frames via 0.5x DIS optical flow + blend only inside mask!
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    gx, gy = np.meshgrid(np.arange(bw, dtype=np.float32), np.arange(bh, dtype=np.float32))
    fw, fh = max(64, bw // 2), max(64, bh // 2)
    sx, sy = float(bw) / float(fw), float(bh) / float(fh)

    interp: dict[int, np.ndarray] = dict(kf_out)
    for si in range(len(kf) - 1):
        k0, k1 = kf[si], kf[si + 1]
        if k1 - k0 <= 1:
            continue
        r0, r1 = kf_out[k0], kf_out[k1]
        g0 = cv2.resize(cv2.cvtColor(np.clip(r0, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
        g1 = cv2.resize(cv2.cvtColor(np.clip(r1, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
        fl_f = cv2.resize(dis.calc(g0, g1, None), (bw, bh), interpolation=cv2.INTER_LINEAR)
        fl_b = cv2.resize(dis.calc(g1, g0, None), (bw, bh), interpolation=cv2.INTER_LINEAR)
        fl_f[:, :, 0] *= sx; fl_f[:, :, 1] *= sy
        fl_b[:, :, 0] *= sx; fl_b[:, :, 1] *= sy
        for kk in range(k0 + 1, k1):
            if kk not in active:
                continue
            t = (kk - k0) / float(k1 - k0)
            w0 = cv2.remap(r0, gx - t * fl_f[:, :, 0], gy - t * fl_f[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w1 = cv2.remap(r1, gx - (1.0 - t) * fl_b[:, :, 0], gy - (1.0 - t) * fl_b[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            interp[kk] = harmonize_inpaint_patch(frames[kk][ry1:ry2, rx1:rx2].astype(np.float32), (1.0 - t) * w0 + t * w1, masks_full[kk][ry1:ry2, rx1:rx2])

    for i in active:
        m_c = masks_full[i][ry1:ry2, rx1:rx2]
        fth = cv2.GaussianBlur((m_c > 0).astype(np.float32), (15, 15), 3.0)
        fth = np.clip(np.maximum(fth, (m_c > 0).astype(np.float32) * 0.94), 0.0, 1.0)
        f3 = fth[:, :, None]
        orig_c = frames[i][ry1:ry2, rx1:rx2].astype(np.float32)
        frames[i][ry1:ry2, rx1:rx2] = np.clip(interp[i] * f3 + orig_c * (1.0 - f3), 0, 255).astype(np.uint8)

    return len(active), used_model
