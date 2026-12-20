"""Shot-level in-scene brand placement removal (shirts, doors, wall signs) with person/hand protection."""

from __future__ import annotations

import gc
import platform
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from vidclean.brand_ocr import (
    brand_span_box,
    build_dark_outline_protect_mask,
    detect_strict_mango_emblems,
    expand_block,
    group_brand_boxes,
    is_brand,
    is_partial_brand_near_yellow,
    ocr_frame,
)
from vidclean.bumper import _inpaint_window_outside_in
from vidclean.encode import build_audio_copy_args, build_video_encode_args
from vidclean.engines.roi_inpaint import harmonize_inpaint_patch
from vidclean.engines.tracked_dual import _BatchedLamaMPS, _MovingProPainterRunner, _round64_clamped, propainter_adaptive_clip
from vidclean.probe import VideoInfo

_IS_MACOS = platform.system() == "Darwin"
_TV_PERSON_MODEL = None
_TV_PERSON_FAILED = False


def _clear_mps() -> None:
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def get_person_mask(bgr: np.ndarray, *, accurate: bool = True) -> np.ndarray:
    """Return uint8 (H, W) foreground person segmentation mask (0..255).

    Uses Apple Vision `VNGeneratePersonSegmentationRequest` on macOS (Neural Engine accelerated,
    0 downloads), with lazy `torchvision` LRASPP MobileNetV3 fallback on Linux/Windows.
    """
    h, w = bgr.shape[:2]
    if _IS_MACOS:
        try:
            import Quartz
            import Vision
            from CoreFoundation import NSData

            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                data = NSData.dataWithBytes_length_(buf.tobytes(), len(buf))
                handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
                req = Vision.VNGeneratePersonSegmentationRequest.alloc().initWithCompletionHandler_(None)
                lvl = (
                    Vision.VNGeneratePersonSegmentationRequestQualityLevelAccurate
                    if accurate
                    else Vision.VNGeneratePersonSegmentationRequestQualityLevelBalanced
                )
                req.setQualityLevel_(lvl)
                ok_r, _ = handler.performRequests_error_([req], None)
                res = req.results()
                if ok_r and res:
                    pb = res[0].pixelBuffer()
                    Quartz.CVPixelBufferLockBaseAddress(pb, 1)
                    try:
                        pw = Quartz.CVPixelBufferGetWidth(pb)
                        ph = Quartz.CVPixelBufferGetHeight(pb)
                        bpr = Quartz.CVPixelBufferGetBytesPerRow(pb)
                        ptr = Quartz.CVPixelBufferGetBaseAddress(pb)
                        arr = np.frombuffer(ptr.as_buffer(ph * bpr), dtype=np.uint8).reshape(ph, bpr)[:, :pw].copy()
                    finally:
                        Quartz.CVPixelBufferUnlockBaseAddress(pb, 1)
                    return cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
        except Exception:
            pass

    # Non-macOS fallback (lazy torchvision LRASPP MobileNetV3, COCO class 15 = person)
    global _TV_PERSON_MODEL, _TV_PERSON_FAILED
    if _TV_PERSON_FAILED:
        return np.zeros((h, w), dtype=np.uint8)
    try:
        import torch
        from torchvision.models.segmentation import LRASPP_MobileNet_V3_Large_Weights, lraspp_mobilenet_v3_large

        if _TV_PERSON_MODEL is None:
            weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT
            dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            _TV_PERSON_MODEL = lraspp_mobilenet_v3_large(weights=weights).to(dev).eval()
        dev = next(_TV_PERSON_MODEL.parameters()).device
        scale = min(1.0, 520.0 / float(max(h, w)))
        sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        rgb = cv2.cvtColor(cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        t = torch.from_numpy(((rgb - mean) / std).transpose(2, 0, 1))[None].to(dev)
        with torch.inference_mode():
            out = _TV_PERSON_MODEL(t)["out"][0].argmax(0).cpu().numpy()
        pm = (out == 15).astype(np.uint8) * 255
        return cv2.resize(pm, (w, h), interpolation=cv2.INTER_NEAREST)
    except Exception:
        _TV_PERSON_FAILED = True
        return np.zeros((h, w), dtype=np.uint8)


def get_face_skin_mask(bgr: np.ndarray, person_mask: np.ndarray | None = None) -> np.ndarray:
    """Protect human face, neck, and skin (hands/arms) WITHOUT protecting shirt fabric or pink doors."""
    h, w = bgr.shape[:2]
    pm = person_mask if person_mask is not None else get_person_mask(bgr, accurate=False)
    pm_bin = pm > 127
    if not np.any(pm_bin):
        return np.zeros((h, w), dtype=np.uint8)

    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y_ch, cr, cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hh, hs = hsv[:, :, 0], hsv[:, :, 1]
    # Exclude saturated yellow-orange/green brand logos AND magenta/pink doors from skin heuristic
    not_logo_or_pink = ~(((hh >= 12) & (hh <= 85) & (hs > 95)) | ((hh >= 152) & (hs > 55)))
    skin = (cr >= 135) & (cr <= 173) & (cb >= 77) & (cb <= 127) & (y_ch > 55) & pm_bin & not_logo_or_pink
    prot = skin.astype(np.uint8) * 255

    if _IS_MACOS:
        try:
            import Vision
            from CoreFoundation import NSData

            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                data = NSData.dataWithBytes_length_(buf.tobytes(), len(buf))
                handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
                req = Vision.VNDetectFaceRectanglesRequest.alloc().initWithCompletionHandler_(None)
                ok_r, _ = handler.performRequests_error_([req], None)
                if ok_r and req.results():
                    for face in req.results():
                        bb = face.boundingBox()
                        fx1 = int(round(bb.origin.x * w))
                        fy1 = int(round((1.0 - bb.origin.y - bb.size.height) * h))
                        fx2 = int(round((bb.origin.x + bb.size.width) * w))
                        fy2 = int(round((1.0 - bb.origin.y) * h))
                        pw = int(round(0.15 * max(8, fx2 - fx1)))
                        ph = int(round(0.15 * max(8, fy2 - fy1)))
                        prot[max(0, fy1 - ph) : min(h, fy2 + ph), max(0, fx1 - pw) : min(w, fx2 + pw)] = 255
        except Exception:
            pass

    if np.any(prot):
        prot = cv2.dilate(prot, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return prot


def decide_prop_protect_mask(
    frame_bgr: np.ndarray,
    prop_box: tuple[int, int, int, int],
    person_mask: np.ndarray,
    non_brand_boxes: list[tuple[int, int, int, int]] | None = None,
) -> tuple[np.ndarray, str]:
    """Apply background-vs-clothing foreground protection rule + subtitle protection.

    - Rule 1 (Background / Object prop — wall sign, pink door): overlap < 0.72 OR area > 2.5% ->
      subtract dilated full person mask (protects heads, hair, hands grabbing doorknobs).
    - Rule 2 (On-clothing prop — shirt pocket badge): overlap >= 0.72 AND area <= 2.5% ->
      subtract ONLY face/skin mask so shirt fabric can be cleanly inpainted.
    """
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [max(0, int(v)) for v in prop_box]
    x2, y2 = min(w, x2), min(h, y2)
    area_frac = float(max(0, x2 - x1) * max(0, y2 - y1)) / float(max(1, w * h))
    roi_pm = person_mask[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else np.zeros((1, 1), dtype=np.uint8)
    person_overlap = float(np.mean(roi_pm > 127))

    if person_overlap >= 0.72 and area_frac <= 0.025:
        rule = "clothing"
        # Protect actual detected faces/heads ONLY (YCrCb skin heuristic false-positives on pink doors & warm badges)
        prot = np.zeros((h, w), dtype=np.uint8)
        if _IS_MACOS:
            try:
                import Vision
                from CoreFoundation import NSData

                ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    data = NSData.dataWithBytes_length_(buf.tobytes(), len(buf))
                    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
                    req = Vision.VNDetectFaceRectanglesRequest.alloc().initWithCompletionHandler_(None)
                    ok_r, _ = handler.performRequests_error_([req], None)
                    if ok_r and req.results():
                        for face in req.results():
                            bb = face.boundingBox()
                            fx1 = int(round(bb.origin.x * w))
                            fy1 = int(round((1.0 - bb.origin.y - bb.size.height) * h))
                            fx2 = int(round((bb.origin.x + bb.size.width) * w))
                            fy2 = int(round((1.0 - bb.origin.y) * h))
                            pw = int(round(0.18 * max(8, fx2 - fx1)))
                            ph = int(round(0.18 * max(8, fy2 - fy1)))
                            prot[max(0, fy1 - ph) : min(h, fy2 + ph), max(0, fx1 - pw) : min(w, fx2 + pw)] = 255
            except Exception:
                pass
    else:
        rule = "background"
        prot = cv2.dilate((person_mask > 127).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    if non_brand_boxes:
        sub_prot = build_dark_outline_protect_mask(frame_bgr, non_brand_boxes, solid_rect=True)
        if np.any(sub_prot):
            prot = np.maximum(prot, sub_prot)
    return prot, rule


def detect_shots(video_path: Path, *, diff_thresh: float = 16.0, min_shot_len: int = 10) -> list[tuple[int, int]]:
    """Fast FFmpeg 160x90 shot-cut partitioning returning inclusive-exclusive (start_f, end_f) spans."""
    proc = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-i", str(video_path),
            "-vf", "scale=160:90", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None
    fb = 160 * 90 * 3
    cuts = [0]
    prev = None
    prev_h = None
    idx = 0
    while True:
        buf = proc.stdout.read(fb)
        if len(buf) < fb:
            break
        sm_u8 = np.frombuffer(buf, dtype=np.uint8).reshape(90, 160, 3)
        sm = sm_u8.astype(np.float32)
        g_u8 = cv2.cvtColor(sm_u8, cv2.COLOR_BGR2GRAY)
        cur_h = cv2.normalize(cv2.calcHist([g_u8], [0], None, [32], [0, 256]), None).flatten()
        if prev is not None and prev_h is not None:
            diff = float(np.mean(np.abs(sm - prev)))
            corr = float(cv2.compareHist(prev_h, cur_h, cv2.HISTCMP_CORREL))
            if diff > diff_thresh or (diff > 11.0 and corr < 0.85):
                if idx - cuts[-1] >= min_shot_len:
                    cuts.append(idx)
        prev = sm
        prev_h = cur_h
        idx += 1
    proc.wait()
    if idx <= 0:
        return []
    cuts.append(idx)
    return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]


def _detect_props_in_frame(
    frame_bgr: np.ndarray,
    *,
    top_ignore_y: int,
    templates: list[np.ndarray] | None = None,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """Return (brand_prop_boxes, non_brand_ocr_boxes) for a single frame."""
    h, w = frame_bgr.shape[:2]
    hits = ocr_frame(frame_bgr, max_side=1280)
    raw_b = group_brand_boxes(hits)
    partial_b = [
        box
        for txt, _, box in hits
        if not is_brand(txt) and is_partial_brand_near_yellow(frame_bgr, txt, box)
    ]
    non_b = [
        box
        for txt, _, box in hits
        if not is_brand(txt) and not is_partial_brand_near_yellow(frame_bgr, txt, box)
    ]

    prop_boxes: list[tuple[int, int, int, int]] = []
    for b in raw_b + partial_b:
        if b[3] <= top_ignore_y:
            continue
        prop_boxes.append(expand_block(frame_bgr, b))

    for emb in detect_strict_mango_emblems(frame_bgr, templates=templates):
        if emb[3] <= top_ignore_y:
            continue
        prop_boxes.append(emb)

    # Split small (on-shirt badge) vs large (wall/door sign) so small badges never merge into background tracks!
    area_lim = 0.025 * float(w * h)
    small_boxes = [b for b in prop_boxes if (b[2] - b[0]) * (b[3] - b[1]) <= area_lim]
    large_boxes = [b for b in prop_boxes if (b[2] - b[0]) * (b[3] - b[1]) > area_lim]
    merged_large = _merge_overlapping_boxes(large_boxes, pad=4, w=w, h=h)
    merged_small = _merge_overlapping_boxes(small_boxes, pad=4, w=w, h=h)
    return merged_large + merged_small, non_b


def _merge_overlapping_boxes(
    boxes: list[tuple[int, int, int, int]],
    *,
    pad: int = 4,
    w: int = 1920,
    h: int = 1080,
) -> list[tuple[int, int, int, int]]:
    if len(boxes) <= 1:
        return boxes
    cur = [tuple(int(v) for v in b) for b in boxes]
    changed = True
    while changed:
        changed = False
        nxt: list[tuple[int, int, int, int]] = []
        used = [False] * len(cur)
        for i in range(len(cur)):
            if used[i]:
                continue
            x1, y1, x2, y2 = cur[i]
            used[i] = True
            inner_chg = True
            while inner_chg:
                inner_chg = False
                for j in range(len(cur)):
                    if used[j]:
                        continue
                    bx1, by1, bx2, by2 = cur[j]
                    if min(x2 + pad, bx2 + pad) > max(x1 - pad, bx1 - pad) and min(y2 + pad, by2 + pad) > max(y1 - pad, by1 - pad):
                        nx1, ny1 = min(x1, bx1), min(y1, by1)
                        nx2, ny2 = max(x2, bx2), max(y2, by2)
                        a_sum = max(1, (x2 - x1) * (y2 - y1) + (bx2 - bx1) * (by2 - by1))
                        a_uni = (nx2 - nx1) * (ny2 - ny1)
                        if a_uni > 1.8 * a_sum:
                            continue
                        x1, y1, x2, y2 = nx1, ny1, nx2, ny2
                        used[j] = True
                        inner_chg = True
                        changed = True
            nxt.append((max(0, x1), max(0, y1), min(w, x2), min(h, y2)))
        cur = nxt
    return cur


def discover_prop_shots(
    video_path: Path,
    shots: list[tuple[int, int]],
    *,
    top_ignore_frac: float = 0.10,
    templates: list[np.ndarray] | None = None,
) -> list[tuple[int, int]]:
    """Sample 3+ frames per shot (18%, 50%, 82%, plus every 45f for long shots) to flag prop shots."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    top_ignore_y = int(round(h * top_ignore_frac))
    flagged: list[tuple[int, int]] = []
    for a, b in shots:
        L = b - a
        if L <= 0:
            continue
        picks = sorted(set([a + int(L * 0.18), a + int(L * 0.50), a + int(L * 0.82)]))
        if L > 120:
            picks = sorted(set(picks + list(range(a + 20, b, 45))))
        hit = False
        for fidx in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(b - 1, max(a, fidx)))
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            boxes, _ = _detect_props_in_frame(fr, top_ignore_y=top_ignore_y, templates=templates)
            if boxes:
                hit = True
                break
        if hit:
            flagged.append((a, b))
    cap.release()
    return flagged


def _build_tracks_for_shot(
    frames: list[np.ndarray],
    *,
    top_ignore_y: int,
    templates: list[np.ndarray] | None = None,
    anchor_step: int = 5,
) -> tuple[list[dict[int, tuple[int, int, int, int]]], dict[int, list[tuple[int, int, int, int]]]]:
    """Run anchor detection every `anchor_step` frames and bidirectionally track each prop cluster."""
    n = len(frames)
    h, w = frames[0].shape[:2]
    picks = sorted(set(list(range(0, n, anchor_step)) + [n - 1]))
    anchors: dict[int, list[tuple[int, int, int, int]]] = {}
    non_brands: dict[int, list[tuple[int, int, int, int]]] = {}
    for k in picks:
        bs, nb = _detect_props_in_frame(frames[k], top_ignore_y=top_ignore_y, templates=templates)
        if bs:
            anchors[k] = bs
        non_brands[k] = nb

    if not anchors:
        return [], non_brands

    # Group anchor boxes into spatial tracks via IoU / proximity
    tracks_obs: list[dict[int, tuple[int, int, int, int]]] = []
    for k in sorted(anchors):
        for box in anchors[k]:
            cx, cy = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
            best_ti = None
            best_d = 1e9
            for ti, tr in enumerate(tracks_obs):
                last_k = max(tr)
                lb = tr[last_k]
                lcx, lcy = (lb[0] + lb[2]) * 0.5, (lb[1] + lb[3]) * 0.5
                lw, lh = max(24, lb[2] - lb[0]), max(24, lb[3] - lb[1])
                dist = ((cx - lcx) ** 2 + (cy - lcy) ** 2) ** 0.5
                if dist < max(lw, lh) * 1.15 and dist < best_d:
                    best_d = dist
                    best_ti = ti
            if best_ti is not None:
                tracks_obs[best_ti][k] = box
            else:
                tracks_obs.append({k: box})

    # Bidirectional propagation (template match on padded surrounding patch ±28px, linear interp fallback)
    grays = [cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) for fr in frames]
    full_tracks: list[dict[int, tuple[int, int, int, int]]] = []
    for tr in tracks_obs:
        filled: dict[int, tuple[int, int, int, int]] = dict(tr)
        obs_keys = sorted(tr)

        def _propagate(src_k: int, dst_k: int) -> None:
            bx1, by1, bx2, by2 = filled[src_k]
            # Use padded patch so occluded logo interior still locks onto door/wall frame
            px = max(12, min(48, int(round(0.20 * (bx2 - bx1)))))
            py = max(12, min(48, int(round(0.20 * (by2 - by1)))))
            tx1, ty1 = max(0, bx1 - px), max(0, by1 - py)
            tx2, ty2 = min(w, bx2 + px), min(h, by2 + py)
            tw, th = tx2 - tx1, ty2 - ty1
            if tw < 16 or th < 16:
                filled[dst_k] = filled[src_k]
                return
            tmpl = grays[src_k][ty1:ty2, tx1:tx2]
            sx1, sy1 = max(0, tx1 - 28), max(0, ty1 - 28)
            sx2, sy2 = min(w, tx2 + 28), min(h, ty2 + 28)
            if sx2 - sx1 >= tw and sy2 - sy1 >= th:
                res = cv2.matchTemplate(grays[dst_k][sy1:sy2, sx1:sx2], tmpl, cv2.TM_CCOEFF_NORMED)
                _, mv, _, ml = cv2.minMaxLoc(res)
                if mv >= 0.55:
                    dx = (sx1 + ml[0]) - tx1
                    dy = (sy1 + ml[1]) - ty1
                    filled[dst_k] = (
                        max(0, min(w - 1, bx1 + dx)),
                        max(0, min(h - 1, by1 + dy)),
                        max(1, min(w, bx2 + dx)),
                        max(1, min(h, by2 + dy)),
                    )
                    return
            filled[dst_k] = filled[src_k]

        # Forward and backward from nearest observations across whole shot (handles hand occlusion!)
        for k in range(obs_keys[0] - 1, -1, -1):
            _propagate(k + 1, k)
        for k in range(obs_keys[-1] + 1, n):
            _propagate(k - 1, k)
        for idx_o in range(len(obs_keys) - 1):
            a_k, b_k = obs_keys[idx_o], obs_keys[idx_o + 1]
            ba, bb = tr[a_k], tr[b_k]
            span = float(max(1, b_k - a_k))
            for k in range(a_k + 1, b_k):
                t = (k - a_k) / span
                filled[k] = (
                    int(round(ba[0] * (1 - t) + bb[0] * t)),
                    int(round(ba[1] * (1 - t) + bb[1] * t)),
                    int(round(ba[2] * (1 - t) + bb[2] * t)),
                    int(round(ba[3] * (1 - t) + bb[3] * t)),
                )
        full_tracks.append(filled)
    return full_tracks, non_brands


def _build_tight_prop_mask(
    frame_bgr: np.ndarray,
    box: tuple[int, int, int, int],
) -> np.ndarray:
    """Build tight pixel mask for mango body + green leaf + play triangle + high-contrast brand text."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [max(0, int(v)) for v in box]
    x2, y2 = min(w, x2), min(h, y2)
    mask = np.zeros((h, w), dtype=np.uint8)
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return mask

    crop = frame_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ch, cs, cv_ = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Mango body + leaf + warm 3D gold/brown text
    mango = (ch >= 10) & (ch <= 38) & (cs > 95) & (cv_ > 75)
    leaf = (ch >= 30) & (ch <= 85) & (cs > 45) & (cv_ > 35)
    logo_u8 = (mango | leaf).astype(np.uint8) * 255
    # Fill enclosed white play-triangle inside mango body
    cnts, _ = cv2.findContours(cv2.morphologyEx(logo_u8, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled_logo = np.zeros_like(logo_u8)
    for c in cnts:
        if cv2.contourArea(c) >= 16:
            cv2.drawContours(filled_logo, [c], -1, 255, cv2.FILLED)

    # High-contrast lettering / 3D drop shadows inside the brand box
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Border median estimates background wall/door/shirt luminance cleanly
    b_pix = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_med = float(np.median(b_pix)) if b_pix.size else float(np.median(gray))
    text_m = (np.abs(gray - bg_med) > 22.0) | (cs > 65) | (cv_ < 115)
    # If box is on white shirt (bg_med > 165), avoid masking plain shirt folds
    if bg_med > 165.0:
        text_m = (np.abs(gray - bg_med) > 28.0) | (cs > 75) | (cv_ < 120)

    comb = np.maximum(filled_logo, text_m.astype(np.uint8) * 255)
    comb = cv2.morphologyEx(comb, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    comb = cv2.dilate(comb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    mask[y1:y2, x1:x2] = comb
    return mask


def _inpaint_prop_track(
    pp: _MovingProPainterRunner,
    frames: list[np.ndarray],
    track_boxes: dict[int, tuple[int, int, int, int]],
    person_masks: list[np.ndarray],
    non_brands: dict[int, list[tuple[int, int, int, int]]],
) -> tuple[int, str]:
    """Inpaint a single prop track across all frames of one shot with foreground protection."""
    n = len(frames)
    h, w = frames[0].shape[:2]
    all_b = list(track_boxes.values())
    if not all_b:
        return 0, "none"

    pad = 48
    rx1 = max(0, ((min(b[0] for b in all_b) - pad) // 8) * 8)
    ry1 = max(0, ((min(b[1] for b in all_b) - pad) // 8) * 8)
    rx2 = min((w // 8) * 8, ((max(b[2] for b in all_b) + pad + 7) // 8) * 8)
    ry2 = min((h // 8) * 8, ((max(b[3] for b in all_b) + pad + 7) // 8) * 8)
    bw, bh = max(64, rx2 - rx1), max(64, ry2 - ry1)
    if rx1 + bw > w:
        rx1 = max(0, w - bw)
    if ry1 + bh > h:
        ry1 = max(0, h - bh)

    masks_full: list[np.ndarray] = []
    prots_crop: list[np.ndarray] = []
    rule_used = "background"
    for i in range(n):
        box = track_boxes.get(i)
        if box is None:
            masks_full.append(np.zeros((bh, bw), dtype=np.uint8))
            prots_crop.append(np.zeros((bh, bw), dtype=np.uint8))
            continue
        nearest_nb = non_brands.get(min(non_brands, key=lambda k: abs(k - i)), []) if non_brands else []
        m_full = _build_tight_prop_mask(frames[i], box)
        prot_full, rule = decide_prop_protect_mask(frames[i], box, person_masks[i], nearest_nb)
        if rule == "clothing":
            rule_used = "clothing"
        m_crop = m_full[ry1 : ry1 + bh, rx1 : rx1 + bw]
        p_crop = prot_full[ry1 : ry1 + bh, rx1 : rx1 + bw]
        if np.any(p_crop):
            m_crop = m_crop.copy()
            m_crop[p_crop > 0] = 0
        masks_full.append(m_crop)
        prots_crop.append(p_crop)

    if not any(np.any(m) for m in masks_full):
        return 0, rule_used

    roi = (rx1, ry1, rx1 + bw, ry1 + bh)
    if n >= 2:
        # Preserve exact protected pixels during blending
        orig_crops = [fr[ry1 : ry1 + bh, rx1 : rx1 + bw].copy() for fr in frames]
        dw = max(128, min(384, ((int(round(bw * 0.65)) + 7) // 8) * 8))
        dh = max(128, min(208, ((int(round(bh * 0.65)) + 7) // 8) * 8))
        if dw > bw:
            dw = max(64, (bw // 8) * 8)
        if dh > bh:
            dh = max(64, (bh // 8) * 8)

        if n > 16:
            rep_list = propainter_adaptive_clip(
                pp,
                orig_crops,
                masks_full,
                max_w=dw,
                max_h=dh,
                scale=1.0,
                base_step=(3 if n > 30 else 2),
                max_kf_chunk=18,
                raft_iters=4,
                neighbor_len=8,
                neighbor_stride=8,
                ref_stride=12,
            )
            for i in range(n):
                m_u8 = masks_full[i]
                if not np.any(m_u8):
                    continue
                fth = cv2.GaussianBlur((m_u8 > 0).astype(np.float32), (11, 11), 2.5)
                fth = np.clip(np.maximum(fth, (m_u8 > 0).astype(np.float32) * 0.92), 0.0, 1.0)
                if np.any(prots_crop[i]):
                    fth = np.where(prots_crop[i] > 0, 0.0, fth)
                f3 = fth[:, :, None]
                orig_f = orig_crops[i].astype(np.float32)
                frames[i][ry1 : ry1 + bh, rx1 : rx1 + bw] = np.clip(rep_list[i] * f3 + orig_f * (1.0 - f3), 0, 255).astype(np.uint8)
        else:
            _inpaint_window_outside_in(pp, frames, masks_full, roi, max_chunk=18)
            for i in range(n):
                if np.any(prots_crop[i]):
                    pm_c = prots_crop[i] > 0
                    frames[i][ry1 : ry1 + bh, rx1 : rx1 + bw][pm_c] = orig_crops[i][pm_c]
    else:
        lama = _BatchedLamaMPS(target_hw=(_round64_clamped(bh * 0.7, 512), _round64_clamped(bw * 0.7, 640)))
        orig_c = frames[0][ry1 : ry1 + bh, rx1 : rx1 + bw]
        rep_c = lama.inpaint_batch([orig_c], (masks_full[0] > 0).astype(np.float32), max_subbatch=1)[0]
        rep_h = harmonize_inpaint_patch(orig_c.astype(np.float32), rep_c.astype(np.float32), masks_full[0])
        fth = cv2.GaussianBlur((masks_full[0] > 0).astype(np.float32), (11, 11), 2.5)
        if np.any(prots_crop[0]):
            fth = np.where(prots_crop[0] > 0, 0.0, fth)
        frames[0][ry1 : ry1 + bh, rx1 : rx1 + bw] = np.clip(
            rep_h * fth[:, :, None] + orig_c.astype(np.float32) * (1.0 - fth[:, :, None]), 0, 255
        ).astype(np.uint8)
        del lama
        _clear_mps()

    return sum(1 for m in masks_full if np.any(m)), rule_used


def _stream_replace_props(clean_path: Path, info: VideoInfo, patched: dict[int, np.ndarray], tmp_path: Path) -> None:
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
    assert dec.stdout is not None and enc.stdin is not None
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
        raise RuntimeError(f"ffmpeg prop rewrite failed: dec={dec.returncode}, enc={enc.returncode}")


def remove_inscene_props(
    clean_path: Path,
    info: VideoInfo,
    work_dir: Path,
    *,
    templates: list[np.ndarray] | None = None,
    top_ignore_frac: float = 0.10,
) -> dict:
    """Discover and temporally remove in-scene brand props (shirts, doors, wall signs) atomically."""
    t0 = time.time()
    shots = detect_shots(clean_path)
    if not shots:
        return {"shots_total": 0, "prop_shots": 0, "patched_frames": 0, "elapsed_s": 0.0}
    flagged = discover_prop_shots(clean_path, shots, top_ignore_frac=top_ignore_frac, templates=templates)
    print(f"[vidclean:prop] Scanned {len(shots)} shot(s) -> {len(flagged)} prop shot(s) flagged ({time.time() - t0:.1f}s)")
    if not flagged:
        return {"shots_total": len(shots), "prop_shots": 0, "patched_frames": 0, "elapsed_s": round(time.time() - t0, 2)}

    top_ignore_y = int(round(info.height * top_ignore_frac))
    pp = _MovingProPainterRunner()
    cap = cv2.VideoCapture(str(clean_path))
    patched: dict[int, np.ndarray] = {}
    shot_summaries: list[dict] = []

    for si, (a, b) in enumerate(flagged):
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        frames: list[np.ndarray] = []
        for _ in range(b - a):
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            frames.append(fr)
        if not frames:
            continue
        tracks, non_brands = _build_tracks_for_shot(frames, top_ignore_y=top_ignore_y, templates=templates)
        if not tracks:
            continue
        person_masks = [get_person_mask(fr, accurate=False) for fr in frames]
        rules: list[str] = []
        n_pf = 0
        for tr in tracks:
            cnt, rule = _inpaint_prop_track(pp, frames, tr, person_masks, non_brands)
            if cnt > 0:
                n_pf = max(n_pf, cnt)
                rules.append(rule)
        # Fast Pass-2 clothing re-check on shot midpoint (catches small shirt badges inside triple-threat wall shots!)
        mid_i = len(frames) // 2
        rem_embs = detect_strict_mango_emblems(frames[mid_i])
        area_lim = 0.025 * float(info.width * info.height)
        small_rem = [
            b
            for b in rem_embs
            if b[3] > top_ignore_y
            and (b[2] - b[0]) * (b[3] - b[1]) <= area_lim
            and float(np.mean(person_masks[mid_i][b[1] : b[3], b[0] : b[2]] > 127)) >= 0.72
        ]
        if small_rem:
            tracks_c, _ = _build_tracks_for_shot(frames, top_ignore_y=top_ignore_y, templates=templates, anchor_step=max(5, len(frames) // 6))
            for tr_c in tracks_c:
                # Keep only small clothing tracks matching remaining badges
                sample_b = tr_c.get(mid_i) or next(iter(tr_c.values()))
                if (sample_b[2] - sample_b[0]) * (sample_b[3] - sample_b[1]) > area_lim:
                    continue
                cnt_c, rule_c = _inpaint_prop_track(pp, frames, tr_c, person_masks, non_brands)
                if cnt_c > 0:
                    n_pf = max(n_pf, cnt_c)
                    rules.append(rule_c)
        if n_pf > 0:
            for i, fr in enumerate(frames):
                patched[a + i] = fr
            shot_summaries.append({"start": a, "end": a + len(frames), "tracks": len(tracks), "rules": sorted(set(rules))})
            print(f"  - prop shot {si + 1}/{len(flagged)} f={a}..{b} ({len(frames)}f): {len(tracks)} track(s), rules={sorted(set(rules))}")
    cap.release()
    del pp
    _clear_mps()

    if not patched:
        return {"shots_total": len(shots), "prop_shots": len(flagged), "patched_frames": 0, "elapsed_s": round(time.time() - t0, 2)}

    tmp = work_dir / f"{clean_path.stem}.prop_tmp.mp4"
    _stream_replace_props(clean_path, info, patched, tmp)
    tmp.replace(clean_path)
    elapsed = round(time.time() - t0, 2)
    print(f"[vidclean:prop] Cleaned {len(patched)} frame(s) across {len(shot_summaries)} shot(s) in {elapsed:.1f}s")
    return {
        "shots_total": len(shots),
        "prop_shots": len(shot_summaries),
        "patched_frames": len(patched),
        "shots": shot_summaries,
        "elapsed_s": elapsed,
    }
