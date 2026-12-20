"""Shot-level in-scene brand placement removal (shirts, doors, wall signs) with person/hand protection."""

from __future__ import annotations

import gc
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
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
from vidclean.encode import build_audio_copy_args, build_decode_vf, build_encode_vf, build_video_encode_args
from vidclean.engines.roi_inpaint import harmonize_inpaint_patch
from vidclean.engines.tracked_dual import _BatchedLamaMPS, _round64_clamped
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


def _get_face_hair_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Protect Apple Vision detected faces expanded +28% top (hair) and +14% sides/bottom."""
    h, w = frame_bgr.shape[:2]
    prot = np.zeros((h, w), dtype=np.uint8)
    if not _IS_MACOS:
        return prot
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
                    fw = max(8, fx2 - fx1)
                    fh = max(8, fy2 - fy1)
                    px = int(round(0.14 * fw))
                    pt = int(round(0.28 * fh))
                    pb = int(round(0.14 * fh))
                    prot[max(0, fy1 - pt) : min(h, fy2 + pb), max(0, fx1 - px) : min(w, fx2 + px)] = 255
    except Exception:
        pass
    return prot


def _get_true_hand_skin_mask(frame_bgr: np.ndarray, person_mask: np.ndarray) -> np.ndarray:
    """Razor-tight hand/skin mask using RGB+Hue physics rejecting pink/magenta doors (B>=G-6) and yellow logos."""
    pm_bin = person_mask > 127
    if not np.any(pm_bin):
        return np.zeros(frame_bgr.shape[:2], dtype=np.uint8)
    b_c = frame_bgr[:, :, 0].astype(np.int16)
    g_c = frame_bgr[:, :, 1].astype(np.int16)
    r_c = frame_bgr[:, :, 2].astype(np.int16)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hh, hs, hv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    skin = (
        pm_bin
        & (r_c - g_c >= 12)
        & (g_c - b_c >= 14)
        & (hh >= 9)
        & (hh <= 17)
        & (hs >= 30)
        & (hs <= 130)
        & (hv > 55)
    ).astype(np.uint8) * 255
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(skin)
    out = np.zeros_like(skin)
    for idx in range(1, n_cc):
        if stats[idx, cv2.CC_STAT_AREA] >= 2500:
            out[lbl == idx] = 255
    return out


def decide_prop_protect_mask(
    frame_bgr: np.ndarray,
    prop_box: tuple[int, int, int, int],
    person_mask: np.ndarray,
    non_brand_boxes: list[tuple[int, int, int, int]] | None = None,
) -> tuple[np.ndarray, str]:
    """Apply pink-door, clothing, and background foreground protection rules + subtitle protection.

    - Rule 1 (Pink-door prop): pink_frac >= 0.20 inside prop_box ->
      protect face/hair + razor-tight true hand skin (never zero out pink door panel!).
    - Rule 2 (On-clothing prop — shirt pocket badge): overlap >= 0.72 AND area <= 2.5% ->
      subtract ONLY face/hair mask so shirt fabric can be cleanly inpainted.
    - Rule 3 (Background wall signs): subtract dilated full person mask (protects heads, hair, hands).
    """
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [max(0, int(v)) for v in prop_box]
    x2, y2 = min(w, x2), min(h, y2)
    area_frac = float(max(0, x2 - x1) * max(0, y2 - y1)) / float(max(1, w * h))
    roi_pm = person_mask[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else np.zeros((1, 1), dtype=np.uint8)
    person_overlap = float(np.mean(roi_pm > 127))

    pink_frac = 0.0
    if x2 > x1 and y2 > y1:
        roi_hsv = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        rh, rs, rv = roi_hsv[:, :, 0], roi_hsv[:, :, 1], roi_hsv[:, :, 2]
        pink_frac = float(np.mean((((rh >= 152) | (rh <= 8)) & (rs >= 35) & (rv >= 75))))

    if pink_frac >= 0.20:
        rule = "pink_door"
        hand_skin = _get_true_hand_skin_mask(frame_bgr, person_mask)
        if np.any(hand_skin):
            hand_skin = cv2.dilate(hand_skin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        prot = hand_skin
    elif person_overlap >= 0.72 and area_frac <= 0.025:
        rule = "clothing"
        prot = _get_face_hair_mask(frame_bgr)
    else:
        rule = "background"
        prot = cv2.dilate((person_mask > 127).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    if non_brand_boxes:
        eff_nb = non_brand_boxes
        if rule in ("pink_door", "clothing"):
            # Never let a garbled OCR misread of the brand URL inside prop_box self-protect as a subtitle!
            eff_nb = [
                (bx1, by1, bx2, by2)
                for bx1, by1, bx2, by2 in non_brand_boxes
                if (by1 >= int(0.76 * h) or by2 <= int(0.16 * h))
                or (min(bx2, x2) <= max(bx1, x1) or min(by2, y2) <= max(by1, y1))
            ]
        if eff_nb:
            sub_prot = build_dark_outline_protect_mask(frame_bgr, eff_nb, solid_rect=True)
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


def _compute_shot_person_masks(frames: list[np.ndarray], *, step: int = 2) -> list[np.ndarray]:
    """Compute Apple Vision person masks on strided frames in parallel and fill intermediates."""
    n = len(frames)
    if n == 0:
        return []
    eff_step = max(1, int(step))
    picks = sorted(set(list(range(0, n, eff_step)) + [n - 1]))
    results: dict[int, np.ndarray] = {}
    with ThreadPoolExecutor(max_workers=min(6, len(picks))) as ex:
        futs = {k: ex.submit(get_person_mask, frames[k], accurate=False) for k in picks}
        for k, fut in futs.items():
            results[k] = fut.result()
    out: list[np.ndarray] = []
    for i in range(n):
        if i in results:
            out.append(results[i])
        else:
            nearest = min(picks, key=lambda k: abs(k - i))
            out.append(results[nearest])
    return out


def _build_tracks_for_shot(
    frames: list[np.ndarray],
    *,
    top_ignore_y: int,
    templates: list[np.ndarray] | None = None,
    anchor_step: int = 5,
) -> tuple[list[dict[int, tuple[int, int, int, int]]], dict[int, list[tuple[int, int, int, int]]]]:
    """Run anchor detection every `anchor_step` frames (parallelized Vision) and bidirectionally track each prop."""
    n = len(frames)
    h, w = frames[0].shape[:2]
    picks = sorted(set(list(range(0, n, anchor_step)) + [n - 1]))
    anchors: dict[int, list[tuple[int, int, int, int]]] = {}
    non_brands: dict[int, list[tuple[int, int, int, int]]] = {}
    with ThreadPoolExecutor(max_workers=min(6, len(picks))) as ex:
        futs = {
            k: ex.submit(_detect_props_in_frame, frames[k], top_ignore_y=top_ignore_y, templates=templates)
            for k in picks
        }
        for k in picks:
            bs, nb = futs[k].result()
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
    bh_pix = np.concatenate([ch[0, :], ch[-1, :], ch[:, 0], ch[:, -1]])
    bs_pix = np.concatenate([cs[0, :], cs[-1, :], cs[:, 0], cs[:, -1]])
    bv_pix = np.concatenate([cv_[0, :], cv_[-1, :], cv_[:, 0], cv_[:, -1]])
    pink_frac_border = float(np.mean((((bh_pix >= 152) | (bh_pix <= 8)) & (bs_pix >= 35) & (bv_pix >= 75)))) if bh_pix.size else 0.0

    if pink_frac_border >= 0.25:
        text_m = (np.abs(gray - bg_med) > 14.0) | ((ch >= 10) & (ch <= 85) & (cs > 45)) | (cv_ < 135)
        comb = np.maximum(filled_logo, text_m.astype(np.uint8) * 255)
        comb = cv2.morphologyEx(comb, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        hull_cnts, _ = cv2.findContours(comb, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull_m = np.zeros_like(comb)
        for hc in hull_cnts:
            if cv2.contourArea(hc) >= 24:
                cv2.drawContours(hull_m, [cv2.convexHull(hc)], -1, 255, cv2.FILLED)
        comb = cv2.dilate(hull_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        mask[y1:y2, x1:x2] = comb
        return mask
    elif bg_med > 165.0:
        # If box is on white shirt (bg_med > 165), avoid masking plain shirt folds
        text_m = (np.abs(gray - bg_med) > 28.0) | (cs > 75) | (cv_ < 120)
        dil_k = (13, 13)
    else:
        text_m = (np.abs(gray - bg_med) > 22.0) | (cs > 65) | (cv_ < 115)
        dil_k = (13, 13)

    comb = np.maximum(filled_logo, text_m.astype(np.uint8) * 255)
    comb = cv2.morphologyEx(comb, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    comb = cv2.dilate(comb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, dil_k))
    mask[y1:y2, x1:x2] = comb
    return mask


def _inpaint_prop_track(
    lama: _BatchedLamaMPS,
    frames: list[np.ndarray],
    track_boxes: dict[int, tuple[int, int, int, int]],
    person_masks: list[np.ndarray],
    non_brands: dict[int, list[tuple[int, int, int, int]]],
) -> tuple[int, str]:
    """Inpaint a single prop track across one shot via LaMa keyframes + 0.5x DIS flow + border-gated EMA."""
    n = len(frames)
    h, w = frames[0].shape[:2]
    all_b = list(track_boxes.values())
    if not all_b:
        return 0, "none"

    pad = 48
    pad_bottom = 96
    rx1 = max(0, ((min(b[0] for b in all_b) - pad) // 8) * 8)
    ry1 = max(0, ((min(b[1] for b in all_b) - pad) // 8) * 8)
    rx2 = min((w // 8) * 8, ((max(b[2] for b in all_b) + pad + 7) // 8) * 8)
    ry2 = min((h // 8) * 8, ((max(b[3] for b in all_b) + pad_bottom + 7) // 8) * 8)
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
        prot_full, rule = decide_prop_protect_mask(frames[i], box, person_masks[i], nearest_nb)
        box_eff = box
        if rule == "pink_door":
            ext_y2 = min(ry1 + bh, min(h, box[3] + max(36, int(round(0.42 * (box[3] - box[1]))))))
            box_eff = (box[0], box[1], box[2], ext_y2)
        m_full = _build_tight_prop_mask(frames[i], box_eff)
        if rule in ("clothing", "pink_door"):
            rule_used = rule
        m_crop = m_full[ry1 : ry1 + bh, rx1 : rx1 + bw]
        p_crop = prot_full[ry1 : ry1 + bh, rx1 : rx1 + bw]
        if np.any(p_crop):
            m_crop = m_crop.copy()
            m_crop[p_crop > 0] = 0
        masks_full.append(m_crop)
        prots_crop.append(p_crop)

    active = [i for i in range(n) if np.any(masks_full[i])]
    if not active:
        return 0, rule_used

    # Group active indices into contiguous frame runs so EMA never bleeds across gaps
    runs: list[list[int]] = [[active[0]]]
    for idx_a in active[1:]:
        if idx_a == runs[-1][-1] + 1:
            runs[-1].append(idx_a)
        else:
            runs.append([idx_a])

    # Outer border ring for motion/lighting estimation unaffected by logo interior
    b_px = min(12, max(4, min(bh, bw) // 8))
    border_band = np.zeros((bh, bw), dtype=bool)
    border_band[:b_px, :] = True
    border_band[-b_px:, :] = True
    border_band[:, :b_px] = True
    border_band[:, -b_px:] = True

    scale = min(1.0, 512.0 / float(max(bw, bh)))
    inf_w = min(512, max(64, _round64_clamped(bw * scale, 512)))
    inf_h = min(384, max(64, _round64_clamped(bh * scale, 384)))

    dis: cv2.DISOpticalFlow | None = None
    gx: np.ndarray | None = None
    gy: np.ndarray | None = None

    for run in runs:
        r_len = len(run)
        orig_crops = [frames[fk][ry1 : ry1 + bh, rx1 : rx1 + bw].copy() for fk in run]

        # Adaptive keyframe selection: stride=5 static (mad<2.2), stride=3 motion, cut>14.0, max gap 18
        kf_pos = [0]
        last_kf = 0
        for p in range(1, r_len - 1):
            mad = float(
                np.mean(
                    np.abs(
                        orig_crops[p][border_band].astype(np.float32)
                        - orig_crops[last_kf][border_band].astype(np.float32)
                    )
                )
            )
            step_ok = (p - last_kf >= 5 and mad < 2.2) or (p - last_kf >= 3 and mad >= 2.2)
            if mad > 14.0 or step_ok or (p - last_kf >= 18):
                kf_pos.append(p)
                last_kf = p
        if r_len > 1 and (r_len - 1) not in kf_pos:
            kf_pos.append(r_len - 1)

        kf_crops = [orig_crops[p] for p in kf_pos]
        kf_masks = [(masks_full[run[p]] > 0).astype(np.float32) for p in kf_pos]
        repaired_kf = lama.inpaint_batch(
            kf_crops,
            kf_masks,
            target_hw=(inf_h, inf_w),
            max_subbatch=8,
        )
        harmonized_kf = [
            harmonize_inpaint_patch(orig_crops[p].astype(np.float32), rep_k.astype(np.float32), masks_full[run[p]])
            for p, rep_k in zip(kf_pos, repaired_kf)
        ]

        interp_reps: list[np.ndarray] = [np.empty(0, dtype=np.float32)] * r_len
        for seg_i, k0 in enumerate(kf_pos):
            rep0 = harmonized_kf[seg_i]
            interp_reps[k0] = rep0
            if seg_i == len(kf_pos) - 1:
                continue
            k1 = kf_pos[seg_i + 1]
            rep1 = harmonized_kf[seg_i + 1]
            span = max(1, k1 - k0)
            if span <= 1:
                continue
            kf_mad = float(
                np.mean(
                    np.abs(
                        orig_crops[k1][border_band].astype(np.float32)
                        - orig_crops[k0][border_band].astype(np.float32)
                    )
                )
            )
            if kf_mad < 2.2:
                for kk in range(k0 + 1, k1):
                    w1 = (kk - k0) / float(span)
                    interp_reps[kk] = rep0 * (1.0 - w1) + rep1 * w1
                continue
            if dis is None:
                dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
                gx, gy = np.meshgrid(np.arange(bw, dtype=np.float32), np.arange(bh, dtype=np.float32))
            fw, fh = max(64, bw // 2), max(64, bh // 2)
            g0 = cv2.resize(cv2.cvtColor(np.clip(rep0, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
            g1 = cv2.resize(cv2.cvtColor(np.clip(rep1, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
            fl_f = cv2.resize(dis.calc(g0, g1, None), (bw, bh), interpolation=cv2.INTER_LINEAR)
            fl_b = cv2.resize(dis.calc(g1, g0, None), (bw, bh), interpolation=cv2.INTER_LINEAR)
            sx, sy = float(bw) / float(fw), float(bh) / float(fh)
            fl_f[:, :, 0] *= sx
            fl_f[:, :, 1] *= sy
            fl_b[:, :, 0] *= sx
            fl_b[:, :, 1] *= sy
            assert gx is not None and gy is not None
            for kk in range(k0 + 1, k1):
                w1 = (kk - k0) / float(span)
                w0_img = cv2.remap(
                    rep0,
                    gx - w1 * fl_f[:, :, 0],
                    gy - w1 * fl_f[:, :, 1],
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                w1_img = cv2.remap(
                    rep1,
                    gx - (1.0 - w1) * fl_b[:, :, 0],
                    gy - (1.0 - w1) * fl_b[:, :, 1],
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                blend = (1.0 - w1) * w0_img + w1 * w1_img
                interp_reps[kk] = harmonize_inpaint_patch(orig_crops[kk].astype(np.float32), blend, masks_full[run[kk]])

        prev_raw: np.ndarray | None = None
        prev_ema: np.ndarray | None = None
        for p, fk in enumerate(run):
            cur_raw = orig_crops[p].astype(np.float32)
            rep = interp_reps[p]
            if prev_raw is not None and prev_ema is not None:
                bm = float(np.mean(np.abs(cur_raw[border_band] - prev_raw[border_band])))
                if bm > 22.0:
                    prev_raw = prev_ema = None
                elif bm < 1.8:
                    rep = 0.80 * prev_ema + 0.20 * rep
                elif bm < 4.5:
                    rep = 0.55 * prev_ema + 0.45 * rep
            prev_raw = cur_raw
            prev_ema = rep

            m_u8 = masks_full[fk]
            fth = cv2.GaussianBlur((m_u8 > 0).astype(np.float32), (11, 11), 2.5)
            fth = np.clip(np.maximum(fth, (m_u8 > 0).astype(np.float32) * 0.92), 0.0, 1.0)
            if np.any(prots_crop[fk]):
                fth = np.where(prots_crop[fk] > 0, 0.0, fth)
            f3 = fth[:, :, None]
            frames[fk][ry1 : ry1 + bh, rx1 : rx1 + bw] = np.clip(rep * f3 + cur_raw * (1.0 - f3), 0, 255).astype(np.uint8)

    return len(active), rule_used


def _write_shot_chunk(frames: list[np.ndarray], info: VideoInfo, dst_mp4: Path) -> None:
    """Persist one cleaned prop shot to disk (near-lossless CRF 10, exact BT.709) so RAM stays flat."""
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dst_mp4.with_suffix(".part.mp4")
    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{info.width}x{info.height}", "-r", info.r_frame_rate,
            "-i", "pipe:0",
            *build_encode_vf(info),
            *build_video_encode_args(info, hw=False, crf=10, preset="ultrafast"),
            str(tmp_p),
        ],
        stdin=subprocess.PIPE,
    )
    assert enc.stdin is not None
    try:
        for fr in frames:
            enc.stdin.write(fr.tobytes())
    finally:
        enc.stdin.close()
        enc.wait()
    if enc.returncode != 0:
        raise RuntimeError(f"ffmpeg chunk write failed ({enc.returncode}): {dst_mp4}")
    tmp_p.replace(dst_mp4)


def _open_chunk_reader(chunk_mp4: Path, info: VideoInfo) -> subprocess.Popen:
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(chunk_mp4), *build_decode_vf(info), "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
        stdout=subprocess.PIPE,
    )


def _close_chunk_reader(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.stdout:
        proc.stdout.close()
    proc.wait()


def _stream_replace_prop_chunks(
    clean_path: Path,
    info: VideoInfo,
    chunk_spans: list[tuple[int, int, Path]],
    tmp_path: Path,
    *,
    hw: bool = False,
) -> None:
    """Splice disk-backed cleaned shot MP4 chunks sequentially into `tmp_path` with exact BT.709 color."""
    ordered = sorted(chunk_spans, key=lambda x: x[0])
    v_args = build_video_encode_args(info, hw=hw)
    dec = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(clean_path), *build_decode_vf(info), "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
        stdout=subprocess.PIPE,
    )
    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{info.width}x{info.height}", "-r", info.r_frame_rate,
            "-i", "pipe:0", "-i", str(clean_path), "-map", "0:v:0", "-map", "1:a?",
            *build_encode_vf(info),
            *v_args, *build_audio_copy_args(info),
            "-movflags", "+faststart", str(tmp_path),
        ],
        stdin=subprocess.PIPE,
    )
    assert dec.stdout is not None and enc.stdin is not None
    frame_bytes = info.width * info.height * 3
    ci = 0
    cur_proc: subprocess.Popen | None = None
    idx = 0
    try:
        while True:
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            while ci < len(ordered) and idx >= ordered[ci][1]:
                _close_chunk_reader(cur_proc)
                cur_proc = None
                ci += 1
            if ci < len(ordered) and ordered[ci][0] <= idx < ordered[ci][1]:
                if cur_proc is None:
                    cur_proc = _open_chunk_reader(ordered[ci][2], info)
                assert cur_proc.stdout is not None
                cbuf = cur_proc.stdout.read(frame_bytes)
                enc.stdin.write(cbuf if len(cbuf) == frame_bytes else buf)
            else:
                enc.stdin.write(buf)
            idx += 1
    finally:
        _close_chunk_reader(cur_proc)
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
    explicit_shots: list[tuple[int, int]] | None = None,
    anchor_step: int = 8,
    hw: bool = True,
) -> dict:
    """Discover and temporally remove in-scene brand props (shirts, doors, wall signs) atomically.

    Streams each cleaned shot to disk (`work_dir/prop_chunks_<stem>/`) so peak RAM stays flat
    on 16 GB machines and interrupted long runs resume automatically without redoing finished shots.
    """
    import shutil

    t0 = time.time()
    if explicit_shots is not None:
        shots = list(explicit_shots)
        flagged = list(explicit_shots)
        print(f"[vidclean:prop] Using {len(flagged)} explicit prop shot(s) (skipping full scan)")
    else:
        shots = detect_shots(clean_path)
        if not shots:
            return {"shots_total": 0, "prop_shots": 0, "patched_frames": 0, "elapsed_s": 0.0}
        flagged = discover_prop_shots(clean_path, shots, top_ignore_frac=top_ignore_frac, templates=templates)
        print(f"[vidclean:prop] Scanned {len(shots)} shot(s) -> {len(flagged)} prop shot(s) flagged ({time.time() - t0:.1f}s)")
    if not flagged:
        return {"shots_total": len(shots), "prop_shots": 0, "patched_frames": 0, "elapsed_s": round(time.time() - t0, 2)}

    top_ignore_y = int(round(info.height * top_ignore_frac))
    chunk_dir = work_dir / f"prop_chunks_{clean_path.stem}"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    lama = _BatchedLamaMPS(target_hw=(256, 384))
    cap = cv2.VideoCapture(str(clean_path))
    chunk_spans: list[tuple[int, int, Path]] = []
    shot_summaries: list[dict] = []
    patched_frames = 0

    for si, (a, b) in enumerate(flagged):
        chunk_mp4 = chunk_dir / f"{a:06d}_{b:06d}.mp4"
        if chunk_mp4.exists() and chunk_mp4.stat().st_size > 1000:
            chunk_spans.append((a, b, chunk_mp4))
            patched_frames += b - a
            shot_summaries.append({"start": a, "end": b, "resumed": True})
            print(f"  - prop shot {si + 1}/{len(flagged)} f={a}..{b} ({b - a}f): resumed cached chunk")
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        frames: list[np.ndarray] = []
        for _ in range(b - a):
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            frames.append(fr)
        if not frames:
            continue
        tracks, non_brands = _build_tracks_for_shot(frames, top_ignore_y=top_ignore_y, templates=templates, anchor_step=anchor_step)
        if not tracks:
            del frames
            continue
        person_masks = _compute_shot_person_masks(frames, step=2)
        rules: list[str] = []
        n_pf = 0
        for tr in tracks:
            cnt, rule = _inpaint_prop_track(lama, frames, tr, person_masks, non_brands)
            if cnt > 0:
                n_pf = max(n_pf, cnt)
                rules.append(rule)
        # Pass-2 midpoint re-check catches both small shirt badges AND missed emblems inside triple-threat shots!
        mid_i = len(frames) // 2
        rem_embs = [b for b in detect_strict_mango_emblems(frames[mid_i]) if b[3] > top_ignore_y]
        if rem_embs:
            tracks_c, _ = _build_tracks_for_shot(frames, top_ignore_y=top_ignore_y, templates=templates, anchor_step=anchor_step)
            for tr_c in tracks_c:
                cnt_c, rule_c = _inpaint_prop_track(lama, frames, tr_c, person_masks, non_brands)
                if cnt_c > 0:
                    n_pf = max(n_pf, cnt_c)
                    rules.append(rule_c)
        if n_pf > 0:
            _write_shot_chunk(frames, info, chunk_mp4)
            chunk_spans.append((a, a + len(frames), chunk_mp4))
            patched_frames += len(frames)
            shot_summaries.append({"start": a, "end": a + len(frames), "tracks": len(tracks), "rules": sorted(set(rules))})
            print(f"  - prop shot {si + 1}/{len(flagged)} f={a}..{b} ({len(frames)}f): {len(tracks)} track(s), rules={sorted(set(rules))}")
        del frames, person_masks
        _clear_mps()
    cap.release()
    del lama
    _clear_mps()

    if not chunk_spans:
        shutil.rmtree(chunk_dir, ignore_errors=True)
        return {"shots_total": len(shots), "prop_shots": len(flagged), "patched_frames": 0, "elapsed_s": round(time.time() - t0, 2)}

    tmp = work_dir / f"{clean_path.stem}.prop_tmp.mp4"
    _stream_replace_prop_chunks(clean_path, info, chunk_spans, tmp, hw=hw)
    tmp.replace(clean_path)
    shutil.rmtree(chunk_dir, ignore_errors=True)
    elapsed = round(time.time() - t0, 2)
    print(f"[vidclean:prop] Cleaned {patched_frames} frame(s) across {len(shot_summaries)} shot(s) in {elapsed:.1f}s")
    return {
        "shots_total": len(shots),
        "prop_shots": len(shot_summaries),
        "patched_frames": patched_frames,
        "shots": shot_summaries,
        "elapsed_s": elapsed,
    }


def _inpaint_sam2_masks(
    lama: _BatchedLamaMPS,
    frames: list[np.ndarray],
    masks_by_frame: dict[int, np.ndarray],
) -> int:
    """Inpaint precomputed SAM 2.1 per-frame uint8 (H, W) masks with LaMa keyframes + 0.5x DIS flow + EMA."""
    active = sorted(fi for fi, m in masks_by_frame.items() if 0 <= fi < len(frames) and np.any(m))
    if not active:
        return 0
    h, w = frames[0].shape[:2]
    ys_all, xs_all = [], []
    for fi in active:
        ys, xs = np.where(masks_by_frame[fi] > 0)
        ys_all.extend([int(ys.min()), int(ys.max())])
        xs_all.extend([int(xs.min()), int(xs.max())])
    pad = 48
    rx1 = max(0, ((min(xs_all) - pad) // 8) * 8)
    ry1 = max(0, ((min(ys_all) - pad) // 8) * 8)
    rx2 = min((w // 8) * 8, ((max(xs_all) + pad + 7) // 8) * 8)
    ry2 = min((h // 8) * 8, ((max(ys_all) + pad + 7) // 8) * 8)
    bw, bh = max(64, rx2 - rx1), max(64, ry2 - ry1)
    if rx1 + bw > w:
        rx1 = max(0, w - bw)
    if ry1 + bh > h:
        ry1 = max(0, h - bh)

    b_px = min(12, max(4, min(bh, bw) // 8))
    border_band = np.zeros((bh, bw), dtype=bool)
    border_band[:b_px, :] = True
    border_band[-b_px:, :] = True
    border_band[:, :b_px] = True
    border_band[:, -b_px:] = True

    scale = min(1.0, 512.0 / float(max(bw, bh)))
    inf_w = min(512, max(64, _round64_clamped(bw * scale, 512)))
    inf_h = min(384, max(64, _round64_clamped(bh * scale, 384)))

    # Group contiguous active frames so EMA never bleeds across gaps
    runs: list[list[int]] = [[active[0]]]
    for fi in active[1:]:
        if fi == runs[-1][-1] + 1:
            runs[-1].append(fi)
        else:
            runs.append([fi])

    dis: cv2.DISOpticalFlow | None = None
    gx: np.ndarray | None = None
    gy: np.ndarray | None = None

    for run in runs:
        r_len = len(run)
        orig_crops = [frames[fi][ry1 : ry1 + bh, rx1 : rx1 + bw].copy() for fi in run]
        m_crops = [masks_by_frame[fi][ry1 : ry1 + bh, rx1 : rx1 + bw] for fi in run]

        kf_pos = [0]
        last_kf = 0
        for p in range(1, r_len - 1):
            mad = float(
                np.mean(np.abs(orig_crops[p][border_band].astype(np.float32) - orig_crops[last_kf][border_band].astype(np.float32)))
            )
            step_ok = (p - last_kf >= 5 and mad < 2.2) or (p - last_kf >= 3 and mad >= 2.2)
            if mad > 14.0 or step_ok or (p - last_kf >= 18):
                kf_pos.append(p)
                last_kf = p
        if r_len > 1 and (r_len - 1) not in kf_pos:
            kf_pos.append(r_len - 1)

        kf_crops = [orig_crops[p] for p in kf_pos]
        kf_masks = [(m_crops[p] > 0).astype(np.float32) for p in kf_pos]
        rep_kf = lama.inpaint_batch(kf_crops, kf_masks, target_hw=(inf_h, inf_w), max_subbatch=8)
        harm_kf = [
            harmonize_inpaint_patch(orig_crops[p].astype(np.float32), rk.astype(np.float32), m_crops[p])
            for p, rk in zip(kf_pos, rep_kf)
        ]

        interp: list[np.ndarray] = [np.empty(0, dtype=np.float32)] * r_len
        for si, k0 in enumerate(kf_pos):
            r0 = harm_kf[si]
            interp[k0] = r0
            if si == len(kf_pos) - 1:
                continue
            k1 = kf_pos[si + 1]
            r1 = harm_kf[si + 1]
            span = max(1, k1 - k0)
            if span <= 1:
                continue
            kf_mad = float(
                np.mean(np.abs(orig_crops[k1][border_band].astype(np.float32) - orig_crops[k0][border_band].astype(np.float32)))
            )
            if kf_mad < 2.2:
                for kk in range(k0 + 1, k1):
                    w1 = (kk - k0) / float(span)
                    interp[kk] = r0 * (1.0 - w1) + r1 * w1
                continue
            if dis is None:
                dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
                gx, gy = np.meshgrid(np.arange(bw, dtype=np.float32), np.arange(bh, dtype=np.float32))
            fw, fh = max(64, bw // 2), max(64, bh // 2)
            g0 = cv2.resize(cv2.cvtColor(np.clip(r0, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
            g1 = cv2.resize(cv2.cvtColor(np.clip(r1, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
            fl_f = cv2.resize(dis.calc(g0, g1, None), (bw, bh), interpolation=cv2.INTER_LINEAR)
            fl_b = cv2.resize(dis.calc(g1, g0, None), (bw, bh), interpolation=cv2.INTER_LINEAR)
            sx, sy = float(bw) / float(fw), float(bh) / float(fh)
            fl_f[:, :, 0] *= sx; fl_f[:, :, 1] *= sy
            fl_b[:, :, 0] *= sx; fl_b[:, :, 1] *= sy
            assert gx is not None and gy is not None
            for kk in range(k0 + 1, k1):
                w1 = (kk - k0) / float(span)
                w0_i = cv2.remap(r0, gx - w1 * fl_f[:, :, 0], gy - w1 * fl_f[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                w1_i = cv2.remap(r1, gx - (1.0 - w1) * fl_b[:, :, 0], gy - (1.0 - w1) * fl_b[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                interp[kk] = harmonize_inpaint_patch(orig_crops[kk].astype(np.float32), (1.0 - w1) * w0_i + w1 * w1_i, m_crops[kk])

        prev_raw: np.ndarray | None = None
        prev_ema: np.ndarray | None = None
        for p, fi in enumerate(run):
            cur_raw = orig_crops[p].astype(np.float32)
            rep = interp[p]
            if prev_raw is not None and prev_ema is not None:
                bm = float(np.mean(np.abs(cur_raw[border_band] - prev_raw[border_band])))
                if bm > 22.0:
                    prev_raw = prev_ema = None
                elif bm < 1.8:
                    rep = 0.80 * prev_ema + 0.20 * rep
                elif bm < 4.5:
                    rep = 0.55 * prev_ema + 0.45 * rep
            prev_raw = cur_raw
            prev_ema = rep
            fth = cv2.GaussianBlur((m_crops[p] > 0).astype(np.float32), (11, 11), 2.5)
            fth = np.clip(np.maximum(fth, (m_crops[p] > 0).astype(np.float32) * 0.94), 0.0, 1.0)
            f3 = fth[:, :, None]
            frames[fi][ry1 : ry1 + bh, rx1 : rx1 + bw] = np.clip(rep * f3 + cur_raw * (1.0 - f3), 0, 255).astype(np.uint8)
    return len(active)


def remove_inscene_props_vlm(
    clean_path: Path,
    info: VideoInfo,
    work_dir: Path,
    *,
    brand_desc: str | None = None,
    explicit_shots: list[tuple[int, int]] | None = None,
    top_ignore_frac: float = 0.08,
    hw: bool = True,
) -> dict:
    """v3 pipeline: Gemini Flash shot discovery -> SAM 2.1 Tiny MPS tracking -> graded LaMa / Nano Banana repair."""
    import shutil

    from vidclean.sam2_tracker import track_detections_sam2
    from vidclean.ui_restore import restore_ui_overlap_clip
    from vidclean.vlm_detect import HUANGGUO_BRAND_DESC, detect_shot_anchors_vlm, discover_brand_shots_vlm

    t0 = time.time()
    eff_desc = brand_desc or HUANGGUO_BRAND_DESC
    if explicit_shots is not None:
        shots = list(explicit_shots)
        flagged_shots = list(explicit_shots)
    else:
        shots = detect_shots(clean_path)
        if not shots:
            return {"shots_total": 0, "prop_shots": 0, "patched_frames": 0, "elapsed_s": 0.0}
        flagged_map = discover_brand_shots_vlm(clean_path, shots, brand_desc=eff_desc)
        flagged_shots = [shots[si] for si in sorted(flagged_map)]
    if not flagged_shots:
        return {"shots_total": len(shots), "prop_shots": 0, "patched_frames": 0, "elapsed_s": round(time.time() - t0, 2)}

    chunk_dir = work_dir / f"vlm_chunks_{clean_path.stem}"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    lama = _BatchedLamaMPS(target_hw=(256, 384))
    cap = cv2.VideoCapture(str(clean_path))
    chunk_spans: list[tuple[int, int, Path]] = []
    shot_summaries: list[dict] = []
    patched_frames = 0

    for si, (a, b) in enumerate(flagged_shots):
        chunk_mp4 = chunk_dir / f"{a:06d}_{b:06d}.mp4"
        if chunk_mp4.exists() and chunk_mp4.stat().st_size > 1000:
            chunk_spans.append((a, b, chunk_mp4))
            patched_frames += b - a
            shot_summaries.append({"start": a, "end": b, "resumed": True})
            print(f"  - vlm shot {si + 1}/{len(flagged_shots)} f={a}..{b}: resumed cached chunk", flush=True)
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, a)
        frames: list[np.ndarray] = []
        for _ in range(b - a):
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            frames.append(fr)
        if not frames:
            continue
        anchors = detect_shot_anchors_vlm(frames, brand_desc=eff_desc, anchor_stride=24, ignore_top_frac=top_ignore_frac)
        if not anchors:
            del frames
            continue
        pms = _compute_shot_person_masks(frames, step=2)
        tracked = track_detections_sam2(frames, anchors, person_masks=pms)
        if not tracked:
            del frames, pms
            continue

        ui_tracks = [tm for tm in tracked if tm.category == "ui_overlap"]
        reg_tracks = [tm for tm in tracked if tm.category != "ui_overlap"]
        n_pf = 0
        cats: list[str] = []
        for tm in reg_tracks:
            cnt = _inpaint_sam2_masks(lama, frames, tm.masks)
            if cnt > 0:
                n_pf = max(n_pf, cnt)
                cats.append(tm.category)
        if ui_tracks:
            ui_masks = [np.zeros(frames[0].shape[:2], dtype=np.uint8) for _ in frames]
            for tm in ui_tracks:
                for fi, m_u8 in tm.masks.items():
                    ui_masks[fi] = np.maximum(ui_masks[fi], m_u8)
            try:
                cnt_ui, mdl_ui = restore_ui_overlap_clip(frames, ui_masks, kf_step=6)
                n_pf = max(n_pf, cnt_ui)
                cats.append(f"ui_overlap({mdl_ui})")
            except Exception as exc:
                print(f"  - WARN ui_restore failed on f={a}..{b} ({exc}); using LaMa fallback", flush=True)
                for tm in ui_tracks:
                    n_pf = max(n_pf, _inpaint_sam2_masks(lama, frames, tm.masks))
                    cats.append("ui_overlap(lama_fb)")
        if n_pf > 0:
            _write_shot_chunk(frames, info, chunk_mp4)
            chunk_spans.append((a, a + len(frames), chunk_mp4))
            patched_frames += len(frames)
            shot_summaries.append({"start": a, "end": a + len(frames), "tracks": len(tracked), "cats": sorted(set(cats))})
            print(f"  - vlm shot {si + 1}/{len(flagged_shots)} f={a}..{b} ({len(frames)}f): {len(tracked)} track(s), cats={sorted(set(cats))}", flush=True)
        del frames, pms, tracked
        _clear_mps()
    cap.release()
    del lama
    _clear_mps()

    if not chunk_spans:
        shutil.rmtree(chunk_dir, ignore_errors=True)
        return {"shots_total": len(shots), "prop_shots": len(flagged_shots), "patched_frames": 0, "elapsed_s": round(time.time() - t0, 2)}

    tmp = work_dir / f"{clean_path.stem}.vlm_tmp.mp4"
    _stream_replace_prop_chunks(clean_path, info, chunk_spans, tmp, hw=hw)
    tmp.replace(clean_path)
    shutil.rmtree(chunk_dir, ignore_errors=True)
    elapsed = round(time.time() - t0, 2)
    print(f"[vidclean:vlm_prop] Cleaned {patched_frames} frame(s) across {len(shot_summaries)} shot(s) in {elapsed:.1f}s")
    return {
        "shots_total": len(shots),
        "prop_shots": len(shot_summaries),
        "patched_frames": patched_frames,
        "shots": shot_summaries,
        "elapsed_s": elapsed,
    }
