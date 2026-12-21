"""Universal non-destructive v3.1 patch layer & 1:1 native-resolution crop-zoom audit.

4-Phase SOP (zero multi-pass re-encode loss):
1. `plan-sheets`    -> export discover contact sheets once
2. `render-patches` -> decode exact BT.709 frames from `base.mp4`, render disjoint CRF 10 chunks
3. `audit-patches`  -> Suite A: 1:1 pixel-native BEFORE|AFTER zoom crops + Suite B: 1fps full scan
4. `finalize`       -> single-pass BT.709 `libx264 -crf 15` splice + automatic `verify_fidelity` gate
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from vidclean.agent_bridge import generate_sheets, parse_detection_item, parse_shots_spec
from vidclean.bumper import (
    _MovingProPainterRunner,
    _inpaint_window_outside_in,
    calibrate_bumper_masks_multi,
    calibrate_bumper_masks_single,
    clean_bumper_entry_swirls,
    yg_bouncing_mango_mask,
)
from vidclean.encode import _read_exact_frames, build_decode_vf, verify_fidelity
from vidclean.engines.roi_inpaint import harmonize_inpaint_patch
from vidclean.engines.tracked_dual import (
    _BatchedLamaMPS,
    _match_sobel_bipolar,
    propainter_adaptive_clip,
)
from vidclean.probe import VideoInfo, probe_video
from vidclean.prop_clean import (
    _clear_mps,
    _compute_shot_person_masks,
    _get_face_hair_mask,
    _inpaint_sam2_masks,
    _stream_replace_prop_chunks,
    _write_shot_chunk,
    get_person_mask,
)
from vidclean.sam2_tracker import _strict_non_pink_hand_mask, track_detections_sam2
from vidclean.vlm_detect import build_contact_sheet


def _count_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()
    return n


def read_frame_range_exact(path: Path, info: VideoInfo, start: int, end: int) -> list[np.ndarray]:
    """Decode exact frame slice `[start, end)` via BT.709 color-calibrated FFmpeg pipe."""
    if end <= start:
        return []
    vf_arg = build_decode_vf(info)[1]
    vf = f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS,{vf_arg}"
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    frame_bytes = info.width * info.height * 3
    frames: list[np.ndarray] = []
    try:
        while len(frames) < (end - start):
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frames.append(np.frombuffer(buf, dtype=np.uint8).reshape((info.height, info.width, 3)).copy())
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg range decode failed ({proc.returncode}) [{start}:{end}]: {err[:240]}")
    return frames


def _read_single_frame_exact(path: Path, info: VideoInfo, frame_idx: int) -> np.ndarray:
    got = read_frame_range_exact(path, info, frame_idx, frame_idx + 1)
    if not got:
        raise RuntimeError(f"Could not decode frame {frame_idx} from {path}")
    return got[0]


def iter_frame_spans_exact(
    path: Path,
    info: VideoInfo,
    spans: list[tuple[int, int]],
    *,
    batch_size: int = 20,
) -> Iterator[tuple[int, int, list[np.ndarray]]]:
    """Decode sorted disjoint `[start, end)` spans in minimal sequential FFmpeg `select=` passes."""
    clean = sorted((int(a), int(b)) for a, b in spans if int(b) > int(a))
    if not clean:
        return
    vf_color = build_decode_vf(info)[1]
    frame_bytes = info.width * info.height * 3
    for bi in range(0, len(clean), max(1, batch_size)):
        batch = clean[bi : bi + max(1, batch_size)]
        expr = "+".join(f"between(n\\,{a}\\,{b - 1})" for a, b in batch)
        vf = f"select='{expr}',setpts=N/FRAME_RATE/TB,{vf_color}"
        cmd = [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None
        try:
            for a, b in batch:
                frames: list[np.ndarray] = []
                for _ in range(b - a):
                    buf = proc.stdout.read(frame_bytes)
                    if len(buf) < frame_bytes:
                        break
                    frames.append(np.frombuffer(buf, dtype=np.uint8).reshape((info.height, info.width, 3)).copy())
                yield a, b, frames
        finally:
            proc.stdout.close()
            err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            if proc.stderr:
                proc.stderr.close()
            proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg batch span decode failed ({proc.returncode}): {err[:240]}")


def _clamp_box(box: list[int] | tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(w - 1, int(box[0])))
    y1 = max(0, min(h - 1, int(box[1])))
    x2 = max(x1 + 1, min(w, int(box[2])))
    y2 = max(y1 + 1, min(h, int(box[3])))
    return (x1, y1, x2, y2)


_VALID_PATCH_MODES = {
    "sam2",
    "solid_lama",
    "ref_transplant",
    "bumper_propainter",
    "bouncing_mango",
    "floating_sweep",
    "flow_interp",
    "planar_biharmonic",
    "aligned_plate",
    "floating_unblend",
    "face_donor",
}


def _resolve_roi_px(raw: list[int | float] | tuple[int | float, ...], w: int, h: int, *, normalized: bool = False) -> tuple[int, int, int, int]:
    """Validate and convert pixel `[x1, y1, x2, y2]` or normalized 0..1000 `[ymin, xmin, ymax, xmax]` ROI."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError(f"ROI must have 4 numbers, got {raw!r}")
    a, b, c, d = (float(v) for v in raw)
    if normalized:
        if not (0.0 <= a < c <= 1000.0 and 0.0 <= b < d <= 1000.0):
            raise ValueError(f"Normalized box_2d/roi_2d [ymin,xmin,ymax,xmax] out of bounds or inverted: {raw!r}")
        x1, y1 = int(round(b * w / 1000.0)), int(round(a * h / 1000.0))
        x2, y2 = int(round(d * w / 1000.0)), int(round(c * h / 1000.0))
        return _clamp_box((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)), w, h)
    if c <= a or d <= b:
        raise ValueError(f"Pixel ROI [x1,y1,x2,y2] must satisfy x2>x1 and y2>y1, got {raw!r}")
    return _clamp_box((int(round(a)), int(round(b)), int(round(c)), int(round(d))), w, h)


def _extract_shot_rois_px(shot: dict[str, Any], w: int, h: int) -> list[tuple[int, int, int, int]]:
    """Extract validated pixel ROIs from `rois_px`/`roi_px`/`rois_2d`/`roi_2d`/`box_2d`."""
    out: list[tuple[int, int, int, int]] = []
    if shot.get("rois_px"):
        out.extend(_resolve_roi_px(r, w, h, normalized=False) for r in shot["rois_px"])
    if shot.get("roi_px") is not None:
        out.append(_resolve_roi_px(shot["roi_px"], w, h, normalized=False))
    if shot.get("rois_2d"):
        out.extend(_resolve_roi_px(r, w, h, normalized=True) for r in shot["rois_2d"])
    if shot.get("roi_2d") is not None:
        out.append(_resolve_roi_px(shot["roi_2d"], w, h, normalized=True))
    if not out and shot.get("box_2d") is not None:
        out.append(_resolve_roi_px(shot["box_2d"], w, h, normalized=True))
    return out


def _validate_sam2_shot(idx: int, sid: str, shot: dict[str, Any], start: int, end: int, w: int, h: int, errs: list[str], warns: list[str]) -> None:
    anchors = shot.get("anchors") or []
    if not anchors:
        errs.append(f"shot[{idx}] ({sid}): mode=sam2 requires non-empty 'anchors'")
        return
    for ai, anch in enumerate(anchors):
        af = int(anch.get("frame", -1))
        if not (start <= af < end):
            warns.append(f"shot[{idx}] ({sid}) anchor[{ai}]: frame={af} outside [{start}, {end})")
        dets = anch.get("detections") or []
        if not dets:
            errs.append(f"shot[{idx}] ({sid}) anchor[{ai}]: missing 'detections'")
        for di, det in enumerate(dets):
            if det.get("box_2d") is not None:
                try:
                    _resolve_roi_px(det["box_2d"], w, h, normalized=True)
                except ValueError as exc:
                    errs.append(f"shot[{idx}] ({sid}) anchor[{ai}].det[{di}]: {exc}")
            elif det.get("box_px") is not None:
                try:
                    _resolve_roi_px(det["box_px"], w, h, normalized=False)
                except ValueError as exc:
                    errs.append(f"shot[{idx}] ({sid}) anchor[{ai}].det[{di}]: {exc}")
            else:
                errs.append(f"shot[{idx}] ({sid}) anchor[{ai}].det[{di}]: missing box_2d/box_px")


def validate_edit_plan(plan: dict[str, Any], w: int, h: int, total_frames: int) -> dict[str, Any]:
    """Fail-fast validator for `edit_plan.json` catching bad modes, frame bounds, and box coordinates."""
    shots = plan.get("shots")
    if not isinstance(shots, list) or not shots:
        raise ValueError("edit_plan.json invalid:\n- 'shots' must be a non-empty list")
    errs: list[str] = []
    warns: list[str] = []
    for idx, shot in enumerate(shots):
        if not isinstance(shot, dict):
            errs.append(f"shot[{idx}]: must be an object")
            continue
        sid = str(shot.get("id", f"shot_{idx:03d}"))
        mode = str(shot.get("mode", "sam2")).strip().lower()
        if mode not in _VALID_PATCH_MODES:
            errs.append(f"shot[{idx}] ({sid}): unsupported mode {mode!r}; expected {sorted(_VALID_PATCH_MODES)}")
            continue
        start, end = int(shot.get("start", -1)), int(shot.get("end", -1))
        if start < 0 or end <= start or (total_frames > 0 and end > total_frames):
            errs.append(f"shot[{idx}] ({sid}): invalid frame span [{start}, {end}) for total_frames={total_frames}")
        if mode == "sam2":
            _validate_sam2_shot(idx, sid, shot, start, end, w, h, errs, warns)
            continue
        try:
            rois = _extract_shot_rois_px(shot, w, h)
        except ValueError as exc:
            errs.append(f"shot[{idx}] ({sid}): {exc}")
            continue
        if mode == "solid_lama" and not rois:
            errs.append(f"shot[{idx}] ({sid}): mode=solid_lama requires roi_px/rois_px/roi_2d/rois_2d")
        elif mode == "ref_transplant":
            if not rois:
                errs.append(f"shot[{idx}] ({sid}): mode=ref_transplant requires roi_px or roi_2d")
            ref_img = shot.get("ref_image")
            ref_vid = shot.get("ref_video")
            if ref_img:
                if not Path(str(ref_img)).expanduser().exists():
                    errs.append(f"shot[{idx}] ({sid}): ref_image not found: {ref_img}")
            elif ref_vid:
                if not Path(str(ref_vid)).expanduser().exists():
                    errs.append(f"shot[{idx}] ({sid}): ref_video not found: {ref_vid}")
            elif "ref_frame" not in shot or not (0 <= int(shot["ref_frame"]) < max(1, total_frames)):
                errs.append(f"shot[{idx}] ({sid}): ref_transplant requires valid ref_frame, existing ref_image, or existing ref_video")
        elif mode == "flow_interp":
            if start <= 0 or (total_frames > 0 and end >= total_frames):
                errs.append(f"shot[{idx}] ({sid}): mode=flow_interp requires 1 <= start < end < total_frames")
        elif mode in ("planar_biharmonic", "aligned_plate", "floating_unblend"):
            if not rois and mode != "floating_unblend":
                errs.append(f"shot[{idx}] ({sid}): mode={mode} requires roi_px")
        elif mode == "floating_sweep":
            t_img = shot.get("template_image")
            if t_img:
                if not Path(str(t_img)).expanduser().exists():
                    errs.append(f"shot[{idx}] ({sid}): template_image not found: {t_img}")
            elif "template_frame" not in shot or shot.get("template_roi_px") is None:
                errs.append(f"shot[{idx}] ({sid}): floating_sweep requires template_image or (template_frame + template_roi_px)")
            if shot.get("search_roi_px") is not None:
                try:
                    _resolve_roi_px(shot["search_roi_px"], w, h, normalized=False)
                except ValueError as exc:
                    errs.append(f"shot[{idx}] ({sid}) search_roi_px: {exc}")
    if errs:
        raise ValueError("edit_plan.json invalid:\n" + "\n".join(f"- {e}" for e in errs))
    return {"ok": True, "shots": len(shots), "spans": len(_group_disjoint_spans(shots)), "warnings": warns}


def _union_boxes(boxes: list[tuple[int, int, int, int]], w: int, h: int, pad: int = 36) -> tuple[int, int, int, int]:
    if not boxes:
        return (0, 0, w, h)
    x1 = max(0, min(b[0] for b in boxes) - pad)
    y1 = max(0, min(b[1] for b in boxes) - pad)
    x2 = min(w, max(b[2] for b in boxes) + pad)
    y2 = min(h, max(b[3] for b in boxes) + pad)
    return (x1, y1, max(x1 + 1, x2), max(y1 + 1, y2))


def _group_disjoint_spans(shots: list[dict[str, Any]]) -> list[tuple[int, int, list[dict[str, Any]]]]:
    """Merge overlapping shots into disjoint `[start, end)` spans sorted by `(layer, orig_idx)`."""
    indexed = []
    for i, s in enumerate(shots):
        a, b = int(s["start"]), int(s["end"])
        if b <= a:
            continue
        mode = str(s.get("mode", "sam2")).strip().lower()
        default_layer = 10 if mode == "ref_transplant" else (5 if mode == "solid_lama" else 0)
        layer = int(s.get("layer", default_layer))
        indexed.append((a, b, layer, i, s))
    indexed.sort(key=lambda x: (x[0], x[1]))

    groups: list[tuple[int, int, list[tuple[int, int, dict[str, Any]]]]] = []
    for a, b, layer, idx, s in indexed:
        if groups and a < groups[-1][1]:
            ga, gb, items = groups[-1]
            items.append((layer, idx, s))
            groups[-1] = (ga, max(gb, b), items)
        else:
            groups.append((a, b, [(layer, idx, s)]))

    return [
        (ga, gb, [it[2] for it in sorted(items, key=lambda x: (x[0], x[1]))])
        for ga, gb, items in groups
    ]


def _build_solid_mask(crop_bgr: np.ndarray, mask_mode: str, dilate_px: int, outlier_de: float = 11.0) -> np.ndarray:
    """Build targeted mask inside a `solid_lama` ROI."""
    ch, cw = crop_bgr.shape[:2]
    if mask_mode == "rect":
        return np.full((ch, cw), 255, dtype=np.uint8)
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    if mask_mode == "white_swirl":
        m = ((hsv[:, :, 1] < 58) & (hsv[:, :, 2] > 185)).astype(np.uint8) * 255
    elif mask_mode == "dark_blob":
        med = float(np.percentile(gray, 75))
        m = (gray < max(45.0, med - 32.0)).astype(np.uint8) * 255
    elif mask_mode == "bright_and_warm":
        white = (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 125)
        warm = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 42) & (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 60)
        green = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 50)
        m = np.where(white | warm | green, 255, 0).astype(np.uint8)
    elif mask_mode == "planar_outlier":
        lab = cv2.cvtColor(crop_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
        bw = min(8, max(1, ch // 6), max(1, cw // 6))
        ring_mask = np.zeros((ch, cw), dtype=bool)
        ring_mask[:bw, :] = True
        ring_mask[-bw:, :] = True
        ring_mask[:, :bw] = True
        ring_mask[:, -bw:] = True
        med = np.median(lab[ring_mask], axis=0) if np.any(ring_mask) else np.median(lab.reshape(-1, 3), axis=0)
        de = np.linalg.norm(lab - med[None, None, :], axis=2)
        m = (de > float(outlier_de)).astype(np.uint8) * 255
        if np.any(m):
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    else:  # brand_hsv
        warm = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 42) & (hsv[:, :, 1] > 65) & (hsv[:, :, 2] > 35)
        green = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 30)
        m = np.where(warm | green, 255, 0).astype(np.uint8)
    if np.any(m):
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        k = max(3, dilate_px | 1)
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return m


def _apply_sam2_shot(
    lama: _BatchedLamaMPS,
    frames: list[np.ndarray],
    span_start: int,
    shot: dict[str, Any],
    w: int,
    h: int,
    *,
    extra_dilate: int,
    tracker: str,
) -> list[tuple[int, int, int, int]]:
    shot_a, shot_b = int(shot["start"]), int(shot["end"])
    rel_a, rel_b = max(0, shot_a - span_start), min(len(frames), shot_b - span_start)
    sub_frames = frames[rel_a:rel_b]
    if not sub_frames:
        return []
    rel_anchors = []
    for anch in shot.get("anchors") or []:
        fi_rel = int(anch["frame"]) - shot_a
        if 0 <= fi_rel < len(sub_frames):
            dets = [parse_detection_item(d, w, h) for d in (anch.get("detections") or [])]
            if dets:
                rel_anchors.append((fi_rel, dets))
    if not rel_anchors:
        return []
    pms = _compute_shot_person_masks(sub_frames, step=2)
    dil = int(shot.get("extra_dilate", 0)) + extra_dilate
    tracked = track_detections_sam2(sub_frames, rel_anchors, person_masks=pms, extra_dilate=dil, mode=tracker)
    rois_hit: list[tuple[int, int, int, int]] = []
    for tm in tracked:
        if tm.category == "ui_overlap":
            continue
        cnt = _inpaint_sam2_masks(lama, sub_frames, tm.masks)
        if cnt > 0 and tm.raw_boxes:
            rois_hit.append(_union_boxes(list(tm.raw_boxes.values()), w, h, pad=0))
    return rois_hit


def _apply_solid_lama_shot(
    lama: _BatchedLamaMPS | None,
    frames: list[np.ndarray],
    span_start: int,
    shot: dict[str, Any],
    w: int,
    h: int,
    *,
    extra_dilate: int,
    pp_runner: _MovingProPainterRunner | None = None,
) -> list[tuple[int, int, int, int]]:
    shot_a, shot_b = int(shot["start"]), int(shot["end"])
    rel_a, rel_b = max(0, shot_a - span_start), min(len(frames), shot_b - span_start)
    rois_px = _extract_shot_rois_px(shot, w, h)
    mask_mode = str(shot.get("mask_mode", "brand_hsv"))
    dil = int(shot.get("dilate_px", 15)) + extra_dilate
    fg_protect = str(shot.get("fg_protect", "none"))
    use_pp = bool(shot.get("use_propainter", False)) and pp_runner is not None
    act_rng = shot.get("active_range")
    act_a = int(act_rng[0]) if act_rng and len(act_rng) == 2 else shot_a
    act_b = int(act_rng[1]) if act_rng and len(act_rng) == 2 else shot_b
    rois_hit: list[tuple[int, int, int, int]] = []

    for x1, y1, x2, y2 in rois_px:
        rois_hit.append((x1, y1, x2, y2))
        pad = 48
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
        sub_idxs: list[int] = []
        crops: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        for rel in range(rel_a, rel_b):
            fi = span_start + rel
            fr = frames[rel]
            crop = fr[cy1:cy2, cx1:cx2]
            m_local = np.zeros((cy2 - cy1, cx2 - cx1), dtype=np.uint8)
            if act_a <= fi < act_b:
                m_sub = _build_solid_mask(fr[y1:y2, x1:x2], mask_mode, dilate_px=dil)
                if np.any(m_sub):
                    m_local[y1 - cy1 : y2 - cy1, x1 - cx1 : x2 - cx1] = m_sub
                    if fg_protect == "face":
                        fm = _get_face_hair_mask(fr)[cy1:cy2, cx1:cx2]
                        m_local[fm > 0] = 0
                    elif fg_protect == "hand":
                        pm = np.full(fr.shape[:2], 255, dtype=np.uint8)
                        hm = _strict_non_pink_hand_mask(fr, pm)[cy1:cy2, cx1:cx2]
                        m_local[hm > 0] = 0
            if use_pp or np.any(m_local):
                sub_idxs.append(rel)
                crops.append(crop)
                masks.append(m_local)
        if not crops or not any(np.any(m) for m in masks):
            continue
        if use_pp and pp_runner is not None:
            ch_c, cw_c = crops[0].shape[:2]
            max_side = int(shot.get("pp_max_side", 576))
            sc = min(1.0, float(max_side) / float(max(cw_c, ch_c)))
            pw = max(64, int(round(cw_c * sc / 8.0)) * 8)
            ph = max(64, int(round(ch_c * sc / 8.0)) * 8)
            if (pw, ph) != (cw_c, ch_c):
                pp_crops = [cv2.resize(c, (pw, ph), interpolation=cv2.INTER_AREA) for c in crops]
                pp_masks = [cv2.resize(m, (pw, ph), interpolation=cv2.INTER_NEAREST) for m in masks]
                pp_preds = pp_runner.inpaint_clip(pp_crops, pp_masks, neighbor_stride=6, ref_stride=10)
                preds = [cv2.resize(p, (cw_c, ch_c), interpolation=cv2.INTER_CUBIC) for p in pp_preds]
            else:
                preds = pp_runner.inpaint_clip(crops, masks, neighbor_stride=6, ref_stride=10)
            for rel, orig_c, rep, m_u8 in zip(sub_idxs, crops, preds, masks):
                if not np.any(m_u8):
                    continue
                rep_h = harmonize_inpaint_patch(orig_c.astype(np.float32), rep.astype(np.float32), m_u8)
                fth = cv2.GaussianBlur((m_u8 > 0).astype(np.float32), (9, 9), 2.0)
                fth = np.clip(np.maximum(fth, (m_u8 > 0).astype(np.float32) * 0.96), 0.0, 1.0)[:, :, None]
                frames[rel][cy1:cy2, cx1:cx2] = np.clip(
                    rep_h * fth + orig_c.astype(np.float32) * (1.0 - fth), 0, 255
                ).astype(np.uint8)
            continue
        assert lama is not None
        preds = lama.inpaint_batch(crops, masks, max_subbatch=6)
        use_ema = bool(shot.get("temporal_ema", False))
        prev_ema: np.ndarray | None = None
        for rel, orig_c, rep, m_u8 in zip(sub_idxs, crops, preds, masks):
            rep_h = harmonize_inpaint_patch(orig_c.astype(np.float32), rep.astype(np.float32), m_u8)
            if use_ema and prev_ema is not None:
                rep_h = 0.45 * prev_ema + 0.55 * rep_h
            prev_ema = rep_h
            fth = cv2.GaussianBlur((m_u8 > 0).astype(np.float32), (11, 11), 2.5)
            fth = np.clip(np.maximum(fth, (m_u8 > 0).astype(np.float32) * 0.94), 0.0, 1.0)[:, :, None]
            frames[rel][cy1:cy2, cx1:cx2] = np.clip(
                rep_h * fth + orig_c.astype(np.float32) * (1.0 - fth), 0, 255
            ).astype(np.uint8)
    return rois_hit


def _apply_ref_transplant_shot(
    base_video: Path,
    info: VideoInfo,
    frames: list[np.ndarray],
    span_start: int,
    shot: dict[str, Any],
    ref_cache: dict[int, np.ndarray],
) -> list[tuple[int, int, int, int]]:
    w, h = info.width, info.height
    shot_a, shot_b = int(shot["start"]), int(shot["end"])
    rel_a, rel_b = max(0, shot_a - span_start), min(len(frames), shot_b - span_start)
    ref_image = shot.get("ref_image")
    ref_video = shot.get("ref_video")
    ref_vid_frames: dict[int, np.ndarray] = {}
    if ref_image:
        ref_fr = cv2.imread(str(Path(str(ref_image)).expanduser().resolve()), cv2.IMREAD_COLOR)
        if ref_fr is None:
            raise RuntimeError(f"Could not read ref_image: {ref_image}")
        if ref_fr.shape[:2] != (h, w):
            ref_fr = cv2.resize(ref_fr, (w, h), interpolation=cv2.INTER_CUBIC)
    elif ref_video:
        rv_path = Path(str(ref_video)).expanduser().resolve()
        rv_info = probe_video(rv_path)
        off = int(shot.get("ref_frame_offset", 0))
        rv_start = int(shot.get("ref_video_start_frame", 0))
        if shot.get("ref_frame_mode", "same_index") == "same_index":
            a_rv = max(0, shot_a + off - rv_start)
            b_rv = a_rv + (shot_b - shot_a)
            seq = read_frame_range_exact(rv_path, rv_info, a_rv, b_rv)
            for idx_k, img_k in enumerate(seq):
                if img_k.shape[:2] != (h, w):
                    img_k = cv2.resize(img_k, (w, h), interpolation=cv2.INTER_CUBIC)
                ref_vid_frames[shot_a + idx_k] = img_k
            ref_fr = seq[0] if seq else frames[rel_a]
        else:
            rv_fi = max(0, int(shot.get("ref_frame", 0)) - rv_start)
            ref_fr = _read_single_frame_exact(rv_path, rv_info, rv_fi)
            if ref_fr.shape[:2] != (h, w):
                ref_fr = cv2.resize(ref_fr, (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        ref_fi = int(shot["ref_frame"])
        if ref_fi not in ref_cache:
            ref_cache[ref_fi] = _read_single_frame_exact(base_video, info, ref_fi)
        ref_fr = ref_cache[ref_fi]
    rois_px = _extract_shot_rois_px(shot, w, h)
    if not rois_px:
        raise ValueError(f"ref_transplant shot missing ROI: {shot.get('id', '?')}")
    x1, y1, x2, y2 = rois_px[0]
    blend_mode = str(shot.get("blend_mode", "brand_and_smear"))
    feather_k = max(3, int(shot.get("feather_px", 15)) | 1)
    fg_protect = str(shot.get("fg_protect", "none"))
    fg_erode_px = max(0, int(shot.get("fg_erode_px", 0)))
    fade_rng = shot.get("fade_in_range")
    line_roi = _clamp_box(shot["fade_roi_px"], w, h) if shot.get("fade_roi_px") else None
    person_masks: list[np.ndarray] | None = None
    if fg_protect == "person" and rel_b > rel_a:
        person_masks = _compute_shot_person_masks(frames[rel_a:rel_b], step=1)
    elif fg_protect == "person_accurate" and rel_b > rel_a:
        person_masks = [get_person_mask(fr, accurate=True) for fr in frames[rel_a:rel_b]]

    for rel in range(rel_a, rel_b):
        fi = span_start + rel
        cur_ref = ref_vid_frames.get(fi, ref_fr)
        cur_c = frames[rel][y1:y2, x1:x2].astype(np.float32)
        ref_c = cur_ref[y1:y2, x1:x2].astype(np.float32)
        if blend_mode == "full_roi":
            m_u8 = np.full((y2 - y1, x2 - x1), 255, dtype=np.uint8)
        else:
            diff = np.mean(np.abs(cur_c - ref_c), axis=2)
            hsv = cv2.cvtColor(frames[rel][y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
            warm = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 42) & (hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 55)
            green = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 50)
            m_u8 = np.where((diff > 18.0) | warm | green, 255, 0).astype(np.uint8)
            m_u8 = cv2.dilate(m_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        if person_masks is not None:
            pm = (person_masks[rel - rel_a][y1:y2, x1:x2] > 0).astype(np.uint8) * 255
            if fg_erode_px > 0:
                k = max(3, (fg_erode_px * 2 + 1) | 1)
                pm = cv2.erode(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            m_u8[pm > 0] = 0
        alpha = cv2.GaussianBlur((m_u8 > 0).astype(np.float32), (feather_k, feather_k), 3.0)
        if fade_rng and line_roi and len(fade_rng) == 2:
            f0, f1 = int(fade_rng[0]), int(fade_rng[1])
            if fi <= f1:
                weight = 1.0 if fi <= f0 else max(0.0, 1.0 - (fi - f0) / float(max(1, f1 - f0)))
                lx1, ly1, lx2, ly2 = line_roi
                oy1, oy2 = max(0, ly1 - y1), min(y2 - y1, ly2 - y1)
                ox1, ox2 = max(0, lx1 - x1), min(x2 - x1, lx2 - x1)
                if oy2 > oy1 and ox2 > ox1:
                    alpha[oy1:oy2, ox1:ox2] *= (1.0 - weight)
        alpha3 = np.clip(alpha, 0.0, 1.0)[:, :, None]
        frames[rel][y1:y2, x1:x2] = np.clip(ref_c * alpha3 + cur_c * (1.0 - alpha3), 0, 255).astype(np.uint8)
    return [(x1, y1, x2, y2)]


def _apply_flow_interp_shot(
    base_video: Path,
    info: VideoInfo,
    frames: list[np.ndarray],
    span_start: int,
    shot: dict[str, Any],
    ref_cache: dict[int, np.ndarray],
) -> list[tuple[int, int, int, int]]:
    """Bidirectional Farneback optical-flow frame interpolation across `[start, end)`."""
    w, h = info.width, info.height
    shot_a, shot_b = int(shot["start"]), int(shot["end"])
    rel_a, rel_b = max(0, shot_a - span_start), min(len(frames), shot_b - span_start)
    if rel_b <= rel_a:
        return []
    prev_idx, next_idx = shot_a - 1, shot_b
    if prev_idx not in ref_cache:
        ref_cache[prev_idx] = _read_single_frame_exact(base_video, info, prev_idx)
    if next_idx not in ref_cache:
        ref_cache[next_idx] = _read_single_frame_exact(base_video, info, next_idx)
    prev_fr = ref_cache[prev_idx]
    next_fr = ref_cache[next_idx]

    hw, hh = max(16, w // 2), max(16, h // 2)
    g0 = cv2.cvtColor(cv2.resize(prev_fr, (hw, hh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(cv2.resize(next_fr, (hw, hh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    fb_params = dict(pyr_scale=0.5, levels=4, winsize=21, iterations=4, poly_n=7, poly_sigma=1.5, flags=0)
    flow_fwd_s = cv2.calcOpticalFlowFarneback(g0, g1, None, **fb_params)
    flow_bwd_s = cv2.calcOpticalFlowFarneback(g1, g0, None, **fb_params)
    scale_x, scale_y = w / float(hw), h / float(hh)
    flow_fwd = cv2.resize(flow_fwd_s, (w, h), interpolation=cv2.INTER_LINEAR)
    flow_bwd = cv2.resize(flow_bwd_s, (w, h), interpolation=cv2.INTER_LINEAR)
    flow_fwd[..., 0] *= scale_x
    flow_fwd[..., 1] *= scale_y
    flow_bwd[..., 0] *= scale_x
    flow_bwd[..., 1] *= scale_y

    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    rois_px = _extract_shot_rois_px(shot, w, h)
    span_len = float(max(1, next_idx - prev_idx))
    feather_k = max(3, int(shot.get("feather_px", 21)) | 1)
    alpha_roi: np.ndarray | None = None
    if rois_px:
        x1, y1, x2, y2 = rois_px[0]
        m = np.zeros((h, w), dtype=np.float32)
        m[y1:y2, x1:x2] = 1.0
        alpha_roi = cv2.GaussianBlur(m, (feather_k, feather_k), 5.0)[:, :, None]

    for rel in range(rel_a, rel_b):
        fi = span_start + rel
        t = (fi - prev_idx) / span_len
        wp = cv2.remap(prev_fr, grid_x - t * flow_fwd[..., 0], grid_y - t * flow_fwd[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        wn = cv2.remap(next_fr, grid_x - (1.0 - t) * flow_bwd[..., 0], grid_y - (1.0 - t) * flow_bwd[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        interp = np.clip((1.0 - t) * wp.astype(np.float32) + t * wn.astype(np.float32), 0, 255)
        if alpha_roi is not None:
            frames[rel] = np.clip(interp * alpha_roi + frames[rel].astype(np.float32) * (1.0 - alpha_roi), 0, 255).astype(np.uint8)
        else:
            frames[rel] = interp.astype(np.uint8)
    return rois_px if rois_px else [(0, 0, w, h)]


def _precompute_bumper_masks(
    base_video: Path,
    info: VideoInfo,
    bumper_shots: list[dict[str, Any]],
) -> dict[str, tuple[tuple[int, int, int, int], list[np.ndarray]]]:
    """Calibrate per-frame bumper masks grouped by `group` key (multi-occurrence when >=3 windows)."""
    by_group: dict[str, list[dict[str, Any]]] = {}
    for s in bumper_shots:
        by_group.setdefault(str(s.get("group", "default")), []).append(s)

    out: dict[str, tuple[tuple[int, int, int, int], list[np.ndarray]]] = {}
    for gname, gshots in by_group.items():
        gshots_s = sorted(gshots, key=lambda x: int(x["start"]))
        extracted = _extract_shot_rois_px(gshots_s[0], info.width, info.height)
        roi = extracted[0] if extracted else _clamp_box(
            [int(info.width * 0.10), int(info.height * 0.02), int(info.width * 0.84), int(info.height * 0.72)],
            info.width,
            info.height,
        )
        rel_len = max(int(s["end"]) - int(s["start"]) for s in gshots_s)
        g_spans = [(int(s["start"]), int(s["end"])) for s in gshots_s]
        raw_by_occ: list[dict[int, np.ndarray]] = []
        for _, _, frs in iter_frame_spans_exact(base_video, info, g_spans):
            raw_by_occ.append({i: fr for i, fr in enumerate(frs)})
        if len(raw_by_occ) >= 3:
            gmasks = calibrate_bumper_masks_multi(raw_by_occ, rel_len, roi)
            for s in gshots_s:
                sid = str(s.get("id", f"{s['start']}_{s['end']}"))
                slen = int(s["end"]) - int(s["start"])
                out[sid] = (roi, gmasks[:slen])
        else:
            for s, d in zip(gshots_s, raw_by_occ):
                sid = str(s.get("id", f"{s['start']}_{s['end']}"))
                frs = [d[i] for i in range(len(d))]
                out[sid] = (roi, calibrate_bumper_masks_single(frs, roi))
    return out


def _apply_bumper_shot(
    pp: _MovingProPainterRunner | None,
    lama: _BatchedLamaMPS,
    frames: list[np.ndarray],
    span_start: int,
    shot: dict[str, Any],
    bmask_entry: tuple[tuple[int, int, int, int], list[np.ndarray]],
) -> list[tuple[int, int, int, int]]:
    roi, masks = bmask_entry
    shot_a, shot_b = int(shot["start"]), int(shot["end"])
    rel_a, rel_b = max(0, shot_a - span_start), min(len(frames), shot_b - span_start)
    sub_frames = frames[rel_a:rel_b]
    if not sub_frames or not masks:
        return []
    sub_masks = [m.copy() for m in masks[: len(sub_frames)]]
    bx1, by1, bx2, by2 = roi
    for idx_m, fr_m in enumerate(sub_frames):
        bm = yg_bouncing_mango_mask(fr_m[by1:by2, bx1:bx2])
        if np.any(bm):
            sub_masks[idx_m] = np.maximum(sub_masks[idx_m], bm)
    if pp is not None:
        _inpaint_window_outside_in(pp, sub_frames, sub_masks, roi)
        if bool(shot.get("clean_swirls", True)) and len(sub_frames) >= 20:
            clean_bumper_entry_swirls(
                pp,
                sub_frames,
                roi,
                start_off=int(shot.get("swirl_start_off", 8)),
                end_off=int(shot.get("swirl_end_off", 23)),
                dilate_px=int(shot.get("swirl_dilate_px", 21)),
            )
    else:
        active = [i for i, m in enumerate(sub_masks) if np.any(m)]
        if active:
            crops = [sub_frames[i][by1:by2, bx1:bx2] for i in active]
            ms = [sub_masks[i] for i in active]
            preds = lama.inpaint_batch(crops, ms, max_subbatch=6)
            for idx_i, orig_c, rep, m_u8 in zip(active, crops, preds, ms):
                rep_h = harmonize_inpaint_patch(orig_c.astype(np.float32), rep.astype(np.float32), m_u8)
                fth = cv2.GaussianBlur((m_u8 > 0).astype(np.float32), (11, 11), 2.5)[:, :, None]
                sub_frames[idx_i][by1:by2, bx1:bx2] = np.clip(
                    rep_h * fth + orig_c.astype(np.float32) * (1.0 - fth), 0, 255
                ).astype(np.uint8)
    return [roi]


def _apply_bouncing_mango_shot(
    pp: _MovingProPainterRunner | None,
    lama: _BatchedLamaMPS | None,
    frames: list[np.ndarray],
    span_start: int,
    shot: dict[str, Any],
    w: int,
    h: int,
    *,
    extra_dilate: int,
) -> list[tuple[int, int, int, int]]:
    shot_a, shot_b = int(shot["start"]), int(shot["end"])
    rel_a, rel_b = max(0, shot_a - span_start), min(len(frames), shot_b - span_start)
    sub_frames = frames[rel_a:rel_b]
    if not sub_frames:
        return []
    rois_px = _extract_shot_rois_px(shot, w, h)
    roi = rois_px[0] if rois_px else _clamp_box((0, 0, w, int(h * 0.85)), w, h)
    bx1, by1, bx2, by2 = roi
    dil = int(shot.get("dilate_px", 29)) + extra_dilate
    max_area = int(shot.get("max_area_px", 85000))
    masks = [
        yg_bouncing_mango_mask(fr[by1:by2, bx1:bx2], dilate_px=dil, max_area_px=max_area)
        for fr in sub_frames
    ]
    active = [i for i, m in enumerate(masks) if np.any(m)]
    if not active:
        return []
    if pp is not None and len(sub_frames) >= 4:
        ctx_a, ctx_b = max(0, active[0] - 4), min(len(sub_frames), active[-1] + 5)
        ctx_f = sub_frames[ctx_a:ctx_b]
        ctx_m = masks[ctx_a:ctx_b]
        _inpaint_window_outside_in(pp, ctx_f, ctx_m, roi, max_chunk=20)
        frames[rel_a + ctx_a : rel_a + ctx_b] = ctx_f
    elif lama is not None:
        crops = [sub_frames[i][by1:by2, bx1:bx2] for i in active]
        ms = [masks[i] for i in active]
        preds = lama.inpaint_batch(crops, ms, max_subbatch=6)
        for idx_i, orig_c, rep, m_u8 in zip(active, crops, preds, ms):
            rep_h = harmonize_inpaint_patch(orig_c.astype(np.float32), rep.astype(np.float32), m_u8)
            fth = cv2.GaussianBlur((m_u8 > 0).astype(np.float32), (11, 11), 2.5)[:, :, None]
            sub_frames[idx_i][by1:by2, bx1:bx2] = np.clip(
                rep_h * fth + orig_c.astype(np.float32) * (1.0 - fth), 0, 255
            ).astype(np.uint8)
    ys_all, xs_all = np.where(np.logical_or.reduce([masks[i] > 0 for i in active]))
    return [_clamp_box((bx1 + int(xs_all.min()), by1 + int(ys_all.min()), bx1 + int(xs_all.max()), by1 + int(ys_all.max())), w, h)]


def _load_floating_template(base_video: Path, info: VideoInfo, shot: dict[str, Any], ref_cache: dict[int, np.ndarray]) -> np.ndarray:
    t_img = shot.get("template_image")
    if t_img:
        arr = cv2.imread(str(Path(str(t_img)).expanduser().resolve()), cv2.IMREAD_COLOR)
        if arr is None:
            raise RuntimeError(f"Could not read template_image: {t_img}")
        return arr
    fi = int(shot["template_frame"])
    if fi not in ref_cache:
        ref_cache[fi] = _read_single_frame_exact(base_video, info, fi)
    x1, y1, x2, y2 = _resolve_roi_px(shot["template_roi_px"], info.width, info.height, normalized=False)
    return ref_cache[fi][y1:y2, x1:x2].copy()


def _build_floating_tmpl_mask(tmpl_bgr: np.ndarray, mask_mode: str, dilate_px: int) -> np.ndarray:
    th, tw = tmpl_bgr.shape[:2]
    if mask_mode == "solid_rect":
        return np.full((th, tw), 255, dtype=np.uint8)
    g = cv2.cvtColor(tmpl_bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    thr = max(12.0, float(np.percentile(mag, 72)))
    m = (mag >= thr).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cv2.drawContours(m, cnts, -1, 255, cv2.FILLED)
    dk = max(3, dilate_px | 1)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk)))


def _track_floating_in_span(
    sub_frames: list[np.ndarray],
    tmpls: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    search_roi: tuple[int, int, int, int],
    min_score: float,
) -> list[tuple[int, int, str, float] | None]:
    sx1, sy1, sx2, sy2 = search_roi
    sw_r, sh_r = sx2 - sx1, sy2 - sy1
    half_tmpls = {}
    for k, (tx, ty, _) in tmpls.items():
        hw_t = max(8, tx.shape[1] // 2)
        hh_t = max(8, tx.shape[0] // 2)
        half_tmpls[k] = (
            cv2.resize(tx, (hw_t, hh_t), interpolation=cv2.INTER_AREA),
            cv2.resize(ty, (hw_t, hh_t), interpolation=cv2.INTER_AREA),
        )
    raw: list[tuple[int, int, str, float] | None] = []
    for fr in sub_frames:
        sub = fr[sy1:sy2, sx1:sx2]
        sub_h = cv2.resize(sub, (max(8, sw_r // 2), max(8, sh_r // 2)), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(sub_h, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        best = (-1.0, (0, 0), "")
        for k, (htx, hty) in half_tmpls.items():
            if gx.shape[0] < htx.shape[0] or gx.shape[1] < htx.shape[1]:
                continue
            sc, loc = _match_sobel_bipolar(gx, gy, htx, hty)
            if sc > best[0]:
                best = (sc, loc, k)
        if best[0] < min_score or not best[2]:
            raw.append(None)
            continue
        k = best[2]
        tx, ty, _ = tmpls[k]
        th, tw = tx.shape[:2]
        lx0, ly0 = sx1 + best[1][0] * 2, sy1 + best[1][1] * 2
        wx1, wy1 = max(sx1, lx0 - 16), max(sy1, ly0 - 16)
        wx2, wy2 = min(sx2, lx0 + tw + 16), min(sy2, ly0 + th + 16)
        if wx2 - wx1 >= tw and wy2 - wy1 >= th:
            wg = cv2.cvtColor(fr[wy1:wy2, wx1:wx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
            sc_f, ml_f = _match_sobel_bipolar(cv2.Sobel(wg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(wg, cv2.CV_32F, 0, 1, ksize=3), tx, ty)
            lx0, ly0 = wx1 + ml_f[0], wy1 + ml_f[1]
            best = (sc_f, (0, 0), k)
        raw.append((lx0, ly0, k, float(best[0])))

    # Bridge up to 12-frame low-contrast dips ONLY within the same shot (mean_absdiff < 22.0)
    n = len(raw)
    small = [cv2.resize(fr, (160, 90), interpolation=cv2.INTER_AREA) for fr in sub_frames]
    filled = list(raw)
    for i in range(n):
        if filled[i] is not None:
            continue
        prev_i = next((j for j in range(i - 1, max(-1, i - 13), -1) if raw[j] is not None), None)
        next_i = next((j for j in range(i + 1, min(n, i + 13)) if raw[j] is not None), None)
        if prev_i is not None and next_i is not None and raw[prev_i][2] == raw[next_i][2]:  # type: ignore[index]
            if float(np.mean(cv2.absdiff(small[prev_i], small[next_i]))) < 22.0:
                p, q = raw[prev_i], raw[next_i]
                assert p is not None and q is not None
                t = (i - prev_i) / float(next_i - prev_i)
                filled[i] = (int(round(p[0] + t * (q[0] - p[0]))), int(round(p[1] + t * (q[1] - p[1]))), p[2], 0.0)
    out: list[tuple[int, int, str, float] | None] = []
    for i in range(n):
        if filled[i] is None:
            out.append(None)
            continue
        k = filled[i][2]  # type: ignore[index]
        nbrs = [filled[j] for j in range(max(0, i - 2), min(n, i + 3)) if filled[j] is not None and filled[j][2] == k]  # type: ignore[index]
        mx = int(round(float(np.median([nb[0] for nb in nbrs]))))  # type: ignore[index]
        my = int(round(float(np.median([nb[1] for nb in nbrs]))))  # type: ignore[index]
        out.append((mx, my, k, filled[i][3]))  # type: ignore[index]
    return out


def _split_floating_subruns(
    sub_frames: list[np.ndarray],
    locs: list[tuple[int, int, str, float] | None],
    active: list[int],
    *,
    max_gap: int = 6,
    max_len: int = 36,
    max_drift_px: int = 220,
    cut_diff: float = 22.0,
) -> list[list[int]]:
    """Split tracked floating indices into same-shot, spatially bounded sub-runs."""
    if not active:
        return []
    small = {i: cv2.resize(sub_frames[i], (160, 90), interpolation=cv2.INTER_AREA) for i in active}
    runs: list[list[int]] = [[active[0]]]
    xs = [locs[active[0]][0]]  # type: ignore[index]
    ys = [locs[active[0]][1]]  # type: ignore[index]
    for idx in active[1:]:
        prev = runs[-1][-1]
        lx, ly = locs[idx][0], locs[idx][1]  # type: ignore[index]
        is_cut = float(np.mean(cv2.absdiff(small[prev], small[idx]))) > cut_diff
        nx_span = max(max(xs), lx) - min(min(xs), lx)
        ny_span = max(max(ys), ly) - min(min(ys), ly)
        if (idx - prev > max_gap) or is_cut or len(runs[-1]) >= max_len or nx_span > max_drift_px or ny_span > max_drift_px:
            runs.append([idx])
            xs, ys = [lx], [ly]
        else:
            runs[-1].append(idx)
            xs.append(lx)
            ys.append(ly)
    return runs


def _inpaint_floating_subrun(
    sub_frames: list[np.ndarray],
    run: list[int],
    locs: list[tuple[int, int, str, float] | None],
    tmpls: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    th: int,
    tw: int,
    w: int,
    h: int,
    *,
    pp: _MovingProPainterRunner | None,
    lama: _BatchedLamaMPS | None,
    use_lama_only: bool,
    pp_max_side: int | None = None,
) -> tuple[int, int, int, int] | None:
    boxes = [(locs[i][0], locs[i][1], locs[i][0] + tw, locs[i][1] + th) for i in run]  # type: ignore[index]
    rx1, ry1, rx2, ry2 = _union_boxes(boxes, w, h, pad=44)
    rw = min(w, ((rx2 - rx1 + 7) // 8) * 8)
    rh = min(h, ((ry2 - ry1 + 7) // 8) * 8)
    rx1 = max(0, min(w - rw, rx1))
    ry1 = max(0, min(h - rh, ry1))

    crops: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    for i in run:
        lx, ly, k, _ = locs[i]  # type: ignore[misc]
        tmask = tmpls[k][2]
        m_i = np.zeros((rh, rw), dtype=np.uint8)
        dx1, dy1 = max(0, lx - rx1), max(0, ly - ry1)
        dx2, dy2 = min(rw, lx - rx1 + tw), min(rh, ly - ry1 + th)
        sx1_t, sy1_t = dx1 - (lx - rx1), dy1 - (ly - ry1)
        if dx2 > dx1 and dy2 > dy1:
            m_i[dy1:dy2, dx1:dx2] = tmask[sy1_t : sy1_t + (dy2 - dy1), sx1_t : sx1_t + (dx2 - dx1)]
        crops.append(sub_frames[i][ry1 : ry1 + rh, rx1 : rx1 + rw].copy())
        masks.append(m_i)

    if not use_lama_only and pp is not None and len(run) >= 4:
        if pp_max_side and pp_max_side > 0:
            sc = min(1.0, float(pp_max_side) / float(max(rw, rh)))
            pw = max(64, int(round(rw * sc / 8.0)) * 8)
            ph = max(64, int(round(rh * sc / 8.0)) * 8)
            if (pw, ph) != (rw, rh):
                pp_c = [cv2.resize(c, (pw, ph), interpolation=cv2.INTER_AREA) for c in crops]
                pp_m = [cv2.resize(m, (pw, ph), interpolation=cv2.INTER_NEAREST) for m in masks]
                pp_p = pp.inpaint_clip(pp_c, pp_m, neighbor_stride=6, ref_stride=10)
                preds = [cv2.resize(p, (rw, rh), interpolation=cv2.INTER_CUBIC) for p in pp_p]
            else:
                preds = pp.inpaint_clip(crops, masks, neighbor_stride=6, ref_stride=10)
        else:
            preds = propainter_adaptive_clip(pp, crops, masks, max_w=448, max_h=240, scale=0.75, base_step=1, max_kf_chunk=16)
    elif lama is not None:
        preds = lama.inpaint_batch(crops, masks, max_subbatch=4)
    else:
        return None

    sub_y0 = max(0, int(h * 0.80) - ry1)
    for idx_i, orig_c, rep, m_u8 in zip(run, crops, preds, masks):
        if not np.any(m_u8):
            continue
        m_use = m_u8.copy()
        if sub_y0 < rh:
            gray_s = cv2.cvtColor(orig_c[sub_y0:, :], cv2.COLOR_BGR2GRAY)
            white_sub = (gray_s > 215).astype(np.uint8) * 255
            m_use[sub_y0:, :][white_sub > 0] = 0
        rep_h = harmonize_inpaint_patch(orig_c.astype(np.float32), rep.astype(np.float32), m_use)
        fth = cv2.GaussianBlur((m_use > 0).astype(np.float32), (11, 11), 2.5)
        fth = np.clip(np.maximum(fth, (m_use > 0).astype(np.float32) * 0.96), 0.0, 1.0)[:, :, None]
        sub_frames[idx_i][ry1 : ry1 + rh, rx1 : rx1 + rw] = np.clip(
            rep_h * fth + orig_c.astype(np.float32) * (1.0 - fth), 0, 255
        ).astype(np.uint8)
    return (rx1, ry1, rx1 + rw, ry1 + rh)


def _fit_sweep_locs(
    locs: list[tuple[int, int, str, float] | None],
    tw: int,
    th: int,
    w: int,
    h: int,
) -> list[tuple[int, int, str, float] | None]:
    by_key: dict[str, list[tuple[int, int, int, float]]] = {}
    for i, lc in enumerate(locs):
        if lc is not None:
            by_key.setdefault(lc[2], []).append((i, lc[0], lc[1], float(lc[3])))
    if not by_key:
        return locs
    best_key = max(by_key.keys(), key=lambda k: len(by_key[k]))
    hits = by_key[best_key]
    if len(hits) < 6:
        return locs
    fitted = _fit_floating_coords(hits, 0, len(locs), tw, th, w, h)
    out: list[tuple[int, int, str, float] | None] = [None] * len(locs)
    for rel, px, py in fitted:
        out[rel] = (px, py, best_key, 1.0)
    return out


def _apply_floating_sweep_shot(
    base_video: Path,
    info: VideoInfo,
    pp: _MovingProPainterRunner | None,
    lama: _BatchedLamaMPS | None,
    frames: list[np.ndarray],
    span_start: int,
    shot: dict[str, Any],
    ref_cache: dict[int, np.ndarray],
    *,
    extra_dilate: int,
) -> list[tuple[int, int, int, int]]:
    w, h = info.width, info.height
    shot_a, shot_b = int(shot["start"]), int(shot["end"])
    rel_a, rel_b = max(0, shot_a - span_start), min(len(frames), shot_b - span_start)
    sub_frames = frames[rel_a:rel_b]
    if not sub_frames:
        return []
    tmpl_bgr = _load_floating_template(base_video, info, shot, ref_cache)
    orient = str(shot.get("orientation", "both")).lower()
    mask_mode = str(shot.get("mask_mode", "template_edges")).lower()
    dil = int(shot.get("dilate_px", 15)) + extra_dilate
    min_score = float(shot.get("min_score", 0.16))
    use_lama_only = bool(shot.get("use_lama", False))
    pp_max_side = int(shot["pp_max_side"]) if shot.get("pp_max_side") else None
    raw_mask_img = (
        cv2.imread(str(Path(str(shot["mask_image"])).expanduser().resolve()), cv2.IMREAD_GRAYSCALE)
        if shot.get("mask_image")
        else None
    )

    th, tw = tmpl_bgr.shape[:2]
    tmpls: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for key, src_t in (("mirrored", tmpl_bgr), ("normal", cv2.flip(tmpl_bgr, 1))):
        if orient != "both" and orient != key:
            continue
        tg = cv2.cvtColor(src_t, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if raw_mask_img is not None:
            m_src = raw_mask_img if key == "mirrored" else cv2.flip(raw_mask_img, 1)
            if m_src.shape[:2] != (th, tw):
                m_src = cv2.resize(m_src, (tw, th), interpolation=cv2.INTER_NEAREST)
            m_use = (m_src > 127).astype(np.uint8) * 255
        else:
            m_use = _build_floating_tmpl_mask(src_t, mask_mode, dil)
        tmpls[key] = (
            cv2.Sobel(tg, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(tg, cv2.CV_32F, 0, 1, ksize=3),
            m_use,
        )
    s_roi = _resolve_roi_px(shot["search_roi_px"], w, h, normalized=False) if shot.get("search_roi_px") is not None else (0, 0, w, h)
    locs = _track_floating_in_span(sub_frames, tmpls, s_roi, min_score)
    fit_traj = bool(shot.get("fit_trajectory", False))
    if fit_traj:
        locs = _fit_sweep_locs(locs, tw, th, w, h)
    active = [i for i, lc in enumerate(locs) if lc is not None]
    if not active:
        return []

    runs = [active[j : j + 64] for j in range(0, len(active), 64)] if fit_traj else _split_floating_subruns(sub_frames, locs, active)
    hits: list[tuple[int, int, int, int]] = []
    for run in runs:
        box = _inpaint_floating_subrun(
            sub_frames, run, locs, tmpls, th, tw, w, h,
            pp=pp, lama=lama, use_lama_only=use_lama_only, pp_max_side=pp_max_side,
        )
        if box is not None:
            hits.append(box)
    return hits


def build_plan_sheets(base_video: Path, out_dir: Path, *, cols: int = 4) -> dict[str, Any]:
    """Phase 1: export labeled discover contact sheets once for a video."""
    return generate_sheets(base_video, out_dir, mode="discover", cols=cols)


def _render_one_span(
    src: Path,
    info: VideoInfo,
    ga: int,
    gb: int,
    slist: list[dict[str, Any]],
    frames: list[np.ndarray],
    *,
    chunks_dir: Path,
    lama: _BatchedLamaMPS | None,
    pp_runner: _MovingProPainterRunner | None,
    bumper_masks: dict[str, tuple[tuple[int, int, int, int], list[np.ndarray]]],
    ref_cache: dict[int, np.ndarray],
    extra_dilate: int,
    tracker: str,
) -> dict[str, Any] | None:
    span_id = f"span_{ga:06d}_{gb:06d}"
    if not frames:
        return None
    rois_all: list[tuple[int, int, int, int]] = []
    modes_used: list[str] = []
    shot_rois: list[dict[str, Any]] = []
    for s in slist:
        m = str(s["mode"]).lower()
        modes_used.append(m)
        hits = _dispatch_shot_mode(
            src, info, frames, ga, s, m,
            lama=lama, pp_runner=pp_runner, bumper_masks=bumper_masks,
            ref_cache=ref_cache, extra_dilate=extra_dilate, tracker=tracker,
        )
        rois_all.extend(hits)
        if hits:
            shot_rois.append({
                "id": str(s["id"]),
                "mode": m,
                "start": int(s["start"]),
                "end": int(s["end"]),
                "audit_roi_px": list(_union_boxes(hits, info.width, info.height, pad=40)),
            })

    chunk_mp4 = chunks_dir / f"{span_id}.mp4"
    _write_shot_chunk(frames, info, chunk_mp4)
    _clear_mps()
    return {
        "span_id": span_id,
        "start": ga,
        "end": ga + len(frames),
        "chunk_path": str(chunk_mp4),
        "modes": sorted(set(modes_used)),
        "audit_roi_px": list(_union_boxes(rois_all, info.width, info.height, pad=48)),
        "shots": shot_rois,
    }


def _dispatch_shot_mode(
    src: Path,
    info: VideoInfo,
    frames: list[np.ndarray],
    ga: int,
    shot: dict[str, Any],
    mode: str,
    *,
    lama: _BatchedLamaMPS | None,
    pp_runner: _MovingProPainterRunner | None,
    bumper_masks: dict[str, tuple[tuple[int, int, int, int], list[np.ndarray]]],
    ref_cache: dict[int, np.ndarray],
    extra_dilate: int,
    tracker: str,
) -> list[tuple[int, int, int, int]]:
    if mode == "sam2":
        assert lama is not None
        return _apply_sam2_shot(lama, frames, ga, shot, info.width, info.height, extra_dilate=extra_dilate, tracker=tracker)
    if mode == "solid_lama":
        return _apply_solid_lama_shot(lama, frames, ga, shot, info.width, info.height, extra_dilate=extra_dilate, pp_runner=pp_runner)
    if mode == "ref_transplant":
        return _apply_ref_transplant_shot(src, info, frames, ga, shot, ref_cache)
    if mode == "bumper_propainter":
        sid = str(shot["id"])
        if sid not in bumper_masks:
            return []
        return _apply_bumper_shot(pp_runner, lama, frames, ga, shot, bumper_masks[sid])
    if mode == "bouncing_mango":
        return _apply_bouncing_mango_shot(pp_runner, lama, frames, ga, shot, info.width, info.height, extra_dilate=extra_dilate)
    if mode == "floating_sweep":
        return _apply_floating_sweep_shot(src, info, pp_runner, lama, frames, ga, shot, ref_cache, extra_dilate=extra_dilate)
    if mode == "flow_interp":
        return _apply_flow_interp_shot(src, info, frames, ga, shot, ref_cache)
    if mode == "planar_biharmonic":
        return _apply_planar_biharmonic_shot(frames, ga, shot, info.width, info.height)
    if mode == "aligned_plate":
        return _apply_aligned_plate_shot(src, info, frames, ga, shot, ref_cache)
    if mode == "floating_unblend":
        return _apply_floating_unblend_shot(frames, ga, shot, info.width, info.height)
    if mode == "face_donor":
        return _apply_face_donor_shot(src, info, frames, ga, shot)
    raise ValueError(f"Unsupported patch mode: {mode!r}")


def _apply_planar_biharmonic_shot(
    frames: list[np.ndarray],
    span_start: int,
    shot: dict[str, Any],
    w: int,
    h: int,
) -> list[tuple[int, int, int, int]]:
    from vidclean.vfx_clean import inpaint_biharmonic_grain

    shot_a, shot_b = int(shot["start"]), int(shot["end"])
    rel_a, rel_b = max(0, shot_a - span_start), min(len(frames), shot_b - span_start)
    rois = _extract_shot_rois_px(shot, w, h)
    mask_mode = str(shot.get("mask_mode", "organic_poly"))
    delta_e = float(shot.get("delta_e_max", 14.0))
    ds = int(shot.get("downsample", 2))
    g_sig = float(shot.get("grain_sigma", 2.2))
    fth_px = float(shot.get("feather_px", 6.0))
    poly = shot.get("polygon_px")
    for rel in range(rel_a, rel_b):
        fi = span_start + rel
        m_full = np.zeros((h, w), dtype=np.uint8)
        if poly and len(poly) >= 3:
            pts = np.array(poly, dtype=np.int32)
            cv2.fillPoly(m_full, [pts], 255)
        else:
            for x1, y1, x2, y2 in rois:
                if mask_mode == "ellipse":
                    cv2.ellipse(m_full, ((x1 + x2) // 2, (y1 + y2) // 2), (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2)), 0, 0, 360, 255, -1)
                elif mask_mode == "rect":
                    m_full[y1:y2, x1:x2] = 255
                else:
                    sub = _build_solid_mask(
                        frames[rel][y1:y2, x1:x2],
                        mask_mode,
                        dilate_px=int(shot.get("dilate_px", 15)),
                        outlier_de=float(shot.get("outlier_de", 11.0)),
                    )
                    m_full[y1:y2, x1:x2] = np.maximum(m_full[y1:y2, x1:x2], sub)
        if np.any(m_full):
            frames[rel] = inpaint_biharmonic_grain(
                frames[rel], m_full, downsample=ds, delta_e_max=delta_e, grain_sigma=g_sig, feather_px=fth_px, seed=fi
            )
    return rois


def _apply_aligned_plate_shot(
    base_video: Path,
    info: VideoInfo,
    frames: list[np.ndarray],
    span_start: int,
    shot: dict[str, Any],
    ref_cache: dict[int, np.ndarray],
) -> list[tuple[int, int, int, int]]:
    from vidclean.vfx_clean import aligned_plate_composite

    w, h = info.width, info.height
    shot_a, shot_b = int(shot["start"]), int(shot["end"])
    rel_a, rel_b = max(0, shot_a - span_start), min(len(frames), shot_b - span_start)
    rois = _extract_shot_rois_px(shot, w, h)
    ref_video = shot.get("ref_video")
    rv_start = int(shot.get("ref_video_start_frame", 0))
    ref_raw_fi = int(shot.get("ref_raw_frame", shot.get("ref_frame", 0)))
    ref_cln_fi = int(shot.get("ref_clean_frame", ref_raw_fi))
    if ref_video:
        rvp = Path(str(ref_video)).expanduser().resolve()
        rvi = probe_video(rvp)
        ref_raw = _read_single_frame_exact(rvp, rvi, max(0, ref_raw_fi - rv_start))
        ref_cln = _read_single_frame_exact(rvp, rvi, max(0, ref_cln_fi - rv_start)) if not shot.get("ref_clean_image") else cv2.imread(str(shot["ref_clean_image"]), cv2.IMREAD_COLOR)
    else:
        if ref_raw_fi not in ref_cache:
            ref_cache[ref_raw_fi] = _read_single_frame_exact(base_video, info, ref_raw_fi)
        ref_raw = ref_cache[ref_raw_fi]
        if shot.get("ref_clean_image"):
            ref_cln = cv2.imread(str(shot["ref_clean_image"]), cv2.IMREAD_COLOR)
        else:
            if ref_cln_fi not in ref_cache:
                ref_cache[ref_cln_fi] = _read_single_frame_exact(base_video, info, ref_cln_fi)
            ref_cln = ref_cache[ref_cln_fi]
    fg_box = shot.get("fg_coarse_box_px")
    fg_u8 = None
    if fg_box and len(fg_box) == 4:
        fx1, fy1, fx2, fy2 = _clamp_box(fg_box, w, h)
        fg_u8 = np.zeros((h, w), dtype=np.uint8)
        fg_u8[fy1:fy2, fx1:fx2] = 255
    m_full = np.zeros((h, w), dtype=np.uint8)
    for x1, y1, x2, y2 in rois:
        m_full[y1:y2, x1:x2] = 255
    ex_u8 = (m_full | fg_u8) if fg_u8 is not None else m_full
    sh_xy = shot.get("static_shift")
    shift_after = shot.get("static_shift_after_frame")
    fill_l = bool(shot.get("fill_left_fg", False))
    for rel in range(rel_a, rel_b):
        fi = span_start + rel
        cur_sh = None
        if sh_xy is not None:
            if shift_after is None or fi >= int(shift_after):
                cur_sh = (float(sh_xy[0]), float(sh_xy[1]))
            else:
                cur_sh = (0.0, 0.0)
        frames[rel] = aligned_plate_composite(
            frames[rel], ref_raw, ref_cln, m_full, fg_coarse_u8=fg_u8, ecc_exclude_u8=ex_u8,
            diff_low=float(shot.get("diff_low", 6.0)), diff_high=float(shot.get("diff_high", 18.0)),
            feather_px=int(shot.get("feather_px", 5)),
            static_shift=cur_sh, fill_left_fg=fill_l,
        )
    return rois


def _load_floating_stroke_mask(tmpl: np.ndarray, shot: dict[str, Any], mirrored: bool) -> np.ndarray:
    th, tw = tmpl.shape[:2]
    mask_path = shot.get("mask_image")
    if mask_path:
        raw_m = cv2.imread(str(Path(str(mask_path)).expanduser().resolve()), cv2.IMREAD_GRAYSCALE)
        if raw_m is not None:
            if mirrored:
                raw_m = cv2.flip(raw_m, 1)
            if raw_m.shape[:2] != (th, tw):
                raw_m = cv2.resize(raw_m, (tw, th), interpolation=cv2.INTER_NEAREST)
            return (raw_m > 127).astype(np.uint8) * 255
    tg = cv2.cvtColor(tmpl, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tx, ty = cv2.Sobel(tg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(tg, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(tx * tx + ty * ty)
    stroke = (mag > float(np.percentile(mag, 70))).astype(np.uint8) * 255
    return cv2.dilate(stroke, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))


def _fit_floating_coords(
    raw_hits: list[tuple[int, int, int, float]],
    rel_a: int,
    rel_b: int,
    tw: int,
    th: int,
    w: int,
    h: int,
) -> list[tuple[int, int, int]]:
    scores = [s for _, _, _, s in raw_hits]
    thr = max(0.25, float(np.median(scores)))
    inliers = [h_item for h_item in raw_hits if h_item[3] >= thr]
    if len(inliers) < 4:
        inliers = raw_hits
    deg = min(2, len(inliers) - 1)
    rs = np.array([h_item[0] for h_item in inliers], dtype=np.float64)
    xs = np.array([h_item[1] for h_item in inliers], dtype=np.float64)
    ys = np.array([h_item[2] for h_item in inliers], dtype=np.float64)
    fx, fy = np.polyfit(rs, xs, deg), np.polyfit(rs, ys, deg)
    coords: list[tuple[int, int, int]] = []
    for rel in range(rel_a, rel_b):
        px, py = int(round(float(np.polyval(fx, rel)))), int(round(float(np.polyval(fy, rel))))
        if 0 <= px and 0 <= py and px + tw <= w and py + th <= h:
            coords.append((rel, px, py))
    return coords


def _estimate_temporal_bg(
    frames: list[np.ndarray],
    valid_coords: list[tuple[int, int, int]],
    stroke: np.ndarray,
    tw: int,
    th: int,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Estimate unoccluded background from distant frames in the same shot; fallback to Telea."""
    stroke_bool = stroke > 0
    ring = (cv2.dilate(stroke, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0) & (~stroke_bool)
    bgs: list[np.ndarray] = []
    weights = np.full(len(valid_coords), 0.15, dtype=np.float32)
    h_f, w_f = frames[0].shape[:2]
    for idx, (rel, px, py) in enumerate(valid_coords):
        p_crop = frames[rel][py : py + th, px : px + tw]
        telea = cv2.inpaint(p_crop, stroke, 5, cv2.INPAINT_TELEA).astype(np.float32)
        cands = [c for c in valid_coords if abs(c[0] - rel) >= 8]
        cands.sort(key=lambda c: -abs(c[0] - rel))
        cands = cands[:6]
        if len(cands) < 2:
            bgs.append(telea)
            continue
        stack = np.full((len(cands), th, tw, 3), np.nan, dtype=np.float32)
        for ci, (r2, x2, y2) in enumerate(cands):
            occ = np.zeros((h_f, w_f), dtype=bool)
            occ[y2 : y2 + th, x2 : x2 + tw] = stroke_bool
            sub_occ = occ[py : py + th, px : px + tw]
            fr2_crop = frames[r2][py : py + th, px : px + tw].astype(np.float32)
            stack[ci][~sub_occ] = fr2_crop[~sub_occ]
        has_any = np.any(~np.isnan(stack[:, :, :, 0]), axis=0)
        bg_med = telea.copy()
        if np.any(has_any):
            with np.errstate(all="ignore"):
                med_vals = np.nanmedian(stack, axis=0)
            valid_m = ~np.isnan(med_vals[:, :, 0])
            bg_med[valid_m] = med_vals[valid_m]
        if np.any(ring) and float(np.median(np.abs(bg_med[ring] - p_crop[ring].astype(np.float32)))) < 12.0:
            bgs.append(bg_med)
            weights[idx] = 1.0
        else:
            bgs.append(telea)
    return bgs, weights


def _apply_floating_unblend_shot(
    frames: list[np.ndarray],
    span_start: int,
    shot: dict[str, Any],
    w: int,
    h: int,
) -> list[tuple[int, int, int, int]]:
    from vidclean.vfx_clean import solve_multiframe_matte, unblend_floating_patch

    shot_a, shot_b = int(shot["start"]), int(shot["end"])
    rel_a, rel_b = max(0, shot_a - span_start), min(len(frames), shot_b - span_start)
    tmpl = cv2.imread(str(Path(str(shot["template_image"])).expanduser().resolve()), cv2.IMREAD_COLOR)
    if tmpl is None:
        return []
    mirrored = str(shot.get("orientation", "normal")) == "mirrored"
    if mirrored:
        tmpl = cv2.flip(tmpl, 1)
    th, tw = tmpl.shape[:2]
    rois = _extract_shot_rois_px(shot, w, h)
    sx1, sy1, sx2, sy2 = rois[0] if rois else (0, 0, w, h)
    stroke = _load_floating_stroke_mask(tmpl, shot, mirrored)
    tg = cv2.cvtColor(tmpl, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tx, ty = cv2.Sobel(tg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(tg, cv2.CV_32F, 0, 1, ksize=3)
    raw_hits: list[tuple[int, int, int, float]] = []
    min_sc = float(shot.get("min_score", 0.12))
    for rel in range(rel_a, rel_b):
        sub_g = cv2.cvtColor(frames[rel][sy1:sy2, sx1:sx2], cv2.COLOR_BGR2GRAY).astype(np.float32)
        if sub_g.shape[0] <= th or sub_g.shape[1] <= tw:
            continue
        ix, iy = cv2.Sobel(sub_g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sub_g, cv2.CV_32F, 0, 1, ksize=3)
        score, loc = _match_sobel_bipolar(ix, iy, tx, ty)
        if score >= min_sc:
            raw_hits.append((rel, sx1 + loc[0], sy1 + loc[1], float(score)))
    if bool(shot.get("fit_trajectory", True)) and len(raw_hits) >= 6:
        coords = _fit_floating_coords(raw_hits, rel_a, rel_b, tw, th, w, h)
    else:
        coords = [(r, px, py) for r, px, py, _ in raw_hits]
    patches, valid_coords = [], []
    for rel, px, py in coords:
        p_crop = frames[rel][py : py + th, px : px + tw]
        if p_crop.shape[:2] != (th, tw):
            continue
        valid_coords.append((rel, px, py))
        patches.append(p_crop.astype(np.float32))
    if len(patches) < 5:
        return []
    bgs, fw = _estimate_temporal_bg(frames, valid_coords, stroke, tw, th)
    t_map, m_map = solve_multiframe_matte(np.stack(patches, axis=0), np.stack(bgs, axis=0), stroke, frame_weights=fw)
    auto_g = bool(shot.get("auto_gain", True))
    for rel, px, py in valid_coords:
        frames[rel] = unblend_floating_patch(frames[rel], px, py, t_map, m_map, stroke, auto_gain=auto_g)
    return [(sx1, sy1, sx2, sy2)]


def _apply_face_donor_shot(
    base_video: Path,
    info: VideoInfo,
    frames: list[np.ndarray],
    span_start: int,
    shot: dict[str, Any],
) -> list[tuple[int, int, int, int]]:
    from vidclean.vfx_clean import extract_audio_envelope, face_donor_mouth_restore

    donor_video = Path(str(shot.get("donor_video", base_video))).expanduser().resolve()
    d_info = probe_video(donor_video)
    d_start = int(shot.get("donor_start_frame", shot["start"]))
    d_end = int(shot.get("donor_end_frame", shot["end"]))
    dv_off = int(shot.get("donor_video_start_frame", 0))
    d_off = max(0, d_start - dv_off)
    donor_seq = read_frame_range_exact(donor_video, d_info, d_off, max(1, d_end - dv_off))
    full_env = extract_audio_envelope(donor_video, d_info.fps, d_off + len(donor_seq))
    audio_env = full_env[d_off : d_off + len(donor_seq)]
    b_a = int(shot["bumper_start"]) - d_start
    b_b = int(shot["bumper_end"]) - d_start
    rois = _extract_shot_rois_px(shot, info.width, info.height)
    bx1, by1, bx2, by2 = rois[0] if rois else (0, 0, info.width, info.height)
    b_masks = {}
    base_seq = [fr.copy() for fr in donor_seq]
    for fi in range(max(0, b_a), min(len(donor_seq), b_b)):
        g_fi = d_start + fi
        rel = g_fi - span_start
        if 0 <= rel < len(frames):
            base_seq[fi] = frames[rel]
        m = np.zeros((info.height, info.width), dtype=np.uint8)
        m[by1:by2, bx1:bx2] = 255
        b_masks[fi] = m
    restored, _ = face_donor_mouth_restore(donor_seq, audio_env, max(0, b_a), min(len(donor_seq), b_b), b_masks, base_seq)
    for fi in range(max(0, b_a), min(len(donor_seq), b_b)):
        rel = (d_start + fi) - span_start
        if 0 <= rel < len(frames):
            frames[rel] = restored[fi]
    return [(bx1, by1, bx2, by2)]


def _span_spec_hash(slist: list[dict[str, Any]], extra_dilate: int, tracker: str) -> str:
    payload = {"slist": slist, "extra_dilate": extra_dilate, "tracker": tracker}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _prune_stale_spans(
    prev_entries: dict[str, dict[str, Any]],
    active_ids: set[str],
    chunks_dir: Path,
) -> int:
    pruned = 0
    resolved_dir = chunks_dir.resolve()
    for sid in list(prev_entries.keys()):
        if sid in active_ids:
            continue
        ent = prev_entries.pop(sid)
        cpath = Path(str(ent.get("chunk_path", "")))
        try:
            if cpath.exists() and cpath.resolve().parent == resolved_dir:
                cpath.unlink()
        except OSError:
            pass
        pruned += 1
    return pruned


def render_patches(
    base_video: Path,
    plan_json: Path,
    patch_dir: Path,
    *,
    only_shots: list[tuple[int, int]] | None = None,
    extra_dilate: int = 0,
    tracker: str = "fast",
    force: bool = False,
) -> dict[str, Any]:
    """Phase 2: render disjoint near-lossless CRF 10 patch chunks with incremental `spec_hash` caching."""
    t0 = time.time()
    src = base_video.expanduser().resolve()
    pdir = patch_dir.expanduser().resolve()
    chunks_dir = pdir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    idx_path = pdir / "patch_index.json"

    plan = json.loads(plan_json.expanduser().resolve().read_text(encoding="utf-8"))
    info = probe_video(src)
    total_frames = _count_frames(src)
    validate_edit_plan(plan, info.width, info.height, total_frames)

    shots = list(plan.get("shots") or [])
    for si, s in enumerate(shots):
        s.setdefault("id", f"shot_{si:03d}")
        s.setdefault("mode", "sam2")
        s["start"] = max(0, int(s["start"]))
        s["end"] = min(total_frames, int(s["end"]))

    spans = _group_disjoint_spans(shots)
    prev_entries: dict[str, dict[str, Any]] = {}
    if idx_path.exists():
        prev_entries = {e["span_id"]: e for e in (json.loads(idx_path.read_text(encoding="utf-8")).get("spans") or [])}

    spans_pruned = 0
    if not only_shots:
        active_ids = {f"span_{ga:06d}_{gb:06d}" for ga, gb, _ in spans}
        spans_pruned = _prune_stale_spans(prev_entries, active_ids, chunks_dir)

    candidates = (
        [sp for sp in spans if any(sp[0] < tb and sp[1] > ta for ta, tb in only_shots)]
        if only_shots
        else spans
    )
    span_hashes = {f"span_{ga:06d}_{gb:06d}": _span_spec_hash(sl, extra_dilate, tracker) for ga, gb, sl in candidates}
    target_spans: list[tuple[int, int, list[dict[str, Any]]]] = []
    spans_cached = 0
    for ga, gb, sl in candidates:
        sid = f"span_{ga:06d}_{gb:06d}"
        prev = prev_entries.get(sid)
        if not force and not only_shots and prev and prev.get("spec_hash") == span_hashes[sid] and Path(str(prev.get("chunk_path", ""))).exists():
            spans_cached += 1
        else:
            target_spans.append((ga, gb, sl))

    bumper_needed = [s for _, _, sl in target_spans for s in sl if s["mode"] == "bumper_propainter"]
    needs_pp = bool(bumper_needed) or any(
        (s["mode"] in ("bouncing_mango", "floating_sweep")) or (s["mode"] == "solid_lama" and s.get("use_propainter"))
        for _, _, sl in target_spans for s in sl
    )
    bumper_masks = _precompute_bumper_masks(src, info, bumper_needed) if bumper_needed else {}
    pp_runner: _MovingProPainterRunner | None = None
    if needs_pp:
        try:
            pp_runner = _MovingProPainterRunner()
        except Exception as exc:
            print(f"[vidclean:patch] ProPainter unavailable ({exc}); falling back to LaMa", flush=True)

    needs_lama = any(
        s["mode"] in ("sam2", "solid_lama", "bouncing_mango", "floating_sweep")
        for _, _, sl in target_spans for s in sl
    )
    lama = _BatchedLamaMPS(target_hw=(256, 384)) if (needs_lama or (needs_pp and pp_runner is None)) else None
    ref_idxs = sorted({
        idx
        for _, _, sl in target_spans for s in sl
        for idx in (
            ([int(s["ref_frame"])] if (s["mode"] == "ref_transplant" and "ref_frame" in s and not s.get("ref_video")) else [])
            + ([int(s["start"]) - 1, int(s["end"])] if s["mode"] == "flow_interp" else [])
        )
        if 0 <= idx < total_frames
    })
    ref_cache: dict[int, np.ndarray] = _read_exact_frames(src, info, ref_idxs) if ref_idxs else {}
    by_bounds = {(ga, gb): sl for ga, gb, sl in target_spans}
    rendered = 0
    try:
        for ga, gb, frames in iter_frame_spans_exact(src, info, list(by_bounds.keys())):
            slist = by_bounds[(ga, gb)]
            entry = _render_one_span(
                src, info, ga, gb, slist, frames,
                chunks_dir=chunks_dir, lama=lama, pp_runner=pp_runner,
                bumper_masks=bumper_masks, ref_cache=ref_cache,
                extra_dilate=extra_dilate, tracker=tracker,
            )
            del frames
            if entry is None:
                continue
            entry["spec_hash"] = span_hashes[entry["span_id"]]
            prev_entries[entry["span_id"]] = entry
            rendered += 1
            print(f"[vidclean:patch] {rendered}/{len(target_spans)} {entry['span_id']} ({gb - ga}f) modes={entry['modes']}", flush=True)
    finally:
        if lama is not None:
            del lama
        if pp_runner is not None:
            del pp_runner
        _clear_mps()

    merged_spans = sorted(prev_entries.values(), key=lambda e: int(e["start"]))
    out_index = {
        "base_video": str(src),
        "plan_json": str(plan_json.expanduser().resolve()),
        "width": info.width,
        "height": info.height,
        "fps": round(info.fps, 3),
        "total_frames": total_frames,
        "spans": merged_spans,
    }
    idx_path.write_text(json.dumps(out_index, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "spans_rendered": rendered,
        "spans_cached": spans_cached,
        "spans_pruned": spans_pruned,
        "spans_total": len(merged_spans),
        "patch_index": str(idx_path),
        "elapsed_s": round(time.time() - t0, 2),
    }


def _native_crop_tile(bgr: np.ndarray, roi_px: tuple[int, int, int, int], tw: int = 480, th: int = 360) -> np.ndarray:
    """Return 1:1 native-resolution crop centered on `roi_px` (only downscales if ROI exceeds tile)."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = roi_px
    rw, rh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    if rw <= tw and rh <= th:
        cw, ch = min(tw, w), min(th, h)
        sx1 = max(0, min(w - cw, cx - cw // 2))
        sy1 = max(0, min(h - ch, cy - ch // 2))
        crop = bgr[sy1 : sy1 + ch, sx1 : sx1 + cw]
        if cw == tw and ch == th:
            return crop.copy()
        canvas = np.zeros((th, tw, 3), dtype=np.uint8)
        ox, oy = (tw - cw) // 2, (th - ch) // 2
        canvas[oy : oy + ch, ox : ox + cw] = crop
        return canvas
    scale = min(tw / float(max(1, rw)), th / float(max(1, rh)))
    crop = bgr[y1:y2, x1:x2]
    nw, nh = max(1, int(round(rw * scale))), max(1, int(round(rh * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((th, tw, 3), dtype=np.uint8)
    ox, oy = (tw - nw) // 2, (th - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def _build_zoom_sheets(
    base_video: Path,
    info: VideoInfo,
    entries: list[dict[str, Any]],
    out_dir: Path,
    *,
    rows_per_sheet: int = 4,
    tw: int = 480,
    th: int = 360,
) -> list[str]:
    """Suite A: 1:1 pixel-native BEFORE | AFTER crop-zoom sheets (single-pass base decode)."""
    targets: list[tuple[dict[str, Any], dict[str, Any], int, int, tuple[int, int, int, int]]] = []
    all_base_fis: set[int] = set()
    rel_by_chunk: dict[Path, set[int]] = {}
    for ent in entries:
        ga = int(ent["start"])
        cpath = Path(ent["chunk_path"])
        if not cpath.exists():
            continue
        shots = ent.get("shots") or [
            {"id": ent["span_id"], "start": ent["start"], "end": ent["end"], "audit_roi_px": ent["audit_roi_px"]}
        ]
        for sh in shots:
            sa, sb = int(sh["start"]), int(sh["end"])
            slen = sb - sa
            if slen <= 0:
                continue
            picks = sorted({
                min(slen - 1, max(0, int(round(slen * 0.2)))),
                slen // 2,
                min(slen - 1, max(0, int(round(slen * 0.8)))),
            })
            roi = _clamp_box(sh["audit_roi_px"], info.width, info.height)
            for p_off in picks:
                fi = sa + p_off
                rel = fi - ga
                if rel < 0:
                    continue
                targets.append((ent, sh, fi, rel, roi))
                all_base_fis.add(fi)
                rel_by_chunk.setdefault(cpath, set()).add(rel)

    if not targets:
        return []
    base_map = _read_exact_frames(base_video, info, sorted(all_base_fis))
    chunk_maps = {cp: _read_exact_frames(cp, info, sorted(rels)) for cp, rels in rel_by_chunk.items()}

    rows: list[np.ndarray] = []
    for ent, sh, fi, rel, roi in targets:
        cpath = Path(ent["chunk_path"])
        b_fr = base_map.get(fi)
        a_fr = chunk_maps.get(cpath, {}).get(rel)
        if b_fr is None or a_fr is None:
            continue
        tile_b = _native_crop_tile(b_fr, roi, tw=tw, th=th)
        tile_a = _native_crop_tile(a_fr, roi, tw=tw, th=th)
        cv2.rectangle(tile_b, (0, 0), (tw, 26), (0, 0, 0), -1)
        cv2.rectangle(tile_a, (0, 0), (tw, 26), (0, 0, 0), -1)
        lbl = f"{sh['id']} f={fi} ({sh.get('mode', 'patch')})"
        cv2.putText(tile_b, f"BEFORE {lbl}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 120, 255), 1, cv2.LINE_AA)
        cv2.putText(tile_a, f"AFTER  {lbl}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 255, 120), 1, cv2.LINE_AA)
        rows.append(np.hstack([tile_b, tile_a]))

    paths: list[str] = []
    for bi in range(0, len(rows), rows_per_sheet):
        batch = rows[bi : bi + rows_per_sheet]
        sheet = np.vstack(batch)
        sp = out_dir / f"zoom_sheet_{bi // rows_per_sheet:03d}.jpg"
        cv2.imwrite(str(sp), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        paths.append(str(sp))
    return paths


def _read_scaled_select_frames(
    video: Path,
    pairs: list[tuple[int, int]],
    tw: int,
    th: int,
    *,
    batch_size: int = 120,
) -> dict[int, np.ndarray]:
    """Decode scaled BGR tiles in bounded `select=` batches so long videos never exceed ARG_MAX."""
    out: dict[int, np.ndarray] = {}
    ordered = sorted(pairs, key=lambda x: x[1])
    fb = tw * th * 3
    for bi in range(0, len(ordered), max(1, batch_size)):
        batch = ordered[bi : bi + max(1, batch_size)]
        expr = "+".join(f"eq(n\\,{src_n})" for _, src_n in batch)
        vf = f"select='{expr}',scale={tw}:{th}:flags=area"
        cmd = [
            "ffmpeg", "-v", "error", "-i", str(video),
            "-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        assert proc.stdout is not None
        for key_fi, _ in batch:
            buf = proc.stdout.read(fb)
            if len(buf) < fb:
                break
            out[key_fi] = np.frombuffer(buf, dtype=np.uint8).reshape((th, tw, 3)).copy()
        proc.stdout.close()
        proc.wait()
    return out


def _flag_suspicious_frames(tiles_map: dict[int, np.ndarray], *, top_k: int = 24) -> list[dict[str, Any]]:
    """Lightweight 0-token pre-screener flagging yellow+green brand clusters on scaled audit tiles."""
    hits: list[dict[str, Any]] = []
    for fi, tile in sorted(tiles_map.items()):
        th, tw = tile.shape[:2]
        hsv = cv2.cvtColor(tile, cv2.COLOR_BGR2HSV)
        hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        yellow = (hh >= 16) & (hh <= 38) & (ss >= 145) & (vv >= 160)
        green = (hh >= 38) & (hh <= 85) & (ss >= 110) & (vv >= 90)
        c_top = max(1, int(th * 0.16))
        c_l = max(1, int(tw * 0.32))
        c_r = min(tw - 1, int(tw * 0.68))
        y_tl, g_tl = int(yellow[:c_top, :c_l].sum()), int(green[:c_top, :c_l].sum())
        y_tr, g_tr = int(yellow[:c_top, c_r:].sum()), int(green[:c_top, c_r:].sum())
        y_mid, g_mid = int(yellow[c_top : int(th * 0.76), :].sum()), int(green[c_top : int(th * 0.76), :].sum())
        zone, score = "", 0
        if y_tl >= 18 and g_tl >= 4:
            zone, score = "top_left", y_tl + g_tl * 2
        elif y_tr >= 18 and g_tr >= 4:
            zone, score = "top_right", y_tr + g_tr * 2
        elif y_mid >= 45 and g_mid >= 8:
            zone, score = "mid", y_mid + g_mid * 2
        if zone:
            hits.append({"frame": int(fi), "zone": zone, "score": int(score)})
    hits.sort(key=lambda x: x["score"], reverse=True)
    return hits[:top_k]


def _build_full_audit_sheets(
    base_video: Path,
    info: VideoInfo,
    all_entries: list[dict[str, Any]],
    out_dir: Path,
    *,
    fps: float = 1.0,
    cols: int = 4,
    extra_frames: list[int] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Suite B: full-video 1fps 4x4 contact sheets composited on the fly from `base + patches`."""
    total = _count_frames(base_video)
    step = max(1, int(round((info.fps or 30.0) / max(0.1, fps))))
    sample_set = set(range(0, total, step))
    for ef in (extra_frames or []):
        if 0 <= int(ef) < total:
            sample_set.add(int(ef))
    sample_idxs = sorted(sample_set)
    ordered_spans = sorted(all_entries, key=lambda e: int(e["start"]))

    span_by_fi: dict[int, tuple[int, Path]] = {}
    for e in ordered_spans:
        ea, eb = int(e["start"]), int(e["end"])
        cp = Path(e["chunk_path"])
        if cp.exists():
            for fi in sample_idxs:
                if ea <= fi < eb:
                    span_by_fi[fi] = (ea, cp)

    tw, th = max(240, 1920 // cols), max(135, 1080 // cols)
    base_needed = [(fi, fi) for fi in sample_idxs if fi not in span_by_fi]
    tiles_map = _read_scaled_select_frames(base_video, base_needed, tw, th) if base_needed else {}

    by_chunk: dict[Path, list[tuple[int, int]]] = {}
    for fi, (ea, cp) in span_by_fi.items():
        by_chunk.setdefault(cp, []).append((fi, fi - ea))
    for cp, pairs in by_chunk.items():
        tiles_map.update(_read_scaled_select_frames(cp, pairs, tw, th))

    suspicious = _flag_suspicious_frames(tiles_map)
    per_sheet = max(1, cols * cols)
    paths: list[str] = []
    ordered_ok = [fi for fi in sample_idxs if fi in tiles_map]
    for bi in range(0, len(ordered_ok), per_sheet):
        batch = ordered_ok[bi : bi + per_sheet]
        tiles = [(f"f={fi} {'P' if fi in span_by_fi else 'B'}", tiles_map[fi]) for fi in batch]
        sheet = build_contact_sheet(tiles, cols=cols, tile_w=tw, tile_h=th)
        sp = out_dir / f"audit_sheet_{bi // per_sheet:03d}.jpg"
        cv2.imwrite(str(sp), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths.append(str(sp))
    return paths, suspicious


def audit_patches(
    base_video: Path,
    patch_dir: Path,
    out_dir: Path,
    *,
    only_shots: list[tuple[int, int]] | None = None,
    fps: float = 1.0,
    cols: int = 4,
    skip_full: bool = False,
    extra_frames: list[int] | None = None,
) -> dict[str, Any]:
    """Phase 3: build 1:1 crop-zoom sheets (Suite A) + 1fps full-video sheets (Suite B) with ZERO full encode."""
    t0 = time.time()
    src = base_video.expanduser().resolve()
    pdir = patch_dir.expanduser().resolve()
    odir = out_dir.expanduser().resolve()
    odir.mkdir(parents=True, exist_ok=True)
    idx_data = json.loads((pdir / "patch_index.json").read_text(encoding="utf-8"))
    info = probe_video(src)
    all_entries = list(idx_data.get("spans") or [])
    zoom_entries = (
        [e for e in all_entries if any(int(e["start"]) < tb and int(e["end"]) > ta for ta, tb in only_shots)]
        if only_shots
        else all_entries
    )

    zoom_paths = _build_zoom_sheets(src, info, zoom_entries, odir)
    if skip_full:
        audit_paths, suspicious = [], []
    else:
        audit_paths, suspicious = _build_full_audit_sheets(
            src, info, all_entries, odir, fps=fps, cols=cols, extra_frames=extra_frames,
        )
    manifest = {
        "base_video": str(src),
        "patch_index": str(pdir / "patch_index.json"),
        "zoom_sheets": zoom_paths,
        "audit_sheets": audit_paths,
        "suspicious_frames": suspicious,
        "spans_zoomed": [e["span_id"] for e in zoom_entries],
        "elapsed_s": round(time.time() - t0, 2),
    }
    mpath = odir / "audit_manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**manifest, "manifest_path": str(mpath)}


def finalize_video(
    base_video: Path,
    patch_dir: Path,
    out_path: Path,
    *,
    raw_ref: Path | None = None,
    hw: bool = False,
    min_ssim: float = 0.975,
    min_psnr: float = 39.0,
    max_bgr_drift: float = 3.0,
) -> dict[str, Any]:
    """Phase 4: single-pass BT.709 `libx264 -crf 15` splice + automatic `verify_fidelity` hard gate."""
    t0 = time.time()
    src = base_video.expanduser().resolve()
    pdir = patch_dir.expanduser().resolve()
    dst = out_path.expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    idx_data = json.loads((pdir / "patch_index.json").read_text(encoding="utf-8"))
    info = probe_video(src)
    spans = [
        (int(e["start"]), int(e["end"]), Path(e["chunk_path"]))
        for e in (idx_data.get("spans") or [])
        if Path(e["chunk_path"]).exists()
    ]
    tmp = dst.with_name(f".{dst.stem}.final_tmp.mp4")
    _stream_replace_prop_chunks(src, info, spans, tmp, hw=hw)
    tmp.replace(dst)

    ref = raw_ref.expanduser().resolve() if raw_ref else src
    fidelity = verify_fidelity(
        ref,
        dst,
        min_ssim=min_ssim,
        min_psnr=min_psnr,
        max_bgr_drift=max_bgr_drift,
    )
    fid_path = dst.with_suffix(".fidelity.json")
    fid_path.write_text(json.dumps(fidelity, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "output": str(dst),
        "chunks_spliced": len(spans),
        "fidelity": fidelity,
        "fidelity_json": str(fid_path),
        "elapsed_s": round(time.time() - t0, 2),
    }


def _coalesce_scalar_hits(
    hits: list[dict[str, Any]],
    *,
    gap: int = 4,
    min_len_or_peak: tuple[int, float, float] | None = None,
) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    for h in hits:
        f = int(h["frame"])
        sc = float(h["score"])
        if spans and f - int(spans[-1]["end"]) <= gap:
            sp = spans[-1]
            sp["end"] = f
            sp["count"] = int(sp["count"]) + 1
            if sc > float(sp["peak_score"]):
                sp["peak_score"] = round(sc, 2)
                sp["peak_frame"] = f
                if "x" in h:
                    sp["x"], sp["y"] = int(h["x"]), int(h["y"])
        else:
            item: dict[str, Any] = {
                "start": f,
                "end": f,
                "peak_frame": f,
                "peak_score": round(sc, 2),
                "count": 1,
            }
            if "x" in h:
                item["x"], item["y"] = int(h["x"]), int(h["y"])
            spans.append(item)
    if min_len_or_peak is None:
        return spans
    min_len, min_sc, solo_peak = min_len_or_peak
    return [
        sp for sp in spans
        if ((int(sp["end"]) - int(sp["start"]) + 1 >= min_len) and float(sp["peak_score"]) >= min_sc)
        or float(sp["peak_score"]) >= solo_peak
    ]


def _scan_yg_all_frames(
    video_path: Path,
    *,
    yg_min_yellow: int = 8,
    yg_min_green: int = 2,
    prox_near: int = 6,
) -> tuple[int, list[dict[str, Any]], list[int], list[dict[str, Any]], list[dict[str, Any]]]:
    """Fast 30fps every-frame scan at 320x180 for YG clusters, corner leaks, flicker, and pure-yellow pop-ins."""
    from collections import deque

    tw, th = 320, 180
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(video_path),
        "-vf", f"scale={tw}:{th}:flags=area", "-fps_mode", "passthrough",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None
    fb = tw * th * 3
    k_near = np.ones((15, 15), np.uint8)
    y_bot = int(th * 0.84)
    y_flk = int(th * 0.80)
    c_top = max(1, int(th * 0.14))
    c_l, c_r = int(tw * 0.28), int(tw * 0.72)

    idx = 0
    spans: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    corner_frames: list[int] = []
    flk_hits_by_f: dict[int, dict[str, Any]] = {}
    ypop_hits_by_f: dict[int, dict[str, Any]] = {}
    ring_f: deque[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque(maxlen=5)

    def _eval_triplet(
        p_item: tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        m_item: tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        n_item: tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        _, p_arr, _, _, _ = p_item
        mid, m_arr, m_h, m_s, m_v = m_item
        _, n_arr, _, _, _ = n_item
        bg_diff = np.mean(np.abs(n_arr - p_arr), axis=2)
        if float(np.mean(bg_diff)) >= 12.0:
            return
        excess = np.maximum(0.0, np.mean(np.abs(m_arr - 0.5 * (p_arr + n_arr)), axis=2) - 0.85 * bg_diff - 3.0)
        box = cv2.boxFilter(excess, -1, (12, 12))
        max_box = float(box.max())
        if max_box >= 14.0:
            py, px = np.unravel_index(int(np.argmax(box)), box.shape)
            prev_h = flk_hits_by_f.get(mid)
            if prev_h is None or max_box > float(prev_h["score"]):
                flk_hits_by_f[mid] = {"frame": mid, "score": max_box, "x": int(px), "y": int(py)}
        ypop = (m_h >= 12) & (m_h <= 42) & (m_s >= 110) & (m_v >= 120) & (excess >= 12.0) & (bg_diff < 18.0)
        ycnt = int(ypop.sum())
        if ycnt >= 10:
            prev_y = ypop_hits_by_f.get(mid)
            if prev_y is None or ycnt > int(prev_y["score"]):
                ypop_hits_by_f[mid] = {"frame": mid, "score": float(ycnt)}

    while True:
        buf = proc.stdout.read(fb)
        if len(buf) < fb:
            break
        fr = np.frombuffer(buf, dtype=np.uint8).reshape((th, tw, 3))
        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
        hh, ss, vv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        y = (hh >= 16) & (hh <= 34) & (ss >= 155) & (vv >= 175)
        g = (hh >= 36) & (hh <= 82) & (ss >= 115) & (vv >= 105)

        tl_hit = (int(y[:c_top, :c_l].sum()) >= 20) and (int(g[:c_top, :c_l].sum()) >= 4)
        tr_hit = (int(y[:c_top, c_r:].sum()) >= 20) and (int(g[:c_top, c_r:].sum()) >= 4)
        if tl_hit or tr_hit:
            corner_frames.append(idx)

        ym = y[:y_bot, :].astype(np.uint8)
        gm = g[:y_bot, :].astype(np.uint8)
        yc, gc = int(ym.sum()), int(gm.sum())
        hit = False
        if yc >= yg_min_yellow and gc >= yg_min_green:
            near = int((ym & cv2.dilate(gm, k_near)).sum())
            hit = near >= prox_near
        if hit:
            if cur is None:
                cur = {"start": idx, "end": idx, "peak_frame": idx, "peak_score": yc + gc * 2}
            else:
                cur["end"] = idx
                sc = yc + gc * 2
                if sc > cur["peak_score"]:
                    cur["peak_frame"] = idx
                    cur["peak_score"] = sc
        elif cur is not None:
            spans.append(cur)
            cur = None

        ring_f.append((idx, fr[:y_flk, :].astype(np.float32), hh[:y_flk, :].copy(), ss[:y_flk, :].copy(), vv[:y_flk, :].copy()))
        if len(ring_f) >= 3:
            _eval_triplet(ring_f[-3], ring_f[-2], ring_f[-1])
        if len(ring_f) >= 5:
            # k=2 detects 2-3 frame pure-yellow orbs / flashes that cancel out at k=1
            _eval_triplet(ring_f[-5], ring_f[-3], ring_f[-1])
        idx += 1
    if cur is not None:
        spans.append(cur)
    proc.stdout.close()
    proc.wait()
    flicker_spans = _coalesce_scalar_hits(
        [flk_hits_by_f[k] for k in sorted(flk_hits_by_f)],
        gap=4,
        min_len_or_peak=(2, 14.0, 22.0),
    )
    yellow_popin_spans = _coalesce_scalar_hits(
        [ypop_hits_by_f[k] for k in sorted(ypop_hits_by_f)],
        gap=4,
    )
    return idx, spans, corner_frames, flicker_spans, yellow_popin_spans


def _scan_floating_bipolar(
    video_path: Path,
    info: VideoInfo,
    template_path: Path,
    *,
    float_step: int = 6,
    float_thresh: float = 0.22,
) -> list[dict[str, Any]]:
    """Dual-polarity Sobel scan across the whole video for both normal and mirrored floating logos."""
    tmpl = cv2.imread(str(template_path.expanduser().resolve()), cv2.IMREAD_COLOR)
    if tmpl is None:
        raise RuntimeError(f"Could not read template image: {template_path}")
    tw_s = max(12, int(round(tmpl.shape[1] * 960.0 / max(1, info.width))))
    th_s = max(12, int(round(tmpl.shape[0] * 540.0 / max(1, info.height))))
    t_mir = cv2.resize(tmpl, (tw_s, th_s), interpolation=cv2.INTER_AREA)
    t_nor = cv2.flip(t_mir, 1)
    pair = []
    for tag, arr in (("mirrored", t_mir), ("normal", t_nor)):
        tg = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        pair.append((tag, cv2.Sobel(tg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(tg, cv2.CV_32F, 0, 1, ksize=3)))

    step = max(1, int(float_step))
    vf = f"select='not(mod(n\\,{step}))',scale=960:540:flags=area"
    cmd = ["ffmpeg", "-v", "error", "-i", str(video_path), "-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None
    fb = 960 * 540 * 3
    sx, sy = info.width / 960.0, info.height / 540.0
    hits: list[dict[str, Any]] = []
    k = 0
    while True:
        buf = proc.stdout.read(fb)
        if len(buf) < fb:
            break
        fr = np.frombuffer(buf, dtype=np.uint8).reshape((540, 960, 3))
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        best_sc, best_tag, best_loc = -1.0, "", (0, 0)
        for tag, tx, ty in pair:
            if gx.shape[0] < tx.shape[0] or gx.shape[1] < tx.shape[1]:
                continue
            sc, loc = _match_sobel_bipolar(gx, gy, tx, ty)
            if sc > best_sc:
                best_sc, best_tag, best_loc = sc, tag, loc
        if best_sc >= float_thresh:
            hits.append({
                "frame": k * step,
                "score": round(float(best_sc), 3),
                "orientation": best_tag,
                "x": int(round(best_loc[0] * sx)),
                "y": int(round(best_loc[1] * sy)),
            })
        k += 1
    proc.stdout.close()
    proc.wait()

    spans: list[dict[str, Any]] = []
    for h in hits:
        if spans and (h["frame"] - spans[-1]["end"] <= max(40, step * 4)) and h["orientation"] == spans[-1]["orientation"]:
            sp = spans[-1]
            sp["end"] = h["frame"]
            sp["samples"] += 1
            if h["score"] > sp["peak_score"]:
                sp["peak_score"] = h["score"]
                sp["peak_frame"] = h["frame"]
            sp["min_x"] = min(sp["min_x"], h["x"])
            sp["min_y"] = min(sp["min_y"], h["y"])
            sp["max_x"] = max(sp["max_x"], h["x"] + tmpl.shape[1])
            sp["max_y"] = max(sp["max_y"], h["y"] + tmpl.shape[0])
        else:
            spans.append({
                "start": h["frame"],
                "end": h["frame"],
                "orientation": h["orientation"],
                "peak_frame": h["frame"],
                "peak_score": h["score"],
                "samples": 1,
                "min_x": h["x"],
                "min_y": h["y"],
                "max_x": h["x"] + tmpl.shape[1],
                "max_y": h["y"] + tmpl.shape[0],
            })
    return spans


def scan_video_leaks(
    video_path: Path,
    out_dir: Path,
    *,
    template_path: Path | None = None,
    yg_min_yellow: int = 8,
    yg_min_green: int = 2,
    float_step: int = 6,
    float_thresh: float = 0.22,
) -> dict[str, Any]:
    """Full-video 0-token release gate: 30fps yellow+green scan + optional dual-polarity floating logo scan."""
    t0 = time.time()
    src = video_path.expanduser().resolve()
    odir = out_dir.expanduser().resolve()
    odir.mkdir(parents=True, exist_ok=True)
    info = probe_video(src)
    n_scanned, yg_spans, corner_frames, flicker_spans, yellow_popin_spans = _scan_yg_all_frames(
        src, yg_min_yellow=yg_min_yellow, yg_min_green=yg_min_green,
    )
    floating_spans = (
        _scan_floating_bipolar(src, info, template_path, float_step=float_step, float_thresh=float_thresh)
        if template_path is not None
        else []
    )
    proof_items: list[tuple[str, int]] = []
    for sp in yg_spans:
        proof_items.append((f"YG f={sp['start']}..{sp['end']} (pk={sp['peak_frame']})", int(sp["peak_frame"])))
    for sp in floating_spans:
        proof_items.append((f"FL-{sp['orientation'][0].upper()} f={sp['start']}..{sp['end']} r={sp['peak_score']}", int(sp["peak_frame"])))
    for sp in sorted(yellow_popin_spans, key=lambda s: float(s["peak_score"]), reverse=True)[:8]:
        proof_items.append((f"YPOP f={sp['start']}..{sp['end']} px={int(sp['peak_score'])}", int(sp["peak_frame"])))
    for sp in sorted(flicker_spans, key=lambda s: float(s["peak_score"]), reverse=True)[:8]:
        proof_items.append((f"FLK f={sp['start']}..{sp['end']} pk={sp['peak_score']}", int(sp["peak_frame"])))
    proof_path = odir / "leaks_proof.jpg"
    if proof_items:
        fidxs = sorted({fi for _, fi in proof_items})
        fmap = _read_exact_frames(src, info, fidxs)
        tiles: list[tuple[str, np.ndarray]] = []
        for lbl, fi in proof_items:
            if fi in fmap:
                fr = fmap[fi]
                if lbl.startswith("FL-"):
                    fr = np.clip((fr.astype(np.float32) / 255.0) ** 0.70 * 255.0, 0, 255).astype(np.uint8)
                tiles.append((lbl, fr))
        if tiles:
            sheet = build_contact_sheet(tiles, cols=4, tile_w=480, tile_h=270)
            cv2.imwrite(str(proof_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])

    out = {
        "video": str(src),
        "frames_scanned": n_scanned,
        "yg_spans": yg_spans,
        "corner_frames": corner_frames,
        "floating_spans": floating_spans,
        "flicker_spans": flicker_spans,
        "yellow_popin_spans": yellow_popin_spans,
        "proof_sheet": str(proof_path) if proof_path.exists() else None,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (odir / "leaks.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out
