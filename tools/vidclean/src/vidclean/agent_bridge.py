"""Antigravity-native zero-API bridge for v3 watermark removal.

Exposes 4 JSON-driven primitives so any multimodal coding agent (e.g. Antigravity
with built-in vision + Nano Banana image editing) can execute the full v3 zero-leak
pipeline locally on Apple Silicon with **zero external Gemini API keys**:

1. `generate_sheets(..., mode="discover"|"anchors"|"audit")`
2. `apply_sam2_boxes(video, boxes_json, out_path, ...)`
3. `export_ui_keyframes(video, start, end, roi, out_dir, ...)`
4. `apply_ui_keyframes(video, manifest_json, edited_dir, out_path, ...)`
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vidclean.engines.roi_inpaint import harmonize_inpaint_patch
from vidclean.engines.tracked_dual import _BatchedLamaMPS
from vidclean.probe import probe_video
from vidclean.prop_clean import (
    _clear_mps,
    _compute_shot_person_masks,
    _inpaint_sam2_masks,
    _stream_replace_prop_chunks,
    _write_shot_chunk,
    detect_shots,
)
from vidclean.ui_restore import _crop_16_9_around_box
from vidclean.vlm_detect import BrandCategory, BrandDetection, build_contact_sheet

VALID_CATEGORIES: set[str] = {
    "door",
    "shirt",
    "wall",
    "bumper",
    "floating",
    "corner",
    "ui_overlap",
}


def draw_norm_grid(bgr: np.ndarray, *, step: int = 100) -> np.ndarray:
    """Overlay faint 0..1000 normalized coordinate grid & ticks so vision agents report tight box_2d."""
    out = bgr.copy()
    h, w = out.shape[:2]
    overlay = out.copy()
    line_color = (0, 255, 255)
    for val in range(step, 1000, step):
        x = int(round(w * val / 1000.0))
        y = int(round(h * val / 1000.0))
        cv2.line(overlay, (x, 0), (x, h), line_color, 1, cv2.LINE_AA)
        cv2.line(overlay, (0, y), (w, y), line_color, 1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.35, out, 0.65, 0.0, dst=out)
    for val in range(step, 1000, step):
        x = int(round(w * val / 1000.0))
        y = int(round(h * val / 1000.0))
        # Top & bottom X labels
        cv2.rectangle(out, (x - 20, 2), (x + 22, 22), (0, 0, 0), -1)
        cv2.putText(out, str(val), (x - 16, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(out, (x - 20, h - 22), (x + 22, h - 2), (0, 0, 0), -1)
        cv2.putText(out, str(val), (x - 16, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        # Left & right Y labels
        cv2.rectangle(out, (2, y - 10), (42, y + 10), (0, 0, 0), -1)
        cv2.putText(out, str(val), (5, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(out, (w - 42, y - 10), (w - 2, y + 10), (0, 0, 0), -1)
        cv2.putText(out, str(val), (w - 39, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def parse_shots_spec(spec: str) -> list[tuple[int, int]]:
    """Parse comma-separated `start:end` ranges into sorted `(start, end)` integer tuples."""
    out: list[tuple[int, int]] = []
    for raw in spec.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Shot range must be start:end, got {tok!r}")
        a_s, b_s = tok.split(":", 1)
        a, b = int(a_s.strip()), int(b_s.strip())
        if b <= a:
            raise ValueError(f"Shot end must exceed start, got {tok!r}")
        out.append((a, b))
    return sorted(out)


def parse_frame_list(spec: str | None) -> list[int]:
    if not spec:
        return []
    return sorted({int(x.strip()) for x in spec.split(",") if x.strip()})


def parse_roi_xywh(spec: str) -> tuple[int, int, int, int]:
    parts = [int(p.strip()) for p in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"ROI must be x,y,w,h, got {spec!r}")
    x, y, w, h = parts
    if w <= 0 or h <= 0:
        raise ValueError(f"ROI width/height must be positive, got {spec!r}")
    return (x, y, x + w, y + h)


def _norm_box_to_px(box_2d: list[int | float], w: int, h: int) -> tuple[int, int, int, int]:
    if len(box_2d) != 4:
        raise ValueError(f"box_2d must have 4 elements [ymin, xmin, ymax, xmax], got {box_2d!r}")
    ymin, xmin, ymax, xmax = (float(v) for v in box_2d)
    x1 = max(0, min(w - 1, int(round(xmin * w / 1000.0))))
    y1 = max(0, min(h - 1, int(round(ymin * h / 1000.0))))
    x2 = max(x1 + 1, min(w, int(round(xmax * w / 1000.0))))
    y2 = max(y1 + 1, min(h, int(round(ymax * h / 1000.0))))
    return (x1, y1, x2, y2)


def _clamp_px_box(box_px: list[int | float], w: int, h: int) -> tuple[int, int, int, int]:
    if len(box_px) != 4:
        raise ValueError(f"box_px must have 4 elements [x1, y1, x2, y2], got {box_px!r}")
    x1 = max(0, min(w - 1, int(round(float(box_px[0])))))
    y1 = max(0, min(h - 1, int(round(float(box_px[1])))))
    x2 = max(x1 + 1, min(w, int(round(float(box_px[2])))))
    y2 = max(y1 + 1, min(h, int(round(float(box_px[3])))))
    return (x1, y1, x2, y2)


def parse_detection_item(item: dict[str, Any], w: int, h: int) -> BrandDetection:
    """Convert one JSON detection dict (supports `box_2d` 0-1000 or `box_px`) into `BrandDetection`."""
    if "box_px" in item and item["box_px"] is not None:
        box = _clamp_px_box(item["box_px"], w, h)
    elif "box_2d" in item and item["box_2d"] is not None:
        box = _norm_box_to_px(item["box_2d"], w, h)
    else:
        raise ValueError(f"Detection missing box_2d/box_px: {item!r}")
    raw_cat = str(item.get("category", "floating")).strip().lower()
    cat: BrandCategory = raw_cat if raw_cat in VALID_CATEGORIES else "floating"  # type: ignore[assignment]
    return BrandDetection(
        box_px=box,
        category=cat,
        has_foreground_hand_or_head=bool(item.get("has_foreground_hand_or_head", False)),
        label=str(item.get("label", "")),
    )


def _read_frames_sequential(video_path: Path, ordered_indices: list[int]) -> dict[int, np.ndarray]:
    if not ordered_indices:
        return {}
    need = set(ordered_indices)
    max_idx = ordered_indices[-1]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    out: dict[int, np.ndarray] = {}
    idx = 0
    while idx <= max_idx:
        if not cap.grab():
            break
        if idx in need:
            ok, fr = cap.retrieve()
            if ok and fr is not None:
                out[idx] = fr
        idx += 1
    cap.release()
    return out


def _pick_discover_frames(shots: list[tuple[int, int]]) -> list[tuple[int, int, int, int]]:
    """Return list of `(shot_idx, start, end, frame_idx)` covering every shot concisely."""
    picks: list[tuple[int, int, int, int]] = []
    for si, (a, b) in enumerate(shots):
        length = b - a
        if length <= 0:
            continue
        if length <= 36:
            frames = [a + length // 2]
        else:
            cands = [
                min(b - 1, a + max(1, int(round(length * 0.2)))),
                a + length // 2,
                max(a, a + int(round(length * 0.8))),
            ]
            frames = sorted(set(cands))
        for fi in frames:
            picks.append((si, a, b, fi))
    return picks


def _write_contact_sheets(
    out: Path,
    prefix: str,
    frames_map: dict[int, np.ndarray],
    items: list[dict[str, Any]],
    *,
    cols: int,
    label_fn,
    jpeg_quality: int,
) -> list[dict[str, Any]]:
    per_sheet = max(1, cols * cols)
    tile_w = max(240, 1920 // cols)
    tile_h = max(135, 1080 // cols)
    sheets_meta: list[dict[str, Any]] = []
    for bi in range(0, len(items), per_sheet):
        batch = items[bi : bi + per_sheet]
        tiles = [(label_fn(ti, m), frames_map[m["frame"]]) for ti, m in enumerate(batch)]
        sheet_img = build_contact_sheet(tiles, cols=cols, tile_w=tile_w, tile_h=tile_h)
        sheet_path = out / f"{prefix}_{bi // per_sheet:03d}.jpg"
        cv2.imwrite(str(sheet_path), sheet_img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        sheets_meta.append({"path": str(sheet_path), "tiles": [{"tile": ti, **m} for ti, m in enumerate(batch)]})
    return sheets_meta


def _gen_discover_sheets(
    video: Path, out: Path, info: Any, total_frames: int, fps: float,
    shots: list[tuple[int, int]] | None, cols: int, jpeg_quality: int,
) -> dict[str, Any]:
    det_shots = shots if shots is not None else detect_shots(video)
    picks = _pick_discover_frames(det_shots)
    frames_map = _read_frames_sequential(video, sorted({p[3] for p in picks if 0 <= p[3] < total_frames}))
    items = [
        {"shot_idx": si, "shot_start": a, "shot_end": b, "frame": fi, "time_s": round(fi / fps, 2)}
        for si, a, b, fi in picks if fi in frames_map
    ]
    sheets_meta = _write_contact_sheets(
        out, "discover_sheet", frames_map, items, cols=cols,
        label_fn=lambda ti, m: f"T{ti} s{m['shot_idx']} f={m['frame']}", jpeg_quality=jpeg_quality,
    )
    manifest = {
        "mode": "discover", "video": str(video), "width": info.width, "height": info.height,
        "fps": round(fps, 3), "total_frames": total_frames, "shots_total": len(det_shots),
        "samples": len(items), "sheets": sheets_meta,
    }
    mpath = out / "manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**manifest, "manifest_path": str(mpath)}


def _gen_anchor_frames(
    video: Path, out: Path, info: Any, total_frames: int, fps: float,
    shots: list[tuple[int, int]] | None, stride: int, grid: bool, jpeg_quality: int,
) -> dict[str, Any]:
    if not shots:
        raise ValueError("mode=anchors requires --shots start:end[,start:end...]")
    shot_picks: list[tuple[int, int, int]] = []
    for a, b in shots:
        aa, bb = max(0, a), min(total_frames, b)
        if bb <= aa:
            continue
        cands = {min(bb - 1, aa + 2), aa + (bb - aa) // 2, max(aa, bb - 3)}
        if stride > 0:
            cands.update(range(aa, bb, stride))
        shot_picks.extend((aa, bb, fi) for fi in sorted(cands))
    frames_map = _read_frames_sequential(video, sorted({p[2] for p in shot_picks}))
    out_items: list[dict[str, Any]] = []
    for aa, bb, fi in shot_picks:
        fr = frames_map.get(fi)
        if fr is None:
            continue
        fname = out / f"anchor_s{aa:06d}_f{fi:06d}.jpg"
        cv2.imwrite(str(fname), draw_norm_grid(fr, step=100) if grid else fr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        out_items.append({"shot_start": aa, "shot_end": bb, "frame": fi, "time_s": round(fi / fps, 2), "path": str(fname)})
    manifest = {
        "mode": "anchors", "video": str(video), "width": info.width, "height": info.height,
        "fps": round(fps, 3), "total_frames": total_frames, "grid": grid, "anchors": out_items,
    }
    mpath = out / "anchors_manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**manifest, "manifest_path": str(mpath)}


def _gen_audit_sheets(
    video: Path, out: Path, info: Any, total_frames: int, fps: float,
    fps_sample: float, cols: int, extra_frames: list[int] | None, jpeg_quality: int,
) -> dict[str, Any]:
    step = max(1, int(round(fps / max(0.1, fps_sample))))
    picks_set = set(range(0, total_frames, step)) | {total_frames - 1}
    picks_set.update(int(f) for f in (extra_frames or []) if 0 <= int(f) < total_frames)
    ordered = sorted(picks_set)
    frames_map = _read_frames_sequential(video, ordered)
    items = [{"frame": fi, "time_s": round(fi / fps, 2)} for fi in ordered if fi in frames_map]
    sheets_meta = _write_contact_sheets(
        out, "audit_sheet", frames_map, items, cols=cols,
        label_fn=lambda ti, m: f"T{ti} f={m['frame']} ({m['time_s']:.1f}s)", jpeg_quality=jpeg_quality,
    )
    manifest = {
        "mode": "audit", "video": str(video), "width": info.width, "height": info.height,
        "fps": round(fps, 3), "sample_fps": fps_sample, "total_frames": total_frames,
        "samples": len(items), "sheets": sheets_meta,
    }
    mpath = out / "manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**manifest, "manifest_path": str(mpath)}


def generate_sheets(
    video_path: Path,
    out_dir: Path,
    *,
    mode: str = "discover",
    fps_sample: float = 1.0,
    shots: list[tuple[int, int]] | None = None,
    stride: int = 24,
    grid: bool = False,
    cols: int = 4,
    extra_frames: list[int] | None = None,
    jpeg_quality: int = 88,
) -> dict[str, Any]:
    """Generate contact sheets or gridded anchor frames + JSON manifest for zero-API vision agents."""
    video = video_path.expanduser().resolve()
    out = out_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    info = probe_video(video)
    fps = info.fps or 30.0
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()
    if total_frames <= 0:
        raise RuntimeError(f"Video has 0 frames: {video}")
    if mode == "discover":
        return _gen_discover_sheets(video, out, info, total_frames, fps, shots, cols, jpeg_quality)
    if mode == "anchors":
        return _gen_anchor_frames(video, out, info, total_frames, fps, shots, stride, grid, jpeg_quality)
    if mode == "audit":
        return _gen_audit_sheets(video, out, info, total_frames, fps, fps_sample, cols, extra_frames, jpeg_quality)
    raise ValueError(f"Unknown sheets mode: {mode!r} (expected discover|anchors|audit)")


def apply_sam2_boxes(
    video_path: Path,
    boxes_json: Path,
    out_path: Path,
    *,
    work_dir: Path | None = None,
    extra_dilate: int = 0,
    tracker: str = "fast",
    hw: bool = True,
) -> dict[str, Any]:
    """Run local SAM 2.1 Tiny (MPS) + category margins + LaMa/DIS/EMA from agent-authored boxes.json."""
    from vidclean.sam2_tracker import track_detections_sam2

    t0 = time.time()
    src = video_path.expanduser().resolve()
    dst = out_path.expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    wdir = (work_dir.expanduser().resolve() if work_dir is not None else dst.parent / "_work")
    wdir.mkdir(parents=True, exist_ok=True)

    payload = json.loads(boxes_json.expanduser().resolve().read_text(encoding="utf-8"))
    shot_specs = list(payload.get("shots") or [])
    if not shot_specs:
        return {"shots_applied": 0, "patched_frames": 0, "output": str(dst), "elapsed_s": 0.0}

    info = probe_video(src)
    w, h = info.width, info.height
    chunk_dir = wdir / f"agent_chunks_{src.stem}"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    lama = _BatchedLamaMPS(target_hw=(256, 384))
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {src}")

    chunk_spans: list[tuple[int, int, Path]] = []
    summaries: list[dict[str, Any]] = []
    patched_frames = 0

    try:
        for si, sspec in enumerate(shot_specs):
            a = int(sspec["start"])
            b = int(sspec["end"])
            if b <= a:
                continue
            chunk_mp4 = chunk_dir / f"{a:06d}_{b:06d}.mp4"
            if chunk_mp4.exists() and chunk_mp4.stat().st_size > 1000:
                chunk_spans.append((a, b, chunk_mp4))
                patched_frames += b - a
                summaries.append({"start": a, "end": b, "resumed": True})
                print(f"[vidclean:agent] shot {si + 1}/{len(shot_specs)} f={a}..{b}: resumed cached chunk", flush=True)
                continue
            raw_anchors = list(sspec.get("anchors") or [])
            if not raw_anchors:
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

            rel_anchors: list[tuple[int, list[BrandDetection]]] = []
            for anch in raw_anchors:
                fi_abs = int(anch["frame"])
                fi_rel = fi_abs - a
                if not (0 <= fi_rel < len(frames)):
                    continue
                dets = [parse_detection_item(d, w, h) for d in (anch.get("detections") or [])]
                if dets:
                    rel_anchors.append((fi_rel, dets))
            if not rel_anchors:
                del frames
                continue

            pms = _compute_shot_person_masks(frames, step=2)
            tracked = track_detections_sam2(
                frames, rel_anchors, person_masks=pms, extra_dilate=extra_dilate, mode=tracker
            )
            if not tracked:
                del frames, pms
                continue

            n_pf = 0
            cats: list[str] = []
            skipped_ui = 0
            for tm in tracked:
                if tm.category == "ui_overlap":
                    skipped_ui += 1
                    continue
                cnt = _inpaint_sam2_masks(lama, frames, tm.masks)
                if cnt > 0:
                    n_pf = max(n_pf, cnt)
                    cats.append(tm.category)

            if n_pf > 0:
                _write_shot_chunk(frames, info, chunk_mp4)
                chunk_spans.append((a, a + len(frames), chunk_mp4))
                patched_frames += len(frames)
                summaries.append(
                    {
                        "start": a,
                        "end": a + len(frames),
                        "tracks": len(tracked) - skipped_ui,
                        "skipped_ui_tracks": skipped_ui,
                        "cats": sorted(set(cats)),
                    }
                )
                print(
                    f"[vidclean:agent] shot {si + 1}/{len(shot_specs)} f={a}..{a + len(frames)} "
                    f"({len(frames)}f): cats={sorted(set(cats))} skipped_ui={skipped_ui}",
                    flush=True,
                )
            del frames, pms, tracked
            _clear_mps()
    finally:
        cap.release()
        del lama
        _clear_mps()

    if not chunk_spans:
        shutil.rmtree(chunk_dir, ignore_errors=True)
        return {
            "shots_applied": 0,
            "patched_frames": 0,
            "output": str(dst),
            "elapsed_s": round(time.time() - t0, 2),
        }

    tmp = wdir / f"{dst.stem}.agent_tmp.mp4"
    _stream_replace_prop_chunks(src, info, chunk_spans, tmp, hw=hw)
    tmp.replace(dst)
    shutil.rmtree(chunk_dir, ignore_errors=True)
    return {
        "shots_applied": len(summaries),
        "patched_frames": patched_frames,
        "output": str(dst),
        "shots": summaries,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _auto_brand_mask_in_roi(
    crop_bgr: np.ndarray,
    roi_local: tuple[int, int, int, int],
    *,
    dilate_px: int = 19,
) -> np.ndarray:
    """Build a yellow/green brand watermark mask inside `roi_local` for UI-overlap export/blending."""
    ch, cw = crop_bgr.shape[:2]
    lx1, ly1, lx2, ly2 = roi_local
    lx1, ly1 = max(0, lx1), max(0, ly1)
    lx2, ly2 = min(cw, lx2), min(ch, ly2)
    mask = np.zeros((ch, cw), dtype=np.uint8)
    sub = crop_bgr[ly1:ly2, lx1:lx2]
    if sub.size == 0:
        return mask
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    # Yellow mango/text + green leaf hues
    yellow = (hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] > 65) & (hsv[:, :, 2] > 60)
    green = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 50)
    m_sub = np.where(yellow | green, 255, 0).astype(np.uint8)
    if np.any(m_sub):
        k = max(3, dilate_px | 1)
        m_sub = cv2.morphologyEx(m_sub, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        m_sub = cv2.dilate(m_sub, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    mask[ly1:ly2, lx1:lx2] = m_sub
    return mask


def export_ui_keyframes(
    video_path: Path,
    start: int,
    end: int,
    roi_px: tuple[int, int, int, int],
    out_dir: Path,
    *,
    step: int = 8,
    explicit_frames: list[int] | None = None,
    pad_frac: float = 0.55,
    mask_dilate: int = 19,
) -> dict[str, Any]:
    """Export 16:9 UI-overlap keyframe crops + masks so Antigravity's Nano Banana can restore crisp text."""
    src = video_path.expanduser().resolve()
    out = out_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if end <= start:
        raise ValueError(f"end ({end}) must exceed start ({start})")

    if explicit_frames:
        kf = sorted({f for f in explicit_frames if start <= f < end})
    else:
        kf = sorted(set(list(range(start, end, max(1, step))) + [start, end - 1]))
    if not kf:
        raise ValueError("No keyframes selected in [start, end)")

    frames_map = _read_frames_sequential(src, kf)
    if not frames_map:
        raise RuntimeError(f"Could not read any frames in [{start}, {end}) from {src}")
    first_fr = frames_map[min(frames_map)]
    rx1, ry1, rx2, ry2 = _crop_16_9_around_box(first_fr, roi_px, pad_frac=pad_frac)
    roi_local = (roi_px[0] - rx1, roi_px[1] - ry1, roi_px[2] - rx1, roi_px[3] - ry1)

    kf_entries: list[dict[str, Any]] = []
    for fi in kf:
        fr = frames_map.get(fi)
        if fr is None:
            continue
        crop = fr[ry1:ry2, rx1:rx2]
        m = _auto_brand_mask_in_roi(crop, roi_local, dilate_px=mask_dilate)
        img_p = out / f"kf_{fi:06d}.png"
        msk_p = out / f"mask_{fi:06d}.png"
        cv2.imwrite(str(img_p), crop)
        cv2.imwrite(str(msk_p), m)
        kf_entries.append({"frame": fi, "image": str(img_p), "mask": str(msk_p)})

    manifest = {
        "source_video": str(src),
        "start": start,
        "end": end,
        "roi_px": list(roi_px),
        "crop_box": [rx1, ry1, rx2, ry2],
        "crop_size": [rx2 - rx1, ry2 - ry1],
        "keyframes": kf_entries,
    }
    mpath = out / "ui_manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**manifest, "manifest_path": str(mpath)}


def apply_ui_keyframes(
    video_path: Path,
    manifest_json: Path,
    edited_dir: Path,
    out_path: Path,
    *,
    blend_dilate: int = 19,
    full_crop_blend: bool = False,
    hw: bool = True,
) -> dict[str, Any]:
    """Harmonize & DIS-interpolate agent-edited UI keyframes back into the video and splice cleanly."""
    t0 = time.time()
    src = video_path.expanduser().resolve()
    dst = out_path.expanduser().resolve()
    edir = edited_dir.expanduser().resolve()
    manifest = json.loads(manifest_json.expanduser().resolve().read_text(encoding="utf-8"))

    start = int(manifest["start"])
    end = int(manifest["end"])
    rx1, ry1, rx2, ry2 = (int(v) for v in manifest["crop_box"])
    bw, bh = rx2 - rx1, ry2 - ry1
    roi_px = tuple(int(v) for v in manifest["roi_px"])
    roi_local = (roi_px[0] - rx1, roi_px[1] - ry1, roi_px[2] - rx1, roi_px[3] - ry1)

    info = probe_video(src)
    cap = cv2.VideoCapture(str(src))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames: list[np.ndarray] = []
    for _ in range(end - start):
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames read in [{start}, {end}) from {src}")

    # Load edited keyframes matching edited_<frame>.png or kf_<frame>.png
    kf_out: dict[int, np.ndarray] = {}
    kf_masks: dict[int, np.ndarray] = {}
    for ent in manifest.get("keyframes") or []:
        fi = int(ent["frame"])
        rel = fi - start
        if not (0 <= rel < len(frames)):
            continue
        cand_a = edir / f"edited_{fi:06d}.png"
        cand_b = edir / f"kf_{fi:06d}.png"
        cand_c = edir / f"edited_{fi:06d}.jpg"
        cand_d = edir / f"kf_{fi:06d}.jpg"
        picked = next((c for c in (cand_a, cand_b, cand_c, cand_d) if c.exists()), None)
        if picked is None:
            continue
        ed = cv2.imread(str(picked), cv2.IMREAD_COLOR)
        if ed is None:
            continue
        if ed.shape[:2] != (bh, bw):
            ed = cv2.resize(ed, (bw, bh), interpolation=cv2.INTER_CUBIC)
        orig_c = frames[rel][ry1:ry2, rx1:rx2]
        mp = Path(ent.get("mask", ""))
        m_u8 = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) if mp.exists() else None
        if m_u8 is None or m_u8.shape[:2] != (bh, bw):
            m_u8 = _auto_brand_mask_in_roi(orig_c, roi_local, dilate_px=blend_dilate)
        kf_masks[rel] = m_u8
        kf_out[rel] = harmonize_inpaint_patch(orig_c.astype(np.float32), ed.astype(np.float32), m_u8)

    if not kf_out:
        raise RuntimeError(f"No matching edited keyframes found in {edir}")

    kf_sorted = sorted(kf_out)
    # Handle single-keyframe or multi-keyframe interpolation via 0.5x DIS optical flow
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    gx, gy = np.meshgrid(np.arange(bw, dtype=np.float32), np.arange(bh, dtype=np.float32))
    fw, fh = max(64, bw // 2), max(64, bh // 2)
    sx, sy = float(bw) / float(fw), float(bh) / float(fh)

    interp: dict[int, np.ndarray] = dict(kf_out)
    if len(kf_sorted) == 1:
        only = kf_sorted[0]
        src_gray = cv2.resize(cv2.cvtColor(np.clip(kf_out[only], 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
        for rel in range(len(frames)):
            if rel == only:
                continue
            dst_gray = cv2.resize(cv2.cvtColor(frames[rel][ry1:ry2, rx1:rx2], cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
            fl = cv2.resize(dis.calc(dst_gray, src_gray, None), (bw, bh), interpolation=cv2.INTER_LINEAR)
            fl[:, :, 0] *= sx
            fl[:, :, 1] *= sy
            interp[rel] = cv2.remap(kf_out[only], gx + fl[:, :, 0], gy + fl[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    else:
        # Clamp ends using nearest keyframe
        first_k, last_k = kf_sorted[0], kf_sorted[-1]
        for rel in range(0, first_k):
            interp[rel] = kf_out[first_k]
        for rel in range(last_k + 1, len(frames)):
            interp[rel] = kf_out[last_k]
        for si in range(len(kf_sorted) - 1):
            k0, k1 = kf_sorted[si], kf_sorted[si + 1]
            if k1 - k0 <= 1:
                continue
            r0, r1 = kf_out[k0], kf_out[k1]
            g0 = cv2.resize(cv2.cvtColor(np.clip(r0, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
            g1 = cv2.resize(cv2.cvtColor(np.clip(r1, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
            fl_f = cv2.resize(dis.calc(g0, g1, None), (bw, bh), interpolation=cv2.INTER_LINEAR)
            fl_b = cv2.resize(dis.calc(g1, g0, None), (bw, bh), interpolation=cv2.INTER_LINEAR)
            fl_f[:, :, 0] *= sx
            fl_f[:, :, 1] *= sy
            fl_b[:, :, 0] *= sx
            fl_b[:, :, 1] *= sy
            for kk in range(k0 + 1, k1):
                t = (kk - k0) / float(k1 - k0)
                w0 = cv2.remap(r0, gx - t * fl_f[:, :, 0], gy - t * fl_f[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                w1 = cv2.remap(r1, gx - (1.0 - t) * fl_b[:, :, 0], gy - (1.0 - t) * fl_b[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                interp[kk] = (1.0 - t) * w0 + t * w1

    # Blend strictly inside ROI/mask (never mutate outside background/door/actors)
    for rel in range(len(frames)):
        orig_c = frames[rel][ry1:ry2, rx1:rx2].astype(np.float32)
        if full_crop_blend:
            m_u8 = np.zeros((bh, bw), dtype=np.uint8)
            lx1, ly1, lx2, ly2 = roi_local
            m_u8[max(0, ly1) : min(bh, ly2), max(0, lx1) : min(bw, lx2)] = 255
        else:
            m_u8 = kf_masks.get(rel)
            if m_u8 is None:
                # Union with auto mask on frame + nearest keyframe mask for tight coverage
                nearest_k = min(kf_masks, key=lambda k: abs(k - rel))
                m_u8 = np.maximum(
                    kf_masks[nearest_k],
                    _auto_brand_mask_in_roi(frames[rel][ry1:ry2, rx1:rx2], roi_local, dilate_px=blend_dilate),
                )
        rep_h = harmonize_inpaint_patch(orig_c, interp[rel], m_u8)
        fth = cv2.GaussianBlur((m_u8 > 0).astype(np.float32), (17, 17), 3.5)
        fth = np.clip(np.maximum(fth, (m_u8 > 0).astype(np.float32) * 0.96), 0.0, 1.0)[:, :, None]
        frames[rel][ry1:ry2, rx1:rx2] = np.clip(rep_h * fth + orig_c * (1.0 - fth), 0, 255).astype(np.uint8)

    wdir = dst.parent / "_work"
    wdir.mkdir(parents=True, exist_ok=True)
    chunk_mp4 = wdir / f"ui_chunk_{start:06d}_{start + len(frames):06d}.mp4"
    _write_shot_chunk(frames, info, chunk_mp4)
    tmp = wdir / f"{dst.stem}.ui_tmp.mp4"
    _stream_replace_prop_chunks(src, info, [(start, start + len(frames), chunk_mp4)], tmp, hw=hw)
    tmp.replace(dst)
    chunk_mp4.unlink(missing_ok=True)
    return {
        "applied_frames": len(frames),
        "keyframes_used": len(kf_out),
        "start": start,
        "end": start + len(frames),
        "output": str(dst),
        "elapsed_s": round(time.time() - t0, 2),
    }
