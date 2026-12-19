"""Subtitle-safe automatic watermark detection + single contact-sheet preview."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from vidclean.probe import probe_video
from vidclean.profile import ROIBox


@dataclass(slots=True)
class DetectionResult:
    has_watermark: bool
    watermark_type: str  # none | semi_transparent | opaque | jumping
    rois: list[ROIBox]
    is_semi_transparent: bool
    confidence: float
    contact_sheet_path: Path | None
    notes: str


def _sample_frames(video_path: Path, count: int = 48) -> tuple[list[np.ndarray], list[int]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    start_f = max(0, int(total * 0.05))
    end_f = max(start_f + 1, int(total * 0.95))
    if end_f - start_f <= count:
        indices = list(range(start_f, end_f))
    else:
        indices = np.linspace(start_f, end_f - 1, count, dtype=int).tolist()

    frames: list[np.ndarray] = []
    valid_indices: list[int] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
            valid_indices.append(idx)
    cap.release()
    if not frames:
        raise RuntimeError(f"Failed to sample frames from {video_path}")
    return frames, valid_indices


def _sobel_mag(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _iou(a: ROIBox, b: ROIBox) -> float:
    ax1, ay1, ax2, ay2 = a.x, a.y, a.x + a.w, a.y + a.h
    bx1, by1, bx2, by2 = b.x, b.y, b.x + b.w, b.y + b.h
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area = a.w * a.h + b.w * b.h - inter
    return inter / max(area, 1)


def _detect_in_chunk(
    chunk_frames: list[np.ndarray],
    exclude_subtitles: bool,
    quarter: int | None,
) -> tuple[list[tuple[ROIBox, bool, float]], np.ndarray]:
    arr = np.stack(chunk_frames, axis=0)  # N, H, W, 3
    n, h, w, _ = arr.shape
    med_bgr = np.median(arr, axis=0).astype(np.uint8)
    if n < 3:
        return [], med_bgr

    grays = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in chunk_frames], axis=0)
    edges = np.stack([_sobel_mag(g) for g in grays], axis=0)

    med_edge = np.median(edges, axis=0)
    med_gray = np.median(grays, axis=0)
    med_self_edge = _sobel_mag(med_gray)
    pix_std = np.std(grays, axis=0)

    # Watermarks have persistent edges both per-frame and in the temporal median.
    # Require scene content around them to have noticeable variation OR high median edge.
    global_activity = float(np.percentile(pix_std, 75))
    if global_activity < 4.0:
        # Nearly static video (e.g., slideshow): cannot reliably distinguish watermark from static bg
        return [], med_bgr

    # Persistent edge score
    edge_score = np.minimum(med_edge, med_self_edge)
    thresh = min(75.0, max(32.0, float(np.percentile(edge_score, 98.5)) * 0.45))
    mask = (edge_score > thresh).astype(np.uint8) * 255

    # Exclude bottom-center subtitle zone
    if exclude_subtitles:
        sx1, sx2 = int(0.15 * w), int(0.85 * w)
        sy1, sy2 = int(0.72 * h), int(0.96 * h)
        mask[sy1:sy2, sx1:sx2] = 0

    # Ignore extreme 2px frame borders (letterbox edge artifacts)
    mask[:3, :] = 0
    mask[-3:, :] = 0
    mask[:, :3] = 0
    mask[:, -3:] = 0

    # Dilate to group logo + text characters into coherent boxes
    kw = max(9, int(w * 0.018) | 1)
    kh = max(7, int(h * 0.012) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    grouped = cv2.dilate(mask, kernel, iterations=1)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    frame_area = w * h
    found: list[tuple[ROIBox, bool, float]] = []

    for lbl in range(1, num_labels):
        x, y, bw, bh, _ = [int(v) for v in stats[lbl]]
        area = bw * bh
        if bw < 16 or bh < 12:
            continue
        if area < 0.0005 * frame_area or area > 0.16 * frame_area:
            continue
        if bw > 0.7 * w or bh > 0.45 * h:
            continue

        # Check how persistent the edges inside this box really are vs surrounding background motion
        sub_mask = mask[y : y + bh, x : x + bw] > 0
        edge_pixels = int(sub_mask.sum())
        if edge_pixels < 18:
            continue

        # Compare temporal std on edge pixels vs a slightly expanded ring around the box
        rx1, ry1 = max(0, x - 16), max(0, y - 16)
        rx2, ry2 = min(w, x + bw + 16), min(h, y + bh + 16)
        ring_std = float(np.median(pix_std[ry1:ry2, rx1:rx2]))
        in_std = float(np.median(pix_std[y : y + bh, x : x + bw][sub_mask]))
        std_ratio = in_std / max(ring_std, 1.0)

        # If background moves (ring_std > 10) and interior moves almost identically (std_ratio > 0.90),
        # it is likely static background scenery rather than an overlay watermark.
        if ring_std > 10.0 and std_ratio > 0.88:
            continue

        is_semi = 0.15 <= std_ratio <= 0.85
        conf = float(np.clip(1.0 - min(std_ratio, 1.0) * 0.6, 0.25, 0.98))
        pad = 6
        bx = max(0, x - pad)
        by = max(0, y - pad)
        bbw = min(w - bx, bw + 2 * pad)
        bbh = min(h - by, bh + 2 * pad)
        found.append((ROIBox(bx, by, bbw, bbh, quarter=quarter), is_semi, conf))

    return found, med_bgr


def _build_contact_sheet(
    frames: list[np.ndarray],
    med_bgr: np.ndarray,
    rois: list[ROIBox],
    out_path: Path,
    exclude_subtitles: bool,
) -> Path:
    h, w = med_bgr.shape[:2]
    picks = [frames[len(frames) // 5], frames[len(frames) // 2], frames[(len(frames) * 4) // 5]]

    annotated: list[np.ndarray] = []
    for idx, fr in enumerate(picks):
        vis = fr.copy()
        if exclude_subtitles:
            sx1, sx2 = int(0.15 * w), int(0.85 * w)
            sy1, sy2 = int(0.72 * h), int(0.96 * h)
            cv2.rectangle(vis, (sx1, sy1), (sx2, sy2), (80, 200, 80), 2)
        for r in rois:
            cv2.rectangle(vis, (r.x, r.y), (r.x + r.w, r.y + r.h), (0, 0, 255), 3)
            label = f"ROI {r.x},{r.y} {r.w}x{r.h}" + (f" Q{r.quarter}" if r.quarter is not None else "")
            cv2.putText(vis, label, (r.x, max(24, r.y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(vis, f"Sample #{idx + 1}", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
        annotated.append(vis)

    # 4 corners zoomed from temporal median
    cw, ch = max(120, int(w * 0.28)), max(80, int(h * 0.22))
    corners = [
        ("Top-Left Median", med_bgr[:ch, :cw]),
        ("Top-Right Median", med_bgr[:ch, w - cw :]),
        ("Bot-Left Median", med_bgr[h - ch :, :cw]),
        ("Bot-Right Median", med_bgr[h - ch :, w - cw :]),
    ]
    corner_tiles: list[np.ndarray] = []
    tile_w, tile_h = 360, 240
    for title, crop in corners:
        resized = cv2.resize(crop, (tile_w, tile_h), interpolation=cv2.INTER_CUBIC)
        cv2.putText(resized, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        corner_tiles.append(resized)

    top_grid = np.hstack([corner_tiles[0], corner_tiles[1]])
    bot_grid = np.hstack([corner_tiles[2], corner_tiles[3]])
    corner_panel = np.vstack([top_grid, bot_grid])

    # Resize annotated sample frames to uniform height matching corner_panel
    target_h = corner_panel.shape[0]
    scaled_samples = []
    for vis in annotated:
        scale = target_h / vis.shape[0]
        sw = max(120, int(vis.shape[1] * scale))
        scaled_samples.append(cv2.resize(vis, (sw, target_h), interpolation=cv2.INTER_AREA))

    sheet = np.hstack(scaled_samples + [corner_panel])
    if sheet.shape[1] > 1800:
        s = 1800 / sheet.shape[1]
        sheet = cv2.resize(sheet, (1800, max(100, int(sheet.shape[0] * s))), interpolation=cv2.INTER_AREA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out_path


def detect_watermarks(
    video_path: Path,
    work_dir: Path,
    exclude_subtitles: bool = True,
    sample_count: int = 48,
) -> DetectionResult:
    """Detect static or corner-jumping watermarks and generate preview_detect.jpg."""
    _ = probe_video(video_path)
    frames, _ = _sample_frames(video_path, count=sample_count)

    # Full-clip detection
    global_hits, med_bgr = _detect_in_chunk(frames, exclude_subtitles=exclude_subtitles, quarter=None)

    # Quarterly detection to catch jumping watermarks
    q_size = max(3, len(frames) // 4)
    quarter_hits: list[tuple[ROIBox, bool, float]] = []
    for q in range(4):
        chunk = frames[q * q_size : (q + 1) * q_size if q < 3 else len(frames)]
        if len(chunk) >= 4:
            hits, _ = _detect_in_chunk(chunk, exclude_subtitles=exclude_subtitles, quarter=q)
            quarter_hits.extend(hits)

    merged_rois: list[ROIBox] = []
    semi_flags: list[bool] = []
    confs: list[float] = []

    for box, is_semi, conf in global_hits:
        merged_rois.append(box)
        semi_flags.append(is_semi)
        confs.append(conf)

    # Add quarterly boxes that aren't already covered by global boxes
    for qbox, is_semi, conf in quarter_hits:
        if any(_iou(qbox, g) > 0.35 for g in merged_rois):
            continue
        merged_rois.append(qbox)
        semi_flags.append(is_semi)
        confs.append(conf)

    # Merge same-position quarterly boxes that appeared in >=3 quarters into a persistent ROI
    if len(merged_rois) > 1:
        consolidated: list[ROIBox] = []
        used = [False] * len(merged_rois)
        for i, b in enumerate(merged_rois):
            if used[i]:
                continue
            cluster = [b]
            used[i] = True
            for j in range(i + 1, len(merged_rois)):
                if not used[j] and _iou(b, merged_rois[j]) > 0.35:
                    cluster.append(merged_rois[j])
                    used[j] = True
            if len(cluster) >= 3 or any(c.quarter is None for c in cluster):
                x1 = min(c.x for c in cluster)
                y1 = min(c.y for c in cluster)
                x2 = max(c.x + c.w for c in cluster)
                y2 = max(c.y + c.h for c in cluster)
                consolidated.append(ROIBox(x1, y1, x2 - x1, y2 - y1, quarter=None))
            else:
                consolidated.extend(cluster)
        merged_rois = consolidated

    sheet_path = _build_contact_sheet(
        frames=frames,
        med_bgr=med_bgr,
        rois=merged_rois,
        out_path=work_dir / "preview_detect.jpg",
        exclude_subtitles=exclude_subtitles,
    )

    if not merged_rois:
        return DetectionResult(
            has_watermark=False,
            watermark_type="none",
            rois=[],
            is_semi_transparent=False,
            confidence=0.9,
            contact_sheet_path=sheet_path,
            notes="No persistent watermark edges detected outside subtitle zone.",
        )

    has_jumping = any(r.quarter is not None for r in merged_rois)
    is_semi = all(semi_flags) if semi_flags else False
    wm_type = "jumping" if has_jumping else ("semi_transparent" if is_semi else "opaque")
    avg_conf = sum(confs) / len(confs) if confs else 0.7

    return DetectionResult(
        has_watermark=True,
        watermark_type=wm_type,
        rois=merged_rois,
        is_semi_transparent=is_semi,
        confidence=avg_conf,
        contact_sheet_path=sheet_path,
        notes=f"Detected {len(merged_rois)} ROI(s), type={wm_type}.",
    )
