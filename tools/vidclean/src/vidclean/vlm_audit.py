"""Mandatory full-video 1fps Gemini VLM blind audit and automatic rework loop."""

from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from vidclean.probe import VideoInfo
from vidclean.vlm_detect import (
    HUANGGUO_BRAND_DESC,
    BrandDetection,
    build_contact_sheet,
    detect_brand_boxes_frame,
    flag_contact_sheet,
    make_gemini_client,
)


@dataclass(slots=True)
class AuditDefect:
    frame: int
    time_s: float
    box_px: tuple[int, int, int, int]
    category: str
    label: str


def vlm_blind_audit(
    video_path: Path,
    *,
    sample_fps: float = 1.0,
    extra_frames: list[int] | None = None,
    brand_desc: str = HUANGGUO_BRAND_DESC,
    scan_model: str = "gemini-3.5-flash-lite",
    confirm_model: str = "gemini-3.5-flash-lite",
    max_workers: int = 3,
) -> dict:
    """Blind-audit the entire video at `sample_fps` + `extra_frames` via 4x4 contact sheets + single-frame confirm."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    step = max(1, int(round(fps / max(0.1, sample_fps))))
    picks = set(range(0, total, step))
    if total > 0:
        picks.add(total - 1)
    if extra_frames:
        for f in extra_frames:
            if 0 <= int(f) < total:
                picks.add(int(f))
    ordered = sorted(picks)

    # Read frames sequentially for fast decoding
    frames_map: dict[int, np.ndarray] = {}
    need_set = set(ordered)
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx in need_set:
            ok_r, fr = cap.retrieve()
            if ok_r and fr is not None:
                frames_map[idx] = fr
        idx += 1
    cap.release()

    samples = [(f, frames_map[f]) for f in ordered if f in frames_map]
    batches = [samples[i : i + 16] for i in range(0, len(samples), 16)]
    cl = make_gemini_client()

    flagged_frames: list[int] = []

    def _audit_batch(batch: list[tuple[int, np.ndarray]]) -> list[int]:
        tiles = [(f"T{i} f={f}", fr) for i, (f, fr) in enumerate(batch)]
        sheet = build_contact_sheet(tiles, cols=4, tile_w=480, tile_h=270)
        fl = flag_contact_sheet(sheet, len(batch), prompt_mode="audit", brand_desc=brand_desc, model=scan_model, client=cl)
        return [batch[i][0] for i in fl]

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_audit_batch, batches):
            flagged_frames.extend(res)

    flagged_frames = sorted(set(flagged_frames))

    # Escalate every flagged tile to single-frame full-res confirm_model to verify real defect + exact box_2d
    defects: list[AuditDefect] = []

    def _confirm_one(fi: int) -> list[AuditDefect]:
        fr = frames_map.get(fi)
        if fr is None:
            return []
        dets = detect_brand_boxes_frame(fr, brand_desc=brand_desc, model=confirm_model, client=cl)
        return [
            AuditDefect(
                frame=fi,
                time_s=round(fi / fps, 2),
                box_px=d.box_px,
                category=d.category,
                label=d.label,
            )
            for d in dets
        ]

    if flagged_frames:
        with ThreadPoolExecutor(max_workers=min(4, len(flagged_frames))) as ex:
            for dlist in ex.map(_confirm_one, flagged_frames):
                defects.extend(dlist)

    # Rough cost estimate (Flash-Lite contact sheets + Hydrogen confirms)
    cost_est_usd = round(len(batches) * 0.0005 + len(flagged_frames) * 0.0012, 4)
    print(
        f"[vidclean:vlm_audit] {video_path.name} | frames={len(samples)} sheets={len(batches)} "
        f"| flagged_tiles={len(flagged_frames)} confirmed_defects={len(defects)} "
        f"| PASS={len(defects) == 0} (~${cost_est_usd})"
    )
    return {
        "passed": len(defects) == 0,
        "defect_count": len(defects),
        "defects": [asdict(d) for d in defects],
        "flagged_frames": flagged_frames,
        "frames_audited": len(samples),
        "sheets_audited": len(batches),
        "cost_est_usd": cost_est_usd,
    }


def _map_frame_to_shot(frame_idx: int, shots: list[tuple[int, int]]) -> tuple[int, int]:
    for a, b in shots:
        if a <= frame_idx < b:
            return (a, b)
    return (max(0, frame_idx - 20), frame_idx + 20)


def run_vlm_rework_loop(
    video_path: Path,
    raw_path: Path,
    info: VideoInfo,
    work_dir: Path,
    *,
    shots: list[tuple[int, int]] | None = None,
    extra_frames: list[int] | None = None,
    max_rounds: int = 2,
    sample_fps: float = 1.0,
    brand_desc: str = HUANGGUO_BRAND_DESC,
    hw: bool = True,
) -> dict:
    """Blind-audit `video_path` and auto-rework defective shots via SAM 2.1 / Nano Banana until 0 defects."""
    from vidclean.engines.tracked_dual import _BatchedLamaMPS
    from vidclean.prop_clean import (
        _clear_mps,
        _compute_shot_person_masks,
        _inpaint_sam2_masks,
        _stream_replace_prop_chunks,
        _write_shot_chunk,
        detect_shots,
    )
    from vidclean.sam2_tracker import track_detections_sam2
    from vidclean.ui_restore import restore_ui_overlap_clip
    from vidclean.vlm_detect import detect_shot_anchors_vlm

    _ = raw_path
    all_shots = shots if shots is not None else detect_shots(video_path)
    rounds_log: list[dict] = []
    cur_extra = list(extra_frames or [])

    for r_idx in range(max_rounds + 1):
        audit = vlm_blind_audit(
            video_path,
            sample_fps=sample_fps,
            extra_frames=cur_extra,
            brand_desc=brand_desc,
        )
        rounds_log.append({"round": r_idx, "defect_count": audit["defect_count"], "defects": audit["defects"][:30]})
        if audit["passed"] or r_idx == max_rounds:
            audit["rounds"] = rounds_log
            return audit

        # Group defects by shot span
        by_shot: dict[tuple[int, int], list[dict]] = {}
        for d in audit["defects"]:
            sp = _map_frame_to_shot(int(d["frame"]), all_shots)
            by_shot.setdefault(sp, []).append(d)

        print(f"[vidclean:rework] Round {r_idx + 1}/{max_rounds}: repairing {len(by_shot)} shot(s) ...")
        chunk_dir = work_dir / f"rework_r{r_idx + 1}_{video_path.stem}"
        shutil.rmtree(chunk_dir, ignore_errors=True)
        chunk_dir.mkdir(parents=True, exist_ok=True)
        lama = _BatchedLamaMPS(target_hw=(256, 384))
        cap = cv2.VideoCapture(str(video_path))
        chunk_spans: list[tuple[int, int, Path]] = []
        next_extra: list[int] = []
        extra_dil = 12 * (r_idx + 1)

        for (a, b), dlist in sorted(by_shot.items()):
            cap.set(cv2.CAP_PROP_POS_FRAMES, a)
            frames: list[np.ndarray] = []
            for _ in range(max(1, b - a)):
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                frames.append(fr)
            if not frames:
                continue
            # Seed SAM 2.1 directly with confirmed defect boxes + full shot VLM anchors
            seed_anchors: list[tuple[int, list[BrandDetection]]] = []
            for d in dlist:
                lf = max(0, min(len(frames) - 1, int(d["frame"]) - a))
                seed_anchors.append(
                    (
                        lf,
                        [
                            BrandDetection(
                                box_px=tuple(int(v) for v in d["box_px"]),  # type: ignore[arg-type]
                                category=d["category"],
                                has_foreground_hand_or_head=True,
                                label=str(d.get("label", "rework")),
                            )
                        ],
                    )
                )
            more_anchors = detect_shot_anchors_vlm(frames, brand_desc=brand_desc, anchor_stride=24)
            anchors = seed_anchors + more_anchors
            pms = _compute_shot_person_masks(frames, step=2)
            tracked = track_detections_sam2(frames, anchors, person_masks=pms, extra_dilate=extra_dil)

            ui_tracks = [tm for tm in tracked if tm.category == "ui_overlap"]
            reg_tracks = [tm for tm in tracked if tm.category != "ui_overlap"]
            changed = 0
            for tm in reg_tracks:
                changed += _inpaint_sam2_masks(lama, frames, tm.masks)
            if ui_tracks:
                ui_masks = [np.zeros(frames[0].shape[:2], dtype=np.uint8) for _ in frames]
                for tm in ui_tracks:
                    for fi, m_u8 in tm.masks.items():
                        ui_masks[fi] = np.maximum(ui_masks[fi], m_u8)
                try:
                    c_ui, _ = restore_ui_overlap_clip(frames, ui_masks, kf_step=6)
                    changed += c_ui
                except Exception as exc:
                    print(f"[vidclean:rework] WARN ui_restore failed ({exc}); falling back to LaMa")
                    for tm in ui_tracks:
                        changed += _inpaint_sam2_masks(lama, frames, tm.masks)

            if changed > 0:
                cm = chunk_dir / f"{a:06d}_{a + len(frames):06d}.mp4"
                _write_shot_chunk(frames, info, cm)
                chunk_spans.append((a, a + len(frames), cm))
                next_extra.extend([a + 2, a + len(frames) // 2, a + max(0, len(frames) - 3)])
            del frames, pms, tracked
            _clear_mps()

        cap.release()
        del lama
        _clear_mps()

        if chunk_spans:
            tmp = work_dir / f"{video_path.stem}.rework_tmp.mp4"
            _stream_replace_prop_chunks(video_path, info, chunk_spans, tmp, hw=hw)
            tmp.replace(video_path)
        shutil.rmtree(chunk_dir, ignore_errors=True)
        cur_extra = sorted(set(cur_extra + next_extra))

    return {"passed": False, "defect_count": -1, "defects": [], "rounds": rounds_log}
