"""Audit -> touch-up loop for catching and removing any remaining brand/icon hits."""

from __future__ import annotations

import subprocess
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
    ocr_frame,
)
from vidclean.encode import build_audio_copy_args
from vidclean.engines.roi_inpaint import harmonize_inpaint_patch
from vidclean.engines.tracked_dual import _BatchedLamaMPS
from vidclean.probe import probe_video
from vidclean.prop_clean import _build_tight_prop_mask, decide_prop_protect_mask, get_person_mask


def _bucket_512_hw(rcw: int, rch: int) -> tuple[int, int]:
    long_side = max(rcw, rch)
    if long_side > 512:
        s = 512.0 / long_side
        iw = int(round(rcw * s))
        ih = int(round(rch * s))
    else:
        iw, ih = rcw, rch
    iw = min(512, max(64, ((iw + 63) // 64) * 64))
    ih = min(512, max(64, ((ih + 63) // 64) * 64))
    return ih, iw


def touch_up(
    clean_path: Path,
    raw_path: Path,
    audit_result: dict,
    out_path: Path,
    dilate_px: int = 9,
) -> Path:
    """Re-process only frames within ±6 of OCR/icon audit hits (CRF 14) + audio cleanly."""
    hits = list(audit_result.get("hits", [])) + list(audit_result.get("icon_details", []))
    if not hits:
        return clean_path

    info = probe_video(clean_path)
    raw_info = probe_video(raw_path)

    hit_map: dict[int, list[tuple[int, int, int, int]]] = {}
    candidate_set: set[int] = set()
    max_brand_area = 0.09 * float(info.width * info.height)
    max_icon_area = 0.08 * float(info.width * info.height)
    top_y = int(round(0.13 * info.height))
    for item in audit_result.get("hits", []):
        raw_box = tuple(int(v) for v in item["box"])
        sp_box = brand_span_box(str(item.get("text", "")), raw_box)  # type: ignore[arg-type]
        box = sp_box if sp_box is not None else raw_box
        if (box[2] - box[0]) * (box[3] - box[1]) > max_brand_area:
            continue
        hf = int(item["frame"])
        hit_map.setdefault(hf, []).append(box)  # type: ignore[arg-type]
        for f_i in range(max(0, hf - 6), hf + 7):
            candidate_set.add(f_i)
    for item in audit_result.get("icon_details", []):
        box = tuple(int(v) for v in item["box"])
        if box[1] < top_y or (box[2] - box[0]) * (box[3] - box[1]) > max_icon_area:
            continue
        hf = int(item["frame"])
        hit_map.setdefault(hf, []).append(box)  # type: ignore[arg-type]
        for f_i in range(max(0, hf - 6), hf + 7):
            candidate_set.add(f_i)
    if not candidate_set:
        return clean_path

    lama = _BatchedLamaMPS(target_hw=(256, 256))
    dilate_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    dec_cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(clean_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    enc_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{info.width}x{info.height}",
        "-r",
        info.r_frame_rate,
        "-i",
        "pipe:0",
    ]
    if info.has_audio or raw_info.has_audio:
        audio_src = clean_path if info.has_audio else raw_path
        enc_cmd.extend(["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a?"])
        if audio_src == raw_path and info.duration + 1.0 < raw_info.duration:
            enc_cmd.append("-shortest")
    else:
        enc_cmd.extend(["-map", "0:v:0"])
    enc_cmd.extend(["-c:v", "libx264", "-crf", "14", "-preset", "medium"])
    pix_fmt = info.pix_fmt if info.pix_fmt in {"yuv420p", "yuv420p10le", "yuv422p", "yuv444p"} else "yuv420p"
    enc_cmd.extend(["-pix_fmt", pix_fmt])
    if info.color_space and info.color_space != "unknown":
        enc_cmd.extend(["-colorspace", info.color_space])
    if info.color_transfer and info.color_transfer != "unknown":
        enc_cmd.extend(["-color_trc", info.color_transfer])
    if info.color_primaries and info.color_primaries != "unknown":
        enc_cmd.extend(["-color_primaries", info.color_primaries])
    enc_cmd.extend(build_audio_copy_args(raw_info))
    enc_cmd.extend(["-movflags", "+faststart", str(out_path)])

    dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert dec_proc.stdout is not None and enc_proc.stdin is not None

    frame_bytes = info.width * info.height * 3
    chunk_size = 60
    processed = 0
    touched_frames = 0

    def _process_chunk(batch: list[np.ndarray], start_idx: int) -> None:
        nonlocal touched_frames
        n = len(batch)
        active_indices = [i for i in range(n) if (start_idx + i) in candidate_set]
        if not active_indices:
            for f in batch:
                enc_proc.stdin.write(f.tobytes())
            return

        thumbs = [
            cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
            for f in batch
        ]
        shot_breaks = [
            float(np.mean(np.abs(thumbs[m + 1] - thumbs[m]))) > 18.0
            for m in range(max(0, n - 1))
        ]

        def _same_shot(a: int, b: int) -> bool:
            if a == b:
                return True
            lo, hi = (a, b) if a < b else (b, a)
            return not any(shot_breaks[lo:hi])

        buckets: dict[
            tuple[int, int],
            list[tuple[int, int, int, int, int, np.ndarray, np.ndarray, np.ndarray]],
        ] = {}

        for i in active_indices:
            abs_i = start_idx + i
            f = batch[i]
            ocr_hits = ocr_frame(f)
            cur_brands = [
                b for b in group_brand_boxes(ocr_hits) if (b[2] - b[0]) * (b[3] - b[1]) <= max_brand_area
            ]
            cur_icons = [
                b
                for b in detect_strict_mango_emblems(f)
                if b[1] >= top_y and (b[2] - b[0]) * (b[3] - b[1]) <= max_icon_area
            ]
            non_b = [box for txt, _, box in ocr_hits if not is_brand(txt)]

            boxes: list[tuple[int, int, int, int]] = list(cur_brands) + list(cur_icons)
            for hf, hboxes in hit_map.items():
                if abs(hf - abs_i) <= 6:
                    hj = hf - start_idx
                    if 0 <= hj < n and not _same_shot(i, hj):
                        continue
                    boxes.extend(hboxes)

            if not boxes:
                continue

            pm = get_person_mask(f, accurate=False)
            raw_mask = np.zeros((info.height, info.width), dtype=np.uint8)
            prot = build_dark_outline_protect_mask(f, non_b, solid_rect=True)
            for b in boxes:
                ex = expand_block(f, b)
                tight_m = _build_tight_prop_mask(f, ex)
                box_prot, _ = decide_prop_protect_mask(f, ex, pm, non_b)
                if np.any(box_prot):
                    tight_m = np.where(box_prot > 0, 0, tight_m).astype(np.uint8)
                    prot = np.maximum(prot, np.where(_build_tight_prop_mask(f, ex) > 0, box_prot, 0).astype(np.uint8))
                raw_mask = np.maximum(raw_mask, tight_m)
            mask_d = cv2.dilate(raw_mask, dilate_kern) if dilate_px > 0 else raw_mask
            prot_solid = build_dark_outline_protect_mask(f, non_b, solid_rect=True)
            prot_glyph = build_dark_outline_protect_mask(f, non_b, solid_rect=False)
            sub_zone = (prot_solid > 0) & (prot_glyph == 0)
            if np.any(sub_zone):
                gray_f = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                glyph = (
                    cv2.dilate(
                        ((np.min(f, axis=2) > 200) | (gray_f < 70)).astype(np.uint8) * 255,
                        np.ones((3, 3), np.uint8),
                    )
                    > 0
                )
                telea_m = ((mask_d > 0) & sub_zone & (~glyph)).astype(np.uint8) * 255
                if np.any(telea_m):
                    repaired_t = cv2.inpaint(f, telea_m, 5, cv2.INPAINT_TELEA)
                    f[telea_m > 0] = repaired_t[telea_m > 0]
            if np.any(prot):
                mask_d[prot > 0] = 0
            if not np.any(mask_d):
                continue

            num_reg, lbls, stats, _ = cv2.connectedComponentsWithStats(mask_d)
            for reg_i in range(1, num_reg):
                rx, ry, rw, rh, area = [int(v) for v in stats[reg_i]]
                if area < 32:
                    continue
                pad_r = 48
                rcx1 = max(0, rx - pad_r)
                rcy1 = max(0, ry - pad_r)
                rcx2 = min(info.width, rx + rw + pad_r)
                rcy2 = min(info.height, ry + rh + pad_r)
                rcw = min(info.width, ((rcx2 - rcx1 + 7) // 8) * 8)
                rch = min(info.height, ((rcy2 - rcy1 + 7) // 8) * 8)
                if rcx1 + rcw > info.width:
                    rcx1 = max(0, info.width - rcw)
                if rcy1 + rch > info.height:
                    rcy1 = max(0, info.height - rch)

                r_crop = f[rcy1 : rcy1 + rch, rcx1 : rcx1 + rcw].copy()
                r_mask = (lbls[rcy1 : rcy1 + rch, rcx1 : rcx1 + rcw] == reg_i).astype(np.float32)
                if not np.any(r_mask):
                    continue
                r_prot = prot[rcy1 : rcy1 + rch, rcx1 : rcx1 + rcw]
                inf_h, inf_w = _bucket_512_hw(rcw, rch)
                buckets.setdefault((inf_h, inf_w), []).append((i, rcx1, rcy1, rcw, rch, r_crop, r_mask, r_prot))
                touched_frames += 1

        for (inf_h, inf_w), items in buckets.items():
            b_crops = [it[5] for it in items]
            b_masks = [it[6] for it in items]
            rep_list = lama.inpaint_batch(b_crops, b_masks, target_hw=(inf_h, inf_w), max_subbatch=16)
            for (fi, rcx1, rcy1, rcw, rch, _, r_mask, r_prot), rep in zip(items, rep_list):
                cur_patch = batch[fi][rcy1 : rcy1 + rch, rcx1 : rcx1 + rcw].astype(np.float32)
                rep_h = harmonize_inpaint_patch(cur_patch, rep.astype(np.float32), (r_mask > 0.5).astype(np.uint8) * 255)
                r_feather = cv2.GaussianBlur(r_mask, (11, 11), 2.5)
                r_feather = np.clip(np.maximum(r_feather, r_mask * 0.92), 0.0, 1.0)
                if np.any(r_prot):
                    r_feather = np.where(r_prot > 0, 0.0, r_feather)
                rf3 = r_feather[:, :, None]
                comp = rep_h * rf3 + cur_patch * (1.0 - rf3)
                batch[fi][rcy1 : rcy1 + rch, rcx1 : rcx1 + rcw] = np.clip(comp, 0, 255).astype(np.uint8)

        for f in batch:
            enc_proc.stdin.write(f.tobytes())

    buf: list[np.ndarray] = []
    try:
        while True:
            raw = dec_proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((info.height, info.width, 3)).copy()
            buf.append(frame)
            if len(buf) >= chunk_size:
                _process_chunk(buf, processed)
                processed += len(buf)
                buf.clear()
        if buf:
            _process_chunk(buf, processed)
            processed += len(buf)
    finally:
        dec_proc.stdout.close()
        enc_proc.stdin.close()
        dec_rc = dec_proc.wait()
        enc_err = enc_proc.stderr.read() if enc_proc.stderr else b""
        enc_rc = enc_proc.wait()
        if enc_rc != 0 or dec_rc != 0:
            raise RuntimeError(
                f"touch_up failed (dec={dec_rc}, enc={enc_rc}): "
                f"{enc_err.decode('utf-8', 'ignore')[-600:]}"
            )

    print(f"[vidclean:touch_up] Processed {processed} frames ({touched_frames} region passes) -> {out_path.name}")
    return out_path
