"""Objective residual verification and diagnostic contact-sheet generator."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vidclean.brand_ocr import detect_mango_leaf_icons, is_brand, ocr_frame
from vidclean.engines.tracked_dual import LogoSprite
from vidclean.probe import probe_video


def _window_grad_score(frame_bgr: np.ndarray, sp: LogoSprite, x: int, y: int, search_pad: int = 24) -> float:
    h, w = frame_bgr.shape[:2]
    sh, sw = sp.alpha.shape[:2]
    x1 = max(0, x - search_pad)
    y1 = max(0, y - search_pad)
    x2 = min(w, x + sw + search_pad)
    y2 = min(h, y + sh + search_pad)
    if x2 - x1 < sw + 1 or y2 - y1 < sh + 1:
        return 0.0
    sub = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx_s = cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3)
    gy_s = cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3)
    res = (
        cv2.matchTemplate(gx_s, sp.gx, cv2.TM_CCOEFF_NORMED)
        + cv2.matchTemplate(gy_s, sp.gy, cv2.TM_CCOEFF_NORMED)
    ) * 0.5
    _, mv, _, _ = cv2.minMaxLoc(res)
    return float(mv)


def residual_report(
    raw_path: Path,
    clean_path: Path,
    traj: dict[str, np.ndarray],
    sprites: dict[str, LogoSprite],
    out_jpg: Path,
    step: int = 10,
    start_time: float = 0.0,
) -> dict:
    """Compare raw vs clean frames along tracked trajectory and build worst-12 residual sheet."""
    raw_info = probe_video(raw_path)
    clean_info = probe_video(clean_path)
    fps = raw_info.fps
    start_offset = int(round(start_time * fps))
    t_len = len(traj["valid"])

    cap_r = cv2.VideoCapture(str(raw_path))
    cap_c = cv2.VideoCapture(str(clean_path))
    if start_offset > 0:
        cap_r.set(cv2.CAP_PROP_POS_FRAMES, start_offset)

    clean_tot = int(cap_c.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    rows: list[tuple[int, float, float, int, int, str]] = []  # (abs_idx, raw_sc, clean_sc, lx, ly, sp_key)

    local_idx = 0
    while True:
        ok_c = cap_c.grab()
        ok_r = cap_r.grab()
        if not ok_c or not ok_r:
            break
        abs_idx = start_offset + local_idx
        if abs_idx >= t_len:
            break
        if local_idx % step == 0 and traj.get("present", traj["valid"])[abs_idx]:
            ok_rf, fr_r = cap_r.retrieve()
            ok_cf, fr_c = cap_c.retrieve()
            if ok_rf and ok_cf and fr_r is not None and fr_c is not None:
                sp_key = "L" if traj["sprite_side"][abs_idx] == 0 else "R"
                sp = sprites.get(sp_key) or next(iter(sprites.values()))
                lx = int(round(float(traj["x"][abs_idx])))
                ly = int(round(float(traj["y"][abs_idx])))
                r_sc = _window_grad_score(fr_r, sp, lx, ly)
                c_sc = _window_grad_score(fr_c, sp, lx, ly)
                rows.append((abs_idx, r_sc, c_sc, lx, ly, sp_key))
        local_idx += 1

    cap_r.release()
    cap_c.release()

    if not rows:
        raise RuntimeError(f"No valid frames sampled in residual_report for {clean_path}")

    raw_scores = np.array([r[1] for r in rows], dtype=np.float32)
    clean_scores = np.array([r[2] for r in rows], dtype=np.float32)

    worst = sorted(rows, key=lambda r: r[2], reverse=True)[:12]

    # Build native-resolution side-by-side crops for top-12 worst frames
    cap_r = cv2.VideoCapture(str(raw_path))
    cap_c = cv2.VideoCapture(str(clean_path))
    h, w = raw_info.height, raw_info.width
    max_tw = max(s.alpha.shape[1] for s in sprites.values())
    max_th = max(s.alpha.shape[0] for s in sprites.values())
    tile_w = min(w, max_tw + 80)
    tile_h = min(h, max_th + 80)

    pair_tiles: list[np.ndarray] = []
    for abs_idx, r_sc, c_sc, lx, ly, sp_key in worst:
        sp = sprites.get(sp_key) or next(iter(sprites.values()))
        sh, sw = sp.alpha.shape[:2]
        cx, cy = lx + sw // 2, ly + sh // 2
        x1 = max(0, min(w - tile_w, cx - tile_w // 2))
        y1 = max(0, min(h - tile_h, cy - tile_h // 2))

        cap_r.set(cv2.CAP_PROP_POS_FRAMES, abs_idx)
        _, fr_r = cap_r.read()
        cap_c.set(cv2.CAP_PROP_POS_FRAMES, max(0, abs_idx - start_offset))
        _, fr_c = cap_c.read()
        if fr_r is None or fr_c is None:
            continue
        cr_r = fr_r[y1 : y1 + tile_h, x1 : x1 + tile_w].copy()
        cr_c = fr_c[y1 : y1 + tile_h, x1 : x1 + tile_w].copy()
        cv2.putText(cr_r, f"RAW f={abs_idx} t={abs_idx/fps:.1f}s ({r_sc:.2f})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        cv2.putText(cr_c, f"CLN ({c_sc:.2f})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 230, 0), 2)
        pair_tiles.append(np.hstack([cr_r, cr_c]))

    # Bottom strip: 3 full clean frames at 15%, 50%, 85%
    full_thumbs: list[np.ndarray] = []
    thumb_h = 360
    thumb_w = max(120, int(w * thumb_h / h))
    for frac in (0.15, 0.50, 0.85):
        idx = min(clean_tot - 1, max(0, int(clean_tot * frac)))
        cap_c.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fc = cap_c.read()
        if ok and fc is not None:
            vis = cv2.resize(fc, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
            cv2.putText(vis, f"{int(frac*100)}% clean", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 230, 0), 2)
            full_thumbs.append(vis)

    cap_r.release()
    cap_c.release()

    # Arrange 12 worst pairs in 2 columns x 6 rows (or fewer if <12)
    while len(pair_tiles) % 2 != 0:
        pair_tiles.append(np.zeros_like(pair_tiles[0]))
    grid_rows = [np.hstack([pair_tiles[i], pair_tiles[i + 1]]) for i in range(0, len(pair_tiles), 2)]
    grid = np.vstack(grid_rows)

    if full_thumbs:
        strip = np.hstack(full_thumbs)
        if strip.shape[1] < grid.shape[1]:
            pad_r = np.zeros((strip.shape[0], grid.shape[1] - strip.shape[1], 3), dtype=np.uint8)
            strip = np.hstack([strip, pad_r])
        elif strip.shape[1] > grid.shape[1]:
            s = grid.shape[1] / strip.shape[1]
            strip = cv2.resize(strip, (grid.shape[1], max(80, int(strip.shape[0] * s))), interpolation=cv2.INTER_AREA)
        sheet = np.vstack([grid, strip])
    else:
        sheet = grid

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])

    clean_mean = float(np.mean(clean_scores))
    clean_p95 = float(np.percentile(clean_scores, 95))
    clean_p99 = float(np.percentile(clean_scores, 99))
    clean_max = float(np.max(clean_scores))
    gt_030 = int((clean_scores > 0.30).sum())

    report = {
        "sampled": len(rows),
        "raw_p99": float(np.percentile(raw_scores, 99)),
        "raw_max": float(np.max(raw_scores)),
        "clean_mean": clean_mean,
        "clean_p95": clean_p95,
        "clean_p99": clean_p99,
        "clean_max": clean_max,
        "gt_030": gt_030,
        "worst_frames": [r[0] for r in worst],
        "out_jpg": str(out_jpg),
        "passed": (clean_p99 < 0.25 and clean_max < 0.35),
        "clean_dur": clean_info.duration,
    }
    print(
        f"[vidclean:verify] {clean_path.name} | sampled={len(rows)} | "
        f"raw p99={report['raw_p99']:.3f} max={report['raw_max']:.3f} -> "
        f"clean mean={clean_mean:.3f} p95={clean_p95:.3f} p99={clean_p99:.3f} max={clean_max:.3f} "
        f"(>0.30: {gt_030}) | PASS={report['passed']}"
    )
    return report


def ocr_audit(
    clean_path: Path,
    out_jpg: Path,
    step: int = 5,
    start_time: float = 0.0,
) -> dict:
    """Run Apple Vision OCR every `step` frames of clean_path to verify 0 brand hits remain."""
    info = probe_video(clean_path)
    fps = info.fps or 30.0
    cap = cv2.VideoCapture(str(clean_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {clean_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    sampled = 0
    brand_hits: list[dict] = []
    icon_hits: list[dict] = []
    hit_crops: list[np.ndarray] = []

    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok_f, fr = cap.retrieve()
            if ok_f and fr is not None:
                sampled += 1
                t_s = start_time + idx / fps
                hits = ocr_frame(fr, max_side=960)
                for txt, conf, box in hits:
                    if is_brand(txt):
                        brand_hits.append(
                            {
                                "frame": idx,
                                "time_s": round(t_s, 2),
                                "text": txt,
                                "conf": round(conf, 3),
                                "box": box,
                            }
                        )
                        if len(hit_crops) < 12:
                            h, w = fr.shape[:2]
                            x1, y1, x2, y2 = box
                            cx1, cy1 = max(0, x1 - 48), max(0, y1 - 48)
                            cx2, cy2 = min(w, x2 + 48), min(h, y2 + 48)
                            crop = cv2.resize(fr[cy1:cy2, cx1:cx2], (420, 240), interpolation=cv2.INTER_AREA)
                            cv2.putText(
                                crop,
                                f"OCR f={idx} t={t_s:.1f}s {txt[:14]}",
                                (8, 24),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.52,
                                (0, 0, 255),
                                2,
                            )
                            hit_crops.append(crop)

                icons = detect_mango_leaf_icons(fr)
                for box in icons:
                    icon_hits.append(
                        {
                            "frame": idx,
                            "time_s": round(t_s, 2),
                            "box": box,
                        }
                    )
                    if len(hit_crops) < 12:
                        h, w = fr.shape[:2]
                        x1, y1, x2, y2 = box
                        cx1, cy1 = max(0, x1 - 48), max(0, y1 - 48)
                        cx2, cy2 = min(w, x2 + 48), min(h, y2 + 48)
                        crop = cv2.resize(fr[cy1:cy2, cx1:cx2], (420, 240), interpolation=cv2.INTER_AREA)
                        cv2.putText(
                            crop,
                            f"ICON f={idx} t={t_s:.1f}s",
                            (8, 24),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 165, 255),
                            2,
                        )
                        hit_crops.append(crop)
        idx += 1

    # If 0 hits, sample 12 evenly spaced full frames to visually prove clean output
    if not hit_crops:
        for f_idx in np.linspace(0, max(0, total_frames - 1), min(12, total_frames), dtype=int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
            ok_f, fr = cap.read()
            if ok_f and fr is not None:
                h, w = fr.shape[:2]
                tw = 360
                th = max(180, int(round(h * tw / w)))
                vis = cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA)
                cv2.putText(
                    vis,
                    f"f={int(f_idx)} t={start_time + int(f_idx)/fps:.1f}s OK",
                    (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 230, 0),
                    2,
                )
                hit_crops.append(vis)

    cap.release()

    if hit_crops:
        while len(hit_crops) % 3 != 0:
            hit_crops.append(np.zeros_like(hit_crops[0]))
        rows = [np.hstack(hit_crops[i : i + 3]) for i in range(0, len(hit_crops), 3)]
        sheet = np.vstack(rows)
        out_jpg.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_jpg), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])

    passed = (len(brand_hits) == 0 and len(icon_hits) == 0)
    print(
        f"[vidclean:ocr_audit] {clean_path.name} | sampled={sampled} (step={step}) | "
        f"brand_hits={len(brand_hits)} icon_hits={len(icon_hits)} | PASS={passed} | sheet={out_jpg}"
    )
    return {
        "sampled": sampled,
        "hit_count": len(brand_hits),
        "icon_hits": len(icon_hits),
        "hits": brand_hits[:50],
        "icon_details": icon_hits[:50],
        "out_jpg": str(out_jpg),
        "passed": passed,
    }
