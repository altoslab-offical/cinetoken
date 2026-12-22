"""Objective residual verification and diagnostic contact-sheet generator."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vidclean.brand_ocr import detect_strict_mango_emblems, is_brand, ocr_frame
from vidclean.engines.tracked_dual import BannerSpec, LogoSprite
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
                hits = ocr_frame(fr, max_side=1280)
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

                icons = detect_strict_mango_emblems(fr)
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


def corner_banner_audit(
    clean_path: Path,
    banners: dict[str, BannerSpec],
    *,
    raw_path: Path | None = None,
    start_time: float = 0.0,
    min_yellow_px: int = 220,
) -> dict:
    """Fast every-frame scan of top L/R banner ROIs checking residual saturated yellow+green pixels."""
    if not banners:
        return {"checked_frames": 0, "corner_hits": 0, "hit_frames": [], "passed": True}
    cap_c = cv2.VideoCapture(str(clean_path))
    if not cap_c.isOpened():
        raise RuntimeError(f"Cannot open {clean_path}")
    cap_r = cv2.VideoCapture(str(raw_path)) if raw_path is not None else None
    fps = cap_c.get(cv2.CAP_PROP_FPS) or 30.0
    if cap_r is not None and start_time > 0:
        cap_r.set(cv2.CAP_PROP_POS_FRAMES, int(round(start_time * fps)))

    hit_frames: list[int] = []
    checked = 0
    while True:
        ok_c, fc = cap_c.read()
        if not ok_c or fc is None:
            break
        fr = None
        if cap_r is not None:
            ok_r, fr_t = cap_r.read()
            if ok_r:
                fr = fr_t
        for ban in banners.values():
            sub = fc[ban.y : ban.y + ban.h, ban.x : ban.x + ban.w]
            if sub.size == 0:
                continue
            m = ban.bin_mask > 0.5
            if not np.any(m):
                continue
            hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
            ym = (hsv[:, :, 0] >= 16) & (hsv[:, :, 0] <= 30) & (hsv[:, :, 1] >= 165) & (hsv[:, :, 2] >= 165) & m
            gm = (hsv[:, :, 0] >= 36) & (hsv[:, :, 0] <= 84) & (hsv[:, :, 1] >= 130) & (hsv[:, :, 2] >= 100) & m
            y_cnt, g_cnt = int(ym.sum()), int(gm.sum())
            if y_cnt >= min_yellow_px and g_cnt >= 20:
                # Only count as residual banner when raw actually contained a strong banner (avoids sunlit leaves)
                if fr is not None:
                    sub_r = fr[ban.y : ban.y + ban.h, ban.x : ban.x + ban.w]
                    if sub_r.shape == sub.shape:
                        hsv_r = cv2.cvtColor(sub_r, cv2.COLOR_BGR2HSV)
                        yr = (hsv_r[:, :, 0] >= 16) & (hsv_r[:, :, 0] <= 30) & (hsv_r[:, :, 1] >= 165) & (hsv_r[:, :, 2] >= 165) & m
                        yr_cnt = int(yr.sum())
                        if yr_cnt < 500 or y_cnt < int(0.35 * yr_cnt):
                            continue
                hit_frames.append(checked)
                break
        checked += 1
    cap_c.release()
    if cap_r is not None:
        cap_r.release()
    return {
        "checked_frames": checked,
        "corner_hits": len(hit_frames),
        "hit_frames": hit_frames[:40],
        "passed": len(hit_frames) == 0,
    }


def compute_flicker_metrics(
    clean_crops: list[np.ndarray],
    masks_u8: list[np.ndarray],
) -> tuple[float, float]:
    """Compute (mean_flicker_ratio, max_jump_ratio) inside mask vs adjacent border."""
    in_ds: list[float] = []
    out_ds: list[float] = []
    jump_ratios: list[float] = []
    for i in range(1, len(clean_crops)):
        g0 = cv2.cvtColor(clean_crops[i - 1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        g1 = cv2.cvtColor(clean_crops[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
        d = np.abs(g1 - g0)
        m_in = (masks_u8[i] > 127) | (masks_u8[i - 1] > 127)
        m_out = ~m_in
        if int(m_in.sum()) < 32 or int(m_out.sum()) < 32:
            continue
        mi = float(np.mean(d[m_in]))
        mo = float(np.mean(d[m_out]))
        in_ds.append(mi)
        out_ds.append(mo)
        # Only compute single-frame jump ratio when background border isn't completely static noise
        if mo >= 0.8:
            jump_ratios.append(mi / mo)
        elif mi >= 6.0:
            jump_ratios.append(mi / max(mo, 0.8))
    if not in_ds:
        return 0.0, 0.0
    mean_out = float(np.mean(out_ds))
    ratio = (float(np.mean(in_ds)) / mean_out) if mean_out >= 1e-3 else 0.0
    max_jump = float(max(jump_ratios)) if jump_ratios else ratio
    return round(ratio, 3), round(max_jump, 3)


def flicker_and_dropout_audit(
    raw_path: Path,
    clean_path: Path,
    traj: dict[str, np.ndarray] | None,
    sprites: dict[str, LogoSprite],
    banners: dict[str, BannerSpec],
    *,
    start_time: float = 0.0,
    strip_jpg: Path | None = None,
    max_flicker_ratio: float = 1.15,
    max_jump_ratio: float = 2.2,
) -> dict:
    """Measure consecutive-frame logo/banner flicker, 15Hz stale-paste jumps, and logo dropouts."""
    raw_info = probe_video(raw_path)
    fps = raw_info.fps or 30.0
    start_off = int(round(start_time * fps))
    cap_c = cv2.VideoCapture(str(clean_path))
    cap_r = cv2.VideoCapture(str(raw_path))
    clean_tot = int(cap_c.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if clean_tot < 2:
        cap_c.release()
        cap_r.release()
        return {"passed": True, "logo_flicker_ratio": None, "logo_max_jump_ratio": None, "banner_flicker_ratio": None, "logo_dropouts": 0}

    # Build burst start frames (include opening f=140..170 when present + 6 evenly spaced 24f bursts)
    burst_len = min(24, clean_tot)
    starts = sorted(set(
        ([min(max(0, clean_tot - burst_len), 140)] if clean_tot >= 165 else [0])
        + [int(x) for x in np.linspace(0, max(0, clean_tot - burst_len), min(6, max(1, clean_tot // max(1, burst_len))))]
    ))

    logo_in_ds: list[float] = []
    logo_out_ds: list[float] = []
    logo_jumps: list[float] = []
    ban_in_ds: list[float] = []
    ban_out_ds: list[float] = []
    dropout_frames: list[int] = []
    strip_saved = False

    for bs in starts:
        cap_c.set(cv2.CAP_PROP_POS_FRAMES, bs)
        cap_r.set(cv2.CAP_PROP_POS_FRAMES, start_off + bs)
        c_frames: list[np.ndarray] = []
        r_frames: list[np.ndarray] = []
        for _ in range(burst_len):
            ok_c, fc = cap_c.read()
            ok_r, fr = cap_r.read()
            if not ok_c or not ok_r or fc is None or fr is None:
                break
            c_frames.append(fc)
            r_frames.append(fr)
        if len(c_frames) < 2:
            continue

        # Banner flicker
        for ban in banners.values():
            m_b = (ban.bin_mask > 0.5).astype(np.uint8) * 255
            c_crops = [fr[ban.y : ban.y + ban.h, ban.x : ban.x + ban.w] for fr in c_frames]
            if c_crops[0].shape[:2] != m_b.shape:
                continue
            for i in range(1, len(c_crops)):
                d = np.abs(
                    cv2.cvtColor(c_crops[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
                    - cv2.cvtColor(c_crops[i - 1], cv2.COLOR_BGR2GRAY).astype(np.float32)
                )
                mi = m_b > 127
                mo = ~mi
                if np.any(mi) and np.any(mo):
                    ban_in_ds.append(float(np.mean(d[mi])))
                    ban_out_ds.append(float(np.mean(d[mo])))

        # Floating logo flicker + dropout
        if traj is not None and sprites:
            t_len = len(traj["valid"])
            present_arr = traj.get("present", traj["valid"])
            prev_gray_c = None
            prev_gray_r = None
            prev_box = None
            for i, (fc, fr) in enumerate(zip(c_frames, r_frames)):
                abs_i = start_off + bs + i
                if abs_i >= t_len or not present_arr[abs_i]:
                    prev_gray_c = None
                    prev_gray_r = None
                    continue
                sp_key = "L" if traj["sprite_side"][abs_i] == 0 else "R"
                sp = sprites.get(sp_key) or next(iter(sprites.values()))
                sh, sw = sp.alpha.shape[:2]
                lx = max(0, min(fc.shape[1] - sw, int(round(float(traj["x"][abs_i])))))
                ly = max(0, min(fc.shape[0] - sh, int(round(float(traj["y"][abs_i])))))
                r_sc = _window_grad_score(fr, sp, lx, ly)
                if r_sc >= 0.25:
                    diff_rc = float(np.mean(cv2.absdiff(fr[ly : ly + sh, lx : lx + sw], fc[ly : ly + sh, lx : lx + sw])))
                    if diff_rc < 2.5:
                        dropout_frames.append(abs_i)

                pad = 36
                x1, y1 = max(0, lx - pad), max(0, ly - pad)
                x2, y2 = min(fc.shape[1], lx + sw + pad), min(fc.shape[0], ly + sh + pad)
                cur_box = (x1, y1, x2, y2)
                g_c = cv2.cvtColor(fc[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
                g_r = cv2.cvtColor(fr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
                if prev_gray_c is not None and prev_gray_r is not None and prev_box == cur_box and g_c.shape == prev_gray_c.shape:
                    d = np.abs(g_c - prev_gray_c)
                    dr = np.abs(g_r - prev_gray_r)
                    # Ignore frames where RAW itself had a huge graphic/bumper explosion inside ROI while border is static
                    m_in = np.zeros(g_c.shape, dtype=bool)
                    m_in[ly - y1 : ly - y1 + sh, lx - x1 : lx - x1 + sw] = sp.alpha > 0.04
                    m_out = ~m_in
                    if int(m_in.sum()) >= 32 and int(m_out.sum()) >= 32:
                        mi = float(np.mean(d[m_in]))
                        mo = float(np.mean(d[m_out]))
                        r_mi = float(np.mean(dr[m_in]))
                        r_mo = float(np.mean(dr[m_out]))
                        raw_bumper_spike = (r_mi > 25.0 and r_mo < 4.0)
                        if mo < 18.0 and not raw_bumper_spike:
                            logo_in_ds.append(mi)
                            logo_out_ds.append(mo)
                            if mo >= 0.8 or mi >= 6.0:
                                denom = max(mo, r_mi, 0.8)
                                logo_jumps.append(mi / denom)
                prev_gray_c = g_c
                prev_gray_r = g_r
                prev_box = cur_box

            # Save one 6-frame consecutive strip around the opening burst (f=150..155 when available)
            if strip_jpg is not None and not strip_saved and len(c_frames) >= 16 and (bs == 140 or bs == starts[-1]):
                off_s = 10 if (bs == 140 and len(c_frames) >= 16) else 0
                raw_tiles, cln_tiles = [], []
                for k in range(off_s, min(len(c_frames), off_s + 6)):
                    abs_k = start_off + bs + k
                    if abs_k >= t_len:
                        continue
                    sp_key = "L" if traj["sprite_side"][abs_k] == 0 else "R"
                    sp = sprites.get(sp_key) or next(iter(sprites.values()))
                    sh, sw = sp.alpha.shape[:2]
                    lx = max(0, min(c_frames[k].shape[1] - sw, int(round(float(traj["x"][abs_k])))))
                    ly = max(0, min(c_frames[k].shape[0] - sh, int(round(float(traj["y"][abs_k])))))
                    px1, py1 = max(0, lx - 40), max(0, ly - 40)
                    px2, py2 = min(c_frames[k].shape[1], lx + sw + 40), min(c_frames[k].shape[0], ly + sh + 40)
                    rt = cv2.resize(r_frames[k][py1:py2, px1:px2], (280, 140), interpolation=cv2.INTER_AREA)
                    ct = cv2.resize(c_frames[k][py1:py2, px1:px2], (280, 140), interpolation=cv2.INTER_AREA)
                    cv2.putText(rt, f"RAW f={abs_k}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                    cv2.putText(ct, f"CLN f={abs_k}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                    raw_tiles.append(rt)
                    cln_tiles.append(ct)
                if len(raw_tiles) == 6:
                    strip_jpg.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(strip_jpg), np.vstack([np.hstack(raw_tiles), np.hstack(cln_tiles)]), [cv2.IMWRITE_JPEG_QUALITY, 90])
                    strip_saved = True

    cap_c.release()
    cap_r.release()

    logo_ratio = round(float(np.mean(logo_in_ds)) / float(np.mean(logo_out_ds)), 3) if (logo_in_ds and np.mean(logo_out_ds) >= 1e-3) else None
    logo_max_jump = round(float(max(logo_jumps)), 3) if logo_jumps else logo_ratio
    ban_ratio = round(float(np.mean(ban_in_ds)) / float(np.mean(ban_out_ds)), 3) if (ban_in_ds and np.mean(ban_out_ds) >= 1e-3) else None
    passed = (
        len(dropout_frames) == 0
        and (logo_ratio is None or logo_ratio <= max_flicker_ratio)
        and (logo_max_jump is None or logo_max_jump <= max_jump_ratio)
        and (ban_ratio is None or ban_ratio <= max_flicker_ratio)
    )
    return {
        "logo_flicker_ratio": logo_ratio,
        "logo_max_jump_ratio": logo_max_jump,
        "banner_flicker_ratio": ban_ratio,
        "logo_dropouts": len(dropout_frames),
        "dropout_frames": dropout_frames[:20],
        "strip_jpg": str(strip_jpg) if (strip_jpg is not None and strip_saved) else None,
        "passed": passed,
    }


def _local_gray_std(gray_f32: np.ndarray, ksize: int = 5) -> np.ndarray:
    mean = cv2.boxFilter(gray_f32, -1, (ksize, ksize))
    sq = cv2.boxFilter(gray_f32 * gray_f32, -1, (ksize, ksize))
    return np.sqrt(np.maximum(sq - mean * mean, 0.0))


def _measure_roi_blob_blur(
    raw_fr: np.ndarray,
    cln_fr: np.ndarray,
    box: tuple[int, int, int, int],
) -> dict | None:
    """Measure sharpness collapse, flat-gray blob fraction, and seam jump inside one ROI box."""
    h, w = cln_fr.shape[:2]
    x, y, bw, bh = box
    pad = 16
    ox1, oy1 = max(0, x - pad), max(0, y - pad)
    ox2, oy2 = min(w, x + bw + pad), min(h, y + bh + pad)
    ix1, iy1 = max(0, x), max(0, y)
    ix2, iy2 = min(w, x + bw), min(h, y + bh)
    if ix2 - ix1 < 16 or iy2 - iy1 < 12 or ox2 - ox1 < 24 or oy2 - oy1 < 20:
        return None
    gc = cv2.cvtColor(cln_fr[oy1:oy2, ox1:ox2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gr = cv2.cvtColor(raw_fr[oy1:oy2, ox1:ox2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    in_m = np.zeros(gc.shape, dtype=bool)
    in_m[iy1 - oy1 : iy2 - oy1, ix1 - ox1 : ix2 - ox1] = True
    ring_m = ~in_m
    if int(in_m.sum()) < 100 or int(ring_m.sum()) < 120:
        return None
    ring_lap = float(np.var(cv2.Laplacian(gc, cv2.CV_32F)[ring_m]))
    ring_std = float(np.std(gc[ring_m]))
    if ring_lap < 30.0 and ring_std < 10.0:
        return None
    in_lap = float(np.var(cv2.Laplacian(gc, cv2.CV_32F)[in_m]))
    sharp_ratio = in_lap / max(ring_lap, 1.0)
    lstd = _local_gray_std(gc, 5)
    ring_lstd_med = float(np.median(lstd[ring_m]))
    if ring_lstd_med >= 6.0:
        flat_blob_frac = float(np.mean(lstd[in_m] < 1.8))
    elif ring_lstd_med >= 3.0:
        flat_blob_frac = float(np.mean(lstd[in_m] < 1.0))
    else:
        flat_blob_frac = 0.0

    # Inner 4px vs outer 4px seam step compared against RAW step
    in_u8 = in_m.astype(np.uint8)
    er4 = cv2.erode(in_u8, np.ones((9, 9), np.uint8)) > 0
    di4 = cv2.dilate(in_u8, np.ones((9, 9), np.uint8)) > 0
    edge_in = in_m & (~er4)
    edge_out = di4 & (~in_m)
    seam_jump = 0.0
    if np.any(edge_in) and np.any(edge_out):
        c_step = abs(float(np.mean(gc[edge_in])) - float(np.mean(gc[edge_out])))
        r_step = abs(float(np.mean(gr[edge_in])) - float(np.mean(gr[edge_out])))
        seam_jump = max(0.0, c_step - r_step)

    flagged = (
        (ring_lap >= 45.0 and sharp_ratio < 0.25)
        or (flat_blob_frac > 0.35)
        or (seam_jump > 18.0)
    )
    return {
        "ring_lap": round(ring_lap, 2),
        "sharp_ratio": round(sharp_ratio, 3),
        "flat_blob_frac": round(flat_blob_frac, 3),
        "seam_jump": round(seam_jump, 2),
        "flagged": bool(flagged),
    }


def roi_blob_blur_audit(
    raw_path: Path,
    clean_path: Path,
    roi_boxes_by_frame: dict[int, tuple[int, int, int, int]],
    *,
    max_samples: int = 48,
    start_time: float = 0.0,
) -> dict:
    """Layer-1 zero-token hard gate catching flat gray blobs or blurry smudges inside watermark ROIs."""
    if not roi_boxes_by_frame:
        return {"passed": True, "sampled": 0, "flagged_frames": [], "worst_sharp_ratio": 1.0, "max_flat_blob_frac": 0.0, "max_seam_jump": 0.0, "reason": "no_roi"}
    raw_info = probe_video(raw_path)
    fps = raw_info.fps or 30.0
    start_off = int(round(start_time * fps))
    cap_c = cv2.VideoCapture(str(clean_path))
    cap_r = cv2.VideoCapture(str(raw_path))
    clean_tot = int(cap_c.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    valid_keys = sorted(k for k in roi_boxes_by_frame if 0 <= k < clean_tot)
    if not valid_keys:
        cap_c.release()
        cap_r.release()
        return {"passed": True, "sampled": 0, "flagged_frames": [], "worst_sharp_ratio": 1.0, "max_flat_blob_frac": 0.0, "max_seam_jump": 0.0, "reason": "empty_keys"}
    picks = [valid_keys[int(i)] for i in np.linspace(0, len(valid_keys) - 1, min(max_samples, len(valid_keys)), dtype=int)]
    sampled = 0
    flagged_frames: list[dict] = []
    worst_sharp = 99.0
    max_flat = 0.0
    max_seam = 0.0
    for fi in picks:
        cap_c.set(cv2.CAP_PROP_POS_FRAMES, fi)
        cap_r.set(cv2.CAP_PROP_POS_FRAMES, start_off + fi)
        ok_c, fc = cap_c.read()
        ok_r, fr = cap_r.read()
        if not ok_c or not ok_r or fc is None or fr is None:
            continue
        m = _measure_roi_blob_blur(fr, fc, roi_boxes_by_frame[fi])
        if m is None:
            continue
        sampled += 1
        worst_sharp = min(worst_sharp, m["sharp_ratio"])
        max_flat = max(max_flat, m["flat_blob_frac"])
        max_seam = max(max_seam, m["seam_jump"])
        if m["flagged"]:
            flagged_frames.append({"frame": fi, "time_s": round(fi / fps, 2), **m})
    cap_c.release()
    cap_r.release()
    flat_hits = sum(1 for x in flagged_frames if x["flat_blob_frac"] > 0.35)
    blur_hits = sum(1 for x in flagged_frames if x["ring_lap"] >= 45.0 and x["sharp_ratio"] < 0.25)
    seam_hits = sum(1 for x in flagged_frames if x["seam_jump"] > 18.0)
    failed = (max_flat > 0.50) or (flat_hits >= 2) or (blur_hits >= 3) or (seam_hits >= 3)
    reason = "BLOB_OR_SMUDGE_DETECTED" if failed else "ok"
    return {
        "passed": not failed,
        "sampled": sampled,
        "flagged_count": len(flagged_frames),
        "flagged_frames": flagged_frames[:20],
        "worst_sharp_ratio": round(worst_sharp if sampled else 1.0, 3),
        "max_flat_blob_frac": round(max_flat, 3),
        "max_seam_jump": round(max_seam, 2),
        "reason": reason,
    }


def _select_qa_windows(
    clean_tot: int,
    fps: float,
    roi_boxes: dict[int, tuple[int, int, int, int]],
    flagged_frames: list[dict] | None,
    clip_len: int,
    max_clips: int,
) -> list[int]:
    starts: list[int] = [0]
    if flagged_frames:
        ranked = sorted(flagged_frames, key=lambda d: (d.get("flat_blob_frac", 0.0), -d.get("sharp_ratio", 1.0)), reverse=True)
        for item in ranked:
            s = max(0, min(clean_tot - clip_len, int(item["frame"]) - clip_len // 2))
            if all(abs(s - prev) >= clip_len for prev in starts):
                starts.append(s)
            if len(starts) >= max_clips:
                break
    for frac in (0.20, 0.45, 0.70, 0.90):
        if len(starts) >= max_clips:
            break
        s = max(0, min(clean_tot - clip_len, int(clean_tot * frac)))
        if roi_boxes and all(k not in roi_boxes for k in range(s, min(clean_tot, s + clip_len))):
            continue
        if all(abs(s - prev) >= clip_len for prev in starts):
            starts.append(s)
    return sorted(starts)[:max_clips]


def build_roi_qa_video(
    raw_path: Path,
    clean_path: Path,
    out_mp4: Path,
    roi_boxes_by_frame: dict[int, tuple[int, int, int, int]],
    *,
    flagged_frames: list[dict] | None = None,
    clip_sec: float = 2.0,
    max_clips: int = 5,
    crop_w: int = 560,
    crop_h: int = 240,
    start_time: float = 0.0,
    strip_png: Path | None = None,
) -> dict:
    """Layer-2 generator: build a ~10s 1:1 native-res side-by-side (RAW | CLEAN) ROI QA video."""
    import subprocess

    raw_info = probe_video(raw_path)
    fps = raw_info.fps or 24.0
    w, h = raw_info.width, raw_info.height
    cw = min(w, (int(crop_w) // 2) * 2)
    ch = min(h, (int(crop_h) // 2) * 2)
    cap_c = cv2.VideoCapture(str(clean_path))
    cap_r = cv2.VideoCapture(str(raw_path))
    clean_tot = int(cap_c.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    clip_len = max(12, int(round(clip_sec * fps)))
    starts = _select_qa_windows(clean_tot, fps, roi_boxes_by_frame, flagged_frames, clip_len, max_clips)
    start_off = int(round(start_time * fps))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{cw * 2}x{ch}", "-r", f"{fps:.3f}", "-i", "pipe:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert enc.stdin is not None
    sample_tiles: list[np.ndarray] = []
    written = 0
    default_box = next(iter(roi_boxes_by_frame.values()), (w // 4, h // 4, cw // 2, ch // 2))
    try:
        for bs in starts:
            cap_c.set(cv2.CAP_PROP_POS_FRAMES, bs)
            cap_r.set(cv2.CAP_PROP_POS_FRAMES, start_off + bs)
            for k in range(clip_len):
                ok_c, fc = cap_c.read()
                ok_r, fr = cap_r.read()
                if not ok_c or not ok_r or fc is None or fr is None:
                    break
                fi = bs + k
                bx, by, bw, bh = roi_boxes_by_frame.get(fi, default_box)
                cx, cy = bx + bw // 2, by + bh // 2
                x1 = max(0, min(w - cw, cx - cw // 2))
                y1 = max(0, min(h - ch, cy - ch // 2))
                rt = fr[y1 : y1 + ch, x1 : x1 + cw].copy()
                ct = fc[y1 : y1 + ch, x1 : x1 + cw].copy()
                cv2.putText(rt, f"RAW f={fi} t={fi/fps:.2f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)
                cv2.putText(ct, f"CLEAN 1:1", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 100), 2)
                pair = np.hstack([rt, ct])
                enc.stdin.write(pair.tobytes())
                if k == clip_len // 2 and len(sample_tiles) < 6:
                    sample_tiles.append(pair)
                written += 1
    finally:
        enc.stdin.close()
        enc.wait()
        cap_c.release()
        cap_r.release()
    if strip_png is not None and sample_tiles:
        strip_png.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(strip_png), np.vstack(sample_tiles))
    return {"out_mp4": str(out_mp4), "strip_png": str(strip_png) if strip_png else None, "frames": written, "windows": starts}
