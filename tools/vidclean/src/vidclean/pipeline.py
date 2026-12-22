"""Single-shot Video 12 v3 'invisible-grade' watermark removal & verification pipeline."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from vidclean.bumper import remove_center_bumpers
from vidclean.detect import detect_watermarks
from vidclean.encode import verify_fidelity
from vidclean.engines.ffmpeg_fast import run_ffmpeg_delogo
from vidclean.engines.passthrough import run_passthrough
from vidclean.engines.roi_inpaint import run_roi_inpaint
from vidclean.engines.tracked_dual import (
    BannerSpec,
    calibrate_and_track,
    calibrate_banners,
    run_tracked_dual,
)
from vidclean.probe import VideoInfo, probe_video
from vidclean.profile import ROIBox
from vidclean.prop_clean import remove_inscene_props
from vidclean.touchup import touch_up
from vidclean.verify import corner_banner_audit, flicker_and_dropout_audit, ocr_audit, residual_report


def choose_dual_logo_mode(max_alpha: float, quality: str = "invisible") -> str:
    """Video-12 v3.6 parity: always route invisible quality to temporal ProPainter (fast mode: unblend)."""
    _ = max_alpha
    if quality != "invisible":
        return "inpaint"
    return "propainter"


def _ffprobe_parity(raw_info: VideoInfo, clean_info: VideoInfo, duration_limit: float | None) -> dict:
    expected_dur = min(raw_info.duration, duration_limit) if duration_limit is not None else raw_info.duration
    dur_diff = abs(clean_info.duration - expected_dur)
    dim_ok = (clean_info.width == raw_info.width and clean_info.height == raw_info.height)
    audio_ok = (not raw_info.has_audio) or clean_info.has_audio
    dur_ok = dur_diff <= 1.0
    return {
        "width": clean_info.width,
        "height": clean_info.height,
        "fps": round(clean_info.fps, 3),
        "duration": round(clean_info.duration, 2),
        "has_audio": clean_info.has_audio,
        "dur_diff_s": round(dur_diff, 3),
        "ok": bool(dim_ok and audio_ok and dur_ok),
    }


def _banner_flicker_ratio(
    raw_path: Path,
    clean_path: Path,
    banners: dict[str, BannerSpec],
    start_time: float = 0.0,
    max_samples: int = 180,
) -> float | None:
    if not banners:
        return None
    raw_info = probe_video(raw_path)
    cap_c = cv2.VideoCapture(str(clean_path))
    if not cap_c.isOpened():
        return None
    total = int(cap_c.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    step = max(1, total // max_samples)
    in_ds: list[float] = []
    adj_ds: list[float] = []
    prev_f: np.ndarray | None = None
    idx = 0
    while True:
        ok = cap_c.grab()
        if not ok:
            break
        if idx % step == 0:
            ok_f, fr = cap_c.retrieve()
            if ok_f and fr is not None:
                gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
                if prev_f is not None:
                    diff = np.abs(gray - prev_f)
                    for ban in banners.values():
                        roi_d = diff[ban.y : ban.y + ban.h, ban.x : ban.x + ban.w]
                        if roi_d.shape != ban.bin_mask.shape:
                            continue
                        m_in = ban.bin_mask > 0.5
                        m_out = ~m_in
                        if np.any(m_in) and np.any(m_out):
                            in_ds.append(float(np.mean(roi_d[m_in])))
                            adj_ds.append(float(np.mean(roi_d[m_out])))
                prev_f = gray
        idx += 1
    cap_c.release()
    _ = raw_info, start_time
    if not in_ds:
        return None
    adj_mean = float(np.mean(adj_ds))
    if adj_mean < 1e-3:
        return 0.0
    return round(float(np.mean(in_ds)) / adj_mean, 3)


def _build_verify_sheet(
    raw_path: Path,
    clean_path: Path,
    out_jpg: Path,
    start_time: float = 0.0,
    banners: dict[str, BannerSpec] | None = None,
    rois: list[ROIBox] | None = None,
    n_samples: int = 4,
) -> Path:
    """Create one compact <1MB BEFORE | AFTER | DIFFx4 montage JPEG for human/agent inspection."""
    raw_info = probe_video(raw_path)
    fps = raw_info.fps or 30.0
    start_off = int(round(start_time * fps))
    cap_r = cv2.VideoCapture(str(raw_path))
    cap_c = cv2.VideoCapture(str(clean_path))
    clean_tot = int(cap_c.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    picks = np.linspace(0, max(0, clean_tot - 1), min(n_samples, clean_tot), dtype=int)

    rows: list[np.ndarray] = []
    for fidx in picks:
        cap_c.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
        cap_r.set(cv2.CAP_PROP_POS_FRAMES, int(start_off + fidx))
        ok_c, fc = cap_c.read()
        ok_r, fr = cap_r.read()
        if not ok_c or not ok_r or fc is None or fr is None:
            continue
        if fr.shape != fc.shape:
            fr = cv2.resize(fr, (fc.shape[1], fc.shape[0]), interpolation=cv2.INTER_AREA)
        diff = np.clip(cv2.absdiff(fr, fc).astype(np.float32) * 4.0, 0, 255).astype(np.uint8)
        tw = 320
        th = max(180, int(round(fc.shape[0] * tw / fc.shape[1])))
        tr = cv2.resize(fr, (tw, th), interpolation=cv2.INTER_AREA)
        tc = cv2.resize(fc, (tw, th), interpolation=cv2.INTER_AREA)
        td = cv2.resize(diff, (tw, th), interpolation=cv2.INTER_AREA)
        t_s = start_time + int(fidx) / fps
        cv2.putText(tr, f"RAW t={t_s:.1f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(tc, f"CLN t={t_s:.1f}s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        cv2.putText(td, "DIFF x4", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 0), 2)
        rows.append(np.hstack([tr, tc, td]))

    if banners:
        mid = int(clean_tot // 2)
        cap_c.set(cv2.CAP_PROP_POS_FRAMES, mid)
        cap_r.set(cv2.CAP_PROP_POS_FRAMES, start_off + mid)
        ok_c, fc = cap_c.read()
        ok_r, fr = cap_r.read()
        if ok_c and ok_r and fc is not None and fr is not None:
            for side, ban in banners.items():
                cr = fr[ban.y : ban.y + ban.h, ban.x : ban.x + ban.w]
                cc = fc[ban.y : ban.y + ban.h, ban.x : ban.x + ban.w]
                cd = np.clip(cv2.absdiff(cr, cc).astype(np.float32) * 4.0, 0, 255).astype(np.uint8)
                bh = max(120, int(round(cr.shape[0] * 320 / max(1, cr.shape[1]))))
                rr = cv2.resize(cr, (320, bh), interpolation=cv2.INTER_AREA)
                rc = cv2.resize(cc, (320, bh), interpolation=cv2.INTER_AREA)
                rd = cv2.resize(cd, (320, bh), interpolation=cv2.INTER_AREA)
                cv2.putText(rr, f"BAN-{side} RAW", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                cv2.putText(rc, f"BAN-{side} CLN", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.putText(rd, f"BAN-{side} x4", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 2)
                rows.append(np.hstack([rr, rc, rd]))
    elif rois:
        _ = rois

    cap_r.release()
    cap_c.release()
    if not rows:
        return out_jpg
    sheet = np.vstack(rows)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), sheet, [cv2.IMWRITE_JPEG_QUALITY, 86])
    return out_jpg


_PILL_RE_PAT = r"永久域名|中转域名|huangguoac|hgac\d*|黄果漫剧"


def _has_pill_watermark(src: Path, info: VideoInfo) -> bool:
    """Fast 6-frame OCR probe detecting floating glass-pill variants before running tracked_dual."""
    import re
    from vidclean.brand_ocr import ocr_frame

    pat = re.compile(_PILL_RE_PAT, re.IGNORECASE)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return False
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max(1, int(info.duration * (info.fps or 24.0)))
    hits = 0
    try:
        for frac in (0.15, 0.30, 0.45, 0.60, 0.75, 0.88):
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(total - 1, int(total * frac))))
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            if any(pat.search(txt) for txt, _, _ in ocr_frame(fr, max_side=1280)):
                hits += 1
                if hits >= 2:
                    return True
    finally:
        cap.release()
    return False


def _run_dual_branch(
    src: Path,
    dst: Path,
    info: VideoInfo,
    work_dir: Path,
    banners: dict[str, BannerSpec],
    quality: str,
    hw: bool,
    start_time: float,
    duration_limit: float | None,
    *,
    use_vlm: bool = False,
    brand_desc: str | None = None,
    skip_heuristic_props: bool = False,
    clean_props: bool = False,
) -> tuple[str, dict, dict | None]:
    if _has_pill_watermark(src, info):
        from vidclean.engines.pill_dual import run_pill_dual

        print("[vidclean:dual] Detected floating glass-pill variant -> routing directly to pill_dual ...")
        pill_res = run_pill_dual(
            src,
            dst,
            info,
            work_dir,
            hw=hw,
            start_time=start_time,
            duration_limit=duration_limit,
        )
        return str(pill_res.get("logo_mode", "pill_unblend")), {}, pill_res.get("pill_traj")
    try:
        sprites, traj = calibrate_and_track(src, info, banners, work_dir=work_dir)
    except RuntimeError as exc:
        if "Both sides failed sprite OCR brand check" not in str(exc):
            raise
        from vidclean.engines.pill_dual import run_pill_dual

        print("[vidclean:dual] Falling back to two-stage alpha-unblend pill engine (pill_dual) ...")
        pill_res = run_pill_dual(
            src,
            dst,
            info,
            work_dir,
            hw=hw,
            start_time=start_time,
            duration_limit=duration_limit,
        )
        return str(pill_res.get("logo_mode", "pill_unblend")), {}, pill_res.get("pill_traj")
    max_alpha = max((float(sp.alpha.max()) for sp in sprites.values()), default=0.0)
    logo_mode = choose_dual_logo_mode(max_alpha, quality=quality)
    traj_cache = work_dir / f"{src.stem}_traj.npz"
    run_tracked_dual(
        src,
        dst,
        info,
        hw=hw,
        start_time=start_time,
        duration_limit=duration_limit,
        stride=(3 if logo_mode in ("inpaint", "lama_tight") else 2),
        logo_mode=logo_mode,
        banner_scale=0.60,
        banner_full_res=False,
        logo_lama="off",
        traj_cache_path=traj_cache,
        brand_sweep=True,
        sweep_inpaint=False,
    )
    if quality == "invisible":
        remove_center_bumpers(src, dst, info, work_dir, start_time=start_time, duration_limit=duration_limit)
        if clean_props:
            if use_vlm:
                from vidclean.prop_clean import remove_inscene_props_vlm
                from vidclean.vlm_detect import HUANGGUO_BRAND_DESC

                remove_inscene_props_vlm(
                    dst,
                    info,
                    work_dir,
                    brand_desc=brand_desc or HUANGGUO_BRAND_DESC,
                    hw=hw or True,
                )
            elif not skip_heuristic_props:
                remove_inscene_props(dst, info, work_dir)
    return logo_mode, sprites, traj


def _verify_dual_output(
    src: Path,
    dst: Path,
    work_dir: Path,
    banners: dict[str, BannerSpec],
    sprites: dict,
    traj: dict | None,
    start_time: float,
    duration_limit: float | None,
    raw_info: VideoInfo,
    *,
    allow_touchup: bool = True,
) -> dict:
    eff_dur = min(raw_info.duration, duration_limit) if duration_limit is not None else raw_info.duration
    ocr_step = 2 if eff_dur <= 15.0 else (5 if eff_dur <= 120.0 else 15)
    res_step = 3 if eff_dur <= 15.0 else 10
    ocr_jpg = work_dir / f"{dst.stem}_ocr_audit.jpg"
    res_jpg = work_dir / f"{dst.stem}_residual.jpg"
    strip_jpg = work_dir / f"{dst.stem}_flicker_strip.jpg"

    audit = ocr_audit(dst, ocr_jpg, step=ocr_step, start_time=start_time)
    touched = False
    if allow_touchup and int(audit.get("hit_count", 0)) > 0:
        tmp_tu = work_dir / f"{dst.stem}_pre_tu.mp4"
        dst.replace(tmp_tu)
        touch_up(tmp_tu, src, audit, dst)
        touched = True
        audit = ocr_audit(dst, ocr_jpg, step=ocr_step, start_time=start_time)

    res_rep: dict | None = None
    is_pill_traj = isinstance(traj, dict) and "pill_w" in traj
    if traj is not None and sprites and not is_pill_traj:
        try:
            res_rep = residual_report(src, dst, traj, sprites, res_jpg, step=res_step, start_time=start_time)
        except RuntimeError:
            res_rep = None

    from vidclean.verify import roi_blob_blur_audit

    roi_boxes: dict[int, tuple[int, int, int, int]] = {}
    if is_pill_traj and traj is not None:
        pw_arr, ph_arr = traj["pill_w"], traj["pill_h"]
        for i in range(len(traj["x"])):
            roi_boxes[i] = (int(traj["x"][i]), int(traj["y"][i]), int(pw_arr[i]), int(ph_arr[i]))
    elif traj is not None and sprites:
        present_arr = traj.get("present", traj["valid"])
        for i in range(len(present_arr)):
            if not present_arr[i]:
                continue
            sp_key = "L" if traj["sprite_side"][i] == 0 else "R"
            sp = sprites.get(sp_key) or next(iter(sprites.values()))
            sh, sw = sp.alpha.shape[:2]
            roi_boxes[i] = (int(round(float(traj["x"][i]))), int(round(float(traj["y"][i]))), sw, sh)

    blob_rep = roi_blob_blur_audit(src, dst, roi_boxes, start_time=start_time) if roi_boxes else {"passed": True, "flagged_frames": [], "worst_sharp_ratio": 1.0, "max_flat_blob_frac": 0.0, "reason": "no_roi"}
    corner = corner_banner_audit(dst, banners, raw_path=src, start_time=start_time)
    fd = (
        flicker_and_dropout_audit(src, dst, None if is_pill_traj else traj, sprites, banners, start_time=start_time, strip_jpg=strip_jpg)
    )
    hit_times = [round(float(h.get("time_s", 0.0)), 2) for h in audit.get("hits", [])[:20]]
    return {
        "brand_hits": int(audit.get("hit_count", 0)),
        "icon_hits": int(audit.get("icon_hits", 0)),
        "corner_hits": int(corner.get("corner_hits", 0)),
        "ocr_sampled": int(audit.get("sampled", 0)),
        "touched_up": touched,
        "inscene_prop_warning": bool(int(audit.get("hit_count", 0)) > 0 or int(audit.get("icon_hits", 0)) > 0),
        "brand_hit_times_s": hit_times,
        "residual_pass": bool(res_rep["passed"]) if res_rep is not None else None,
        "residual_p95": round(float(res_rep["clean_p95"]), 4) if res_rep is not None else None,
        "residual_max": round(float(res_rep["clean_max"]), 4) if res_rep is not None else None,
        "blob_blur_pass": bool(blob_rep["passed"]),
        "blob_blur_worst_sharp_ratio": blob_rep.get("worst_sharp_ratio"),
        "blob_blur_max_flat_frac": blob_rep.get("max_flat_blob_frac"),
        "blob_blur_flagged": blob_rep.get("flagged_frames", [])[:12],
        "flicker_ratio": fd.get("banner_flicker_ratio"),
        "logo_flicker_ratio": fd.get("logo_flicker_ratio"),
        "logo_max_jump_ratio": fd.get("logo_max_jump_ratio"),
        "banner_flicker_ratio": fd.get("banner_flicker_ratio"),
        "logo_dropouts": int(fd.get("logo_dropouts", 0)),
        "flicker_pass": bool(fd.get("passed", False)),
        "flicker_strip": fd.get("strip_jpg"),
    }


def _run_verify_and_build_result(
    src: Path,
    dst: Path,
    wdir: Path,
    sheet_path: Path,
    report_json: Path | None,
    *,
    info: VideoInfo,
    engine: str,
    logo_mode: str,
    quality: str,
    banners: dict[str, BannerSpec],
    sprites: dict,
    traj: dict | None,
    active_rois: list[ROIBox],
    use_vlm: bool,
    agent_vlm: bool,
    eff_brand_desc: str,
    verify: bool,
    start_time: float,
    duration_limit: float | None,
    hw: bool,
    t0: float,
    decision_qa: bool = False,
) -> dict:
    clean_info = probe_video(dst)
    metrics: dict = {"ffprobe": _ffprobe_parity(info, clean_info, duration_limit)}
    verdict = "PASS" if metrics["ffprobe"]["ok"] else "FAIL"
    out_sheet: str | None = None

    if verify:
        if engine == "tracked_dual":
            dual_m = _verify_dual_output(
                src, dst, wdir, banners, sprites, traj, start_time, duration_limit, info,
                allow_touchup=not agent_vlm,
            )
            metrics.update(dual_m)
            if (
                dual_m["brand_hits"] > 0
                or dual_m["icon_hits"] > 0
                or dual_m["corner_hits"] > 0
                or dual_m["residual_pass"] is False
                or dual_m.get("blob_blur_pass") is False
                or dual_m["logo_dropouts"] > 0
                or dual_m["flicker_pass"] is False
            ):
                verdict = "FAIL"
        if engine != "passthrough" and start_time == 0.0 and duration_limit is None:
            fid = verify_fidelity(src, dst)
            metrics["fidelity"] = fid
            if not fid["passed"]:
                verdict = "FAIL"
        if use_vlm:
            from vidclean.vlm_audit import run_vlm_rework_loop

            vlm_rep = run_vlm_rework_loop(
                dst, src, clean_info, wdir, brand_desc=eff_brand_desc, hw=hw or True,
            )
            metrics["vlm_audit"] = vlm_rep
            if not vlm_rep.get("passed", False):
                verdict = "FAIL"
        built = _build_verify_sheet(src, dst, sheet_path, start_time=start_time, banners=banners, rois=active_rois)
        out_sheet = str(built) if built.exists() else None
        if decision_qa and out_sheet:
            metrics["decision_qa"] = _run_optional_decision_qa(Path(out_sheet))

    result = {
        "verdict": verdict,
        "engine": engine,
        "logo_mode": logo_mode,
        "quality": quality,
        "vlm_mode": "api" if use_vlm else ("agent" if agent_vlm else "off"),
        "elapsed_s": round(time.time() - t0, 2),
        "input": str(src),
        "output": str(dst),
        "verify_sheet": out_sheet,
        "metrics": metrics,
    }
    if agent_vlm:
        dst_final = dst.with_name(f"{dst.stem}_final.mp4")
        result["next_step"] = "v32_patch_layer"
        result["next_cmds"] = [
            f"vidclean plan-sheets {dst} --out-dir {wdir / 'discover'} --json",
            f"vidclean validate-plan {dst} --plan {wdir / 'edit_plan.json'} --json",
            f"vidclean render-patches {dst} --plan {wdir / 'edit_plan.json'} --patch-dir {wdir / 'patches'} --json",
            f"vidclean audit-patches {dst} --patch-dir {wdir / 'patches'} --out-dir {wdir / 'audit'} --fps 1.0 --json",
            f"vidclean finalize {dst} --patch-dir {wdir / 'patches'} --out {dst_final} --raw-ref {src} --json",
        ]
    if report_json is not None:
        rpath = report_json.expanduser().resolve()
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        result["report_json"] = str(rpath)
    return result


def _run_optional_decision_qa(sheet_path: Path) -> dict:
    """Optional gemini-decision-2 hook (only invoked with --decision-qa)."""
    import shutil
    import subprocess

    exe = shutil.which("gemini-api")
    if not exe:
        return {"ran": False, "reason": "gemini-api not installed"}
    cmd = [
        exe, "decide", "-m", "gemini-decision-2",
        "--file", str(sheet_path),
        "--prompt", "Is there any visible watermark remnant, gray blob over a face, or heavy blurry smudge in the cleaned panels?",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return {"ran": proc.returncode == 0, "rc": proc.returncode, "stdout": proc.stdout[:500], "stderr": proc.stderr[:300]}
    except Exception as exc:
        return {"ran": False, "reason": str(exc)}


def clean_video_invisible(
    src: Path,
    dst: Path,
    *,
    mode: str = "auto",
    quality: str = "invisible",
    rois: list[ROIBox] | None = None,
    brands: list[str] | None = None,
    brand_desc: str | None = None,
    vlm: str = "auto",
    work_dir: Path | None = None,
    verify: bool = True,
    verify_sheet: Path | None = None,
    report_json: Path | None = None,
    start_time: float = 0.0,
    duration_limit: float | None = None,
    hw: bool = False,
    clean_props: bool = False,
    decision_qa: bool = False,
) -> dict:
    """Run two-stage v3.5 watermark removal (alpha unblend + residual stroke fill) + Layer-1 QA."""
    from vidclean.vlm_detect import HUANGGUO_BRAND_DESC, gemini_api_available

    _ = brands
    use_vlm = (vlm == "on") or (vlm == "auto" and gemini_api_available() and quality == "invisible")
    agent_vlm = (vlm == "agent") or (vlm == "auto" and not gemini_api_available() and quality == "invisible")
    eff_brand_desc = brand_desc or HUANGGUO_BRAND_DESC
    t0 = time.time()
    src = src.expanduser().resolve()
    dst = dst.expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    wdir = (work_dir.expanduser().resolve() if work_dir is not None else dst.parent / "_work")
    wdir.mkdir(parents=True, exist_ok=True)
    sheet_path = verify_sheet.expanduser().resolve() if verify_sheet is not None else wdir / f"{dst.stem}_verify.jpg"

    info = probe_video(src)
    banners: dict[str, BannerSpec] = {}
    if mode in ("auto", "dual") and not rois:
        banners = calibrate_banners(src)

    engine = "passthrough"
    logo_mode = "none"
    sprites: dict = {}
    traj: dict | None = None
    active_rois = list(rois or [])

    if mode == "dual" or (mode == "auto" and banners):
        engine = "tracked_dual"
        logo_mode, sprites, traj = _run_dual_branch(
            src,
            dst,
            info,
            wdir,
            banners,
            quality,
            hw,
            start_time,
            duration_limit,
            use_vlm=use_vlm,
            brand_desc=eff_brand_desc,
            skip_heuristic_props=agent_vlm,
            clean_props=clean_props,
        )
    else:
        if not active_rois:
            det = detect_watermarks(src, work_dir=wdir, exclude_subtitles=True)
            active_rois = det.rois
        if not active_rois:
            engine = "passthrough"
            run_passthrough(src, dst)
        elif mode == "fast":
            engine = "delogo"
            run_ffmpeg_delogo(src, dst, info, active_rois, hw=hw, start_time=start_time, duration_limit=duration_limit)
        else:
            backend = "propainter" if quality == "invisible" else "lama"
            engine = backend
            run_roi_inpaint(
                src, dst, info, active_rois,
                backend=backend, padding=48, hw=hw, start_time=start_time, duration_limit=duration_limit,
            )

    return _run_verify_and_build_result(
        src, dst, wdir, sheet_path, report_json,
        info=info, engine=engine, logo_mode=logo_mode, quality=quality,
        banners=banners, sprites=sprites, traj=traj, active_rois=active_rois,
        use_vlm=use_vlm, agent_vlm=agent_vlm, eff_brand_desc=eff_brand_desc,
        verify=verify, start_time=start_time, duration_limit=duration_limit, hw=hw, t0=t0,
        decision_qa=decision_qa,
    )
