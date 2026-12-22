"""Command-line interface for vidclean."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.45")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.25")

import cv2
import numpy as np

from vidclean.detect import detect_watermarks
from vidclean.engines.ffmpeg_fast import run_ffmpeg_crop, run_ffmpeg_delogo
from vidclean.engines.passthrough import run_passthrough
from vidclean.engines.roi_inpaint import run_roi_inpaint, setup_ai
from vidclean.engines.tracked_dual import run_tracked_dual
from vidclean.engines.unblend import run_unblend
from vidclean.grab import AccessBlockedError, download_stream, intercept_stream
from vidclean.probe import VideoInfo, probe_video
from vidclean.profile import ROIBox, SiteProfile, domain_from_url, load_profile, save_profile


def _safe_slug(name: str) -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", name.strip()).strip("._")
    return cleaned[:80] or "video"


def _parse_roi(spec: str) -> ROIBox:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) not in (4, 5):
        raise argparse.ArgumentTypeError(f"ROI must be x,y,w,h[,quarter]: got {spec!r}")
    vals = [int(p) for p in parts]
    return ROIBox(vals[0], vals[1], vals[2], vals[3], quarter=vals[4] if len(vals) == 5 else None)


def _build_compare_image(
    raw_video: Path,
    clean_video: Path,
    rois: list[ROIBox],
    start_time: float,
    out_png: Path,
) -> Path:
    cap_a = cv2.VideoCapture(str(raw_video))
    fps = cap_a.get(cv2.CAP_PROP_FPS) or 30.0
    cap_a.set(cv2.CAP_PROP_POS_FRAMES, int((start_time + 2.0) * fps))
    ok_a, frame_a = cap_a.read()
    cap_a.release()

    cap_b = cv2.VideoCapture(str(clean_video))
    cap_b.set(cv2.CAP_PROP_POS_FRAMES, int(2.0 * fps))
    ok_b, frame_b = cap_b.read()
    cap_b.release()

    if not ok_a or not ok_b or frame_a is None or frame_b is None:
        return out_png

    # Side-by-side full frames
    h, w = frame_a.shape[:2]
    scale = min(1.0, 720.0 / w)
    tw, th = int(w * scale), int(h * scale)
    vis_a = cv2.resize(frame_a, (tw, th))
    vis_b = cv2.resize(frame_b, (tw, th))
    cv2.putText(vis_a, "ORIGINAL", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.putText(vis_b, "CLEANED", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)
    top_row = np.hstack([vis_a, vis_b])

    rows = [top_row]
    if rois:
        r = rois[0]
        pad = 24
        x1, y1 = max(0, r.x - pad), max(0, r.y - pad)
        x2, y2 = min(w, r.x + r.w + pad), min(h, r.y + r.h + pad)
        crop_a = cv2.resize(frame_a[y1:y2, x1:x2], (tw, max(120, th // 2)), interpolation=cv2.INTER_CUBIC)
        crop_b = cv2.resize(frame_b[y1:y2, x1:x2], (tw, max(120, th // 2)), interpolation=cv2.INTER_CUBIC)
        cv2.putText(crop_a, "ROI BEFORE", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(crop_b, "ROI AFTER", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)
        rows.append(np.hstack([crop_a, crop_b]))

    comp = np.vstack(rows)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), comp)
    return out_png


def _run_engine_on_video(
    engine: str,
    src: Path,
    dst: Path,
    info: VideoInfo,
    rois: list[ROIBox],
    padding: int,
    crop_rect: ROIBox | None,
    hw: bool,
    start_time: float = 0.0,
    duration_limit: float | None = None,
) -> tuple[Path, str]:
    if engine == "passthrough":
        return run_passthrough(src, dst), "passthrough"
    if engine == "unblend":
        out, score = run_unblend(
            src, dst, info, rois, hw=hw, start_time=start_time, duration_limit=duration_limit
        )
        print(f"[vidclean] unblend edge-reduction score: {score:.3f}")
        return out, "unblend"
    if engine in ("propainter", "lama"):
        out = run_roi_inpaint(
            src,
            dst,
            info,
            rois,
            backend=engine,
            padding=padding,
            hw=hw,
            start_time=start_time,
            duration_limit=duration_limit,
        )
        return out, engine
    if engine == "tracked_dual":
        return (
            run_tracked_dual(
                src, dst, info, hw=hw, start_time=start_time, duration_limit=duration_limit
            ),
            "tracked_dual",
        )
    if engine == "delogo":
        return (
            run_ffmpeg_delogo(
                src, dst, info, rois, hw=hw, start_time=start_time, duration_limit=duration_limit
            ),
            "delogo",
        )
    if engine == "crop":
        if not crop_rect:
            raise ValueError("--engine crop requires a crop_rect in profile")
        return (
            run_ffmpeg_crop(
                src, dst, info, crop_rect, hw=hw, start_time=start_time, duration_limit=duration_limit
            ),
            "crop",
        )
    raise ValueError(f"Unknown engine: {engine}")


def _resolve_run_rois(
    args: argparse.Namespace,
    raw_path: Path,
    work_dir: Path,
    domain: str,
) -> tuple[str, list[ROIBox], int, ROIBox | None]:
    saved_profile = load_profile(domain)
    manual_rois = [_parse_roi(r) for r in (args.roi or [])]
    selected_engine = args.engine
    if args.auto and saved_profile and not manual_rois:
        print(f"[vidclean] Loaded profile for {domain}: engine={saved_profile.engine}, rois={len(saved_profile.rois)}")
        if selected_engine == "auto":
            selected_engine = saved_profile.engine
        return selected_engine, saved_profile.rois, saved_profile.padding, saved_profile.crop_rect
    print("[vidclean] Running subtitle-safe watermark detection ...")
    det = detect_watermarks(raw_path, work_dir=work_dir, exclude_subtitles=not args.include_subtitles)
    print(
        f"[vidclean] Detection: has_watermark={det.has_watermark} type={det.watermark_type} "
        f"conf={det.confidence:.2f} sheet={det.contact_sheet_path}"
    )
    for r in det.rois:
        print(f"  - ROI x={r.x}, y={r.y}, w={r.w}, h={r.h}, quarter={r.quarter}")
    rois = manual_rois if manual_rois else det.rois
    if selected_engine == "auto":
        if not rois:
            selected_engine = "passthrough"
        elif args.fast or det.is_semi_transparent:
            selected_engine = "unblend" if det.is_semi_transparent else "delogo"
        else:
            selected_engine = "propainter"
    return selected_engine, rois, args.padding, None


def cmd_run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).expanduser().resolve()
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    cookies_path = Path(args.cookies).expanduser().resolve() if args.cookies else None

    if args.input:
        raw_path = Path(args.input).expanduser().resolve()
        domain = args.domain or "local"
        base_name = _safe_slug(raw_path.stem)
        expected_dur = None
    else:
        if not args.target:
            print("Provide either a URL or --input <file>.", file=sys.stderr)
            return 2
        domain = args.domain or domain_from_url(args.target)
        print(f"[vidclean] Intercepting stream from {args.target} ...")
        try:
            capture = intercept_stream(args.target, cookies_path=cookies_path)
        except AccessBlockedError as exc:
            print(f"[vidclean] ACCESS_BLOCKED: {exc}", file=sys.stderr)
            return 3

        print(f"[vidclean] Title: {capture.title}")
        print(f"[vidclean] Expected duration: {capture.expected_duration_s}s")
        print(f"[vidclean] Stream ({capture.stream_type}): {capture.stream_url}")
        if capture.variants:
            print(f"[vidclean] Found {len(capture.variants)} quality variants:")
            for v in capture.variants:
                print(f"  - {v.width}x{v.height} @ {v.bandwidth} bps | {v.url}")
        if capture.dom_watermark_hints:
            print(f"[vidclean] DOM watermark/logo hints: {capture.dom_watermark_hints}")

        base_name = _safe_slug(capture.title)
        raw_path = work_dir / f"{base_name}_raw.mp4"
        if raw_path.exists() and raw_path.stat().st_size > 100_000 and not args.redownload:
            print(f"[vidclean] Reusing cached raw download: {raw_path}")
        else:
            print(f"[vidclean] Downloading raw stream -> {raw_path} ...")
            download_stream(capture, raw_path, cookies_path=cookies_path)
        expected_dur = capture.expected_duration_s

    info = probe_video(raw_path)
    print(
        f"[vidclean] VideoInfo: {info.width}x{info.height} {info.codec_name} "
        f"fps={info.fps:.3f} dur={info.duration:.2f}s pix={info.pix_fmt} "
        f"bitrate={info.bit_rate} audio={info.audio_codec}"
    )

    if expected_dur and expected_dur > 30 and info.duration < expected_dur * 0.7:
        print(
            f"[vidclean] ACCESS_BLOCKED: Downloaded duration ({info.duration:.1f}s) is much shorter "
            f"than metadata duration ({expected_dur:.1f}s). Likely trial/preview behind login.",
            file=sys.stderr,
        )
        return 3

    selected_engine, rois, padding, crop_rect = _resolve_run_rois(args, raw_path, work_dir, domain)
    if args.fast and selected_engine == "propainter":
        selected_engine = "delogo"

    print(f"[vidclean] Selected engine: {selected_engine}")

    if selected_engine == "passthrough":
        if args.preview_only:
            print("[vidclean] Preview-only: no watermark detected, ready for lossless passthrough (-c copy).")
            return 0
        final_path = out_dir / f"{base_name}_clean.mp4"
        run_passthrough(raw_path, final_path)
        save_profile(SiteProfile(domain=domain, engine="passthrough", rois=[]))
        print(f"[vidclean] Done (lossless passthrough): {final_path}")
        return 0

    if not rois and selected_engine not in ("crop", "tracked_dual"):
        print("[vidclean] No ROIs available; pass --roi x,y,w,h or use --engine passthrough.", file=sys.stderr)
        return 2

    # 5-second preview sample unless --auto or --yes
    preview_start = max(0.0, min(info.duration * 0.25, max(0.0, info.duration - 5.0)))
    if args.preview_only or (not args.yes and not args.auto):
        prev_mp4 = work_dir / f"{base_name}_preview_5s.mp4"
        prev_png = work_dir / f"{base_name}_preview_compare.png"
        print(f"[vidclean] Rendering 5s preview at t={preview_start:.1f}s using {selected_engine} ...")
        _run_engine_on_video(
            selected_engine,
            raw_path,
            prev_mp4,
            info,
            rois,
            padding,
            crop_rect,
            hw=args.hw,
            start_time=preview_start,
            duration_limit=min(5.0, max(1.0, info.duration)),
        )
        _build_compare_image(raw_path, prev_mp4, rois, preview_start, prev_png)
        print(f"[vidclean] Preview ready:\n  video: {prev_mp4}\n  compare: {prev_png}")
        if args.preview_only or not args.yes:
            print("[vidclean] Stopping at preview gate. Re-run with --yes (or --auto) to process full video.")
            return 0

    final_path = out_dir / f"{base_name}_clean.mp4"
    print(f"[vidclean] Rendering full video with {selected_engine} -> {final_path} ...")
    _run_engine_on_video(
        selected_engine,
        raw_path,
        final_path,
        info,
        rois,
        padding,
        crop_rect,
        hw=args.hw,
    )
    save_profile(SiteProfile(domain=domain, engine=selected_engine, rois=rois, padding=padding, crop_rect=crop_rect))
    out_info = probe_video(final_path)
    print(
        f"[vidclean] Done: {final_path} ({out_info.width}x{out_info.height}, "
        f"{out_info.codec_name}, dur={out_info.duration:.2f}s)"
    )
    return 0


def cmd_clean(args: argparse.Namespace) -> int:
    from vidclean.pipeline import clean_video_invisible

    src = Path(args.input).expanduser().resolve()
    dst = Path(args.out).expanduser().resolve() if args.out else src.with_name(f"{src.stem}_clean.mp4")
    rois = [_parse_roi(r) for r in (args.roi or [])]
    brands = [b.strip() for b in args.brands.split(",") if b.strip()] if args.brands else None
    wdir = Path(args.work_dir).expanduser().resolve() if args.work_dir else None
    sheet = Path(args.sheet).expanduser().resolve() if args.sheet else None
    report = Path(args.report).expanduser().resolve() if args.report else None

    ctx = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with ctx:
        res = clean_video_invisible(
            src,
            dst,
            mode=args.mode,
            quality=args.quality,
            rois=rois or None,
            brands=brands,
            brand_desc=args.brand,
            vlm=args.vlm,
            work_dir=wdir,
            verify=not args.no_verify,
            verify_sheet=sheet,
            report_json=report,
            start_time=args.start,
            duration_limit=args.duration,
            hw=args.hw,
            clean_props=args.clean_props,
            decision_qa=args.decision_qa,
        )

    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(
            f"[vidclean] verdict={res['verdict']} engine={res['engine']} logo_mode={res['logo_mode']} "
            f"elapsed={res['elapsed_s']}s output={res['output']}"
        )
    return 0 if res["verdict"] in ("PASS", "WARN") else 1


def cmd_sheets(args: argparse.Namespace) -> int:
    from vidclean.agent_bridge import generate_sheets, parse_frame_list, parse_shots_spec

    shots = parse_shots_spec(args.shots) if args.shots else None
    extra = parse_frame_list(args.extra_frames)
    ctx = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with ctx:
        res = generate_sheets(
            Path(args.input),
            Path(args.out_dir),
            mode=args.mode,
            fps_sample=args.fps,
            shots=shots,
            stride=args.stride,
            grid=args.grid,
            cols=args.cols,
            extra_frames=extra,
        )
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(f"[vidclean:sheets] mode={res['mode']} manifest={res['manifest_path']}")
    return 0


def cmd_sam2_apply(args: argparse.Namespace) -> int:
    from vidclean.agent_bridge import apply_sam2_boxes

    src = Path(args.input).expanduser().resolve()
    dst = Path(args.out).expanduser().resolve() if args.out else src
    wdir = Path(args.work_dir).expanduser().resolve() if args.work_dir else None
    ctx = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with ctx:
        res = apply_sam2_boxes(
            src,
            Path(args.boxes),
            dst,
            work_dir=wdir,
            extra_dilate=args.extra_dilate,
            tracker=args.tracker,
            hw=args.hw,
        )
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(
            f"[vidclean:sam2-apply] shots={res['shots_applied']} patched={res['patched_frames']} "
            f"elapsed={res['elapsed_s']}s out={res['output']}"
        )
    return 0


def cmd_ui_export(args: argparse.Namespace) -> int:
    from vidclean.agent_bridge import export_ui_keyframes, parse_frame_list, parse_roi_xywh

    roi_px = parse_roi_xywh(args.roi)
    explicit = parse_frame_list(args.frames)
    ctx = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with ctx:
        res = export_ui_keyframes(
            Path(args.input),
            args.start,
            args.end,
            roi_px,
            Path(args.out_dir),
            step=args.step,
            explicit_frames=explicit or None,
        )
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(f"[vidclean:ui-export] keyframes={len(res['keyframes'])} manifest={res['manifest_path']}")
    return 0


def cmd_ui_apply(args: argparse.Namespace) -> int:
    from vidclean.agent_bridge import apply_ui_keyframes

    src = Path(args.input).expanduser().resolve()
    dst = Path(args.out).expanduser().resolve() if args.out else src
    ctx = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with ctx:
        res = apply_ui_keyframes(
            src,
            Path(args.manifest),
            Path(args.edited_dir),
            dst,
            blend_dilate=args.blend_dilate,
            full_crop_blend=args.full_roi_blend,
            hw=args.hw,
        )
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(
            f"[vidclean:ui-apply] applied={res['applied_frames']} kf={res['keyframes_used']} "
            f"elapsed={res['elapsed_s']}s out={res['output']}"
        )
    return 0


def cmd_plan_sheets(args: argparse.Namespace) -> int:
    from vidclean.patch_layer import build_plan_sheets

    ctx = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with ctx:
        res = build_plan_sheets(Path(args.input), Path(args.out_dir), cols=args.cols)
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(f"[vidclean:plan-sheets] shots={res['shots_total']} manifest={res['manifest_path']}")
    return 0


def cmd_validate_plan(args: argparse.Namespace) -> int:
    from vidclean.patch_layer import _count_frames, validate_edit_plan

    src = Path(args.input).expanduser().resolve()
    plan_path = Path(args.plan).expanduser().resolve()
    info = probe_video(src)
    total = _count_frames(src)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    try:
        res = validate_edit_plan(plan, info.width, info.height, total)
        rc = 0
    except ValueError as exc:
        res = {"ok": False, "errors": [ln.lstrip("- ").strip() for ln in str(exc).splitlines()[1:] or [str(exc)]]}
        rc = 1
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    elif rc == 0:
        print(f"[vidclean:validate-plan] OK shots={res['shots']} spans={res['spans']} warnings={len(res['warnings'])}")
    else:
        print("[vidclean:validate-plan] FAIL\n" + "\n".join(f"  - {e}" for e in res["errors"]), file=sys.stderr)
    return rc


def cmd_render_patches(args: argparse.Namespace) -> int:
    from vidclean.agent_bridge import parse_shots_spec
    from vidclean.patch_layer import render_patches

    only = parse_shots_spec(args.only_shots) if args.only_shots else None
    ctx = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with ctx:
        res = render_patches(
            Path(args.input),
            Path(args.plan),
            Path(args.patch_dir),
            only_shots=only,
            extra_dilate=args.extra_dilate,
            tracker=args.tracker,
            force=args.force,
        )
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(
            f"[vidclean:render-patches] rendered={res['spans_rendered']} cached={res['spans_cached']} "
            f"pruned={res['spans_pruned']} total={res['spans_total']} elapsed={res['elapsed_s']}s index={res['patch_index']}"
        )
    return 0


def cmd_audit_patches(args: argparse.Namespace) -> int:
    from vidclean.agent_bridge import parse_frame_list, parse_shots_spec
    from vidclean.patch_layer import audit_patches

    only = parse_shots_spec(args.only_shots) if args.only_shots else None
    extra = parse_frame_list(args.extra_frames)
    ctx = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with ctx:
        res = audit_patches(
            Path(args.input),
            Path(args.patch_dir),
            Path(args.out_dir),
            only_shots=only,
            fps=args.fps,
            cols=args.cols,
            skip_full=args.skip_full,
            extra_frames=extra,
        )
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(
            f"[vidclean:audit-patches] zoom={len(res['zoom_sheets'])} full={len(res['audit_sheets'])} "
            f"suspicious={len(res['suspicious_frames'])} elapsed={res['elapsed_s']}s manifest={res['manifest_path']}"
        )
    return 0


def cmd_finalize(args: argparse.Namespace) -> int:
    from vidclean.patch_layer import finalize_video

    raw_ref = Path(args.raw_ref) if args.raw_ref else None
    ctx = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with ctx:
        res = finalize_video(
            Path(args.input),
            Path(args.patch_dir),
            Path(args.out),
            raw_ref=raw_ref,
            hw=args.hw,
            min_ssim=args.min_ssim,
            min_psnr=args.min_psnr,
            max_bgr_drift=args.max_bgr_drift,
        )
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        fid = res["fidelity"]
        print(
            f"[vidclean:finalize] passed={fid['passed']} psnr={fid['avg_psnr']} ssim={fid['avg_ssim']} "
            f"drift={fid['max_bgr_drift']} out={res['output']}"
        )
    return 0 if res["fidelity"]["passed"] else 1


def cmd_scan_leaks(args: argparse.Namespace) -> int:
    from vidclean.patch_layer import scan_video_leaks

    tmpl = Path(args.template) if args.template else None
    ctx = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with ctx:
        res = scan_video_leaks(
            Path(args.input),
            Path(args.out_dir),
            template_path=tmpl,
            float_step=args.float_step,
            float_thresh=args.float_thresh,
        )
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(
            f"[vidclean:scan-leaks] frames={res['frames_scanned']} yg_spans={len(res['yg_spans'])} "
            f"corner_frames={len(res['corner_frames'])} float_spans={len(res['floating_spans'])} "
            f"proof={res['proof_sheet']}"
        )
    return 0


def cmd_localize(args: argparse.Namespace) -> int:
    from vidclean.upfront_localize import localize_video_upfront

    tmpl = Path(args.template) if args.template else None
    ctx = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    with ctx:
        res = localize_video_upfront(Path(args.input), Path(args.out_dir), template_path=tmpl, max_clusters=args.max_clusters)
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(
            f"[vidclean:localize] shots={res['shots_count']} clusters={res['scene_clusters']} "
            f"yg={len(res['yg_spans'])} bumpers={len(res['bumper_spans'])} "
            f"ocr={len(res['ocr_brand_hits'])} icons={len(res['icon_shape_hits'])} "
            f"elapsed={res['elapsed_s']}s overview={res['scene_overview']}"
        )
    return 0


def cmd_setup_ai(_: argparse.Namespace) -> int:
    res = setup_ai()
    print("[vidclean] AI environment ready:", res)
    return 0


def _add_patch_subparsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    ps_p = sub.add_parser("plan-sheets", help="Phase 1 (v3.1): export discover contact sheets once")
    ps_p.add_argument("input", help="Base video file path")
    ps_p.add_argument("--out-dir", required=True, help="Output directory for discover sheets + manifest.json")
    ps_p.add_argument("--cols", type=int, default=4, help="Grid columns")
    ps_p.add_argument("--json", action="store_true", help="Emit single JSON result object on stdout")
    ps_p.set_defaults(func=cmd_plan_sheets)

    vp_p = sub.add_parser("validate-plan", help="Validate edit_plan.json bounds, modes, and ROI coordinates before rendering")
    vp_p.add_argument("input", help="Base video file path")
    vp_p.add_argument("--plan", required=True, help="Path to edit_plan.json")
    vp_p.add_argument("--json", action="store_true", help="Emit single JSON result object on stdout")
    vp_p.set_defaults(func=cmd_validate_plan)

    rp_p = sub.add_parser("render-patches", help="Phase 2 (v3.2): render disjoint CRF 10 patch chunks from edit_plan.json")
    rp_p.add_argument("input", help="Base video file path")
    rp_p.add_argument("--plan", required=True, help="Path to edit_plan.json")
    rp_p.add_argument("--patch-dir", required=True, help="Directory holding chunks/ and patch_index.json")
    rp_p.add_argument("--only-shots", help="Optional comma-separated start:end filter for targeted rework")
    rp_p.add_argument("--extra-dilate", type=int, default=0, help="Extra dilation pixels for rework passes")
    rp_p.add_argument("--tracker", default="fast", choices=["fast", "video"])
    rp_p.add_argument("--force", action="store_true", help="Ignore spec_hash incremental cache and re-render all spans")
    rp_p.add_argument("--json", action="store_true", help="Emit single JSON result object on stdout")
    rp_p.set_defaults(func=cmd_render_patches)

    ap_p = sub.add_parser("audit-patches", help="Phase 3 (v3.2): Suite A 1:1 crop zooms + Suite B 1fps full scan")
    ap_p.add_argument("input", help="Base video file path")
    ap_p.add_argument("--patch-dir", required=True, help="Directory holding chunks/ and patch_index.json")
    ap_p.add_argument("--out-dir", required=True, help="Output directory for zoom/audit sheets")
    ap_p.add_argument("--only-shots", help="Optional comma-separated start:end filter for targeted zoom audit")
    ap_p.add_argument("--fps", type=float, default=1.0, help="Full-video audit sampling fps")
    ap_p.add_argument("--cols", type=int, default=4, help="Grid columns for full-video audit sheets")
    ap_p.add_argument("--extra-frames", help="Optional comma-separated extra frame indices to include in full audit sheets")
    ap_p.add_argument("--skip-full", action="store_true", help="Only build 1:1 crop-zoom sheets (fast rework check)")
    ap_p.add_argument("--json", action="store_true", help="Emit single JSON result object on stdout")
    ap_p.set_defaults(func=cmd_audit_patches)

    fn_p = sub.add_parser("finalize", help="Phase 4 (v3.1): single-pass BT.709 CRF 15 splice + fidelity gate")
    fn_p.add_argument("input", help="Base video file path")
    fn_p.add_argument("--patch-dir", required=True, help="Directory holding chunks/ and patch_index.json")
    fn_p.add_argument("--out", required=True, help="Final output MP4 path")
    fn_p.add_argument("--raw-ref", help="Optional raw source MP4 for verify_fidelity comparison")
    fn_p.add_argument("--hw", action="store_true", help="Use VideoToolbox hardware encoder (12M+ / 2.5x floor)")
    fn_p.add_argument("--min-ssim", type=float, default=0.975)
    fn_p.add_argument("--min-psnr", type=float, default=39.0)
    fn_p.add_argument("--max-bgr-drift", type=float, default=3.0)
    fn_p.add_argument("--json", action="store_true", help="Emit single JSON result object on stdout")
    fn_p.set_defaults(func=cmd_finalize)

    sl_p = sub.add_parser("scan-leaks", help="30fps every-frame yellow+green + dual-polarity floating watermark leak scanner")
    sl_p.add_argument("input", help="Video file path to audit")
    sl_p.add_argument("--out-dir", required=True, help="Output directory for leaks.json + leaks_proof.jpg")
    sl_p.add_argument("--template", help="Optional floating logo template crop PNG for dual-polarity Sobel scan")
    sl_p.add_argument("--float-step", type=int, default=6, help="Frame stride for floating logo Sobel scan")
    sl_p.add_argument("--float-thresh", type=float, default=0.22, help="Bipolar Sobel threshold for floating logo hits")
    sl_p.add_argument("--json", action="store_true", help="Emit single JSON result object on stdout")
    sl_p.set_defaults(func=cmd_scan_leaks)

    loc_p = sub.add_parser("localize", help="v3.4 1-pass upfront localization (360p@30fps VideoToolbox + ANE OCR + shape matcher)")
    loc_p.add_argument("input", help="Video file path to analyze")
    loc_p.add_argument("--out-dir", required=True, help="Output directory for localization_report.json + scene_overview.jpg")
    loc_p.add_argument("--template", help="Optional mango/icon template PNG for polarity-invariant shape matching")
    loc_p.add_argument("--max-clusters", type=int, default=16, help="Max unique camera-setup clusters")
    loc_p.add_argument("--json", action="store_true", help="Emit single JSON result object on stdout")
    loc_p.set_defaults(func=cmd_localize)

    ai_p = sub.add_parser("setup-ai", help="Download ProPainter & LaMa weights after uv sync --extra ai")
    ai_p.set_defaults(func=cmd_setup_ai)


def cmd_shot_plan(args: argparse.Namespace) -> int:
    from vidclean.v4.delivery import render_plan

    plan = json.loads(Path(args.plan).read_text())
    rep = render_plan(args.input, args.out, args.work_dir, plan)
    print(json.dumps({"verdict": rep["verdict"], "report": str(Path(args.work_dir) / "plan_report.json")}))
    return 2 if rep["verdict"] == "REVIEW" else 1


def cmd_audit_encoded(args: argparse.Namespace) -> int:
    from vidclean.v4.artifacts import audit_encoded_video
    from vidclean.v4.delivery import validate_paths, write_report
    from vidclean.v4.plates import fingerprint

    src = Path(args.input)
    report = Path(args.report)
    validate_paths(src, report)
    if args.step < 1:
        raise ValueError("step must be positive")
    result = audit_encoded_video(src, sample_step=args.step)
    result["sha256"] = fingerprint(src)
    write_report(report, result)
    print(json.dumps({"grid_runs": len(result["runs"]), "frames": result["n_decoded"], "report": str(report)}))
    return 0 if result["passed"] else 2 if result["decode_complete"] else 1


def cmd_v4(args: argparse.Namespace) -> int:
    from vidclean.v4.run import run_v4

    rep = run_v4(
        Path(args.input).expanduser(),
        Path(args.out).expanduser(),
        Path(args.work_dir).expanduser(),
        max_heal=args.max_heal,
        ocr_step=args.ocr_step,
        reuse_logo_stage=Path(args.reuse_logo_stage).expanduser() if args.reuse_logo_stage else None,
        keep_intermediates=args.keep_intermediates,
    )
    print(
        json.dumps(
            {"verdict": rep["verdict"], "report": str(Path(args.work_dir).expanduser() / "v4_report.json")},
            ensure_ascii=False,
        )
    )
    return 0 if rep["verdict"] == "PASS" else 2 if rep["verdict"] == "REVIEW" else 1


def cmd_verify_delivery(args: argparse.Namespace) -> int:
    from vidclean.v4.delivery import verify_delivery

    plan = json.loads(Path(args.plan).read_text()) if args.plan else []
    rep = verify_delivery(
        Path(args.input),
        Path(args.output),
        Path(args.out_dir),
        plan=plan,
        ocr_step=args.ocr_step,
    )
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        g0 = rep["g0_structure"]
        au = rep["audio_exact"]
        oc = rep["g3_ocr"]
        sm = rep["seam_audit"]
        print(
            f"[vidclean verify-delivery] verdict={rep['verdict']} "
            f"G0={g0['passed']} audio_exact={au['exact_match']} "
            f"OCR={oc['passed']} seam_flags={len(sm['flags'])} "
            f"size={rep['size']['mib']}MiB/{rep['size']['decimal_mb']}MB "
            f"report={Path(args.out_dir) / 'delivery_audit.json'}"
        )
    return 0 if rep["verdict"] == "PASS" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vidclean", description="0-token local video downloader & watermark remover")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Download/load a video, inspect watermark, and clean it")
    run_p.add_argument("target", nargs="?", help="Video page URL")
    run_p.add_argument("--input", help="Local video file path (skips download)")
    run_p.add_argument("--out-dir", default="~/Downloads/vidclean", help="Output directory")
    run_p.add_argument("--cookies", help="Path to Netscape cookies.txt")
    run_p.add_argument("--domain", help="Override profile domain key")
    run_p.add_argument("--roi", action="append", help="Manual ROI x,y,w,h[,quarter] (repeatable)")
    run_p.add_argument(
        "--engine",
        default="auto",
        choices=["auto", "passthrough", "unblend", "propainter", "lama", "tracked_dual", "delogo", "crop"],
    )
    run_p.add_argument("--padding", type=int, default=48, help="ROI context padding in pixels")
    run_p.add_argument("--fast", action="store_true", help="Prefer fast delogo/unblend over ProPainter")
    run_p.add_argument("--hw", action="store_true", help="Use Apple VideoToolbox hardware encoder")
    run_p.add_argument("--preview-only", action="store_true", help="Only inspect and build 5s preview")
    run_p.add_argument("--auto", action="store_true", help="Reuse saved site profile without stopping")
    run_p.add_argument("--yes", action="store_true", help="Proceed directly to full render")
    run_p.add_argument("--include-subtitles", action="store_true", help="Do not exclude bottom-center subtitle band")
    run_p.add_argument("--redownload", action="store_true", help="Force re-download even if raw cache exists")
    run_p.set_defaults(func=cmd_run)

    clean_p = sub.add_parser("clean", help="Single-shot Video 12 v3 invisible-grade watermark removal + QA")
    clean_p.add_argument("input", help="Input video file path")
    clean_p.add_argument("--out", help="Output cleaned MP4 path")
    clean_p.add_argument("--work-dir", help="Working/cache directory (reuses *_sprites.npz & *_traj.npz)")
    clean_p.add_argument("--mode", default="auto", choices=["auto", "dual", "roi", "fast"])
    clean_p.add_argument("--quality", default="invisible", choices=["invisible", "fast"])
    clean_p.add_argument("--roi", action="append", help="Manual ROI x,y,w,h[,quarter] (repeatable)")
    clean_p.add_argument("--brands", help="Optional comma-separated brand keywords")
    clean_p.add_argument("--brand", help="Optional natural-language brand description for Gemini VLM detection/audit")
    clean_p.add_argument("--vlm", default="auto", choices=["auto", "agent", "on", "off"], help="v3 detection mode: agent (zero-API Antigravity native), on (Gemini API), off, or auto")
    clean_p.add_argument("--start", type=float, default=0.0, help="Start offset seconds")
    clean_p.add_argument("--duration", type=float, help="Optional duration limit seconds")
    clean_p.add_argument("--no-verify", action="store_true", help="Skip QA verification & montage sheet")
    clean_p.add_argument("--sheet", help="Verification montage JPEG path")
    clean_p.add_argument("--report", help="JSON report output path")
    clean_p.add_argument("--hw", action="store_true", help="Use Apple VideoToolbox hardware encoder")
    clean_p.add_argument("--clean-props", action="store_true", help="Also run in-scene AI prop brand removal (off by default)")
    clean_p.add_argument("--decision-qa", action="store_true", help="Optionally invoke gemini-decision-2 on final verify sheet")
    clean_p.add_argument("--json", action="store_true", help="Emit single JSON result object on stdout")
    clean_p.set_defaults(func=cmd_clean)

    sheets_p = sub.add_parser("sheets", help="Export labeled contact sheets or gridded anchor frames (zero-API agent mode)")
    sheets_p.add_argument("input", help="Input video file path")
    sheets_p.add_argument("--mode", default="discover", choices=["discover", "anchors", "audit"])
    sheets_p.add_argument("--out-dir", required=True, help="Output directory for sheets + manifest.json")
    sheets_p.add_argument("--fps", type=float, default=1.0, help="Audit sampling fps (mode=audit)")
    sheets_p.add_argument("--shots", help="Comma-separated start:end frame ranges (mode=anchors)")
    sheets_p.add_argument("--stride", type=int, default=24, help="Anchor frame stride (mode=anchors)")
    sheets_p.add_argument("--grid", action="store_true", help="Draw 0..1000 coordinate grid on anchor frames")
    sheets_p.add_argument("--cols", type=int, default=4, help="Grid columns for contact sheets")
    sheets_p.add_argument("--extra-frames", help="Extra frame indices to always include (mode=audit)")
    sheets_p.add_argument("--json", action="store_true", help="Emit single JSON result object on stdout")
    sheets_p.set_defaults(func=cmd_sheets)

    s2_p = sub.add_parser("sam2-apply", help="Apply local SAM 2.1 Tiny (MPS) + LaMa/DIS from agent boxes.json")
    s2_p.add_argument("input", help="Input video file path")
    s2_p.add_argument("--boxes", required=True, help="Path to boxes.json produced by vision agent")
    s2_p.add_argument("--out", help="Output MP4 path (defaults to in-place atomic replace)")
    s2_p.add_argument("--work-dir", help="Working directory for resumable chunks")
    s2_p.add_argument("--extra-dilate", type=int, default=0, help="Extra dilation pixels for rework passes")
    s2_p.add_argument("--tracker", default="fast", choices=["fast", "video"], help="fast=SAM2 ImagePredictor keyframes+DIS (default); video=full video predictor")
    s2_p.add_argument("--hw", action="store_true", help="Use Apple VideoToolbox hardware encoder")
    s2_p.add_argument("--json", action="store_true", help="Emit single JSON result object on stdout")
    s2_p.set_defaults(func=cmd_sam2_apply)

    uie_p = sub.add_parser("ui-export", help="Export 16:9 UI-overlap keyframes + masks for built-in image editing")
    uie_p.add_argument("input", help="Input video file path")
    uie_p.add_argument("--start", type=int, required=True, help="Start frame index (inclusive)")
    uie_p.add_argument("--end", type=int, required=True, help="End frame index (exclusive)")
    uie_p.add_argument("--roi", required=True, help="Watermark/UI ROI x,y,w,h in pixels")
    uie_p.add_argument("--out-dir", required=True, help="Output directory for PNG keyframes + ui_manifest.json")
    uie_p.add_argument("--step", type=int, default=8, help="Keyframe stride")
    uie_p.add_argument("--frames", help="Optional explicit comma-separated keyframe indices")
    uie_p.add_argument("--json", action="store_true", help="Emit single JSON result object on stdout")
    uie_p.set_defaults(func=cmd_ui_export)

    uia_p = sub.add_parser("ui-apply", help="Harmonize & DIS-interpolate edited UI keyframes back into video")
    uia_p.add_argument("input", help="Input video file path")
    uia_p.add_argument("--manifest", required=True, help="Path to ui_manifest.json")
    uia_p.add_argument("--edited-dir", required=True, help="Directory holding edited_<frame>.png or kf_<frame>.png")
    uia_p.add_argument("--out", help="Output MP4 path (defaults to in-place atomic replace)")
    uia_p.add_argument("--blend-dilate", type=int, default=19, help="Mask dilation pixels when blending")
    uia_p.add_argument("--full-roi-blend", action="store_true", help="Blend across entire ROI rectangle (for full-text restoration)")
    uia_p.add_argument("--hw", action="store_true", help="Use Apple VideoToolbox hardware encoder")
    uia_p.add_argument("--json", action="store_true", help="Emit single JSON result object on stdout")
    uia_p.set_defaults(func=cmd_ui_apply)

    _add_patch_subparsers(sub)

    shot = sub.add_parser("shot-plan",help="Render reviewed same-shot keyframes or donors to a preview (exit 2 for review)")
    shot.add_argument("input")
    shot.add_argument("--plan",required=True)
    shot.add_argument("--out",required=True)
    shot.add_argument("--work-dir",required=True)
    shot.set_defaults(func=cmd_shot_plan)

    check = sub.add_parser("audit-encoded",help="Detect persistent grid texture in an encoded video")
    check.add_argument("input")
    check.add_argument("--step",type=int,default=3)
    check.add_argument("--report",required=True)
    check.set_defaults(func=cmd_audit_encoded)

    vd = sub.add_parser(
        "verify-delivery",
        help="Fail-closed Astra-grade acceptance audit (G0 + full ADTS audio + OCR(+pos ctrl) + seam/flicker + true 1:1 strips)",
    )
    vd.add_argument("input", help="Source/reference video path")
    vd.add_argument("output", help="Candidate cleaned video path")
    vd.add_argument("--plan", help="Optional shots.json manifest for boundary/flicker/1:1 strip checks")
    vd.add_argument("--out-dir", required=True, help="Output directory for delivery_audit.json and 1:1 strips")
    vd.add_argument("--ocr-step", type=int, default=3, help="G3 OCR frame step")
    vd.add_argument("--json", action="store_true", help="Print full JSON report")
    vd.set_defaults(func=cmd_verify_delivery)

    v4_p = sub.add_parser("v5", aliases=["v4"], help="Tracked overlays, cached window repair and post-encode audit")
    v4_p.add_argument("input", help="Input video file path")
    v4_p.add_argument("--out", required=True, help="Output cleaned MP4 path")
    v4_p.add_argument("--work-dir", required=True, help="Working directory (lossless stages, caches, gate reports)")
    v4_p.add_argument("--max-heal", type=int, default=1, help="0 skips preflight repair. Positive values allow one cached repair pass.")
    v4_p.add_argument("--ocr-step", type=int, default=3, help="G3 OCR frame step (forward + flipped)")
    v4_p.add_argument("--reuse-logo-stage", help="Reuse an existing lossless S1 (logo) stage file")
    v4_p.add_argument("--keep-intermediates", action="store_true", help="Keep lossless stage FFV1 videos after final encode")
    v4_p.set_defaults(func=cmd_v4)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
