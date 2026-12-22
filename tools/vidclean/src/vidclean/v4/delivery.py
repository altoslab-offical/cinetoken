"""Post-encode verification, content-addressed reports and reviewable candidates."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from vidclean.probe import probe_video
from vidclean.v4.artifacts import audit_encoded_video
from vidclean.v4.gates import gate_ocr, gate_structure
from vidclean.v4.io import final_encode, read_frames
from vidclean.v4.plates import Plates, fingerprint


def write_report(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=str))
    tmp.replace(path)


def validate_paths(src: Path, dst: Path) -> None:
    if src.resolve() == dst.resolve() or (dst.exists() and dst.samefile(src)):
        raise ValueError("Input and output must be different files")


def validate_source(src, info):
    """Guard the 8-bit fixed-frame-rate writer against known unsafe conversions."""
    from vidclean.v4.repair import _probe_cfr

    if info.color_transfer in {"smpte2084", "arib-std-b67"} or info.width % 2 or info.height % 2:
        raise ValueError("This output path requires SDR and even frame dimensions")
    if not _probe_cfr(src):
        raise ValueError("Uncertain or variable frame timing. Supply a CFR source before editing.")


def _adts_audio_sha64(path: Path) -> str | None:
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-c:a", "copy", "-f", "adts", "pipe:1"],
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    return hashlib.sha256(proc.stdout).hexdigest()


def verify_audio_exact(src: Path, dst: Path) -> dict:
    """Compare full 64-char SHA-256 of copied ADTS AAC streams between source and output."""
    s_info, d_info = probe_video(src), probe_video(dst)
    if not s_info.has_audio and not d_info.has_audio:
        return {"exact_match": True, "has_audio": False, "src_sha256": None, "dst_sha256": None}
    if s_info.has_audio != d_info.has_audio:
        return {"exact_match": False, "has_audio": True, "src_sha256": None, "dst_sha256": None}
    sa, da = _adts_audio_sha64(src), _adts_audio_sha64(dst)
    ok = bool(sa and da and sa == da)
    return {"exact_match": ok, "has_audio": True, "src_sha256": sa, "dst_sha256": da}


def file_size_summary(path: Path) -> dict:
    n = path.stat().st_size
    return {"bytes": n, "mib": round(n / (1024 * 1024), 2), "decimal_mb": round(n / 1_000_000, 2)}


def export_native_1to1_strip(
    src: Path,
    dst: Path,
    info,
    frames: list[int],
    box: tuple[int, int, int, int],
    out_jpg: Path,
    *,
    labels: tuple[str, str] = ("SRC", "OUT"),
) -> dict:
    """Save a TRUE unresized 1:1 native pixel comparison strip (never calls cv2.resize)."""
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(info.width, x2), min(info.height, y2)
    want = set(frames)
    f_src = read_frames(src, info, want)
    f_dst = read_frames(dst, info, want)
    rows = []
    for t in frames:
        if t not in f_src or t not in f_dst:
            continue
        a = f_src[t][y1:y2, x1:x2].copy()
        b = f_dst[t][y1:y2, x1:x2].copy()
        cv2.putText(a, f"{labels[0]} f{t}", (3, 15), 0, 0.45, (0, 255, 255), 1)
        cv2.putText(b, f"{labels[1]} f{t}", (3, 15), 0, 0.45, (0, 255, 0), 1)
        rows.append(np.hstack([a, b]))
    if not rows:
        return {"path": None, "native_1to1": True, "frames": [], "box": [x1, y1, x2, y2], "size": [0, 0]}
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    canvas = np.vstack(rows)
    cv2.imwrite(str(out_jpg), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {
        "path": str(out_jpg),
        "native_1to1": True,
        "frames": [t for t in frames if t in f_src and t in f_dst],
        "box": [x1, y1, x2, y2],
        "size": [int(canvas.shape[1]), int(canvas.shape[0])],
    }


def _max_block_mad(a: np.ndarray, b: np.ndarray, block: int = 16) -> tuple[float, tuple[int, int]]:
    diff = np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32)), axis=2)
    h, w = diff.shape
    bh, bw = min(block, h), min(block, w)
    blurred = cv2.blur(diff, (bw, bh))
    _, max_val, _, max_loc = cv2.minMaxLoc(blurred)
    return float(max_val), (int(max_loc[0]), int(max_loc[1]))


def audit_temporal_seams(
    src: Path,
    dst: Path,
    info,
    plan: list[dict],
    *,
    boundary_jump_delta: float = 12.0,
    pingpong_delta: float = 10.0,
    block_size: int = 16,
) -> dict:
    """Detect Astra-style boundary handoff jumps and 3-frame ping-pong flicker in edited spans."""
    if not plan:
        return {"passed": True, "flags": [], "checked_spans": 0}
    want: set[int] = set()
    spans: list[tuple[int, int, tuple[int, int, int, int]]] = []
    for entry in plan:
        s, e = int(entry["start"]), int(entry["end"])
        bx = entry.get("box", [0, 0, info.width, info.height])
        box = (max(0, int(bx[0])), max(0, int(bx[1])), min(info.width, int(bx[2])), min(info.height, int(bx[3])))
        spans.append((s, e, box))
        want.update(range(max(0, s - 1), e + 2))
    f_src = read_frames(src, info, want)
    f_dst = read_frames(dst, info, want)
    flags: list[dict] = []
    for s, e, (x1, y1, x2, y2) in spans:
        # 1) Boundary handoffs: s-1->s and e->e+1 (catches f2439->2440, f2479->2480, f2641->2642)
        for t in (s, e + 1):
            if t - 1 not in f_src or t not in f_src or t - 1 not in f_dst or t not in f_dst:
                continue
            rs0, rs1 = f_src[t - 1][y1:y2, x1:x2], f_src[t][y1:y2, x1:x2]
            rd0, rd1 = f_dst[t - 1][y1:y2, x1:x2], f_dst[t][y1:y2, x1:x2]
            s_mad, _ = _max_block_mad(rs0, rs1, block_size)
            d_mad, loc = _max_block_mad(rd0, rd1, block_size)
            if d_mad - s_mad >= boundary_jump_delta:
                flags.append({
                    "kind": "boundary_jump",
                    "frame": t,
                    "span": [s, e],
                    "roi": [x1, y1, x2, y2],
                    "loc": [x1 + loc[0], y1 + loc[1]],
                    "src_block_mad": round(s_mad, 2),
                    "dst_block_mad": round(d_mad, 2),
                    "excess": round(d_mad - s_mad, 2),
                })
        # 2) In-window 3-frame ping-pong reversal detector (catches f1480-1486 & f2480-2485 flicker)
        for t in range(s + 1, e):
            if t - 1 not in f_src or t + 1 not in f_src or t - 1 not in f_dst or t + 1 not in f_dst:
                continue
            a_s = f_src[t - 1][y1:y2, x1:x2].mean(axis=2)
            b_s = f_src[t][y1:y2, x1:x2].mean(axis=2)
            c_s = f_src[t + 1][y1:y2, x1:x2].mean(axis=2)
            a_d = f_dst[t - 1][y1:y2, x1:x2].mean(axis=2)
            b_d = f_dst[t][y1:y2, x1:x2].mean(axis=2)
            c_d = f_dst[t + 1][y1:y2, x1:x2].mean(axis=2)
            h, w = b_d.shape
            k = (min(block_size, w), min(block_size, h))
            rev_s = np.where((b_s - a_s) * (c_s - b_s) < 0, np.minimum(np.abs(b_s - a_s), np.abs(c_s - b_s)), 0.0)
            rev_d = np.where((b_d - a_d) * (c_d - b_d) < 0, np.minimum(np.abs(b_d - a_d), np.abs(c_d - b_d)), 0.0)
            ms = float(cv2.blur(rev_s.astype(np.float32), k).max())
            md = float(cv2.blur(rev_d.astype(np.float32), k).max())
            if md - ms >= pingpong_delta:
                flags.append({
                    "kind": "pingpong_flicker",
                    "frame": t,
                    "span": [s, e],
                    "roi": [x1, y1, x2, y2],
                    "src_reversal": round(ms, 2),
                    "dst_reversal": round(md, 2),
                    "excess": round(md - ms, 2),
                })
    return {"passed": not flags, "checked_spans": len(spans), "flags": flags}


def gate_encoded(src: Path, dst: Path, info, *, check_audio: bool = True) -> dict:
    structure = gate_structure(src, dst, info)
    grid = audit_encoded_video(dst)
    exact = probe_video(dst)
    structure["dimensions_fps_ok"] = (info.width, info.height) == (exact.width, exact.height) and abs(
        info.fps - exact.fps
    ) < 0.001
    structure["passed"] &= structure["dimensions_fps_ok"]
    audio = verify_audio_exact(src, dst) if check_audio else {"exact_match": True, "skipped": True}
    if check_audio and not audio["exact_match"]:
        structure["passed"] = False
    return {
        "g0_structure": structure,
        "audio_exact": audio,
        "size": file_size_summary(dst),
        "grid_review": grid,
        "output_sha256": fingerprint(dst),
    }


def verify_delivery(
    src: Path,
    dst: Path,
    out_dir: Path,
    *,
    plan: list[dict] | None = None,
    ocr_step: int = 3,
) -> dict:
    """Astra-grade fail-closed acceptance bundle: G0 + full ADTS audio + OCR(+pos ctrl) + seam/flicker + true 1:1 strips."""
    src, dst, out_dir = Path(src).resolve(), Path(dst).resolve(), Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    info = probe_video(src)
    rep: dict = {"input": str(src), "output": str(dst), "input_sha256": fingerprint(src)}
    rep.update(gate_encoded(src, dst, info, check_audio=True))
    rep["g3_ocr"] = gate_ocr(dst, info, out_dir / "g3_ocr_hits.jpg", step=ocr_step)
    rep["seam_audit"] = audit_temporal_seams(src, dst, info, plan or [])
    strips = []
    total_frames = int(rep["g0_structure"].get("frames_out") or 0)
    for idx, entry in enumerate((plan or [])[:12]):
        s, e = int(entry["start"]), int(entry["end"])
        bx = entry.get("box", [0, 0, info.width, info.height])
        pad = 24
        box = (max(0, int(bx[0]) - pad), max(0, int(bx[1]) - pad), min(info.width, int(bx[2]) + pad), min(info.height, int(bx[3]) + pad))
        end_cap = (total_frames - 1) if total_frames > 0 else e + 1
        frames = sorted({max(0, s - 1), s, min(e, s + (e - s) // 2), e, min(end_cap, e + 1)})
        strips.append(export_native_1to1_strip(src, dst, info, frames, box, out_dir / f"span_{idx:02d}_{s}_{e}_1to1.jpg"))
    rep["native_1to1_strips"] = strips
    ok = (
        rep["g0_structure"]["passed"]
        and rep["audio_exact"]["exact_match"]
        and rep["g3_ocr"]["passed"]
        and rep["seam_audit"]["passed"]
    )
    rep["verdict"] = "PASS" if ok else "FAIL"
    rep["note"] = (
        "Automated gates passed. Visually inspect native_1to1_strips and grid_review candidates before shipping."
        if ok
        else "One or more hard gates failed — DO NOT overwrite masters or publish."
    )
    write_report(out_dir / "delivery_audit.json", rep)
    return rep


def render_plan(src, dst, work, plan, transform=None, *, crf=15):
    """Apply a reviewed shot manifest. A plan is not proof that all brands were found."""
    src, dst, work = map(lambda p: Path(p).resolve(), (src, dst, work))
    validate_paths(src, dst)
    info = probe_video(src)
    validate_source(src, info)
    if not isinstance(plan, list) or (not plan and transform is None):
        raise ValueError("Expected a non-empty list of shot-local repairs")
    start = time.monotonic()
    plates = Plates(src, plan, work / "plates")
    try:

        def render(t, frame):
            frame = plates.apply(t, frame)
            return transform(t, frame) if transform else frame

        final_encode(src, src, dst, info, crf=crf, preset="fast", transform=render)
    finally:
        plates.close()
    rep = {
        "mode": "shot_plan",
        "input_sha256": fingerprint(src),
        "output": str(dst),
        "plan": plan,
        "anchors_created": plates.generated,
        "cache_hits": plates.hits,
        "donor_rejected": plates.rejected,
        "render_s": round(time.monotonic() - start, 2),
    }
    rep.update(gate_encoded(src, dst, info))
    rep["seam_audit"] = audit_temporal_seams(src, dst, info, plan)
    rep["verdict"] = (
        "REVIEW"
        if rep["g0_structure"]["passed"]
        and rep["audio_exact"]["exact_match"]
        and rep["grid_review"]["decode_complete"]
        and rep["seam_audit"]["passed"]
        and not plates.rejected
        else "FAIL"
    )
    rep["reason"] = "Shot plans require playback review. No brand template was supplied."
    rep["elapsed_s"] = round(time.monotonic() - start, 2)
    write_report(work / "plan_report.json", rep)
    return rep
