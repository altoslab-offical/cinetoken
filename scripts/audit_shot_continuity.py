"""Deterministic continuous-shot continuity auditor and final-render flash/cut detector."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cinetoken import lint
from cinetoken.project import Project

FX_ALLOW_CUTS = {
    "anamorphic_flash", "trailer_slam", "whip_streak",
    "trailer_zoom", "shadow_dissolve", "whip_l", "whip_r", "flash_cut", "glitch_rgb",
    "burn_fade", "match_cut",
}


def _decode_rgb_90p(path: Path, fps: int) -> np.ndarray:
    """Decode video stream to uint8 (N, 90, 160, 3) RGB array at given fps."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vf", f"fps={fps},scale=160:90", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    if not raw:
        return np.empty((0, 90, 160, 3), dtype=np.uint8)
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 90, 160, 3)


def _has_sub_band(rgb: np.ndarray) -> bool:
    """Fast bottom-24% bright burned-in subtitle heuristic."""
    h, w, _ = rgb.shape
    roi = rgb[int(h * 0.74) : int(h * 0.98), int(w * 0.12) : int(w * 0.88)]
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    bright = (gray > 138).astype(np.uint8)
    edges = cv2.Canny(gray, 85, 195)
    bright_edges = int(np.logical_and(edges > 0, cv2.dilate(bright, np.ones((3, 3), np.uint8)) > 0).sum())
    text_rows = int(((edges > 0).sum(axis=1) > 22).sum())
    return (bright_edges > 90) or (text_rows >= 7 and bright_edges > 55)


def _probe_hdr(path: Path) -> bool:
    """Return True if stream carries HDR transfer/primaries metadata."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=color_space,color_transfer,color_primaries",
        "-of", "json", str(path),
    ]
    data = json.loads(subprocess.check_output(cmd, text=True))
    st = (data.get("streams") or [{}])[0]
    tags = f"{st.get('color_space', '')} {st.get('color_transfer', '')} {st.get('color_primaries', '')}".lower()
    return ("2084" in tags) or ("2020" in tags) or ("arib" in tags)


def detect_source_cuts_and_spans(
    path: Path,
    fps: int = 12,
    mad_thresh: float = 14.0,
    dark_luma: float = 6.0,
    flash_luma: float = 225.0,
    pad_s: float = 0.25,
    min_dur: float = 2.0,
) -> tuple[list[tuple[float, str]], list[list[float]]]:
    """Return (events[(t, reason)], clean_spans[[t0, t1, dur]]) at 12fps."""
    arr = _decode_rgb_90p(path, fps).astype(np.float32)
    n = len(arr)
    if n < 2:
        return [], []
    diffs = np.abs(arr[1:] - arr[:-1]).mean(axis=(1, 2, 3))
    luma = arr.mean(axis=(1, 2, 3))
    events: list[tuple[float, str]] = []
    spans: list[list[float]] = []
    start: int | None = None

    def close_span(end_idx: int) -> None:
        if start is None:
            return
        t0 = max(0.5, start / fps + pad_s)
        t1 = min((n - 1) / fps - 0.5, end_idx / fps - pad_s)
        if t1 - t0 >= min_dur:
            spans.append([round(t0, 2), round(t1, 2), round(t1 - t0, 2)])

    for i in range(n):
        is_dark = float(luma[i]) < dark_luma
        is_bright = float(luma[i]) > flash_luma
        is_cut = i > 0 and float(diffs[i - 1]) > mad_thresh
        if is_dark or is_bright:
            close_span(i - 1)
            start = None
            reason = "black" if is_dark else "flash"
            if not events or abs(i / fps - events[-1][0]) > 0.2:
                events.append((round(i / fps, 2), reason))
        elif is_cut:
            close_span(i - 1)
            start = i
            events.append((round(i / fps, 2), f"cut(MAD={diffs[i - 1]:.1f})"))
        elif start is None:
            start = i
    close_span(n - 1)
    return events, spans


def _filter_sub_free_spans(path: Path, spans: list[list[float]], min_dur: float) -> list[list[float]]:
    """Sequentially scan bottom subtitle band at 3fps 640x360 and split spans on burned-in subtitles."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", "fps=3,scale=640:360", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.check_output(cmd)
    if not raw:
        return spans
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 360, 640, 3)
    dirty = [_has_sub_band(arr[i]) for i in range(len(arr))]
    clean: list[list[float]] = []
    for t0, t1, _ in spans:
        cur: float | None = None
        i0, i1 = max(0, int(t0 * 3)), min(len(dirty) - 1, int(np.ceil(t1 * 3)))
        for idx in range(i0, i1 + 1):
            t = max(t0, min(t1, idx / 3.0))
            if dirty[idx]:
                if cur is not None and (t - 0.35 - cur) >= min_dur:
                    clean.append([round(cur + 0.25, 2), round(t - 0.35, 2), round(t - 0.60 - cur, 2)])
                cur = None
            elif cur is None:
                cur = t
        if cur is not None and (t1 - cur) >= min_dur:
            clean.append([round(cur + 0.25, 2), round(t1, 2), round(t1 - cur - 0.25, 2)])
    return [s for s in clean if s[2] >= min_dur]


def _write_span_sheet(picks: list[tuple[str, Path, float]], out_jpg: Path) -> None:
    """Write a labeled contact sheet of clean single-shot spans for visual verification."""
    if not picks:
        return
    tw, th, pad, hdr, cols = 384, 216, 8, 24, 5
    rows = (len(picks) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (th + hdr) + (rows + 1) * pad), (12, 13, 16))
    draw = ImageDraw.Draw(sheet)
    caps: dict[str, cv2.VideoCapture] = {}
    for idx, (label, path, tc) in enumerate(picks):
        cap = caps.setdefault(str(path), cv2.VideoCapture(str(path)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(tc * (cap.get(cv2.CAP_PROP_FPS) or 24.0)))
        ok, bgr = cap.read()
        if not ok:
            continue
        r, c = divmod(idx, cols)
        x0, y0 = pad + c * (tw + pad), pad + r * (th + hdr + pad)
        draw.text((x0 + 4, y0 + 4), label, fill=(230, 190, 96))
        sheet.paste(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).resize((tw, th), Image.Resampling.LANCZOS), (x0, y0 + hdr))
    for cap in caps.values():
        cap.release()
    sheet.save(out_jpg, quality=90)


def cmd_dump_clean(proj_dir: Path, media_filter: set[str], min_dur: float, out_json: Path, out_jpg: Path) -> int:
    """Export continuous subtitle-free single-shot spans and a visual scout contact sheet."""
    ingest = Project(proj_dir).load_ingest()
    out: dict[str, dict] = {}
    picks: list[tuple[str, Path, float]] = []
    for m in ingest.media:
        if m.kind != "film" or (media_filter and m.id not in media_filter):
            continue
        path = Path(m.path) if Path(m.path).is_absolute() else proj_dir / m.path
        if _probe_hdr(path):
            print(f"{m.id:22s} SKIP_HDR")
            continue
        _, spans = detect_source_cuts_and_spans(path, min_dur=min_dur)
        clean = _filter_sub_free_spans(path, spans, min_dur=min_dur)
        clean_sorted = sorted(clean, key=lambda x: -x[2])
        out[m.id] = {"path": str(path), "count": len(clean_sorted), "spans": clean_sorted}
        print(f"{m.id:22s} continuous_sub_free>={min_dur}s: {len(clean_sorted)} top={clean_sorted[:5]}")
        for s0, s1, sdur in clean_sorted[:14]:
            if sdur >= 3.2 and len(picks) < 45:
                mid = round((s0 + s1) / 2.0, 1)
                picks.append((f"{m.id.replace('f_dune2_', '')}@{s0:.1f} ({sdur:.1f}s)", path, mid))
    out_json.write_text(json.dumps(out, indent=2))
    _write_span_sheet(picks, out_jpg)
    print(f"Wrote {out_json} and {out_jpg} ({len(picks)} tiles)")
    return 0


def cmd_audit_cine(proj_dir: Path, cine_path: Path) -> int:
    """Verify no moving film row in .cine crosses an internal cut or black dip."""
    ingest = Project(proj_dir).load_ingest()
    edit, tl, _ = lint.lint_text(cine_path.read_text(), ingest)
    if tl is None or edit is None:
        print("ERROR: timeline failed to compile")
        return 1
    by_id = ingest.media_by_id()
    cache_events: dict[str, list[tuple[float, str]]] = {}
    bad: list[str] = []

    for i, shot in enumerate(edit.shots):
        mid = tl.shot_media[i]
        m = by_id.get(mid)
        if not m or m.kind != "film" or shot.vis.still:
            continue
        path = Path(m.path) if Path(m.path).is_absolute() else proj_dir / m.path
        if mid not in cache_events:
            cache_events[mid], _ = detect_source_cuts_and_spans(path)
        dur = tl.shot_dur(i)
        src_in = shot.vis.in_s or 0.0
        if shot.cut.kind == "l":
            extra_pre = abs(shot.cut.offset) + 0.10
        elif shot.cut.kind not in ("hard", "j", "smash"):
            extra_pre = shot.cut.dur / 2.0 + 0.10
        else:
            extra_pre = 0.10
        nxt = edit.shots[i + 1] if i + 1 < len(edit.shots) else None
        if nxt and nxt.cut.kind == "j":
            extra_post = abs(nxt.cut.offset) + 0.10
        elif nxt and nxt.cut.kind not in ("hard", "l", "smash"):
            extra_post = nxt.cut.dur / 2.0 + 0.10
        else:
            extra_post = 0.10
        w0 = max(0.0, src_in - extra_pre)
        w1 = min(m.dur, src_in + dur + extra_post)
        hits = [(round(t - src_in, 2), reason) for t, reason in cache_events[mid] if w0 <= t <= w1]
        if hits:
            f0, f1 = tl.shot_frames[i]
            bad.append(
                f"r{shot.row:02d} [{f0/tl.fps:5.2f}..{f1/tl.fps:5.2f}] dur={dur:.2f}s {mid}@{src_in:.2f} -> {hits}"
            )

    if bad:
        print(f"FAIL: {len(bad)} film row(s) cross internal source cuts or dark/flash frames:\n  " + "\n  ".join(bad))
        return 1
    print(f"PASS: 0 internal cuts or dark/flash frames across all {len(edit.shots)} rows in {cine_path.name}")
    return 0


def _collect_planned_windows(edit, tl) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    """Build tolerance windows around planned shot cuts plus intentional FX/bumper ranges."""
    cut_windows: list[tuple[int, int]] = []
    fx_frames: set[int] = set()
    bumper_frames: set[int] = set()
    fps = tl.fps
    for i, shot in enumerate(edit.shots):
        f0, f1 = tl.shot_frames[i]
        pad = 14 if (shot.cut.kind in FX_ALLOW_CUTS or (i + 1 < len(edit.shots) and edit.shots[i + 1].cut.kind in FX_ALLOW_CUTS)) else 10
        cut_windows.append((max(0, f0 - pad), f0 + pad))
        cut_windows.append((max(0, f1 - pad), f1 + pad))
        if shot.cut.kind in FX_ALLOW_CUTS or shot.cut.kind in ("dip_black", "dip_white", "luma_fade"):
            fx_frames.update(range(max(0, f0 - 10), f0 + 18))
        mid = tl.shot_media[i]
        if not mid.startswith("f_") or (shot.mg and shot.mg.type in ("chapter_card", "end_screen", "quote_card")):
            bumper_frames.update(range(f0, f1 + 1))
    return cut_windows, fx_frames, bumper_frames


def cmd_audit_video(proj_dir: Path, mp4_path: Path, cine_path: Path) -> int:
    """Scan full rendered MP4 at 24fps for unplanned mid-shot cuts, dark dips, or flash islands."""
    ingest = Project(proj_dir).load_ingest()
    edit, tl, _ = lint.lint_text(cine_path.read_text(), ingest)
    if tl is None or edit is None:
        print("ERROR: timeline failed to compile")
        return 1
    cut_windows, fx_frames, bumper_frames = _collect_planned_windows(edit, tl)
    arr = _decode_rgb_90p(mp4_path, tl.fps).astype(np.float32)
    n = len(arr)
    diffs = np.abs(arr[1:] - arr[:-1]).mean(axis=(1, 2, 3))
    luma = arr.mean(axis=(1, 2, 3))

    cuts = [i + 1 for i, d in enumerate(diffs) if float(d) > 20.0]
    bursts: list[list[int]] = []
    for f in cuts:
        if not bursts or f - bursts[-1][1] > 2:
            bursts.append([f, f])
        else:
            bursts[-1][1] = f

    def is_planned(frame_idx: int) -> bool:
        return any(a <= frame_idx <= b for a, b in cut_windows) or (frame_idx in bumper_frames)

    def own_row(frame_idx: int) -> str:
        for si, (f0, f1) in enumerate(tl.shot_frames):
            if f0 <= frame_idx < f1:
                sh = edit.shots[si]
                return f"r{sh.row:02d} [{f0/tl.fps:.2f}..{f1/tl.fps:.2f}] {tl.shot_media[si]}@{sh.vis.in_s or 0:.2f}"
        return "?"

    unplanned: list[str] = []
    for b0, b1 in bursts:
        if not (is_planned(b0) or is_planned(b1) or b0 in fx_frames):
            unplanned.append(f"t={b0/tl.fps:6.2f}s MAD={diffs[b0-1]:.1f} in {own_row(b0)}")

    flashes: list[str] = []
    for idx in range(len(bursts) - 1):
        gap = bursts[idx + 1][0] - bursts[idx][1]
        mid_f = (bursts[idx][1] + bursts[idx + 1][0]) // 2
        if 1 <= gap <= 16 and mid_f not in fx_frames and mid_f not in bumper_frames:
            flashes.append(f"t={bursts[idx][0]/tl.fps:6.2f}s..{bursts[idx+1][1]/tl.fps:6.2f}s ({gap}f) in {own_row(mid_f)}")

    dark_dips: list[str] = []
    in_dark = False
    for f in range(n):
        if f in bumper_frames or f in fx_frames:
            in_dark = False
            continue
        if float(luma[f]) < 5.5 and not in_dark:
            in_dark = True
            dark_dips.append(f"t={f/tl.fps:6.2f}s luma={luma[f]:.1f} in {own_row(f)}")
        elif float(luma[f]) >= 6.5:
            in_dark = False

    if unplanned or flashes or dark_dips:
        print(f"FAIL audit-video ({mp4_path.name}, {n}f): unplanned={len(unplanned)} flashes={len(flashes)} dark_dips={len(dark_dips)}")
        for tag, items in (("UNPLANNED_CUT", unplanned), ("FLASH_ISLAND", flashes), ("DARK_DIP", dark_dips)):
            for it in items:
                print(f"  {tag}: {it}")
        return 1
    print(f"PASS audit-video: 0 unplanned cuts, 0 flash islands, 0 dark dips across all {n} frames")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proj-dir", type=Path, default=None)
    ap.add_argument("--dump-clean", type=Path, default=None)
    ap.add_argument("--media", type=str, default="")
    ap.add_argument("--min-dur", type=float, default=2.0)
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/clean_spans.json"))
    ap.add_argument("--out-jpg", type=Path, default=Path("/tmp/clean_spans.jpg"))
    ap.add_argument("--audit-cine", type=Path, default=None)
    ap.add_argument("--audit-video", nargs=2, metavar=("MP4", "CINE"), default=None)
    args = ap.parse_args()

    if args.dump_clean:
        mset = {x.strip() for x in args.media.split(",") if x.strip()}
        return cmd_dump_clean(args.dump_clean, mset, args.min_dur, args.out_json, args.out_jpg)
    if args.audit_cine:
        pdir = args.proj_dir or args.audit_cine.resolve().parent
        return cmd_audit_cine(pdir, args.audit_cine)
    if args.audit_video:
        mp4_p, cine_p = Path(args.audit_video[0]), Path(args.audit_video[1])
        pdir = args.proj_dir or cine_p.resolve().parent
        return cmd_audit_video(pdir, mp4_p, cine_p)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
