"""Token-lean pre-flight tool: reject HDR / low-bitrate sources and extract clean SDR spans."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cinetoken.project import Project


def _probe_stream(path: Path) -> dict:
    """Return resolution, kbps bitrate, and SDR/HDR color tags via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,bit_rate,color_space,color_transfer,color_primaries",
        "-of", "json", str(path),
    ]
    data = json.loads(subprocess.check_output(cmd, text=True))
    st = (data.get("streams") or [{}])[0]
    return {
        "w": int(st.get("width") or 0),
        "h": int(st.get("height") or 0),
        "kbps": round(int(st.get("bit_rate") or 0) / 1000),
        "cs": st.get("color_space") or "",
        "trc": st.get("color_transfer") or "",
        "pri": st.get("color_primaries") or "",
    }


def _has_sub_band(frame_bgr: np.ndarray) -> bool:
    """Fast check for burned-in white/grey subtitles in lower 24%."""
    h, w, _ = frame_bgr.shape
    roi = frame_bgr[int(h * 0.74) : int(h * 0.98), int(w * 0.12) : int(w * 0.88)]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    bright = (gray > 138).astype(np.uint8)
    edges = cv2.Canny(gray, 85, 195)
    bright_edges = int(np.logical_and(edges > 0, cv2.dilate(bright, np.ones((3, 3), np.uint8)) > 0).sum())
    text_rows = int(((edges > 0).sum(axis=1) > 22).sum())
    return (bright_edges > 90) or (text_rows >= 7 and bright_edges > 55)


def _scan_clean_spans(path: Path) -> list[list[float]]:
    """Scan approved SDR video at 0.35s steps for >=4.5s subtitle-free, single-shot continuous windows."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
    step = max(1, int(round(fps * 0.35)))
    spans: list[list[float]] = []
    cur: float | None = None
    prev_small: np.ndarray | None = None
    f_idx = 0

    def flush(end_t: float) -> None:
        if cur is not None and (end_t - cur) >= 4.5:
            spans.append([round(cur + 0.35, 1), round(end_t - 0.35, 1)])

    while cap.grab():
        if f_idx % step != 0:
            f_idx += 1
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        t = f_idx / fps
        f_idx += 1
        if t < 0.8 or t > dur - 1.0:
            continue
        small = cv2.resize(frame, (160, 90)).astype(np.float32)
        luma = float(small.mean())
        mad = float(np.abs(small - prev_small).mean()) if prev_small is not None else 0.0
        prev_small = small
        if _has_sub_band(frame) or luma < 6.0 or luma > 225.0:
            flush(t - 0.35)
            cur = None
        elif mad > 15.0:
            flush(t - 0.35)
            cur = float(t)
        elif cur is None:
            cur = float(t)
    flush(dur - 1.0)
    cap.release()
    return spans


def _build_sheet(picks: list[tuple[str, Path, float]], out_jpg: Path) -> None:
    """Write a compact 12-tile preview sheet for newly scanned approved SDR clips."""
    if not picks:
        return
    tw, th, pad, hdr, cols = 440, 248, 10, 26, 4
    rows = (len(picks) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (th + hdr) + (rows + 1) * pad), (12, 13, 16))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, path, tc) in enumerate(picks[:12]):
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(tc * (cap.get(cv2.CAP_PROP_FPS) or 24.0)))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            continue
        r, c = divmod(idx, cols)
        x0, y0 = pad + c * (tw + pad), pad + r * (th + hdr + pad)
        draw.text((x0 + 4, y0 + 5), label, fill=(226, 180, 94))
        sheet.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((tw, th), Image.Resampling.LANCZOS), (x0, y0 + hdr))
    sheet.save(out_jpg)


def _collect_picks(mid: str, path: Path, spans: list[list[float]], picks: list[tuple[str, Path, float]]) -> None:
    """Append clean scout picks up to 12 tiles."""
    for sp in spans[:6]:
        if len(picks) >= 12 or (sp[1] - sp[0]) < 5.5:
            continue
        tc = round(sp[0] + min(3.0, (sp[1] - sp[0]) * 0.4), 1)
        picks.append((f"{mid.replace('f_dune2_', '')}@{tc:.1f} [{sp[0]:.0f}-{sp[1]:.0f}]", path, tc))


def run_preflight(proj_dir: Path, min_kbps: int, out_json: Path, out_jpg: Path, scan_all: bool) -> int:
    ingest = Project(proj_dir).load_ingest()
    summary: dict[str, dict] = {}
    picks: list[tuple[str, Path, float]] = []
    for m in ingest.media:
        if m.kind != "film":
            continue
        st = _probe_stream(Path(m.path))
        is_hdr = ("2084" in st["trc"]) or ("arib" in st["trc"]) or ("2020" in st["cs"]) or ("2020" in st["pri"])
        if is_hdr:
            status, spans = "REJECT_HDR", []
        elif st["kbps"] < min_kbps:
            status, spans = "LOW_BITRATE", []
        else:
            status = "APPROVED_SDR"
            spans = _scan_clean_spans(Path(m.path)) if (scan_all or "trailer" in m.id or st["kbps"] >= 1000) else []
            _collect_picks(m.id, Path(m.path), spans, picks)
        summary[m.id] = {**st, "status": status, "spans": spans}
        print(f"{m.id:22s} {st['w']}x{st['h']} {st['kbps']:4d}kbps {st['trc'] or 'bt709':9s} -> {status:12s} spans={spans[:4]}")
    out_json.write_text(json.dumps(summary, indent=2))
    _build_sheet(picks, out_jpg)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("proj_dir", type=Path)
    ap.add_argument("--min-kbps", type=int, default=500)
    ap.add_argument("--scan-all", action="store_true")
    ap.add_argument("--out-json", type=Path, default=Path("/tmp/sdr_pack.json"))
    ap.add_argument("--out-jpg", type=Path, default=Path("/tmp/sdr_pack_scout.jpg"))
    args = ap.parse_args()
    return run_preflight(args.proj_dir, args.min_kbps, args.out_json, args.out_jpg, args.scan_all)


if __name__ == "__main__":
    sys.exit(main())
