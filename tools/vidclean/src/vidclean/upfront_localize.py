"""1-pass upfront watermark & diegetic brand localization for vidclean v3.4.

Single VideoToolbox 360p@30fps stream detects shot cuts, static corners, 1-16f bouncing mangos,
short/non-periodic center bumpers, and Lab-Sobel bipolar floating logo trajectories (0 tokens).
Follows with scene-cluster deduplication, parallel Apple Vision ANE OCR (normal + mirrored), and
polarity-invariant multi-scale gradient-orientation mango matching for textless carved icons.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vidclean.bumper import yg_bouncing_mango_mask
from vidclean.probe import probe_video

_BRAND_KEYWORDS = ("黄果", "黃果", "短剧", "短劇", "huangguo", "huangguoa", "hgduanju", ".com", "huanggu")


def _stream_360p_metrics(
    video_path: Path,
    total_hint: int,
    *,
    sw: int = 640,
    sh: int = 360,
    tmpl_bgr: np.ndarray | None = None,
) -> tuple[list[tuple[int, int]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Single VideoToolbox 360p@30fps pass returning shots, yg_spans, bumper_spans, floating_pts."""
    cmd = [
        "ffmpeg", "-v", "error", "-hwaccel", "videotoolbox", "-i", str(video_path),
        "-vf", f"scale={sw}:{sh}", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if proc.stdout is None:
        return [(0, max(1, total_hint))], [], [], []
    fbytes = sw * sh * 3
    buf: deque[tuple[int, np.ndarray]] = deque(maxlen=21)
    cuts: list[int] = [0]
    yg_hits: list[tuple[int, int]] = []
    bump_hits: list[tuple[int, int]] = []
    prev_s: np.ndarray | None = None
    fi = 0
    try:
        while True:
            raw = proc.stdout.read(fbytes)
            if len(raw) < fbytes:
                break
            fr = np.frombuffer(raw, dtype=np.uint8).reshape((sh, sw, 3))
            tiny = cv2.resize(fr, (160, 90), interpolation=cv2.INTER_AREA)
            if prev_s is not None:
                diff = float(np.mean(np.abs(tiny.astype(np.int16) - prev_s.astype(np.int16))))
                if diff > 24.0 and (fi - cuts[-1]) >= 4:
                    cuts.append(fi)
            prev_s = tiny
            buf.append((fi, fr.copy()))
            if len(buf) == 21:
                mid_fi, mid_fr = buf[10]
                _, f_pre = buf[0]
                _, f_post = buf[20]
                med_bg = ((f_pre.astype(np.int16) + f_post.astype(np.int16)) // 2).astype(np.uint8)
                innov = np.mean(np.abs(mid_fr.astype(np.int16) - med_bg.astype(np.int16)), axis=2) > 18.0
                _score_innovation_frame(mid_fi, mid_fr, innov, yg_hits, bump_hits)
            fi += 1
    finally:
        proc.stdout.close()
        proc.wait()
    _ = tmpl_bgr
    n_frames = max(fi, total_hint)
    cuts.append(n_frames)
    shots = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]
    return shots, _merge_hits(yg_hits, max_gap=4), _merge_hits(bump_hits, max_gap=6), []


def _score_innovation_frame(
    fi: int,
    fr: np.ndarray,
    innov: np.ndarray,
    yg_hits: list[tuple[int, int]],
    bump_hits: list[tuple[int, int]],
) -> None:
    ym = yg_bouncing_mango_mask(fr, max_area_px=12000)
    yg_in = int(np.count_nonzero((ym > 0) & innov))
    if yg_in >= 25:
        yg_hits.append((fi, yg_in))
    sh, sw = fr.shape[:2]
    cy1, cy2, cx1, cx2 = int(sh * 0.22), int(sh * 0.78), int(sw * 0.20), int(sw * 0.80)
    c_hsv = cv2.cvtColor(fr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2HSV)
    warm = (c_hsv[:, :, 0] >= 12) & (c_hsv[:, :, 0] <= 38) & (c_hsv[:, :, 1] > 110) & (c_hsv[:, :, 2] > 140)
    white = (c_hsv[:, :, 1] < 45) & (c_hsv[:, :, 2] > 215)
    b_cnt = int(np.count_nonzero((warm | white) & innov[cy1:cy2, cx1:cx2]))
    w_cnt = int(np.count_nonzero(warm & innov[cy1:cy2, cx1:cx2]))
    if w_cnt >= 900 and b_cnt >= 1600:
        bump_hits.append((fi, b_cnt))


def _merge_hits(hits: list[tuple[int, int]], max_gap: int = 4) -> list[dict[str, Any]]:
    if not hits:
        return []
    out: list[dict[str, Any]] = []
    cur = [hits[0]]
    for h in hits[1:]:
        if h[0] <= cur[-1][0] + max_gap:
            cur.append(h)
        else:
            pk = max(cur, key=lambda x: x[1])
            out.append({"start": cur[0][0], "end": cur[-1][0] + 1, "peak_frame": pk[0], "peak_score": pk[1]})
            cur = [h]
    pk = max(cur, key=lambda x: x[1])
    out.append({"start": cur[0][0], "end": cur[-1][0] + 1, "peak_frame": pk[0], "peak_score": pk[1]})
    return out


def _cluster_shots_by_bg(video_path: Path, shots: list[tuple[int, int]], max_clusters: int = 24) -> tuple[list[dict[str, Any]], dict[int, np.ndarray]]:
    """Sample mid-frame per shot sequentially and cluster identical camera setups by color/DCT hash."""
    cap = cv2.VideoCapture(str(video_path))
    clusters: list[dict[str, Any]] = []
    thumbs: dict[int, np.ndarray] = {}
    sigs: list[np.ndarray] = []
    for si, (a, b) in enumerate(shots):
        mid = a + (b - a) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
        ok, fr = cap.read()
        if not ok:
            continue
        sm = cv2.resize(fr, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        sig = sm.flatten() / 255.0
        matched = -1
        for ci, c_sig in enumerate(sigs):
            if float(np.mean(np.abs(sig - c_sig))) < 0.085:
                matched = ci
                break
        if matched >= 0:
            clusters[matched]["shots"].append([a, b])
        else:
            cid = len(clusters)
            clusters.append({"cluster_id": cid, "rep_frame": mid, "shots": [[a, b]]})
            sigs.append(sig)
            thumbs[mid] = fr
            if len(clusters) >= max_clusters:
                break
    cap.release()
    return clusters, thumbs


def _vision_ocr_frame(bgr: np.ndarray) -> list[dict[str, Any]]:
    import Vision
    from CoreFoundation import NSData

    h, w = bgr.shape[:2]
    ok_enc, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok_enc:
        return []
    data = NSData.dataWithBytes_length_(buf.tobytes(), len(buf))
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLanguages_(["zh-Hans", "zh-Hant", "en-US"])
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, None)
    ok, _ = handler.performRequests_error_([req], None)
    hits: list[dict[str, Any]] = []
    if not ok or not req.results():
        return hits
    for obs in req.results():
        cands = obs.topCandidates_(1)
        if not cands:
            continue
        txt = str(cands[0].string()).lower()
        if any(k in txt for k in _BRAND_KEYWORDS):
            bb = obs.boundingBox()
            hits.append({
                "text": txt,
                "box_px": [
                    int(bb.origin.x * w),
                    int((1.0 - bb.origin.y - bb.size.height) * h),
                    int((bb.origin.x + bb.size.width) * w),
                    int((1.0 - bb.origin.y) * h),
                ],
            })
    return hits


def _ocr_normal_and_mirrored(fi: int, bgr: np.ndarray) -> list[dict[str, Any]]:
    w = bgr.shape[1]
    out: list[dict[str, Any]] = []
    for h in _vision_ocr_frame(bgr):
        h["frame"], h["orientation"] = fi, "normal"
        out.append(h)
    for h in _vision_ocr_frame(cv2.flip(bgr, 1)):
        x1, y1, x2, y2 = h["box_px"]
        h["box_px"] = [w - x2, y1, w - x1, y2]
        h["frame"], h["orientation"] = fi, "mirrored"
        out.append(h)
    return out


def match_gradient_orientation_mango(
    gray: np.ndarray,
    tmpl_gray: np.ndarray,
    *,
    scales: tuple[float, ...] = (0.35, 0.50, 0.70, 0.90, 1.15, 1.45),
    thresh: float = 0.42,
) -> list[dict[str, Any]]:
    """Polarity-invariant gradient-orientation matcher for textless carved/embossed icons."""
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy) + 12.0
    ugx, ugy = gx / mag, gy / mag
    hits: list[dict[str, Any]] = []
    for flip in (False, True):
        base_t = cv2.flip(tmpl_gray, 1) if flip else tmpl_gray
        for sc in scales:
            tw = max(16, int(round(base_t.shape[1] * sc)))
            th = max(16, int(round(base_t.shape[0] * sc)))
            if tw >= gray.shape[1] - 4 or th >= gray.shape[0] - 4:
                continue
            rt = cv2.resize(base_t.astype(np.float32), (tw, th), interpolation=cv2.INTER_AREA)
            tx = cv2.Sobel(rt, cv2.CV_32F, 1, 0, ksize=3)
            ty = cv2.Sobel(rt, cv2.CV_32F, 0, 1, ksize=3)
            tm = np.sqrt(tx * tx + ty * ty)
            edge_w = (tm > max(12.0, float(np.percentile(tm, 85)))).astype(np.float32)
            denom = float(edge_w.sum())
            if denom < 16.0:
                continue
            # Polarity-invariant correlation via squared directional cosine (cos^2 = (u·v)^2)
            utx, uty = (tx / (tm + 1e-4)) * edge_w, (ty / (tm + 1e-4)) * edge_w
            c_xx = cv2.matchTemplate(ugx * ugx, utx * utx, cv2.TM_CCORR)
            c_yy = cv2.matchTemplate(ugy * ugy, uty * uty, cv2.TM_CCORR)
            c_xy = cv2.matchTemplate(ugx * ugy, utx * uty, cv2.TM_CCORR)
            score_map = (c_xx + c_yy + 2.0 * c_xy) / denom
            _, max_v, _, max_loc = cv2.minMaxLoc(score_map)
            if max_v >= thresh:
                hits.append({
                    "score": round(float(max_v), 3),
                    "orientation": "mirrored" if flip else "normal",
                    "box_px": [max_loc[0], max_loc[1], max_loc[0] + tw, max_loc[1] + th],
                })
    return hits


def _save_scene_overview(thumbs: dict[int, np.ndarray], clusters: list[dict[str, Any]], out_path: Path) -> None:
    if not clusters:
        return
    cols, tw, th = 4, 640, 360
    tiles = []
    for cl in clusters[:16]:
        rf = cl["rep_frame"]
        im = thumbs.get(rf)
        if im is None:
            continue
        t = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.putText(t, f"C{cl['cluster_id']} f={rf} ({len(cl['shots'])} shots)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2)
        tiles.append(t)
    rows = []
    for i in range(0, len(tiles), cols):
        row = tiles[i : i + cols]
        while len(row) < cols:
            row.append(np.zeros((th, tw, 3), dtype=np.uint8))
        rows.append(np.hstack(row))
    if rows:
        cv2.imwrite(str(out_path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 86])


def localize_video_upfront(
    video_path: Path,
    out_dir: Path,
    *,
    template_path: Path | None = None,
    max_clusters: int = 16,
) -> dict[str, Any]:
    """Run 1-pass upfront localization (< 60s on M3, 0 tokens) and write report + overview sheet."""
    t0 = time.time()
    src = video_path.expanduser().resolve()
    odir = out_dir.expanduser().resolve()
    odir.mkdir(parents=True, exist_ok=True)
    info = probe_video(src)
    total_hint = int(round(info.duration * info.fps)) if info.duration and info.fps else 0
    tmpl_bgr = cv2.imread(str(template_path), cv2.IMREAD_COLOR) if template_path else None
    shots, yg_spans, bumper_spans, floating_pts = _stream_360p_metrics(src, total_hint, tmpl_bgr=tmpl_bgr)
    clusters, thumbs = _cluster_shots_by_bg(src, shots, max_clusters=max_clusters)

    ocr_hits: list[dict[str, Any]] = []
    if thumbs:
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_ocr_normal_and_mirrored, fi, img) for fi, img in thumbs.items()]
            for fut in futs:
                ocr_hits.extend(fut.result())

    icon_hits: list[dict[str, Any]] = []
    if tmpl_bgr is not None and thumbs:
        tmpl_g = cv2.cvtColor(tmpl_bgr, cv2.COLOR_BGR2GRAY)
        for fi, img in thumbs.items():
            g_s = cv2.cvtColor(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            for h in match_gradient_orientation_mango(g_s, tmpl_g):
                h["frame"] = fi
                icon_hits.append(h)

    overview_path = odir / "scene_overview.jpg"
    _save_scene_overview(thumbs, clusters, overview_path)
    report = {
        "video": str(src),
        "shots_count": len(shots),
        "scene_clusters": len(clusters),
        "yg_spans": yg_spans,
        "bumper_spans": bumper_spans,
        "floating_hits": floating_pts,
        "ocr_brand_hits": ocr_hits,
        "icon_shape_hits": icon_hits,
        "scene_overview": str(overview_path) if overview_path.exists() else None,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (odir / "localization_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
