"""Cheap, explainable post-encode artifact audit.

This is intentionally a warning signal.  It detects persistent regular grid or
checker texture that is common after an inpaint pass, but never declares a
natural scene defective from one frame alone.  A caller can use the returned
``runs`` as review picks or as a conservative hard gate.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def grid_artifact_score(frame: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> dict:
    """Return a grid score and diagnostics for one BGR frame or ROI.

    The score combines edge energy with repeated row/column spacing.  Requiring
    both axes and reporting the raw values makes this suitable for inspection,
    while the caller's run-length policy prevents a single natural edge from
    becoming a failure.
    """
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be HxWx3 BGR")
    h, w = frame.shape[:2]
    if roi is not None:
        x1, y1, x2, y2 = (int(v) for v in roi)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return {"score": 0.0, "grid": False, "roi": [x1, y1, x2, y2]}
        frame = frame[y1:y2, x1:x2]
    # The audit looks for repeated texture over tens of frames.  A bounded
    # thumbnail is enough and keeps this post-encode check cheap on long clips.
    # Keep the original ROI coordinates in the returned diagnostics.
    rh, rw = frame.shape[:2]
    scale = min(1.0, 320.0 / max(rh, rw))
    if scale < 1.0:
        frame = cv2.resize(
            frame, (max(32, round(rw * scale)), max(32, round(rh * scale))), interpolation=cv2.INTER_AREA
        )
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Remove broad illumination so the projections describe repeated texture,
    # not a normal gradient or a single large object boundary.
    smooth = cv2.GaussianBlur(gray, (0, 0), 3.0)
    hp = gray - smooth
    gx = np.abs(np.diff(hp, axis=1)).mean(axis=0)
    gy = np.abs(np.diff(hp, axis=0)).mean(axis=1)

    def axis_score(v: np.ndarray) -> tuple[float, int, float]:
        if len(v) < 20:
            return 0.0, 0, float(v.mean() if len(v) else 0.0)
        e = float(v.mean())
        std = float(v.std())
        if std < 1e-6:
            return 0.0, 0, e
        z = (v - v.mean()) / std
        corrs = []
        # Pixel-level period-2/3/4 compression texture is common in ordinary
        # H.264 footage.  Start at six pixels to avoid treating it as a grid.
        for lag in range(6, min(33, len(z) // 2)):
            a, b = z[lag:], z[:-lag]
            denom = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
            corrs.append(float(np.dot(a, b) / denom) if denom > 1e-9 else 0.0)
        i = int(np.argmax(corrs))
        corr = max(0.0, corrs[i])
        # Edge energy gates out smooth natural walls, and correlation gates out
        # one-off edges.  Both are kept in the diagnostics for tuning.
        return corr * min(1.0, e / 1.0), i + 6, e

    sx, px, ex = axis_score(gx)
    sy, py, ey = axis_score(gy)
    score = float(min(sx, sy))
    # This conservative per-frame result is a candidate only.  audit_video
    # requires persistence across multiple sampled frames.
    return {
        "score": round(score, 4),
        # ROIs are reduced to a bounded thumbnail above.  The corresponding
        # score is lower than the native-resolution score, so keep the same
        # conservative two-axis and edge-energy requirements while using a
        # thumbnail-calibrated threshold.
        "grid": bool(score >= 0.22 and ex >= 1.0 and ey >= 1.0),
        "x_period": px,
        "y_period": py,
        "x_edge": round(ex, 3),
        "y_edge": round(ey, 3),
        "roi": list(roi) if roi is not None else [0, 0, w, h],
    }


def audit_encoded_video(
    video: str | Path,
    *,
    sample_step: int = 3,
    min_score: float = 0.22,
    min_run: int = 3,
    rois: list[tuple[int, int, int, int]] | None = None,
) -> dict:
    """Audit an encoded video without its source or a watermark template.

    Returns sampled frame candidates and persistent runs.  ``passed`` means no
    persistent regular-grid candidate was observed.  This is deliberately
    independent of G4/G5 so it can run after a final encode as a dry audit.
    """
    from vidclean.probe import probe_video
    from vidclean.v4.io import iter_frames

    info = probe_video(Path(video))
    if rois is None:
        # Overlapping corner windows cover common corner-logo layouts at any
        # resolution without assuming a fixed pixel size.
        w, h = info.width, info.height
        cw, ch = max(32, int(round(w * 0.40))), max(32, int(round(h * 0.35)))
        rois = [(0, 0, cw, ch), (w - cw, 0, w, ch), (0, h - ch, cw, h), (w - cw, h - ch, w, h)]
    samples: list[dict] = []
    n_decoded = 0
    for t, frame in iter_frames(Path(video), info):
        n_decoded = max(n_decoded, t + 1)
        if t % max(1, int(sample_step)):
            continue
        for roi in rois:
            d = grid_artifact_score(frame, roi)
            if d["grid"] and d["score"] >= min_score:
                samples.append({"frame": t, **d})
    runs: list[dict] = []
    for roi in rois:
        fs = sorted({x["frame"] for x in samples if x["roi"] == list(roi)})
        if not fs:
            continue
        cur = [fs[0]]
        for f in fs[1:]:
            if f <= cur[-1] + max(1, int(sample_step)):
                cur.append(f)
            else:
                if len(cur) >= min_run:
                    runs.append({"start": cur[0], "end": cur[-1], "count": len(cur), "roi": list(roi)})
                cur = [f]
        if len(cur) >= min_run:
            runs.append({"start": cur[0], "end": cur[-1], "count": len(cur), "roi": list(roi)})
    # An empty or truncated decode is never a PASS.  A one-frame CFR rounding
    # difference is tolerated, while n_decoded remains explicit evidence.
    expected_frames = max(0, int(round(float(info.duration) * float(info.fps))))
    decode_complete = n_decoded > 0 and (expected_frames == 0 or n_decoded + 1 >= expected_frames)
    return {
        "passed": bool(decode_complete and not runs),
        "sample_step": sample_step,
        "min_score": min_score,
        "samples": samples,
        "runs": runs,
        "n_decoded": n_decoded,
        "expected_frames": expected_frames,
        "decode_complete": decode_complete,
    }
