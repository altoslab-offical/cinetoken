"""Cross-platform face boxes (Windows/Linux, or macOS without Swift): OpenCV's YuNet detector.

Same output as `faces.swift` so thumbpick/reframe need no second code path: one JSON line per image,
{"path": ..., "faces": [[x, y, w, h, confidence, quality], ...]}, boxes normalized 0-1, origin top-left.
quality is a frontal-pose proxy from YuNet's landmarks (nose centred between the eyes), scaled by confidence:
cruder than Vision's capture quality (no blur/eyes-open term), so thumbpick still adds its own sharpness score.
Runs as `python -m cinetoken.faces_cv a.jpg ...` in its own process: OpenCV and PyAV must not share one.
Model: face_detection_yunet_2023mar.onnx (opencv_zoo, MIT), fetched by `ct setup`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

MODEL = "face_detection_yunet_2023mar.onnx"


def frontal(row) -> float:
    """1.0 when the nose sits midway between the eyes, 0 at a ~half-profile."""
    rx, lx, nx = row[4], row[6], row[8]
    eye = abs(lx - rx)
    if eye < 1e-6:
        return 0.0
    yaw = abs(nx - (rx + lx) / 2) / eye
    return max(0.0, min(1.0, 1.0 - 2.0 * yaw))


def detect_file(det, path: str) -> list[list[float]]:
    import cv2
    import numpy as np

    data = np.fromfile(path, dtype=np.uint8)  # cv2.imread cannot open non-ASCII paths on Windows
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        return []
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, found = det.detect(img)
    out = []
    for r in [] if found is None else found:
        conf = float(r[14])
        out.append([float(r[0]) / w, float(r[1]) / h, float(r[2]) / w, float(r[3]) / h, conf, round(float(frontal(r)) * conf, 4)])
    return out


def main(argv: list[str]) -> int:
    import cv2

    from .project import home

    model = home() / "models" / MODEL
    if not model.exists():
        print(f"missing {model}: run ct setup", file=sys.stderr)
        return 2
    det = cv2.FaceDetectorYN.create(str(model), "", (320, 320), 0.7, 0.3, 50)
    for p in argv:
        print(json.dumps({"path": p, "faces": detect_file(det, p)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
