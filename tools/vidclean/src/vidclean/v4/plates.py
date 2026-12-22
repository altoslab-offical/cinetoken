"""Shot-local keyframe plates for fixed overlays and residual corner texture.

Frame ranges are inclusive, boxes use exclusive right/bottom. Never interpolate
between two shots. Store only the repaired ROI, not a whole frame per timestamp.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def feather(box, width, height, radius=12):
    x, y, r, b = box
    yy, xx = np.indices((b - y, r - x))
    dist = np.full(xx.shape, radius, np.float32)
    for edge, field in ((x, xx), (y, yy), (width - r, r - x - 1 - xx), (height - b, b - y - 1 - yy)):
        if edge:
            np.minimum(dist, field, out=dist)
    t = np.clip(dist / max(radius, 1), 0, 1)
    return (t * t * (3 - 2 * t))[..., None]


def composite(frame, box, patch, weight):
    x, y, r, b = box
    pixels = frame[y:b, x:r]
    pixels[:] = np.rint(pixels + (patch.astype(np.float32) - pixels) * weight).clip(0, 255).astype(np.uint8)


class Plates:
    """Render a bounded list of confirmed, shot-local rectangular overlays.

    Each entry has start, end, box, and optional stride, feather, or donor.
    Donor is a verified clean same-camera frame in the input. Do not feed
    unverified tracks or masks crossing a face to the keyframe route.
    """

    def __init__(self, video, entries, cache, *, runner=None):
        self.video = Path(video)
        self.cache = Path(cache) / fingerprint(self.video)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.capture = cv2.VideoCapture(str(video))
        if not self.capture.isOpened():
            raise ValueError("Cannot read plate source")
        self.width, self.height, n = (
            int(self.capture.get(k))
            for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FRAME_COUNT)
        )
        self.entries, self.runner = [], runner
        self.generated = self.hits = 0
        self.recent = {}
        self.rejected = []
        for item in entries:
            a, b = item["start"], item["end"]
            x, y, r, d = box = tuple(item["box"])
            step = item.get("stride", 12)
            donor = item.get("donor")
            if not (
                0 <= a <= b < n
                and 0 <= x < r <= self.width
                and 0 <= y < d <= self.height
                and 1 <= step <= 120
                and (donor is None or 0 <= donor < n)
            ):
                raise ValueError(f"Invalid frame range or box: {item}")
            if not all(type(v) is int for v in (a, b, x, y, r, d, step)) or (
                donor is not None and type(donor) is not int
            ):
                raise ValueError("Integer coordinates and indices required")
            radius = item.get("feather", 12)
            if type(radius) is not int or radius < 1:
                raise ValueError("Positive integer feather required")
            alpha = feather(box, self.width, self.height, radius)
            border = (alpha[:, :, 0] < 0.12) if donor is not None else None
            if "protect" in item:
                # A polygon in source coordinates. Keep its interior unchanged
                # and feather the transition only on the repair side.
                poly = np.asarray(item["protect"])
                if (
                    poly.ndim != 2
                    or poly.shape[1] != 2
                    or len(poly) < 3
                    or poly.dtype.kind not in "iu"
                    or np.any(poly < 0)
                    or np.any(poly >= [self.width, self.height])
                ):
                    raise ValueError("Invalid protection polygon")
                mask = np.ones(alpha.shape[:2], np.uint8)
                cv2.fillPoly(mask, [poly.astype(np.int32) - np.int32([x, y])], 0)
                dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
                k = np.minimum(dist / radius, 1)
                alpha[:, :, 0] *= k * k * (3 - 2 * k)
            self.entries.append((a, b, box, step, donor, alpha, border))

    def close(self):
        self.capture.release()

    def _anchor(self, index, box, donor):
        key = (index, box, donor is not None)
        if key in self.recent:
            return self.recent[key]
        name = hashlib.sha256(repr(("plate-v2", key)).encode()).hexdigest()
        dst = self.cache / (name + ".png")
        x, y, r, b = box
        patch = cv2.imread(str(dst)) if dst.exists() else None
        if patch is None or patch.shape != (b - y, r - x, 3):
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = self.capture.read()
            if not ok or int(self.capture.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
                raise RuntimeError(f"Cannot seek to frame {index}")
            if donor is not None:
                patch = frame[y:b, x:r].copy()
            else:
                if self.runner is None:
                    from vidclean.engines.roi_inpaint import _LamaRunner

                    self.runner = _LamaRunner()
                left, top = max(0, x - 170), max(0, y - 234)
                crop = frame[top : b + 234, left : r + 170].copy()
                mask = np.zeros(crop.shape[:2], np.uint8)
                mask[y - top : b - top, x - left : r - left] = 255
                filled = self.runner.inpaint_chunk([crop], mask)[0]
                patch = filled[y - top : b - top, x - left : r - left].copy()
            tmp = dst.with_suffix(f".{os.getpid()}.tmp.png")
            if not cv2.imwrite(str(tmp), patch):
                raise OSError(tmp)
            tmp.replace(dst)
            self.generated += 1
        else:
            self.hits += 1
        if len(self.recent) >= 8:
            self.recent.pop(next(iter(self.recent)))
        self.recent[key] = patch
        return patch

    def prepare(self):
        for start, end, box, step, donor, _, _ in self.entries:
            for idx in [donor] if donor is not None else [*range(start, end, step), end]:
                self._anchor(idx, box, donor)

    def apply(self, t, frame):
        for start, end, box, step, donor, alpha, border in self.entries:
            if t < start or t > end:
                continue
            if donor is not None:
                patch = self._anchor(donor, box, donor)
                x, y, r, b = box
                delta = frame[y:b, x:r].astype(np.float32) - patch
                ring = delta[border]
                if not len(ring) or np.median(np.abs(ring)) > 6 or np.percentile(np.abs(ring), 95) > 22:
                    self.rejected.append(t)
                    continue
                patch = patch + np.median(ring, axis=0)
            else:
                lo = start + (t - start) // step * step
                hi = min(lo + step, end)
                f = (t - lo) / max(1, hi - lo)
                patch = cv2.addWeighted(self._anchor(lo, box, None), 1 - f, self._anchor(hi, box, None), f, 0)
            composite(frame, box, patch, alpha)
        return frame
