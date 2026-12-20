"""Gemini Flash semantic watermark detection, contact-sheet shot discovery, and structured anchors."""

from __future__ import annotations

import base64
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

HUANGGUO_BRAND_DESC = (
    "Huangguo short-drama brand watermarks and placements: "
    "'黄果短剧' / '黃果短劇' / 'huangguoai.com' / 'hgai6.com' (including garbled, partial, "
    "mirrored/reflected, or translucent text), yellow mango icon with green leaf and play triangle, "
    "out-of-focus bokeh wall signs and their outer yellow halo arcs, white shirt-pocket badges "
    "(including gray/metallic right text tail), stickers on miniature or close-up pink magic doors, "
    "floating semi-transparent watermarks, and animated center bumpers or fade-in yellow dots/swirls."
)

BrandCategory = Literal["door", "shirt", "wall", "bumper", "floating", "corner", "ui_overlap"]


class _BrandBoxSchema(BaseModel):
    box_2d: list[int] = Field(
        description="Tight 2D bounding box [ymin, xmin, ymax, xmax] normalized 0-1000 covering icon + full text + halo/shadow."
    )
    category: BrandCategory = Field(
        description="One of: door, shirt, wall, bumper, floating, corner, ui_overlap (use ui_overlap when brand overlaps in-scene UI dialog/mission text)."
    )
    has_foreground_hand_or_head: bool = Field(
        description="True if a human hand, finger, face, or hair overlaps/touches this watermark."
    )
    label: str = Field(description="Short description of what brand element was found.")


class _BrandBoxesResponse(BaseModel):
    detections: list[_BrandBoxSchema] = Field(default_factory=list)


class _SheetFlagsResponse(BaseModel):
    flagged_tiles: list[int] = Field(
        default_factory=list,
        description="0-based tile indices (0..N-1) containing ANY visible brand watermark, icon, residual smear, halo, or damaged UI.",
    )


@dataclass(slots=True)
class BrandDetection:
    box_px: tuple[int, int, int, int]  # (x1, y1, x2, y2) in frame pixel coordinates
    category: BrandCategory
    has_foreground_hand_or_head: bool
    label: str


def gemini_api_available() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def make_gemini_client(*, api_version: str | None = None, timeout_ms: int = 30_000):
    from google import genai

    opts: dict = {"timeout": timeout_ms, "retry_options": {"attempts": 1}}
    if api_version:
        opts["api_version"] = api_version
    return genai.Client(http_options=opts)


def _encode_jpeg_b64(bgr: np.ndarray, *, max_side: int = 1280, quality: int = 88) -> str:
    h, w = bgr.shape[:2]
    img = bgr
    if max_side > 0 and max(h, w) > max_side:
        s = max_side / float(max(h, w))
        img = cv2.resize(bgr, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG for Gemini VLM")
    return base64.b64encode(buf.tobytes()).decode("ascii")


_FALLBACK_VLM_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")


def _call_with_retry(fn, *, retries: int = 4, base_delay: float = 1.2):
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            return fn(attempt)
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            if any(tok in msg for tok in ("401", "403", "API_KEY_INVALID")):
                raise
            time.sleep(base_delay * (2**attempt))
    assert last_exc is not None
    raise last_exc


def parse_norm_box(box_2d: list[int], width: int, height: int) -> tuple[int, int, int, int] | None:
    if len(box_2d) != 4:
        return None
    y1, x1, y2, x2 = [int(round(v)) for v in box_2d]
    y1, y2 = max(0, min(1000, y1)), max(0, min(1000, y2))
    x1, x2 = max(0, min(1000, x1)), max(0, min(1000, x2))
    if y2 <= y1 or x2 <= x1:
        return None
    px1 = max(0, min(width - 1, int(round(x1 * width / 1000.0))))
    py1 = max(0, min(height - 1, int(round(y1 * height / 1000.0))))
    px2 = max(px1 + 1, min(width, int(round(x2 * width / 1000.0))))
    py2 = max(py1 + 1, min(height, int(round(y2 * height / 1000.0))))
    return (px1, py1, px2, py2)


def detect_brand_boxes_frame(
    bgr: np.ndarray,
    *,
    brand_desc: str = HUANGGUO_BRAND_DESC,
    model: str = "gemini-3.5-flash-lite",
    client=None,
    ignore_top_frac: float = 0.0,
) -> list[BrandDetection]:
    """Detect all brand watermarks/placements in a single frame with tight 0-1000 box_2d + category."""
    h, w = bgr.shape[:2]
    b64 = _encode_jpeg_b64(bgr, max_side=1280, quality=88)
    cl = client if client is not None else make_gemini_client()
    top_note = (
        f" Ignore the top {int(round(ignore_top_frac * 100))}% corner banner zone."
        if ignore_top_frac > 0.0
        else ""
    )
    prompt = (
        f"Detect EVERY occurrence of the following brand watermark/logo/placement in this video frame: {brand_desc}{top_note}\n"
        "Include TINY shirt badges, MINIATURE pink door logos, MIRRORED/REFLECTED wall logos, "
        "OUT-OF-FOCUS bokeh yellow mango logos + their outer yellow halo arc, translucent overlays, "
        "and partially hand-occluded logos. Make box_2d generously tight so it covers the ENTIRE icon, "
        "ALL characters including the right metallic/gray tail and bottom '.com' URL, and any glowing halo. "
        "If a logo directly overlaps an in-scene translucent holographic UI dialog/mission panel (e.g. task text), "
        "label its category 'ui_overlap'. Do NOT detect normal dialogue subtitles, natural yellow room lamps, "
        "or green houseplants. Return JSON only."
    )

    def _run(attempt: int):
        eff_model = _FALLBACK_VLM_MODELS[attempt % len(_FALLBACK_VLM_MODELS)] if attempt > 0 else model
        return cl.interactions.create(
            model=eff_model,
            input=[
                {"type": "text", "text": prompt},
                {"type": "image", "mime_type": "image/jpeg", "data": b64},
            ],
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": _BrandBoxesResponse.model_json_schema(),
            },
            store=False,
        )

    resp = _call_with_retry(_run)
    parsed = _BrandBoxesResponse.model_validate_json(resp.output_text or '{"detections": []}')
    out: list[BrandDetection] = []
    min_y = int(round(h * ignore_top_frac))
    for d in parsed.detections:
        px = parse_norm_box(d.box_2d, w, h)
        if px is None:
            continue
        if ignore_top_frac > 0.0 and px[3] <= min_y:
            continue
        out.append(
            BrandDetection(
                box_px=px,
                category=d.category,
                has_foreground_hand_or_head=bool(d.has_foreground_hand_or_head),
                label=d.label[:80],
            )
        )
    return out


def build_contact_sheet(
    items: list[tuple[str, np.ndarray]],
    *,
    cols: int = 3,
    tile_w: int = 640,
    tile_h: int = 360,
) -> np.ndarray:
    """Pack labeled images into a crisp grid JPEG contact sheet (default 3x3 = 1920x1080)."""
    rows_n = (len(items) + cols - 1) // cols
    canvas = np.zeros((rows_n * tile_h, cols * tile_w, 3), dtype=np.uint8)
    for idx, (label, bgr) in enumerate(items):
        r, c = divmod(idx, cols)
        tile = cv2.resize(bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (min(tile_w, 10 + len(label) * 14), 32), (0, 0, 0), -1)
        cv2.putText(tile, label, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2)
        canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = tile
    return canvas


def flag_contact_sheet(
    sheet_bgr: np.ndarray,
    num_tiles: int,
    *,
    prompt_mode: Literal["detect", "audit"] = "audit",
    brand_desc: str = HUANGGUO_BRAND_DESC,
    model: str = "gemini-3.5-flash-lite",
    client=None,
) -> list[int]:
    """Ask Gemini Flash to flag every 0-based tile index in a 3x3 contact sheet with brand/artifact defects."""
    b64 = _encode_jpeg_b64(sheet_bgr, max_side=1920, quality=88)
    cl = client if client is not None else make_gemini_client()
    if prompt_mode == "detect":
        prompt = (
            f"This grid contains {num_tiles} numbered video frames labeled T0..T{num_tiles - 1} "
            "(read left-to-right, top-to-bottom). List EVERY tile index that contains ANY occurrence of: "
            f"{brand_desc} Be extremely strict: even a tiny shirt badge, mini pink door sticker, blurry/mirrored "
            "wall logo, or translucent/hand-occluded logo MUST be flagged. Ignore normal movie subtitles, green plants, "
            "and warm lamps. Return JSON only with 0-based integers in flagged_tiles."
        )
    else:
        prompt = (
            f"STRICT QUALITY AUDIT: This grid contains {num_tiles} video frames labeled T0..T{num_tiles - 1} "
            "(read left-to-right, top-to-bottom) from a CLEANED video that should have ZERO watermarks.\n"
            f"Flag EVERY tile index that still shows ANY trace of: {brand_desc}\n"
            "ALSO flag any tile showing: leftover yellow/orange/green smudge, ghost circle/arc on a wall, "
            "gray metallic smear on a white shirt, unreadable/smudged/partially erased logo on a pink door, "
            "or visibly smeared/corrupted in-scene UI text (like broken Chinese characters on a hologram dialog).\n"
            "Do NOT flag normal dialogue subtitles at the bottom, green houseplants, or clean pink doors with no logo. "
            "Be uncompromisingly strict. Return JSON only with 0-based integers in flagged_tiles."
        )

    def _run(attempt: int):
        eff_model = _FALLBACK_VLM_MODELS[attempt % len(_FALLBACK_VLM_MODELS)] if attempt > 0 else model
        return cl.interactions.create(
            model=eff_model,
            input=[
                {"type": "text", "text": prompt},
                {"type": "image", "mime_type": "image/jpeg", "data": b64},
            ],
            response_format={
                "type": "text",
                "mime_type": "application/json",
                "schema": _SheetFlagsResponse.model_json_schema(),
            },
            store=False,
        )

    resp = _call_with_retry(_run)
    parsed = _SheetFlagsResponse.model_validate_json(resp.output_text or '{"flagged_tiles": []}')
    return sorted({int(i) for i in parsed.flagged_tiles if 0 <= int(i) < num_tiles})


def discover_brand_shots_vlm(
    video_path: Path,
    shots: list[tuple[int, int]],
    *,
    brand_desc: str = HUANGGUO_BRAND_DESC,
    model: str = "gemini-3.5-flash-lite",
    max_workers: int = 3,
) -> dict[int, list[int]]:
    """Sample start/mid/end (plus every 60f for long shots) across all shots via 4x4 contact sheets."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    samples: list[tuple[int, int, np.ndarray]] = []
    for si, (a, b) in enumerate(shots):
        L = b - a
        if L <= 0:
            continue
        picks = sorted(set([min(b - 1, a + 2), a + L // 2, max(a, b - 3)]))
        if L > 120:
            picks = sorted(set(picks + list(range(a + 30, b - 10, 60))))
        for fi in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, fr = cap.read()
            if ok and fr is not None:
                samples.append((si, fi, fr))
    cap.release()

    if not samples:
        return {}

    cl = make_gemini_client()
    batches = [samples[i : i + 16] for i in range(0, len(samples), 16)]
    flagged_by_shot: dict[int, set[int]] = {}

    def _run_batch(batch: list[tuple[int, int, np.ndarray]]) -> list[tuple[int, int]]:
        tiles = [(f"T{idx} f={fi}", fr) for idx, (_, fi, fr) in enumerate(batch)]
        sheet = build_contact_sheet(tiles, cols=4, tile_w=480, tile_h=270)
        flagged = flag_contact_sheet(sheet, len(batch), prompt_mode="detect", brand_desc=brand_desc, model=model, client=cl)
        return [(batch[idx][0], batch[idx][1]) for idx in flagged]

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for res in ex.map(_run_batch, batches):
            for si, fi in res:
                flagged_by_shot.setdefault(si, set()).add(fi)

    print(
        f"[vidclean:vlm] Shot discovery scanned {len(samples)} frame(s) in {len(batches)} sheet(s) "
        f"-> {len(flagged_by_shot)}/{len(shots)} shot(s) flagged"
    )
    return {si: sorted(fs) for si, fs in sorted(flagged_by_shot.items())}


def detect_shot_anchors_vlm(
    frames: list[np.ndarray],
    *,
    brand_desc: str = HUANGGUO_BRAND_DESC,
    anchor_stride: int = 24,
    model: str = "gemini-3.5-flash-lite",
    max_workers: int = 3,
    ignore_top_frac: float = 0.0,
) -> list[tuple[int, list[BrandDetection]]]:
    """Always sample 0, n//3, 2*n//3, n-1 (+ stride for long shots) to anchor SAM 2.1 tracking."""
    n = len(frames)
    if n == 0:
        return []
    picks = sorted(set([0, n // 3, (2 * n) // 3, n - 1]))
    if n > anchor_stride * 2:
        picks = sorted(set(picks + list(range(anchor_stride, n - 1, anchor_stride))))
    cl = make_gemini_client()

    def _run_one(k: int) -> tuple[int, list[BrandDetection]]:
        dets = detect_brand_boxes_frame(
            frames[k],
            brand_desc=brand_desc,
            model=model,
            client=cl,
            ignore_top_frac=ignore_top_frac,
        )
        return k, dets

    out: list[tuple[int, list[BrandDetection]]] = []
    with ThreadPoolExecutor(max_workers=min(max_workers, len(picks))) as ex:
        for k, dets in ex.map(_run_one, picks):
            if dets:
                out.append((k, dets))
    return sorted(out, key=lambda x: x[0])
