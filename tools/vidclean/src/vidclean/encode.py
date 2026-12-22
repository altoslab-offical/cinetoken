"""FFmpeg encoding parameter builders, color-exact pipe filters, and fidelity verification."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from vidclean.probe import VideoInfo

_VALID_PIX_FMTS = {"yuv420p", "yuv420p10le", "yuv422p", "yuv444p"}

# V4 single-encode: when enabled, every intermediate stage writes RGB-lossless FFV1 (bgr0, all-intra)
# so only the final `final_encode()` performs a lossy BGR->YUV conversion + H.264 encode.
_LOSSLESS_INTERMEDIATE = False


class lossless_intermediates:
    """Context manager routing `build_encode_vf` / `build_video_encode_args` to FFV1 bgr0."""

    def __enter__(self) -> "lossless_intermediates":
        global _LOSSLESS_INTERMEDIATE
        self._prev = _LOSSLESS_INTERMEDIATE
        _LOSSLESS_INTERMEDIATE = True
        return self

    def __exit__(self, *exc: object) -> None:
        global _LOSSLESS_INTERMEDIATE
        _LOSSLESS_INTERMEDIATE = self._prev


def lossless_active() -> bool:
    return _LOSSLESS_INTERMEDIATE


_FFV1_ARGS = ["-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "16", "-slicecrc", "0", "-pix_fmt", "bgr0"]
_VALID_MATRICES = {"bt709", "bt601", "bt470", "bt470bg", "smpte170m", "smpte240m", "bt2020"}


def _resolve_color_params(info: VideoInfo) -> tuple[str, str, str, str]:
    """Return `(color_space, color_primaries, color_trc, color_range)` with safe HD BT.709 defaults."""
    is_hd = info.width >= 1280 or info.height >= 720
    cs = info.color_space if info.color_space and info.color_space != "unknown" else ("bt709" if is_hd else "")
    cp = info.color_primaries if info.color_primaries and info.color_primaries != "unknown" else ("bt709" if is_hd else "")
    ct = info.color_transfer if info.color_transfer and info.color_transfer != "unknown" else ("bt709" if is_hd else "")
    cr = info.color_range if info.color_range and info.color_range != "unknown" else ("tv" if is_hd else "tv")
    return cs, cp, ct, cr


def _scale_matrix_name(color_space: str) -> str:
    cs = color_space.lower()
    if cs in _VALID_MATRICES:
        return "bt601" if cs == "bt470bg" else ("bt2020" if cs.startswith("bt2020") else cs)
    if cs.startswith("bt2020"):
        return "bt2020"
    return "bt709"


def _scale_range_name(color_range: str) -> str:
    return "full" if color_range.lower() in {"pc", "full", "jpeg"} else "tv"


def build_decode_vf(info: VideoInfo) -> list[str]:
    """FFmpeg `-vf` args for exact YUV->BGR24 rawvideo pipes without BT.709/range drift."""
    cs, _, _, cr = _resolve_color_params(info)
    mat = _scale_matrix_name(cs or "bt709")
    rng = _scale_range_name(cr)
    return [
        "-vf",
        f"scale=flags=accurate_rnd+full_chroma_int:in_color_matrix={mat}:in_range={rng}:out_range=full",
    ]


def build_encode_vf(info: VideoInfo) -> list[str]:
    """FFmpeg `-vf` args for exact BGR24->YUV rawvideo pipes matching source color matrix/range."""
    if _LOSSLESS_INTERMEDIATE:
        return []
    cs, cp, ct, cr = _resolve_color_params(info)
    mat = _scale_matrix_name(cs or "bt709")
    rng = _scale_range_name(cr)
    vf = f"scale=flags=accurate_rnd+full_chroma_int:in_range=full:out_color_matrix={mat}:out_range={rng}"
    if cs:
        sp_rng = "pc" if rng == "full" else "tv"
        sp_cp = cp or cs
        sp_ct = ct or cs
        vf += f",setparams=color_primaries={sp_cp}:color_trc={sp_ct}:colorspace={cs}:range={sp_rng}"
    return ["-vf", vf]


def build_video_encode_args(
    info: VideoInfo,
    hw: bool = False,
    *,
    crf: int = 15,
    preset: str = "fast",
) -> list[str]:
    """Build FFmpeg video encoder args preserving source fidelity and explicit BT.709 metadata."""
    if _LOSSLESS_INTERMEDIATE:
        return list(_FFV1_ARGS)
    is_hevc = info.codec_name.lower() in {"hevc", "h265"}
    args: list[str] = []

    if hw:
        encoder = "hevc_videotoolbox" if is_hevc else "h264_videotoolbox"
        base_bps = int(info.bit_rate or 6_000_000)
        target_bps = max(12_000_000, int(round(base_bps * 2.5)))
        args.extend([
            "-c:v", encoder,
            "-b:v", str(target_bps),
            "-maxrate", str(int(target_bps * 1.4)),
            "-bufsize", str(int(target_bps * 2.0)),
        ])
        if is_hevc:
            args.extend(["-tag:v", "hvc1"])
    else:
        args.extend(["-c:v", "libx264", "-crf", str(crf), "-preset", preset])

    pix_fmt = info.pix_fmt if info.pix_fmt in _VALID_PIX_FMTS else "yuv420p"
    args.extend(["-pix_fmt", pix_fmt])

    cs, cp, ct, cr = _resolve_color_params(info)
    if cs:
        args.extend(["-colorspace", cs])
    if ct:
        args.extend(["-color_trc", ct])
    if cp:
        args.extend(["-color_primaries", cp])
    if cr:
        args.extend(["-color_range", cr])

    return args


def build_audio_copy_args(info: VideoInfo) -> list[str]:
    if not info.has_audio:
        return ["-an"]
    return ["-c:a", "copy"]


def _ssim_bgr(a: np.ndarray, b: np.ndarray) -> float:
    """Compute mean per-channel SSIM (Wang et al. 11x11 Gaussian) with OpenCV only."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    af = a.astype(np.float32)
    bf = b.astype(np.float32)
    scores: list[float] = []
    for ch in range(3):
        x, y = af[:, :, ch], bf[:, :, ch]
        mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)
        mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)
        mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
        sig_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2
        sig_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2
        sig_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy
        num = (2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
        scores.append(float(np.mean(num / np.maximum(den, 1e-6))))
    return float(np.mean(scores))


def _psnr_bgr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse <= 1e-9:
        return 99.0
    return float(10.0 * np.log10((255.0 * 255.0) / mse))


def _read_exact_frames(path: Path, info: VideoInfo, indices: list[int]) -> dict[int, np.ndarray]:
    """Decode exact frame indices via color-calibrated FFmpeg pipe (single sequential pass)."""
    if not indices:
        return {}
    ordered = sorted(set(i for i in indices if i >= 0))
    expr = "+".join(f"eq(n\\,{i})" for i in ordered)
    _, _, _, cr = _resolve_color_params(info)
    cs, _, _, _ = _resolve_color_params(info)
    mat = _scale_matrix_name(cs or "bt709")
    rng = _scale_range_name(cr)
    vf = f"select='{expr}',scale=flags=accurate_rnd+full_chroma_int:in_color_matrix={mat}:in_range={rng}:out_range=full"
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-vf", vf, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    frame_bytes = info.width * info.height * 3
    out: dict[int, np.ndarray] = {}
    try:
        for fi in ordered:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            out[fi] = np.frombuffer(buf, dtype=np.uint8).reshape((info.height, info.width, 3)).copy()
    finally:
        proc.stdout.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg fidelity read failed ({proc.returncode}) on {path}: {stderr[:240]}")
    return out


def _eval_untouched_tiles(a_full: np.ndarray, b_full: np.ndarray, grid: int = 4, keep_frac: float = 0.60) -> tuple[float, float, float]:
    """Evaluate `(psnr, ssim, max_bgr_drift)` over the lowest-MSE untouched tiles in a `grid x grid` split."""
    h, w = a_full.shape[:2]
    ys = np.linspace(0, h, grid + 1, dtype=int)
    xs = np.linspace(0, w, grid + 1, dtype=int)
    tiles: list[tuple[float, float, float, float]] = []
    for r in range(grid):
        for c in range(grid):
            ta = a_full[ys[r] : ys[r + 1], xs[c] : xs[c + 1]]
            tb = b_full[ys[r] : ys[r + 1], xs[c] : xs[c + 1]]
            if ta.size == 0:
                continue
            mse = float(np.mean((ta.astype(np.float32) - tb.astype(np.float32)) ** 2))
            psnr = 99.0 if mse <= 1e-9 else float(10.0 * np.log10((255.0 * 255.0) / mse))
            ssim = _ssim_bgr(ta, tb)
            drift = float(np.max(np.abs(tb.mean(axis=(0, 1)) - ta.mean(axis=(0, 1)))))
            tiles.append((mse, psnr, ssim, drift))
    tiles.sort(key=lambda t: t[0])
    k = max(1, int(round(len(tiles) * keep_frac)))
    best = tiles[:k]
    return (
        float(np.mean([t[1] for t in best])),
        float(np.mean([t[2] for t in best])),
        float(np.max([t[3] for t in best])),
    )


def verify_fidelity(
    ref_path: Path,
    test_path: Path,
    *,
    sample_frames: list[int] | None = None,
    roi_frac: tuple[float, float, float, float] | None = None,
    max_lag: int = 1,
    min_ssim: float = 0.975,
    min_psnr: float = 39.0,
    max_bgr_drift: float = 3.0,
) -> dict[str, Any]:
    """Compare color/compression fidelity between `ref_path` and `test_path` on sampled frames.

    When `roi_frac` is `None` (default), splits each frame into a 4x4 grid and checks the
    untouched lowest-MSE 60% (10/16 tiles) with `lag in [-max_lag, +max_lag]` auto-alignment
    so localized edits and 1-frame VFR->CFR shifts never cause false negatives.
    """
    from vidclean.probe import probe_video

    ref_info = probe_video(ref_path)
    test_info = probe_video(test_path)
    if (ref_info.width, ref_info.height) != (test_info.width, test_info.height):
        raise ValueError(
            f"Resolution mismatch: ref={ref_info.width}x{ref_info.height} vs test={test_info.width}x{test_info.height}"
        )

    if sample_frames is None:
        cap = cv2.VideoCapture(str(ref_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        cap.release()
        total = max(1, total)
        fracs = (0.08, 0.25, 0.50, 0.75, 0.90)
        sample_frames = sorted({min(total - 1, max(0, int(round(total * f)))) for f in fracs})

    ref_map = _read_exact_frames(ref_path, ref_info, sample_frames)
    lag_range = range(-max(0, max_lag), max(0, max_lag) + 1) if roi_frac is None else range(0, 1)
    test_needed = sorted({max(0, fi + lg) for fi in sample_frames for lg in lag_range})
    test_map = _read_exact_frames(test_path, test_info, test_needed)
    common = sorted(fi for fi in ref_map if any((fi + lg) in test_map for lg in lag_range))
    if not common:
        raise RuntimeError(f"No common decoded frames between {ref_path} and {test_path}")

    h, w = ref_info.height, ref_info.width
    per_frame: list[dict[str, Any]] = []
    for fi in common:
        a_full = ref_map[fi]
        if roi_frac is not None:
            b_full = test_map[fi]
            x1 = max(0, min(w - 1, int(round(roi_frac[0] * w))))
            y1 = max(0, min(h - 1, int(round(roi_frac[1] * h))))
            x2 = max(x1 + 1, min(w, int(round(roi_frac[2] * w))))
            y2 = max(y1 + 1, min(h, int(round(roi_frac[3] * h))))
            a, b = a_full[y1:y2, x1:x2], b_full[y1:y2, x1:x2]
            psnr = _psnr_bgr(a, b)
            ssim = _ssim_bgr(a, b)
            drift = float(np.max(np.abs(b.mean(axis=(0, 1)) - a.mean(axis=(0, 1)))))
            best_lag = 0
        else:
            best_tuple: tuple[float, float, float, int, np.ndarray] | None = None
            for lg in lag_range:
                cand_b = test_map.get(fi + lg)
                if cand_b is None:
                    continue
                c_psnr, c_ssim, c_drift = _eval_untouched_tiles(a_full, cand_b)
                if best_tuple is None or c_psnr > best_tuple[0]:
                    best_tuple = (c_psnr, c_ssim, c_drift, lg, cand_b)
            assert best_tuple is not None
            psnr, ssim, drift, best_lag, b_full = best_tuple
        per_frame.append({
            "frame": fi,
            "lag": best_lag,
            "psnr": round(psnr, 2),
            "ssim": round(ssim, 4),
            "max_bgr_drift": round(drift, 2),
            "full_psnr": round(_psnr_bgr(a_full, b_full), 2),
            "full_ssim": round(_ssim_bgr(a_full, b_full), 4),
        })

    avg_psnr = float(np.mean([p["psnr"] for p in per_frame]))
    avg_ssim = float(np.mean([p["ssim"] for p in per_frame]))
    max_drift = float(np.max([p["max_bgr_drift"] for p in per_frame]))
    passed = (avg_ssim >= min_ssim) and (avg_psnr >= min_psnr) and (max_drift <= max_bgr_drift)
    return {
        "passed": passed,
        "mode": "roi" if roi_frac is not None else "untouched_tiles_4x4_best60",
        "avg_psnr": round(avg_psnr, 2),
        "avg_ssim": round(avg_ssim, 4),
        "max_bgr_drift": round(max_drift, 2),
        "thresholds": {"min_ssim": min_ssim, "min_psnr": min_psnr, "max_bgr_drift": max_bgr_drift},
        "color_tags": {
            "space": test_info.color_space,
            "primaries": test_info.color_primaries,
            "transfer": test_info.color_transfer,
            "range": test_info.color_range,
        },
        "frames": per_frame,
    }
