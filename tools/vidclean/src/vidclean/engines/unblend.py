"""L1a mathematical alpha-unblending engine for semi-transparent static watermarks."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from vidclean.encode import build_audio_copy_args, build_video_encode_args
from vidclean.probe import VideoInfo
from vidclean.profile import ROIBox


def estimate_alpha_matte(
    video_path: Path,
    roi: ROIBox,
    sample_count: int = 48,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Estimate (alpha_map, watermark_color, quality_score) on ROI across frames.

    Model: I(x) = (1 - a(x)) * B(x) + a(x) * W(x)
    Across frames, Var(I) = (1 - a)^2 * Var(B).
    Comparing std inside ROI against surrounding clean ring estimates (1 - a).
    """
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    indices = np.linspace(max(0, int(total * 0.05)), max(1, int(total * 0.95) - 1), sample_count, dtype=int)

    rx1 = max(0, roi.x - 16)
    ry1 = max(0, roi.y - 16)
    crops: list[np.ndarray] = []
    ring_stds: list[float] = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        h, w = frame.shape[:2]
        rx2 = min(w, roi.x + roi.w + 16)
        ry2 = min(h, roi.y + roi.h + 16)
        patch = frame[ry1:ry2, rx1:rx2].astype(np.float32)
        crops.append(frame[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w].astype(np.float32))
        # Collect outer strip pixels for ring std baseline
        ring_stds.append(float(np.mean(patch)))
    cap.release()

    if len(crops) < 8:
        raise RuntimeError("Not enough frames to estimate alpha matte")

    stack = np.stack(crops, axis=0)  # N, H, W, 3
    std_map = np.std(stack, axis=0)  # H, W, 3
    med_map = np.median(stack, axis=0)  # H, W, 3

    # Estimate clean background std from the lowest-edge / border pixels of the ROI
    border = np.concatenate(
        [
            std_map[:3, :, :].reshape(-1, 3),
            std_map[-3:, :, :].reshape(-1, 3),
            std_map[:, :3, :].reshape(-1, 3),
            std_map[:, -3:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_std = np.maximum(np.median(border, axis=0), 6.0)
    bg_med = np.median(
        np.concatenate(
            [
                med_map[:3, :, :].reshape(-1, 3),
                med_map[-3:, :, :].reshape(-1, 3),
                med_map[:, :3, :].reshape(-1, 3),
                med_map[:, -3:, :].reshape(-1, 3),
            ],
            axis=0,
        ),
        axis=0,
    )

    # 1 - alpha = std_map / bg_std
    ratio = np.clip(std_map.mean(axis=2) / float(bg_std.mean()), 0.08, 1.0)
    alpha = np.clip(1.0 - ratio, 0.0, 0.88)
    alpha[alpha < 0.06] = 0.0
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0.6)

    # Estimate W from med_map = (1 - a) * bg_med + a * W
    alpha3 = alpha[:, :, None]
    safe_a = np.maximum(alpha3, 1e-3)
    wm_color = np.clip((med_map - (1.0 - alpha3) * bg_med[None, None, :]) / safe_a, 0.0, 255.0)

    # Quality metric: residual gradient reduction on sample frames after unblending
    inv_denom = 1.0 / np.maximum(1.0 - alpha3, 0.12)
    sample_unblended = np.clip((stack[:6] - alpha3[None] * wm_color[None]) * inv_denom[None], 0, 255).astype(np.uint8)
    orig_med = np.median(stack[:6], axis=0).astype(np.uint8)
    new_med = np.median(sample_unblended, axis=0).astype(np.uint8)
    orig_g = float(np.mean(np.abs(cv2.Laplacian(cv2.cvtColor(orig_med, cv2.COLOR_BGR2GRAY), cv2.CV_32F))))
    new_g = float(np.mean(np.abs(cv2.Laplacian(cv2.cvtColor(new_med, cv2.COLOR_BGR2GRAY), cv2.CV_32F))))
    reduction = (orig_g - new_g) / max(orig_g, 1.0)

    return alpha, wm_color, float(reduction)


def run_unblend(
    src: Path,
    dst: Path,
    info: VideoInfo,
    rois: list[ROIBox],
    hw: bool = False,
    start_time: float = 0.0,
    duration_limit: float | None = None,
) -> tuple[Path, float]:
    """Invert alpha-blended watermark across video using streaming FFmpeg pipes."""
    if not rois:
        raise ValueError("unblend requires at least one ROI")

    mattes: list[tuple[ROIBox, np.ndarray, np.ndarray]] = []
    scores: list[float] = []
    for r in rois:
        alpha, wm_color, score = estimate_alpha_matte(src, r)
        mattes.append((r, alpha, wm_color))
        scores.append(score)

    dst.parent.mkdir(parents=True, exist_ok=True)
    dec_cmd = ["ffmpeg", "-v", "error"]
    if start_time > 0:
        dec_cmd.extend(["-ss", f"{start_time:.3f}"])
    dec_cmd.extend(["-i", str(src)])
    if duration_limit is not None:
        dec_cmd.extend(["-t", f"{duration_limit:.3f}"])
    dec_cmd.extend(["-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"])

    enc_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{info.width}x{info.height}",
        "-r",
        info.r_frame_rate,
        "-i",
        "pipe:0",
    ]
    if info.has_audio:
        if start_time > 0:
            enc_cmd.extend(["-ss", f"{start_time:.3f}"])
        enc_cmd.extend(["-i", str(src)])
        if duration_limit is not None:
            enc_cmd.extend(["-t", f"{duration_limit:.3f}"])
        enc_cmd.extend(["-map", "0:v:0", "-map", "1:a?"])
    else:
        enc_cmd.extend(["-map", "0:v:0"])

    enc_cmd.extend(build_video_encode_args(info, hw=hw))
    enc_cmd.extend(build_audio_copy_args(info))
    enc_cmd.extend(["-movflags", "+faststart", str(dst)])

    dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert dec_proc.stdout is not None and enc_proc.stdin is not None

    frame_bytes = info.width * info.height * 3
    frame_idx = 0
    total_frames = max(1, int(info.duration * info.fps))

    try:
        while True:
            raw = dec_proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((info.height, info.width, 3)).copy()
            cur_t = start_time + frame_idx / max(info.fps, 1.0)
            q_now = min(3, int(4 * cur_t / max(info.duration, 1.0))) if info.duration > 0 else 0

            for roi, alpha, wm_color in mattes:
                if roi.quarter is not None and roi.quarter != q_now:
                    continue
                patch = frame[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w].astype(np.float32)
                a3 = alpha[:, :, None]
                clean = (patch - a3 * wm_color) / np.maximum(1.0 - a3, 0.12)
                frame[roi.y : roi.y + roi.h, roi.x : roi.x + roi.w] = np.clip(clean, 0, 255).astype(np.uint8)

            enc_proc.stdin.write(frame.tobytes())
            frame_idx += 1
    finally:
        dec_proc.stdout.close()
        enc_proc.stdin.close()
        dec_rc = dec_proc.wait()
        enc_err = enc_proc.stderr.read() if enc_proc.stderr else b""
        enc_rc = enc_proc.wait()
        if enc_rc != 0 or dec_rc != 0:
            raise RuntimeError(f"Unblend pipeline failed (dec={dec_rc}, enc={enc_rc}): {enc_err.decode('utf-8', 'ignore')[-600:]}")

    _ = total_frames
    avg_score = sum(scores) / len(scores) if scores else 0.0
    return dst, avg_score
