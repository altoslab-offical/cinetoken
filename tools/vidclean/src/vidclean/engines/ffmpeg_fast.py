"""L2 fast FFmpeg delogo / crop engines."""

from __future__ import annotations

import subprocess
from pathlib import Path

from vidclean.encode import build_audio_copy_args, build_video_encode_args
from vidclean.probe import VideoInfo
from vidclean.profile import ROIBox


def run_ffmpeg_delogo(
    src: Path,
    dst: Path,
    info: VideoInfo,
    rois: list[ROIBox],
    hw: bool = False,
    start_time: float = 0.0,
    duration_limit: float | None = None,
) -> Path:
    """Apply FFmpeg delogo filter on specified ROIs and re-encode at high quality."""
    if not rois:
        raise ValueError("delogo requires at least one ROI")

    filters = []
    for r in rois:
        x = max(1, min(info.width - 4, r.x))
        y = max(1, min(info.height - 4, r.y))
        w = max(4, min(info.width - x - 1, r.w))
        h = max(4, min(info.height - y - 1, r.h))
        if r.quarter is not None and info.duration > 0:
            q_len = info.duration / 4.0
            t0 = r.quarter * q_len
            t1 = (r.quarter + 1) * q_len
            filters.append(f"delogo=x={x}:y={y}:w={w}:h={h}:enable='between(t,{t0:.2f},{t1:.2f})'")
        else:
            filters.append(f"delogo=x={x}:y={y}:w={w}:h={h}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y"]
    if start_time > 0:
        cmd.extend(["-ss", f"{start_time:.3f}"])
    cmd.extend(["-i", str(src)])
    if duration_limit is not None:
        cmd.extend(["-t", f"{duration_limit:.3f}"])
    cmd.extend(["-vf", ",".join(filters), "-map", "0:v:0", "-map", "0:a?"])
    cmd.extend(build_video_encode_args(info, hw=hw))
    cmd.extend(build_audio_copy_args(info))
    cmd.extend(["-movflags", "+faststart", str(dst)])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not dst.exists():
        raise RuntimeError(f"FFmpeg delogo failed: {proc.stderr[-800:]}")
    return dst


def run_ffmpeg_crop(
    src: Path,
    dst: Path,
    info: VideoInfo,
    crop_rect: ROIBox,
    hw: bool = False,
    start_time: float = 0.0,
    duration_limit: float | None = None,
) -> Path:
    """Crop video to crop_rect (even dimensions) and re-encode at high quality."""
    cw = crop_rect.w - (crop_rect.w % 2)
    ch = crop_rect.h - (crop_rect.h % 2)
    vf = f"crop={cw}:{ch}:{crop_rect.x}:{crop_rect.y}"

    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y"]
    if start_time > 0:
        cmd.extend(["-ss", f"{start_time:.3f}"])
    cmd.extend(["-i", str(src)])
    if duration_limit is not None:
        cmd.extend(["-t", f"{duration_limit:.3f}"])
    cmd.extend(["-vf", vf, "-map", "0:v:0", "-map", "0:a?"])
    cmd.extend(build_video_encode_args(info, hw=hw))
    cmd.extend(build_audio_copy_args(info))
    cmd.extend(["-movflags", "+faststart", str(dst)])

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not dst.exists():
        raise RuntimeError(f"FFmpeg crop failed: {proc.stderr[-800:]}")
    return dst
