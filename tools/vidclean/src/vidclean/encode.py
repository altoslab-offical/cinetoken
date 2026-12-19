"""FFmpeg encoding parameter builders preserving source fidelity."""

from __future__ import annotations

from vidclean.probe import VideoInfo


def build_video_encode_args(info: VideoInfo, hw: bool = False) -> list[str]:
    """Build FFmpeg video encoder args preserving source pix_fmt and color metadata."""
    is_hevc = info.codec_name.lower() in {"hevc", "h265"}
    args: list[str] = []

    if hw:
        encoder = "hevc_videotoolbox" if is_hevc else "h264_videotoolbox"
        target_bps = int((info.bit_rate or 8_000_000) * 1.35)
        target_bps = max(target_bps, 4_000_000)
        args.extend(["-c:v", encoder, "-b:v", str(target_bps), "-maxrate", str(int(target_bps * 1.4))])
        if is_hevc:
            args.extend(["-tag:v", "hvc1"])
    else:
        # Visually lossless libx264 CRF 16 preset fast avoids multi-hour libx265 slow on 1080x1920+
        args.extend(["-c:v", "libx264", "-crf", "16", "-preset", "fast"])

    # Preserve pixel format (fallback to yuv420p if exotic)
    pix_fmt = info.pix_fmt if info.pix_fmt in {"yuv420p", "yuv420p10le", "yuv422p", "yuv444p"} else "yuv420p"
    args.extend(["-pix_fmt", pix_fmt])

    # Preserve color tags if present in source
    if info.color_space and info.color_space != "unknown":
        args.extend(["-colorspace", info.color_space])
    if info.color_transfer and info.color_transfer != "unknown":
        args.extend(["-color_trc", info.color_transfer])
    if info.color_primaries and info.color_primaries != "unknown":
        args.extend(["-color_primaries", info.color_primaries])
    if info.color_range and info.color_range != "unknown":
        args.extend(["-color_range", info.color_range])

    return args


def build_audio_copy_args(info: VideoInfo) -> list[str]:
    if not info.has_audio:
        return ["-an"]
    return ["-c:a", "copy"]
