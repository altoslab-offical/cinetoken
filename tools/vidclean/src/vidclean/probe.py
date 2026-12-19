"""FFprobe wrapper for extracting exact video stream metadata."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path


@dataclass(slots=True)
class VideoInfo:
    path: Path
    codec_name: str
    width: int
    height: int
    fps: float
    r_frame_rate: str
    duration: float
    bit_rate: int | None
    pix_fmt: str
    color_space: str | None
    color_transfer: str | None
    color_primaries: str | None
    color_range: str | None
    has_audio: bool
    audio_codec: str | None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["path"] = str(self.path)
        return d


def _parse_fps(rate_str: str | None) -> float:
    if not rate_str or rate_str == "0/0":
        return 30.0
    try:
        return float(Fraction(rate_str))
    except (ValueError, ZeroDivisionError):
        return 30.0


def probe_video(path: str | Path) -> VideoInfo:
    """Run ffprobe on a video file and return normalized VideoInfo."""
    video_path = Path(path).expanduser().resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)

    streams = data.get("streams", [])
    fmt = data.get("format", {})

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise RuntimeError(f"No video stream found in {video_path}")

    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    r_fps = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "30/1"
    if r_fps == "0/0":
        r_fps = v_stream.get("r_frame_rate") or "30/1"

    raw_dur = v_stream.get("duration") or fmt.get("duration") or 0.0
    raw_br = v_stream.get("bit_rate") or fmt.get("bit_rate")

    return VideoInfo(
        path=video_path,
        codec_name=str(v_stream.get("codec_name", "h264")),
        width=int(v_stream["width"]),
        height=int(v_stream["height"]),
        fps=_parse_fps(r_fps),
        r_frame_rate=str(r_fps),
        duration=float(raw_dur),
        bit_rate=int(raw_br) if raw_br else None,
        pix_fmt=str(v_stream.get("pix_fmt", "yuv420p")),
        color_space=v_stream.get("color_space"),
        color_transfer=v_stream.get("color_transfer"),
        color_primaries=v_stream.get("color_primaries"),
        color_range=v_stream.get("color_range"),
        has_audio=a_stream is not None,
        audio_codec=str(a_stream.get("codec_name")) if a_stream else None,
    )
