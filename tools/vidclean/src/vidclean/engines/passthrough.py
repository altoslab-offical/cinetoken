"""L0 passthrough remux engine (zero re-encoding, 100% lossless)."""

from __future__ import annotations

import subprocess
from pathlib import Path


def run_passthrough(src: Path, dst: Path) -> Path:
    """Remux raw video/audio streams directly with -c copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-map",
        "0:v:0",
        "-map",
        "0:a?",
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not dst.exists():
        raise RuntimeError(f"FFmpeg passthrough failed: {proc.stderr[-800:]}")
    return dst
