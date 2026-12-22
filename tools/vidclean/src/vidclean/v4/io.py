"""Frame-exact sequential I/O for the V4 single-encode pipeline (no cv2 seeking anywhere)."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from vidclean import encode as enc
from vidclean.probe import VideoInfo


def _decode_cmd(path: Path, info: VideoInfo) -> list[str]:
    return [
        "ffmpeg", "-v", "error", "-i", str(path), *enc.build_decode_vf(info),
        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]


def iter_frames(path: Path, info: VideoInfo, stop: int | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield `(idx, bgr)` sequentially; frame index == decode order (exact, seek-free)."""
    proc = subprocess.Popen(
        _decode_cmd(path, info),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL if stop is not None else None,
    )
    assert proc.stdout is not None
    fb = info.width * info.height * 3
    idx = 0
    try:
        while stop is None or idx <= stop:
            buf = proc.stdout.read(fb)
            if len(buf) < fb:
                break
            yield idx, np.frombuffer(buf, dtype=np.uint8).reshape(info.height, info.width, 3).copy()
            idx += 1
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def read_frames(path: Path, info: VideoInfo, wanted: set[int]) -> dict[int, np.ndarray]:
    if not wanted:
        return {}
    last = max(wanted)
    return {i: fr for i, fr in iter_frames(path, info, stop=last) if i in wanted}


def count_frames(path: Path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    return int(out.split(",")[0])


Patch = tuple[int, int, np.ndarray]  # (x, y, bgr crop) pasted verbatim


def apply_patches(fr: np.ndarray, plist: list[Patch]) -> np.ndarray:
    out = fr.copy()
    for x, y, crop in plist:
        ch, cw = crop.shape[:2]
        out[y : y + ch, x : x + cw] = crop
    return out


def stream_patch(
    in_path: Path,
    out_path: Path,
    info: VideoInfo,
    patched: dict[int, np.ndarray] | None = None,
    crops: dict[int, list[Patch]] | None = None,
) -> int:
    """Copy `in_path` -> `out_path` replacing whole frames (`patched`) and/or pasting `crops`."""
    patched = patched or {}
    crops = crops or {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".partial" + out_path.suffix)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{info.width}x{info.height}", "-r", info.r_frame_rate,
        "-i", "pipe:0", "-i", str(in_path), "-map", "0:v:0", "-map", "1:a?",
        *enc.build_encode_vf(info), *enc.build_video_encode_args(info, hw=False),
        *enc.build_audio_copy_args(info), str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    n = 0
    try:
        for idx, fr in iter_frames(in_path, info):
            if idx in patched:
                fr = patched[idx]
            if idx in crops:
                fr = apply_patches(fr, crops[idx])
            proc.stdin.write(fr.tobytes())
            n += 1
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"stream_patch encode failed rc={proc.returncode}")
    tmp.replace(out_path)
    return n


def final_encode(stage_path: Path, raw_path: Path, dst: Path, info: VideoInfo, *, crf: int = 16, preset: str = "slow", transform=None) -> None:
    """The ONE lossy encode: lossless BGR stage -> source-matched YUV H.264 + raw audio copy."""
    assert not enc.lossless_active(), "final_encode must run outside lossless_intermediates()"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".partial" + dst.suffix)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{info.width}x{info.height}", "-r", info.r_frame_rate,
        "-i", "pipe:0", "-i", str(raw_path), "-map", "0:v:0", "-map", "1:a?",
        *enc.build_encode_vf(info),
        *enc.build_video_encode_args(info, hw=False, crf=crf, preset=preset),
        "-x264-params", "aq-mode=3:deblock=-1,-1",
        *enc.build_audio_copy_args(info), "-movflags", "+faststart", str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        n = 0
        for t, fr in iter_frames(stage_path, info):
            if transform is not None:
                fr = transform(t, fr)
                if fr.dtype != np.uint8 or fr.shape != (info.height, info.width, 3):
                    raise ValueError(f"Invalid output frame {t}")
            proc.stdin.write(memoryview(np.ascontiguousarray(fr)))
            n += 1
    finally:
        proc.stdin.close()
        proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"final_encode failed rc={proc.returncode}")
    if n != count_frames(raw_path) or count_frames(tmp) != n:
        raise RuntimeError("Incomplete decode or encode, candidate withheld")
    tmp.replace(dst)


def shot_cut_flags(frames: dict[int, np.ndarray], thresh: float = 28.0) -> set[int]:
    """Return frame indices `i` where a hard cut happens between i-1 and i (64x36 luma MAD)."""
    import cv2

    cuts: set[int] = set()
    prev_i, prev_s = None, None
    for i in sorted(frames):
        s = cv2.resize(cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
        if prev_s is not None and prev_i == i - 1 and float(np.mean(np.abs(s - prev_s))) > thresh:
            cuts.add(i)
        prev_i, prev_s = i, s
    return cuts
