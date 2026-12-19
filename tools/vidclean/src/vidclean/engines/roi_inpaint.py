"""L1b / L2 ROI streaming inpainting engines (ProPainter MPS & LaMa TorchScript)."""

from __future__ import annotations

import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from vidclean.encode import build_audio_copy_args, build_video_encode_args
from vidclean.probe import VideoInfo
from vidclean.profile import ROIBox


def harmonize_inpaint_patch(
    orig_f: np.ndarray,
    rep_f: np.ndarray,
    mask_u8: np.ndarray,
    sigma: float = 25.0,
) -> np.ndarray:
    """Match low-frequency color/luminance across the outer boundary ring to prevent rectangular seams."""
    m_d27 = cv2.dilate(mask_u8, np.ones((27, 27), np.uint8)) > 0
    m_d7 = cv2.dilate(mask_u8, np.ones((7, 7), np.uint8)) > 0
    ring_bool = m_d27 & (~m_d7)
    if int(ring_bool.sum()) < 16:
        m_d21 = cv2.dilate(mask_u8, np.ones((21, 21), np.uint8)) > 0
        m_d3 = cv2.dilate(mask_u8, np.ones((3, 3), np.uint8)) > 0
        ring_bool = m_d21 & (~m_d3)
    ring = ring_bool.astype(np.float32)
    denom = np.maximum(cv2.GaussianBlur(ring, (0, 0), sigma), 1e-4)[:, :, None]
    diff = (orig_f - rep_f) * ring[:, :, None]
    bias = np.clip(cv2.GaussianBlur(diff, (0, 0), sigma) / denom, -40.0, 40.0)
    return np.clip(rep_f + bias, 0.0, 255.0)

CACHE_DIR = Path.home() / ".cache" / "vidclean"
PROPAINTER_DIR = CACHE_DIR / "ProPainter"
LAMA_WEIGHT_PATH = CACHE_DIR / "weights" / "big-lama.pt"

PROPAINTER_WEIGHTS = {
    "ProPainter.pth": "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/ProPainter.pth",
    "recurrent_flow_completion.pth": "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/recurrent_flow_completion.pth",
    "raft-things.pth": "https://github.com/sczhou/ProPainter/releases/download/v0.1.0/raft-things.pth",
}
LAMA_WEIGHT_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"


def _download_if_missing(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 1_000_000:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)


def setup_ai() -> dict[str, str]:
    """Ensure PyTorch, ProPainter repo + weights, and LaMa TorchScript weights are installed."""
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch AI dependencies are not installed. Run: uv sync --extra ai"
        ) from exc

    if not (PROPAINTER_DIR / "inference_propainter.py").exists():
        PROPAINTER_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/sczhou/ProPainter.git", str(PROPAINTER_DIR)],
            check=True,
        )

    weights_dir = PROPAINTER_DIR / "weights"
    for name, url in PROPAINTER_WEIGHTS.items():
        _download_if_missing(url, weights_dir / name)

    _download_if_missing(LAMA_WEIGHT_URL, LAMA_WEIGHT_PATH)

    import torch

    return {
        "torch": torch.__version__,
        "mps_available": str(torch.backends.mps.is_available()),
        "propainter_dir": str(PROPAINTER_DIR),
        "lama_weight": str(LAMA_WEIGHT_PATH),
    }


def _compute_padded_crop(
    roi: ROIBox,
    frame_w: int,
    frame_h: int,
    padding: int,
) -> tuple[int, int, int, int, np.ndarray]:
    """Return (cx, cy, cw, ch, feather_mask_float32_HW) aligned to 16px inside frame bounds."""
    pad = max(padding, int(0.5 * max(roi.w, roi.h)))
    x1 = max(0, roi.x - pad)
    y1 = max(0, roi.y - pad)
    x2 = min(frame_w, roi.x + roi.w + pad)
    y2 = min(frame_h, roi.y + roi.h + pad)

    cw = ((x2 - x1 + 15) // 16) * 16
    ch = ((y2 - y1 + 15) // 16) * 16
    cw = min(cw, (frame_w // 16) * 16 or frame_w)
    ch = min(ch, (frame_h // 16) * 16 or frame_h)

    if x1 + cw > frame_w:
        x1 = max(0, frame_w - cw)
    if y1 + ch > frame_h:
        y1 = max(0, frame_h - ch)

    # Local binary mask inside crop + dilated Gaussian feather for seamless paste-back
    mask = np.zeros((ch, cw), dtype=np.float32)
    lx1 = max(0, roi.x - x1)
    ly1 = max(0, roi.y - y1)
    lx2 = min(cw, roi.x + roi.w - x1)
    ly2 = min(ch, roi.y + roi.h - y1)
    mask[ly1:ly2, lx1:lx2] = 1.0

    dilated = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    feather = cv2.GaussianBlur(dilated, (15, 15), 4.0)
    feather = np.clip(np.maximum(feather, mask), 0.0, 1.0)
    return x1, y1, cw, ch, feather


class _LamaRunner:
    def __init__(self) -> None:
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch

        if not LAMA_WEIGHT_PATH.exists():
            _download_if_missing(LAMA_WEIGHT_URL, LAMA_WEIGHT_PATH)

        self.torch = torch
        # big-lama.pt is CPU/CUDA traced or MPS compatible; test MPS with CPU fallback
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = torch.jit.load(str(LAMA_WEIGHT_PATH), map_location="cpu").eval()
        try:
            self.model.to(self.device)
        except Exception:
            self.device = torch.device("cpu")

    def inpaint_chunk(self, crops_bgr: list[np.ndarray], bin_mask: np.ndarray) -> list[np.ndarray]:
        torch = self.torch
        h, w = bin_mask.shape
        # Pad to multiple of 8 for LaMa
        ph = ((h + 7) // 8) * 8
        pw = ((w + 7) // 8) * 8

        m_t = torch.from_numpy((bin_mask > 0.1).astype(np.float32))[None, None].to(self.device)
        if ph != h or pw != w:
            m_t = torch.nn.functional.pad(m_t, (0, pw - w, 0, ph - h), mode="reflect")

        out_frames: list[np.ndarray] = []
        with torch.inference_mode():
            for bgr in crops_bgr:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                img_t = torch.from_numpy(rgb.transpose(2, 0, 1))[None].to(self.device)
                if ph != h or pw != w:
                    img_t = torch.nn.functional.pad(img_t, (0, pw - w, 0, ph - h), mode="reflect")
                res = self.model(img_t, m_t)[0, :, :h, :w]
                res_np = np.clip(res.detach().cpu().numpy().transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
                out_frames.append(cv2.cvtColor(res_np, cv2.COLOR_RGB2BGR))
        return out_frames


class _ProPainterRunner:
    def __init__(self) -> None:
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch

        if not (PROPAINTER_DIR / "inference_propainter.py").exists():
            setup_ai()

        if str(PROPAINTER_DIR) not in sys.path:
            sys.path.insert(0, str(PROPAINTER_DIR))

        from model.modules.flow_comp_raft import RAFT_bi
        from model.propainter import InpaintGenerator
        from model.recurrent_flow_completion import RecurrentFlowCompleteNet

        self.torch = torch
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        weights = PROPAINTER_DIR / "weights"
        self.fix_raft = RAFT_bi(str(weights / "raft-things.pth"), self.device)
        self.fix_flow_complete = RecurrentFlowCompleteNet(
            str(weights / "recurrent_flow_completion.pth")
        ).to(self.device).eval()
        self.model = InpaintGenerator(model_path=str(weights / "ProPainter.pth")).to(self.device).eval()

    def inpaint_chunk(self, crops_bgr: list[np.ndarray], bin_mask: np.ndarray) -> list[np.ndarray]:
        torch = self.torch
        t_len = len(crops_bgr)
        if t_len == 0:
            return []
        h, w = bin_mask.shape
        # Guard against ProPainter/RAFT NaN when crop height < 192 (video-12 v3 fix)
        scale_h = w / float(max(1, h))
        work_h = max(h, 192)
        work_h = ((work_h + 7) // 8) * 8
        work_w = ((max(w, int(round(work_h * scale_h))) + 7) // 8) * 8
        need_resize = (work_h != h or work_w != w)

        if need_resize:
            resized = [cv2.resize(f, (work_w, work_h), interpolation=cv2.INTER_CUBIC) for f in crops_bgr]
            frames_rgb = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in resized], axis=0)
            m_bin = cv2.resize((bin_mask > 0.1).astype(np.float32), (work_w, work_h), interpolation=cv2.INTER_NEAREST)
        else:
            frames_rgb = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in crops_bgr], axis=0)
            m_bin = (bin_mask > 0.1).astype(np.float32)

        frames_t = (
            torch.from_numpy(frames_rgb.astype(np.float32) / 255.0 * 2.0 - 1.0)
            .permute(0, 3, 1, 2)
            .unsqueeze(0)
            .to(self.device)
        )  # 1, T, 3, work_h, work_w

        m_dil = cv2.dilate(m_bin, np.ones((5, 5), np.uint8))
        masks_t = (
            torch.from_numpy(m_dil)[None, None, None]
            .expand(1, t_len, 1, work_h, work_w)
            .to(self.device)
        )
        flow_masks_t = masks_t.clone()

        try:
            with torch.inference_mode():
                gt_flows_f, gt_flows_b = self.fix_raft(frames_t, iters=6)
                gt_flows_bi = (gt_flows_f, gt_flows_b)
                pred_flows_bi, _ = self.fix_flow_complete.forward_bidirect_flow(gt_flows_bi, flow_masks_t)
                pred_flows_bi = self.fix_flow_complete.combine_flow(gt_flows_bi, pred_flows_bi, flow_masks_t)

                masked_frames = frames_t * (1 - masks_t)
                _, updated_local_masks = self.model.img_propagation(
                    masked_frames, pred_flows_bi, masks_t, interpolation="bilinear"
                )
                comp_frames = self.model(
                    masked_frames,
                    pred_flows_bi,
                    masks_t,
                    updated_local_masks.reshape(1, t_len, 1, work_h, work_w),
                    t_len,
                )
                pred_np = comp_frames.detach().cpu().numpy()
                if not np.all(np.isfinite(pred_np)):
                    raise RuntimeError("ProPainter produced non-finite values in roi_inpaint")
                comp_np = (
                    np.clip((np.clip(pred_np, -1.0, 1.0) + 1.0) * 0.5 * 255.0, 0, 255)
                    .reshape(t_len, 3, work_h, work_w)
                    .transpose(0, 2, 3, 1)
                    .astype(np.uint8)
                )
        finally:
            if self.device.type == "mps":
                torch.mps.empty_cache()

        out: list[np.ndarray] = []
        for i in range(t_len):
            bgr = cv2.cvtColor(comp_np[i], cv2.COLOR_RGB2BGR)
            if need_resize:
                bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
            out.append(bgr)
        return out


def run_roi_inpaint(
    src: Path,
    dst: Path,
    info: VideoInfo,
    rois: list[ROIBox],
    backend: str = "propainter",
    padding: int = 48,
    hw: bool = False,
    start_time: float = 0.0,
    duration_limit: float | None = None,
    chunk_size: int = 60,
    overlap: int = 10,
) -> Path:
    """Stream video through FFmpeg pipes, inpainting ONLY padded watermark ROIs."""
    if not rois:
        raise ValueError("roi_inpaint requires at least one ROI")

    runner = _ProPainterRunner() if backend == "propainter" else _LamaRunner()

    roi_specs = [
        (roi, _compute_padded_crop(roi, info.width, info.height, padding))
        for roi in rois
    ]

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
    step = max(1, chunk_size - overlap)
    buf: list[np.ndarray] = []
    prev_tail: dict[int, list[np.ndarray]] = {}
    global_idx = 0

    def _process_batch(batch: list[np.ndarray], start_idx: int, is_last: bool) -> None:
        nonlocal prev_tail
        if not batch:
            return
        mid_t = start_time + (start_idx + len(batch) / 2.0) / max(info.fps, 1.0)
        q_now = min(3, int(4 * mid_t / max(info.duration, 1.0))) if info.duration > 0 else 0

        # Inpaint each active ROI on the batch
        repaired_patches: dict[int, list[np.ndarray]] = {}
        for r_idx, (roi, (cx, cy, cw, ch, feather)) in enumerate(roi_specs):
            if roi.quarter is not None and roi.quarter != q_now:
                continue
            crops = [f[cy : cy + ch, cx : cx + cw] for f in batch]
            bin_mask = (feather > 0.25).astype(np.float32)
            out_crops = runner.inpaint_chunk(crops, bin_mask)

            # Linear cross-fade in overlap region with previous chunk's tail
            if r_idx in prev_tail and len(prev_tail[r_idx]) > 0:
                ov = min(len(prev_tail[r_idx]), len(out_crops))
                for k in range(ov):
                    w_new = (k + 1) / (ov + 1)
                    blended = (
                        prev_tail[r_idx][k].astype(np.float32) * (1.0 - w_new)
                        + out_crops[k].astype(np.float32) * w_new
                    )
                    out_crops[k] = np.clip(blended, 0, 255).astype(np.uint8)

            repaired_patches[r_idx] = out_crops

        emit_count = len(batch) if is_last else min(step, len(batch))
        if not is_last and overlap > 0:
            for r_idx, out_crops in repaired_patches.items():
                prev_tail[r_idx] = out_crops[emit_count:]

        for i in range(emit_count):
            frame = batch[i].copy()
            for r_idx, out_crops in repaired_patches.items():
                _, (cx, cy, cw, ch, feather) = roi_specs[r_idx]
                f3 = feather[:, :, None]
                orig_patch = frame[cy : cy + ch, cx : cx + cw].astype(np.float32)
                rep_patch = out_crops[i].astype(np.float32)
                mask_u8 = (feather > 0.25).astype(np.uint8) * 255
                rep_patch = harmonize_inpaint_patch(orig_patch, rep_patch, mask_u8)
                comp = rep_patch * f3 + orig_patch * (1.0 - f3)
                frame[cy : cy + ch, cx : cx + cw] = np.clip(comp, 0, 255).astype(np.uint8)
            enc_proc.stdin.write(frame.tobytes())

    try:
        while True:
            raw = dec_proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frame = np.frombuffer(raw, dtype=np.uint8).reshape((info.height, info.width, 3)).copy()
            buf.append(frame)
            if len(buf) >= chunk_size:
                _process_batch(buf, global_idx, is_last=False)
                global_idx += step
                buf = buf[step:]

        if buf:
            _process_batch(buf, global_idx, is_last=True)
    finally:
        dec_proc.stdout.close()
        enc_proc.stdin.close()
        dec_rc = dec_proc.wait()
        enc_err = enc_proc.stderr.read() if enc_proc.stderr else b""
        enc_rc = enc_proc.wait()
        if enc_rc != 0 or dec_rc != 0:
            raise RuntimeError(
                f"ROI inpaint failed (dec={dec_rc}, enc={enc_rc}): "
                f"{enc_err.decode('utf-8', 'ignore')[-600:]}"
            )

    return dst
