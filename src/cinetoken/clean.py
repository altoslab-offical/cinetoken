"""Bridge to the Video 12 v3 'invisible-grade' watermark removal engine (`vidclean`).

Why a subprocess bridge: CineToken's venv pins torch 2.8 (<2.9) for HTDemucs/torchaudio,
while `vidclean`'s ProPainter/LaMa MPS stack runs on its own isolated Python environment.
Every GPU run acquires `jobs.heavy()` so two MPS neural models never thrash on 16GB Macs.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .jobs import heavy

DEFAULT_VIDCLEAN_CANDIDATES = (
    Path(__file__).resolve().parents[2] / "tools" / "vidclean" / ".venv" / "bin" / "python",
    Path(__file__).resolve().parents[2] / "tools" / "vidclean" / ".venv" / "Scripts" / "python.exe",
    Path.home() / ".local" / "share" / "cinetoken" / "vidclean" / ".venv" / "bin" / "python",
    Path.home() / ".gemini" / "antigravity" / "scratch" / "vidclean" / ".venv" / "bin" / "python",
)
WEIGHTS_DIR = Path.home() / ".cache" / "vidclean"


@dataclass
class CleanResult:
    output: Path
    report_path: Path | None
    verify_sheet: Path | None
    verdict: str
    engine: str
    elapsed_s: float
    metrics: dict[str, Any]
    logo_mode: str = "none"
    cached: bool = False


def find_vidclean_python() -> Path | None:
    """Locate a Python interpreter that has `vidclean` installed."""
    env = os.environ.get("CINETOKEN_VIDCLEAN_PYTHON")
    if env:
        p = Path(env).expanduser().resolve()
        return p if p.exists() else None
    for cand in DEFAULT_VIDCLEAN_CANDIDATES:
        if cand.exists():
            return cand
    if importlib.util.find_spec("vidclean") is not None:
        return Path(sys.executable)
    return None


def doctor() -> dict[str, Any]:
    """Check vidclean runtime availability, ffmpeg, ProPainter/LaMa/SAM 2.1 weights, and optional API key."""
    py = find_vidclean_python()
    ffmpeg_ready = shutil.which("ffmpeg") is not None
    pp_dir = WEIGHTS_DIR / "ProPainter" / "weights"
    pp_ready = all((pp_dir / f).exists() for f in ("ProPainter.pth", "recurrent_flow_completion.pth", "raft-things.pth"))
    lama_ready = (WEIGHTS_DIR / "weights" / "big-lama.pt").exists()
    sam2_ckpt = WEIGHTS_DIR / "sam2.1_hiera_tiny.pt"
    sam2_ready = sam2_ckpt.exists() and sam2_ckpt.stat().st_size > 100_000_000
    if sam2_ready and py is not None:
        chk = subprocess.run([str(py), "-c", "import sam2"], capture_output=True)
        sam2_ready = chk.returncode == 0
    gemini_api = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    return {
        "runtime": str(py) if py else None,
        "weights_dir": str(WEIGHTS_DIR),
        "ffmpeg_ready": ffmpeg_ready,
        "propainter_ready": pp_ready,
        "lama_ready": lama_ready,
        "sam2_ready": sam2_ready,
        "gemini_api_configured": gemini_api,
        "zero_api_mode": True,
        "ok": bool(py is not None and ffmpeg_ready and pp_ready and lama_ready and sam2_ready),
    }


def _cache_key(
    video: Path,
    mode: str,
    quality: str,
    rois: list[str] | None,
    brands: list[str] | None,
    start_time: float,
    duration_limit: float | None,
) -> str:
    st = video.stat()
    payload = {
        "v": "clean-v3",
        "path": str(video.resolve()),
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
        "mode": mode,
        "quality": quality,
        "rois": list(rois or ()),
        "brands": list(brands or ()),
        "start": round(float(start_time), 3),
        "dur": round(float(duration_limit or 0.0), 3),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def _load_cached(out: Path, sidecar: Path, key: str) -> CleanResult | None:
    if not out.exists() or not sidecar.exists():
        return None
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("cache_key") != key or data.get("verdict") not in ("PASS", "WARN"):
        return None
    sheet = Path(data["verify_sheet"]) if data.get("verify_sheet") else None
    if sheet is not None and not sheet.exists():
        sheet = None
    return CleanResult(
        output=out,
        report_path=sidecar,
        verify_sheet=sheet,
        verdict=str(data["verdict"]),
        engine=str(data.get("engine", "unknown")),
        elapsed_s=0.0,
        metrics=dict(data.get("metrics") or {}),
        logo_mode=str(data.get("logo_mode", "none")),
        cached=True,
    )


def _build_cmd(
    py: Path,
    video: Path,
    out: Path,
    *,
    mode: str,
    quality: str,
    rois: list[str] | None,
    brands: list[str] | None,
    verify: bool,
    sheet_path: Path,
    sidecar: Path,
    work_dir: Path | None,
    start_time: float,
    duration_limit: float | None,
    hw: bool,
) -> list[str]:
    cmd = [
        str(py), "-m", "vidclean.cli", "clean", str(video),
        "--out", str(out),
        "--mode", mode,
        "--quality", quality,
        "--sheet", str(sheet_path),
        "--report", str(sidecar),
        "--json",
    ]
    if work_dir is not None:
        cmd += ["--work-dir", str(work_dir)]
    for roi in (rois or ()):
        cmd += ["--roi", roi]
    if brands:
        cmd += ["--brands", ",".join(brands)]
    if start_time > 0:
        cmd += ["--start", str(start_time)]
    if duration_limit is not None and duration_limit > 0:
        cmd += ["--duration", str(duration_limit)]
    if not verify:
        cmd.append("--no-verify")
    if hw:
        cmd.append("--hw")
    return cmd


def clean_video(
    video: Path,
    out: Path | None = None,
    *,
    mode: str = "auto",
    quality: str = "invisible",
    rois: list[str] | None = None,
    brands: list[str] | None = None,
    verify: bool = True,
    cache_dir: Path | None = None,
    work_dir: Path | None = None,
    start_time: float = 0.0,
    duration_limit: float | None = None,
    hw: bool = False,
    force: bool = False,
    log=print,
) -> CleanResult:
    """Clean watermarks from `video` using Video 12 v3 invisible-grade standards with caching."""
    src = video.expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"video not found: {src}")
    dst = out.expanduser().resolve() if out is not None else (
        (cache_dir.expanduser().resolve() / f"{src.stem}.clean.mp4") if cache_dir else src.with_name(f"{src.stem}_clean.mp4")
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    sidecar = dst.with_name(f"{dst.stem}.clean.json")
    sheet_path = dst.with_name(f"{dst.stem}_verify.jpg")
    key = _cache_key(src, mode, quality, rois, brands, start_time, duration_limit)

    if not force:
        hit = _load_cached(dst, sidecar, key)
        if hit is not None:
            log(f"clean: cached PASS -> {dst.name}")
            return hit

    py = find_vidclean_python()
    if py is None:
        raise RuntimeError(
            "vidclean runtime not found. Run `bash scripts/setup-vidclean.sh` "
            "or set CINETOKEN_VIDCLEAN_PYTHON to your vidclean venv Python."
        )

    cmd = _build_cmd(
        py, src, dst,
        mode=mode, quality=quality, rois=rois, brands=brands, verify=verify,
        sheet_path=sheet_path, sidecar=sidecar, work_dir=work_dir,
        start_time=start_time, duration_limit=duration_limit, hw=hw,
    )
    with heavy(f"clean {src.name}", log=log):
        env = {
            **os.environ,
            "PYTORCH_MPS_HIGH_WATERMARK_RATIO": "0.45",
            "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.25",
        }
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        assert proc.stderr is not None and proc.stdout is not None
        for line in proc.stderr:
            stripped = line.rstrip()
            if stripped:
                log(stripped)
        stdout_text = proc.stdout.read().strip()
        rc = proc.wait()

    if not stdout_text:
        raise RuntimeError(f"vidclean exited {rc} with no JSON output")
    last_line = stdout_text.splitlines()[-1]
    try:
        data = json.loads(last_line)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"vidclean returned invalid JSON (rc={rc}): {last_line[:300]}") from exc

    data["cache_key"] = key
    sidecar.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    if rc not in (0, 1):
        raise RuntimeError(f"vidclean failed (rc={rc}): {data}")

    sheet = Path(data["verify_sheet"]) if data.get("verify_sheet") else None
    if sheet is not None and not sheet.exists():
        sheet = None
    return CleanResult(
        output=Path(data["output"]),
        report_path=sidecar,
        verify_sheet=sheet,
        verdict=str(data.get("verdict", "FAIL")),
        engine=str(data.get("engine", "unknown")),
        elapsed_s=float(data.get("elapsed_s", 0.0)),
        metrics=dict(data.get("metrics") or {}),
        logo_mode=str(data.get("logo_mode", "none")),
        cached=False,
    )


def format_report(res: CleanResult) -> str:
    """Compact 5-8 line summary for CLI & MCP responses."""
    m = res.metrics or {}
    ff = m.get("ffprobe") or {}
    tag = "cached" if res.cached else f"{res.elapsed_s:.1f}s"
    lines = [
        f"clean {res.verdict}: {res.output.name} ({res.engine}/{res.logo_mode}, {tag})",
    ]
    if ff:
        lines.append(
            f"  spec: {ff.get('width')}x{ff.get('height')} {ff.get('fps')}fps "
            f"dur={ff.get('duration')}s audio={ff.get('has_audio')}"
        )
    if "brand_hits" in m:
        lines.append(
            f"  qa: brand_hits={m.get('brand_hits')} icon_hits={m.get('icon_hits')} "
            f"residual_p95={m.get('residual_p95')} max={m.get('residual_max')} "
            f"flicker={m.get('flicker_ratio')}"
        )
    fid = m.get("fidelity")
    if isinstance(fid, dict):
        lines.append(
            f"  fidelity: passed={fid.get('passed')} psnr={fid.get('avg_psnr')} "
            f"ssim={fid.get('avg_ssim')} drift={fid.get('max_bgr_drift')}"
        )
    if res.report_path and res.report_path.exists():
        try:
            side = json.loads(res.report_path.read_text(encoding="utf-8"))
            if side.get("vlm_mode") == "agent":
                lines.append(
                    "  next (v3.2 SOP): plan-sheets -> validate-plan -> render-patches -> "
                    "audit-patches -> finalize (see docs/VIDCLEAN_HANDOFF_SOP.md)"
                )
        except (OSError, json.JSONDecodeError):
            pass
    lines.append(f"  out: {res.output}")
    if res.verify_sheet:
        lines.append(f"  sheet: {res.verify_sheet}")
    return "\n".join(lines)
