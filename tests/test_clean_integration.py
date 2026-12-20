"""Tests for CineToken <-> vidclean watermark removal integration."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from cinetoken import clean, mcp_server


def test_doctor_reports_runtime_and_weights(monkeypatch):
    info = clean.doctor()
    assert {
        "runtime",
        "weights_dir",
        "ffmpeg_ready",
        "propainter_ready",
        "lama_ready",
        "sam2_ready",
        "gemini_api_configured",
        "zero_api_mode",
        "ok",
    } <= set(info)
    assert isinstance(info["ok"], bool)
    assert isinstance(info["ffmpeg_ready"], bool)
    assert isinstance(info["sam2_ready"], bool)
    assert info["zero_api_mode"] is True

    # Ensure doctor()["ok"] fails honestly when sam2 checkpoint is missing
    monkeypatch.setattr(clean, "WEIGHTS_DIR", Path("/nonexistent-vidclean-weights-check"))
    missing = clean.doctor()
    assert missing["sam2_ready"] is False
    assert missing["ok"] is False


def test_cache_key_and_cached_pass_short_circuit(tmp_path: Path):
    src = tmp_path / "raw.mp4"
    src.write_bytes(b"fake-video-bytes")
    out = tmp_path / "clean.mp4"
    out.write_bytes(b"fake-clean-bytes")
    sheet = tmp_path / "clean_verify.jpg"
    sheet.write_bytes(b"jpg")
    key = clean._cache_key(src, "auto", "invisible", None, None, 0.0, None)
    sidecar = out.with_name(f"{out.stem}.clean.json")
    sidecar.write_text(json.dumps({
        "cache_key": key,
        "verdict": "PASS",
        "engine": "tracked_dual",
        "logo_mode": "propainter",
        "verify_sheet": str(sheet),
        "vlm_mode": "agent",
        "metrics": {
            "brand_hits": 0,
            "residual_p95": 0.08,
            "fidelity": {"passed": True, "avg_psnr": 46.1, "avg_ssim": 0.986, "max_bgr_drift": 0.52},
        },
    }))
    res = clean.clean_video(src, out=out, mode="auto", quality="invisible", force=False)
    assert res.cached is True
    assert res.verdict == "PASS"
    assert res.engine == "tracked_dual"
    assert res.logo_mode == "propainter"
    assert res.verify_sheet == sheet
    txt = clean.format_report(res)
    assert "clean PASS" in txt and "cached" in txt and "brand_hits=0" in txt
    assert "fidelity: passed=True psnr=46.1 ssim=0.986 drift=0.52" in txt
    assert "docs/VIDCLEAN_HANDOFF_SOP.md" in txt


def test_cli_clean_help():
    proc = subprocess.run([sys.executable, "-m", "cinetoken", "clean", "--help"], capture_output=True, text=True, check=True)
    assert "--quality" in proc.stdout
    assert "--doctor" in proc.stdout
    assert "--json" in proc.stdout


def test_mcp_registers_ct_clean():
    srv = mcp_server.build_server()
    names = {t.name for t in srv._tool_manager.list_tools()}
    assert "ct_clean" in names
    assert "ct_clean" in mcp_server.INSTRUCTIONS
