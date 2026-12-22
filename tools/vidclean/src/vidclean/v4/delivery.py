"""Post-encode verification, content-addressed reports and reviewable candidates."""

from __future__ import annotations

import json
import time
from pathlib import Path

from vidclean.probe import probe_video
from vidclean.v4.artifacts import audit_encoded_video
from vidclean.v4.gates import gate_structure
from vidclean.v4.io import final_encode
from vidclean.v4.plates import Plates, fingerprint


def write_report(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=str))
    tmp.replace(path)


def validate_paths(src: Path, dst: Path) -> None:
    if src.resolve() == dst.resolve() or (dst.exists() and dst.samefile(src)):
        raise ValueError("Input and output must be different files")


def validate_source(src, info):
    """Guard the 8-bit fixed-frame-rate writer against known unsafe conversions."""
    from vidclean.v4.repair import _probe_cfr

    if info.color_transfer in {"smpte2084", "arib-std-b67"} or info.width % 2 or info.height % 2:
        raise ValueError("This output path requires SDR and even frame dimensions")
    if not _probe_cfr(src):
        raise ValueError("Uncertain or variable frame timing. Supply a CFR source before editing.")


def gate_encoded(src: Path, dst: Path, info) -> dict:
    structure = gate_structure(src, dst, info)
    grid = audit_encoded_video(dst)
    exact = probe_video(dst)
    structure["dimensions_fps_ok"] = (info.width, info.height) == (exact.width, exact.height) and abs(
        info.fps - exact.fps
    ) < 0.001
    structure["passed"] &= structure["dimensions_fps_ok"]
    return {"g0_structure": structure, "grid_review": grid, "output_sha256": fingerprint(dst)}


def render_plan(src, dst, work, plan, transform=None, *, crf=15):
    """Apply a reviewed shot manifest. A plan is not proof that all brands were found."""
    src, dst, work = map(lambda p: Path(p).resolve(), (src, dst, work))
    validate_paths(src, dst)
    info = probe_video(src)
    validate_source(src, info)
    if not isinstance(plan, list) or (not plan and transform is None):
        raise ValueError("Expected a non-empty list of shot-local repairs")
    start = time.monotonic()
    plates = Plates(src, plan, work / "plates")
    try:

        def render(t, frame):
            frame = plates.apply(t, frame)
            return transform(t, frame) if transform else frame

        final_encode(src, src, dst, info, crf=crf, preset="fast", transform=render)
    finally:
        plates.close()
    rep = {
        "mode": "shot_plan",
        "input_sha256": fingerprint(src),
        "output": str(dst),
        "plan": plan,
        "anchors_created": plates.generated,
        "cache_hits": plates.hits,
        "donor_rejected": plates.rejected,
        "render_s": round(time.monotonic() - start, 2),
    }
    rep.update(gate_encoded(src, dst, info))
    rep["verdict"] = (
        "REVIEW"
        if rep["g0_structure"]["passed"] and rep["grid_review"]["decode_complete"] and not plates.rejected
        else "FAIL"
    )
    rep["reason"] = "Shot plans require playback review. No brand template was supplied."
    rep["elapsed_s"] = round(time.monotonic() - start, 2)
    write_report(work / "plan_report.json", rep)
    return rep
