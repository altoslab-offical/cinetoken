"""Stage renders into an upload folder: zero extra disk (mv or APFS CoW clone), and only QA-passed video.

A video is staged only when its project's `renders/qa/<stem>.json` says PASS and is newer than the video.
Staging writes `<video>.qa.json` next to the staged file; upload scripts call `upload_allowed()` on that
sidecar, so a FAIL (or a video edited after QA) can never reach YouTube by copying files around.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm"}


class QAGateError(RuntimeError):
    pass


def _clone_or_copy(src: Path, dst: Path, move: bool) -> str:
    if move:
        shutil.move(str(src), str(dst))
        return "moved"
    if sys.platform == "darwin":
        res = subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True, text=True, check=False)
        if res.returncode == 0:
            return "cow_clone"
    shutil.copy2(str(src), str(dst))
    return "copy2_fallback"


def qa_report_for(video: Path) -> Path:
    """renders/<stem>.final.mp4 (or renders/final.mp4) -> renders/qa/<stem>.json"""
    name = video.name
    if name == "final.mp4":
        stem = "edit"
    elif ".final." in name:
        stem = name.split(".final.")[0]
    else:
        stem = video.stem
    return video.parent / "qa" / f"{stem}.json"


def qa_verdict(video: Path) -> tuple[bool, str, dict | None]:
    rep = qa_report_for(video)
    if not rep.exists():
        return False, f"no QA report ({rep}): run ct qa on the edit first", None
    d = json.loads(rep.read_text(encoding="utf-8"))
    if d.get("verdict") != "PASS":
        failed = [c["code"] for c in d.get("checks", []) if not c.get("ok") and not c.get("style")]
        return False, f"QA verdict {d.get('verdict')} (failed: {', '.join(failed) or '?'})", d
    if d.get("video") and Path(d["video"]).resolve() != video.resolve():
        return False, f"QA report is for {d['video']}, not this file", d
    if rep.stat().st_mtime < video.stat().st_mtime:
        return False, "video changed after QA: run ct qa again", d
    return True, "PASS", d


def stage_file(src: Path, dst: Path, *, move: bool = False) -> str:
    """Stage src to dst via move or APFS CoW clone. Video must have a fresh QA PASS; writes the sidecar."""
    src_path, dst_path = Path(src), Path(dst)
    if not src_path.exists():
        raise FileNotFoundError(f"Source file not found: {src_path}")
    report = None
    if src_path.suffix.lower() in VIDEO_EXTS:
        ok, why, report = qa_verdict(src_path)
        if not ok:
            raise QAGateError(f"{src_path.name}: not staged: {why}")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if src_path.resolve() == dst_path.resolve():
        mode = "same"
    else:
        if dst_path.exists() or dst_path.is_symlink():
            dst_path.unlink()
        mode = _clone_or_copy(src_path, dst_path, move)
    if report is not None:
        side = dst_path.with_name(dst_path.name + ".qa.json")
        side.write_text(json.dumps({"verdict": "PASS", "bytes": dst_path.stat().st_size, "edit": report.get("edit"),
                                    "checks": [c["code"] for c in report.get("checks", [])]}, indent=1), encoding="utf-8")
    return mode


def upload_allowed(video: Path | str) -> tuple[bool, str]:
    """For upload scripts: True only for a staged video whose sidecar says PASS and whose bytes match."""
    v = Path(video)
    side = v.with_name(v.name + ".qa.json")
    if not side.exists():
        return False, f"{v.name}: no QA sidecar; stage it with `ct stage` after ct qa PASS"
    d = json.loads(side.read_text(encoding="utf-8"))
    if d.get("verdict") != "PASS":
        return False, f"{v.name}: QA verdict {d.get('verdict')}"
    if d.get("bytes") != v.stat().st_size:
        return False, f"{v.name}: file changed after QA (size differs)"
    return True, "PASS"
