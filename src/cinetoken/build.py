"""Orchestration shared by the CLI and the MCP server: lint -> video -> audio -> mux."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import captions, ffmpeg
from .audio import render_audio
from .issues import Issue, has_errors
from .lint import lint_text
from .preview import contact_sheets
from .project import Project
from .render import concat, render_video, settings_for


@dataclass
class BuildResult:
    ok: bool
    issues: list[Issue]
    output: Path | None = None
    sheets: list[Path] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def build(project: Project, text: str, mode: str, *, encoder: str | None = None, out_name: str | None = None, log: Callable[[str], None] = print) -> BuildResult:
    t0 = time.time()
    ingest = project.load_ingest()
    edit, tl, issues = lint_text(text, ingest)
    if has_errors(issues) or tl is None or edit is None or ingest is None:
        return BuildResult(False, issues)
    if tl.height > tl.width:
        from .reframe import reframe_vertical

        reframe_vertical(tl, ingest, project.cache, log=log)
    s = settings_for(tl, mode, encoder)
    log(f"render {mode} {s.width}x{s.height}@{s.fps} encoder={s.encoder} shots={len(tl.vsegs)} dur={tl.duration:.1f}s")
    paths, vstats = render_video(tl, ingest, s, project.cache, log=log)
    log(f"  video: {vstats.misses} rendered, {vstats.hits} cached ({vstats.seconds:.1f}s, 3D {vstats.s3d_seconds:.1f}s, graphics {vstats.mg_seconds:.1f}s)")
    t1 = time.time()
    audio, astats = render_audio(tl, ingest, edit, project.cache)
    log(f"  audio: {'cached' if astats['cached'] else 'mixed'} sfx={astats.get('sfx', 0)} quotes={astats.get('quotes', 0)} I={astats['I']:.1f} LUFS TP={astats['TP']:.1f} dBFS ({time.time() - t1:.1f}s)")
    out = project.renders / (out_name or f"{mode}.mp4")
    subs_overlay = None
    if edit.burn_subs != "none":
        subs_overlay = captions.render_overlay(edit, tl, ingest, edit.burn_subs, s.width, s.height, project.cache / f"subs_{out.stem}_{edit.burn_subs}")
    concat(paths, audio, out, subs_overlay=subs_overlay, s=s)
    sheets: list[Path] = []
    if mode == "preview":
        sheets = contact_sheets(out, tl, edit, project.renders / "sheets")
    stats = {
        "seconds": round(time.time() - t0, 2),
        "segments_rendered": vstats.misses,
        "segments_cached": vstats.hits,
        "rendered_rows": vstats.rendered_rows,
        "frames": tl.total_frames,
        "duration": round(tl.duration, 3),
        "loudness": {k: astats[k] for k in ("I", "TP")},
    }
    return BuildResult(True, issues, out, sheets, stats)


def verify(path: Path, expect_frames: int) -> dict:
    """Post-render facts used by tests and `ct render --verify`."""
    info = ffmpeg.probe(path)
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    frames = ffmpeg.count_frames(path)
    fps = ffmpeg._rate(v.get("avg_frame_rate"))
    loud = ffmpeg.loudness(path)
    return {
        "frames": frames,
        "frames_ok": frames == expect_frames,
        "video_s": frames / fps if fps else 0.0,
        "audio_s": float(a.get("duration", 0.0)),
        "I": loud["I"],
        "TP": loud["TP"],
    }
