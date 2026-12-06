"""`ct setup` (models + asset library + environment check) and `ct init` (a new project).

Both are idempotent. `ct setup` only downloads what is missing; `ct init` never
overwrites an existing file.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from .project import home

UA = "cinetoken-setup/0.2 (open-source video tool)"
MODELS = {
    # file: (url, approx MB, licence)
    "kokoro-v1.0.onnx": ("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx", 326, "Apache-2.0"),
    "voices-v1.0.bin": ("https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin", 28, "Apache-2.0"),
    "face_detection_yunet_2023mar.onnx": ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx", 0.3, "MIT"),
    "depth_anything_v2_small.onnx": ("https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx", 99, "Apache-2.0"),
}


def _download(url: str, dest: Path, log) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(dest)
    log(f"  downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")


def doctor() -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []
    for b in ("ffmpeg", "ffprobe"):
        p = shutil.which(b)
        hint = "install: winget install Gyan.FFmpeg" if sys.platform == "win32" else "install: brew install ffmpeg"
        out.append((b, bool(p), p or hint))
    if shutil.which("ffmpeg"):
        v = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        out.append(("libx264", "libx264" in v, "needed for final renders"))
        if sys.platform == "darwin":
            out.append(("h264_videotoolbox", "videotoolbox" in v, "fast previews on macOS (optional)"))
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as pw:
            try:
                pw.chromium.launch(channel="chrome", headless=True).close()
                out.append(("chrome (motion graphics)", True, "system Chrome"))
            except Exception:
                pw.chromium.launch(headless=True).close()
                out.append(("chrome (motion graphics)", True, "playwright chromium"))
    except Exception as e:
        out.append(("chrome (motion graphics)", False, f"install Google Chrome or run: playwright install chromium ({type(e).__name__})"))
    for name in MODELS:
        p = home() / "models" / name
        out.append((f"model {name}", p.exists(), str(p) if p.exists() else "ct setup downloads it"))
    for mod, why in (("faster_whisper", "ct ingest speech / ct quote"), ("scenedetect", "ct ingest scenes"), ("kokoro_onnx", "ct voice")):
        import importlib.util

        if importlib.util.find_spec(mod):  # find, don't import: PyAV and OpenCV must not share a process
            out.append((mod, True, why))
        else:
            out.append((mod, False, f"pip install 'cinetoken[full]' ({why})"))
    reg = home() / "assets" / "registry.toon"
    out.append(("asset library", reg.exists(), str(reg.parent) if reg.exists() else "ct setup builds it"))
    return out


def setup(skip_models: bool = False, log=print) -> list[tuple[str, bool, str]]:
    if not skip_models:
        for name, (url, mb, lic) in MODELS.items():
            p = home() / "models" / name
            if not p.exists():
                log(f"  fetching {name} (~{mb} MB, {lic})")
                _download(url, p, log)
    from .assets import init_assets

    if not (home() / "assets" / "registry.toon").exists():
        init_assets(log=log)
    return doctor()


EDIT_TEMPLATE = """title: "{title}"
rig: essay_noir
aspect: 16:9
fps: 24
pace: tight
guard: strict
bgm: drone_dark|duck=carve
shots[0]{{at,vis,cam,cut,mg,sfx}}:
"""

AGENTS_MD = """# This folder is a CineToken video project

Edit video by writing `edit.cine`; never call ffmpeg directly.
Read the skill `cinetoken-omni` (it routes to one mode file) or the MCP server instructions for the DSL.

Loop: `ct voice script/<name>.txt` -> `ct ingest media` -> read `manifest.toon` ->
`ct look <film> <range>` / `ct quote <film> "<line>"` -> write `edit.cine` -> `ct lint edit.cine` ->
`ct preview edit.cine` (read renders/sheets/*.png) -> `ct critique edit.cine` -> `ct patch edit.cine <row> "<row>"` ->
`ct qa edit.cine --render`. Done = `ct qa` prints `verdict: PASS` (skill file QUALITY.md). Never upload on FAIL.
Full-length walkthrough (10-30 min): cues in the script, then `ct draft --vo vo_<name> --out <name>.cine` writes the rows
(skill craft/long-form.md section 8; step-by-step: the engine's docs/ANTIGRAVITY.md). More than one narration file in
this folder: every .cine names its own with `vo: vo_<name>`.
Shorts: `short_01.cine` in this folder (`aspect: 9:16`) -> renders/short_01.final.mp4; package renders/yt/<stem>.md.

Layout: media/film (feature films, auto-transcribed), media/broll, media/img, media/vo (narration),
media/music, script/ (#s01 [cue] sentence), renders/ (outputs), .cinetoken/ (cache; safe to delete).
Fair-use guard and YPP notes: lint E30x/W30x are editorial discipline, not legal advice; never add Content ID evasion.
"""


def init_project(root: Path, title: str = "Untitled", log=print) -> list[Path]:
    made: list[Path] = []
    root.mkdir(parents=True, exist_ok=True)
    for d in ("media/film", "media/broll", "media/img", "media/vo", "media/music", "script", "renders"):
        (root / d).mkdir(parents=True, exist_ok=True)
    files = {
        "edit.cine": EDIT_TEMPLATE.format(title=title),
        "AGENTS.md": AGENTS_MD,
        "CLAUDE.md": "@AGENTS.md\n",
        "script/script.txt": "# #s01 [cue] First sentence, inside a specific frame or contradiction.\n",
        ".mcp.json": json.dumps({"mcpServers": {"cinetoken": {"command": str(Path(sys.executable).with_name("ct.exe" if sys.platform == "win32" else "ct")), "args": ["mcp"]}}}, indent=2, ensure_ascii=False) + "\n",
        ".gitignore": ".cinetoken/\nrenders/\n",
    }
    for rel, text in files.items():
        p = root / rel
        if not p.exists():
            p.write_text(text)
            made.append(p)
    log(f"project: {root} ({len(made)} files created)")
    return made
