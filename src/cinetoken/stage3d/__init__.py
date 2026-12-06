"""Stage3D: real-Z camera moves rendered by WebGL (three.js) in headless Chrome.

The page (stage.html / stage.js) is a deterministic, frame-addressed renderer: Python
sends one JSON spec per shot window, then asks for frame k and reads raw RGB back.
Assets are served from disk through Playwright request interception (no HTTP server,
no file:// CORS problems), and frames come back as lossless PNG data URLs.

Why a browser: Chrome's WebGL on macOS goes through ANGLE -> Metal, i.e. the real GPU,
with no native GL context to manage; three.js gives a scene graph, shadows and PBR
materials. The renderer does its own HDR, motion blur (sub-frame accumulation), depth
of field (thin-lens CoC) and bloom so the result does not depend on three's post stack.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ORIGIN = "http://ct.local"

# Chrome flags: keep the GPU path on in headless mode (ANGLE/Metal on macOS).
CHROME_ARGS = ["--ignore-gpu-blocklist", "--enable-gpu-rasterization", "--use-angle=metal", "--enable-webgl", "--disable-background-timer-throttling",
               "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows"]

CAMS_3D = ("dolly_3d_in", "dolly_3d_full", "pull_to_board", "orbit_parallax", "rack_3d_layers", "dutch_creep_3d")
TRANS_3D = ("whip_fly_3d",)
STAGES = ("darkroom_fog_v1", "noir_board_v1")


class Stage3DError(RuntimeError):
    pass


class Stage3D:
    """One headless Chrome page; reuse it across shots (`with Stage3D() as st: ...`)."""

    def __init__(self) -> None:
        self._pw = None
        self._browser = None
        self._page = None
        self._size = (0, 0)
        self._files: dict[str, Path] = {}
        self._frame: bytes | None = None
        self._lock = threading.Lock()
        self.gl = ""

    def __enter__(self) -> "Stage3D":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if self._browser:
            self._browser.close()
        if self._pw:
            self._pw.stop()
        self._pw = self._browser = self._page = None

    def serve(self, path: Path) -> str:
        """Expose a local file to the page; returns its URL."""
        key = f"{len(self._files):05d}{Path(path).suffix}"
        self._files[key] = Path(path)
        return f"{ORIGIN}/m/{key}"

    def _route(self, route) -> None:
        url = route.request.url
        rel = url[len(ORIGIN):].split("?", 1)[0]
        if rel.startswith("/m/"):
            p = self._files.get(rel[3:])
        else:
            p = (HERE / rel.lstrip("/")).resolve()
            if HERE not in p.parents and p != HERE:
                p = None
        if p is None or not p.exists():
            route.fulfill(status=404, body="not found")
            return
        ctype = {".js": "text/javascript", ".html": "text/html", ".png": "image/png", ".jpg": "image/jpeg", ".json": "application/json"}.get(p.suffix, "application/octet-stream")
        route.fulfill(status=200, body=p.read_bytes(), headers={"content-type": ctype, "access-control-allow-origin": "*"})

    def _ensure(self, w: int, h: int):
        if self._page is not None and self._size == (w, h):
            return self._page
        if self._pw is None:
            from playwright.sync_api import sync_playwright

            self._pw = sync_playwright().start()
            try:
                self._browser = self._pw.chromium.launch(channel="chrome", headless=True, args=CHROME_ARGS)
            except Exception:
                self._browser = self._pw.chromium.launch(headless=True, args=CHROME_ARGS)
        if self._page is not None:
            self._page.close()
        page = self._browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=1)
        page.route(f"{ORIGIN}/**", self._route)
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{ORIGIN}/stage.html")
        try:
            page.wait_for_function("window.ctReady === true", timeout=20000)
        except Exception as e:
            raise Stage3DError(f"stage page failed to start: {errors or e}") from e
        self._page, self._size, self._errors = page, (w, h), errors
        return page

    def load(self, spec: dict) -> dict:
        page = self._ensure(spec["w"], spec["h"])
        try:
            res = page.evaluate("s => window.ctLoad(s)", spec)
        except Exception as e:
            raise Stage3DError(f"ctLoad failed ({spec.get('cam')}): {e}; page errors: {self._errors[-3:]}") from e
        self.gl = res.get("gl", "")
        return res

    def frame(self, k: int) -> tuple[np.ndarray, dict]:
        """Render frame k of the loaded spec -> (H, W, 3) uint8 RGB, info.

        Pixels come back as a lossless PNG data URL: measured on an M3 at 1080p this is
        ~75 ms round trip, vs ~380 ms for a raw 8 MB POST through request interception
        and ~390 ms for a CDP PNG screenshot."""
        import base64

        import cv2

        info = self._page.evaluate("k => window.ctFrame(k).then(i => Object.assign(i, {png: document.getElementById('c').toDataURL('image/png')}))", k)
        raw = base64.b64decode(info.pop("png").split(",", 1)[1])
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (self._size[1], self._size[0]):
            raise Stage3DError(f"bad frame from stage (k={k})")
        return bgr[:, :, ::-1], info

    def render(self, spec: dict, frames: int, log=None) -> np.ndarray:
        self.load(spec)
        out = np.empty((frames, spec["h"], spec["w"], 3), np.uint8)
        for k in range(frames):
            out[k], info = self.frame(k)
            if log and k % 24 == 0:
                log(f"  stage3d {spec['cam']} {k}/{frames} subframes={info['n']}")
        return out


def spec_json(spec: dict) -> str:
    return json.dumps(spec, sort_keys=True)
