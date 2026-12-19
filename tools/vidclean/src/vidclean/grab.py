"""Playwright stream interception and yt-dlp/ffmpeg downloading."""

from __future__ import annotations

import http.cookiejar
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin, urlparse

from playwright.sync_api import sync_playwright


class AccessBlockedError(RuntimeError):
    """Raised when login wall, paywall, DRM, or anti-bot gate blocks clean access."""


@dataclass(slots=True)
class StreamVariant:
    url: str
    bandwidth: int = 0
    width: int = 0
    height: int = 0
    codecs: str = ""

    @property
    def score(self) -> tuple[int, int, int]:
        return (self.width * self.height, self.bandwidth, 1 if ".m3u8" in self.url else 0)


@dataclass(slots=True)
class StreamCapture:
    page_url: str
    title: str
    expected_duration_s: float | None
    stream_url: str
    stream_type: str  # m3u8 | mp4 | other
    headers: dict[str, str] = field(default_factory=dict)
    variants: list[StreamVariant] = field(default_factory=list)
    selected_variant: StreamVariant | None = None
    dom_watermark_hints: list[str] = field(default_factory=list)


def _parse_iso8601_duration(val: str | None) -> float | None:
    if not val:
        return None
    m = re.match(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?$", val.strip())
    if not m:
        return None
    h = int(m.group(1) or 0)
    mins = int(m.group(2) or 0)
    sec = float(m.group(3) or 0.0)
    return h * 3600 + mins * 60 + sec


def _load_netscape_cookies(cookies_path: Path) -> list[dict]:
    jar = http.cookiejar.MozillaCookieJar(str(cookies_path))
    jar.load(ignore_discard=True, ignore_expires=True)
    out = []
    for c in jar:
        out.append(
            {
                "name": c.name,
                "value": c.value,
                "domain": c.domain,
                "path": c.path or "/",
                "secure": bool(c.secure),
                "httpOnly": False,
                **({"expires": float(c.expires)} if c.expires else {}),
            }
        )
    return out


def _parse_master_m3u8(text: str, base_url: str) -> list[StreamVariant]:
    if "#EXT-X-STREAM-INF" not in text:
        return []
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    variants: list[StreamVariant] = []
    for idx, ln in enumerate(lines):
        if not ln.startswith("#EXT-X-STREAM-INF:"):
            continue
        meta = ln.split(":", 1)[1]
        bw_m = re.search(r"BANDWIDTH=(\d+)", meta)
        res_m = re.search(r"RESOLUTION=(\d+)x(\d+)", meta)
        codec_m = re.search(r'CODECS="([^"]+)"', meta)
        # Find next non-comment line
        uri = ""
        for j in range(idx + 1, len(lines)):
            if not lines[j].startswith("#"):
                uri = urljoin(base_url, lines[j])
                break
        if uri:
            variants.append(
                StreamVariant(
                    url=uri,
                    bandwidth=int(bw_m.group(1)) if bw_m else 0,
                    width=int(res_m.group(1)) if res_m else 0,
                    height=int(res_m.group(2)) if res_m else 0,
                    codecs=codec_m.group(1) if codec_m else "",
                )
            )
    variants.sort(key=lambda v: v.score, reverse=True)
    return variants


def _fetch_text_with_headers(url: str, headers: dict[str, str], cookies_path: Path | None) -> str | None:
    cmd = ["curl", "-sL", "-m", "15", url]
    for k in ("User-Agent", "Referer", "Origin", "Cookie"):
        if k in headers and headers[k]:
            cmd.extend(["-H", f"{k}: {headers[k]}"])
    if cookies_path and cookies_path.exists():
        cmd.extend(["-b", str(cookies_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    return proc.stdout


def _check_access_block(html_text: str, page_title: str) -> str | None:
    low = (page_title + "\n" + html_text[:20000]).lower()
    if any(
        sig in low
        for sig in (
            "just a moment...",
            "cf-turnstile",
            "challenges.cloudflare.com",
            "verify you are human",
            "g-recaptcha",
            "hcaptcha",
        )
    ):
        return "Detected anti-bot / CAPTCHA challenge (Turnstile/Cloudflare/reCAPTCHA)."
    return None


def intercept_stream(
    url: str,
    cookies_path: Path | None = None,
    timeout_s: float = 25.0,
) -> StreamCapture:
    """Open URL in Playwright, intercept highest-quality m3u8/mp4 stream, never bypass gates."""
    is_mobile = "__view=mobile" in url or "m." in urlparse(url).netloc
    ua = (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 17_5 like Mac OS X) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Mobile/15E148 Safari/604.1"
        if is_mobile
        else "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
    viewport = {"width": 390, "height": 844} if is_mobile else {"width": 1280, "height": 800}

    candidates: list[dict] = []
    drm_detected = False

    with sync_playwright() as p:
        launch_kwargs: dict = {"headless": True}
        if Path("/Applications/Google Chrome.app").exists():
            launch_kwargs["channel"] = "chrome"
        browser = p.chromium.launch(**launch_kwargs)
        context = browser.new_context(
            user_agent=ua,
            viewport=viewport,
            is_mobile=is_mobile,
            has_touch=is_mobile,
        )
        if cookies_path and cookies_path.exists():
            context.add_cookies(_load_netscape_cookies(cookies_path))

        page = context.new_page()

        def _on_response(resp) -> None:
            nonlocal drm_detected
            r_url = resp.url
            low_url = r_url.lower()
            ctype = (resp.headers.get("content-type") or "").lower()
            if any(k in low_url for k in ("widevine", "fairplay", "license", ".key")) and ".m3u8" not in low_url:
                if "license" in low_url or "widevine" in low_url:
                    drm_detected = True
            is_m3u8 = ".m3u8" in low_url or "mpegurl" in ctype
            is_mp4 = (".mp4" in low_url or "video/mp4" in ctype) and "blob:" not in low_url
            if (is_m3u8 or is_mp4) and resp.status in (200, 206):
                req_headers = dict(resp.request.headers)
                body_text = ""
                if is_m3u8:
                    try:
                        body_text = resp.text()
                    except Exception:
                        body_text = ""
                candidates.append(
                    {
                        "url": r_url,
                        "type": "m3u8" if is_m3u8 else "mp4",
                        "headers": req_headers,
                        "body": body_text,
                        "is_master": "#EXT-X-STREAM-INF" in body_text,
                        "has_key": "#EXT-X-KEY" in body_text and "METHOD=NONE" not in body_text,
                        "size": int(resp.headers.get("content-length") or 0),
                    }
                )

        page.on("response", _on_response)
        page.goto(url, wait_until="domcontentloaded", timeout=int(timeout_s * 1000))

        # Wait briefly for async player scripts
        try:
            page.wait_for_load_state("networkidle", timeout=8000)
        except Exception:
            pass

        html_text = page.content()
        page_title = page.title()
        block_reason = _check_access_block(html_text, page_title)
        if block_reason:
            browser.close()
            raise AccessBlockedError(block_reason)

        # Extract ld+json metadata (title & duration)
        expected_dur: float | None = None
        video_title = page_title.split("-")[0].strip() or "video"
        for m in re.findall(r'<script[^>]*ld\+json[^>]*>(.*?)</script>', html_text, re.I | re.S):
            try:
                doc = json.loads(m)
                graph = doc.get("@graph", [doc]) if isinstance(doc, dict) else []
                for node in graph:
                    if isinstance(node, dict) and node.get("@type") == "VideoObject":
                        if node.get("name"):
                            video_title = str(node["name"]).strip()
                        expected_dur = _parse_iso8601_duration(node.get("duration")) or expected_dur
            except Exception:
                pass

        # Attempt clicking play controls on main page and iframes if no media captured yet
        def _try_trigger_play() -> None:
            selectors = [
                ".dplayer-play-icon",
                ".vjs-big-play-button",
                ".art-state",
                ".xgplayer-start",
                "button[aria-label*='play' i]",
                "video",
            ]
            for frame in page.frames:
                for sel in selectors:
                    try:
                        loc = frame.locator(sel).first
                        if loc.count() > 0 and loc.is_visible(timeout=500):
                            loc.click(timeout=1000, force=True)
                    except Exception:
                        pass

        if not candidates:
            _try_trigger_play()
            deadline_ms = int(timeout_s * 1000)
            elapsed = 0
            while not candidates and elapsed < deadline_ms:
                page.wait_for_timeout(500)
                elapsed += 500
                if elapsed in (2000, 5000):
                    _try_trigger_play()

        # Also inspect DOM video.src and watermark overlay hints across all frames
        dom_videos: list[str] = []
        dom_wm_hints: list[str] = []
        login_hints: list[str] = []
        for frame in page.frames:
            try:
                info = frame.evaluate(
                    """() => {
                        const vids = [...document.querySelectorAll('video, video source')]
                            .map(el => el.currentSrc || el.src || '')
                            .filter(Boolean);
                        const wm = [...document.querySelectorAll('[class*="watermark" i], [id*="watermark" i], [class*="logo" i]')]
                            .slice(0, 8)
                            .map(el => `${el.tagName}:${el.id || el.className}`);
                        const txt = (document.body?.innerText || '').slice(0, 4000);
                        return { vids, wm, txt };
                    }"""
                )
                dom_videos.extend(info.get("vids", []))
                dom_wm_hints.extend(info.get("wm", []))
                txt = info.get("txt", "")
                if any(k in txt for k in ("登录观看完整", "开通VIP", "付费观看", "試看結束", "试看结束")):
                    login_hints.append(txt[:160])
            except Exception:
                pass

        # Grab browser cookies string for curl/yt-dlp fallback
        cookie_header = "; ".join(f"{c['name']}={c['value']}" for c in context.cookies())
        browser.close()

    if drm_detected:
        raise AccessBlockedError("DRM stream detected (Widevine/FairPlay); refusing to bypass.")

    for vsrc in dom_videos:
        if vsrc.startswith("http") and not any(c["url"] == vsrc for c in candidates):
            candidates.append(
                {
                    "url": vsrc,
                    "type": "m3u8" if ".m3u8" in vsrc.lower() else "mp4",
                    "headers": {"Referer": url, "User-Agent": ua, "Cookie": cookie_header},
                    "body": "",
                    "is_master": False,
                    "has_key": False,
                    "size": 0,
                }
            )

    if not candidates:
        extra = f" Hints: {login_hints[0]}" if login_hints else ""
        raise AccessBlockedError(
            f"Could not intercept a standard .m3u8/.mp4 stream from {url}.{extra}"
        )

    # Prefer master m3u8 first, then non-preview m3u8, then largest mp4
    candidates.sort(
        key=lambda c: (
            1 if c["is_master"] else 0,
            1 if c["type"] == "m3u8" else 0,
            c["size"],
        ),
        reverse=True,
    )
    chosen = candidates[0]
    headers = {
        k: v
        for k, v in chosen["headers"].items()
        if k.lower() in {"referer", "origin", "user-agent", "cookie"}
    }
    if cookie_header and "cookie" not in {k.lower() for k in headers}:
        headers["Cookie"] = cookie_header
    if "referer" not in {k.lower() for k in headers}:
        headers["Referer"] = url
    if "user-agent" not in {k.lower() for k in headers}:
        headers["User-Agent"] = ua

    variants: list[StreamVariant] = []
    selected_variant: StreamVariant | None = None
    stream_url = chosen["url"]
    stream_type = chosen["type"]

    if stream_type == "m3u8":
        m3u8_text = chosen["body"] or _fetch_text_with_headers(stream_url, headers, cookies_path) or ""
        if "#EXT-X-STREAM-INF" in m3u8_text:
            variants = _parse_master_m3u8(m3u8_text, stream_url)
            if variants:
                selected_variant = variants[0]
                stream_url = selected_variant.url

    return StreamCapture(
        page_url=url,
        title=video_title,
        expected_duration_s=expected_dur,
        stream_url=stream_url,
        stream_type=stream_type,
        headers=headers,
        variants=variants,
        selected_variant=selected_variant,
        dom_watermark_hints=list(dict.fromkeys(dom_wm_hints)),
    )


def download_stream(
    capture: StreamCapture,
    out_path: Path,
    cookies_path: Path | None = None,
) -> Path:
    """Download captured stream losslessly using yt-dlp with ffmpeg fallback."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ytdlp_cmd = [
        "yt-dlp",
        "--no-part",
        "--concurrent-fragments",
        "8",
        "--merge-output-format",
        "mp4",
        "-o",
        str(out_path),
    ]
    for k, v in capture.headers.items():
        if v:
            ytdlp_cmd.extend(["--add-header", f"{k}:{v}"])
    if cookies_path and cookies_path.exists():
        ytdlp_cmd.extend(["--cookies", str(cookies_path)])
    ytdlp_cmd.append(capture.stream_url)

    proc = subprocess.run(ytdlp_cmd, capture_output=True, text=True)
    if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 10_000:
        return out_path

    # Fallback to ffmpeg direct stream copy
    hdr_lines = "".join(f"{k}: {v}\r\n" for k, v in capture.headers.items() if v)
    ff_cmd = ["ffmpeg", "-y"]
    if hdr_lines:
        ff_cmd.extend(["-headers", hdr_lines])
    ff_cmd.extend(["-i", capture.stream_url, "-c", "copy", "-movflags", "+faststart", str(out_path)])
    ff_proc = subprocess.run(ff_cmd, capture_output=True, text=True)
    if ff_proc.returncode != 0 or not out_path.exists():
        raise RuntimeError(
            f"Download failed.\nyt-dlp: {proc.stderr[-600:]}\nffmpeg: {ff_proc.stderr[-600:]}"
        )
    return out_path
