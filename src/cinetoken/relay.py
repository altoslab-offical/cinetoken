"""`ct relay`: hand a large render to YouTube Studio in the agent's browser.

Browser-extension upload tools cap a file at ~10 MB; a full-length master is 1-2 GB. Studio's CSP blocks fetching
localhost directly, so this serves exactly the named files on 127.0.0.1 plus one relay page. Studio opens the page
in a popup (a real click, so it is not blocked), the page fetches the files same-origin and postMessages them back to
the opener pinned to https://studio.youtube.com, and Studio's own upload input receives them via DataTransfer.

Nothing here talks to YouTube: the owner's signed-in browser does the upload, and the owner's go-ahead is still
required (docs/ANTIGRAVITY.md hard rule 1). The server serves only the listed files, only on loopback, and exits
after every file has been fetched once (or after --timeout).
"""

from __future__ import annotations

import http.server
import json
import os
import secrets
import threading
from pathlib import Path

STUDIO = "https://studio.youtube.com"

PAGE = """<!doctype html><meta charset=utf-8><title>ct relay</title><pre id=o>ct relay: loading</pre><script>
(async () => {
  const o = document.getElementById('o'), files = %s;
  if (!window.opener) { o.textContent = 'ERR: open this page from the Studio tab (CT RELAY button)'; return; }
  for (const f of files) {
    const b = await (await fetch(f.url)).blob();
    window.opener.postMessage({ct: f.key, file: new File([b], f.name, {type: f.type})}, '%s');
    o.textContent += '\\nsent ' + f.key + ' ' + b.size;
  }
  o.textContent += '\\ndone';
})().catch(e => { document.getElementById('o').textContent = 'ERR ' + e; });
</script>"""


def _type(p: Path) -> str:
    return {".mp4": "video/mp4", ".mov": "video/quicktime", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".png": "image/png"}.get(p.suffix.lower(), "application/octet-stream")


def plan(video: Path, thumb: Path | None, token: str | None = None) -> list[dict]:
    """Every path carries a random token (only the printed snippet knows it) so no other page can guess the routes."""
    tok = token or secrets.token_urlsafe(16)
    out = [{"key": "video", "path": str(video), "url": f"/{tok}/video", "name": video.name, "type": _type(video),
            "size": video.stat().st_size}]
    if thumb:
        out.insert(0, {"key": "thumb", "path": str(thumb), "url": f"/{tok}/thumb", "name": thumb.name, "type": _type(thumb),
                       "size": thumb.stat().st_size})
    return out


def root(files: list[dict]) -> str:
    return files[0]["url"].rsplit("/", 1)[0] + "/"


def page(files: list[dict]) -> str:
    pub = [{k: f[k] for k in ("key", "url", "name", "type")} for f in files]
    from .htmlsafe import script_json

    return PAGE % (script_json(pub), STUDIO)


def snippets(port: int, files: list[dict]) -> dict[str, str]:
    """JS to run in the Studio tab, in order. Sizes are printed so the agent can compare them."""
    origin = f"http://127.0.0.1:{port}"
    sizes = {f["key"]: f["size"] for f in files}
    return {
        "1_arm": (
            "window.__ct={};window.addEventListener('message',e=>{if(e.origin==='%s'&&e.data&&e.data.ct)"
            "window.__ct[e.data.ct]=e.data.file});const b=document.createElement('button');b.id='ctbtn';"
            "b.textContent='CT RELAY';b.style.cssText='position:fixed;left:10px;top:10px;z-index:999999;"
            "padding:20px;background:#c00;color:#fff;font-size:20px';b.onclick=()=>{window.__ctw=window.open("
            "'%s%s','ctrelay','popup,width=420,height=260')};document.body.appendChild(b);'armed: now CLICK the CT RELAY button'"
        ) % (origin, origin, root(files)),
        "2_check": (
            "JSON.stringify({got:Object.fromEntries(Object.entries(window.__ct||{}).map(([k,f])=>[k,f.size])),"
            "want:%s})" % json.dumps(sizes)
        ),
        "3_video": (
            "window.__ctw&&window.__ctw.close();document.getElementById('ctbtn')?.remove();"
            "const i=[...document.querySelectorAll('input[type=file]')].find(x=>!(x.accept||'').startsWith('image'));"
            "const d=new DataTransfer();d.items.add(window.__ct.video);i.files=d.files;"
            "i.dispatchEvent(new Event('change',{bubbles:true}));'video handed to Studio: '+i.files[0].size"
        ),
        "4_thumb_arm": (
            "window.__ctClick=HTMLInputElement.prototype.click;HTMLInputElement.prototype.click=function(){"
            "if(this.type==='file'&&(this.accept||'').includes('image')){const d=new DataTransfer();"
            "d.items.add(window.__ct.thumb);this.files=d.files;this.dispatchEvent(new Event('change',{bubbles:true}));"
            "HTMLInputElement.prototype.click=window.__ctClick;window.__ctThumb=true;return}"
            "return window.__ctClick.call(this)};'thumb armed: now CLICK the thumbnail Upload file button'"
        ),
        "5_restore": "if(window.__ctClick)HTMLInputElement.prototype.click=window.__ctClick;'restored: '+!!window.__ctThumb",
    }


def serve(files: list[dict], port: int = 8765, timeout: float = 900.0, log=print) -> int:
    """Serve until every file was fetched once (then 3 s grace) or the timeout. Returns files served."""
    routes = {f["url"]: f for f in files}
    home = root(files)
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    body = page(files).encode()
    served: set[str] = set()
    done = threading.Event()

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _head(self, code: int, n: int = 0, ctype: str = "text/plain"):
            self.send_response(code)
            self.send_header("Access-Control-Allow-Origin", STUDIO)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(n))
            self.end_headers()

        def do_GET(self):
            if self.headers.get("Host") not in hosts:  # DNS rebinding: a foreign hostname resolving to 127.0.0.1
                self._head(421)
                return
            if self.path == home:
                self._head(200, len(body), "text/html; charset=utf-8")
                self.wfile.write(body)
                return
            f = routes.get(self.path)
            if not f:
                self._head(404)
                return
            self._head(200, f["size"], f["type"])
            with open(f["path"], "rb") as fh:
                while chunk := fh.read(1 << 20):
                    self.wfile.write(chunk)
            served.add(self.path)
            log(f"relay: sent {f['key']} {f['name']} ({f['size']} bytes)")
            if len(served) == len(routes):
                threading.Timer(3.0, done.set).start()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        done.wait(timeout)
    finally:
        srv.shutdown()
        srv.server_close()
    return len(served)


def check_files(video: str, thumb: str | None) -> tuple[Path, Path | None]:
    v = Path(video).resolve()
    if not v.is_file():
        raise ValueError(f"{video}: no such file")
    th = Path(thumb).resolve() if thumb else None
    if th and not th.is_file():
        raise ValueError(f"{thumb}: no such file")
    if th and os.path.getsize(th) >= 2 * 1024 * 1024:
        raise ValueError(f"{thumb}: thumbnail must be < 2 MB (YouTube limit)")
    return v, th
