"""Motion graphics: parametric HTML/CSS components rendered frame-exactly in headless Chrome.

Same architecture as HyperFrames (HTML + a deterministic frame clock + alpha frames),
without a Node toolchain: Playwright drives the system Chrome, every CSS animation is
paused and *seeked* to t = f / fps before each screenshot, so a frame is a pure
function of (component, args, duration, size). Output: an RGBA PNG sequence that the
segment renderer overlays after grading (graphics are never colour-graded).

Speed: a 1080p alpha screenshot costs ~130 ms on an M3, so frames outside a
component's animated intervals (`active`) are hard links to the last rendered frame;
a 4 s title renders ~30 real frames, not 120.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from .htmlsafe import script_json
from .model import Mg

VERSION = "mg-v1"

THEMES = {
    "essay": {"accent": "#E9C46A", "ink": "#F5F1E8", "dim": "rgba(8,8,10,.66)", "paper": "#F3EFE6", "warn": "#D64045"},
    "thriller": {"accent": "#D64045", "ink": "#F2F2F2", "dim": "rgba(5,6,8,.72)", "paper": "#EDEAE3", "warn": "#D64045"},
    "clean": {"accent": "#3A86FF", "ink": "#FFFFFF", "dim": "rgba(10,12,16,.6)", "paper": "#FFFFFF", "warn": "#E63946"},
}

BASE_CSS = """
*{box-sizing:border-box;margin:0;padding:0}
html,body{background:transparent;overflow:hidden}
#stage{position:absolute;left:0;top:0;width:var(--DW);height:var(--DH);transform-origin:0 0;
  font-family:"Avenir Next","Helvetica Neue",Helvetica,Arial,sans-serif;color:var(--ink);
  -webkit-font-smoothing:antialiased;text-rendering:geometricPrecision}
.an{animation-fill-mode:both;animation-play-state:paused}
.cond{font-family:"Avenir Next Condensed","Avenir Next","Helvetica Neue","Bahnschrift",sans-serif;font-stretch:condensed;font-weight:700;text-transform:uppercase}
.serif{font-family:"Didot","Bodoni 72","Baskerville",Georgia,serif}
.book{font-family:"Baskerville","Georgia",serif}
.track{letter-spacing:.32em;text-transform:uppercase;font-weight:600}
.out{animation:fadeOut .38s cubic-bezier(.4,0,1,1) calc(var(--D) - 380ms) both paused}
@keyframes fadeOut{to{opacity:0;transform:translateY(14px)}}
@keyframes fadeIn{from{opacity:0}to{opacity:1}}
@keyframes rise{from{opacity:0;transform:translateY(46px)}to{opacity:1;transform:none}}
@keyframes rise2{from{opacity:0;transform:translateY(105%)}to{opacity:1;transform:none}}
@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@keyframes growY{from{transform:scaleY(0)}to{transform:scaleY(1)}}
@keyframes pop{0%{opacity:0;transform:scale(.82)}60%{opacity:1;transform:scale(1.035)}100%{opacity:1;transform:scale(1)}}
@keyframes slam{0%{opacity:0;transform:rotate(-8deg) scale(1.9)}70%{opacity:1;transform:rotate(-8deg) scale(.97)}100%{opacity:.92;transform:rotate(-8deg) scale(1)}}
@keyframes ring{from{opacity:0;transform:translate(-50%,-50%) scale(1.35)}to{opacity:1;transform:translate(-50%,-50%) scale(1)}}
@keyframes sweep{from{background-size:0% 100%}to{background-size:100% 100%}}
@keyframes slideL{from{opacity:0;transform:translateX(-40px)}to{opacity:1;transform:none}}
"""

# Each component: build(el, a, T, D) in JS. a = args, T = theme, D = duration ms.
# `active` returns animated [start, end] ms intervals; frames elsewhere are reused.
COMPONENTS: dict[str, dict[str, str]] = {
    "hook_title": {
        "active": "[[0,1400],[D-420,D]]",
        "js": r"""
const words=(a[0]||'').split(/\s+/);
el.innerHTML=`<div style="position:absolute;inset:0;background:linear-gradient(${V?'to bottom':'to top'},rgba(0,0,0,.62),rgba(0,0,0,0) 48%)" class="an" data-a="fadeIn .5s ease-out 0s"></div>
<div class="out" style="position:absolute;${V?`left:${SZ.l}px;right:${SZ.r}px;top:${SZ.t+120}px`:'left:120px;right:120px;bottom:120px'}">
 ${a[1]?`<div class="track an" data-a="fadeIn .5s ease-out .15s" style="font-size:26px;color:${T.accent};margin-bottom:18px">${esc(a[1])}</div>`:''}
 <div class="an" data-a="grow .55s cubic-bezier(.22,1,.36,1) 0s" style="width:130px;height:7px;background:${T.accent};transform-origin:0 50%;margin-bottom:26px"></div>
 <div class="cond" style="font-size:${V?(words.join(' ').length>14?96:118):(words.join(' ').length>18?128:156)}px;line-height:.95;letter-spacing:.01em">
 ${words.map((w,i)=>`<span style="display:inline-block;overflow:hidden;vertical-align:bottom;margin-right:.22em"><span class="an" style="display:inline-block" data-a="rise2 .6s cubic-bezier(.22,1,.36,1) ${.08+i*.07}s">${esc(w)}</span></span>`).join('')}
 </div></div>`;""",
    },
    "chapter_card": {
        "active": "[[0,1600],[D-420,D]]",
        "js": r"""
el.innerHTML=`<div style="position:absolute;inset:0;background:radial-gradient(ellipse at 50% 45%,#1b1916 0%,#0c0b0a 70%)"></div>
<div class="out" style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center">
 <div class="track an" data-a="fadeIn .6s ease-out .1s" style="font-size:30px;color:${T.accent}">${esc(a[0]||'')}</div>
 <div class="an" data-a="grow .8s cubic-bezier(.22,1,.36,1) .25s" style="width:260px;height:2px;background:${T.ink};opacity:.55;margin:34px 0 38px"></div>
 <div class="serif an" data-a="rise .9s cubic-bezier(.22,1,.36,1) .4s" style="font-size:${V?92:118}px;font-style:italic;line-height:1.02;max-width:${V?DW-SZ.l-SZ.r:1500}px">${esc(a[1]||'')}</div>
</div>`;""",
    },
    "kw_pop": {
        "active": "[[0,900],[D-420,D]]",
        "js": r"""
el.innerHTML=`<div class="out" style="position:absolute;${V?`left:${SZ.l}px;right:${SZ.r}px;top:50%`:'left:0;right:0;top:63%'};display:flex;flex-direction:column;align-items:center;text-align:center">
 <div class="cond an" data-a="pop .42s cubic-bezier(.34,1.56,.64,1) 0s" style="font-size:${V?((a[0]||'').length>9?96:124):150}px;line-height:1;text-shadow:0 6px 40px rgba(0,0,0,.65),0 2px 6px rgba(0,0,0,.6)">${esc(a[0]||'')}</div>
 <div class="an" data-a="grow .45s cubic-bezier(.22,1,.36,1) .18s" style="width:180px;height:8px;background:${T.accent};margin-top:22px;transform-origin:50% 50%"></div>
</div>`;""",
    },
    "spotlight": {
        "active": "[[0,1300],[D-420,D]]",
        "js": r"""
const g={x:.5,y:.5,r:.18};(a[0]||'').split(',').forEach(kv=>{const[k,v]=kv.split(':');if(k&&v&&!isNaN(+v))g[k.trim()]=+v});
const R=g.r*Math.min(DW,DH), X=g.x*DW, Y=g.y*DH, lw=(a[1]||'').length*25+130;
const right=V?(X+R+12+lw<=DW-SZ.r||X-R-12-lw<SZ.l):g.x<.62;
const lx=right?X+R+70:X-R-70;
el.innerHTML=`<div class="an out" data-a="fadeIn .5s ease-out 0s" style="position:absolute;inset:0;background:radial-gradient(circle ${R*1.08}px at ${X}px ${Y}px,rgba(0,0,0,0) 92%,${T.dim} 100%)"></div>
<div class="an" data-a="ring .55s cubic-bezier(.22,1,.36,1) .2s" style="position:absolute;left:${X}px;top:${Y}px;width:${2*R}px;height:${2*R}px;border:3px solid ${T.ink};border-radius:50%;box-shadow:0 0 0 1px rgba(0,0,0,.3)"></div>
${a[1]?`<div class="out" style="position:absolute;top:${Y-28}px;${right?`left:${X+R+12}px`:`right:${DW-(X-R-12)}px`};display:flex;align-items:center;flex-direction:${right?'row':'row-reverse'}">
 <div class="an" data-a="grow .4s cubic-bezier(.22,1,.36,1) .55s" style="width:58px;height:3px;background:${T.ink};transform-origin:${right?'0':'100%'} 50%"></div>
 <div class="an" data-a="slideL .45s cubic-bezier(.22,1,.36,1) .7s" style="margin:0 18px;padding:14px 24px;background:rgba(10,10,12,.82);border-left:5px solid ${T.accent};font-size:40px;font-weight:600;white-space:nowrap">${esc(a[1])}</div></div>`:''}`;""",
    },
    "quote_card": {
        "active": "[[0,2100],[D-420,D]]",
        "js": r"""
el.innerHTML=`<div class="an out" data-a="fadeIn .4s ease-out 0s" style="position:absolute;inset:0;background:rgba(0,0,0,.42)"></div>
<div class="out" style="position:absolute;${V?`left:${SZ.l}px;width:${DW-SZ.l-SZ.r}px;top:${SZ.t+(DH-SZ.t-SZ.b)/2}px;transform:translateY(-50%)`:'left:50%;top:50%;width:1220px;transform:translate(-50%,-50%)'}">
<div class="an" data-a="rise .6s cubic-bezier(.22,1,.36,1) .05s" style="background:${T.paper};color:#16140f;padding:${V?'44px 46px 38px':'64px 78px 54px'};transform:rotate(-1.4deg);box-shadow:0 30px 80px rgba(0,0,0,.55),0 2px 0 rgba(0,0,0,.15)">
 <div class="book" style="font-size:${V?44:58}px;line-height:1.28"><span class="an" data-a="sweep .9s cubic-bezier(.45,0,.2,1) .75s" style="background-image:linear-gradient(${T.accent}cc,${T.accent}cc);background-repeat:no-repeat;background-position:0 88%;background-size:0% 100%;-webkit-box-decoration-break:clone;padding:0 6px">“${esc(a[0]||'')}”</span></div>
 ${a[1]?`<div class="track an" data-a="fadeIn .5s ease-out .9s" style="font-size:22px;color:#5b564c;margin-top:34px">— ${esc(a[1])}</div>`:''}
</div></div>`;""",
    },
    "split_2x": {
        "active": "[[0,1000],[D-420,D]]",
        "js": r"""
const lab=(t,side)=>`<div class="an out" data-a="slideL .5s cubic-bezier(.22,1,.36,1) ${side?'.12':'0'}s" style="position:absolute;top:${V?SZ.t+24:56}px;${side?'left:calc(50% + 46px)':'left:46px'};padding:12px 22px;background:rgba(10,10,12,.8);border-left:5px solid ${side?T.warn:T.accent}"><span class="track" style="font-size:28px">${esc(t)}</span></div>`;
el.innerHTML=lab(a[0]||'',0)+lab(a[1]||'',1);""",
    },
    "palette_bar": {
        "active": "[[0,1500],[D-420,D]]",
        "js": r"""
const P=CT.palette||[];
el.innerHTML=`<div class="out" style="position:absolute;${V?`left:${SZ.l}px;right:${SZ.r}px;bottom:${SZ.b+40}px;flex-wrap:wrap`:'left:120px;right:120px;bottom:90px'};display:flex;align-items:flex-end;gap:18px">
 <div class="an" data-a="slideL .5s cubic-bezier(.22,1,.36,1) 0s" style="width:${V?'100%':'330px'};margin-right:12px"><div class="track" style="font-size:20px;color:${T.accent}">Palette</div><div class="cond" style="font-size:52px;line-height:1.05;margin-top:8px">${esc(a[0]||'')}</div></div>
 ${P.map((c,i)=>`<div style="flex:1"><div class="an" data-a="growY .55s cubic-bezier(.22,1,.36,1) ${.15+i*.09}s" style="height:120px;background:${c};transform-origin:50% 100%;box-shadow:0 10px 30px rgba(0,0,0,.4)"></div><div class="an" data-a="fadeIn .4s ease-out ${.4+i*.09}s" style="font:600 20px Menlo,monospace;margin-top:12px;opacity:.85">${c.toUpperCase()}</div></div>`).join('')}
</div>`;""",
    },
    "plot_timeline": {
        "active": "[[0,2400],[D-420,D]]",
        "js": r"""
const N=(a[0]||'').split('->').map(s=>s.trim()).filter(Boolean);const W=V?DW-SZ.l-SZ.r-120:1520;const LW=V?Math.min(300,W/Math.max(1,N.length-1)):520;
el.innerHTML=`<div class="an out" data-a="fadeIn .4s ease-out 0s" style="position:absolute;left:0;right:0;bottom:${V?SZ.b-60:0}px;height:420px;background:linear-gradient(to top,rgba(0,0,0,.7),rgba(0,0,0,0))"></div>
<div class="out" style="position:absolute;left:${V?SZ.l+60:200}px;width:${W}px;bottom:${V?SZ.b+160:190}px;height:4px">
 <div class="an" data-a="grow 1.1s cubic-bezier(.45,0,.2,1) .1s" style="position:absolute;inset:0;background:${T.ink};opacity:.7;transform-origin:0 50%"></div>
 ${N.map((t,i)=>{const x=N.length>1?i*W/(N.length-1):W/2;const last=i===N.length-1;return `<div class="an" data-a="pop .45s cubic-bezier(.34,1.56,.64,1) ${.2+i*1.0/Math.max(1,N.length-1)}s" style="position:absolute;left:${x-17}px;top:-15px;width:34px;height:34px;border-radius:50%;background:${last?T.warn:T.ink};box-shadow:0 0 0 7px rgba(0,0,0,.35)"></div>
 <div class="an" data-a="rise .5s cubic-bezier(.22,1,.36,1) ${.3+i*1.0/Math.max(1,N.length-1)}s" style="position:absolute;left:${V?Math.max(-60,Math.min(W+60-LW,x-LW/2)):x-LW/2}px;width:${LW}px;top:42px;text-align:center"><span class="cond" style="font-size:${V?34:46}px;color:${last?T.warn:T.ink}">${esc(t)}</span></div>`}).join('')}
</div>`;""",
    },
    "lower_third": {
        "active": "[[0,1100],[D-420,D]]",
        "js": r"""
el.innerHTML=`<div class="out" style="position:absolute;left:${V?SZ.l:120}px;${V?`right:${SZ.r}px;`:''}bottom:${V?SZ.b+40:130}px;display:flex;align-items:stretch">
 <div class="an" data-a="growY .45s cubic-bezier(.22,1,.36,1) 0s" style="width:7px;background:${T.accent};transform-origin:50% 100%"></div>
 <div style="padding:6px 0 6px 26px;overflow:hidden"><div class="an" data-a="slideL .55s cubic-bezier(.22,1,.36,1) .12s" style="font-size:${V?48:56}px;font-weight:600;text-shadow:0 3px 20px rgba(0,0,0,.6)">${esc(a[0]||'')}</div>
 ${a[1]?`<div class="track an" data-a="fadeIn .5s ease-out .35s" style="font-size:24px;opacity:.85;margin-top:8px;text-shadow:0 2px 12px rgba(0,0,0,.7)">${esc(a[1])}</div>`:''}</div></div>`;""",
    },
    "stamp": {
        "active": "[[0,800],[D-420,D]]",
        "js": r"""
el.innerHTML=`<div class="out" style="position:absolute;right:${V?SZ.r+20:170}px;top:${V?SZ.t+90:150}px"><div class="an" data-a="slam .32s cubic-bezier(.2,0,.2,1) .15s" style="padding:18px 34px;border:6px double ${T.warn};color:${T.warn};font:700 ${V?46:52}px 'American Typewriter','Courier New',monospace;letter-spacing:.08em;text-transform:uppercase;mix-blend-mode:normal;background:rgba(0,0,0,.18)">${esc(a[0]||'')}</div></div>`;""",
    },
    "sub_clean": {
        "active": "[[0,260],[D-420,D]]",
        "js": r"""
el.innerHTML=`<div class="out" style="position:absolute;${V?`left:${SZ.l}px;right:${SZ.r}px;bottom:${SZ.b+30}px`:'left:0;right:0;bottom:92px'};text-align:center"><div class="an" data-a="fadeIn .22s ease-out 0s" style="display:inline-block;max-width:${V?DW-SZ.l-SZ.r:1400}px;font:500 ${V?52:46}px/1.25 'Helvetica Neue',Helvetica,Arial,sans-serif;letter-spacing:.01em;color:#f4f1ea;text-shadow:0 2px 3px rgba(0,0,0,.85),0 0 22px rgba(0,0,0,.55)">${esc(a[0]||'')}</div></div>`;""",
    },
    "end_screen": {
        # YouTube draws its own end-screen elements (video, playlist, subscribe) over the last 5-20 s, wherever the
        # owner places them in Studio: so this keeps the frame empty and calm and puts one quiet line at the top.
        "active": "[[0,1400],[D-900,D]]",
        "js": r"""
el.innerHTML=`<div style="position:absolute;inset:0;background:radial-gradient(ellipse at 50% 55%,#191715 0%,#0b0a09 72%)"></div>
<div class="out" style="position:absolute;left:0;right:0;top:${V?SZ.t+40:84}px;text-align:center">
 <div class="track an" data-a="fadeIn .8s ease-out .2s" style="font-size:${V?30:26}px;color:${T.accent}">${esc(a[0]||'')}</div>
 <div class="serif an" data-a="rise .9s cubic-bezier(.22,1,.36,1) .45s" style="font-size:${V?56:52}px;font-style:italic;margin-top:18px">${esc(a[1]||'Keep watching')}</div>
</div>`;""",
    },
    "cta_minimal": {
        "active": "[[0,1200],[D-420,D]]",
        "js": r"""
el.innerHTML=`<div class="out" style="position:absolute;right:${V?SZ.r:110}px;bottom:${V?SZ.b+40:110}px;width:${V?DW-SZ.l-SZ.r:640}px"><div class="an" data-a="rise .6s cubic-bezier(.22,1,.36,1) 0s" style="background:rgba(12,12,14,.86);padding:30px 36px;border-top:6px solid ${T.accent}">
 <div class="track" style="font-size:20px;color:${T.accent}">Up next</div><div style="font-size:44px;font-weight:600;line-height:1.15;margin-top:12px">${esc(a[0]||'')} →</div></div></div>`;""",
    },
}

PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>{css}</style></head>
<body><div id="stage"></div><script>
const CT={ct};const a=CT.args,T=CT.theme,D=CT.D,DW=CT.DW,DH=CT.DH;
const esc=s=>String(s).replace(/[&<>"]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}})[c]);
const el=document.getElementById('stage');
const V=DH>DW;  // 9:16: keep text out of the platform UI (top 12 %, bottom 25 %, right 18 % action rail)
const SZ=V?{{t:Math.round(DH*.12),b:Math.round(DH*.25),l:Math.round(DW*.065),r:Math.round(DW*.18)}}:{{t:0,b:0,l:0,r:0}};
el.style.setProperty('--DW',DW+'px');el.style.setProperty('--DH',DH+'px');el.style.setProperty('--D',D+'ms');
for(const k in T)el.style.setProperty('--'+k,T[k]);
el.style.transform=`scale(${{CT.W/DW}})`;
{js}
document.querySelectorAll('[data-a]').forEach(n=>{{n.style.animation=n.dataset.a+(n.classList.contains('out')?`, fadeOut .38s cubic-bezier(.4,0,1,1) ${{D-380}}ms`:'');n.style.animationFillMode='both';n.style.animationPlayState='paused'}});
window.ctActive={active};
window.ctBoxes=()=>{{const out=[];const w=document.createTreeWalker(el,NodeFilter.SHOW_TEXT);let n;while(n=w.nextNode()){{if(!n.textContent.trim())continue;const r=document.createRange();r.selectNodeContents(n);for(const b of r.getClientRects()){{if(b.width>1&&b.height>1)out.push([b.left/CT.W,b.top/(CT.W*DH/DW),b.right/CT.W,b.bottom/(CT.W*DH/DW),n.textContent.trim().slice(0,40)])}}}}return out}};
window.ctSeek=ms=>{{for(const an of document.getAnimations()){{an.pause();an.currentTime=ms}}}};
</script></body></html>"""


@dataclass
class MgJob:
    mg: Mg
    frames: int
    width: int
    height: int
    fps: int
    theme: str = "essay"
    palette: list[str] | None = None

    def key(self) -> str:
        blob = json.dumps([VERSION, BASE_CSS, self.mg.type, self.mg.args, self.frames, self.width, self.height, self.fps, self.theme, self.palette, COMPONENTS[self.mg.type]["js"]], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:20]


def design_size(w: int, h: int) -> tuple[int, int]:
    """Components are laid out on a 1080-short-side canvas and scaled to the output."""
    return (round(1080 * w / h), 1080) if w >= h else (1080, round(1080 * h / w))


class MgRenderer:
    """One Chrome for a whole build; call render() from a single thread."""

    def __init__(self) -> None:
        self._pw = None
        self._browser = None

    def __enter__(self) -> MgRenderer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _page(self, w: int, h: int):
        if self._browser is None:
            from playwright.sync_api import sync_playwright

            self._pw = sync_playwright().start()
            try:
                self._browser = self._pw.chromium.launch(channel="chrome", headless=True)
            except Exception:
                self._browser = self._pw.chromium.launch(headless=True)  # playwright's own build
        return self._browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=1)

    def render(self, job: MgJob, cache: Path) -> Path:
        out = cache / "mg" / job.key()
        if (out / "done").exists():
            return out
        if out.exists():
            shutil.rmtree(out)
        tmp = out.with_name(out.name + ".part")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        dw, dh = design_size(job.width, job.height)
        D = round(job.frames / job.fps * 1000)
        comp = COMPONENTS[job.mg.type]
        ct = {"args": job.mg.args, "theme": THEMES.get(job.theme, THEMES["essay"]), "D": D, "DW": dw, "DH": dh, "W": job.width, "palette": job.palette}
        html = PAGE.format(css=BASE_CSS, ct=script_json(ct), js=comp["js"], active=f"(D=>{comp['active']})({D})")
        page = self._page(job.width, job.height)
        try:
            page.set_content(html)
            page.evaluate("document.fonts.ready")
            active = page.evaluate("window.ctActive")
            prev_active = True
            last: Path | None = None
            for f in range(job.frames):
                ms = f * 1000 / job.fps
                now_active = any(a <= ms <= b + 1000 / job.fps for a, b in active)
                p = tmp / f"f_{f + 1:05d}.png"
                if last is None or now_active or prev_active:
                    page.evaluate(f"window.ctSeek({ms})")
                    p.write_bytes(page.screenshot(omit_background=True, type="png"))
                    last = p
                else:
                    try:
                        os.link(last, p)
                    except OSError:  # FAT/exFAT or a network share: no hard links
                        shutil.copyfile(last, p)
                prev_active = now_active
        finally:
            page.close()
        (tmp / "done").write_text("ok")
        tmp.replace(out)
        return out

    def text_boxes(self, job: MgJob) -> list[tuple[float, float, float, float, str]]:
        """Where the text sits once the intro animation has settled: [(x0, y0, x1, y1, text)] as frame fractions.
        One page load, no frames written (used by critique S4)."""
        dw, dh = design_size(job.width, job.height)
        D = round(job.frames / job.fps * 1000)
        comp = COMPONENTS[job.mg.type]
        ct = {"args": job.mg.args, "theme": THEMES.get(job.theme, THEMES["essay"]), "D": D, "DW": dw, "DH": dh, "W": job.width, "palette": job.palette or []}
        html = PAGE.format(css=BASE_CSS, ct=script_json(ct), js=comp["js"], active=f"(D=>{comp['active']})({D})")
        page = self._page(job.width, job.height)
        try:
            page.set_content(html)
            page.evaluate("document.fonts.ready")
            active = page.evaluate("window.ctActive")
            t = min(max(active[0][1], 1) if active else D / 2, max(D - 450, 0))
            page.evaluate(f"window.ctSeek({t})")
            return [tuple(b) for b in page.evaluate("window.ctBoxes()")]
        finally:
            page.close()

    def close(self) -> None:
        if self._browser is not None:
            self._browser.close()
            self._browser = None
        if self._pw is not None:
            self._pw.stop()
            self._pw = None
