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

VERSION = "mg-v2"

THEMES = {
    "essay": {"accent": "#E9C46A", "ink": "#F5F1E8", "dim": "rgba(8,8,10,.66)", "paper": "#F3EFE6", "warn": "#D64045"},
    "thriller": {"accent": "#D64045", "ink": "#F2F2F2", "dim": "rgba(5,6,8,.72)", "paper": "#EDEAE3", "warn": "#D64045"},
    "clean": {"accent": "#3A86FF", "ink": "#FFFFFF", "dim": "rgba(10,12,16,.6)", "paper": "#FFFFFF", "warn": "#E63946"},
    "imax_gold": {"accent": "#E2B45E", "ink": "#F4F1EB", "dim": "rgba(8,8,10,.70)", "paper": "#F0ECE3", "warn": "#FF8588"},
    "horror_crimson": {"accent": "#F07478", "ink": "#F4EFEA", "dim": "rgba(6,5,5,.78)", "paper": "#EAE2DC", "warn": "#FF7A7E"},
    "kinetic_steel": {"accent": "#5EB4E2", "ink": "#F5F7FA", "dim": "rgba(6,8,12,.70)", "paper": "#EEF2F6", "warn": "#F07478"},
    "clinical_cyan": {"accent": "#6CCFF6", "ink": "#F1F5F8", "dim": "rgba(7,10,12,.68)", "paper": "#EAF0F2", "warn": "#F07478"},
    "noir_amber": {"accent": "#D99B4E", "ink": "#EDE9E0", "dim": "rgba(6,6,8,.76)", "paper": "#E6E0D6", "warn": "#EA7074"},
    "vintage_sepia": {"accent": "#DFAD60", "ink": "#F2E9DA", "dim": "rgba(14,11,8,.72)", "paper": "#EFE3CF", "warn": "#E57A6D"},
    "neon_80s": {"accent": "#FF6B8A", "ink": "#F2F6FA", "dim": "rgba(8,6,14,.74)", "paper": "#ECEAF4", "warn": "#4CE0D2"},
    "bleach_90s": {"accent": "#D4C598", "ink": "#EAEAEA", "dim": "rgba(6,7,6,.78)", "paper": "#DFDDD6", "warn": "#E57373"},
    "steel_00s": {"accent": "#7AA8CC", "ink": "#EDF2F7", "dim": "rgba(6,9,13,.72)", "paper": "#E4EBF2", "warn": "#F07478"},
    "ironframe_cyan": {"accent": "#00E5FF", "ink": "#F4F7FA", "dim": "rgba(5,7,11,.76)", "paper": "#EBF3F8", "warn": "#FFD54F", "end_style": "telemetry"},
    "streamer_chaos": {"accent": "#FFE600", "ink": "#FFFFFF", "dim": "rgba(10,8,18,.82)", "paper": "#FFF7CC", "warn": "#FF2A5F", "end_style": "streamer_chaos"},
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
el.innerHTML=`<div style="position:absolute;inset:0;background:linear-gradient(${V?'to top,rgba(6,6,8,.84) 0%,rgba(6,6,8,.42) 38%,rgba(6,6,8,0) 64%':'to top,rgba(6,6,8,.84) 0%,rgba(6,6,8,.46) 36%,rgba(6,6,8,0) 64%'})" class="an" data-a="fadeIn .5s ease-out 0s"></div>
<div class="out" style="position:absolute;${V?`left:${SZ.l}px;right:${SZ.r}px;bottom:${SZ.b+52}px`:'left:120px;right:120px;bottom:120px'}">
 ${a[1]?`<div class="track an" data-a="fadeIn .5s ease-out .15s" style="font-size:26px;color:${T.accent};margin-bottom:18px">${esc(a[1])}</div>`:''}
 <div class="an" data-a="grow .55s cubic-bezier(.22,1,.36,1) 0s" style="width:130px;height:7px;background:${T.accent};transform-origin:0 50%;margin-bottom:26px"></div>
 <div class="cond" style="font-size:${V?(words.join(' ').length>14?96:118):(words.join(' ').length>18?128:156)}px;line-height:.95;letter-spacing:.01em">
 ${words.map((w,i)=>`<span style="display:inline-block;overflow:hidden;vertical-align:bottom;margin-right:.22em"><span class="an" style="display:inline-block" data-a="rise2 .6s cubic-bezier(.22,1,.36,1) ${.08+i*.07}s">${esc(w)}</span></span>`).join('')}
 </div></div>`;""",
    },
    "chapter_card": {
        "active": "[[0,D]]",
        "js": r"""
const bH=V?96:110,rW=V?76:130;
el.innerHTML=`<style>
@keyframes chFlash{0%,4.5%{opacity:.96}5.5%,100%{opacity:0}}
@keyframes chBarT{from{transform:translateY(-100%)}to{transform:none}}
@keyframes chBarB{from{transform:translateY(100%)}to{transform:none}}
@keyframes chScrimOut{0%,88%{opacity:1}97%,100%{opacity:0}}
@keyframes chWrapOut{0%,90%{opacity:1;transform:none}97%,100%{opacity:0;transform:scale(.97)}}
@keyframes chKick{0%,5%{opacity:0;letter-spacing:.48em;transform:translateY(10px)}18%{opacity:1;letter-spacing:.34em;transform:none}100%{opacity:1;letter-spacing:.38em;transform:none}}
@keyframes chSlam{0%,5%{opacity:0;transform:scale(1.18);letter-spacing:.01em}16%{opacity:1;transform:scale(1);letter-spacing:.035em}100%{opacity:1;transform:scale(1.04);letter-spacing:.08em}}
@keyframes chRule{0%,5%{transform:scaleX(0);opacity:0}19%{transform:scaleX(1);opacity:1}100%{transform:scaleX(1.25);opacity:.95}}
</style>
<div class="an" data-a="chScrimOut ${D}ms ease-out 0s" style="position:absolute;inset:0;background:linear-gradient(180deg,rgba(6,6,8,.52) 0%,rgba(6,6,8,.54) 44%,rgba(6,6,8,.82) 68%,rgba(6,6,8,.90) 100%)"></div>
<div class="an" data-a="chBarT .20s cubic-bezier(.16,1,.3,1) 0s" style="position:absolute;left:0;right:0;top:0;height:${bH}px;background:#070708"></div>
<div class="an" data-a="chBarB .20s cubic-bezier(.16,1,.3,1) 0s" style="position:absolute;left:0;right:0;bottom:0;height:${bH}px;background:#070708"></div>
<div style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;padding:0 ${V?SZ.l:120}px">
 <div class="an" data-a="chWrapOut ${D}ms cubic-bezier(.4,0,1,1) 0s" style="display:flex;flex-direction:column;align-items:center;text-align:center">
  <div style="display:flex;align-items:center;justify-content:center;gap:28px;margin-bottom:22px">
   <div class="an" data-a="chRule ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="width:${rW}px;height:3px;background:${T.accent};transform-origin:100% 50%"></div>
   <div class="track an" data-a="chKick ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="font-size:${V?28:34}px;font-weight:700;color:#F0DFB6;text-shadow:0 2px 14px rgba(0,0,0,.9);white-space:nowrap;padding-left:.40em">${esc(a[0]||'')}</div>
   <div class="an" data-a="chRule ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="width:${rW}px;height:3px;background:${T.accent};transform-origin:0 50%"></div>
  </div>
  <div class="cond an" data-a="chSlam ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="font-size:${V?88:130}px;font-weight:900;line-height:.96;color:#F7F4EC;max-width:${V?DW-SZ.l-SZ.r:1600}px;padding-left:.06em;text-shadow:0 8px 34px rgba(0,0,0,.92),0 2px 8px rgba(0,0,0,.85)">${esc(a[1]||'')}</div>
 </div>
</div>
<div class="an" data-a="chFlash ${D}ms linear 0s" style="position:absolute;inset:0;background:#f6f3ea;pointer-events:none"></div>`;""",
    },
    "kw_pop": {
        "active": "[[0,D]]",
        "js": r"""
el.innerHTML=`<style>
@keyframes kwScrim{0%{opacity:0}12%,90%{opacity:1}98%,100%{opacity:0}}
@keyframes kwTitle{0%{opacity:0;transform:scale(1.16);letter-spacing:.01em}14%{opacity:1;transform:scale(1);letter-spacing:.035em}90%{opacity:1;transform:scale(1.035);letter-spacing:.065em}98%,100%{opacity:0;transform:scale(.97)}}
@keyframes kwRule{0%{transform:scaleX(0);opacity:0}18%,90%{transform:scaleX(1);opacity:1}98%,100%{opacity:0}}
</style>
<div class="an" data-a="kwScrim ${D}ms ease-out 0s" style="position:absolute;left:0;right:0;${V?'bottom:0;height:34%;background:linear-gradient(to top,rgba(6,6,8,.82) 0%,rgba(6,6,8,.42) 60%,rgba(6,6,8,0) 100%)':'bottom:0;height:390px;background:linear-gradient(to top,rgba(6,6,8,.84) 0%,rgba(6,6,8,.56) 58%,rgba(6,6,8,0) 100%)'};pointer-events:none"></div>
<div style="position:absolute;${V?`left:${SZ.l}px;right:${SZ.r}px;bottom:${SZ.b+48}px`:'left:120px;right:120px;bottom:145px'};display:flex;flex-direction:column;align-items:center;text-align:center">
 <div class="cond an" data-a="kwTitle ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="font-size:${V?((a[0]||'').length>9?66:82):144}px;font-weight:900;line-height:.98;color:#F7F4EC;text-shadow:0 8px 34px rgba(0,0,0,.92),0 2px 8px rgba(0,0,0,.85)">${esc(a[0]||'')}</div>
 <div class="an" data-a="kwRule ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="width:${V?200:280}px;height:4px;background:${T.accent};margin-top:${V?14:20}px;transform-origin:50% 50%"></div>
</div>`;""",
    },
    "spotlight": {
        "active": "[[0,1300],[D-420,D]]",
        "js": r"""
const g={x:.5,y:.5,r:.18,dim:.62};(a[0]||'').split(',').forEach(kv=>{const[k,v]=kv.split(':');if(k&&v&&!isNaN(+v))g[k.trim()]=+v});
const R=g.r*Math.min(DW,DH), X=g.x*DW, Y=g.y*DH, lw=(a[1]||'').length*25+130;
const right=V?(X+R+12+lw<=DW-SZ.r||X-R-12-lw<SZ.l):g.x<.62;
const lx=right?X+R+70:X-R-70;
el.innerHTML=`<div class="an out" data-a="fadeIn .5s ease-out 0s" style="position:absolute;inset:0;background:radial-gradient(circle ${R*1.02}px at ${X}px ${Y}px,rgba(255,248,232,.15) 0%,rgba(255,244,220,.05) 70%,rgba(0,0,0,0) 88%,rgba(8,8,10,${g.dim}) 100%)"></div>
<div class="an" data-a="ring .55s cubic-bezier(.22,1,.36,1) .2s" style="position:absolute;left:${X}px;top:${Y}px;width:${2*R}px;height:${2*R}px;border:3px solid ${T.ink};border-radius:50%;box-shadow:0 0 0 1px rgba(0,0,0,.35)"></div>
${a[1]?`<div style="position:absolute;top:${Y}px;transform:translateY(-50%);${right?`left:${X+R-2}px`:`right:${DW-(X-R)-2}px`}"><div class="out" style="display:flex;align-items:center;flex-direction:${right?'row':'row-reverse'}">
 <div class="an" data-a="grow .4s cubic-bezier(.22,1,.36,1) .55s" style="width:76px;height:3px;background:${T.ink};flex-shrink:0;transform-origin:${right?'0':'100%'} 50%"></div>
 <div class="cond an" data-a="slideL .45s cubic-bezier(.22,1,.36,1) .7s" style="margin:0;padding:10px 24px 10px 20px;background:linear-gradient(90deg,rgba(8,8,12,.84) 0%,rgba(8,8,12,.52) 78%,rgba(8,8,12,0) 100%);border-left:5px solid ${T.accent};font-size:40px;font-weight:800;white-space:nowrap;text-shadow:0 2px 12px rgba(0,0,0,.9)">${esc(a[1])}</div></div></div>`:''}`;""",
    },
    "quote_card": {
        "active": "[[0,D]]",
        "js": r"""
el.innerHTML=`<style>
@keyframes qtOut{0%,89%{opacity:1;transform:none}98%,100%{opacity:0;transform:translateY(-8px)}}
</style>
<div class="an" data-a="fadeIn .3s ease-out 0s" style="position:absolute;inset:0;background:radial-gradient(ellipse at 50% 48%,rgba(12,11,10,.78) 0%,rgba(6,6,8,.92) 78%)"></div>
<div class="an" data-a="qtOut ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="position:absolute;${V?`left:${SZ.l}px;width:${DW-SZ.l-SZ.r}px;top:50%;transform:translateY(-50%)`:'left:50%;top:50%;width:1280px;transform:translate(-50%,-50%)'};border-left:5px solid ${T.accent};padding:${V?'16px 0 16px 32px':'22px 0 22px 48px'}">
 <div class="cond an" data-a="rise .5s cubic-bezier(.16,1,.3,1) .05s" style="font-size:${V?54:68}px;font-weight:800;line-height:1.12;letter-spacing:.02em;color:#F7F4EC;text-shadow:0 6px 28px rgba(0,0,0,.85)">${esc(a[0]||'')}</div>
 ${a[1]?`<div class="track an" data-a="fadeIn .45s ease-out .22s" style="font-size:${V?22:24}px;color:${T.accent};margin-top:26px">${esc(a[1])}</div>`:''}
</div>`;""",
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
el.innerHTML=`<div class="an out" data-a="fadeIn .35s ease-out 0s" style="position:absolute;left:0;right:0;bottom:0;height:${V?SZ.b+340:340}px;background:linear-gradient(to top,rgba(8,8,12,.86) 0%,rgba(8,8,12,.56) 54%,rgba(8,8,12,0))"></div>
<div class="out" style="position:absolute;left:${V?SZ.l:120}px;${V?`right:${SZ.r}px;`:''}bottom:${V?SZ.b+40:116}px;display:flex;align-items:stretch">
 <div class="an" data-a="growY .45s cubic-bezier(.22,1,.36,1) 0s" style="width:7px;background:${T.accent};transform-origin:50% 100%"></div>
 <div style="padding:8px 22px 8px 24px;background:rgba(8,8,12,.68);overflow:hidden"><div class="an" data-a="slideL .55s cubic-bezier(.22,1,.36,1) .12s" style="font-size:${V?48:54}px;font-weight:700;color:#F7F4EC;text-shadow:0 2px 10px rgba(0,0,0,.85)">${esc(a[0]||'')}</div>
 ${a[1]?`<div class="track an" data-a="fadeIn .5s ease-out .35s" style="font-size:24px;color:#F0ECE1;margin-top:8px;text-shadow:0 2px 10px rgba(0,0,0,.85)">${esc(a[1])}</div>`:''}</div></div>`;""",
    },
    "stamp": {
        "active": "[[0,480],[D-300,D]]",
        "js": r"""
el.innerHTML=`<style>
@keyframes stSlateIn{0%{opacity:0;transform:translateX(${V?0:36}px)}14%,89%{opacity:1;transform:none}97%,100%{opacity:0;transform:translateX(${V?0:18}px)}}
@keyframes stBar{0%{transform:scaleX(0)}18%,100%{transform:scaleX(1)}}
</style>
<div style="position:absolute;${V?`left:0;right:0;top:${SZ.t+4}px;display:flex;justify-content:center`:`right:110px;top:86px`}">
 <div class="an" data-a="stSlateIn ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="background:rgba(8,8,10,.90);border-left:${V?5:6}px solid ${T.accent};border-radius:4px;padding:${V?'16px 28px':'18px 34px'};box-shadow:0 16px 40px rgba(0,0,0,.65)">
  ${V?'':`<div class="an" data-a="stBar ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="height:1px;background:rgba(244,241,235,.22);transform-origin:0 50%;margin-bottom:10px"></div>`}
  <div class="cond" style="font-size:${V?40:44}px;font-weight:800;letter-spacing:.12em;line-height:1.02;color:#F7F4EC;white-space:nowrap">${esc(a[0]||'')}</div>
  ${V?'':`<div class="an" data-a="stBar ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="height:1px;background:rgba(244,241,235,.22);transform-origin:100% 50%;margin-top:10px"></div>`}
 </div>
</div>`;""",
    },
    "motif_compare": {
        "active": "[[0,900],[D-380,D]]",
        "js": r"""
el.innerHTML=`<div class="out" style="position:absolute;left:${V?SZ.l:100}px;right:${V?SZ.r:100}px;bottom:${V?SZ.b+40:96}px;background:rgba(8,8,10,.86);border-top:2px solid ${T.accent};padding:${V?'22px 24px':'24px 36px'};box-shadow:0 18px 46px rgba(0,0,0,.68)">
 <div style="display:flex;align-items:stretch;gap:${V?18:36}px;flex-direction:${V?'column':'row'}">
  <div style="flex:1;text-align:center" class="an" data-a="slideL .45s cubic-bezier(.22,1,.36,1) .05s">
   <div class="track" style="font-size:18px;color:#c7c2b6;padding-left:.32em">SETUP</div>
   <div class="cond" style="font-size:${V?34:42}px;margin-top:6px;color:${T.ink}">${esc(a[0]||'')}</div>
  </div>
  <div style="${V?'height:1px;width:100%':'width:1px'};background:rgba(244,241,235,.22)"></div>
  <div style="flex:1;text-align:center" class="an" data-a="slideL .45s cubic-bezier(.22,1,.36,1) .15s">
   <div class="track" style="font-size:18px;color:${T.accent};padding-left:.32em">PAYOFF</div>
   <div class="cond" style="font-size:${V?34:42}px;margin-top:6px;color:${T.accent}">${esc(a[1]||'')}</div>
  </div>
 </div>
 ${a[2]?`<div class="track an" data-a="fadeIn .4s ease-out .28s" style="font-size:23px;font-weight:700;margin-top:16px;padding-top:12px;padding-left:.32em;border-top:1px solid rgba(244,241,235,.16);color:#D8D2C5;text-align:center">${esc(a[2])}</div>`:''}
</div>`;""",
    },
    "rule_counter": {
        "active": "[[0,750],[D-320,D]]",
        "js": r"""
const m=(a[0]||'').match(/(\d+)\s*\/\s*(\d+)/);const pct=m?Math.min(100,Math.max(10,Math.round(+m[1]/Math.max(1,+m[2])*100))):35;
el.innerHTML=`<div class="out" style="position:absolute;right:${V?SZ.r+10:110}px;top:${V?SZ.t+48:156}px;min-width:${V?320:420}px;background:rgba(8,8,10,.88);border-left:5px solid ${T.accent};padding:18px 28px;box-shadow:0 16px 40px rgba(0,0,0,.65)">
 <div class="track an" data-a="fadeIn .35s ease-out .05s" style="font-size:20px;color:${T.accent}">${esc(a[0]||'')}</div>
 ${a[1]?`<div class="cond an" data-a="slideL .42s cubic-bezier(.22,1,.36,1) .10s" style="font-size:${V?36:40}px;color:${T.ink};margin-top:6px">${esc(a[1])}</div>`:''}
 <div style="height:4px;background:rgba(244,241,235,.18);margin-top:14px;overflow:hidden"><div class="an" data-a="grow .55s cubic-bezier(.22,1,.36,1) .15s" style="width:${pct}%;height:100%;background:${T.warn};transform-origin:0 50%"></div></div>
</div>`;""",
    },
    "sub_clean": {
        "active": "[[0,260],[D-420,D]]",
        "js": r"""
el.innerHTML=`<div class="out" style="position:absolute;${V?`left:${SZ.l}px;right:${SZ.r}px;bottom:${SZ.b+30}px`:'left:0;right:0;bottom:92px'};text-align:center"><div class="an" data-a="fadeIn .22s ease-out 0s" style="display:inline-block;max-width:${V?DW-SZ.l-SZ.r:1400}px;font:500 ${V?52:46}px/1.25 'Helvetica Neue',Helvetica,Arial,sans-serif;letter-spacing:.01em;color:#f4f1ea;text-shadow:0 2px 3px rgba(0,0,0,.85),0 0 22px rgba(0,0,0,.55)">${esc(a[0]||'')}</div></div>`;""",
    },
    "end_screen": {
        # YouTube draws its own end-screen elements (video, playlist, subscribe) over the last 5-20 s, wherever the
        # owner places them in Studio: keep dark/calm framing aligned to channel theme (telemetry sans vs streamer chaos vs cinema serif).
        "active": "[[0,1400],[D-900,D]]",
        "js": r"""
if (T.end_style === 'telemetry' && !V) {
  el.innerHTML=`<div style="position:absolute;inset:0;background:radial-gradient(circle at 50% 44%,#0c1726 0%,#04070d 72%)"></div>
<div style="position:absolute;inset:0;background-image:linear-gradient(rgba(0,229,255,.045) 1px,transparent 1px),linear-gradient(90deg,rgba(0,229,255,.045) 1px,transparent 1px);background-size:64px 64px"></div>
<div class="out" style="position:absolute;inset:0">
 <div style="position:absolute;left:0;right:0;top:76px;text-align:center">
  <div class="track an" data-a="fadeIn .7s ease-out .15s" style="font-size:24px;color:${T.accent}">${esc(a[0]||'')}</div>
  <div class="cond an" data-a="rise .8s cubic-bezier(.22,1,.36,1) .3s" style="font-size:52px;letter-spacing:.04em;color:${T.ink};margin-top:12px">${esc(a[1]||'NEXT PROTOCOL')}</div>
 </div>
 <div class="an" data-a="fadeIn .8s ease-out .45s" style="position:absolute;left:130px;top:292px;width:620px;height:349px;border:2px solid rgba(0,229,255,.38);background:rgba(4,8,15,.55);border-radius:10px"></div>
 <div style="position:absolute;left:130px;top:654px;width:620px;text-align:center"><span class="track" style="font-size:17px;color:${T.accent}">NEXT EPISODE</span></div>
 <div class="an" data-a="fadeIn .8s ease-out .55s" style="position:absolute;right:130px;top:292px;width:620px;height:349px;border:2px solid rgba(0,229,255,.38);background:rgba(4,8,15,.55);border-radius:10px"></div>
 <div style="position:absolute;right:130px;top:654px;width:620px;text-align:center"><span class="track" style="font-size:17px;color:${T.accent}">BEST FOR VIEWER</span></div>
 <div class="an" data-a="fadeIn .8s ease-out .65s" style="position:absolute;left:50%;transform:translateX(-50%);top:705px;width:154px;height:154px;border-radius:50%;border:2px solid ${T.accent};background:rgba(4,8,15,.65);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px">
  <span class="cond" style="font-size:38px;letter-spacing:.06em;color:${T.ink}">IF</span>
  <span class="track" style="font-size:13px;color:${T.accent}">SUBSCRIBE</span>
 </div>
</div>`;
} else if (T.end_style === 'streamer_chaos' && !V) {
  el.innerHTML=`<div style="position:absolute;inset:0;background:radial-gradient(ellipse at 50% 48%,#191817 0%,#09090b 74%)"></div>
<div class="out" style="position:absolute;inset:0">
 <div style="position:absolute;left:0;right:0;top:64px;text-align:center">
  <div class="track an" data-a="fadeIn .6s ease-out .1s" style="font-size:24px;color:${T.accent}">${esc(a[0]||'')}</div>
  <div class="cond an" data-a="rise .7s cubic-bezier(.22,1,.36,1) .2s" style="font-size:56px;letter-spacing:.03em;color:#F7F4EC;margin-top:10px;text-shadow:0 4px 0 #000">${esc(a[1]||'CHAT IS COOKED')}</div>
 </div>
 <div class="an" data-a="fadeIn .7s ease-out .35s" style="box-sizing:border-box;position:absolute;left:116px;top:276px;width:640px;height:360px;border:2px solid rgba(255,230,0,.78);background:rgba(16,16,18,.82);border-radius:10px"></div>
 <div style="position:absolute;left:116px;top:650px;width:640px;text-align:center"><span class="track" style="font-size:18px;color:${T.accent}">NEXT EPISODE</span></div>
 <div class="an" data-a="fadeIn .7s ease-out .45s" style="box-sizing:border-box;position:absolute;right:116px;top:276px;width:640px;height:360px;border:2px solid rgba(244,241,235,.55);background:rgba(16,16,18,.82);border-radius:10px"></div>
 <div style="position:absolute;right:116px;top:650px;width:640px;text-align:center"><span class="track" style="font-size:18px;color:#F0ECE1">MOST UNHINGED</span></div>
 <div class="an" data-a="fadeIn .7s ease-out .55s" style="box-sizing:border-box;position:absolute;left:50%;transform:translateX(-50%);top:705px;width:154px;height:154px;border-radius:50%;border:2px solid ${T.accent};background:rgba(16,16,18,.90);display:flex;flex-direction:column;align-items:center;justify-content:center;gap:4px">
  <span class="cond" style="font-size:36px;color:${T.accent}">CHAT</span>
  <span class="track" style="font-size:12px;color:#F7F4EC">SUBSCRIBE</span>
 </div>
</div>`;
} else {
  el.innerHTML=`<div style="position:absolute;inset:0;background:radial-gradient(ellipse at 50% 55%,#191715 0%,#0b0a09 72%)"></div>
<div class="out" style="position:absolute;left:0;right:0;top:${V?SZ.t+40:84}px;text-align:center">
 <div class="track an" data-a="fadeIn .8s ease-out .2s" style="font-size:${V?30:26}px;color:${T.accent}">${esc(a[0]||'')}</div>
 <div class="serif an" data-a="rise .9s cubic-bezier(.22,1,.36,1) .45s" style="font-size:${V?56:52}px;font-style:italic;margin-top:18px">${esc(a[1]||'Keep watching')}</div>
</div>`;
}""",
    },
    # ---- short-form / streamer set (2026-12-09)
    "emoji_pop": {
        "active": "[[0,700],[D-320,D]]",
        "js": r"""
const at=(a[1]||'x:.72,y:.30').split(',').reduce((o,kv)=>{const [k,v]=kv.split(':');o[k.trim()]=parseFloat(v);return o},{});
el.innerHTML=`<style>@keyframes emo{0%{opacity:0;transform:translate(-50%,-50%) scale(.2) rotate(-25deg)}55%{opacity:1;transform:translate(-50%,-50%) scale(1.25) rotate(8deg)}75%{transform:translate(-50%,-50%) scale(.94) rotate(-4deg)}100%{opacity:1;transform:translate(-50%,-50%) scale(1) rotate(0)}}</style>
<div class="an out" data-a="emo .55s cubic-bezier(.22,1,.36,1) 0s" style="position:absolute;left:${(at.x||.72)*DW}px;top:${(at.y||.3)*DH}px;font-size:${V?190:150}px;line-height:1;filter:drop-shadow(0 10px 18px rgba(0,0,0,.55))">${esc(a[0]||'')}</div>`;""",
    },
    "word_pop": {
        "active": "[[0,520],[D-320,D]]",
        "js": r"""
el.innerHTML=`<style>@keyframes wpop{0%{opacity:0;transform:scale(1.9)}45%{opacity:1;transform:scale(.92)}70%{transform:scale(1.04)}100%{opacity:1;transform:scale(1)}}</style>
<div style="position:absolute;left:${V?SZ.l:80}px;right:${V?SZ.r:80}px;top:${V?Math.round(DH*.40):Math.round(DH*.36)}px;text-align:center">
 <div class="cond an out" data-a="wpop .34s cubic-bezier(.2,1.2,.4,1) 0s" style="display:inline-block;font-size:${V?176:160}px;line-height:.95;color:${a[1]?T.warn:'#FFFFFF'};-webkit-text-stroke:${V?7:8}px #000;paint-order:stroke fill;text-shadow:0 8px 0 #000,0 14px 26px rgba(0,0,0,.55)">${esc(a[0]||'')}</div>
</div>`;""",
    },
    "hook_pop": {
        "active": "[[0,520]]",
        "js": r"""
const fl=(a[2]||'').split(/\s+/),hold=fl.includes('hold'),low=fl.includes('low');  // low: over the game band, under a facecam seam (0.38)
const st=`font-family:Impact,'Anton','Haettenschweiler','Arial Narrow Bold',sans-serif;text-transform:uppercase;text-align:center;line-height:.98;-webkit-text-stroke:${V?11:9}px #000;paint-order:stroke fill;filter:drop-shadow(0 8px 0 rgba(0,0,0,.55))`;
el.innerHTML=`<style>@keyframes hpIn{0%{opacity:0;transform:scale(.55) rotate(-3deg)}55%{opacity:1;transform:scale(1.12) rotate(1deg)}100%{opacity:1;transform:none}}</style>
<div style="position:absolute;left:${V?SZ.l:80}px;right:${V?SZ.r:80}px;top:${V?Math.round(DH*(low?.42:.15)):70}px">
 <div class="${hold?'':'an'}" data-a="hpIn .42s cubic-bezier(.2,1.4,.4,1) 0s" style="${st};font-size:${V?((a[0]||'').length>16?104:128):110}px;color:#fff">${esc(a[0]||'')}</div>
 ${a[1]?`<div class="${hold?'':'an'}" data-a="hpIn .42s cubic-bezier(.2,1.4,.4,1) .12s" style="${st};font-size:${V?((a[1]||'').length>16?92:112):96}px;color:#FFD400;margin-top:6px">${esc(a[1])}</div>`:''}
</div>`;""",
    },
    "react_stamp": {
        "active": "[[0,420]]",
        "js": r"""
const t=a[0]||'';
el.innerHTML=`<style>@keyframes rsSlam{0%{opacity:0;transform:scale(2.1) rotate(-9deg)}45%{opacity:1;transform:scale(.92) rotate(-4deg)}70%{transform:scale(1.04) rotate(-5deg)}100%{opacity:1;transform:scale(1) rotate(-4deg)}}</style>
<div style="position:absolute;left:${V?SZ.l-20:120}px;right:${V?SZ.r-20:120}px;top:${V?Math.round(DH*(LOW?.44:.25)):Math.round(DH*.16)}px;text-align:center">
 <div class="an" data-a="rsSlam .38s cubic-bezier(.2,1.3,.4,1) 0s" style="display:inline-block;font-family:Impact,'Anton','Haettenschweiler','Arial Narrow Bold',sans-serif;text-transform:uppercase;line-height:.96;font-size:${V?(t.length>14?100:130):(t.length>14?96:120)}px;color:#FFD400;-webkit-text-stroke:${V?12:10}px #000;paint-order:stroke fill;filter:drop-shadow(0 10px 0 rgba(0,0,0,.6))">${esc(t)}</div>
</div>`;""",
    },
    "story_card": {
        "active": "[[0,D]]",
        "js": r"""
const k=a[0]||'',line=a[1]||'',n=line.replace(/[\[\]]/g,'').length;
const fs=V?Math.min(84,Math.max(52,Math.floor(1760/Math.max(8,n*.62)))):Math.min(84,Math.floor(1500/Math.max(8,n*.62)));
const html=esc(line).replace(/\[([^\]]+)\]/g,'<span style="color:#FFD60A">$1</span>');
el.innerHTML=`<div class="an" data-a="fadeIn .25s ease-out 0s" style="position:absolute;left:0;right:0;top:${V&&LOW?Math.round(DH*.40):0}px;height:${V?Math.round(DH*.36):Math.round(DH*.34)}px;background:linear-gradient(to bottom,rgba(0,0,0,.55),rgba(0,0,0,0))"></div>
<div style="position:absolute;left:${V?SZ.l:140}px;right:${V?SZ.r:140}px;top:${V?SZ.t+30:Math.round(DH*.075)}px;text-align:center">
 ${k?`<div class="an" data-a="fadeIn .2s ease-out 0s" style="display:inline-block;font-family:'Avenir Next','Arial Black',sans-serif;font-weight:800;text-transform:uppercase;font-size:${V?30:34}px;letter-spacing:.14em;color:#000;background:#FFD60A;padding:7px 16px 5px;border-radius:8px;margin-bottom:${V?16:18}px">${esc(k)}</div><br>`:''}
 <div class="an" data-a="rise2 .35s cubic-bezier(.22,1,.36,1) .05s" style="display:inline-block;font-family:'Avenir Next','Arial Black',sans-serif;font-weight:800;text-transform:uppercase;font-size:${fs}px;line-height:1.08;letter-spacing:.02em;color:#fff;-webkit-text-stroke:${V?11:12}px #000;paint-order:stroke fill;filter:drop-shadow(0 6px 2px rgba(0,0,0,.7))">${html}</div>
</div>`;""",
    },
    "action_tag": {
        "active": "[[0,160]]",
        "js": r"""
const t=a[0]||'';
el.innerHTML=`<div style="position:absolute;left:0;right:0;top:${V?Math.round(DH*.475):Math.round(DH*.66)}px;text-align:center">
 <span class="an" data-a="fadeIn .08s linear 0s" style="display:inline-block;font-family:'Avenir Next','Arial Black',sans-serif;font-weight:800;text-transform:uppercase;font-size:${Math.min(V?72:60,Math.floor((V?620:900)/(Math.max(1,t.length)*.78)))}px;line-height:1;letter-spacing:.045em;word-spacing:.12em;color:#fff;-webkit-text-stroke:${V?12:10}px #000;paint-order:stroke fill;filter:drop-shadow(0 ${V?6:5}px 2px rgba(0,0,0,.75))">${esc(t)}</span>
</div>`;""",
    },
    "meme_caption": {
        "active": "[[0,360],[D-320,D]]",
        "js": r"""
const st=`font-family:Impact,'Anton','Haettenschweiler','Arial Narrow Bold',sans-serif;font-size:${V?84:92}px;line-height:1.02;color:#fff;-webkit-text-stroke:${V?6:7}px #000;paint-order:stroke fill;text-transform:uppercase;text-align:center;position:absolute;left:${V?SZ.l:60}px;right:${V?SZ.r:60}px`;
el.innerHTML=`${a[0]?`<div class="an out" data-a="fadeIn .18s linear 0s" style="${st};top:${V?SZ.t+20:40}px">${esc(a[0])}</div>`:''}
${a[1]?`<div class="an out" data-a="fadeIn .18s linear .12s" style="${st};bottom:${V?SZ.b+20:48}px">${esc(a[1])}</div>`:''}`;""",
    },
    "censor_bar": {
        "active": "[[0,120],[D-120,D]]",
        "js": r"""
const r=(a[0]||'x:.5,y:.5,w:.4,h:.08').split(',').reduce((o,kv)=>{const [k,v]=kv.split(':');o[k.trim()]=parseFloat(v);return o},{});
const w=(r.w||.4)*DW,h=(r.h||.08)*DH;
el.innerHTML=`<div class="an" data-a="fadeIn .06s linear 0s" style="position:absolute;left:${(r.x||.5)*DW-w/2}px;top:${(r.y||.5)*DH-h/2}px;width:${w}px;height:${h}px;background:#000;display:flex;align-items:center;justify-content:center;transform:rotate(-2deg)">
 <span class="cond" style="font-size:${Math.max(18,Math.round(h*.5))}px;color:#fff;letter-spacing:.08em">${esc(a[1]||'CENSORED')}</span></div>`;""",
    },
    "arrow_point": {
        "active": "[[0,700],[D-320,D]]",
        "js": r"""
const at=(a[0]||'x:.5,y:.5').split(',').reduce((o,kv)=>{const [k,v]=kv.split(':');o[k.trim()]=parseFloat(v);return o},{});
const x=(at.x||.5)*DW,y=(at.y||.5)*DH,left=x>DW*.5;
el.innerHTML=`<style>@keyframes arr{0%{opacity:0;transform:translate(${left?-60:60}px,-40px)}100%{opacity:1;transform:none}}@keyframes ringp{0%{opacity:0;transform:translate(-50%,-50%) scale(1.6)}100%{opacity:1;transform:translate(-50%,-50%) scale(1)}}</style>
<div class="an out" data-a="ringp .4s cubic-bezier(.22,1,.36,1) .1s" style="position:absolute;left:${x}px;top:${y}px;width:${V?190:160}px;height:${V?190:160}px;border:9px solid ${T.warn};border-radius:50%;box-shadow:0 0 0 4px #000"></div>
<div class="an out" data-a="arr .38s cubic-bezier(.22,1,.36,1) 0s" style="position:absolute;${left?`right:${DW-x+110}px`:`left:${x+110}px`};top:${y-150}px;text-align:${left?'right':'left'}">
 <div style="font-size:${V?110:90}px;line-height:1;color:${T.warn};-webkit-text-stroke:5px #000;paint-order:stroke fill">${left?'➘':'➚'}</div>
 ${a[1]?`<div class="cond" style="font-size:${V?54:46}px;color:#fff;-webkit-text-stroke:5px #000;paint-order:stroke fill">${esc(a[1])}</div>`:''}
</div>`;""",
    },
    "progress_bar": {
        "active": "[[0,D]]",
        "js": r"""
el.innerHTML=`<div style="position:absolute;left:0;right:0;${V?`top:${SZ.t}px`:'bottom:0'};height:${V?12:8}px;background:rgba(0,0,0,.35)">
 <div class="an" data-a="grow ${D}ms linear 0s" style="height:100%;background:${T.accent};transform-origin:0 50%"></div></div>
${a[0]?`<div class="track an" data-a="fadeIn .3s ease-out 0s" style="position:absolute;left:${V?SZ.l:40}px;${V?`top:${SZ.t+22}px`:'bottom:18px'};font-size:${V?36:20}px;color:#fff;font-weight:700;text-shadow:0 2px 6px #000,0 0 2px #000">${esc(a[0])}</div>`:''}`;""",
    },
    "price_tag": {
        "active": "[[0,520],[D-300,D]]",
        "js": r"""
el.innerHTML=`<style>@keyframes ptin{0%{opacity:0;transform:rotate(-8deg) scale(1.6)}60%{opacity:1;transform:rotate(-4deg) scale(.94)}100%{opacity:1;transform:rotate(-4deg) scale(1)}}@keyframes strike{0%{width:0}100%{width:104%}}</style>
<div class="an out" data-a="ptin .42s cubic-bezier(.2,1.2,.4,1) 0s" style="position:absolute;${V?`left:${SZ.l+10}px;top:${Math.round(DH*.20)}px`:'right:90px;top:120px'};background:${T.warn};color:#111;padding:${V?'22px 38px':'18px 34px'};border-radius:18px;box-shadow:0 10px 0 #000,0 22px 40px rgba(0,0,0,.5);border:5px solid #000">
 <div class="cond" style="font-size:${V?120:104}px;line-height:.95">${esc(a[0]||'$19.99')}</div>
 ${a[1]?`<div style="position:relative;display:inline-block;font-size:${V?46:40}px;color:#333;margin-top:6px">${esc(a[1])}<span class="an" data-a="strike .3s ease-out .45s" style="position:absolute;left:-2%;top:52%;height:6px;background:#e0102a;width:0"></span></div>`:''}
</div>`;""",
    },
    "star_rating": {
        "active": "[[0,900],[D-300,D]]",
        "js": r"""
const sc=parseFloat(a[0]||'4.8'),full=Math.floor(sc),half=sc-full>=.25&&sc-full<.75?1:0,rnd=sc-full>=.75?1:0;
let stars='';for(let k=0;k<5;k++){const on=k<full+rnd,hf=!on&&k===full&&half;stars+=`<span class="an" data-a="ptin .3s cubic-bezier(.2,1.3,.4,1) ${(k*.09).toFixed(2)}s" style="display:inline-block;color:${on?'#FFC400':'#555'};${hf?'background:linear-gradient(90deg,#FFC400 50%,#555 50%);-webkit-background-clip:text;color:transparent;':''}">★</span>`}
el.innerHTML=`<style>@keyframes ptin{0%{opacity:0;transform:scale(2)}100%{opacity:1;transform:none}}</style>
<div style="position:absolute;left:${V?SZ.l:0}px;right:${V?SZ.r:0}px;${V?`top:${Math.round(DH*.66)}px`:'bottom:110px'};text-align:center">
 <div style="display:inline-block;background:rgba(10,10,14,.78);padding:16px 34px;border-radius:22px">
  <div style="font-size:${V?96:84}px;line-height:1;-webkit-text-stroke:3px #000;letter-spacing:4px">${stars}</div>
  <div class="cond" style="font-size:${V?50:42}px;color:#fff;margin-top:8px">${esc(String(sc))}${a[1]?` · ${esc(a[1])}`:''}</div>
 </div></div>`;""",
    },
    "pros_cons": {
        "active": "[[0,1200],[D-300,D]]",
        "js": r"""
const rows=a.filter(x=>x&&x.trim());
el.innerHTML=`<style>@keyframes pcin{0%{opacity:0;transform:translateX(-60px)}100%{opacity:1;transform:none}}</style>
<div style="position:absolute;left:${V?SZ.l:70}px;${V?`top:${Math.round(DH*.22)}px`:'top:120px'};max-width:${V?DW-SZ.l-SZ.r:Math.round(DW*.48)}px">
${rows.map((r,k)=>{const neg=r.trim().startsWith('-');const t=r.trim().replace(/^[-+]\s*/,'');return `<div class="an out" data-a="pcin .32s cubic-bezier(.22,1,.36,1) ${(k*.28).toFixed(2)}s" style="display:flex;align-items:center;gap:18px;background:rgba(10,10,14,.82);border-left:12px solid ${neg?'#ff3b3b':'#2bd46a'};padding:14px 26px;margin-bottom:16px;border-radius:10px">
 <span style="font-size:${V?76:58}px;color:${neg?'#ff3b3b':'#2bd46a'};line-height:1">${neg?'✕':'✓'}</span><span class="cond" style="font-size:${V?68:50}px;color:#fff;line-height:1.05">${esc(t)}</span></div>`}).join('')}
</div>`;""",
    },
    "buy_cta": {
        "active": "[[0,700],[D-300,D]]",
        "js": r"""
el.innerHTML=`<style>@keyframes bcin{0%{opacity:0;transform:translateY(80px)}100%{opacity:1;transform:none}}@keyframes bcp{0%,100%{transform:scale(1)}50%{transform:scale(1.06)}}</style>
<div class="an out" data-a="bcin .4s cubic-bezier(.22,1,.36,1) 0s" style="position:absolute;left:0;right:0;${V?`top:${Math.round(DH*.70)}px`:'bottom:90px'};text-align:center">
 <div class="an" data-a="bcp .9s ease-in-out .5s infinite" style="display:inline-block;background:#FF9900;color:#111;border:6px solid #000;border-radius:999px;padding:${V?'26px 60px':'22px 54px'};box-shadow:0 10px 0 #000">
  <span class="cond" style="font-size:${V?78:66}px">${esc(a[0]||'LINK IN BIO')}</span></div>
 ${a[1]?`<div class="cond" style="font-size:${V?44:38}px;color:#fff;margin-top:22px;-webkit-text-stroke:4px #000;paint-order:stroke fill">${esc(a[1])}</div>`:''}
</div>`;""",
    },
    "compare_vs": {
        "active": "[[0,800],[D-300,D]]",
        "js": r"""
const L=(a[0]||'A').split('/'),R=(a[1]||'B').split('/');
el.innerHTML=`<style>@keyframes vsl{0%{opacity:0;transform:translateX(-120px)}100%{opacity:1;transform:none}}@keyframes vsr{0%{opacity:0;transform:translateX(120px)}100%{opacity:1;transform:none}}@keyframes vsm{0%{opacity:0;transform:scale(3) rotate(-20deg)}100%{opacity:1;transform:none}}</style>
<div style="position:absolute;left:0;right:0;${V?`top:${Math.round(DH*.16)}px`:'top:60px'};display:flex;justify-content:center;align-items:center;gap:${V?26:40}px">
 <div class="an out" data-a="vsl .35s cubic-bezier(.22,1,.36,1) 0s" style="text-align:center;background:rgba(10,10,14,.82);padding:14px 28px;border-radius:14px;border-bottom:8px solid #2bd46a"><div class="cond" style="font-size:${V?58:52}px;color:#fff">${esc(L[0])}</div>${L[1]?`<div style="font-size:${V?40:34}px;color:#2bd46a">${esc(L[1])}</div>`:''}</div>
 <div class="cond an out" data-a="vsm .3s cubic-bezier(.2,1.3,.4,1) .3s" style="font-size:${V?96:84}px;color:${T.warn};-webkit-text-stroke:5px #000;paint-order:stroke fill">VS</div>
 <div class="an out" data-a="vsr .35s cubic-bezier(.22,1,.36,1) .12s" style="text-align:center;background:rgba(10,10,14,.82);padding:14px 28px;border-radius:14px;border-bottom:8px solid #ff3b3b"><div class="cond" style="font-size:${V?58:52}px;color:#fff">${esc(R[0])}</div>${R[1]?`<div style="font-size:${V?40:34}px;color:#ff3b3b">${esc(R[1])}</div>`:''}</div>
</div>`;""",
    },
    "speed_lines": {
        "active": "[[0,D]]",
        "js": r"""
const cx=DW/2,cy=DH/2,n=72;let p='';
for(let k=0;k<n;k++){const a0=k/n*Math.PI*2+((k*7919)%13)/40,r0=Math.min(DW,DH)*(.30+((k*31)%9)/40),r1=Math.hypot(DW,DH);const w=4+((k*17)%9);
 const x0=cx+Math.cos(a0)*r0,y0=cy+Math.sin(a0)*r0,x1=cx+Math.cos(a0-.012*w/6)*r1,y1=cy+Math.sin(a0-.012*w/6)*r1,x2=cx+Math.cos(a0+.012*w/6)*r1,y2=cy+Math.sin(a0+.012*w/6)*r1;
 p+=`<polygon points="${x0.toFixed(0)},${y0.toFixed(0)} ${x1.toFixed(0)},${y1.toFixed(0)} ${x2.toFixed(0)},${y2.toFixed(0)}"/>`}
el.innerHTML=`<style>@keyframes slf{0%{opacity:.0}10%{opacity:.85}50%{opacity:.6}100%{opacity:.85}}@keyframes slr{0%{transform:rotate(0)}100%{transform:rotate(1.5deg)}}</style>
<svg class="an" data-a="slf .45s steps(3) 0s infinite" width="${DW}" height="${DH}" style="position:absolute;left:0;top:0" fill="${a[0]==='black'?'#000':'#fff'}">${p}</svg>
${a[1]?`<div class="cond" style="position:absolute;left:0;right:0;top:${Math.round(DH*(V?.18:.12))}px;text-align:center;font-size:${V?120:110}px;color:#fff;-webkit-text-stroke:8px #000;paint-order:stroke fill;transform:rotate(-4deg)">${esc(a[1])}</div>`:''}`;""",
    },
    "impact_burst": {
        "active": "[[0,600],[D-200,D]]",
        "js": r"""
const cx=DW*.5,cy=DH*(V?.42:.48),n=18;let pts=[];
for(let k=0;k<n*2;k++){const r=(k%2?.18:.36)*Math.min(DW,DH)*(1+((k*37)%5)/12),an=k/(n*2)*Math.PI*2;pts.push(`${(cx+Math.cos(an)*r).toFixed(0)},${(cy+Math.sin(an)*r).toFixed(0)}`)}
el.innerHTML=`<style>@keyframes ib{0%{opacity:0;transform:scale(.2)}35%{opacity:1;transform:scale(1.12)}60%{transform:scale(.96)}100%{opacity:1;transform:scale(1)}}</style>
<svg class="an out" data-a="ib .36s cubic-bezier(.2,1.2,.4,1) 0s" width="${DW}" height="${DH}" style="position:absolute;left:0;top:0;transform-origin:${cx}px ${cy}px"><polygon points="${pts.join(' ')}" fill="${T.warn}" stroke="#000" stroke-width="10"/></svg>
<div class="cond an out" data-a="ib .36s cubic-bezier(.2,1.2,.4,1) .05s" style="position:absolute;left:0;right:0;top:${cy-(V?80:70)}px;text-align:center;font-size:${V?150:130}px;line-height:1;color:#fff;-webkit-text-stroke:9px #000;paint-order:stroke fill;transform:rotate(-6deg)">${esc(a[0]||'BOOM')}</div>`;""",
    },
    "sub_button": {
        "active": "[[0,1600],[D-320,D]]",
        "js": r"""
el.innerHTML=`<style>@keyframes sbin{0%{opacity:0;transform:translateY(40px) scale(.9)}100%{opacity:1;transform:none}}@keyframes sbclick{0%,55%{background:#FF0033}60%,100%{background:#3a3a3f}}@keyframes cur{0%{opacity:0;transform:translate(80px,60px)}40%{opacity:1;transform:translate(0,0)}55%{transform:scale(.85)}62%,100%{transform:scale(1);opacity:1}}</style>
<div class="an out" data-a="sbin .4s cubic-bezier(.22,1,.36,1) 0s" style="position:absolute;left:50%;margin-left:${V?-230:-200}px;${V?`bottom:${SZ.b+60}px`:'bottom:120px'};width:${V?460:400}px;display:flex;align-items:center;gap:18px;background:rgba(12,12,14,.92);border-radius:999px;padding:14px 18px">
 <div style="width:${V?70:60}px;height:${V?70:60}px;border-radius:50%;background:${T.accent};flex:none"></div>
 <div style="flex:1;color:#fff;font-weight:700;font-size:${V?30:26}px">${esc(a[0]||'Subscribe')}</div>
 <div class="an" data-a="sbclick 1.4s linear .2s" style="color:#fff;font-weight:800;font-size:${V?26:22}px;padding:12px 22px;border-radius:999px;background:#FF0033">SUBSCRIBE</div>
 <div class="an" data-a="cur 1.2s cubic-bezier(.22,1,.36,1) .3s" style="position:absolute;right:${V?34:30}px;bottom:-26px;font-size:${V?64:54}px">👆</div>
</div>`;""",
    },
    "comedy_pop": {
        "active": "[[0,700],[D-320,D]]",
        "js": r"""
// boxless kinetic punchline: Impact-style words, black stroke, 3D extrusion, spring in one word at a time;
// *word* (or the last word) is the accent word
const raw=(a[0]||'').trim(),marked=/\*[^*]+\*/.test(raw),ws=raw.split(/\s+/).filter(Boolean);
const ext=(n,c)=>Array.from({length:n},(_,k)=>`${k+1}px ${k+1}px 0 ${c}`).join(',');
const fs=V?92:104;
const words=ws.map((w,k)=>{const hot=marked?/^\*[^*]+\*/.test(w):k===ws.length-1;const t=w.replace(/\*/g,'');
 return `<span class="an" data-a="cpSpring .42s cubic-bezier(.2,1.5,.35,1) ${(k*.07).toFixed(2)}s" style="display:inline-block;margin:0 .14em;color:${hot?T.accent:'#fff'};-webkit-text-stroke:${V?7:8}px #000;paint-order:stroke fill;text-shadow:${ext(V?9:10,'#000')},0 18px 28px rgba(0,0,0,.55)">${esc(t)}</span>`}).join('');
el.innerHTML=`<style>@keyframes cpSpring{0%{opacity:0;transform:translateY(40px) scale(.3) rotate(-8deg)}55%{opacity:1;transform:translateY(-6px) scale(1.16) rotate(2deg)}78%{transform:scale(.95) rotate(-1deg)}100%{opacity:1;transform:none}}</style>
<div class="out" style="position:absolute;left:${V?SZ.l:120}px;right:${V?SZ.r:120}px;${V?`top:${LOW?Math.round(DH*.42):SZ.t+70}px`:'bottom:128px'};text-align:center;transform:rotate(-3deg)">
 <div style="font-family:Impact,'Anton','Haettenschweiler','Arial Narrow Bold',sans-serif;font-size:${fs}px;line-height:1.04;text-transform:uppercase;letter-spacing:.01em">${words}</div>
</div>`;""",
    },
    "meme_hook": {
        "active": "[[0,1500],[D-420,D]]",
        "js": r"""
// stream/TikTok opener: kicker tag + huge extruded title slammed in word by word, a short shake on the hit
const raw=(a[0]||'').trim(),marked=/\*[^*]+\*/.test(raw),ws=raw.split(/\s+/).filter(Boolean);
const ext=(n,c)=>Array.from({length:n},(_,k)=>`${k+1}px ${k+1}px 0 ${c}`).join(',');
const fs=V?(ws.join(' ').length>18?118:138):(ws.join(' ').length>22?124:150);
const words=ws.map((w,k)=>{const hot=marked?/^\*[^*]+\*/.test(w):k===ws.length-1;const t=w.replace(/\*/g,'');
 return `<span class="an" data-a="mhSlam .36s cubic-bezier(.2,1.4,.35,1) ${(.08+k*.09).toFixed(2)}s" style="display:inline-block;margin:0 .1em;color:${hot?T.accent:'#fff'};-webkit-text-stroke:${V?9:10}px #000;paint-order:stroke fill;text-shadow:${ext(V?12:14,'#000')},0 24px 40px rgba(0,0,0,.6)">${esc(t)}</span>`}).join('');
const shakeAt=(.08+ws.length*.09).toFixed(2);
el.innerHTML=`<style>@keyframes mhSlam{0%{opacity:0;transform:scale(2.3) rotate(-6deg)}60%{opacity:1;transform:scale(.9) rotate(1deg)}100%{opacity:1;transform:none}}
@keyframes mhShake{0%,100%{transform:rotate(-2deg)}20%{transform:translate(-9px,5px) rotate(-3deg)}45%{transform:translate(8px,-6px) rotate(-1deg)}70%{transform:translate(-5px,3px) rotate(-2.4deg)}}
@keyframes mhTag{0%{opacity:0;transform:translateX(-40px) skewX(-12deg)}100%{opacity:1;transform:skewX(-12deg)}}</style>
<div class="an out" data-a="fadeIn .3s ease-out 0s" style="position:absolute;inset:0;background:linear-gradient(${V&&LOW?'to bottom,rgba(0,0,0,0) 38%,rgba(0,0,0,.35) 44%,rgba(0,0,0,0) 70%':V?'to bottom,rgba(0,0,0,.55) 0%,rgba(0,0,0,.25) 34%,rgba(0,0,0,0) 52%':'to bottom,rgba(0,0,0,.5) 0%,rgba(0,0,0,.2) 40%,rgba(0,0,0,0) 60%'})"></div>
<div class="out" style="position:absolute;left:${V?SZ.l:90}px;right:${V?SZ.r:90}px;top:${V?(LOW?Math.round(DH*.42):SZ.t+40):Math.round(DH*.08)}px;text-align:center">
 ${a[1]?`<div class="an" data-a="mhTag .3s cubic-bezier(.22,1,.36,1) 0s" style="display:inline-block;background:${T.warn};color:#fff;font-family:Impact,'Anton','Arial Narrow Bold',sans-serif;font-size:${V?40:44}px;letter-spacing:.06em;padding:6px 22px;margin-bottom:14px;text-transform:uppercase;box-shadow:6px 6px 0 #000">${esc(a[1])}</div><br>`:''}
 <div class="an" data-a="mhShake .32s linear ${shakeAt}s" style="display:inline-block;transform:rotate(-2deg);font-family:Impact,'Anton','Haettenschweiler','Arial Narrow Bold',sans-serif;font-size:${fs}px;line-height:1.0;text-transform:uppercase">${words}</div>
</div>`;""",
    },
    "chapter_pill": {
        "active": "[[0,650],[D-400,D]]",
        "js": r"""
// chapter marker over live footage (streams): badge + label slide in at the top left, the picture keeps playing
el.innerHTML=`<style>@keyframes cpIn{0%{opacity:0;transform:translateX(-80px)}70%{opacity:1;transform:translateX(6px)}100%{opacity:1;transform:none}}@keyframes cpBadge{0%{transform:scale(0)}70%{transform:scale(1.15)}100%{transform:scale(1)}}</style>
<div class="an out" data-a="cpIn .45s cubic-bezier(.22,1,.36,1) 0s" style="position:absolute;left:${V?SZ.l:64}px;top:${V?SZ.t+24:56}px;display:flex;align-items:center;gap:16px;background:rgba(8,8,12,.78);border-radius:999px;padding:${V?'10px 30px 10px 10px':'10px 34px 10px 10px'};box-shadow:0 10px 30px rgba(0,0,0,.55)">
 ${a.length>1&&a[0]?`<div class="an" data-a="cpBadge .35s cubic-bezier(.2,1.5,.4,1) .12s" style="background:${T.accent};color:#09090d;border-radius:999px;padding:6px 18px;font-family:Impact,'Anton','Arial Narrow Bold',sans-serif;font-size:${V?34:36}px;letter-spacing:.05em;text-transform:uppercase">${esc(a[0])}</div>`:''}
 <div style="font-family:Impact,'Anton','Arial Narrow Bold',sans-serif;font-size:${V?46:50}px;color:#fff;letter-spacing:.03em;text-transform:uppercase;-webkit-text-stroke:3px #000;paint-order:stroke fill">${esc(a.length>1?a[1]:a[0]||'')}</div>
</div>`;""",
    },
    "chat_toast": {
        "active": "[[0,700],[D-320,D]]",
        "js": r"""
const msgs=(a||[]).filter(Boolean).slice(0,3);
el.innerHTML=`<div class="out an" data-a="slideL .42s cubic-bezier(.22,1,.36,1) 0s" style="position:absolute;left:${V?SZ.l:72}px;bottom:${V?SZ.b+36:84}px;width:${V?DW-SZ.l-SZ.r-20:540}px;background:rgba(10,10,12,.90);border-left:5px solid ${T.accent};border-radius:8px;padding:14px 20px;box-shadow:0 12px 32px rgba(0,0,0,.65)">
 <div class="track" style="font-size:15px;color:${T.accent};margin-bottom:8px">STREAM MOMENT</div>
 ${msgs.map((m,i)=>`<div style="font-size:${V?25:24}px;line-height:1.35;color:#F7F4EC;margin-top:4px">${esc(m)}</div>`).join('')}
</div>`;""",
    },
    "cta_minimal": {
        "active": "[[0,1200],[D-420,D]]",
        "js": r"""
el.innerHTML=`${V?'':'<div class="an out" data-a="fadeIn .4s ease-out 0s" style="position:absolute;inset:0;background:linear-gradient(270deg,rgba(6,6,10,.86) 0%,rgba(6,6,10,.56) 38%,rgba(6,6,10,0) 68%);pointer-events:none"></div>'}
<div class="out" style="position:absolute;${V?`left:${SZ.l}px;right:${SZ.r}px;bottom:${SZ.b+36}px;text-align:left`:`right:120px;top:50%;transform:translateY(-50%);width:600px`}"><div class="an" data-a="rise .6s cubic-bezier(.22,1,.36,1) 0s" style="border-left:5px solid ${T.accent};padding:12px 24px;background:linear-gradient(90deg,rgba(6,6,10,.62) 0%,rgba(6,6,10,.32) 78%,rgba(6,6,10,0) 100%)">
 <div class="track" style="font-size:36px;font-weight:700;letter-spacing:.14em;color:${T.accent};text-shadow:0 2px 12px rgba(0,0,0,.9)">UP NEXT</div><div class="cond" style="font-size:${V?42:54}px;font-weight:900;letter-spacing:.02em;line-height:1.10;margin-top:10px;text-shadow:0 4px 22px rgba(0,0,0,.9)">${esc(a[0]||'')}${V?'':' →'}</div></div></div>`;""",
    },
    "location_slam": {
        "active": "[[0,D]]",
        "js": r"""
const bH=V?96:76,rW=V?76:140;
el.innerHTML=`<style>
@keyframes locFlash{0%,4.5%{opacity:.88}6%,100%{opacity:0}}
@keyframes locBarT{0%{transform:translateY(-100%)}14%,86%{transform:none}100%{transform:translateY(-100%)}}
@keyframes locBarB{0%{transform:translateY(100%)}14%,86%{transform:none}100%{transform:translateY(100%)}}
@keyframes locScrim{0%{opacity:0}12%,88%{opacity:1}100%{opacity:0}}
@keyframes locWrapOut{0%,89%{opacity:1;transform:translate(-50%,-50%)}98%,100%{opacity:0;transform:translate(-50%,-50%) scale(.97)}}
@keyframes locKick{0%,4%{opacity:0;letter-spacing:.46em;transform:translateY(8px)}18%{opacity:1;letter-spacing:.28em;transform:none}100%{opacity:1;letter-spacing:.34em;transform:none}}
@keyframes locSlam{0%,4%{opacity:0;transform:scale(1.14);letter-spacing:.08em}16%{opacity:1;transform:scale(1);letter-spacing:.12em}100%{opacity:1;transform:scale(1.04);letter-spacing:.16em}}
@keyframes locSub{0%,8%{opacity:0;transform:translateY(10px)}22%,90%{opacity:1;transform:none}100%{opacity:1;transform:none}}
@keyframes locRule{0%,4%{transform:scaleX(0);opacity:0}20%{transform:scaleX(1);opacity:1}100%{transform:scaleX(1.22);opacity:.9}}
</style>
<div class="an" data-a="locScrim ${D}ms ease-out 0s" style="position:absolute;inset:0;background:radial-gradient(ellipse 68% 42% at 50% ${V?36:40}%,rgba(6,6,8,.76) 0%,rgba(6,6,8,.38) 54%,rgba(6,6,8,0) 100%);pointer-events:none"></div>
<div class="an" data-a="locBarT ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="position:absolute;left:0;right:0;top:0;height:${bH}px;background:#050507;pointer-events:none"></div>
<div class="an" data-a="locBarB ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="position:absolute;left:0;right:0;bottom:0;height:${bH}px;background:#050507;pointer-events:none"></div>
<div class="an" data-a="locWrapOut ${D}ms cubic-bezier(.4,0,1,1) 0s" style="position:absolute;left:50%;top:${V?36:40}%;width:${V?DW-SZ.l-SZ.r:1640}px;display:flex;flex-direction:column;align-items:center;text-align:center;pointer-events:none">
 <div style="display:flex;align-items:center;justify-content:center;gap:24px;margin-bottom:18px">
  <div class="an" data-a="locRule ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="width:${rW}px;height:2px;background:${T.accent};transform-origin:100% 50%"></div>
  <div class="track an" data-a="locKick ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="font-size:${V?22:26}px;font-weight:700;color:${T.accent};text-shadow:0 2px 14px rgba(0,0,0,.95);white-space:nowrap;padding-left:.34em">${esc(a[2]||'LOCATION BRIEF')}</div>
  <div class="an" data-a="locRule ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="width:${rW}px;height:2px;background:${T.accent};transform-origin:0 50%"></div>
 </div>
 <div class="cond an" data-a="locSlam ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="font-size:${V?68:88}px;font-weight:900;line-height:.98;color:#F7F4EC;text-shadow:0 8px 34px rgba(0,0,0,.95),0 2px 10px rgba(0,0,0,.9);padding-left:.12em">${esc(a[0]||'')}</div>
 ${a[1]?`<div style="width:${V?220:320}px;height:1px;background:rgba(244,241,235,.28);margin:18px 0 14px"></div><div class="track an" data-a="locSub ${D}ms cubic-bezier(.16,1,.3,1) 0s" style="font-size:${V?22:26}px;font-weight:700;letter-spacing:.22em;color:#EAE3D2;text-shadow:0 2px 14px rgba(0,0,0,.95)">${esc(a[1])}</div>`:''}
</div>
<div class="an" data-a="locFlash ${D}ms linear 0s" style="position:absolute;inset:0;background:#f4ead5;pointer-events:none"></div>`;""",
    },
    "freeze_callout": {
        "active": "[[0,1200],[D-380,D]]",
        "js": r"""
const g={x:.55,y:.42};let dir='';(a[0]||'').split(',').forEach(kv=>{const[k,v]=kv.split(':');if(!k||!v)return;const kk=k.trim(),vv=v.trim();if(kk==='dir')dir=vv;else if(!isNaN(+vv))g[kk]=+vv});
const px=Math.round(g.x*DW),py=Math.round(g.y*DH),r=g.r?Math.round(g.r):(V?46:54),goRight=dir?dir==='right':g.x<.55;
const bw=V?480:520;
const bx=goRight?Math.min(DW-(V?520:580),px+r+110):Math.max(V?SZ.l:80,px-r-90-bw);
const by=Math.max(V?SZ.t+60:76,Math.min(Math.round(DH*(V?.52:.58)),py-40));
const lx1=goRight?px+r:px-r, lx2=goRight?bx:bx+bw, ly2=by+40;
const boxStyle=goRight
 ?`border-left:5px solid ${T.accent};padding:8px 18px 8px 20px;text-align:left;background:linear-gradient(90deg,rgba(6,6,10,.76) 0%,rgba(6,6,10,.40) 72%,rgba(6,6,10,0) 100%)`
 :`border-right:5px solid ${T.accent};padding:8px 20px 8px 18px;text-align:right;background:linear-gradient(270deg,rgba(6,6,10,.76) 0%,rgba(6,6,10,.40) 72%,rgba(6,6,10,0) 100%)`;
el.innerHTML=`<div class="an out" data-a="pop .38s cubic-bezier(.22,1,.36,1) .05s" style="position:absolute;left:${px-r}px;top:${py-r}px;width:${2*r}px;height:${2*r}px;border:3px solid ${T.accent};border-radius:50%;box-shadow:0 0 0 2px rgba(6,6,10,.78)"></div>
<svg class="out" width="${DW}" height="${DH}" style="position:absolute;inset:0;pointer-events:none">
 <line x1="${lx1}" y1="${py}" x2="${lx2}" y2="${ly2}" stroke="${T.accent}" stroke-width="3" stroke-linecap="round"/>
 <circle cx="${lx1}" cy="${py}" r="4.5" fill="#F7F4EC"/>
</svg>
<div class="out an" data-a="pop .4s cubic-bezier(.22,1,.36,1) .12s" style="position:absolute;left:${bx}px;top:${by}px;width:${bw}px;${boxStyle}">
 <div class="cond" style="font-size:${V?36:44}px;font-weight:800;line-height:1.06;color:#F7F4EC;letter-spacing:.02em;text-shadow:0 3px 16px rgba(0,0,0,.95)">${esc(a[1]||'')}</div>
</div>`;""",
    },
}

PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>{css}</style></head>
<body><div id="stage"></div><script>
const CT={ct};const a=CT.args,T=CT.theme,D=CT.D,DW=CT.DW,DH=CT.DH;
const esc=s=>String(s).replace(/[&<>"]/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}})[c]);
const el=document.getElementById('stage');
const LOW=(CT.args||[]).slice(1).some(x=>{{const t=String(x).trim().split(/\\s+/).filter(Boolean);return t.includes('low')&&t.every(w=>['low','hold','top','mid','high','left','right','big','small'].includes(w))}});  // facecam: under the seam, off the face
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
        theme_vals = THEMES.get(self.theme, THEMES["essay"])
        blob = json.dumps([VERSION, BASE_CSS, self.mg.type, self.mg.args, self.frames, self.width, self.height, self.fps, self.theme, theme_vals, self.palette, COMPONENTS[self.mg.type]["js"]], sort_keys=True)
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
