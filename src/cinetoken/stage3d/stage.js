// CineToken Stage3D: a deterministic, frame-addressed WebGL renderer for "3D essay" moves.
//
// Python loads this page in headless Chrome, calls ctLoad(spec) once per shot window and
// ctFrame(k) per output frame, then reads the canvas. Everything is a pure function of
// (spec, k): no clocks, no Math.random.
//
// Per frame:  N sub-frame scene renders (HDR, MSAA) accumulated over a 180 deg shutter
//             (N adapts to on-screen motion)  -> physically sized depth of field
//             (thin-lens CoC from focal length / f-stop / focus distance, single-pass
//             scatter-as-gather)  -> dust bokeh pass (own CoC discs, depth-tested)
//             -> bloom/halation -> soft-shoulder tone curve -> sRGB canvas.
// Grade LUT, grain and the 2D motion-graphics layer are applied afterwards by ffmpeg,
// identical to the 2D shots, so 3D and 2D shots cut together.

import * as THREE from 'three';
import { FullScreenQuad } from './vendor/three/postprocessing/Pass.js';

// ------------------------------------------------------------------ utilities
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const sstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const D2R = Math.PI / 180;
const E = {
  sine: p => 0.5 - 0.5 * Math.cos(Math.PI * clamp(p, 0, 1)),
  cubic: p => { p = clamp(p, 0, 1); return p < .5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2; },
  quint: p => { p = clamp(p, 0, 1); return p < .5 ? 16 * p ** 5 : 1 - Math.pow(-2 * p + 2, 5) / 2; },
  outExpo: p => { p = clamp(p, 0, 1); return p >= 1 ? 1 : 1 - Math.pow(2, -10 * p); },
  outCubic: p => 1 - Math.pow(1 - clamp(p, 0, 1), 3),
  outQuart: p => 1 - Math.pow(1 - clamp(p, 0, 1), 4),
  inQuad: p => clamp(p, 0, 1) ** 2,
};
function rng(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
const V = (x, y, z) => new THREE.Vector3(x, y, z);

const SENSOR_H = 0.02025;  // 16:9 crop of a 36 mm full-frame sensor, metres
const vfov = fmm => 2 * Math.atan(SENSOR_H * 500 / fmm) / D2R;

function canvasTex(w, h, draw, srgb = true) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  const g = c.getContext('2d'); draw(g, w, h);
  const t = new THREE.CanvasTexture(c);
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

async function loadBitmap(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error('fetch ' + url + ' ' + r.status);
  return createImageBitmap(await r.blob(), { imageOrientation: 'flipY' });
}
function bitmapTex(bmp) {
  const t = new THREE.Texture(bmp);
  t.flipY = false; t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8;
  t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.needsUpdate = true;
  return t;
}

// ------------------------------------------------------------------ renderer + targets
const canvas = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
renderer.autoClear = false;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.setPixelRatio(1);

let W = 0, H = 0, RT = null;
function targets(w, h) {
  if (w === W && h === H) return;
  W = w; H = h;
  renderer.setSize(w, h, false);
  if (RT) Object.values(RT).forEach(t => t.dispose());
  const hf = { type: THREE.HalfFloatType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false };
  const scene = new THREE.WebGLRenderTarget(w, h, { type: THREE.HalfFloatType, samples: 4, depthTexture: new THREE.DepthTexture(w, h) });
  RT = {
    scene,
    acc: new THREE.WebGLRenderTarget(w, h, hf),
    dust: new THREE.WebGLRenderTarget(w, h, hf),
    dof: new THREE.WebGLRenderTarget(w >> 1, h >> 1, hf),
    comp: new THREE.WebGLRenderTarget(w, h, hf),
    b1: new THREE.WebGLRenderTarget(w >> 2, h >> 2, hf), b1t: new THREE.WebGLRenderTarget(w >> 2, h >> 2, hf),
    b2: new THREE.WebGLRenderTarget(w >> 3, h >> 3, hf), b2t: new THREE.WebGLRenderTarget(w >> 3, h >> 3, hf),
  };
}

// ------------------------------------------------------------------ post shaders
const VS = 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }';
const LINZ = `
uniform float uNear, uFar;
float linZ(float d){ float z = d * 2.0 - 1.0; return 2.0 * uNear * uFar / (uFar + uNear - z * (uFar - uNear)); }`;
const COC = `
uniform float uFocus, uCocK, uMaxR;
float cocR(float z){ return clamp(0.5 * uCocK * abs(z - uFocus) / max(z, 1e-3), 0.0, uMaxR); }`;

const mkQuad = (frag, uniforms, blend) => new FullScreenQuad(new THREE.ShaderMaterial({
  vertexShader: VS, fragmentShader: frag, uniforms, depthTest: false, depthWrite: false,
  ...(blend ? { blending: THREE.CustomBlending, blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, transparent: true } : {}),
}));

const Qacc = mkQuad(`uniform sampler2D tSrc; uniform float uW; varying vec2 vUv;
void main(){ gl_FragColor = vec4(texture2D(tSrc, vUv).rgb * uW, 1.0); }`, { tSrc: { value: null }, uW: { value: 1 } }, true);

const Qdof = mkQuad(`uniform sampler2D tColor, tDepth; uniform vec2 uTexel; uniform float uStep; varying vec2 vUv;
${LINZ}${COC}
const float GA = 2.39996323;
void main(){
  float cz = linZ(texture2D(tDepth, vUv).x); float cs = cocR(cz);
  vec3 col = texture2D(tColor, vUv).rgb; float tot = 1.0; float spread = cs;
  float r = uStep; float ang = 0.0;
  for (int i = 0; i < 480; i++) {
    if (r >= uMaxR) break;
    vec2 tc = vUv + vec2(cos(ang), sin(ang)) * uTexel * r;
    vec3 sc = texture2D(tColor, tc).rgb;
    float sz = linZ(texture2D(tDepth, tc).x); float ss = cocR(sz);
    if (sz > cz) ss = clamp(ss, 0.0, cs * 2.0);       // background never bleeds over a nearer pixel
    float m = smoothstep(r - uStep, r + uStep, ss);
    col += mix(col / tot, sc, m); tot += 1.0;
    spread = max(spread, m * min(ss, r));
    ang += GA; r += uStep * uStep / r;
  }
  gl_FragColor = vec4(col / tot, spread);
}`, { tColor: { value: null }, tDepth: { value: null }, uTexel: { value: new THREE.Vector2() }, uStep: { value: 1.5 },
  uNear: { value: .1 }, uFar: { value: 100 }, uFocus: { value: 3 }, uCocK: { value: 0 }, uMaxR: { value: 40 } });

const Qcomp = mkQuad(`uniform sampler2D tAcc, tDof, tDepth, tDust; varying vec2 vUv;
${LINZ}${COC}
void main(){
  vec3 sharp = texture2D(tAcc, vUv).rgb; vec4 d = texture2D(tDof, vUv);
  float cs = cocR(linZ(texture2D(tDepth, vUv).x));
  float b = smoothstep(0.6, 2.0, max(cs, d.a));
  gl_FragColor = vec4(mix(sharp, d.rgb, b) + texture2D(tDust, vUv).rgb, 1.0);
}`, { tAcc: { value: null }, tDof: { value: null }, tDepth: { value: null }, tDust: { value: null },
  uNear: { value: .1 }, uFar: { value: 100 }, uFocus: { value: 3 }, uCocK: { value: 0 }, uMaxR: { value: 40 } });

const Qbright = mkQuad(`uniform sampler2D tSrc; uniform float uTh; varying vec2 vUv;
void main(){ vec3 c = texture2D(tSrc, vUv).rgb; float l = max(c.r, max(c.g, c.b)); gl_FragColor = vec4(c * max(l - uTh, 0.0) / max(l, 1e-4), 1.0); }`,
  { tSrc: { value: null }, uTh: { value: 0.85 } });

const Qblur = mkQuad(`uniform sampler2D tSrc; uniform vec2 uDir; varying vec2 vUv;
void main(){
  vec3 c = texture2D(tSrc, vUv).rgb * 0.2270270270;
  c += texture2D(tSrc, vUv + uDir * 1.3846153846).rgb * 0.3162162162; c += texture2D(tSrc, vUv - uDir * 1.3846153846).rgb * 0.3162162162;
  c += texture2D(tSrc, vUv + uDir * 3.2307692308).rgb * 0.0702702703; c += texture2D(tSrc, vUv - uDir * 3.2307692308).rgb * 0.0702702703;
  gl_FragColor = vec4(c, 1.0);
}`, { tSrc: { value: null }, uDir: { value: new THREE.Vector2() } });

const Qout = mkQuad(`uniform sampler2D tComp, tB1, tB2, tDepth, tDof; uniform float uExp, uVig, uBloom, uSeed, uKnee; uniform int uDebug; uniform vec2 uRes; varying vec2 vUv;
${LINZ}${COC}
float hash(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233)) + uSeed) * 43758.5453); }
vec3 shoulder(vec3 c){ vec3 k = vec3(uKnee); return mix(c, k + (1.0 - k) * (1.0 - exp(-(c - k) / (1.0 - k))), step(k, c)); }
vec3 srgb(vec3 c){ c = clamp(c, 0.0, 1.0); return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }
void main(){
  vec3 c = texture2D(tComp, vUv).rgb;
  if (uDebug == 1) { gl_FragColor = vec4(vec3(linZ(texture2D(tDepth, vUv).x) / 10.0), 1.0); return; }
  if (uDebug == 2) { gl_FragColor = vec4(vec3(cocR(linZ(texture2D(tDepth, vUv).x)) / uMaxR), 1.0); return; }
  if (uDebug == 4) { gl_FragColor = vec4(texture2D(tDof, vUv).rgb, 1.0); return; }
  if (uDebug == 3) { gl_FragColor = vec4(vec3(texture2D(tDof, vUv).a / uMaxR), 1.0); return; }
  c += uBloom * (texture2D(tB1, vUv).rgb * 0.55 + texture2D(tB2, vUv).rgb * 0.45) * vec3(1.0, 0.82, 0.66);  // warm halation
  c *= uExp;
  vec2 q = vUv - 0.5; q.x *= uRes.x / uRes.y;
  c *= 1.0 - uVig * smoothstep(0.28, 1.0, length(q) * 1.15);
  c = srgb(shoulder(max(c, 0.0)));
  c += (hash(gl_FragCoord.xy) - 0.5) / 255.0;
  gl_FragColor = vec4(c, 1.0);
}`, { tComp: { value: null }, tB1: { value: null }, tB2: { value: null }, uExp: { value: 1 }, uVig: { value: 0.2 },
  uBloom: { value: 0.35 }, uSeed: { value: 0 }, uKnee: { value: 0.78 }, uRes: { value: new THREE.Vector2() },
  tDepth: { value: null }, tDof: { value: null }, uDebug: { value: 0 }, uNear: { value: .1 }, uFar: { value: 100 }, uFocus: { value: 3 }, uCocK: { value: 0 }, uMaxR: { value: 40 } });

// ------------------------------------------------------------------ procedural textures
let TX = null;
function textures() {
  if (TX) return TX;
  const R = rng(7);
  TX = {
    disc: canvasTex(128, 128, (g) => {
      const r = g.createRadialGradient(64, 64, 0, 64, 64, 64);
      r.addColorStop(0, 'rgba(255,255,255,1)'); r.addColorStop(0.35, 'rgba(255,255,255,0.32)'); r.addColorStop(1, 'rgba(255,255,255,0)');
      g.fillStyle = r; g.fillRect(0, 0, 128, 128);
    }, false),
    haze: canvasTex(512, 512, (g, w, h) => {
      g.filter = 'blur(26px)';
      for (let i = 0; i < 80; i++) {
        const x = R() * w, y = R() * h, r = 40 + R() * 150, a = 0.04 + R() * 0.12;
        const gr = g.createRadialGradient(x, y, 0, x, y, r);
        gr.addColorStop(0, `rgba(255,255,255,${a})`); gr.addColorStop(1, 'rgba(255,255,255,0)');
        g.fillStyle = gr; g.fillRect(0, 0, w, h);
      }
    }, false),
    cork: canvasTex(1024, 576, (g, w, h) => {
      g.fillStyle = '#4a3a2c'; g.fillRect(0, 0, w, h);
      for (let i = 0; i < 26000; i++) {
        const v = 30 + R() * 70 | 0; g.fillStyle = `rgba(${v + 22},${v + 10},${v},${0.3 + R() * 0.4})`;
        g.fillRect(R() * w, R() * h, 1 + R() * 2.5, 1 + R() * 2.5);
      }
      g.filter = 'blur(40px)';
      for (let i = 0; i < 14; i++) { g.fillStyle = `rgba(0,0,0,${0.12 + R() * 0.15})`; g.beginPath(); g.arc(R() * w, R() * h, 60 + R() * 160, 0, 7); g.fill(); }
      g.filter = 'none';
      for (let i = 0; i < 40; i++) { g.fillStyle = 'rgba(0,0,0,0.5)'; g.beginPath(); g.arc(R() * w, R() * h, 1.6, 0, 7); g.fill(); }  // old pin holes
    }),
  };
  return TX;
}

function stripTexture(R, stills) {
  return canvasTex(256, 1024, (g, w, h) => {
    g.fillStyle = '#100d0a'; g.fillRect(0, 0, w, h);
    let k = 0;
    for (let y = 22; y < h - 150; y += 196) {
      const im = stills.length ? stills[k++ % stills.length] : null;
      if (im) {
        g.save(); g.globalAlpha = 0.85; g.filter = 'sepia(0.7) contrast(1.15) brightness(0.9)';
        g.translate(0, y + 170); g.scale(1, -1); g.drawImage(im, 46, 0, w - 92, 170); g.restore();
      } else {
        g.fillStyle = `rgba(${150 + R() * 60 | 0},${100 + R() * 40 | 0},${55 + R() * 30 | 0},0.5)`; g.fillRect(46, y, w - 92, 170);
      }
    }
    g.globalCompositeOperation = 'destination-out';
    for (let y = 6; y < h; y += 34) { g.fillRect(12, y, 20, 17); g.fillRect(w - 32, y, 20, 17); }
  });
}

function paperTexture(lines, hl, hlProg, title) {
  return canvasTex(900, 1200, (g, w, h) => {
    g.fillStyle = '#e8e1d0'; g.fillRect(0, 0, w, h);
    const R = rng(11);
    for (let i = 0; i < 9000; i++) { g.fillStyle = `rgba(90,70,40,${R() * 0.05})`; g.fillRect(R() * w, R() * h, 2, 2); }
    g.fillStyle = '#1c1a17'; g.font = 'bold 30px "American Typewriter", "Courier New", monospace';
    g.fillText(title || 'SCENE 47 — INT. FARMHOUSE — NIGHT', 70, 110);
    g.font = '27px "American Typewriter", "Courier New", monospace';
    let y = 190;
    for (const ln of lines) {
      if (ln === hl && hlProg > 0) {
        const tw = g.measureText(ln).width * hlProg;
        g.fillStyle = 'rgba(255,214,0,0.62)'; g.fillRect(64, y - 28, tw + 12, 38);
      }
      g.fillStyle = '#1c1a17'; g.fillText(ln, 70, y); y += 52;
    }
  });
}

function cardTexture(text, font, color = '#1a1712', bg = '#efe9da') {
  return canvasTex(512, 300, (g, w, h) => {
    g.fillStyle = bg; g.fillRect(0, 0, w, h);
    g.strokeStyle = 'rgba(200,60,60,0.35)'; g.lineWidth = 2; g.beginPath(); g.moveTo(0, 62); g.lineTo(w, 62); g.stroke();
    g.strokeStyle = 'rgba(70,110,170,0.22)'; for (let y = 100; y < h; y += 38) { g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke(); }
    g.fillStyle = color; g.font = font; g.textAlign = 'center';
    const words = text.split(' '); let line = '', y = 128; const lines = [];
    for (const wd of words) { const t = line ? line + ' ' + wd : wd; if (g.measureText(t).width > w - 60) { lines.push(line); line = wd; } else line = t; }
    lines.push(line);
    y = h / 2 - (lines.length - 1) * 22 + 18;
    for (const l of lines) { g.fillText(l, w / 2, y); y += 46; }
  });
}

function clippingTexture(R, head) {
  return canvasTex(512, 640, (g, w, h) => {
    g.fillStyle = '#d8d0bc'; g.fillRect(0, 0, w, h);
    g.fillStyle = '#16130f'; g.font = 'bold 46px "Times New Roman", Georgia, serif'; g.textAlign = 'left';
    const words = head.split(' '); let line = '', y = 70;
    for (const wd of words) { const t = line ? line + ' ' + wd : wd; if (g.measureText(t).width > w - 50) { g.fillText(line, 24, y); y += 50; line = wd; } else line = t; }
    g.fillText(line, 24, y); y += 30;
    g.fillStyle = 'rgba(22,19,15,0.55)';
    for (let c = 0; c < 2; c++) for (let yy = y + 10; yy < h - 20; yy += 15) g.fillRect(24 + c * 240, yy, 210 - (R() < 0.12 ? 90 : R() * 30), 6);
  });
}

function tagTexture(text) {
  return canvasTex(512, 96, (g, w, h) => {
    g.fillStyle = 'rgba(8,8,8,0.72)'; g.fillRect(0, 0, w, h);
    g.fillStyle = '#d62a1e'; g.beginPath(); g.arc(34, h / 2, 10, 0, 7); g.fill();
    g.fillStyle = '#f2ede4'; g.font = '500 46px "SF Mono", Menlo, monospace'; g.textBaseline = 'middle';
    g.fillText(text, 60, h / 2 + 2);
  });
}

// ------------------------------------------------------------------ scene materials
// lights the haze and dust scatter (screens, practicals): shared by every haze sheet
const SCATTER = { pos: { value: [V(0, -99, 0), V(0, -99, 0), V(0, -99, 0)] }, amt: { value: [0, 0, 0] } };
function hazeMaterial(intensity, color, scroll) {
  return new THREE.ShaderMaterial({
    uniforms: { uTex: { value: textures().haze }, uI: { value: intensity }, uCol: { value: new THREE.Color(color) }, uTime: { value: 0 }, uScroll: { value: new THREE.Vector2(...scroll) },
      uLP: SCATTER.pos, uLI: SCATTER.amt },
    vertexShader: 'varying vec2 vUv; varying float vZ; varying vec3 vW; void main(){ vUv = uv; vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; vec4 mv = viewMatrix * w; vZ = -mv.z; gl_Position = projectionMatrix * mv; }',
    fragmentShader: `uniform sampler2D uTex; uniform float uI, uTime; uniform vec3 uCol; uniform vec2 uScroll; uniform vec3 uLP[3]; uniform float uLI[3]; varying vec2 vUv; varying float vZ; varying vec3 vW;
      void main(){ float a = texture2D(uTex, vUv * 0.85 + uScroll * uTime).r * texture2D(uTex, vUv * 0.5 - uScroll.yx * uTime * 0.7 + 0.3).r * 2.0;
        float e = smoothstep(0.0, 0.35, vUv.x) * smoothstep(1.0, 0.65, vUv.x) * smoothstep(0.0, 0.35, vUv.y) * smoothstep(1.0, 0.65, vUv.y);
        float lit = 0.04; for (int i = 0; i < 3; i++) { vec3 q = vW - uLP[i]; lit += uLI[i] / (1.0 + dot(q, q) * 0.9); }
        gl_FragColor = vec4(uCol * a * e * uI * lit * smoothstep(0.4, 2.0, vZ), 1.0); }`,
    blending: THREE.AdditiveBlending, transparent: true, depthWrite: false, side: THREE.DoubleSide,
  });
}

function shaftMaterial(intensity, color) {
  return new THREE.ShaderMaterial({
    uniforms: { uI: { value: intensity }, uCol: { value: new THREE.Color(color) }, uTime: { value: 0 } },
    vertexShader: `varying vec3 vN, vV, vW; varying float vH;
      void main(){ vH = uv.y; vec4 w = modelMatrix * vec4(position, 1.0); vW = w.xyz; vN = normalize(mat3(modelMatrix) * normal); vV = normalize(cameraPosition - w.xyz);
        gl_Position = projectionMatrix * viewMatrix * w; }`,
    fragmentShader: `uniform float uI, uTime; uniform vec3 uCol; varying vec3 vN, vV, vW; varying float vH;
      void main(){ float rim = pow(abs(dot(normalize(vN), normalize(vV))), 2.2);
        float along = smoothstep(0.0, 0.6, vH) * (0.35 + 0.65 * vH);
        float n = 0.72 + 0.28 * sin(vW.x * 2.7 + uTime * 0.35) * sin(vW.z * 1.9 - uTime * 0.27 + vW.y * 1.3);
        gl_FragColor = vec4(uCol * uI * rim * along * n, 1.0); }`,
    blending: THREE.AdditiveBlending, transparent: true, depthWrite: false, side: THREE.DoubleSide,
  });
}

const dustMaterial = new THREE.ShaderMaterial({
  uniforms: { uTime: { value: 0 }, uFocus: { value: 3 }, uCocK: { value: 0 }, uPx: { value: 1000 }, uMax: { value: 90 }, uBright: { value: 1 },
    uLights: { value: [V(0, 0, 0), V(0, 0, 0), V(0, 0, 0)] }, uLightI: { value: [0, 0, 0] },
    tDepth: { value: null }, uRes: { value: new THREE.Vector2() }, uNear: { value: .1 }, uFar: { value: 100 }, uAlpha: { value: 1 } },
  vertexShader: `attribute float aSeed; uniform float uTime, uFocus, uCocK, uPx, uMax, uBright; uniform vec3 uLights[3]; uniform float uLightI[3];
    varying float vA, vD, vZ;
    void main(){
      vec3 p = position; float s = aSeed * 6.2831;
      p += vec3(sin(uTime * 0.13 + s) * 0.16, sin(uTime * 0.07 + s * 1.7) * 0.1 + uTime * 0.02 * (fract(aSeed * 7.0) - 0.35), cos(uTime * 0.11 + s * 2.3) * 0.16);
      vec4 w = modelMatrix * vec4(p, 1.0); vec4 mv = viewMatrix * w; float z = -mv.z; vZ = z;
      float coc = uCocK * abs(z - uFocus) / max(z, 1e-3);
      float base = max(1.3, (0.0016 + 0.0022 * fract(aSeed * 31.0)) * uPx / max(z, 1e-3));
      float d = clamp(max(base, coc), 1.0, uMax);
      float lit = 0.06;
      for (int i = 0; i < 3; i++) { vec3 q = w.xyz - uLights[i]; lit += uLightI[i] / (1.0 + dot(q, q) * 1.2); }
      vA = uBright * lit * (0.35 + 0.65 * fract(aSeed * 13.0)) * max(base * base / (d * d), 0.035);
      vD = d; gl_PointSize = d;
      gl_Position = projectionMatrix * mv;
      if (z < 0.04) gl_Position = vec4(9.0, 9.0, 9.0, 1.0);
    }`,
  fragmentShader: `uniform sampler2D tDepth; uniform vec2 uRes; uniform float uNear, uFar, uAlpha; varying float vA, vD, vZ;
    float linZ(float d){ float z = d * 2.0 - 1.0; return 2.0 * uNear * uFar / (uFar + uNear - z * (uFar - uNear)); }
    void main(){
      vec2 c = gl_PointCoord * 2.0 - 1.0; float r = length(c); if (r > 1.0) discard;
      float sz = linZ(texture2D(tDepth, gl_FragCoord.xy / uRes).x); if (vZ > sz + 0.03) discard;
      float disc = vD > 3.5 ? smoothstep(1.0, 0.86, r) * (0.8 + 0.35 * smoothstep(0.6, 0.95, r)) : max(1.0 - r * r, 0.0);
      gl_FragColor = vec4(vec3(1.0, 0.92, 0.8) * vA * disc * uAlpha, 1.0);
    }`,
  blending: THREE.AdditiveBlending, transparent: true, depthTest: false, depthWrite: false,
});

// ------------------------------------------------------------------ objects
function makeScreen(tex, aspect, h, tint, gain = 1.0) {
  const grp = new THREE.Group(); const w = h * aspect;
  const mat = new THREE.MeshBasicMaterial({ map: tex, color: new THREE.Color(gain, gain, gain), fog: true });
  const plane = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat); grp.add(plane);
  const bez = new THREE.Mesh(new THREE.BoxGeometry(w * 1.02, h * 1.027, 0.035), new THREE.MeshStandardMaterial({ color: 0x050505, roughness: 0.45, metalness: 0.4 }));
  bez.position.z = -0.02; bez.castShadow = true; grp.add(bez);
  const tc = new THREE.Color(...tint);
  const glow = new THREE.Mesh(new THREE.PlaneGeometry(w * 2.3, h * 2.6), new THREE.MeshBasicMaterial({ map: textures().disc, color: tc.clone().multiplyScalar(0.09), transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, fog: true }));
  glow.position.z = -0.05; grp.add(glow);
  const L = new THREE.PointLight(tc, 2.6, 8, 2); L.position.set(0, 0, 0.7); grp.add(L);
  grp.userData = { plane, mat, w, h, L, glow };
  return grp;
}

function makePhoto(tex, aspect, h, R) {
  const grp = new THREE.Group(); const w = h * aspect; const m = h * 0.06;
  const border = new THREE.Mesh(new THREE.PlaneGeometry(w + 2 * m, h + 3.2 * m), new THREE.MeshStandardMaterial({ color: 0xd9d2c2, roughness: 0.85 }));
  border.position.y = -0.6 * m; border.castShadow = true; border.receiveShadow = true; grp.add(border);
  const img = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshStandardMaterial({ map: tex, roughness: 0.55, metalness: 0.0 }));
  img.position.z = 0.0015; img.receiveShadow = true; grp.add(img);
  grp.rotation.z = (R() - 0.5) * 0.09;
  grp.userData = { w, h, img };
  return grp;
}

function makePin(color = 0xa3150f) {
  const g = new THREE.Group();
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.026, 20, 14), new THREE.MeshStandardMaterial({ color, roughness: 0.3, metalness: 0.1 }));
  head.position.z = 0.045; head.castShadow = true; g.add(head);
  const needle = new THREE.Mesh(new THREE.CylinderGeometry(0.004, 0.004, 0.05, 8), new THREE.MeshStandardMaterial({ color: 0xaaaaaa, metalness: 0.9, roughness: 0.25 }));
  needle.rotation.x = Math.PI / 2; needle.position.z = 0.02; g.add(needle);
  return g;
}

function makeDust(R, n, box) {
  const pos = new Float32Array(n * 3), seed = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    pos[3 * i] = lerp(box[0], box[1], R()); pos[3 * i + 1] = lerp(box[2], box[3], R()); pos[3 * i + 2] = lerp(box[4], box[5], R()); seed[i] = R();
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('aSeed', new THREE.BufferAttribute(seed, 1));
  const p = new THREE.Points(g, dustMaterial); p.frustumCulled = false;
  return p;
}

function makeDepthSlab(tex, depthTex, aspect, h, relief) {
  const w = h * aspect;
  const geo = new THREE.PlaneGeometry(w, h, 360, Math.round(360 / aspect));
  const mat = new THREE.ShaderMaterial({
    uniforms: { tMap: { value: tex }, tDepth: { value: depthTex }, uRelief: { value: relief }, uFogD: { value: 0.1 }, uFogC: { value: new THREE.Color(0) }, uTexel: { value: new THREE.Vector2(1 / 512, 1 / 512) } },
    vertexShader: `uniform sampler2D tDepth; uniform float uRelief; varying vec2 vUv; varying float vZ;
      void main(){ vUv = uv; float d = texture2D(tDepth, uv).r; vec3 p = position + vec3(0.0, 0.0, (d - 0.5) * uRelief);
        vec4 mv = modelViewMatrix * vec4(p, 1.0); vZ = -mv.z; gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform sampler2D tMap, tDepth; uniform float uFogD; uniform vec3 uFogC; uniform vec2 uTexel; varying vec2 vUv; varying float vZ;
      void main(){
        float g = abs(texture2D(tDepth, vUv + vec2(uTexel.x, 0.0)).r - texture2D(tDepth, vUv - vec2(uTexel.x, 0.0)).r)
                + abs(texture2D(tDepth, vUv + vec2(0.0, uTexel.y)).r - texture2D(tDepth, vUv - vec2(0.0, uTexel.y)).r);
        vec3 c = texture2D(tMap, vUv).rgb * (1.0 - smoothstep(0.05, 0.25, g) * 0.55);  // darken stretched rubber at depth edges
        float e = smoothstep(0.0, 0.06, vUv.x) * smoothstep(1.0, 0.94, vUv.x) * smoothstep(0.0, 0.08, vUv.y) * smoothstep(1.0, 0.92, vUv.y);
        c *= e;
        float f = 1.0 - exp(-pow(uFogD * vZ, 2.0));
        gl_FragColor = vec4(mix(c, uFogC, f), 1.0);
      }`,
  });
  const m = new THREE.Mesh(geo, mat);
  m.userData = { w, h };
  return m;
}

// distance at which a plane of width w fills the frame width (fill-crop, same as the 2D canvas)
// distance at which an object w x h covers the frame. Landscape: fit the width (unchanged since v1).
// Portrait (9:16): fit the height and crop the sides, like the 2D centre fill, so the picture is not a small card in a void.
const fillDist = (w, fovDeg, aspect, h) => {
  const t = 2 * Math.tan(fovDeg * D2R / 2), dW = w / (t * aspect);
  return (aspect < 1 && h) ? Math.min(dW, h / t) : dW;
};

// ------------------------------------------------------------------ stage presets
const STAGES = {
  darkroom_fog_v1: { fog: 0x020203, density: 0.075, haze: 0.03, hazeCol: 0x8a96a8, shaft: 0.07, shaftCol: 0xb9c6d8, dust: 2600, floor: true, ambient: 0.05, exposure: 1.0 },
  noir_board_v1: { fog: 0x030202, density: 0.05, haze: 0.02, hazeCol: 0x968c80, shaft: 0.06, shaftCol: 0xffd6a0, dust: 2000, floor: false, ambient: 0.06, exposure: 1.0 },
};

function buildStage(S, scene, R, opts = {}) {
  const st = STAGES[S.stage] || STAGES.darkroom_fog_v1;
  scene.background = new THREE.Color(st.fog);
  scene.fog = new THREE.FogExp2(st.fog, st.density * (opts.fogMul ?? 1));
  scene.add(new THREE.AmbientLight(0x8090a8, st.ambient));
  const dyn = [];
  const cx = opts.center ?? V(0, 0, 0);
  // haze sheets at several depths
  for (let i = 0; i < 7; i++) {
    const m = hazeMaterial(st.haze * (0.5 + R()), st.hazeCol, [(R() - .5) * .02, (R() - .5) * .012]);
    const p = new THREE.Mesh(new THREE.PlaneGeometry(9 + R() * 6, 5 + R() * 3), m);
    p.position.set(cx.x + (R() - .5) * 6, cx.y + (R() - .5) * 1.2, cx.z + 0.6 + i * 1.1 + R() * .5);
    p.userData.face = true; scene.add(p); dyn.push(m);
  }
  // light shafts from above
  const shafts = opts.shafts ?? [[-1.4, 3.2, -0.6, 0.25], [1.7, 3.4, 0.4, -0.2]];
  for (const [x, y, z, tilt] of shafts) {
    const m = shaftMaterial(st.shaft * (opts.shaftMul ?? 1), st.shaftCol);
    const c = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 1.15, 6.5, 48, 1, true), m);
    c.position.set(cx.x + x, cx.y + y - 3.25, cx.z + z); c.rotation.z = tilt; c.rotation.x = 0.12;
    scene.add(c); dyn.push(m);
  }
  if (st.floor && opts.floor !== false) {
    const f = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), new THREE.MeshStandardMaterial({ color: 0x0b0b0c, roughness: 0.32, metalness: 0.2 }));
    f.rotation.x = -Math.PI / 2; f.position.y = cx.y - 1.35; f.receiveShadow = true; scene.add(f);
  }
  const box = opts.dustBox ?? [cx.x - 4, cx.x + 4, cx.y - 1.4, cx.y + 1.8, cx.z - 0.5, cx.z + 9];
  const dust = makeDust(R, Math.round(st.dust * (opts.dustMul ?? 1)), box);
  return { st, dyn, dust };
}

// ------------------------------------------------------------------ content (per-frame textures)
class Content {
  constructor(spec) { this.spec = spec; this.cache = new Map(); this.tex = null; this.cur = -1; }
  url(k) { const f = this.spec.frames; return f[clamp(k, 0, f.length - 1)]; }
  async init() { const bmp = await loadBitmap(this.url(0)); this.tex = bitmapTex(bmp); this.cur = 0; this.bmp0 = bmp; return this; }
  prefetch(k) { for (let j = k; j < k + 6; j++) { const u = this.url(j); if (!this.cache.has(u)) this.cache.set(u, loadBitmap(u)); } }
  async set(k) {
    const u = this.url(k);
    if (u === this.curUrl) return;
    this.prefetch(k);
    const bmp = await this.cache.get(u);
    this.tex.image = bmp; this.tex.needsUpdate = true; this.curUrl = u;
    for (const [key, p] of this.cache) { if (key !== u && this.spec.frames.indexOf(key) < this.spec.frames.indexOf(u)) { this.cache.delete(key); p.then(b => b !== bmp && b.close && b.close()); } }
  }
}

// ------------------------------------------------------------------ camera macros
// Each macro: build(S, R, scene, ctx) -> { cam(t) -> {pos, target, roll, focal, focus, fstop, vig}, update(t), anchors: [Vector3], lights }
const MACROS = {};

function screenStage(S, R, scene, ctx, opts = {}) {
  const A = ctx.a; const h = 1.0;
  const scr = makeScreen(A.tex, ctx.spec.a.aspect, h, ctx.spec.a.tint || [0.7, 0.75, 0.85], 1.0);
  scene.add(scr);
  const stage = buildStage(S, scene, R, opts);
  scene.add(stage.dust);
  return { scr, stage };
}

function addTag(scene, ctx, scr, focal, dist) {
  if (!ctx.spec.tag) return null;
  const t = tagTexture(ctx.spec.tag);
  const fov = vfov(focal); const visH = 2 * dist * Math.tan(fov * D2R / 2); const visW = visH * W / H;
  const m = new THREE.Mesh(new THREE.PlaneGeometry(0.32, 0.06), new THREE.MeshBasicMaterial({ map: t, transparent: true, depthWrite: false, fog: false }));
  m.position.set(-visW / 2 + 0.16 + visW * 0.035, visH / 2 - visH * (H > W ? 0.15 : 0.075) - 0.03, 0.12);  // portrait: below the top UI band
  scene.add(m);
  return m;
}

MACROS.dolly_3d_in = (S, R, scene, ctx) => {
  const focal = 40, fov = vfov(focal), aspect = W / H;
  const { scr, stage } = screenStage(S, R, scene, ctx);
  const dF = fillDist(scr.userData.w, fov, aspect, scr.userData.h);
  const z0 = dF * 3.4;
  // out-of-focus film strips hanging across the dolly path
  const strips = [];
  const places = [[-0.55, 0.15, z0 - 0.55, 0.25], [0.62, -0.05, z0 - 1.25, -0.3], [-0.3, 0.3, dF + 0.75, 0.1], [0.85, 0.2, dF + 1.5, -0.15]];
  for (const [x, y, z, ry] of places) {
    const s = new THREE.Mesh(new THREE.PlaneGeometry(0.2, 2.6), new THREE.MeshStandardMaterial({ map: ctx.stripTex, transparent: true, alphaTest: 0.5, roughness: 0.6, side: THREE.DoubleSide }));
    s.position.set(x, y, z); s.rotation.y = ry; s.rotation.z = (R() - .5) * 0.1; scene.add(s); strips.push(s);
  }
  return {
    anchors: [V(0, 0, 0), ...strips.map(s => s.position)],
    lights: [V(0, 0, 0.4)],
    cam(t) {
      const p = t / S.dur; const e = E.cubic(p);
      const z = lerp(z0, dF, e);
      const x = 0.42 * (1 - e) * Math.cos(p * 2.2), y = 0.06 * Math.sin(p * 3.1) * (1 - e);
      return { pos: V(x, y, z), target: V(x * 0.25, y * 0.25, 0), roll: (1 - e) * 1.4 * D2R, focal, focus: z, fstop: 1.8, vig: 0.22 };
    },
    update(t) { strips.forEach((s, i) => { s.rotation.y += 0; s.position.x += Math.sin(t * 0.6 + i) * 0.0003; }); },
  };
};

MACROS.dolly_3d_full = (S, R, scene, ctx) => {
  const focal = 40, fov = vfov(focal), aspect = W / H;
  const { scr } = screenStage(S, R, scene, ctx, { dustMul: 0.8 });
  const dF = fillDist(scr.userData.w, fov, aspect, scr.userData.h);
  const tag = addTag(scene, ctx, scr, focal, dF);
  const z0 = dF * 1.75; const tIn = Math.min(1.5, S.dur * 0.45);
  return {
    anchors: [V(0, 0, 0)], lights: [V(0, 0, 0.4)],
    cam(t) {
      const e = E.outCubic(t / tIn); const late = Math.max(0, t - tIn) / Math.max(S.dur - tIn, 0.1);
      const z = lerp(z0, dF, e) * (1 - 0.035 * late);
      const x = 0.14 * (1 - e);
      return { pos: V(x, 0.02 * (1 - e), z), target: V(0, 0, 0), roll: (1 - e) * 0.9 * D2R, focal, focus: z, fstop: 2.0, vig: lerp(0.3, 0.14, e) };
    },
    update(t) { if (tag) tag.material.opacity = sstep(tIn * 0.6, tIn * 0.6 + 0.35, t); },
  };
};

// Uneasy slow roll. Depth comes from three places, so it never reads as a rotated flat:
// a still is a Depth-Anything relief mesh (the picture itself has parallax), the camera
// crabs sideways while it creeps in, and two near-lens film strips slide out of frame.
// The strips are gone and the relief is shallow by the last frame, so a whip_fly_3d out of
// this shot (which probes this camera and lands on a flat screen) does not pop.
MACROS.dutch_creep_3d = (S, R, scene, ctx) => {
  const focal = 45, fov = vfov(focal), aspect = W / H;
  const sa = ctx.spec.a; const h = 1.0;
  let w, zS = 0, slab = null, stage;
  if (ctx.depthTex) {
    slab = makeDepthSlab(ctx.a.tex, ctx.depthTex, sa.aspect, h, 0.42); scene.add(slab); w = slab.userData.w;
    stage = buildStage(S, scene, R, { floor: false, fogMul: 1.35, shafts: [[0.2, 3.4, 0.3, 0.05]], shaftMul: 1.3, dustMul: 0.8 });
    slab.material.uniforms.uFogC.value = new THREE.Color(stage.st.fog);
    zS = ((sa.subject_depth ?? 0.75) - 0.5) * 0.42;
    const L = new THREE.PointLight(new THREE.Color(...(sa.tint || [0.7, 0.75, 0.85])), 2.6, 8, 2); L.position.set(0, 0, 0.7); scene.add(L);
  } else {
    const r = screenStage(S, R, scene, ctx, { fogMul: 1.35, shafts: [[0.2, 3.4, 0.3, 0.05]], shaftMul: 1.3 }); w = r.scr.userData.w; stage = r.stage;
  }
  scene.add(stage.dust);
  const dF = fillDist(w, fov, aspect, h);
  const z0 = dF * 1.5, z1 = dF * 1.08;
  const strips = [];
  for (const [x, y, z, ry] of [[-0.5, 0.1, z0 - 0.42, 0.35], [-0.16, -0.25, z0 - 0.75, 0.15]]) {
    const st = new THREE.Mesh(new THREE.PlaneGeometry(0.16, 2.4), new THREE.MeshStandardMaterial({ map: ctx.stripTex, transparent: true, alphaTest: 0.5, roughness: 0.6, side: THREE.DoubleSide }));
    st.position.set(x, y, z); st.rotation.y = ry; st.rotation.z = 0.06; scene.add(st); strips.push(st);
  }
  const target = V(0, -0.02, zS);
  return {
    anchors: [V(-0.4, 0.25, 0), V(0.4, -0.25, 0), target, ...strips.map(s => s.position)], lights: [V(0, 0, 0.4)],
    cam(t) {
      const p = t / S.dur; const e = E.sine(p);
      const z = lerp(z0, z1, e);
      const x = lerp(-0.3, 0.16, e);  // crab right: near strips sweep out left, the relief turns
      return { pos: V(x, -0.04 + 0.015 * Math.sin(p * 2.3), z), target: V(lerp(-0.08, 0.0, e), -0.02, 0), roll: -2.5 * D2R * E.inQuad(p),
               focal, focus: z - zS, fstop: 2.0, vig: lerp(0.2, 0.65, E.inQuad(p)) };
    },
    update(t) { if (slab) slab.material.uniforms.uRelief.value = lerp(0.42, 0.3, sstep(0.75, 1.0, t / S.dur)); },
  };
};

MACROS.orbit_parallax = (S, R, scene, ctx) => {
  const focal = 50, fov = vfov(focal), aspect = W / H;
  const sa = ctx.spec.a; const h = 1.0;
  const slab = makeDepthSlab(ctx.a.tex, ctx.depthTex, sa.aspect, h, 0.55);
  scene.add(slab);
  const stage = buildStage(S, scene, R, { floor: false, dustMul: 0.7 });
  scene.add(stage.dust);
  slab.material.uniforms.uFogC.value = new THREE.Color(stage.st.fog);
  const subj = (sa.subject_depth ?? 0.75) - 0.5; const zS = subj * 0.55;
  const dF = fillDist(slab.userData.w, fov, aspect, slab.userData.h) * 1.02;
  const target = V(0, 0, zS);
  return {
    anchors: [V(-0.5, 0.3, 0), V(0.5, -0.3, 0), target], lights: [V(0, 0, 0.6)],
    cam(t) {
      const p = t / S.dur; const e = E.sine(p);
      const a = lerp(-6, 6, e) * D2R; const r = (dF - zS) * lerp(1.0, 0.95, e);
      return { pos: V(target.x + Math.sin(a) * r, target.y + 0.04 * Math.sin(p * 3), target.z + Math.cos(a) * r), target, roll: 0, focal, focus: r, fstop: 2.0, vig: 0.24 };
    },
    update() {},
  };
};

MACROS.rack_3d_layers = (S, R, scene, ctx) => {
  const focal = 50, fov = vfov(focal), aspect = W / H;
  const { scr } = screenStage(S, R, scene, ctx, { dustMul: 0.8 });
  const dF = fillDist(scr.userData.w, fov, aspect, scr.userData.h);
  const zc = dF * 1.35;  // screen fills ~75% of the frame width
  const doc = ctx.spec.doc || { lines: ['BEN: The cellar is a death trap.', 'HARRY: The cellar is the safest place!', 'BEN: Then go down there.', '(He boards the window.)'], hl: '' };
  let hlProg = -1; const tex = paperTexture(doc.lines, doc.hl, 0, doc.title);
  const paper = new THREE.Mesh(new THREE.PlaneGeometry(0.21, 0.28), new THREE.MeshStandardMaterial({ map: tex, roughness: 0.8 }));
  const dDoc = 0.5;
  const visH = 2 * dDoc * Math.tan(fov * D2R / 2), visW = visH * aspect;
  paper.position.set(-visW * 0.2, -visH * 0.1, zc - dDoc); paper.rotation.set(-0.08, 0.42, 0.03);
  scene.add(paper);
  const lamp = new THREE.PointLight(0xffe2c0, 0.35, 2, 2); lamp.position.set(paper.position.x + 0.35, paper.position.y + 0.45, paper.position.z + 0.35); scene.add(lamp);
  const tPull = clamp(S.dur * 0.5, 0.8, S.dur - 0.8), pullD = 0.6;
  return {
    anchors: [V(0, 0, 0), paper.position.clone()], lights: [V(0, 0, 0.4), lamp.position.clone()],
    cam(t) {
      const p = t / S.dur;
      const pos = V(0.06 - 0.12 * E.sine(p), 0.02, zc - 0.08 * E.sine(p));
      // focus pull in diopters over 0.6 s
      const k = E.cubic((t - tPull) / pullD);
      const nearD = pos.distanceTo(paper.position), farD = pos.z;
      const focus = 1 / lerp(1 / nearD, 1 / farD, k);
      return { pos, target: V(-0.05, 0, 0), roll: 0, focal, focus, fstop: 1.6, vig: 0.24 };
    },
    update(t) {
      if (!doc.hl) return;
      const hp = Math.round(clamp((t - 0.25) / 0.8, 0, 1) * 20) / 20;
      if (hp !== hlProg) { hlProg = hp; paper.material.map.dispose(); paper.material.map = paperTexture(doc.lines, doc.hl, hp, doc.title); paper.material.needsUpdate = true; }
    },
  };
};

MACROS.pull_to_board = (S, R, scene, ctx) => {
  const focal = 35, fov = vfov(focal), aspect = W / H;
  scene.background = new THREE.Color(0x030202);
  const board = new THREE.Mesh(new THREE.PlaneGeometry(9, 5.2), new THREE.MeshStandardMaterial({ map: textures().cork, roughness: 0.94, metalness: 0 }));
  board.receiveShadow = true; scene.add(board);
  const frame = new THREE.Mesh(new THREE.BoxGeometry(9.2, 5.4, 0.06), new THREE.MeshStandardMaterial({ color: 0x1a120c, roughness: 0.6 }));
  frame.position.z = -0.04; scene.add(frame);
  const stage = buildStage({ ...S, stage: 'noir_board_v1' }, scene, R, { floor: false, center: V(0, 0, 0.2), shafts: [[-0.6, 3.4, 1.9, 0.22]], shaftMul: 0.9, dustBox: [-3, 3, -1.8, 1.8, 0.15, 6.5], fogMul: 0.5 });
  scene.add(stage.dust);
  const sa = ctx.spec.a; const ph = 0.58;
  const pins = [];
  const pinFor = (g, color) => { const p = makePin(color); p.position.set(g.position.x + (R() - .5) * 0.04, g.position.y + g.userData.h / 2 + 0.005, 0); scene.add(p); pins.push(p); return p; };
  // the shot we just watched, printed and pinned
  const mainPos = V(-0.78, 0.22, 0.02);
  const main = makePhoto(ctx.a.tex, sa.aspect, ph, R); main.rotation.z = -0.012; main.position.copy(mainPos); scene.add(main);
  const mm = main.userData.img.material; mm.emissiveMap = ctx.a.tex; mm.emissive = new THREE.Color(1, 1, 1);
  const pMain = pinFor(main);
  // earlier evidence (previous payoff stills), clustered so the end frame is full
  const others = ctx.board || [];
  const slots = [[0.98, -0.34, 0.92], [-2.15, -0.62, 0.7], [2.3, 0.58, 0.68], [-2.2, 0.85, 0.62], [0.22, 1.02, 0.6], [0.12, -1.25, 0.62], [2.45, -1.0, 0.6]];
  let pNext = null, nextPos = null; const placed = [];
  slots.forEach((sl, i) => {
    const o = others.length ? others[i % others.length] : null;
    if (!o) return;
    const g = makePhoto(o.tex, o.aspect, ph * sl[2], R); g.position.set(sl[0], sl[1], 0.02); scene.add(g);
    const pin = pinFor(g, i === 0 ? 0xa3150f : [0xa3150f, 0x1d4fa0, 0xc8a018][i % 3]);
    placed.push(pin);
    if (i === 0) { pNext = pin; nextPos = g.position.clone(); }
  });
  // notes, clippings
  const notes = ctx.spec.board_notes || ['WHO WAS RIGHT?', 'one exit', 'the radio lied?', 'dawn', 'trust = ?'];
  const noteSlots = [[-1.45, 1.25], [1.55, 1.2], [-1.3, -1.35], [1.7, -1.55], [-2.95, 0.05]];
  notes.slice(0, noteSlots.length).forEach((n, i) => {
    const c = new THREE.Mesh(new THREE.PlaneGeometry(0.4, 0.24), new THREE.MeshStandardMaterial({ map: cardTexture(n, '600 54px "Bradley Hand", "Marker Felt", cursive'), roughness: 0.9 }));
    c.position.set(noteSlots[i][0], noteSlots[i][1], 0.014); c.rotation.z = (R() - .5) * 0.16; c.castShadow = true; scene.add(c);
    const p = makePin(0x222222); p.position.set(c.position.x, c.position.y + 0.1, 0); scene.add(p);
  });
  const heads = ctx.spec.board_heads || ['GHOULS SPREAD ACROSS COUNTY', 'POSSE SWEEPS FARMLAND AT DAWN'];
  heads.forEach((hd, i) => {
    const c = new THREE.Mesh(new THREE.PlaneGeometry(0.42, 0.52), new THREE.MeshStandardMaterial({ map: clippingTexture(R, hd), roughness: 0.92 }));
    c.position.set(i ? 3.1 : -3.15, i ? -0.25 : -1.25, 0.013); c.rotation.z = (R() - .5) * 0.12; c.castShadow = true; scene.add(c);
  });
  // static threads between older evidence (the web so far)
  const threadMat = new THREE.MeshStandardMaterial({ color: 0xc01515, emissive: 0x500404, roughness: 0.5 });
  const tube = (a, b, sag, r) => {
    const mid = a.clone().lerp(b, 0.5); mid.y -= sag; mid.z = 0.075;
    return new THREE.TubeGeometry(new THREE.CatmullRomCurve3([a, a.clone().lerp(mid, 0.5).setZ(0.068), mid, mid.clone().lerp(b, 0.5).setZ(0.068), b]), 240, r, 8, false);
  };
  for (const [i, j] of [[1, 3], [4, 2], [5, 6]]) {  // neighbours only: a web, not lines across the board
    if (!placed[i] || !placed[j]) continue;
    const m = new THREE.Mesh(tube(placed[i].position.clone().setZ(0.05), placed[j].position.clone().setZ(0.05), 0.1, 0.0055), threadMat);
    m.castShadow = true; scene.add(m);
  }
  // the new thread: this shot -> the next piece of evidence, drawn on screen
  let thread = null, label = null;
  if (pNext) {
    const a = pMain.position.clone().setZ(0.05), b = pNext.position.clone().setZ(0.05);
    thread = new THREE.Mesh(tube(a, b, 0.2, 0.0095), threadMat.clone());
    thread.material.emissive = new THREE.Color(0x8a0606);
    thread.castShadow = true; thread.geometry.setDrawRange(0, 0); scene.add(thread);
    const lt = ctx.spec.thread_label;
    if (lt) {
      const mid = a.clone().lerp(b, 0.5);
      label = new THREE.Mesh(new THREE.PlaneGeometry(0.6, 0.35), new THREE.MeshStandardMaterial({ map: cardTexture(lt, '700 56px "Bradley Hand", "Marker Felt", cursive', '#8a0d08'), roughness: 0.9, transparent: true }));
      label.position.set(mid.x + 0.02, mid.y - 0.48, 0.03); label.rotation.z = 0.04; label.castShadow = true; scene.add(label);
      label.material.opacity = 0;
    }
  }
  // practical lighting: a warm key pool over the evidence, cool rim fill, darkness at the edges
  const key = new THREE.SpotLight(0xfff1e2, 70, 0, 0.5, 0.85, 2);
  key.position.set(-0.3, 2.2, 3.9); key.target.position.set(0.05, 0.0, 0); scene.add(key, key.target);
  key.castShadow = true; key.shadow.mapSize.set(2048, 2048); key.shadow.bias = -0.0004; key.shadow.camera.near = 1; key.shadow.camera.far = 12;
  const fill = new THREE.SpotLight(0x9ab0d0, 9, 0, 0.8, 1.0, 2); fill.position.set(3.2, -1.6, 2.8); fill.target.position.set(-0.4, 0.2, 0); scene.add(fill, fill.target);
  // camera: open on the print filling the frame width (it cuts from the full-screen line), then a fast pull back
  const dF = fillDist(main.userData.w, fov, aspect, main.userData.h);
  const endT = nextPos ? V((mainPos.x + nextPos.x) / 2, (mainPos.y + nextPos.y) / 2 - 0.08, 0) : V(0, 0, 0);
  const fast = Math.min(1.0, S.dur * 0.4);
  return {
    anchors: [mainPos, endT, ...(nextPos ? [nextPos] : [])], lights: [mainPos.clone().setZ(0.6), endT.clone().setZ(0.8), V(0, 0, 1.5)],
    cam(t) {
      const e = E.outExpo(t / fast) * 0.85 + 0.15 * E.sine(t / S.dur);
      const tgt = mainPos.clone().lerp(endT, E.cubic(t / (S.dur * 0.85)));
      const dist = lerp(dF, 2.55, e);
      const yaw = lerp(0, -10, e) * D2R, pitch = lerp(0, 3.5, e) * D2R;
      const pos = V(tgt.x + Math.sin(yaw) * dist, tgt.y + Math.sin(pitch) * dist, Math.cos(yaw) * dist);
      const roll = (Math.sin(Math.PI * clamp(t / (fast * 1.3), 0, 1)) * 2.6 + 0.5 * E.sine(t / S.dur)) * D2R;
      return { pos, target: tgt, roll, focal, focus: pos.distanceTo(tgt), fstop: 2.0, vig: lerp(0.1, 0.38, e) };
    },
    update(t) {
      const lit = E.sine(t / 0.45); mm.emissiveIntensity = lerp(1.0, 0.12, lit); mm.color.setScalar(lerp(0.0, 1.0, lit));
      if (thread) {
        const k = E.cubic(clamp((t - fast * 0.5) / Math.max(0.8, S.dur * 0.36), 0, 1));
        thread.geometry.setDrawRange(0, Math.floor(k * 240) * 8 * 6);
        if (label) label.material.opacity = sstep(0.7, 1.0, k);
      }
    },
  };
};

// Transition: fly from screen A to screen B through the fog. Start and end camera states are
// the neighbouring shots' own macro cameras at the cut window edges, so the move is seamless.
function probeCam(name, spec, content, dur, t, R) {
  if (!name || !MACROS[name] || name === 'pull_to_board' || name === 'orbit_parallax') return null;
  const ctx = { spec: { ...spec, a: spec._probe, b: null, tag: null, doc: null }, a: content, stripTex: textures().disc, board: [] };
  const M = MACROS[name]({ dur, stage: spec.stage || 'darkroom_fog_v1' }, R, new THREE.Scene(), ctx);
  return M.cam(t);
}

MACROS.whip_fly_3d = (S, R, scene, ctx) => {
  const sp = ctx.spec, sb = sp.a, sa = sp.b;
  const A = makeScreen(ctx.b.tex, sa.aspect, 1.0, sa.tint || [.7, .7, .8]);
  const B = makeScreen(ctx.a.tex, sb.aspect, 1.0, sb.tint || [.7, .7, .8]);
  const bp = V(3.3, 0.1, -0.9); B.position.copy(bp); B.rotation.y = -0.3; scene.add(A, B);
  // the gallery: other evidence floating between and behind, so the fly has something to pass
  const extra = (ctx.board && ctx.board.length ? ctx.board : []).concat(ctx.stripsTex || []);
  const spots = [[1.6, 0.55, -2.6, -0.15, 0.7], [1.2, -0.62, -1.4, -0.2, 0.55], [4.9, -0.2, -3.4, -0.4, 0.8], [-1.4, 0.3, -2.2, 0.25, 0.7]];
  spots.forEach(([x, y, z, ry, hh], i) => {
    const o = extra[i % Math.max(extra.length, 1)];
    const scr = makeScreen(o ? o.tex : ctx.b.tex, o ? o.aspect : sa.aspect, hh, [0.6, 0.62, 0.7], 0.75);
    scr.userData.L.intensity = 0.6; scr.position.set(x, y, z); scr.rotation.y = ry; scene.add(scr);
  });
  A.updateMatrixWorld(); B.updateMatrixWorld();
  const stage = buildStage(S, scene, R, { center: V(2.3, 0, -0.8), dustBox: [-2, 7, -1.4, 1.8, -2.5, 4.5], dustMul: 1.2 });
  scene.add(stage.dust);
  for (let i = 0; i < 3; i++) {  // passing strips between the screens
    const st = new THREE.Mesh(new THREE.PlaneGeometry(0.2, 2.6), new THREE.MeshStandardMaterial({ map: ctx.stripTex, transparent: true, alphaTest: 0.5, side: THREE.DoubleSide }));
    st.position.set(1.0 + i * 1.3, 0.2 * i - 0.1, 0.9 - i * 0.5); st.rotation.y = 0.4; scene.add(st);
  }
  const f0 = 35, aspect = W / H;
  const full = (scr, focal) => fillDist(scr.userData.w, vfov(focal), aspect, scr.userData.h);
  // default ends: each screen filling the frame (same as a 2D fill-crop shot)
  let s0 = { pos: V(0, 0, full(A, f0)), target: V(0, 0, 0), roll: 0, focal: f0 };
  const nB = V(Math.sin(-0.3), 0, Math.cos(-0.3));
  let s1 = { pos: bp.clone().addScaledVector(nB, full(B, f0)), target: bp.clone(), roll: 0, focal: f0 };
  const pa = probeCam(sp.out_cam, { ...sp, _probe: sa }, ctx.b, sp.out_dur, sp.out_t, rng(5));
  if (pa) s0 = { pos: pa.pos.clone().applyMatrix4(A.matrixWorld), target: pa.target.clone().applyMatrix4(A.matrixWorld), roll: pa.roll || 0, focal: pa.focal };
  const pb = probeCam(sp.in_cam, { ...sp, _probe: sb }, ctx.a, sp.in_dur, sp.in_t, rng(6));
  if (pb) s1 = { pos: pb.pos.clone().applyMatrix4(B.matrixWorld), target: pb.target.clone().applyMatrix4(B.matrixWorld), roll: pb.roll || 0, focal: pb.focal };
  return {
    anchors: [V(0, 0, 0), bp], lights: [V(0, 0, 0.5), bp.clone().add(V(0, 0, 0.5))],
    cam(t) {
      const p = t / S.dur; const e = E.quint(p);
      const pos = s0.pos.clone().lerp(s1.pos, e); pos.z += 0.75 * Math.sin(Math.PI * e); pos.y += 0.08 * Math.sin(Math.PI * e);
      const tgt = s0.target.clone().lerp(s1.target, E.quint(clamp(p * 1.08 - 0.04, 0, 1)));
      const roll = lerp(s0.roll, s1.roll, e) - 3.5 * D2R * Math.sin(Math.PI * e);
      return { pos, target: tgt, roll, focal: lerp(s0.focal, s1.focal, e), focus: pos.distanceTo(tgt), fstop: 2.0, vig: 0.22 };
    },
    update() {},
  };
};

// ------------------------------------------------------------------ driver
let CUR = null;

async function ctLoad(spec) {
  targets(spec.w, spec.h);
  const R = rng(spec.seed || 1);
  if (CUR) { CUR.scene.traverse(o => { if (o.geometry) o.geometry.dispose(); }); }
  const scene = new THREE.Scene();
  const ctx = { spec };
  ctx.a = await new Content(spec.a).init();
  if (spec.b) ctx.b = await new Content(spec.b).init();
  if (spec.a.depth) { const bmp = await loadBitmap(spec.a.depth); ctx.depthTex = new THREE.Texture(bmp); ctx.depthTex.flipY = false; ctx.depthTex.needsUpdate = true; }
  const stripBmps = await Promise.all((spec.strips || []).slice(0, 4).map(loadBitmap));
  ctx.stripTex = stripTexture(R, stripBmps);
  ctx.board = await Promise.all((spec.board || []).map(async o => ({ tex: bitmapTex(await loadBitmap(o.url)), aspect: o.aspect })));
  const mk = MACROS[spec.cam];
  if (!mk) throw new Error('unknown 3D camera ' + spec.cam);
  const S = { dur: spec.dur, stage: spec.stage || 'darkroom_fog_v1' };
  const M = mk(S, R, scene, ctx);
  if (spec.tune && spec.tune.hide) scene.traverse(o => { if (spec.tune.hide.includes(o.material?.type === 'ShaderMaterial' ? (o.material.uniforms?.uScroll ? 'haze' : o.material.uniforms?.uCol ? 'shaft' : 'other') : (o.material?.blending === THREE.AdditiveBlending ? 'glow' : 'x'))) o.visible = false; });
  const camera = new THREE.PerspectiveCamera(40, spec.w / spec.h, 0.03, 60);
  scene.traverse(o => { if (o.userData.face) o.userData.face = true; });
  CUR = { spec, scene, ctx, M, camera, S, dyn: [] };
  scene.traverse(o => { if (o.material && o.material.uniforms && o.material.uniforms.uTime) CUR.dyn.push(o.material); });
  return { ok: true, gl: glInfo() };
}

function glInfo() {
  const gl = renderer.getContext(); const ext = gl.getExtension('WEBGL_debug_renderer_info');
  return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
}

function applyCam(camera, st) {
  camera.fov = vfov(st.focal); camera.aspect = W / H; camera.updateProjectionMatrix();
  camera.position.copy(st.pos); camera.up.set(0, 1, 0); camera.lookAt(st.target); camera.rotateZ(st.roll || 0);
  camera.updateMatrixWorld();
}

function motionPx(camera, M, t0, t1) {
  const pts = M.anchors.length ? M.anchors : [V(0, 0, 0)];
  const proj = (t) => { applyCam(camera, M.cam(t)); return pts.map(p => [p.clone().project(camera), p.distanceTo(camera.position)]); };
  const a = proj(t0), b = proj(t1);
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const [pa, da] = a[i], [pb, db] = b[i];
    if (da < 0.4 || db < 0.4 || Math.abs(pa.z) > 1 || Math.abs(pb.z) > 1) continue;  // near-camera occluders are DoF-blurred anyway
    m = Math.max(m, Math.min(W * 0.3, Math.hypot((pa.x - pb.x) * W / 2, (pa.y - pb.y) * H / 2)));
  }
  // roll + zoom about the frame centre: corners move too
  const ca = M.cam(t0), cb = M.cam(t1);
  m = Math.max(m, Math.abs((ca.roll || 0) - (cb.roll || 0)) * W * 0.5);
  return m;
}

function setDof(u, st, camera) {
  const f = st.focal / 1000, N = st.fstop, F = Math.max(st.focus, f * 1.5);
  u.uNear.value = camera.near; u.uFar.value = camera.far; u.uFocus.value = F;
  u.uCocK.value = (f * f / (N * (F - f))) / SENSOR_H * H;  // CoC diameter in px for |z-F|/z = 1
  u.uMaxR.value = H * 0.045;
}

async function ctFrame(k) {
  const { spec, scene, ctx, M, camera } = CUR;
  const fps = spec.fps, t = spec.t0 + (k + 0.5) / fps - 0.5 / fps;  // shot time of frame k
  await ctx.a.set(k); if (ctx.b) await ctx.b.set(k);
  const shutter = (spec.shutter ?? 0.5) / fps;
  const mpx = motionPx(camera, M, t - shutter / 2, t + shutter / 2);
  const maxN = spec.quality === 'preview' ? 8 : 32;
  const N = clamp(Math.ceil(mpx / 2.5), 1, maxN);
  // sub-frame order: the one nearest the centre last (its depth drives DoF)
  const ts = []; for (let i = 0; i < N; i++) ts.push(t - shutter / 2 + (i + 0.5) * shutter / N);
  ts.sort((x, y) => Math.abs(y - t) - Math.abs(x - t));
  renderer.setRenderTarget(RT.acc); renderer.setClearColor(0, 1); renderer.clear();
  renderer.setRenderTarget(RT.dust); renderer.clear();
  const du = dustMaterial.uniforms;
  for (const ti of ts) {
    const st = M.cam(ti);
    M.update(ti);
    CUR.dyn.forEach(m => { m.uniforms.uTime.value = ti; });
    { const L = M.lights || []; for (let i = 0; i < 3; i++) { SCATTER.pos.value[i].copy(L[i] || V(0, -99, 0)); SCATTER.amt.value[i] = L[i] ? 1.0 : 0.0; } }
    applyCam(camera, st);
    scene.traverse(o => { if (o.userData.face) o.quaternion.copy(camera.quaternion); });
    renderer.setRenderTarget(RT.scene); renderer.setClearColor(scene.background || 0, 1); renderer.clear();
    const fog = scene.fog;
    renderer.render(scene, camera);
    Qacc.material.uniforms.tSrc.value = RT.scene.texture; Qacc.material.uniforms.uW.value = 1 / N;
    renderer.setRenderTarget(RT.acc); Qacc.render(renderer);
    // dust: own bokeh discs, depth-tested against this sub-frame's scene depth
    const f = st.focal / 1000, F = Math.max(st.focus, f * 1.5);
    du.uTime.value = ti; du.uFocus.value = F; du.uCocK.value = (f * f / (st.fstop * (F - f))) / SENSOR_H * H; du.uPx.value = H / (2 * Math.tan(camera.fov * D2R / 2));
    du.uMax.value = H * 0.09; du.tDepth.value = RT.scene.depthTexture; du.uRes.value.set(W, H); du.uNear.value = camera.near; du.uFar.value = camera.far;
    du.uAlpha.value = 1 / N; du.uBright.value = 2.2;
    const L = M.lights || []; for (let i = 0; i < 3; i++) { du.uLights.value[i].copy(L[i] || V(0, -99, 0)); du.uLightI.value[i] = L[i] ? 1.0 : 0.0; SCATTER.pos.value[i].copy(L[i] || V(0, -99, 0)); SCATTER.amt.value[i] = L[i] ? 1.0 : 0.0; }
    const dustObj = []; scene.traverse(o => { if (o.isPoints) dustObj.push(o); });
    const ds = new THREE.Scene(); dustObj.forEach(o => ds.add(o));
    renderer.setRenderTarget(RT.dust); renderer.render(ds, camera);
    dustObj.forEach(o => scene.add(o));
    void fog;
  }
  const st = M.cam(t); applyCam(camera, st);
  // depth of field (half res) + composite
  const qd = Qdof.material.uniforms; setDof(qd, st, camera);
  qd.tColor.value = RT.acc.texture; qd.tDepth.value = RT.scene.depthTexture; qd.uTexel.value.set(1 / W, 1 / H);
  qd.uStep.value = Math.max(1.5, qd.uMaxR.value / 16);
  renderer.setRenderTarget(RT.dof); Qdof.render(renderer);
  const qc = Qcomp.material.uniforms; setDof(qc, st, camera);
  qc.tAcc.value = RT.acc.texture; qc.tDof.value = RT.dof.texture; qc.tDepth.value = RT.scene.depthTexture; qc.tDust.value = RT.dust.texture;
  renderer.setRenderTarget(RT.comp); Qcomp.render(renderer);
  // bloom
  Qbright.material.uniforms.tSrc.value = RT.comp.texture; renderer.setRenderTarget(RT.b1); Qbright.render(renderer);
  const blur = (src, tmp, w, h) => {
    const u = Qblur.material.uniforms;
    u.tSrc.value = src.texture; u.uDir.value.set(1 / w, 0); renderer.setRenderTarget(tmp); Qblur.render(renderer);
    u.tSrc.value = tmp.texture; u.uDir.value.set(0, 1 / h); renderer.setRenderTarget(src); Qblur.render(renderer);
  };
  blur(RT.b1, RT.b1t, W >> 2, H >> 2); blur(RT.b1, RT.b1t, W >> 2, H >> 2);
  Qacc.material.uniforms.tSrc.value = RT.b1.texture; Qacc.material.uniforms.uW.value = 1;
  renderer.setRenderTarget(RT.b2); renderer.clear(); Qacc.render(renderer);
  blur(RT.b2, RT.b2t, W >> 3, H >> 3); blur(RT.b2, RT.b2t, W >> 3, H >> 3);
  const qo = Qout.material.uniforms;
  qo.tComp.value = RT.comp.texture; qo.tB1.value = RT.b1.texture; qo.tB2.value = RT.b2.texture;
  qo.uVig.value = st.vig ?? 0.2; qo.uSeed.value = k * 0.618 + (spec.seed || 0); qo.uRes.value.set(W, H);
  setDof(qo, st, camera); qo.tDepth.value = RT.scene.depthTexture; qo.tDof.value = RT.dof.texture; qo.uDebug.value = spec.debug || 0;
  if (spec.tune) { if ('bloom' in spec.tune) qo.uBloom.value = spec.tune.bloom; }
  qo.uExp.value = (STAGES[CUR.S.stage] || STAGES.darkroom_fog_v1).exposure;
  renderer.setRenderTarget(null); Qout.render(renderer);
  return { n: N, mpx: Math.round(mpx * 10) / 10 };
}

window.ctLoad = ctLoad;
window.ctFrame = ctFrame;
window.ctReady = true;
