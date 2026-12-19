"""`ct critique`: the four checks a cut must pass before anyone calls it done.

C1 weave     voice-over share <= 80 %, and every 30 s window contains a movie-line beat.
C2 3D        12 keyframes around the 3D moves -> one sheet for a human/agent to look at,
             plus two numbers that a flat 2D zoom cannot fake:
               parallax  = residual of a global affine fit to dense optical flow, divided
                           by the mean flow. A 2D scale/pan/roll of one image is an affine
                           map, so its residual is ~0; true Z motion makes near and far
                           points move differently.
               layering  = log10(sharpest tile / median tile) of the Laplacian variance:
                           depth of field leaves some regions sharp and others soft.
             2D shots are measured the same way as a control.
C3 slam      last word of each line (from the dialogue stem's envelope) to the next
             hit_sub / braam / riser_vacuum / sub_drop anchor: |gap| < 80 ms.
C4 stems     each line, as mixed, re-separated: non-vocal (score/effects) RMS < -45 dBFS
             at mix level; and no moving film clip over its cap (lint E301).

Long-form (16:9) cuts also get R1-R4 (retention.py): opening, re-hooks, picture holds, dead air.

What C4 is not: separating the score is a dialogue-clarity mix metric. It is not a
copyright clearance, fair use is a legal judgment, and Content ID can still match the
picture and the dialogue.
"""

from __future__ import annotations

import functools
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import catalog, ffmpeg
from .audio import QUOTE_RMS_DB, SR, plan_sfx
from .model import Edit, Ingest
from .thumb import mono_font
from .timeline import Timeline

HITS = {"hit_sub", "braam", "riser_vacuum", "sub_drop", "vine_boom", "record_scratch", "boing_pop", "ding_bell", "bruh_drop", "airhorn", "dun_dun", "error_buzz", "deep_bong", "bass_boost"}  # deep_bong/bass_boost: story Short punch sounds (2026-12-13)
SHORT_REACH = 1.0  # a Short: a line is judged only when a hit follows within this many seconds (not every line is a payoff)
VO_MAX = 0.80
WINDOW = 30.0
SLAM_MS = 80.0
BLEED_DB = -45.0
PARALLAX_MIN = 0.30   # still-sourced keyframes: block residual / flow
LIFT_MIN = 1.5        # ...and this many times the same frame under a flat 2D move
LAYER_MIN = 0.6


# Owner decision 2026-12-09 (docs/UPGRADE_v1.4.md): defects block, style advises. These checks measure taste
# (pace, narration share, line-beat spacing, hooks, cadence, the gold bands): a miss prints ADVISE with the
# numbers and never fails the verdict. Every other check is a defect (tech, flash frames, subtitles on faces,
# reused footage, mechanical rotation, two voices at once, score bleed, clip caps, safe zone, package).
STYLE_CODES = frozenset({"B1", "G1", "N1", "C1", "C2", "C3", "R1", "R2", "R3", "S1", "S2"})


@dataclass
class Check:
    code: str
    name: str
    ok: bool
    lines: list[str] = field(default_factory=list)

    @property
    def style(self) -> bool:
        return self.code in STYLE_CODES

    @property
    def status(self) -> str:
        return "PASS" if self.ok else ("ADVISE" if self.style else "FAIL")

    def render(self) -> str:
        head = f"{self.status} {self.code} {self.name}"
        return "\n".join([head] + [f"  {x}" for x in self.lines])


def verdict(checks: list[Check]) -> str:
    """PASS when every defect check passes; style checks never fail a video."""
    return "PASS" if all(c.ok for c in checks if not c.style) else "FAIL"


def style_score(checks: list[Check]) -> str:
    st = [c for c in checks if c.style]
    return f"{sum(c.ok for c in st)}/{len(st)}" if st else "n/a"


def check_json(c: Check) -> dict:
    return {"code": c.code, "ok": bool(c.ok), "style": c.style, "lines": c.lines}


# ---------------------------------------------------------------- C1

ESSAY_MODES = {"cinema-essay"}  # C1 weave, C2 Stage3D and required line beats are the film-essay house style


def c1_weave(edit: Edit, tl: Timeline) -> Check:
    # the end-screen hold is a frame for YouTube's elements, not part of the essay: it counts toward neither side
    total = tl.duration - sum(tl.shot_dur(i) for i, sh in enumerate(edit.shots) if sh.mg and sh.mg.type == "end_screen")
    vo = sum(r.dur for r in tl.voice if r.src)
    lines = [(q.tl_start, q.tl_start + q.dur, q.row) for q in tl.quotes if q.line]
    share = vo / total if total else 0
    ok = share <= VO_MAX + 1e-9
    out = [f"voice-over {share:.0%} of {total:.1f}s (max {VO_MAX:.0%}); line beats: {len(lines)} = {sum(b - a for a, b, _ in lines):.1f}s"]
    # every 30 s window must touch a line beat
    gaps = []
    starts = [0.0] + [b for _, b, _ in lines]
    ends = [a for a, _, _ in lines] + [total]
    for s, e in zip(starts, ends):
        if e - s > WINDOW + 1e-6:
            gaps.append((s, e))
    if not lines:
        ok = False
        out.append("no line beat at all: the movie never speaks")
    for s, e in gaps:
        ok = False
        out.append(f"no line beat for {e - s:.1f}s ({s:.1f}-{e:.1f}s) > {WINDOW:g}s")
    # longest narration run
    run, best = 0.0, 0.0
    for i, sh in enumerate(edit.shots):
        run = 0.0 if sh.vis.line else run + tl.shot_dur(i)
        best = max(best, run)
    out.append(f"longest narration run {best:.1f}s (rig target <= 25s)")
    return Check("C1", "dialogue weave", ok, out)


# ---------------------------------------------------------------- C2

@functools.lru_cache(maxsize=8)
def _fps(path: str) -> float:
    v = next(s for s in ffmpeg.probe(path)["streams"] if s["codec_type"] == "video")
    return ffmpeg._rate(v.get("avg_frame_rate") or v.get("r_frame_rate")) or 24.0


def _decode(path: Path, frame: int, w: int, h: int) -> np.ndarray:
    """Frame n, exact, in O(GOP): seek before the input (accurate_seek decodes from the previous keyframe)
    instead of select=eq(n,k), which decoded the whole file up to k on every call (minutes on a long cut)."""
    t = max(frame, 0) / _fps(str(path))
    p = subprocess.run([ffmpeg._bin("ffmpeg"), "-nostdin", "-v", "error", "-ss", f"{t:.6f}", "-i", str(path), "-vf",
                        f"scale={w}:{h}:flags=area,format=rgb24", "-frames:v", "1", "-f", "rawvideo", "-"], capture_output=True)
    if len(p.stdout) < w * h * 3:
        return np.zeros((h, w, 3), np.uint8)
    return np.frombuffer(p.stdout[: w * h * 3], np.uint8).reshape(h, w, 3)


def motion_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    """Dense flow a->b in 16 px blocks, robust (IRLS) global affine fit.

    parallax = 90th-percentile block residual / mean flow. A flat 2D zoom/pan/roll is
    affine, so only flow noise remains; real depth leaves a structured residual. Block
    means and the robust fit keep Farneback noise on dark film frames from posing as depth.
    """
    import cv2

    ga, gb = (cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (a, b))
    flow = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 4, 21, 3, 5, 1.1, 0)
    g = np.hypot(cv2.Sobel(ga, cv2.CV_32F, 1, 0), cv2.Sobel(ga, cv2.CV_32F, 0, 1))
    B = 16
    h, w = ga.shape
    pts, fs = [], []
    for y in range(B, h - B, B):
        for x in range(B, w - B, B):
            m = g[y : y + B, x : x + B] > 12  # flow is meaningless on flat black
            if m.mean() >= 0.25:
                pts.append((x + B / 2, y + B / 2, 1.0))
                fs.append(flow[y : y + B, x : x + B][m].mean(0))
    if len(pts) < 12:
        return {"flow": 0.0, "parallax": 0.0}
    P, F = np.array(pts), np.array(fs, np.float64)
    wt = np.ones(len(P))
    for _ in range(4):
        A, *_ = np.linalg.lstsq(P * wt[:, None], F * wt[:, None], rcond=None)
        r = np.hypot(*(F - P @ A).T)
        wt = 1.0 / np.maximum(1.0, r / (2 * np.median(r) + 1e-6))
    mag = float(np.mean(np.hypot(*F.T)))
    return {"flow": mag, "parallax": float(np.percentile(np.hypot(*(F - P @ A).T), 90)) / max(mag, 1e-6)}


def flat_control(a: np.ndarray) -> float:
    """The same frame moved by a pure 2D zoom + roll (what a 'PPT' camera does)."""
    import cv2

    h, w = a.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0.4, 1.025)
    return motion_metrics(a, cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))["parallax"]


def layering(rgb: np.ndarray) -> float:
    import cv2

    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    h, w = g.shape
    v = []
    for i in range(4):
        for j in range(4):
            t = lap[i * h // 4 : (i + 1) * h // 4, j * w // 4 : (j + 1) * w // 4]
            gt = g[i * h // 4 : (i + 1) * h // 4, j * w // 4 : (j + 1) * w // 4]
            if gt.mean() > 12:  # ignore black regions (no detail to judge)
                v.append(float(t.var()) + 1e-3)
    if len(v) < 4:
        return 0.0
    v = np.array(v)
    return float(np.log10(v.max() / np.median(v)))


def c2_3d(edit: Edit, tl: Timeline, video: Path, out_dir: Path) -> Check:
    from PIL import Image, ImageDraw

    fps = tl.fps
    info = ffmpeg.media_info(video)
    W, H = 480, 270
    picks: list[tuple[int, int, str, bool]] = []  # (frame, row, label, still source)
    controls: list[tuple[int, int, str]] = []
    for i, sh in enumerate(edit.shots):
        a, b = tl.shot_frames[i]
        n = b - a
        if sh.cam in catalog.CAM_3D:
            for frac in (0.3, 0.75) if n > 30 else (0.5,):
                picks.append((a + int(n * frac), sh.row, sh.cam, bool(sh.vis.still)))
        elif sh.cam not in ("static",) and not sh.cam.startswith("matte+static"):
            controls.append((a + n // 2, sh.row, sh.cam))
        if sh.cut.kind in catalog.TRANS_3D:
            picks.append((a, sh.row, sh.cut.kind, bool(sh.vis.still)))
    picks = sorted(picks)
    if len(picks) > 12:
        idx = np.linspace(0, len(picks) - 1, 12).round().astype(int)
        picks = [picks[k] for k in idx]
    rows = []
    for f, row, lab, still in picks:
        f2 = min(f + 3, info.get("frames", f + 3) - 1 if isinstance(info.get("frames"), int) else f + 3)
        A, B = _decode(video, f, W, H), _decode(video, f2, W, H)
        mm = motion_metrics(A, B)
        mm["flat"], mm["still"] = flat_control(A), still
        rows.append((f, row, lab, A, mm, layering(_decode(video, f, 960, 540))))
    ctrl = []
    for f, row, lab in controls[:6]:
        A, B = _decode(video, f, W, H), _decode(video, f + 3, W, H)
        ctrl.append((row, lab, motion_metrics(A, B), layering(_decode(video, f, 960, 540))))
    # sheet: 4 x 3 tiles with labels
    sheet = Image.new("RGB", (4 * W, 3 * (H + 26)), (12, 12, 12))
    d = ImageDraw.Draw(sheet)
    font = mono_font(14)
    for k, (f, row, lab, A, mm, lay) in enumerate(rows[:12]):
        x, y = (k % 4) * W, (k // 4) * (H + 26)
        sheet.paste(Image.fromarray(A), (x, y))
        tag = f"plx {mm['parallax']:.2f}/{mm['flat']:.2f}" if mm["still"] else "plx n/a (moving src)"
        d.text((x + 6, y + H + 4), f"r{row} {lab} f{f}  {tag}  dof {lay:.2f}", fill=(230, 230, 230), font=font)
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / "keyframes_3d.png"
    sheet.save(sheet_path)
    # parallax is judged on still-sourced keyframes only: on a moving film source the actors'
    # own motion is non-affine too and would pass for depth
    judged = [r for r in rows if r[4]["still"] and r[4]["flow"] > 0.4]
    plx = [r[4]["parallax"] for r in judged]
    lift = [r[4]["parallax"] / max(r[4]["flat"], 0.05) for r in judged]
    flat = [r[4]["flat"] for r in judged]
    lay = [r[5] for r in rows]
    c_plx = [c[2]["parallax"] for c in ctrl if c[2]["flow"] > 0.4]
    still_3d = any(r[4]["still"] for r in rows)
    # no still-sourced 3D shot at all (e.g. a Short whose only 3D move is a moving line beat): nothing to judge, not a fail
    ok_plx = (not still_3d) or (bool(plx) and float(np.median(plx)) >= PARALLAX_MIN and float(np.median(lift)) >= LIFT_MIN)
    weak = sorted({f"r{r[1]} {r[2]}" for r, l in zip(judged, lift) if l < LIFT_MIN})
    ok_lay = bool(lay) and float(np.median(lay)) >= LAYER_MIN
    out = [f"sheet: {sheet_path}",
           (f"3D keyframes {len(rows)}; parallax judged on {len(judged)} still-sourced: median {np.median(plx) if plx else 0:.2f} (>= {PARALLAX_MIN}), "
            f"same frames under a flat 2D zoom+roll {np.median(flat) if flat else float('nan'):.2f} -> lift x{np.median(lift) if lift else 0:.1f} (>= {LIFT_MIN})"
            if still_3d else
            f"3D keyframes {len(rows)}; parallax NOT MEASURED: every 3D shot is on moving film (only still-sourced 3D shots can be "
            "measured), so only the dof layering below and your eye on the sheet judge this cut"),
           f"dof layering median {np.median(lay) if lay else 0:.2f} (>= {LAYER_MIN})"
           + (f"; 2D shots in this cut: parallax {np.median(c_plx):.2f}" if c_plx else ""),
           *( [f"near-flat (lift < {LIFT_MIN}): " + ", ".join(weak)] if weak else []),
           "VISUAL REVIEW REQUIRED: open the sheet; FAIL as 'PPT fake camera' if the depth/bokeh/light is not visible"]
    return Check("C2", "3D camera (keyframes + parallax/DoF metrics)", ok_plx and ok_lay and len(rows) > 0, out)


# ---------------------------------------------------------------- C3 / C4

def _env_db(x: np.ndarray, sr: int = SR, hop: float = 0.01) -> np.ndarray:
    n = int(sr * hop)
    k = len(x) // n
    e = np.sqrt(np.mean(x[: k * n].reshape(k, n) ** 2, 1)) + 1e-9
    return 20 * np.log10(e)


def last_word_end(x: np.ndarray, sr: int = SR) -> float:
    """Seconds from the clip start to the end of the last word (dialogue stem envelope)."""
    db = _env_db(x, sr)
    if db.size == 0:
        return 0.0
    thr = max(-50.0, float(db.max()) - 26.0)
    on = np.nonzero(db > thr)[0]
    return float((on[-1] + 1) * 0.01) if on.size else 0.0


def line_end(q, path, cache: Path) -> float:
    """Seconds from a line clip's start to its last word, measured the way C3 judges it (dialogue stem envelope)."""
    from . import stems

    if q.stem == "vocals" and stems.available():
        x = stems.stems(path, q.src_in, q.dur, cache)["vocals"].mean(1)
    else:
        x = ffmpeg.decode_audio(path, sr=SR, mono=True, start=q.src_in, dur=q.dur)
    return last_word_end(x)


def c3_slam(edit: Edit, tl: Timeline, ingest: Ingest, cache: Path) -> Check:
    from . import stems
    from .assets import registry

    events, _ = plan_sfx(edit, tl)
    reg = {v["id"]: v for vs in registry()["sfx"].values() for v in vs}
    hits = sorted((e.start + reg.get(e.sample, {}).get("anchor_ms", 0) / 1000 / e.rate, e.name, e.row) for e in events if e.name in HITS)
    media = ingest.media_by_id()
    out, ok = [], True
    lines = [q for q in tl.quotes if q.line]
    if not lines:
        return Check("C3", "line -> slam sync", False, ["no line beats"])
    ends = [q.tl_start + line_end(q, media[q.media].path, cache) for q in lines]
    for q, end in zip(lines, ends):
        nxt = next(((t, n, r) for t, n, r in hits if t > end - 0.2), None)
        short = edit.mode == "shortform-viral" or edit.aspect == "9:16"
        if nxt is None and short and q.row == edit.shots[-1].row:
            out.append(f"r{q.row}: last word ends {end:.3f}s; the Short ends on the line (loop point), no hit needed")
            continue
        if short and (nxt is None or nxt[0] - end > SHORT_REACH or any(end < e2 < nxt[0] for e2 in ends)):
            continue  # in a Short every row is a line: only the line right before a hit is its payoff
        if nxt is None:
            ok = False
            out.append(f"r{q.row}: last word ends {end:.3f}s; no hit after it")
            continue
        gap = (nxt[0] - end) * 1000
        good = abs(gap) < SLAM_MS
        ok &= good
        out.append(f"r{q.row}: last word ends {end:.3f}s -> {nxt[1]} (r{nxt[2]}) at {nxt[0]:.3f}s: {gap:+.0f} ms {'ok' if good else f'> {SLAM_MS:g} ms'}")
    if not out:
        return Check("C3", "line -> slam sync", True, ["no hit follows a line (a Short with no payoff sound)"])
    return Check("C3", "line -> slam sync", ok, out)


def c4_stems(edit: Edit, tl: Timeline, ingest: Ingest, cache: Path, issues) -> Check:
    from . import stems

    media = ingest.media_by_id()
    out, ok = [], True
    lines = [q for q in tl.quotes if q.line]
    # Score bleed is judged on film lines only (below: `ok &= good or not film`). A line from any other source
    # (stream VOD, vlog, talk, b-roll) can never fail it, so both demucs passes would only print an info number:
    # skip them. The signal is the line's own media kind from the ingest, the same one the verdict uses.
    film_lines = [q for q in lines if media[q.media].kind == "film"]
    if film_lines and not stems.available():
        return Check("C4", "score bleed + clip caps", False, ["demucs/torch not installed: cannot measure"])
    if lines and not film_lines:
        out.append(f"skipped: stream footage (no score to bleed): {len(lines)} line beats, none from a film")
    for q in lines:
        if media[q.media].kind != "film":
            out.append(f"r{q.row}: skipped: stream footage (no score to bleed); stem={q.stem}")
            continue
        y = stems.dialogue_line(media[q.media].path, q.src_in, q.dur, cache) if q.stem == "vocals" else \
            ffmpeg.decode_audio(media[q.media].path, sr=SR, mono=True, start=q.src_in, dur=q.dur)
        rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) or 1e-9
        y = y * (10 ** (QUOTE_RMS_DB / 20) / rms)  # the level it is mixed at
        x44 = np.interp(np.arange(int(len(y) * 44100 / SR)) * SR / 44100, np.arange(len(y)), y).astype(np.float32)
        rest_db = stems.rest_db(x44, cache)  # shifts=0, deterministic: the same cut measures the same (cached)
        orig = stems.stems(media[q.media].path, q.src_in, q.dur, cache)
        o_rest = 20 * np.log10(float(np.sqrt(np.mean(orig["rest"].astype(np.float64) ** 2))) + 1e-12)
        o_voc = 20 * np.log10(float(np.sqrt(np.mean(orig["vocals"].astype(np.float64) ** 2))) + 1e-12)
        film = media[q.media].kind == "film"
        good = rest_db < BLEED_DB
        ok &= good or not film  # score bleed is a film-score problem; a stream's crowd/game audio is the moment itself
        verdict_txt = "ok" if good else (f">= {BLEED_DB:g}" if film else "info: not a film, game/crowd audio stays")
        out.append(f"r{q.row}: non-vocal in the mixed line {rest_db:.1f} dBFS ({verdict_txt}); "
                   f"source had score/fx {o_rest - o_voc:+.1f} dB vs dialogue; stem={q.stem}")
    caps = [i for i in issues if i.code == "E301"]
    for i in caps:
        ok = False
        out.append(i.render())
    film = {m.id for m in ingest.media if m.kind == "film"}
    longest = max((tl.shot_dur(i) for i in range(len(edit.shots)) if tl.shot_kind[i] == "video" and tl.shot_media[i] in film), default=0.0)
    out.append(f"longest moving film clip {longest:.2f}s (caps: clip 4.5s, line beat 6.5s)")
    out.append("note: a mix metric, not a clearance; Content ID can still match picture and dialogue")
    return Check("C4", "score bleed + clip caps", ok, out)


# ---------------------------------------------------------------- S (shortform-viral)

SHORT_MAX_S = 180.0      # YouTube Shorts hard limit (since 2024-10); TikTok/Reels allow more, Shorts is the binding one
SHORT_SWEET = (15.0, 60.0)
HOLD_MAX = 3.0           # longest non-line shot in a Short
LINE_HOLD_MAX = 6.5
HOOK_LUMA = 0.10         # frame 0 mean luma (0..1): below this it reads as black
HOOK_STD = 0.05          # ...and below this as flat


def s1_hook(edit: Edit, tl: Timeline, video: Path | None) -> Check:
    out, ok = [], True
    first = edit.shots[0]
    if first.vis.id in ("black", "paper"):
        ok = False
        out.append(f"r{first.row}: frame 0 is '{first.vis.id}': open on the most striking moving shot")
    if first.cut.kind not in ("hard", "smash", "j", "l"):
        ok = False
        out.append(f"r{first.row}: opens with a '{first.cut.kind}' transition: frame 0 must already be the picture")
    if first.mg is None:
        out.append(f"r{first.row}: no on-screen text in the first shot (warn): most viewers start with sound off")
    if video is not None:
        y = _decode(video, 0, 90, 160).astype(np.float32).mean(axis=2) / 255.0
        good = y.mean() >= HOOK_LUMA and y.std() >= HOOK_STD
        ok &= bool(good)
        out.append(f"frame 0 luma {y.mean():.2f} (min {HOOK_LUMA}), contrast {y.std():.2f} (min {HOOK_STD})")
    return Check("S1", "hook frame", ok, out)


def s2_cadence(edit: Edit, tl: Timeline) -> Check:
    out, ok = [], True
    durs = [tl.shot_dur(i) for i in range(len(edit.shots))]
    for i, (sh, d) in enumerate(zip(edit.shots, durs)):
        cap = LINE_HOLD_MAX if sh.vis.line else HOLD_MAX
        if d > cap + 1e-6:
            ok = False
            out.append(f"r{sh.row}: holds {d:.2f}s > {cap:g}s ({'line beat' if sh.vis.line else 'shot'}): split it or cut tighter")
    med = float(np.median(durs)) if durs else 0.0
    out.insert(0, f"{len(durs)} shots, median {med:.2f}s, longest {max(durs, default=0):.2f}s (target: a change every 1.5-3 s)")
    return Check("S2", "cadence", ok, out)


def s3_length(edit: Edit, tl: Timeline) -> Check:
    d = tl.duration
    ok = d <= SHORT_MAX_S
    out = [f"{d:.1f}s (Shorts max {SHORT_MAX_S:g}s; sweet spot {SHORT_SWEET[0]:g}-{SHORT_SWEET[1]:g}s)"]
    if ok and not (SHORT_SWEET[0] <= d <= SHORT_SWEET[1]):
        out.append("outside the sweet spot (warn): one idea, one payoff, cut the rest")
    if edit.aspect != "9:16":
        ok = False
        out.append(f"aspect {edit.aspect}: Shorts must be 9:16")
    last = edit.shots[-1]
    if last.vis.id == "black":
        ok = False
        out.append(f"r{last.row}: ends on black: end on the line or the payoff so the loop restarts cleanly")
    return Check("S3", "length + loop end", ok, out)


UI_ZONES = {"top": (0.0, 0.0, 1.0, 0.12), "bottom": (0.0, 0.75, 1.0, 1.0), "right rail": (0.82, 0.0, 1.0, 1.0)}
ZONE_TOL = 0.004  # a glyph's antialiasing may touch the line


def s4_safe_zone(edit: Edit, tl: Timeline, rig_theme: str = "essay") -> Check:
    """Every 2D graphic's text, laid out for real in Chrome, must stay out of the Shorts/Reels/TikTok UI."""
    from .mg import COMPONENTS, MgJob, MgRenderer

    W, H = tl.width, tl.height
    out, ok, n = [], True, 0
    with MgRenderer() as r:
        for i, sh in enumerate(edit.shots):
            if sh.mg is None or sh.mg.type not in COMPONENTS:
                continue
            frames = max(int(round(tl.shot_dur(i) * tl.fps)), 12)
            for x0, y0, x1, y1, txt in r.text_boxes(MgJob(sh.mg, frames, W, H, tl.fps, rig_theme)):
                n += 1
                if x0 < -ZONE_TOL or y0 < -ZONE_TOL or x1 > 1 + ZONE_TOL or y1 > 1 + ZONE_TOL:
                    ok = False
                    out.append(f"r{sh.row} {sh.mg.type} '{txt}': runs off the frame")
                    continue
                for name, (zx0, zy0, zx1, zy1) in UI_ZONES.items():
                    if min(x1, zx1) - max(x0, zx0) > ZONE_TOL and min(y1, zy1) - max(y0, zy0) > ZONE_TOL:
                        ok = False
                        out.append(f"r{sh.row} {sh.mg.type} '{txt}': inside the {name} UI zone")
    out.insert(0, f"{n} text boxes measured (UI zones: top 12%, bottom 25%, right 18%)")
    return Check("S4", "safe zone", ok, out)


def default_video(project, edit_file: Path) -> Path | None:
    return next((p for p in (project.output(edit_file, "final"), project.output(edit_file, "preview")) if p.exists()), None)


def critique(project, edit_file: Path, video: Path | None = None) -> tuple[list[Check], Path]:
    from .lint import lint_text

    text = edit_file.read_text()
    ingest = project.load_ingest()
    edit, tl, issues = lint_text(text, ingest)
    if tl is None or edit is None:
        raise SystemExit("critique: the edit has lint errors; run ct lint first")
    video = video or default_video(project, edit_file)
    out_dir = project.renders / "critique" / (edit_file.stem if edit_file.stem != "edit" else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    has_lines = any(q.line for q in tl.quotes)
    if edit.mode == "shortform-viral" or edit.aspect == "9:16":
        from .rigs import get_rig

        from .retention import r4_dead_air

        checks = [s1_hook(edit, tl, video), s2_cadence(edit, tl), s3_length(edit, tl), s4_safe_zone(edit, tl, get_rig(edit.rig).theme)]
        if video is not None:  # measured on the final mix: a music bed counts as sound, a gap in the cut does not
            checks.append(r4_dead_air(video))
        if any(sh.cam in catalog.CAM_3D for sh in edit.shots):
            checks.append(c2_3d(edit, tl, video, out_dir) if video else Check("C2", "3D camera", False, ["no render found: ct render first"]))
    elif edit.mode in ("explainer", "explainer-vlog") and not has_lines:
        checks = []
        if video is None:
            checks.append(Check("C2", "3D camera", False, ["no render found: ct render first"]))
        elif any(sh.cam in catalog.CAM_3D for sh in edit.shots):
            checks.append(c2_3d(edit, tl, video, out_dir))
    elif edit.mode not in ESSAY_MODES:
        # streamer, highlight, recap, manhwa, product cuts: no narration-vs-film weave and no Stage3D requirement;
        # C2 only judges the 3D shots the cut actually has
        checks = []
        if video is not None and any(sh.cam in catalog.CAM_3D for sh in edit.shots):
            checks.append(c2_3d(edit, tl, video, out_dir))
    else:
        checks = [c1_weave(edit, tl)]
        if video is None:
            checks.append(Check("C2", "3D camera", False, ["no render found: ct render first"]))
        else:
            checks.append(c2_3d(edit, tl, video, out_dir))
    # C3 judges line beats: a long essay must have them; a Short or explainer is judged only on the ones it has
    # (a trailer-style 9:16 Short is all picture + VO and has none).
    short = edit.mode == "shortform-viral" or edit.aspect == "9:16"
    needs_lines = not short and edit.mode in ESSAY_MODES
    if has_lines or needs_lines:
        checks.append(c3_slam(edit, tl, ingest, project.cache))
    if has_lines or needs_lines or tl.quotes:
        checks.append(c4_stems(edit, tl, ingest, project.cache, issues))
    if not (edit.mode == "shortform-viral" or edit.aspect == "9:16"):
        from .retention import retention

        checks += retention(edit, tl, video)
    report = out_dir / "critique.txt"
    report.write_text("\n".join(c.render() for c in checks) + "\n")
    (out_dir / "critique.json").write_text(json.dumps([check_json(c) for c in checks], indent=1))
    return checks, report
