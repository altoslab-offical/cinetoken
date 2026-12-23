"""Back-end: Timeline -> cached video segments -> concat, plus the audio master -> mux.

Segment contract (what makes `concat -c copy` and ct_patch safe):
* every segment has exactly `frames` frames, starts with an IDR frame, no B-frames
* identical codec, size, fps, pixel format and colour tags across one build
* cache key = hash(segment IR + media fingerprints + LUT + look + settings + VERSION)

Two segment kinds:
* body  : one shot's own window. pieces -> (bars crop) -> fill/fit -> camera ->
          [matte composite] -> LUT -> grain -> vignette -> motion graphics (ungraded)
* trans : the overlap window of a transition. Both shots' layers are rendered to RGB
          through the *same* layer graph as their bodies (so the image is continuous
          into and out of the transition), blended in numpy (fx.py), then encoded with
          the same grain/vignette tail.
"""

from __future__ import annotations

import functools

import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from . import camera, ffmpeg, fx
from .lut import write_cube
from .model import Ingest
from .project import assets_dir
from .rigs import Rig, get_rig
from .timeline import Layer, Piece, Timeline, VSeg

VERSION = "seg-v8"  # v1.6: 2x yuv444p sub-pixel smooth camera crop + 60fps defaults
MATTE_FRAC = 0.86


@dataclass(frozen=True)
class Settings:
    mode: str  # preview | final
    width: int
    height: int
    fps: int
    encoder: str  # vt | x264
    lut_interp: str

    def final_kbps(self) -> int:
        """Upload master bitrate: 16 Mbps for 1080p30 (2x YouTube's recommended 8 Mbps, so its re-encode has headroom),
        scaled by pixels and sqrt(fps). VideoToolbox's quality mode (-q:v) had no ceiling: 130-540 Mbps on grain."""
        px = self.width * self.height / (1920 * 1080)
        return int(16000 * px * (self.fps / 30) ** 0.5)

    def encode_args(self) -> list[str]:
        g = str(self.fps * 2)
        k = self.final_kbps()
        cap = ["-maxrate", f"{int(k * 1.5)}k", "-bufsize", f"{k * 2}k"]
        if self.encoder == "vt":
            rate = ["-b:v", "1800k"] if self.mode == "preview" else ["-b:v", f"{k}k", *cap]
            codec = ["-c:v", "h264_videotoolbox", "-profile:v", "high", *rate]
        else:
            codec = ["-c:v", "libx264", "-preset", "veryfast" if self.mode == "preview" else "medium", "-crf", "28" if self.mode == "preview" else "16",
                     *([] if self.mode == "preview" else cap), "-profile:v", "high"]
        return [*codec, "-g", g, "-bf", "0", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-video_track_timescale", str(self.fps * 512)]


def settings_for(tl: Timeline, mode: str, encoder: str | None = None) -> Settings:
    enc = encoder or ("vt" if ffmpeg.has_working_videotoolbox() else "x264")
    if mode == "preview":
        short = 360
        if tl.width >= tl.height:
            w, h = round(tl.width * short / tl.height / 2) * 2, short
        else:
            w, h = short, round(tl.height * short / tl.width / 2) * 2
        return Settings("preview", w, h, tl.fps, enc, "nearest")
    return Settings("final", tl.width, tl.height, tl.fps, enc, "tetrahedral")


def lut_path(rig: Rig) -> Path | None:
    if rig.name == "identity":
        return None
    gh = hashlib.sha1(repr(rig.grade).encode()).hexdigest()[:8]
    p = assets_dir() / "luts" / f"{rig.name}_{gh}.cube"
    if not p.exists():
        write_cube(p, rig.grade, rig.name)
    return p


def _matrix(p: Piece, h: int) -> str:
    cs = p.color_space
    if cs in ("bt709",):
        return "bt709"
    if cs in ("smpte170m", "bt470bg", "bt601"):
        return "bt601"
    return "bt709" if h >= 720 or not cs else "bt601"


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


def piece_frames(pieces: list[Piece], frames: int, fps: int) -> list[int]:
    """Frame count per piece, quantized from cumulative time so they sum to `frames`."""
    out, acc, prev = [], 0.0, 0
    for p in pieces[:-1]:
        acc += p.span
        f = min(round(acc * fps), frames)
        out.append(f - prev)
        prev = f
    out.append(frames - prev)
    return out


def _box_layout(layer: Layer, s: Settings) -> tuple[int, int, int, int, str, bool]:
    """(content w, h, x, y, box_kind, split) where box_kind is '', 'matte', or 'cinema_box'."""
    _, mods = camera.split_chain(layer.cam)
    split = bool(layer.pieces2)
    if split:
        return s.width, s.height, 0, 0, "", True
    if "cinema_box" in mods and s.height > s.width:
        a = min(max(layer.pieces[0].aspect or (16 / 9), 1.55), 1.85)
        cw = _even(s.width * 0.84)
        ch = _even(cw / a)
        x = _even((s.width - cw) / 2)
        y = _even(s.height * 0.18)
        return cw, ch, x, y, "cinema_box", False
    if "matte" in mods:
        a = layer.pieces[0].aspect or s.width / s.height
        fw = _even(min(s.width * MATTE_FRAC, s.height * MATTE_FRAC * a))
        fh = _even(fw / a)
        return fw, fh, (s.width - fw) // 2, (s.height - fh) // 2, "matte", False
    return s.width, s.height, 0, 0, "", False


def canvas(layer: Layer, s: Settings) -> tuple[int, int, bool, bool]:
    """(content w, h, boxed?, split?) for a layer at these settings."""
    cw, ch, _, _, box_kind, split = _box_layout(layer, s)
    return cw, ch, bool(box_kind), split


def _matte_assets(s: Settings, fw: int, fh: int, y: int | None = None, radius_frac: float = 0.014) -> tuple[Path, Path]:
    from PIL import Image, ImageDraw, ImageFilter

    d = assets_dir() / "matte"
    d.mkdir(parents=True, exist_ok=True)
    r = max(2, round(s.height * radius_frac))
    x = (s.width - fw) // 2
    oy = ((s.height - fh) // 2) if y is None else y
    mask = d / f"mask_{fw}x{fh}_r{r}.png"
    shadow = d / f"shadow_{s.width}x{s.height}_{fw}x{fh}_y{oy}_r{r}.png"
    if not mask.exists():
        im = Image.new("L", (fw, fh), 0)
        ImageDraw.Draw(im).rounded_rectangle([0, 0, fw - 1, fh - 1], radius=r, fill=255)
        im.save(mask)
    if not shadow.exists():
        im = Image.new("RGBA", (s.width, s.height), (0, 0, 0, 0))
        sy = oy + round(s.height * 0.010)
        ImageDraw.Draw(im).rounded_rectangle([x, sy, x + fw, sy + fh], radius=r, fill=(0, 0, 0, 185))
        im.filter(ImageFilter.GaussianBlur(s.height * 0.020)).save(shadow)
    return mask, shadow


class _Graph:
    def __init__(self) -> None:
        self.args: list[str] = []
        self.chains: list[str] = []
        self.n = 0

    def input(self, a: list[str]) -> int:
        self.args += a
        self.n += 1
        return self.n - 1


def _stream(g: _Graph, pieces: list[Piece], frames: int, cw: int, ch: int, s: Settings, lab: str) -> str:
    fps = s.fps
    labels = []
    for k, (p, n) in enumerate(zip(pieces, piece_frames(pieces, frames, fps))):
        pre = ""
        if p.kind == "video" and p.ramp:
            from .timefx import setpts_expr

            i = g.input(["-ss", f"{p.src_in:.6f}", "-t", f"{p.src_dur + 0.5:.6f}", "-i", p.path])
            pre = f"setpts=PTS-STARTPTS,setpts='({setpts_expr(p.ramp, p.ramp_d, p.ramp_t0)})/TB',"
        elif p.kind == "video":
            i = g.input(["-ss", f"{p.src_in:.6f}", "-t", f"{p.dur + 0.5:.6f}", "-i", p.path])
        elif p.kind == "image":
            i = g.input(["-loop", "1", "-framerate", str(fps), "-t", f"{p.span + 0.5:.6f}", "-i", p.path])
        elif p.kind == "still":
            i = g.input(["-ss", f"{p.src_in:.6f}", "-t", "0.6", "-i", p.path])
            pre = f"trim=end_frame=1,loop=loop=-1:size=1,setpts=N/({fps}*TB),"
        elif p.kind == "color":
            i = g.input(["-f", "lavfi", "-i", f"color=c={p.color}:s={cw}x{ch}:r={fps}:d={p.span + 0.5:.4f}"])
            pre = "noise=alls=5," if p.color == "0x17140f" else ""
        else:
            raise ValueError(f"unprepared piece kind {p.kind}")
        bars = f"crop={p.crop}," if p.crop and p.kind != "color" else ""
        hold = f"tpad=start_mode=clone:start_duration={p.hold:.6f}," if p.hold > 0 else ""
        g.chains.append(
            f"[{i}:v]{pre}{bars}scale={cw}:{ch}:force_original_aspect_ratio=increase:flags=lanczos+accurate_rnd+full_chroma_int"
            f":in_color_matrix={_matrix(p, ch)}:out_color_matrix=bt709:out_range=tv,"
            f"crop={cw}:{ch},setsar=1,fps={fps},format=yuv420p,{hold}"
            f"tpad=stop_mode=clone:stop_duration={max(2.0, p.span):.3f},trim=end_frame={n},setpts=PTS-STARTPTS[{lab}{k}]"
        )
        labels.append(f"[{lab}{k}]")
    if len(labels) > 1:
        g.chains.append("".join(labels) + f"concat=n={len(labels)}:v=1:a=0[{lab}]")
    else:
        g.chains[-1] = g.chains[-1].rsplit("[", 1)[0] + f"[{lab}]"
    return f"[{lab}]"


FACECAM_TOP = 0.38  # share of the 9:16 frame for the streamer's face
FACECAM_W = 0.30    # face window width as a share of the 16:9 source


def _facecam_crop(layer: Layer, sw: int, sh: int, W: int, top: int) -> tuple[int, int, int, int]:
    """The (w, h, x, y) window of the sw x sh source shown in the W x top band. With a webcam inset (focus.aim_faces)
    the window is the largest one of the band's aspect inside the inset, centred on the face; else a FACECAM_W
    window around the face (or the lower-right corner when there is none)."""
    fx, fy = layer.face or (0.84, 0.78)  # no face found: lower-right, the usual facecam corner
    if layer.facebox:
        bx, by, bw, bh = (v * d for v, d in zip(layer.facebox, (sw, sh, sw, sh)))
        fw = _even(min(bw, bh * W / top))
        fh = _even(min(bh, fw * top / W))
        x = min(max(fx * sw - fw / 2, bx), bx + bw - fw)
        y = min(max(fy * sh - fh * 0.42, by), by + bh - fh)  # eyes a little above the band centre
    else:
        fw = _even(sw * FACECAM_W)
        fh = _even(fw * top / W)
        x, y = fx * sw - fw / 2, fy * sh - fh / 2
    x = int(min(max(x, 0), sw - fw)) // 2 * 2
    y = int(min(max(y, 0), sh - fh)) // 2 * 2
    return fw, fh, x, y


def _facecam_graph(g: _Graph, layer: Layer, frames: int, s: Settings, rig: Rig, lab: str) -> str:
    """Streamer Shorts stack: face window on top, gameplay centre below, a thin bar between."""
    W, H = s.width, s.height
    sw, sh = _even(W * 16 / 9), W  # work on a 16:9 copy of the source
    raw = _stream(g, layer.pieces, frames, sw, sh, s, f"{lab}s")
    top = _even(H * FACECAM_TOP)
    bot = H - top
    fw, fh, x, y = _facecam_crop(layer, sw, sh, W, top)
    gw = _even(min(sw, sh * W / bot))
    on_face = "face_move" in layer.cam.split("+")  # story Shorts: the move follows the streamer, the game holds
    cam = camera.filter_chain(layer.cam, layer.shot_dur, W, top if on_face else bot, layer.t0) or "null"
    fcam, gcam = (cam, "null") if on_face else ("null", cam)
    g.chains.append(
        f"{raw}split=2[{lab}fa][{lab}ga];"
        f"[{lab}fa]crop={fw}:{fh}:{x}:{y},scale={W}:{top}:flags=lanczos,{fcam}[{lab}ft];"
        f"[{lab}ga]crop={gw}:{sh}:{(sw - gw) // 2 // 2 * 2}:0,scale={W}:{bot}:flags=lanczos,{gcam}[{lab}gb];"
        f"[{lab}ft][{lab}gb]vstack=2,drawbox=x=0:y={top - 3}:w={W}:h=6:color=black:t=fill[{lab}c]"
    )
    return _finish(g, layer, s, rig, lab)


GAMEBOX_X = (0.25, 0.82)  # game area of a 16:9 stream: right of the webcam inset (left edge), left of the chat (right edge)


def _gamebox_graph(g: _Graph, layer: Layer, frames: int, s: Settings, rig: Rig, lab: str) -> str:
    """Game-only 9:16 (no streamer): the game area between the webcam inset and the chat overlay, full height, fit to
    the frame width (a ~1.07x downscale, so it stays sharp; a 9:16 centre crop would upscale 1.8x) over a blurred,
    darker copy of itself, centred. The camera move runs inside the box. Five Star Files, owner 2026-12-12: the GTA
    channel shows the game, Ray's channel shows Ray."""
    W, H = s.width, s.height
    sw, sh = _even(W * 16 / 9), W
    raw = _stream(g, layer.pieces, frames, sw, sh, s, f"{lab}s")
    gx, gw = _even(sw * GAMEBOX_X[0]), _even(sw * (GAMEBOX_X[1] - GAMEBOX_X[0]))
    bh = _even(W * sh / gw)
    y = _even((H - bh) / 2)
    cam = camera.filter_chain(layer.cam, layer.shot_dur, W, bh, layer.t0) or "null"
    g.chains.append(
        f"{raw}crop={gw}:{sh}:{gx}:0,split=2[{lab}fg0][{lab}bg0];"
        f"[{lab}bg0]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},gblur=sigma={H * 0.03:.1f},"
        f"eq=brightness=-0.16:saturation=0.8[{lab}bg1];"
        f"[{lab}fg0]scale={W}:{bh}:flags=lanczos,{cam}[{lab}fg1];"
        f"[{lab}bg1][{lab}fg1]overlay=0:{y}:format=auto,format=yuv420p[{lab}c]"
    )
    return _finish(g, layer, s, rig, lab)


SCROLL_TRAVEL = 1.3  # the scrolled image is at least this many frame heights tall
SCROLL_COL = 0.44  # 16:9: the webtoon column is this share of the width; 9:16 uses the full width


def _scroll_graph(g: _Graph, layer: Layer, frames: int, s: Settings, rig: Rig, lab: str, up: bool) -> str:
    """Webtoon scroll: the tall image, fit to a column, glides top -> bottom (eased) over a blurred, darker copy."""
    W, H, fps = s.width, s.height, s.fps
    p = layer.pieces[0]
    if p.kind == "image":
        i = g.input(["-loop", "1", "-framerate", str(fps), "-t", f"{frames / fps + 0.5:.6f}", "-i", p.path])
        pre = ""
    else:
        i = g.input(["-ss", f"{p.src_in:.6f}", "-t", "0.6", "-i", p.path])
        pre = f"trim=end_frame=1,loop=loop=-1:size=1,setpts=N/({fps}*TB),"
    colw = W if H > W else _even(W * SCROLL_COL)
    T = f"(t+{layer.t0:.6f})"
    prog = camera._inout(camera._p(T, max(layer.shot_dur, 1e-3)))
    if up:
        prog = f"(1-{prog})"
    bars = f"crop={p.crop}," if p.crop else ""
    yexpr = camera._esc(f"max(ih-oh,0)*{prog}")
    g.chains.append(
        # fit the column width, but never shorter than SCROLL_TRAVEL x the frame (so there is always a glide)
        f"[{i}:v]{pre}{bars}fps={fps},scale=w='max({colw},iw*{H * SCROLL_TRAVEL:.0f}/ih)':h=-2:flags=lanczos,"
        f"crop={colw}:ih,setsar=1,format=yuv420p,split=2[{lab}p0][{lab}b0];"
        f"[{lab}b0]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},gblur=sigma={H * 0.03:.1f},"
        f"eq=brightness=-0.14:saturation=0.75[{lab}b1];"
        f"[{lab}p0]crop=w={colw}:h='min(ih,{H})':x=0:y='{yexpr}'[{lab}p1];"
        f"[{lab}b1][{lab}p1]overlay=x={(W - colw) // 2}:y='({H}-h)/2':format=auto,trim=end_frame={frames},setpts=PTS-STARTPTS[{lab}c]"
    )
    return _finish(g, layer, s, rig, lab)


def layer_graph(g: _Graph, layer: Layer, frames: int, s: Settings, rig: Rig, lab: str) -> str:
    """Add one layer to the graph; returns the label of its graded RGB24 output."""
    W, H = s.width, s.height
    cw, ch, x, y, box_kind, split = _box_layout(layer, s)
    move0, mods0 = camera.split_chain(layer.cam)
    if move0 in ("scroll_down", "scroll_up") and len(layer.pieces) == 1 and layer.pieces[0].kind in ("image", "still") and not split:
        return _scroll_graph(g, layer, frames, s, rig, lab, up=move0 == "scroll_up")
    if "facecam" in mods0 and H > W and not split:
        return _facecam_graph(g, layer, frames, s, rig, lab)
    if "gamebox" in mods0 and H > W and not split:
        return _gamebox_graph(g, layer, frames, s, rig, lab)
    if split:
        hw = _even(W / 2)
        left = _stream(g, layer.pieces, frames, hw, H, s, f"{lab}l")
        right = _stream(g, layer.pieces2, frames, W - hw, H, s, f"{lab}r")
        g.chains.append(f"{left}{right}hstack=2,drawbox=x={hw - 1}:y=0:w=2:h={H}:color=black:t=fill[{lab}raw]")
        raw = f"[{lab}raw]"
    else:
        raw = _stream(g, layer.pieces, frames, cw, ch, s, f"{lab}s")
    cam = camera.filter_chain(layer.cam, layer.shot_dur, cw, ch, layer.t0, track_x=layer.track_x) or "null"
    if box_kind:
        is_cbox = box_kind == "cinema_box"
        mask, shadow = _matte_assets(s, cw, ch, y=y, radius_frac=0.003 if is_cbox else 0.014)
        mi = g.input(["-loop", "1", "-framerate", str(s.fps), "-t", f"{frames / s.fps + 1:.3f}", "-i", str(mask)])
        si = g.input(["-loop", "1", "-framerate", str(s.fps), "-t", f"{frames / s.fps + 1:.3f}", "-i", str(shadow)])
        bg_fil = "colorchannelmixer=rr=0.26:gg=0.26:bb=0.26,eq=saturation=0.45:brightness=0.02" if is_cbox else "eq=brightness=-0.09:saturation=0.75"
        bg_sig = H * (0.034 if is_cbox else 0.028)
        border = f",drawbox=x={max(0, x - 1)}:y={max(0, y - 1)}:w={cw + 2}:h={ch + 2}:color=0xEFECE4@0.22:t=1" if is_cbox else ""
        g.chains.append(
            f"{raw}{cam},split=2[{lab}fg0][{lab}bg0];"
            f"[{lab}bg0]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},gblur=sigma={bg_sig:.1f},{bg_fil}[{lab}bg1];"
            f"[{mi}:v]format=gray,fps={s.fps}[{lab}mk];[{lab}fg0][{lab}mk]alphamerge[{lab}fg];"
            f"[{si}:v]fps={s.fps}[{lab}sh];[{lab}bg1][{lab}sh]overlay=0:0:format=auto:shortest=1[{lab}bg2];"
            f"[{lab}bg2][{lab}fg]overlay={x}:{y}:format=auto:shortest=1{border},format=yuv420p[{lab}c]"
        )
    else:
        g.chains.append(f"{raw}{cam}[{lab}c]")
    return _finish(g, layer, s, rig, lab)


def _finish(g: _Graph, layer: Layer, s: Settings, rig: Rig, lab: str) -> str:
    """Grade [lab c] -> [lab g]: the rig's LUT, then look modifiers."""
    W = s.width
    lp = lut_path(rig)
    look = camera.look_chain(layer.cam, W)
    look = f",{look},format=rgb24" if look else ""
    if lp:
        lut_file = str(lp).replace("\\", "/").replace(":", r"\:").replace("'", r"\'")
        g.chains.append(f"[{lab}c]scale=in_color_matrix=bt709:in_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,format=rgb24,lut3d=file='{lut_file}':interp={s.lut_interp}{look}[{lab}g]")
    else:
        g.chains.append(f"[{lab}c]scale=in_color_matrix=bt709:in_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,format=rgb24{look}[{lab}g]")
    return f"[{lab}g]"


def _tail(rig: Rig) -> str:
    """Look applied after the grade, identical for body and transition segments."""
    t = ["scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_int,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"]
    if rig.grain > 0:
        t.append(f"noise=c0s={max(1, round(rig.grain * 100))}:c0f=t")
    if rig.vignette > 0:
        t.append(f"vignette=angle={0.2 + 0.75 * rig.vignette:.3f}")
    return ",".join(t)


def body_command(v: VSeg, s: Settings, rig: Rig, out: Path, mg_dir: Path | None) -> list[str]:
    g = _Graph()
    graded = layer_graph(g, v.layer, v.frames, s, rig, "b")
    tail = _tail(rig)
    if mg_dir is not None:
        start = 1 + (v.mg_run[0] if v.mg_run else 0)  # a held card picks up where the previous row left it
        mi = g.input(["-framerate", str(s.fps), "-start_number", str(start), "-i", str(mg_dir / "f_%05d.png")])
        g.chains.append(f"{graded}{tail}[pre];[{mi}:v]format=rgba[mg];[pre][mg]overlay=0:0:format=auto:eof_action=pass,format=yuv420p[out]")
    else:
        g.chains.append(f"{graded}{tail},format=yuv420p[out]")
    return [*g.args, "-filter_complex", ";".join(g.chains), "-map", "[out]", "-frames:v", str(v.frames), "-r", str(s.fps), *s.encode_args(), "-an", str(out)]


def _rgb_frames(layer: Layer, frames: int, s: Settings, rig: Rig) -> np.ndarray:
    g = _Graph()
    graded = layer_graph(g, layer, frames, s, rig, "x")
    g.chains.append(f"{graded}null[out]")
    p = ffmpeg.run([*g.args, "-filter_complex", ";".join(g.chains), "-map", "[out]", "-frames:v", str(frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    fs = s.width * s.height * 3
    got = len(p.stdout) // fs
    arr = np.frombuffer(p.stdout[: got * fs], np.uint8).reshape(got, s.height, s.width, 3)
    if got < frames:  # source ran out: hold the last frame
        arr = np.concatenate([arr, np.repeat(arr[-1:], frames - got, axis=0)]) if got else np.zeros((frames, s.height, s.width, 3), np.uint8)
    return arr


def render_trans(v: VSeg, s: Settings, rig: Rig, out: Path) -> None:
    assert v.layer_a is not None and v.trans
    A = _rgb_frames(v.layer_a, v.frames, s, rig)
    B = _rgb_frames(v.layer, v.frames, s, rig)
    frames = fx.run(v.trans, A, B, seed=v.row * 7919 + v.frame_start)
    ffmpeg.run(["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{s.width}x{s.height}", "-r", str(s.fps), "-i", "-",
                "-vf", _tail(rig), "-frames:v", str(v.frames), "-r", str(s.fps), *s.encode_args(), "-an", str(out)], input=frames.tobytes())


# ---------------------------------------------------------------- keys + prep

def card_runs(vsegs: list[VSeg]) -> list[VSeg]:
    """Hold one text card across consecutive rows instead of replaying its entrance on every cut (the timeline
    model of Kanvis Studio: a card has its own start and length, 2026-12-12). Rows touching end to end whose card
    says the same thing (style flags like 'hold' aside) become one run: the first row's card renders once for the
    whole run and each row shows its slice of it."""
    from .lint import TEXT_MG, _card_text

    def sig(v):
        return (v.mg.type, _card_text(v.mg.args)) if v.kind == "body" and v.mg is not None and v.mg.type in TEXT_MG else None

    out, k = list(vsegs), 0
    while k < len(out):
        j = k
        while (j + 1 < len(out) and sig(out[k]) is not None and sig(out[j + 1]) == sig(out[k])
               and out[j].frame_start + out[j].frames == out[j + 1].frame_start):
            j += 1
        if j > k:
            total, off, first = sum(v.frames for v in out[k:j + 1]), 0, out[k].mg
            for i in range(k, j + 1):
                out[i] = replace(out[i], mg=first, mg_run=(off, total))
                off += out[i].frames
        k = j + 1
    return out

def seg_key(v: VSeg, s: Settings, rig: Rig, fingerprints: dict[str, str]) -> str:
    lp = lut_path(rig)

    def lay(layer: Layer | None):
        if layer is None:
            return None
        d = asdict(layer)
        if d["facebox"] is None:
            del d["facebox"]  # keys of shots without a webcam box stay as they were before the field existed
        if d.get("track_x") is None:
            d.pop("track_x", None)  # keep existing cache keys unchanged for untracked shots
        if "t" in camera.exprs(layer.cam, layer.shot_dur, layer.t0)[0]:
            d["zoom"] = 2  # animated zooms cached before the aim fix are off target: re-render only those
        for p in d["pieces"] + d["pieces2"]:
            p["fp"] = fingerprints.get(p["media"], "")
        return d

    from .mg import COMPONENTS, VERSION as MGV

    blob = {
        "v": VERSION, "mgv": MGV, "mgjs": hashlib.sha1(COMPONENTS[v.mg.type]["js"].encode()).hexdigest()[:12] if v.mg and v.mg.type in COMPONENTS else None, "kind": v.kind, "frames": v.frames, "trans": v.trans,
        "layer": lay(v.layer), "layer_a": lay(v.layer_a), "mg": v.mg.model_dump() if v.mg else None,
        "settings": asdict(s), "rig": rig.name, "lut": hashlib.sha1(lp.read_bytes()).hexdigest() if lp else None,
        "tail": _tail(rig), "theme": rig.theme, "x3d": v.x3d, "s3d": _s3d_code(v) if _uses_3d(v) else None,
    }
    if v.mg_run:  # only held cards get the field: every other segment keeps the key it had before
        blob["mgrun"] = list(v.mg_run)
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:24]


def _uses_3d(v: VSeg) -> bool:
    from .catalog import CAM_3D, TRANS_3D

    return v.layer.cam in CAM_3D or (v.layer_a is not None and v.layer_a.cam in CAM_3D) or (v.trans in TRANS_3D)


def _s3d_code(v: VSeg) -> str:
    from .catalog import CAM_3D, TRANS_3D
    from .stage3d.prep import VERSION, _code_hash

    cams = sorted({c for c in (v.layer.cam, v.layer_a.cam if v.layer_a else None) if c in CAM_3D})
    if v.trans in TRANS_3D:
        cams = [v.trans]
    return VERSION + "".join(_code_hash(c) for c in cams)


@functools.lru_cache(maxsize=64)
def _media_dur(path: str) -> float:
    try:
        return float(ffmpeg.media_info(path).get("dur") or 0.0)
    except Exception:
        return 0.0


def plan_3d_extras(tl: Timeline) -> dict[int, object]:
    """Per body/transition segment: the evidence board so far and stills for the film strips.

    The board grows through the video: every pull_to_board pins its still, and later
    boards show the earlier evidence (most recent first), with the *next* shot's frame
    as the target of the new red thread."""
    from .catalog import CAM_3D, TRANS_3D
    from .stage3d.prep import Extras, Still

    def film_still(v: VSeg) -> Still | None:
        p = next((q for q in v.layer.pieces if q.kind in ("video", "still", "parallax") and q.path), None)
        if p is None:
            return None
        return Still(p.path, p.src_in + (p.dur / 2 if p.kind == "video" else 0.0), p.crop)

    out: dict[int, object] = {}
    history: list = []
    order = list(enumerate(tl.vsegs))
    for j, (idx, v) in enumerate(order):
        if not (v.layer.cam in CAM_3D or v.trans in TRANS_3D or (v.layer_a is not None and v.layer_a.cam in CAM_3D)):
            continue
        me = film_still(v)
        strips = []
        if me is not None:
            # decoration frames from around this moment, kept inside the file (a shot near the end of a
            # film used to ask for a frame past its last one)
            last = max(0.0, _media_dur(me.path) - 1.0) or me.t
            strips = [Still(me.path, min(max(0.0, me.t - 27.0), last), me.crop), Still(me.path, min(me.t + 19.0, last), me.crop)]
        ex = Extras(strips=strips + history[-1:])
        if v.kind == "body" and v.layer.cam == "pull_to_board" and me is not None:
            nxt = next((film_still(w) for _, w in order[j + 1 :] if w.kind == "body" and film_still(w) is not None), None)
            ex.board = ([nxt] if nxt else []) + list(reversed(history))[:6]
            if not ex.board:
                ex.board = strips
            history.append(Still(me.path, v.layer.pieces[0].src_in, me.crop))
        out[idx] = ex
    return out


def _prep_3d(jobs: list, tl: Timeline, s: Settings, cache: Path, log) -> list:
    """Render the 3D windows of the jobs (main thread, one Chrome page, cached)."""
    from .catalog import CAM_3D, TRANS_3D
    from .stage3d import Stage3D
    from .stage3d.prep import Extras, as_layer, build_spec, render_clip

    if not any(_uses_3d(v) for v, _ in jobs):
        return jobs
    extras = plan_3d_extras(tl)
    idx_of = {id(v): i for i, v in enumerate(tl.vsegs)}
    body_x3d = {v.index: v.x3d for v in tl.vsegs if v.kind == "body"}
    q = "preview" if s.mode == "preview" else "final"
    out = []
    with Stage3D() as st:
        for v, p in jobs:
            ex = extras.get(idx_of.get(id(v), -1), Extras())
            if v.kind == "trans" and v.trans in TRANS_3D:
                spec = build_spec(st, v.trans, v.layer, v.frames, s.width, s.height, s.fps, q, v.x3d, ex, cache, v.row,
                                  layer_b=v.layer_a, shot_dur=v.frames / s.fps, t0=0.0)
                # the neighbours' own 3D cameras at the window edges, so the fly starts and lands seamlessly
                spec |= {"out_cam": v.layer_a.cam if v.layer_a else None, "out_t": v.layer_a.t0 if v.layer_a else 0.0,
                         "out_dur": v.layer_a.shot_dur if v.layer_a else 1.0,
                         "in_cam": v.layer.cam, "in_t": v.layer.t0 + v.frames / s.fps, "in_dur": v.layer.shot_dur}
                clip = render_clip(st, spec, v.frames, cache, log)
                v = replace(v, kind="body", layer=as_layer(clip, v.frames, s.fps, v.layer), layer_a=None, trans=None)
            else:
                if v.layer.cam in CAM_3D:
                    spec = build_spec(st, v.layer.cam, v.layer, v.frames, s.width, s.height, s.fps, q, body_x3d.get(v.index, v.x3d), ex, cache, v.row)
                    v = replace(v, layer=as_layer(render_clip(st, spec, v.frames, cache, log), v.frames, s.fps, v.layer))
                if v.layer_a is not None and v.layer_a.cam in CAM_3D:
                    spec = build_spec(st, v.layer_a.cam, v.layer_a, v.frames, s.width, s.height, s.fps, q, body_x3d.get(v.index - 1, {}), ex, cache, v.row - 1)
                    v = replace(v, layer_a=as_layer(render_clip(st, spec, v.frames, cache, log), v.frames, s.fps, v.layer_a))
            out.append((v, p))
    return out


def _prep_layer(layer: Layer, frames: int, s: Settings, cache: Path) -> Layer:
    """Replace parallax pieces by rendered clips (main thread, cached)."""
    from . import parallax

    if not any(p.kind == "parallax" for p in layer.pieces):
        return layer
    cw, ch, _, _ = canvas(layer, s)
    new = []
    for p, n in zip(layer.pieces, piece_frames(layer.pieces, frames, s.fps)):
        if p.kind != "parallax":
            new.append(p)
            continue
        clip = parallax.clip(p.path, p.src_in, p.crop, cw, ch, n, s.fps, p.anim_t0, p.anim_d, cache)
        new.append(replace(p, kind="video", path=str(clip), src_in=0.0, dur=n / s.fps, hold=0.0, crop="", color_space="bt709"))
    return replace(layer, pieces=new)


def _palette(layer: Layer, s: Settings) -> list[str]:
    from .parallax import grab_rgb

    p = next((q for q in layer.pieces if q.kind in ("video", "still", "image")), None)
    if p is None:
        return ["#111111", "#444444", "#777777", "#AAAAAA", "#DDDDDD"]
    t = p.src_in + p.dur / 2 if p.kind == "video" else (p.src_in if p.kind == "still" else -1)
    rgb = grab_rgb(p.path, t, p.crop)[::8, ::8].reshape(-1, 3).astype(np.float32)
    rng = np.random.default_rng(0)
    c = rgb[rng.choice(len(rgb), 5, replace=False)]
    for _ in range(12):  # small k-means
        lab = np.argmin(((rgb[:, None] - c[None]) ** 2).sum(-1), axis=1)
        c = np.stack([rgb[lab == k].mean(0) if np.any(lab == k) else c[k] for k in range(5)])
    c = c[np.argsort(c @ [0.2126, 0.7152, 0.0722])]
    return ["#%02x%02x%02x" % tuple(int(x) for x in col) for col in c]


@dataclass
class VideoStats:
    hits: int = 0
    misses: int = 0
    seconds: float = 0.0
    rendered_rows: list[int] | None = None
    mg_seconds: float = 0.0
    s3d_seconds: float = 0.0


def render_video(tl: Timeline, ingest: Ingest, s: Settings, cache: Path, workers: int | None = None, log=print) -> tuple[list[Path], VideoStats]:
    from .mg import COMPONENTS, MgJob, MgRenderer

    rig = get_rig(tl.rig)
    segdir = cache / "seg"
    segdir.mkdir(parents=True, exist_ok=True)
    fps_map = {m.id: m.fingerprint for m in ingest.media}
    jobs, paths, stats = [], [], VideoStats(rendered_rows=[])
    for v in card_runs(tl.vsegs):
        key = seg_key(v, s, rig, fps_map)
        p = segdir / f"{key}.mp4"
        paths.append(p)
        if p.exists():
            stats.hits += 1
        else:
            stats.misses += 1
            if v.row not in stats.rendered_rows:
                stats.rendered_rows.append(v.row)
            jobs.append((v, p))
    t0 = time.time()
    # prep in the main thread: 3D stage clips, parallax clips and motion-graphics frames
    tm3 = time.time()
    jobs = _prep_3d(jobs, tl, s, cache, log)
    stats.s3d_seconds = time.time() - tm3
    prepared = []
    with MgRenderer() as mgr:
        for v, p in jobs:
            layer = _prep_layer(v.layer, v.frames, s, cache)
            layer_a = _prep_layer(v.layer_a, v.frames, s, cache) if v.layer_a else None
            mg_dir = None
            if v.mg is not None and v.mg.type in COMPONENTS:
                pal = _palette(v.layer, s) if v.mg.type == "palette_bar" else None
                tm = time.time()
                frames = v.mg_run[1] if v.mg_run else v.frames  # a held card renders once for its whole run
                mg_dir = mgr.render(MgJob(v.mg, frames, s.width, s.height, s.fps, rig.theme, pal), cache)
                stats.mg_seconds += time.time() - tm
            prepared.append((replace(v, layer=layer, layer_a=layer_a), p, mg_dir))

    def work(job):
        v, p, mg_dir = job
        tmp = p.with_name(p.stem + ".part.mp4")
        if v.kind == "trans":
            render_trans(v, s, rig, tmp)
        else:
            ffmpeg.run(body_command(v, s, rig, tmp, mg_dir))
        got = ffmpeg.count_frames(tmp)
        if got != v.frames:
            tmp.unlink(missing_ok=True)
            raise ffmpeg.FFmpegError(f"segment r{v.row} ({v.kind}): expected {v.frames} frames, got {got}")
        tmp.replace(p)

    from .jobs import workers as free_workers

    n = workers or free_workers()
    with ThreadPoolExecutor(max_workers=n) as ex:
        list(ex.map(work, prepared))  # re-raises the first failure
    stats.seconds = time.time() - t0
    return paths, stats


def concat(paths: list[Path], audio: Path, out: Path, *, subs_overlay: tuple[Path, int] | None = None, s: Settings | None = None) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    lst = out.with_suffix(".concat.txt")
    lst.write_text("".join(f"file '{str(p).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'\n" for p in paths))
    tmp = out.with_name(out.stem + ".part" + out.suffix)
    try:
        if subs_overlay is not None:
            sub_cat, band_y = subs_overlay
            fps = s.fps if s is not None else 24
            vcodec = s.encode_args() if s is not None else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p"]
            ffmpeg.run([
                "-f", "concat", "-safe", "0", "-i", str(lst),
                "-i", str(audio),
                "-f", "concat", "-safe", "0", "-i", str(sub_cat),
                "-filter_complex", f"[2:v]fps={fps},format=rgba[sub];[0:v][sub]overlay=0:{band_y}:eof_action=pass:shortest=1,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv[vout]",
                "-map", "[vout]", "-map", "1:a",
                *vcodec, "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-movflags", "+faststart", str(tmp),
            ])
        else:
            ffmpeg.run(["-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(audio), "-map", "0:v", "-map", "1:a",
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-movflags", "+faststart", str(tmp)])
        tmp.replace(out)
    finally:
        lst.unlink(missing_ok=True)


def frame_at(path: Path, frame: int, fps: int) -> np.ndarray:
    """Decode one frame as RGB (tests, contact sheets)."""
    p = subprocess.run([ffmpeg._bin("ffmpeg"), "-nostdin", "-v", "error", "-i", str(path), "-vf", f"select=eq(n\\,{frame}),scale=in_color_matrix=bt709:in_range=tv:flags=bicubic+accurate_rnd+full_chroma_int,format=rgb24", "-frames:v", "1", "-f", "rawvideo", "-"], capture_output=True)
    info = ffmpeg.media_info(path)
    return np.frombuffer(p.stdout, np.uint8).reshape(info["height"], info["width"], 3)
