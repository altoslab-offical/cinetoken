"""Compiler middle-end: Edit IR + Ingest -> frame-exact Timeline (the Segment Graph).

Model
-----
* Audio is the master clock. Each shot's talk anchor becomes one or more source ranges
  of the voice track, laid end to end (gaps between sentences are cut per `pace`).
* Picture cuts sit relative to the audio boundaries: a J-cut moves the picture cut
  later (sound leads), an L-cut earlier (picture leads).
* Every picture cut is quantized to the frame grid *from absolute timeline time*, so
  per-shot rounding never accumulates drift (total frames = round(T * fps)).
* A transition of n frames is centred on its picture cut. It becomes its own segment
  (the overlap window) between the two shots' *body* segments; both sides of the
  window are rendered from the same shot-time content resolver as the bodies, so a
  camera move or a lip-synced take continues through the transition seamlessly.
* A shot whose picture is the same camera as its sound is "sync": its video pieces
  mirror the audio ranges so lips stay in sync across internal cuts and overhangs.
"""

from __future__ import annotations

import functools
import math
from dataclasses import replace, dataclass, field

import numpy as np

from . import catalog
from .dsl import fmt_time, sid_num
from .issues import Issue
from .model import Edit, Ingest, Media, Mg, Shot, VisRef, active_aspect
from .rigs import PACE

EPS = 1e-6
COLORS = {"black": "0x0b0b0c", "paper": "0x17140f"}


@dataclass
class AudioRange:
    shot: int  # 0-based shot index that owns this range
    src: str | None  # media id; None = silence
    src_in: float
    src_out: float
    tl_start: float = 0.0

    @property
    def dur(self) -> float:
        return self.src_out - self.src_in

    @property
    def tl_end(self) -> float:
        return self.tl_start + self.dur


@dataclass
class Piece:
    media: str
    path: str
    kind: str  # video | image | still | color | parallax
    src_in: float  # video: source seconds; still/parallax: the frozen source time
    dur: float  # seconds of picture (excludes hold)
    color_space: str = ""
    hold: float = 0.0  # seconds the first frame is frozen before playback
    color: str = ""  # for kind=color
    anim_t0: float = 0.0  # parallax: shot time at the piece start
    anim_d: float = 0.0  # parallax: shot length (animation span)
    crop: str = ""  # burnt-in black bars to remove first (w:h:x:y)
    aspect: float = 0.0  # display aspect of the active picture
    ramp: str = ""  # speed-ramp code (timefx): source is retimed to fill `dur` of output
    ramp_t0: float = 0.0  # shot time at the piece start
    ramp_d: float = 0.0  # shot length the ramp spans
    src_dur: float = 0.0  # seconds of source a ramped piece consumes

    @property
    def span(self) -> float:
        return self.hold + self.dur


@dataclass
class Layer:
    """What one shot looks like over a window of the timeline."""

    pieces: list[Piece]
    cam: str
    t0: float  # shot time at the window start (camera clock)
    shot_dur: float  # nominal picture length of the shot (camera D)
    pieces2: list[Piece] = field(default_factory=list)  # split-screen right half
    face: tuple[float, float] | None = None  # facecam centre in the active picture (0-1), set by focus.aim_faces
    facebox: tuple[float, float, float, float] | None = None  # facecam: the streamer's webcam inset (x, y, w, h; 0-1)
    track_x: tuple[float, float] | None = None  # smooth subject-following horizontal crop centres (u0, u1; 0-1)


@dataclass
class VSeg:
    index: int  # shot index (the incoming shot for a transition)
    row: int
    frame_start: int
    frames: int
    layer: Layer
    sync: bool = False
    kind: str = "body"  # body | trans
    layer_a: Layer | None = None  # outgoing shot (transitions)
    trans: str | None = None
    mg: Mg | None = None
    x3d: dict = field(default_factory=dict)  # 3D-stage extras: mg3 args, line timecode, stage name
    mg_run: tuple[int, int] | None = None  # (frame offset, run frames): one card held across consecutive rows

    @property
    def pieces(self) -> list[Piece]:
        return self.layer.pieces

    @property
    def cam(self) -> str:
        return self.layer.cam


@dataclass
class QuoteClip:
    row: int
    media: str
    path: str
    src_in: float
    dur: float
    tl_start: float
    stem: str = "full"  # vocals: dialogue stem only (score separated out) | full
    line: bool = False  # a movie-line beat (narrator silent, picture lip-synced)
    punch: float | None = None  # timeline time just after the line's last word (sfx @punch)


@dataclass
class Timeline:
    fps: int
    width: int
    height: int
    rig: str
    voice: list[AudioRange]
    vsegs: list[VSeg]
    total_frames: int
    shot_audio: list[tuple[float, float]] = field(default_factory=list)
    shot_frames: list[tuple[int, int]] = field(default_factory=list)  # nominal picture [F_i, F_i+1)
    shot_media: list[str] = field(default_factory=list)  # media id shown (first picture)
    shot_kind: list[str] = field(default_factory=list)  # sync|video|image|still|color|parallax
    quotes: list[QuoteClip] = field(default_factory=list)
    stage_3d: str = "darkroom_fog_v1"

    @property
    def duration(self) -> float:
        return self.total_frames / self.fps

    def shot_dur(self, i: int) -> float:
        a, b = self.shot_frames[i]
        return (b - a) / self.fps


@dataclass
class Content:
    kind: str  # sync | video | image | still | color | parallax
    media: Media | None
    a_t: float  # nominal picture start (s)
    src_at_a: float = 0.0  # video: source time at a_t; still/parallax: frozen time
    color: str = ""


def select_vo(ingest: Ingest, vo: str | None) -> tuple[Ingest, Issue | None]:
    """The sentences an edit's `sNN` ids refer to. A project folder can hold several narration files (the long
    video, a Short's own VO, an old cut); their ids all start at s01, so an edit names its file with `vo:`.
    Without `vo:` all sentences stay in play as long as no id repeats (single-VO projects, older edits)."""
    srcs = list(dict.fromkeys(s.src for s in ingest.sentences))
    if vo:
        if vo not in srcs:
            return ingest, Issue("E002", "vo names no narration file with sentences", field="vo", value=vo, hints=srcs or ["run ct voice / ct ingest"])
        return ingest.model_copy(update={"sentences": [s for s in ingest.sentences if s.src == vo]}), None
    ids = [s.id for s in ingest.sentences]
    if len(srcs) > 1 and len(set(ids)) < len(ids):
        return ingest, Issue("E002", f"{len(srcs)} narration files reuse the same sentence ids; say which one this edit uses",
                             field="vo", hints=[f"vo: {s}" for s in srcs])
    return ingest, None


def _padded_bounds(ingest: Ingest, pad_pre: float, pad_post: float) -> dict[str, tuple[float, float]]:
    """Breath room around each sentence, never overlapping neighbours of the same source."""
    media = ingest.media_by_id()
    out: dict[str, tuple[float, float]] = {}
    by_src: dict[str, list] = {}
    for s in ingest.sentences:
        by_src.setdefault(s.src, []).append(s)
    for src, sents in by_src.items():
        sents.sort(key=lambda s: s.start)
        dur = media[src].dur if src in media else math.inf
        for i, s in enumerate(sents):
            lo, hi = s.start - pad_pre, s.end + pad_post
            if i > 0:
                lo = max(lo, (sents[i - 1].end + s.start) / 2)
            if i + 1 < len(sents):
                hi = min(hi, (s.end + sents[i + 1].start) / 2)
            out[s.id] = (max(0.0, lo), min(dur, hi))
    return out


@functools.lru_cache(maxsize=8)
def _envelope(path: str) -> tuple[np.ndarray, float]:
    from .ffmpeg import decode_audio

    x = decode_audio(path, sr=16000)
    hop = 160  # 10 ms
    n = x.size // hop
    env = np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12)
    return env, 100.0


def sentence_splits(m: Media | None, start: float, end: float, n: int) -> list[float]:
    """n-1 cut points inside [start, end], each snapped to the quietest 10 ms window
    (a word gap) within +-0.6 s of the even split, so a picture cut never lands mid-word."""
    even = [start + (end - start) * k / n for k in range(1, n)]
    if m is None or not m.path:
        return even
    try:
        env, rate = _envelope(str(m.path))
    except Exception:
        return even
    out, lo_bound = [], start + 0.25
    for t in even:
        a = max(lo_bound, t - 0.6)
        b = min(end - 0.25, t + 0.6)
        ia, ib = int(a * rate), int(b * rate)
        if ib - ia < 3:
            out.append(t)
            continue
        w = np.convolve(env[ia:ib], np.ones(5) / 5, mode="same")
        # prefer quiet, then closeness to the even split
        score = 20 * np.log10(w + 1e-9) + 6.0 * np.abs((np.arange(ia, ib) / rate) - t)
        c = (ia + int(np.argmin(score))) / rate
        out.append(c)
        lo_bound = c + 0.25
    return out


def _auto_cam(dur: float, prev: str | None, index: int) -> str:
    pool = ["push_slow", "drift", "pull_slow", "pan_r", "pan_l"] if dur >= 4 else ["static", "punch_115", "push_fast"]
    for k in range(len(pool)):
        c = pool[(index + k) % len(pool)]
        if c != prev:
            return c
    return pool[0]


def _compile_audio_ranges(
    edit: Edit, sents: list, sidx, pace: dict, bounds: dict, drop_ids: set[str], media: dict[str, Media], issues: list[Issue]
) -> tuple[list[AudioRange], list[str | None]]:
    """Resolve voiceover ranges and gaps across timeline shots."""
    used: dict[str, int] = {}
    parts_seen: dict[str, dict[int, tuple[int, int]]] = {}
    ranges: list[AudioRange] = []
    shot_src: list[str | None] = []
    for i, shot in enumerate(edit.shots):
        a = shot.at
        if a.kind == "beat":
            issues.append(Issue("E006", "beat anchors are planned", row=shot.row, field="at", value=a.first))
            shot_src.append(None)
            continue
        if a.kind == "gap":
            if not a.seconds or a.seconds <= 0:
                issues.append(Issue("E001", "gap must be > 0s", row=shot.row, field="at"))
            ranges.append(AudioRange(i, None, 0.0, float(a.seconds or 0.0)))
            shot_src.append(None)
            continue
        lo, hi = sidx(a.first), sidx(a.last)
        if lo is None or hi is None:
            bad = a.first if lo is None else a.last
            issues.append(Issue("E002", "unknown sentence", row=shot.row, field="at", value=bad, hints=[f"{sents[0].id}..{sents[-1].id}"] if sents else ["run ct ingest"]))
            shot_src.append(None)
            continue
        if hi < lo:
            issues.append(Issue("E003", "range runs backwards", row=shot.row, field="at", value=f"{a.first}-{a.last}"))
            shot_src.append(None)
            continue
        if a.part:
            s = sents[lo]
            key = f"{s.id}:{a.part}/{a.parts}"
            if key in used or s.id in used:
                issues.append(Issue("E003", f"sentence part already used in r{used.get(key, used.get(s.id))}", row=shot.row, field="at", value=key))
            parts_seen.setdefault(s.id, {})[a.part] = (a.parts, shot.row)
            used[key] = shot.row
            cuts = sentence_splits(media.get(s.src), s.start, s.end, a.parts)
            b_lo, b_hi = bounds[s.id]
            edges = [b_lo, *cuts, b_hi]
            ranges.append(AudioRange(i, s.src, edges[a.part - 1], edges[a.part]))
            shot_src.append(s.src)
            continue
        span = sents[lo : hi + 1]
        if len({s.src for s in span}) > 1:
            issues.append(Issue("E003", "range spans two talk sources; split the shot", row=shot.row, field="at"))
            shot_src.append(None)
            continue
        for s in span:
            if s.id in drop_ids:
                issues.append(Issue("E003", "sentence is both used and dropped", row=shot.row, field="at", value=s.id))
            if s.id in used:
                issues.append(Issue("E003", f"sentence already used in r{used[s.id]}", row=shot.row, field="at", value=s.id))
            used[s.id] = shot.row
        src = span[0].src
        shot_src.append(src)
        cur_lo, cur_hi = bounds[span[0].id]
        for s in span[1:]:
            b_lo, b_hi = bounds[s.id]
            if b_lo - cur_hi < pace["merge_gap"]:
                cur_hi = b_hi
            else:
                ranges.append(AudioRange(i, src, cur_lo, cur_hi))
                cur_lo, cur_hi = b_lo, b_hi
        ranges.append(AudioRange(i, src, cur_lo, cur_hi))

    for sid, ps in parts_seen.items():
        ns = {n for n, _ in ps.values()}
        n = max(ns)
        if len(ns) > 1 or set(ps) != set(range(1, n + 1)):
            missing = sorted(set(range(1, n + 1)) - set(ps))
            issues.append(Issue("E003", f"split sentence needs every part once with the same n (missing {missing or 'consistent n'})", row=min(r for _, r in ps.values()), field="at", value=sid))
        if sid in used:
            issues.append(Issue("E003", "sentence used whole and in parts", row=used[sid], field="at", value=sid))
        else:
            used[sid] = min(r for _, r in ps.values())
    unused = [s.id for s in sents if s.id not in used and s.id not in drop_ids]
    # a stream VOD named in `vo:` whose lines are also cut as line beats is footage: a highlight uses a few of its
    # sentences, so the rest need no explicit drop (narration files keep the rule: a forgotten sentence is a bug)
    footage_vo = bool(edit.vo) and any(sh.at.line_media == edit.vo for sh in edit.shots)
    if unused and edit.shots and not footage_vo:
        shown = ",".join(unused[:6]) + ("…" if len(unused) > 6 else "")
        issues.append(Issue("E003", f"{len(unused)} sentences unused; cut them explicitly", field="drop", value=shown, hints=[f"drop[{len(unused)}]: {','.join(unused)}" if len(unused) <= 12 else f"drop[{len(unused)}]: …"]))
    return ranges, shot_src


def _resolve_contents(edit: Edit, media: dict[str, Media], shot_src: list[str | None], F: list[int], fps: int, issues: list[Issue]):
    """Resolve visual Content, dual layer, camera move, sync state, and source quote audio per shot."""
    contents: list[Content] = []
    contents2: list[Content | None] = []
    cams: list[str] = []
    syncs: list[bool] = []
    quotes: list[QuoteClip] = []
    cursor: dict[str, float] = {}
    prev_cam: str | None = None
    for i, shot in enumerate(edit.shots):
        a_t, b_t = F[i] / fps, F[i + 1] / fps
        dur = b_t - a_t
        c, err, sync = _content(shot, shot.vis, media, shot_src, i, a_t, dur, cursor, fps, issues)
        if err:
            issues.append(err)
            contents.append(Content("color", None, a_t, color=COLORS["black"]))
        else:
            contents.append(c)  # type: ignore[arg-type]
        c2 = None
        if shot.vis.id2 is not None:
            c2, err2, _ = _content(shot, shot.vis.id2, media, shot_src, i, a_t, dur, cursor, fps, issues)
            if err2:
                issues.append(err2)
        contents2.append(c2)
        syncs.append(sync)
        cam = shot.cam
        move = cam.split("+")
        if "auto" in move:
            cam = cam.replace("auto", _auto_cam(dur, prev_cam, i))
        if cam in catalog.CAM_3D and cam in ("orbit_parallax", "pull_to_board") and contents[-1].kind not in ("still", "image"):
            issues.append(Issue("E002", f"{cam} needs a still: add |still to a film/b-roll vis, or use an image", row=shot.row, field="cam", hints=[f"{shot.vis.id}@{fmt_time(shot.vis.in_s or 0)}|still"]))
        if cam in catalog.CAM_3D and contents[-1].kind == "color":
            issues.append(Issue("E002", f"{cam} needs a picture (film, b-roll or image)", row=shot.row, field="vis"))
        if "parallax_3d" in cam and contents[-1].kind not in ("still", "image", "parallax"):
            issues.append(Issue("E002", "parallax_3d needs a still: add |still to a film/b-roll vis, or use an image", row=shot.row, field="cam", hints=[f"{shot.vis.id}@{fmt_time(shot.vis.in_s or 0)}|still"]))
        elif "parallax_3d" in cam:
            contents[-1].kind = "parallax"
        prev_cam = cam
        cams.append(cam)
        q = shot.vis.quote
        cc = contents[-1]
        q_media = media.get(shot.at.line_media) if (shot.vis.line and shot.at.line_media) else cc.media
        if q and q_media is not None and q_media.has_audio and cc.kind in ("video", "still", "parallax"):
            q_in = shot.at.line_in if shot.vis.line and shot.at.line_in is not None else cc.src_at_a
            q_dur = min(q, dur, max(0.2, q_media.dur - q_in - 0.05))
            quotes.append(QuoteClip(shot.row, q_media.id, q_media.path, q_in, q_dur, a_t, shot.vis.stem, shot.vis.line))
        elif q:
            issues.append(Issue("E002", "quote needs a film/b-roll picture with an audio track", row=shot.row, field="vis"))
    return contents, contents2, cams, syncs, quotes


def compile_timeline(edit: Edit, ingest: Ingest) -> tuple[Timeline | None, list[Issue]]:
    issues: list[Issue] = []
    media = ingest.media_by_id()
    words_from = ingest  # line beats find their words here: the narration filter below may empty the sentences
    if not edit.vo and all(sh.at.kind in ("gap", "beat") for sh in edit.shots):
        ingest = ingest.model_copy(update={"sentences": []})  # only line beats and gaps: no narration to pick
    else:
        ingest, vo_issue = select_vo(ingest, edit.vo)
        if vo_issue:
            return None, [vo_issue]
    sents = ingest.sentences
    by_num: dict[int, int] = {}
    for k, s in enumerate(sents):
        n = sid_num(s.id)
        if n is not None:
            by_num.setdefault(n, k)

    def sidx(sid: str | None) -> int | None:
        n = sid_num(sid or "")
        return by_num.get(n) if n is not None else None

    pace = PACE[edit.pace]
    bounds = _padded_bounds(ingest, pace["pad_pre"], pace["pad_post"])
    width, height = catalog.ASPECTS[edit.aspect]
    drop_ids = set()
    for d in edit.drop:
        k = sidx(d)
        if k is None:
            issues.append(Issue("E002", "drop names unknown sentence", field="drop", value=d))
        else:
            drop_ids.add(sents[k].id)
    if edit.bgm:
        from .assets import music_path

        bm = media.get(edit.bgm.id)
        if (bm is None or not bm.has_audio) and music_path(edit.bgm.id) is None:
            from .assets import music_ids

            pool = [k for k, v in media.items() if v.kind == "music"] + music_ids()
            issues.append(Issue("E002", "bgm is neither an audio file in the manifest nor a library bed", field="bgm", value=edit.bgm.id, hints=catalog.suggest(edit.bgm.id, pool) or pool[:4]))
    if edit.score:
        from .assets import music_ids, music_path

        if not edit.bgm:
            issues.append(Issue("E002", "score needs a bgm: header (the bed before the first change)", field="score"))
        anchored = {sid_num(sh.at.first or "") for sh in edit.shots if sh.at.first}
        for sid, mid in edit.score:
            if sid_num(sid) not in anchored:
                issues.append(Issue("E002", "score names a sentence no shot is anchored to", field="score", value=sid))
            bm = media.get(mid)
            if (bm is None or not bm.has_audio) and music_path(mid) is None:
                issues.append(Issue("E002", "score music is not a library bed or manifest audio", field="score", value=mid,
                                    hints=catalog.suggest(mid, music_ids()) or music_ids()[:4]))

    # ---- 1. audio ranges per shot ------------------------------------------------
    ranges, shot_src = _compile_audio_ranges(edit, sents, sidx, pace, bounds, drop_ids, media, issues)

    if any(i.level == "E" for i in issues) or not edit.shots:
        if not edit.shots:
            issues.append(Issue("E004", "shots table is empty"))
        return None, issues

    # keep the source continuous across a cut when the gap is shorter than merge_gap
    for prev, nxt in zip(ranges, ranges[1:]):
        if prev.src and prev.src == nxt.src and 0 < nxt.src_in - prev.src_out < pace["merge_gap"]:
            prev.src_out = nxt.src_in

    t = 0.0
    for r in ranges:
        r.tl_start = t
        t += r.dur
    total_t = t

    shot_audio: list[tuple[float, float]] = []
    for i in range(len(edit.shots)):
        own = [r for r in ranges if r.shot == i]
        shot_audio.append((own[0].tl_start, own[-1].tl_end))

    # ---- 2. picture cuts (J/L) and frame quantization --------------------------------
    fps = edit.fps
    cuts_t = [0.0]
    for i, shot in enumerate(edit.shots[1:], start=1):
        off = shot.cut.offset
        if off:
            limit = 0.4 * min(shot_audio[i - 1][1] - shot_audio[i - 1][0], shot_audio[i][1] - shot_audio[i][0])
            if abs(off) > limit + EPS:
                issues.append(Issue("E005", f"{shot.cut.kind}-cut {abs(off):.1f}s > 40% of adjacent shot ({limit:.2f}s)", row=shot.row, field="cut", hints=[f"{shot.cut.kind}{math.floor(limit * 10) / 10:g}", "hard"]))
        cuts_t.append(shot_audio[i][0] + off)
    if edit.shots[0].cut.offset or edit.shots[0].cut.kind in catalog.TRANSITIONS:
        issues.append(Issue("E005", "first shot cannot J/L-cut or transition in", row=1, field="cut", hints=["hard"]))
    total_frames = round(total_t * fps)
    F = [round(c * fps) for c in cuts_t] + [total_frames]
    if edit.bgm and edit.bgm.snap == "beat":
        from .audio import bgm_path
        from .beats import beat_times, snap_cuts

        bp = bgm_path(edit.bgm, ingest)
        if bp:
            fixed = {i for i, sh in enumerate(edit.shots) if sh.cut.offset or sh.cut.kind in catalog.TRANSITIONS}
            F, moved = snap_cuts(F, beat_times(bp, total_frames / fps), fps, fixed)
            issues.append(Issue("I203", f"beat snap: {moved}/{len(F) - 2} cuts moved onto the music's beat", field="bgm"))
    for i in range(len(edit.shots)):
        if F[i + 1] <= F[i]:
            issues.append(Issue("E005", "shot has no frames after J/L shift", row=edit.shots[i].row, field="cut"))
    if any(i.level == "E" for i in issues):
        return None, issues

    # ---- 3. transitions: n frames centred on the picture cut --------------------------
    n_s = len(edit.shots)
    ha = [0] * (n_s + 1)  # frames of shot i-1 consumed by the transition into shot i
    hb = [0] * (n_s + 1)  # frames of shot i consumed
    for i, shot in enumerate(edit.shots[1:], start=1):
        if shot.cut.kind in catalog.TRANSITIONS:
            n = max(2, round(shot.cut.dur * fps))
            ha[i], hb[i] = n // 2, n - n // 2
    for i, shot in enumerate(edit.shots):
        body = (F[i + 1] - ha[i + 1]) - (F[i] + hb[i])
        if body < 2 and (hb[i] or ha[i + 1]):
            need = (hb[i] + ha[i + 1] + 2) / fps
            issues.append(Issue("E005", f"shot too short for its transitions (needs >= {need:.2f}s)", row=shot.row, field="cut", hints=["hard", "shorter transition: dissolve@0.3"]))
    if any(i.level == "E" for i in issues):
        return None, issues

    # ---- 4. content resolver per shot -------------------------------------------------
    contents, contents2, cams, syncs, quotes = _resolve_contents(edit, media, shot_src, F, fps, issues)
    if any(i.level == "E" for i in issues):
        return None, issues

    def layer(j: int, x_f: int, y_f: int) -> Layer:
        x, y = x_f / fps, y_f / fps
        lay = Layer(_pieces(contents[j], ranges, x, y, F[j] / fps, (F[j + 1] - F[j]) / fps, cams[j]), cams[j], x - F[j] / fps, (F[j + 1] - F[j]) / fps)
        if contents2[j] is not None:
            lay.pieces2 = _pieces(contents2[j], ranges, x, y, F[j] / fps, (F[j + 1] - F[j]) / fps)  # type: ignore[arg-type]
        return lay

    vsegs: list[VSeg] = []
    for i, shot in enumerate(edit.shots):
        if hb[i]:
            w0, w1 = F[i] - ha[i], F[i] + hb[i]
            vsegs.append(VSeg(i, shot.row, w0, w1 - w0, layer(i, w0, w1), syncs[i], "trans", layer(i - 1, w0, w1), shot.cut.kind,
                              x3d={"stage": edit.stage_3d} if shot.cut.kind in catalog.TRANS_3D else {}))
        b0, b1 = F[i] + hb[i], F[i + 1] - ha[i + 1]
        x3d = {}
        if cams[i] in catalog.CAM_3D:
            x3d = {"stage": edit.stage_3d, "mg3": {m.type: m.args for m in shot.mg3},
                   "line_in": shot.at.line_in if shot.vis.line else None, "line_media": shot.at.line_media if shot.vis.line else None}
        vsegs.append(VSeg(i, shot.row, b0, b1 - b0, layer(i, b0, b1), syncs[i], "body", mg=shot.mg, x3d=x3d))

    tl = Timeline(fps, width, height, edit.rig, ranges, vsegs, total_frames, shot_audio,
                  [(F[i], F[i + 1]) for i in range(n_s)],
                  [c.media.id if c.media else c.color for c in contents], [c.kind for c in contents], quotes, edit.stage_3d)
    if punch_rows := {sh.row for sh in edit.shots if any(sx.at == "punch" for sx in sh.sfx)}:
        from .sfxpick import punch_time

        for q in quotes:
            if q.line and q.row in punch_rows:
                q.punch = punch_time(q, words_from)
    return tl, issues


def _content(shot: Shot, vis: VisRef, media: dict[str, Media], shot_src: list[str | None], i: int, a_t: float, dur: float,
             cursor: dict[str, float], fps: int, issues: list[Issue]) -> tuple[Content | None, Issue | None, bool]:
    vid = vis.id
    if vid in COLORS:
        return Content("color", None, a_t, color=COLORS[vid]), None, False
    if vid == "talk":
        src = shot_src[i] or next((s for s in reversed(shot_src[:i]) if s), None)
        if src is None or src not in media:
            return None, Issue("E002", "vis=talk but no talk source before this shot", row=shot.row, field="vis"), False
        m = media[src]
        if not m.has_video:
            return None, Issue("E002", "talk source is audio-only; pick a picture", row=shot.row, field="vis", value=src), False
        return Content("sync", m, a_t), None, True
    scene_in = None
    m = media.get(vid)
    if m is None and "." in vid:
        base, _, n = vid.rpartition(".")
        if base in media and n.isdigit():
            m = media[base]
            k = int(n)
            if not 1 <= k <= len(m.scenes):
                return None, Issue("E002", f"scene out of range (1..{len(m.scenes)})", row=shot.row, field="vis", value=vid), False
            scene_in = m.scenes[k - 1][0]
    if m is None:
        pool = [k for k, v in media.items() if v.kind != "music"] + list(COLORS)
        return None, Issue("E002", "unknown media", row=shot.row, field="vis", value=vid, hints=catalog.suggest(vid, pool)), False
    if m.kind == "music" or not (m.has_video or m.kind == "image"):
        return None, Issue("E002", "media has no picture", row=shot.row, field="vis", value=vid), False
    if m.kind == "image":
        return Content("image", m, a_t), None, False
    sync = m.kind == "talk" and shot_src[i] == m.id and vis.in_s is None and not vis.still
    if sync:
        return Content("sync", m, a_t), None, True
    if vis.in_s is not None:
        src_in = vis.in_s
    elif scene_in is not None:
        src_in = scene_in
    elif m.kind == "film":
        return None, Issue("E002", "film shots need a timecode or scene (ct look / ct find)", row=shot.row, field="vis", value=vid, hints=[f"{vid}@1:02:03", f"{vid}.12"]), False
    else:
        src_in = cursor.get(m.id, 0.0)
        if src_in + dur > m.dur:
            src_in = 0.0
    if src_in > m.dur:
        return None, Issue("E002", f"timecode past the end ({fmt_time(m.dur)})", row=shot.row, field="vis", value=fmt_time(src_in)), False
    if vis.still:
        return Content("still", m, a_t, src_in), None, False
    if src_in + dur > m.dur + 1.0 / fps:
        issues.append(Issue("W107", f"source ends {src_in + dur - m.dur:.1f}s early; last frame holds", row=shot.row, field="vis", value=vid))
    cursor[m.id] = min(src_in + dur, m.dur)
    return Content("video", m, a_t, src_in), None, False


def _pieces(c: Content, ranges: list[AudioRange], x: float, y: float, a_t: float, shot_d: float, cam: str = "") -> list[Piece]:
    """Picture for timeline window [x, y) of a shot whose content is c (cam: speed ramps / freezes retime video)."""
    d = y - x
    m = c.media
    if c.kind == "color":
        return [Piece("color", "", "color", 0.0, d, color=c.color)]
    assert m is not None
    if c.kind == "sync":
        return _sync_pieces(m, ranges, x, y)
    pc = {"crop": m.crop, "aspect": active_aspect(m)}
    if c.kind == "image":
        return [Piece(m.id, m.path, "image", 0.0, d, **pc)]
    if c.kind == "still":
        return [Piece(m.id, m.path, "still", c.src_at_a, d, m.color_space, **pc)]
    if c.kind == "parallax":
        return [Piece(m.id, m.path, "parallax", c.src_at_a if m.kind != "image" else -1.0, d, m.color_space, anim_t0=x - a_t, anim_d=shot_d, **pc)]
    from .camera import split_chain

    move = split_chain(cam)[0] if cam else ""
    from .timefx import FREEZE_AT, RAMPS

    if move == "freeze_2s":
        return [Piece(m.id, m.path, "still", max(0.0, c.src_at_a), d, m.color_space, **pc)]
    if move == "freeze_end":
        fp = a_t + FREEZE_AT * shot_d
        held = Piece(m.id, m.path, "still", max(0.0, c.src_at_a + FREEZE_AT * shot_d), 0.0, m.color_space, **pc)
        if x >= fp:
            return [replace(held, dur=d)]
        if y > fp:
            return [Piece(m.id, m.path, "video", max(0.0, c.src_at_a + (x - a_t)), fp - x, m.color_space, **pc), replace(held, dur=y - fp)]
    if move in RAMPS and c.src_at_a >= 0:
        from .timefx import src_time

        t0, t1 = x - a_t, y - a_t
        s0 = c.src_at_a + src_time(move, shot_d, t0)
        return [Piece(m.id, m.path, "video", s0, d, m.color_space, ramp=move, ramp_t0=t0, ramp_d=shot_d,
                      src_dur=src_time(move, shot_d, t1) - src_time(move, shot_d, t0), **pc)]
    src = c.src_at_a + (x - a_t)
    hold = 0.0
    if src < 0:
        hold, src = min(-src, d), 0.0
    return [Piece(m.id, m.path, "video", src, d - hold, m.color_space, hold=hold, **pc)]


def _sync_pieces(m: Media, ranges: list[AudioRange], a: float, b: float) -> list[Piece]:
    """Video pieces covering [a, b) that mirror the voice ranges of source m.

    Parts of [a, b) not covered by m's ranges (J/L overhang, silence gaps, transition
    handles) keep the camera rolling: the neighbouring piece is extended in source time.
    """
    own = [r for r in ranges if r.src == m.id]
    hits = []
    for r in own:
        lo, hi = max(a, r.tl_start), min(b, r.tl_end)
        if hi - lo > EPS:
            hits.append((lo, hi, r.src_in + (lo - r.tl_start)))
    if not hits:
        before = [r for r in own if r.tl_end <= a + EPS]
        after = [r for r in own if r.tl_start >= b - EPS]
        if before:
            r = before[-1]
            src_in = r.src_out + (a - r.tl_end)
        elif after:
            r = after[0]
            src_in = r.src_in - (r.tl_start - a)
        else:
            src_in = 0.0
        return [Piece(m.id, m.path, "video", min(max(0.0, src_in), max(0.0, m.dur - (b - a))), b - a, m.color_space, crop=m.crop, aspect=active_aspect(m))]

    pieces: list[list[float]] = []  # [src_in, dur, hold]
    cur = a
    for lo, hi, s_in in hits:
        gap = lo - cur
        if gap > EPS and pieces:
            pieces[-1][1] += gap  # keep rolling through the overhang / silence
        elif gap > EPS:
            start, hold = s_in - gap, 0.0
            if start < 0:  # cannot roll before the file starts: hold the first frame
                hold, start = -start, 0.0
            pieces.append([start, hi - lo + gap - hold, hold])
            cur = hi
            continue
        pieces.append([s_in, hi - lo, 0.0])
        cur = hi
    if b - cur > EPS:
        pieces[-1][1] += b - cur
    merged: list[list[float]] = []
    for p in pieces:
        if merged and not p[2] and abs(merged[-1][0] + merged[-1][1] - p[0]) < 1e-3:
            merged[-1][1] += p[1]
        else:
            merged.append(p)
    return [Piece(m.id, m.path, "video", s, d, m.color_space, hold=h, crop=m.crop, aspect=active_aspect(m)) for s, d, h in merged]
