"""`ct daily`: yesterday's streams -> ready-to-review Shorts, the way US clip channels work (Zylok.clipss: 4-6 a day,
cut from the previous night's stream, 15-24 s, first cut by 1.4 s, captions on screen, ~36 cuts/min).

scan   lists recent long uploads (stream VODs) on the source channels: metadata only, nothing downloaded.
make   one VOD -> audio only -> `hype` picks the loudest/most reactive windows -> only those windows are downloaded
       as short clips -> ingest transcribes just the clips -> one Short drafted per clip (line beats cut at word
       boundaries, dead air removed, punch-ins, pop captions, meme sound by `sfxpick`) -> render -> bench vs
       ref_zylok -> a review pack (title from the strongest quote, transcript, score).
Upload stays a human step: the pack is a draft for review, never posted from here.
"""
from __future__ import annotations

import json
import re
import zlib
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from .dsl import fmt_time, parse_time
from .model import Ingest, Media

CHANNELS = ["@KaiCenatLive", "@RayLiveee"]
FMT = "bv*[height<=1080]+ba/b"
SHORT_LEN = (15.0, 22.0)
BEAT = (1.1, 2.2)  # seconds per line beat (reference median 1.7 s)
GAP_CUT = 0.35  # silence between words longer than this is cut out (jump cut)
CAMS = ["punch_face", "push_face", "punch_face", "punch_130"]


def _ytdlp() -> str:
    exe = shutil.which("yt-dlp")
    if not exe:
        raise RuntimeError("yt-dlp not found: brew install yt-dlp (or uv tool install yt-dlp)")
    return exe


def _run(args: list[str]) -> str:
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode != 0 and not p.stdout:
        raise RuntimeError(p.stderr.strip().splitlines()[-1] if p.stderr.strip() else f"failed: {' '.join(args[:3])}")
    return p.stdout


def scan(channels: list[str] | None = None, hours: float = 48, per: int = 6, min_minutes: float = 20) -> list[dict]:
    """Recent stream VODs (long uploads) on the source channels, newest first. Metadata only."""
    exe = _ytdlp()
    since = datetime.now(timezone.utc) - timedelta(hours=hours)
    out = []
    for ch in channels or CHANNELS:
        ids: list[str] = []
        for tab in ("streams", "videos"):
            ids += _run([exe, "--flat-playlist", "--playlist-end", str(per), "--print", "%(id)s", f"https://www.youtube.com/{ch}/{tab}"]).split()
        for vid in dict.fromkeys(ids):
            try:
                line = _run([exe, "--skip-download", "-f", FMT, "--print",
                             "%(id)s\t%(channel)s\t%(duration)s\t%(timestamp)s\t%(upload_date)s\t%(filesize_approx)s\t%(title)s",
                         f"https://www.youtube.com/watch?v={vid}"]).strip()
            except RuntimeError:  # age-gated, members-only, still live: skip it, the scan goes on
                continue
            if not line:
                continue
            i, chan, dur, ts, day, size, title = (line.split("\t") + [""] * 7)[:7]
            try:
                when = datetime.fromtimestamp(int(ts), timezone.utc) if ts not in ("NA", "") else datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            d = float(dur) if dur not in ("NA", "") else 0.0
            if when < since or d < min_minutes * 60:
                continue
            out.append({"id": i, "channel": chan, "minutes": round(d / 60), "uploaded": when.strftime("%Y-%m-%d %H:%M UTC"),
                        "size_mb": round(float(size) / 1e6) if size not in ("NA", "") else None, "title": title,
                        "url": f"https://www.youtube.com/watch?v={i}"})
    return sorted(out, key=lambda d: d["uploaded"], reverse=True)


@dataclass
class Clip:
    k: int
    path: Path
    start: float  # seconds in the VOD
    peak: float  # seconds inside the clip
    score: float


def fetch_moments(url: str, media_dir: Path, work: Path, n: int, window: float = 40.0, pad: float = 6.0,
                  log: Callable[[str], None] = print) -> list[Clip]:
    """Audio first, pick the top `n` windows, then download only those windows as video clips."""
    from .hype import hype

    exe = _ytdlp()
    vid = _run([exe, "--print", "%(id)s", url]).strip()
    work.mkdir(parents=True, exist_ok=True)
    audio = work / f"{vid}.audio.m4a"
    if not audio.exists():
        log(f"daily: audio of {vid}")
        _run([exe, "-q", "-f", "ba[ext=m4a]/ba", "-o", str(audio), url])
    picks = hype(audio, [], top=n, length=window)
    media_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    for k, h in enumerate(picks, 1):
        a, b = max(0.0, h["start"] - pad), h["end"] + pad
        out = media_dir / f"d_{vid}_{k:02d}.mp4"
        if not out.exists():
            log(f"daily: clip {k}/{len(picks)} {fmt_time(a)}-{fmt_time(b)} (score {h['score']:.2f})")
            _run([exe, "-q", "-f", FMT, "--merge-output-format", "mp4", "--download-sections", f"*{a:.1f}-{b:.1f}",
                  "--force-keyframes-at-cuts", "-o", str(out), url])
        clips.append(Clip(k, out, a, h["peak"] - a, h["score"]))
    return clips


SLUR = re.compile(r"\bn+i+g+(a|er|ga|gas|guh|gaz)\w*|\bf+a+g+(s|got)?\b|\bretard", re.I)


def _beats(words: list[tuple[float, float, str]], lo: float, hi: float, beat: tuple[float, float] = BEAT) -> list[tuple[float, float, str]]:
    """Line beats from timed words: a new beat at a pause or once it is long enough; dead air is left out, and so
    is any beat with a slur in it (a masked caption does not mute the audio; advertiser-friendly + basic decency)."""
    ws = [w for w in words if w[0] >= lo - 0.05 and w[1] <= hi + 0.05]
    beats, cur = [], []
    for w in ws:
        if cur and (w[0] - cur[-1][1] > GAP_CUT or w[1] - cur[0][0] > beat[1] or
                    (w[1] - cur[0][0] > beat[0] and cur[-1][2][-1:] in ".?!,")):
            beats.append(cur)
            cur = []
        cur.append(w)
    if cur:
        beats.append(cur)
    out = []
    for b in beats:
        s, e = max(lo, b[0][0] - 0.06), min(hi, b[-1][1] + 0.10)
        text = " ".join(x[2] for x in b)
        if e - s >= 0.45 and not SLUR.search(text):
            out.append((s, e, text))
    bad = [(w[0] - 0.08, w[1] + 0.08) for w in ws if SLUR.search(w[2])]
    safe = []
    for s, e, text in out:  # a neighbour's breath pad never reaches into the dropped word
        for b0, b1 in bad:
            if s < b1 and e > b0:
                s, e = (b1, e) if b1 - s < e - b0 else (s, b0)
        if e - s >= 0.45:
            safe.append((s, e, text))
    return safe


def best_quote(text: str) -> str:
    """Title from the strongest short line: the reference's top Shorts are often just the quote + an emoji."""
    parts = [p.strip(" ,") for p in re.split(r"(?<=[.?!])\s+", text) if 3 <= len(p.split()) <= 9]
    if not parts:
        return text.strip()[:60]
    hot = re.compile(r"\b(bro|what|why|no|nah|crazy|wild|never|lying|dead|cooked|bruh|stop|wait)\b|[?!]", re.I)
    return max(parts, key=lambda p: (len(hot.findall(p)), -len(p)))


def draft_short(ing: Ingest, m: Media, peak: float, title: str = "") -> tuple[str, str]:
    """One 15-22 s Short around the clip's peak, as CineDSL text. Returns (cine, the spoken text)."""
    from .captions import _timed_words

    words = sorted(w for s in ing.sentences if s.src == m.id for w in _timed_words(s))
    end = min(m.dur - 0.1, peak + 4.0)
    start = max(0.0, end - SHORT_LEN[1])
    beats = _beats(words, start, end)
    while beats and sum(e - s for s, e, _ in beats) > SHORT_LEN[1]:
        beats.pop(0)
    if sum(e - s for s, e, _ in beats) < SHORT_LEN[0] * 0.6:  # mostly yelling / no words: fixed beats with the stream audio
        t, beats = start, []
        while t < end - 0.8:
            d = min(1.7, end - t)
            beats.append((t, t + d, ""))
            t += d
    rows = []
    for i, (s, e, _) in enumerate(beats):
        cam = CAMS[i % len(CAMS)] + ("+shake_hit" if s <= peak <= e else "")
        rows.append(f"  @{m.id}@{fmt_time(s)}~{e - s:.2f},line,{cam},hard,_,_")
    said = " ".join(t for _, _, t in beats)
    name = title or (best_quote(said) + " 😭")
    head = ["v: 1", f"title: {json.dumps(name, ensure_ascii=False)}", "mode: variety-streamer", "rig: streamer_comedy",
            'aspect: "9:16"', "fps: 60", "pace: tight", "guard: off", "burn_subs: pop", "bench: ref_zylok"]
    return "\n".join(head + [f"shots[{len(rows)}]{{at,vis,cam,cut,mg,sfx}}:"] + rows) + "\n", said


# ---- gold standard: one Short and one Top-10 long video from hand-picked moments -------------------------------
# What Tommy approved (Antigravity chat, 2026-12-09): Shorts like CIC_EP19 (14k views, best on the channel): hook
# banner, face punch-ins, a short silence before the punchline, then vine_boom + flash + reaction stamp, an end line;
# the flat yellow "PPT box" stickers go. Long videos: a "Ray Top 10" compilation of many moments, not one segment.


@dataclass
class Moment:
    media: str
    a: float  # source window (seconds)
    b: float
    punch: float  # the punchline (seconds in source)
    label: str  # "#N" card text, 2-4 words
    stamp: str = ""  # reaction stamp on the punchline
    who: str = ""  # lower third "Ray & Duke Dennis|Streamer University"
    punch_word: str = ""  # the stamp lands as this word is said (first match after a), overrides `punch`
    acts: tuple = ()  # action captions [(seconds in source, "LAUGHS"), ...]: what the editor SAW (market: *FALLS*)


def _src_words(ing: Ingest, media: str) -> list[tuple[float, float, str]]:
    from .captions import _timed_words

    return sorted(w for s in ing.sentences if s.src == media for w in _timed_words(s))


def _q(s: str) -> str:
    return s.replace('"', "'").replace(",", "")


def _mo_rows(ing: Ingest, mo: Moment, beat=BEAT, cams=CAMS, first_mg: str = "_", first_cut: str = "hard",
             first_sfx: str = "_", second_mg: str = "_", replay: bool = False, bright: bool = False) -> list[str]:
    words = _src_words(ing, mo.media)
    punch = mo.punch
    if mo.punch_word:
        hit = [w for w in words if mo.a <= w[0] <= mo.b and mo.punch_word.lower() in w[2].lower()]
        punch = hit[0][0] if hit else punch
    beats = []
    for s, e, t in _beats(words, mo.a, mo.b, beat):  # cut the punch onto its own beat: the stamp hits on the word
        if s + 0.35 < punch < e - 0.25:
            beats += [(s, punch, t), (punch, e, t)]
        else:
            beats.append((s, e, t))
    if not beats:
        return []
    pk = max([i for i, (s, _, _) in enumerate(beats) if s <= punch + 0.05] or [0])
    rows = []
    prev = ""
    for i, (s, e, t) in enumerate(beats):
        cam = _cam_for(s, e, t, i, pk, cams, prev)
        prev = cam
        cut, mg, sfx = "hard", "_", "_"
        if i == 0:
            mg, cut, sfx = first_mg, first_cut, first_sfx
        elif i == 1 and second_mg != "_":
            mg = second_mg
        if i == pk and i > 0:
            hold = ("punch_face", "punch_130", "static", "punch_115")[int(s * 3.1) % 4]
            rows.append(f"  _~0.34,{mo.media}@{fmt_time(s)}|still,{hold},hard,_,_")  # the beat of silence
            cam, cut, sfx = "punch_face+shake_hit", "shake_flash", "vine_boom"
            if mo.stamp:
                mg = f'react_stamp:"{_q(mo.stamp)}"'
        if mg != "_" and cam.startswith("punch_130"):  # a graphic over a hard 130% punch crowds the frame (W105)
            cam = "push_face" + cam[len("punch_130"):]
        if bright:
            cam += "+bright"
        rows.append(f"  @{mo.media}@{fmt_time(s)}~{e - s:.2f},line,{cam},{cut},{mg},{sfx}")
        if replay and i == pk:
            d = min(1.8, e - s + 0.4)
            rcam = ("ramp_slowmo+bw", "freeze_end+bw", "ramp_slowmo+bw+rgb_split")[int(s * 1.7) % 3]
            rows.append(f"  _~{d:.2f},{mo.media}@{fmt_time(max(mo.a, s - 0.2))}|quote:{d:.2f},{rcam},hard,"
                        f'speed_lines:"white|INSTANT REPLAY",record_scratch')
    return rows


def _cam_for(s: float, e: float, text: str, i: int, pk: int, cams: list[str], prev: str) -> str:
    """The move follows the beat: a question or a short reaction punches in, a long line pushes slowly, the beat
    after the punchline holds on the face; otherwise a stable pick from the moment's palette (never the previous one)."""
    d = e - s
    if i == pk + 1:
        want = "push_face"
    elif text.rstrip().endswith("?") or d < 1.0:
        want = "punch_face"
    elif d > 2.4:
        want = "push_slow" if "push_slow" in cams else "drift"
    else:
        opts = [c for c in cams if c != prev] or cams
        want = opts[int(s * 7.3) % len(opts)]
    return want if want != prev else next(c for c in cams + ["static"] if c != prev)


def _head(title: str, aspect: str, ing: Ingest, bench: str) -> list[str]:
    fps = 60 if aspect == "9:16" or any(m.fps >= 45 for m in ing.media) else 30
    return ["v: 1", f"title: {json.dumps(title, ensure_ascii=False)}", "mode: variety-streamer", "rig: streamer_comedy",
            f'aspect: "{aspect}"', f"fps: {fps}", "pace: tight", "guard: off", "burn_subs: pop", f"bench: {bench}"]


def luma(ing: Ingest, mo: Moment) -> float:
    """Mean picture brightness (0-1) of the moment, 4 frames."""
    from . import ffmpeg as ff

    path = ing.media_by_id()[mo.media].path
    vals = []
    for k in range(4):
        t = mo.a + (mo.b - mo.a) * (k + 0.5) / 4
        r = subprocess.run([ff._bin("ffmpeg"), "-v", "error", "-ss", f"{t:.2f}", "-i", path, "-frames:v", "1",
                            "-vf", "scale=64:-1,format=gray", "-f", "rawvideo", "-"], capture_output=True)
        if r.stdout:
            vals.append(sum(r.stdout) / len(r.stdout) / 255)
    return sum(vals) / len(vals) if vals else 0.5


DARK = 0.33


def gold_short(ing: Ingest, mo: Moment, title: str, hook: str, end: str = "SUB FOR DAILY RAY") -> str:
    h = [x.strip() for x in hook.split("|")] + [""]
    rows = _mo_rows(ing, mo, first_mg=f'hook_pop:"{_q(h[0])}|{_q(h[1])}"', second_mg=f'hook_pop:"{_q(h[0])}|{_q(h[1])}|hold"',
                    bright=luma(ing, mo) < DARK)
    cells = rows[-1].split(",")
    if cells[4] == "_":
        cells[2], cells[4] = "push_face" + ("+bright" if "+bright" in cells[2] else ""), f'hook_pop:"{_q(end)}"'
        rows[-1] = ",".join(cells)
    return "\n".join(_head(title, "9:16", ing, "ref_zylok") + [f"shots[{len(rows)}]{{at,vis,cam,cut,mg,sfx}}:"] + rows) + "\n"


CLIP_BEAT = (2.2, 4.5)  # ref_hits: shots 6-7 s; jump cuts still drop the dead air between lines
CLIP_CAMS = ["push_slow", "static", "punch_115"]


def clip_window(mo: Moment, words: list[tuple[float, float, str]], lo: float = SHORT_LEN[0], hi: float = SHORT_LEN[1]) -> tuple[float, float]:
    """A Short's slice of a moment: setup before the punch, ~3 s of reaction after it, <= hi seconds in all."""
    punch = mo.punch
    if mo.punch_word:
        hit = [w for w in words if mo.a <= w[0] <= mo.b and mo.punch_word.lower() in w[2].lower()]
        punch = hit[0][0] if hit else punch
    end = min(mo.b, punch + 3.5)
    start = max(mo.a, end - hi)
    if end - start < lo:
        end = min(mo.b, start + lo)
    return start, end


def _clip_rows(ing: Ingest, mo: Moment, react: str = "", first_mg: str | None = None, acts: bool = True) -> list[str]:
    """One moment as clip-channel rows: jump-cut line beats, punch-in + vine boom on the punchline, the reaction tag
    after it. `first_mg` (default: the moment's context label) goes on the first beat."""
    words = _src_words(ing, mo.media)
    a, b = clip_window(mo, words)
    lead = first_mg or f'action_tag:"*{_q(mo.label)}*"'
    for _ in range(8):  # dead air is cut out, so reach further back into the setup until the Short runs >= 15 s
        m = Moment(**{**mo.__dict__, "a": a, "b": b, "stamp": ""})
        rows = _mo_rows(ing, m, beat=CLIP_BEAT, cams=CLIP_CAMS, first_mg=lead)
        dur = sum(float(r.split("~")[1].split(",")[0]) for r in rows if "|still," not in r)
        if dur >= SHORT_LEN[0] or a <= max(0.0, mo.a - 14):
            break
        a = max(0.0, mo.a - 14, a - (SHORT_LEN[0] - dur) - 1.0)
    look = "+vivid" if luma(ing, m) < DARK + 0.12 else "+pop_color"
    rows = _early_first_cut(_trim_lead_filler(rows, words), words)
    if acts:  # story_short places them after its cards, so the take card keeps its reading time (lint W344)
        rows = _act_rows(rows, mo.acts, words)
    out, punched = [], False
    for r in rows:
        if "|still," in r:  # the beat of silence before the punchline stays (market, see PUNCH_HUSH)
            c = r.replace("punch_face", "punch_115").replace("|still,static", "|still,punch_115").split(",")
            c[2] += look  # the same grade as the lines around it (was ungraded: a 0.34 s colour flash, 2026-12-13)
            out.append(",".join(c))
            continue
        c = r.split(",")
        cam = c[2].replace("punch_face+shake_hit", "punch_130").replace("punch_face", "punch_115").replace("push_face", "push_slow")
        if c[3] == "shake_flash":
            c[3], punched = "hard", True
        elif punched and c[4] == "_" and react:
            c[4], punched = f'action_tag:"*{_q(react)}*"', False
        else:
            punched = False if c[4] != "_" else punched
        c[2] = cam + look
        out.append(",".join(c))
    return out


# Market data, 2026-12-12 (`ct market`, streamer clip channels, hits = >= 2x their channel's median views):
#   first visible cut   hits 2.7 s vs misses 4.0 s (20 v 20), 2.2 vs 3.7 (8 v 8); ours were 3.3-4.8 s
#   punchline hush      hits 3.7/min vs misses 0.0 (20 v 20), 2.9 vs 0.0 (8 v 8); the 0.34 s still before the punch
# Both held in two samples, so the builder does them.
FIRST_CUT_MAX = 2.0  # seconds; the row cut must come earlier than the measured 2.7 s (a jump cut can read as one shot)


LEAD_FILLER = {"but", "anyway", "so", "um", "uh", "okay", "ok", "alright", "and", "well", "like", "yeah"}


ACT_LEN = 1.2  # seconds an action caption stays up


_LINE_ROW = re.compile(r"\s*@([^@]+)@([\d:.]+)~([\d.]+),line,(.*)$")
_GAP_ROW = re.compile(r"\s*_~([\d.]+),([^@,|]+)@([\d:.]+)(\|quote:[\d.]+)?,(.*)$")


def _row_src(r: str):
    """(media, source start, seconds, [cam, cut, mg, sfx], rebuild(start, seconds, cells)) for a row that plays source
    footage: a line beat (@m@t~d,line,...) or a played clip (_~d,m@t[|quote:d],...: gameplay Shorts). None otherwise."""
    if m := _LINE_ROW.match(r):
        return m[1], parse_time(m[2]), float(m[3]), m[4].split(","), \
            lambda a, d, c, md=m[1]: f"  @{md}@{fmt_time(round(a, 2))}~{d:.2f},line,{','.join(c)}"
    if (m := _GAP_ROW.match(r)) and "|still" not in r:
        q = bool(m[4])
        return m[2], parse_time(m[3]), float(m[1]), m[5].split(","), \
            lambda a, d, c, md=m[2]: f"  _~{d:.2f},{md}@{fmt_time(round(a, 2))}" + (f"|quote:{d:.2f}" if q else "") + f",{','.join(c)}"
    return None


def _act_rows(rows: list[str], acts, words: list[tuple[float, float, str]], media: str | None = None) -> list[str]:
    """Action captions in the caption slot ("*SCREAMING*", "*FALLS*": 3 of 10 market hits reviewed 2026-12-12 narrate
    reactions this way). Dead air is already cut, so an act goes on the card-free footage row nearest its time (within
    1.5 s): that row is split there and the new part carries the act for ACT_LEN. Works on line beats (story Shorts)
    and played clips (gameplay Shorts). The editor writes the text from what the frames show; the builder never
    invents one. An act that fits nowhere is an error, never dropped silently."""
    out = list(rows)
    for t, text in acts or ():
        best = None
        for k, r in enumerate(out):
            src = _row_src(r)
            if not src or src[3][2] not in ("_", "") or (media and src[0] != media):
                continue
            a, d = src[1], src[2]
            dist = max(a - t, t - (a + d), 0.0)
            if dist <= 1.5 and (best is None or dist < best[0]):
                best = (dist, k, src)
        if best is None:
            raise ValueError(f"act {text!r} at {t:.1f}s: no card-free footage row within 1.5 s (move it or drop it)")
        _, k, (_, a, d, c, mk) = best
        tag = c[:2] + [f'action_tag:"*{_q(text.strip("* ").upper())}*"', "_"]
        ts = min(max(t, a), a + d - 0.6) if d >= 1.0 else a
        ts = a if ts - a < 0.3 else ts
        e = min(a + d, ts + ACT_LEN)
        if a + d - e < 0.3:  # a sliver under 0.3 s joins the act
            e = a + d
        new = ([mk(a, ts - a, c)] if ts > a else []) + [mk(ts, e - ts, tag)]
        if e < a + d:
            new.append(mk(e, a + d - e, c[:2] + ["_", "_"]))
        out[k:k + 1] = new
    return out


def _trim_lead_filler(rows: list[str], words: list[tuple[float, float, str]]) -> list[str]:
    """Start the Short on its first real word: drop leading filler ("but anyway check out my new whip" -> "check out
    my new whip"), at most 1.5 s, keeping >= 0.8 s in the row. The hits open on the line; the cut also comes sooner."""
    m = re.match(r"\s*@([^@]+)@([\d:.]+)~([\d.]+),(.*)$", rows[0]) if rows else None
    if not m:
        return rows
    t0, d = parse_time(m[2]), float(m[3])
    ws = [w for w in words if t0 - 0.05 <= w[0] < t0 + d]
    k = 0
    while k < len(ws) and re.sub(r"[^a-z]", "", ws[k][2].lower()) in LEAD_FILLER:
        k += 1
    if k == 0 or k == len(ws):
        return rows
    new0 = ws[k][0] - 0.05
    if new0 - t0 > 1.5 or t0 + d - new0 < 0.8:
        return rows
    return [f"  @{m[1]}@{fmt_time(round(new0, 2))}~{t0 + d - new0:.2f},{m[4]}"] + rows[1:]


def _early_first_cut(rows: list[str], words: list[tuple[float, float, str]]) -> list[str]:
    """Split the first line beat at a word end between 0.9 s and FIRST_CUT_MAX (else at 1.6 s) when it runs longer,
    with a punch-in on the second half so the cut is visible. The first row keeps its card and sound."""
    if not rows:
        return rows
    m = re.match(r"\s*@([^@]+)@([\d:.]+)~([\d.]+),(.*)$", rows[0])
    if not m or float(m[3]) <= FIRST_CUT_MAX:
        return rows
    media, t0, d = m[1], parse_time(m[2]), float(m[3])
    ws = [w for w in words if t0 <= w[0] < t0 + d]
    # prefer a word end followed by a pause: the pause is dropped, so the picture jumps (a punch-in alone measures
    # as a zoom, not a cut: verified on mcqueen_mirror 2026-12-12, first cut stayed at 2.6 s)
    gaps = [(w[1] - t0, nx[0] - w[1]) for w, nx in zip(ws, ws[1:]) if 0.9 <= w[1] - t0 <= FIRST_CUT_MAX and nx[0] - w[1] >= 0.12]
    ends = [w[1] - t0 for w in ws if 0.9 <= w[1] - t0 <= FIRST_CUT_MAX]
    k, skip = (max(gaps, key=lambda g: g[1]) if gaps else (max(ends) if ends else 1.6, 0.0))
    skip = min(skip, 0.6)
    rest = m[4].split(",")
    cam = "punch_115" if not rest[1].startswith("punch_115") else "push_slow"
    second = ",".join(["line", cam + rest[1][len(rest[1].split("+")[0]):], "hard", "_", "_"])
    nxt = rows[1:]
    if nxt and nxt[0].split(",")[2].split("+")[0] == cam:  # two punch-ins in a row read as one shot
        c = nxt[0].split(",")
        c[2] = "static" + c[2][len(cam):]
        nxt = [",".join(c)] + nxt[1:]
    return [f"  @{media}@{fmt_time(t0)}~{k:.2f},{m[4]}", f"  @{media}@{fmt_time(t0 + k + skip)}~{d - k - skip:.2f},{second}"] + nxt


def _short_head(title: str, ing: Ingest) -> list[str]:
    head = _head(title, "9:16", ing, "market_streamer_hits")  # 19 market hits, 2026-12-12 (was ref_hits: 6)
    return [h.replace("pace: tight", "pace: natural").replace("burn_subs: pop", "burn_subs: tag") for h in head]


def clip_short(ing: Ingest, mo: Moment, react: str = "") -> str:
    """Clip-channel Short (the style of the 6 market hits, ref_hits): one boxed word at a time, a context label
    first, longer holds, a punch-in + vine boom on the punchline and a reaction label after it; no title card,
    stamp, replay or subscribe card; a bright saturated grade."""
    out = _clip_rows(ing, mo, react)
    return "\n".join(_short_head(mo.label.title(), ing) + [f"shots[{len(out)}]{{at,vis,cam,cut,mg,sfx}}:"] + out) + "\n"


# Shorts looks: how our intro and take are drawn. Rotated so a viewer scrolling the channel never sees the same
# Short twice in a row (owner, 2026-12-11: "the 12/19-12/20 Shorts all look the same").
def _stars(t: str) -> str:
    """[word] highlight -> *word*: meme_hook and comedy_pop mark their highlight with stars."""
    return re.sub(r"\[([^\]]+)\]", r"*\1*", t)


def _plain(t: str) -> str:
    """chapter_pill and hook_pop have no highlight markup: drop the brackets (they printed literally, 2026-12-13)."""
    return re.sub(r"[\[\]]", "", t)


LOOKS = {
    "story": (lambda t: f'story_card:"|{_q(t)}"', lambda t: f'story_card:"|{_q(t)}"', "tag"),
    "meme": (lambda t: f'meme_hook:"{_q(_stars(t))}"', lambda t: f'comedy_pop:"{_q(_stars(t))}"', "pop"),
    "pill": (lambda t: f'chapter_pill:"STORY|{_q(_plain(t))}"', lambda t: f'hook_pop:"{_q(_plain(t))}||hold"', "pop"),
}


FACECAM_MOVES = {"punch_face": "punch_115", "push_face": "push_slow", "punch_130": "punch_115"}  # the face window is
# already a tight crop of a small webcam: aimed face moves would miss it and a 130 % punch goes soft


def _facecam_cam(cam: str) -> str:
    parts = cam.split("+")
    move = parts[0].split(":")[0]
    keep = [p for p in parts[1:] if p in ("shake_hit", "bright", "pop_color", "vivid")]  # the grade stays (was dropped: B1 brightness 0.17)
    return "+".join([FACECAM_MOVES.get(move, move), *keep, "facecam", "face_move"])


LOW_ARGS = {"meme_hook": 2, "story_card": 2, "comedy_pop": 1, "react_stamp": 1, "hook_pop": 2}  # the flag's arg slot


def _low_card(r: str) -> str:
    """On the facecam stack a top card sat on the streamer's face (gta6_13_hours, 2026-12-13): it moves under the
    seam (the card's 'low' flag)."""
    def low(m):
        args = m.group(2).split("|")
        k = LOW_ARGS[m.group(1)]
        args += [""] * (k + 1 - len(args))
        if "low" not in args[k].split():
            args[k] = (args[k] + " low").strip()
        return f'{m.group(1)}:"{"|".join(args)}"'
    return re.sub(r'\b(' + "|".join(LOW_ARGS) + r'):"([^"]*)"', low, r)


def _facecam_rows(rows: list[str]) -> list[str]:
    """Story rows on the facecam stack: each beat's move runs on the face window, and a jump cut never keeps the
    framing of the row before it (two punch_115 rows in a row read as no cut at all; editors alternate wide and
    tight). The silence beat before a punchline holds wide, so the punchline itself punches in."""
    out, prev = [], None
    for k, r in enumerate(rows):
        c = r.split(",", 3)  # at, vis hold no commas
        move, *mods = _facecam_cam(c[2]).split("+")
        if c[1].endswith("|still") and k + 1 < len(rows):
            move = "static"
        elif move == prev:
            move = "punch_115" if move == "static" else "static"
        prev = move
        out.append(",".join(c[:2] + ["+".join([move, *mods])] + c[3:]))
    return out


def story_short(ing: Ingest, beats: list[tuple[Moment, str]], intro: str, outro: str, title: str, look: str = "story",
                facecam: bool = False) -> str:
    """Storyline Short (9:16), built for YouTube's 2026-10 original-Shorts change ("mute test": with the source
    audio muted, something must still be ours). Our context card rides the first beat (what happened before, in our
    words), each later moment opens on our bridge note ("2 DAYS LATER…"), and our take rides the last beat.
    beats: (moment, note) pairs; the first note is ignored (the intro takes its place).
    facecam: gameplay with the streamer in a corner box: every shot becomes the 9:16 stack (face on top, game below);
    a face push on a 16:9 gameplay frame would zoom into the game, not the streamer."""
    if look not in LOOKS:
        raise ValueError(f"look {look!r}: pick one of {', '.join(LOOKS)}")
    first, take, subs = LOOKS[look]
    rows = []
    for k, (mo, note) in enumerate(beats):
        card = intro if k == 0 else note  # bridge notes stay story cards: they read as "later..." in every look
        mg = (first(card) if k == 0 else f'story_card:"|{_q(card)}"') if card else None
        rows += _clip_rows(ing, mo, react=mo.stamp, first_mg=mg, acts=False)
    rows = _merge_tail(rows)
    if intro:  # our context card stays up until it can be read (the renderer holds it across the cuts, no replay)
        rows = _hold_card(rows, first(intro), first(intro), _card_need(intro), from_end=False)
    if facecam:  # keep each beat's move, on the face window (was static on every row: QA B1 saw one 16 s shot)
        rows = _facecam_rows(rows)
    rows = _hold_card(rows, take(outro), take(outro), _card_need(outro), from_end=True)  # our take: no extra footage
    rows = _calm_cards(_vary_story(rows, zlib.crc32(f"{beats[0][0].media}|{beats[0][0].a:g}|{title}".encode())))
    rows = _snap_rows(rows, {mo.media: _src_words(ing, mo.media) for mo, _ in beats})
    for mo, _ in beats:  # action captions last: they take card-free rows, the cards keep their reading time
        rows = _act_rows(rows, mo.acts, [], media=mo.media)
    if facecam:
        rows = [_low_card(r) for r in rows]
    head = [h.replace("burn_subs: tag", f"burn_subs: {subs}") for h in _short_head(title, ing)]
    return "\n".join(head + [f"shots[{len(rows)}]{{at,vis,cam,cut,mg,sfx}}:"] + rows) + "\n"



def _card_need(text: str) -> float:
    """Seconds a viewer needs to read this card (lint W344's rule, so the builder and the check agree)."""
    from .lint import read_need

    return read_need(re.sub(r"[\[\]*#|]", " ", text))


def _span(durs: list[float], need: float, from_end: bool, least: int = 1, room: int | None = None) -> set[int]:
    """Row indexes a card stays on: at least `least` rows, more until it has been on screen `need` seconds, never
    more than `room` rows (the other card's rows are not taken)."""
    order = list(range(len(durs)))[::-1] if from_end else list(range(len(durs)))
    room = len(durs) if room is None else max(0, room)
    out, on = [], 0.0
    for k in order[:room]:
        if len(out) >= least and on >= need:
            break
        out.append(k)
        on += durs[k]
    return set(out)


def _row_dur(row: str) -> float:
    m = re.search(r"~([\d.]+)", row.split(",", 1)[0])
    return float(m[1]) if m else 0.0


SNAP_REACH = 0.4  # seconds a clip edge may move to reach the gap between two words


def _inside(t: float, words) -> tuple[float, float] | None:
    return next(((a, b) for a, b, _ in words if a + 0.04 < t < b - 0.04), None)


def _snap_to_words(segs: list[tuple[float, float]], words) -> list[tuple[float, float]]:
    """Move each clip edge that falls inside a spoken word to the nearer end of that word (within SNAP_REACH), so a
    cut lands between words. Edges never cross the neighbouring clip; an edge too far from a gap stays."""
    out = []
    for k, (s, e) in enumerate(segs):
        lo = out[-1][1] if out else float("-inf")
        hi = segs[k + 1][0] if k + 1 < len(segs) else float("inf")
        if w := _inside(s, words):
            c = min(w, key=lambda x: abs(x - s))
            s = c if abs(c - s) <= SNAP_REACH and c >= lo else s
        if w := _inside(e, words):
            c = min(w, key=lambda x: abs(x - e))
            e = c if abs(c - e) <= SNAP_REACH and c <= hi else e
        out.append((round(s, 2), round(e, 2)))
    return out


def _snap_rows(rows: list[str], words: dict) -> list[str]:
    """_snap_to_words for line-beat rows: a cut edge inside a word moves to the word's nearer end ("Oh," lost its
    start, mcdonalds_fan_gift 2026-12-13). An edge shared with the next row of the same take is a seam, not a cut:
    it stays, so no audio plays twice."""
    src = [_row_src(r) if _LINE_ROW.match(r) else None for r in rows]
    out = list(rows)
    for k, x in enumerate(src):
        if x is None:
            continue
        m, a, d, cells, mk = x
        prev = src[k - 1] if k else None
        nxt = src[k + 1] if k + 1 < len(src) else None
        joined_in = prev is not None and prev[0] == m and abs(prev[1] + prev[2] - a) < 0.02
        joined_out = nxt is not None and nxt[0] == m and abs(a + d - nxt[1]) < 0.02
        (na, nb), = _snap_to_words([(a, a + d)], words.get(m, []))
        na, nb = (a if joined_in else na), (a + d if joined_out else nb)
        if (na, nb) != (a, a + d) and nb - na >= 0.3:
            out[k] = mk(na, nb - na, cells)
    return out


STORY_PUNCH_SFX = ("vine_boom", "deep_bong", "bass_boost", "record_scratch", "bruh_drop")
STORY_DRIFT = ("push_slow", "drift", "pull_slow")
STORY_HIT_CAM = ("punch_130", "push_fast")
STORY_ACCENT_LOOKS = ("pop_color", "vivid", "bright")
FREEZE_TAIL = 0.5  # seconds the last frame holds after a punchline that ends the Short: the hit's tail plays on it


def _vary_story(rows: list[str], seed: int) -> list[str]:
    """Per-Short accents for story Shorts: punchline sound (@punch), slow/hit camera moves, and subtle
    non-facecam look accents vary per seed so neighbouring Shorts do not feel templated."""
    sfx, slow = STORY_PUNCH_SFX[seed % len(STORY_PUNCH_SFX)], STORY_DRIFT[(seed >> 4) % len(STORY_DRIFT)]
    hit = STORY_HIT_CAM[(seed >> 8) % len(STORY_HIT_CAM)]
    alt_look = STORY_ACCENT_LOOKS[(seed >> 12) % len(STORY_ACCENT_LOOKS)]
    from .lint import TEXT_MG

    out = []
    for k, r in enumerate(rows):
        c = r.split(",")
        tail = None
        if len(c) > 5:  # the sound lands on the punchline's last word (owner 2026-12-13; was at its first frame,
            # 0.33-0.37 s off). On the Short's final row a short freeze follows, so the loop does not cut the sound off
            if "vine_boom" in c[5] and k == len(rows) - 1 and (src := _row_src(r)):
                keep = ("facecam", "face_move", "bright", "vivid", "pop_color")  # same layout and grade as the line
                mods = "".join(f"+{x}" for x in c[2].split("+")[1:] if x in keep)
                move = c[2].split("+")[0] if c[2].startswith("punch_1") else "static"  # the freeze keeps the punch framing
                held = c[4] if c[4].split(":")[0] in TEXT_MG else "_"  # the same card on the freeze: render.card_runs holds it
                tail = f"  _~{FREEZE_TAIL:.2f},{src[0]}@{fmt_time(src[1] + src[2] - 0.04)}|still,{move}{mods},hard,{held},_"
            c[5] = c[5].replace("vine_boom", f"{sfx}@punch")
            if c[2].startswith("push_slow") and c[4] in ("_", ""):
                c[2] = slow + c[2][len("push_slow"):]
            elif c[2].startswith("punch_130"):
                c[2] = hit + c[2][len("punch_130"):]
            if "facecam" not in c[2] and "+pop_color" in c[2]:
                c[2] = c[2].replace("+pop_color", f"+{alt_look}")
        out.append(",".join(c))
        if tail:
            out.append(tail)
    return out


CARD_MGS = ("hook_pop", "comedy_pop", "story_card", "meme_hook", "chapter_pill", "meme_caption")


def _calm_cards(rows: list[str]) -> list[str]:
    """A text card over a 130 % punch-in crowds the frame (lint W105): that row pushes in slowly instead."""
    out = []
    for r in rows:
        c = r.split(",")
        if len(c) > 4 and c[4].startswith(CARD_MGS) and c[2].startswith("punch_130"):
            c[2] = "push_slow" + c[2][len("punch_130"):]
        out.append(",".join(c))
    return out


def _hold_card(rows: list[str], first_mg: str, hold_mg: str, need: float, from_end: bool) -> list[str]:
    """Put a card on the last (from_end) rows until it can be read; rows that already carry a card (a react stamp,
    a bridge note) are not overwritten, so the span stops there. The last row always gets it."""
    rows = list(rows)
    idx = list(range(len(rows)))[::-1] if from_end else list(range(len(rows)))
    span, on = [], 0.0
    for k in idx:
        c = rows[k].split(",")
        if span and (on >= need or c[4] not in ("_", "")):
            break
        span.append(k)
        on += _row_dur(rows[k])
    for k in span:
        c = rows[k].split(",")
        c[4] = first_mg if k == min(span) else hold_mg
        rows[k] = ",".join(c)
    return rows

GAME_LEN = (10.0, 20.0)  # seconds of gameplay a gameplay-first Short plays
GAME_CAMS = ["static", "push_slow", "punch_115", "drift"]
# per-Short accents for gameplay Shorts (shots=True): picked from the Short's own seed so neighbours differ. Every batch-4
# GTA edit used the same four effects (ct scorecard 2026-12-12: 100 % repeat vs the previous Short).
GP_WIDE = ("static", "drift", "pull_slow")
GP_TIGHT = ("punch_130", "push_fast", "punch_115")
GP_CARD_CAM = ("push_slow", "drift", "static")  # a row with a card: calm framing (W105)
GP_HOOK_SFX = ("whoosh_fast", "whoosh_heavy", "riser_short", "swish_up", "hit_sub")
GP_TAKE_SFX = ("pop_soft", "deep_bong", "sub_drop", "boing_pop", "ding_bell")
GP_JUMP_CUT = ("whip_l", "whip_r", "zoom_in", "flash_cut", "hard")  # one accent transition, into the top-action shot


def _hook_lines(text: str) -> tuple[str, str]:
    """Two hook lines (white, then yellow): split at '|', else before a [bracketed] keyword (it goes yellow), else at
    the word nearest the middle. The brackets themselves go."""
    if "|" in text:
        a, b = (re.sub(r"[\[\]]", "", x).strip() for x in text.split("|", 1))
        return a, b
    k = text.find("[")
    if k > 0:
        return text[:k].strip(), re.sub(r"[\[\]]", "", text[k:]).strip()
    t = re.sub(r"[\[\]]", "", text).strip()
    ws = t.split()
    if len(ws) < 3:
        return t, ""
    k = min(range(1, len(ws)), key=lambda i: abs(len(" ".join(ws[:i])) - len(" ".join(ws[i:]))))
    return " ".join(ws[:k]), " ".join(ws[k:])


def gameplay_short(ing: Ingest, mo: Moment, intro: str, outro: str, title: str, music: str, facecam: bool = True,
                   game_audio: bool = False, shots: bool = False) -> str:
    """Gameplay-first Short (9:16): the 10-20 s of the moment's window with the most on-screen action (motion.py:
    game band only, dark/blurred/frozen frames score 0), cut into 1.5-2.3 s beats on the music's beat, over a
    royalty-free music bed. Our hook (`intro`) pops in big over the game for the first two beats, our take
    (`outro`) on the last. facecam=True (default, owner's choice A 2026-12-12) keeps the webcam on top; facecam=False
    frames the game area only (+gamebox: no webcam, no chat) with the text above it.
    Streamers talk in menus and pauses, so speech-ranked picks showed pause screens (2026-12-12); this one never
    looks at the transcript. game_audio=False (default) plays the music only: in-game radio is licensed music and
    draws Content ID claims. game_audio=True keeps the stream sound under the bed (the bed ducks under speech)
    and burns word captions, which a facecam stack puts on the cam/game seam (captions.FACECAM_POP_SLOTS).
    shots=True: 2-4 separate moments of the whole a..b window (motion.shots: real jumps, first cut by ~2.6 s, one
    camera per shot) instead of one 10-20 s take cut into beats; GTA hits cut 8.9/min vs 4.8 (market 2026-12-12)."""
    from . import motion

    by_id = ing.media_by_id()
    # a window with no talk (the best gameplay often has none) is ingested as b-roll: b_<id> instead of v_<id>
    mid = next((m for m in (mo.media, re.sub(r"^v_", "b_", mo.media), re.sub(r"^b_", "v_", mo.media)) if m in by_id), None)
    if mid is None:
        raise KeyError(f"{mo.media}: not ingested (ct ingest in1)")
    mo = Moment(**{**mo.__dict__, "media": mid})
    ss = motion.samples(by_id[mid].path, mo.a, mo.b)
    if not ss:
        raise ValueError(f"{mo.media} {mo.a:g}-{mo.b:g}: no frames decoded")
    if shots:
        segs = motion.shots(ss, mo.a, mo.b)
        a, b = (segs[0][0], segs[-1][1]) if segs else (mo.a, mo.b)
    else:
        a, b = (mo.a, mo.b) if mo.b - mo.a <= GAME_LEN[1] else motion.best_span(ss, *GAME_LEN)
        segs = motion.segments(ss, a, b)
    if game_audio:  # the stream's voice plays: never cut inside a word (cash_rush cut 5 of 8 edges mid-word, 2026-12-13)
        segs = _snap_to_words(segs, _src_words(ing, mo.media))
    if sum(e - s for s, e in segs) < GAME_LEN[0] - 0.01:
        raise ValueError(f"{mo.media} {a:g}-{b:g}: only {sum(e - s for s, e in segs):.1f}s of live gameplay; widen a..b")
    bright = luma(ing, Moment(mo.media, a, b, a, mo.label)) < DARK
    h1, h2 = _hook_lines(intro)
    def action(seg):
        sc = [x.score for x in ss if seg[0] <= x.t < seg[1]]
        return sum(sc) / len(sc) if sc else 0.0
    top = max(range(len(segs)), key=lambda k: action(segs[k]))
    durs = [e - s for s, e in segs]
    hook_rows = _span(durs, _card_need(f"{h1} {h2}"), from_end=False, least=1 if shots else 2, room=len(durs) - 1)
    take_rows = _span(durs, _card_need(outro), from_end=True, least=1, room=len(durs) - len(hook_rows))
    rows, prev = [], ""
    low = " low" if facecam else ""  # facecam: text sits on the game band, under the seam; gamebox: above the box
    seed = zlib.crc32(f"{mo.media}|{mo.a:g}|{title}".encode())
    pick = lambda pool, k: pool[(seed >> (5 * k)) % len(pool)]  # noqa: E731 (one seed, independent slots)
    for k, (s, e) in enumerate(segs):
        d = e - s
        opts = [c for c in GAME_CAMS if c != prev]
        cam = "punch_115" if k == top and prev != "punch_115" else opts[int(s * 7.3) % len(opts)]
        if shots:  # chase-cam shots look alike across a jump: tight/wide alternation makes every cut read (bench 2026-12-12)
            cam = (pick(GP_WIDE, 0), pick(GP_TIGHT, 1))[k % 2]  # wide first: a card over a punch crowds the frame (W105)
        mg, sfx = "_", "_"
        if k in hook_rows:
            mg, sfx = (f'hook_pop:"{_q(h1)}|{_q(h2)}|{low.strip()}"', pick(GP_HOOK_SFX, 2) if shots else "whoosh_fast") if k == 0 else (f'hook_pop:"{_q(h1)}|{_q(h2)}|hold{low}"', "_")
        elif k in take_rows and len(segs) > 2:
            first = k == min(take_rows)
            mg, sfx = (f'hook_pop:"{_q(_plain(outro))}||{low.strip()}"', pick(GP_TAKE_SFX, 3) if shots else "pop_soft") if first else (f'hook_pop:"{_q(_plain(outro))}||hold{low}"', "_")
        if shots and mg != "_" and cam in GP_TIGHT:  # a card over a punch crowds the frame (W105); the cut still shows because
            cam = next(c for c in (pick(GP_CARD_CAM, 4), *GP_CARD_CAM) if c != prev)  # shots differ (motion.DISTINCT)
        if shots and cam == prev:  # a wide pick equal to the card framing before it
            cam = next(c for c in GP_WIDE + GP_CARD_CAM if c != prev)
        prev = cam
        mods = ("+facecam" if facecam else "+gamebox") + ("+bright" if bright else "")
        vis = f"{mo.media}@{fmt_time(s)}" + (f"|quote:{d:.2f}" if game_audio else "")
        cut = pick(GP_JUMP_CUT, 5) if shots and k == top and k > 0 and len(segs) >= 5 else "hard"  # W103: <= 30 % effect cuts
        rows.append(f"  _~{d:.2f},{vis},{cam}{mods},{cut},{mg},{sfx}")
    rows = _act_rows(rows, mo.acts, [])  # editor-written action captions (spec beat `acts`), as in story Shorts
    head = ["v: 1", f"title: {json.dumps(title, ensure_ascii=False)}", "mode: variety-streamer", "rig: streamer_comedy",
            'aspect: "9:16"', "fps: 60", "pace: tight", "guard: off", f"burn_subs: {'pop' if game_audio else 'none'}",
            f"bgm: {music}|duck={'carve' if game_audio else 'off'}|snap=beat",
            "bench: market_gta_gtagrandtheft_hits"]  # lint pace + QA B1 against GTA hits, not streamer-clip pace
    return "\n".join(head + [f"shots[{len(rows)}]{{at,vis,cam,cut,mg,sfx}}:"] + rows) + "\n"


def _merge_tail(rows: list[str], min_d: float = 1.4) -> list[str]:
    """A last beat too short to read a card on, which simply continues the beat before it, joins that beat."""
    if len(rows) < 2 or not all(r.lstrip().startswith("@") for r in rows[-2:]):
        return rows  # a held still or a card before the tail (the silence before a punch) is not a beat to join
    def parts(r):
        head, rest = r.strip().split("~", 1)
        _, media, t = head.split("@", 2)
        return media, parse_time(t), float(rest.split(",")[0])
    (pm, pt, pd), (lm, lt, ld) = parts(rows[-2]), parts(rows[-1])
    if ld >= min_d or pm != lm or abs(pt + pd - lt) > 0.05:
        return rows
    c = rows[-2].split(",")
    c[0] = c[0].rsplit("~", 1)[0] + f"~{pd + ld:.2f}"
    return rows[:-2] + [",".join(c)]


def gold_long(ing: Ingest, moments: list[Moment], title: str, hook: str, kicker: str, next_up: str) -> tuple[str, list[str]]:
    """Top-N countdown: cold open (the top 3 punchlines, 1 s each) under the hook title, then #N..#1, each with a
    chapter pill, a lower third for context, jump-cut line beats, the silence + punch, and an instant replay."""
    cams = ["push_face", "static", "punch_face", "drift", "punch_115", "push_slow"]
    rows = []
    for k, mo in enumerate(reversed(moments[-3:])):  # #3, #2, #1 teasers... shown best last
        mg = f'hook_pop:"{_q(hook)}|{_q(kicker)}"' if k == 0 else "_"
        rows.append(f"  @{mo.media}@{fmt_time(mo.punch)}~1.10,line,punch_face+shake_hit,{'hard' if k == 0 else 'shake_flash'},{mg},{'_' if k else 'whoosh_fast'}")
    n = len(moments)
    for i, mo in enumerate(moments):
        rank = n - i
        pill = f'hook_pop:"#{rank}|{_q(mo.label)}"'
        lt = f'lower_third:"{_q(mo.who)}"' if mo.who else "_"
        intro = "zoom_spin" if i == 0 else "whip_r" if rank <= 3 else ("slide_up", "whip_l", "trailer_zoom", "slide_up", "whip_r")[(rank * 7 + len(mo.label)) % 5]
        rows += _mo_rows(ing, mo, beat=(1.4, 3.2), cams=cams, first_mg=pill, first_cut=intro,
                         first_sfx="whoosh_fast", second_mg=lt, replay=True, bright=luma(ing, mo) < DARK)
    rows.append(f'  _~4.00,{moments[-1].media}@{fmt_time(moments[-1].b)}|quote:4.00,push_slow,dissolve,cta_minimal:"{_q(next_up)}",_')
    text = "\n".join(_head(title, "16:9", ing, "ref_streamer") + [f"shots[{len(rows)}]{{at,vis,cam,cut,mg,sfx}}:"] + rows) + "\n"
    return text, [f"#{n - i} {m.label}" for i, m in enumerate(moments)]


def _room_lead(ing: Ingest, media: str, a: float, d: float, b: float | None = None) -> float:
    """Start of the d seconds of room sound a card plays over before a scene. When nobody talks in the d seconds just
    before `a` (a hush before the line: QA R4 dead air), take the d seconds ending on the last thing said instead.
    A scene starting under d seconds in has no room before it: the d seconds after its end `b` play instead (taking
    0..d would replay the scene's own opening, QA W116)."""
    if a < d and b is not None:
        return b
    lead = max(0.0, a - d)
    said = [s.end for s in ing.sentences if s.src == media and a - 60 < s.end <= a + 0.05]
    if said and max(said) <= lead:
        lead = max(0.0, max(said) - d)
    return lead


def story_long(ing: Ingest, chapters: list[dict], title: str, end_line: str, hook: str = "", end_kicker: str = "SUBSCRIBE",
               cast: dict | None = None) -> str:
    """Storyline compilation (long, 16:9): per chapter a 2.6 s story card (our own words, over a still of its first
    moment), then its moments as jump-cut line beats with tag captions. A moment may carry `note`, our commentary,
    shown as a story card over its first beat. Built for the reused-content rule: a storyline plus commentary."""
    cams = ["push_face", "static", "punch_face", "drift", "punch_115", "push_slow"]
    rows, named = [], set()
    teasers = [m for ch in chapters for m in ch["moments"] if m.get("tease")]
    for k, m in enumerate(teasers):  # cold open: the best punchlines, 1.2 s each, before the story starts
        mg = f'story_card:"|{_q(hook)}"' if k == 0 else "_"
        rows.append(f'  @{m["media"]}@{fmt_time(max(m["a"], m["punch"] - 0.5))}~1.20,line,punch_face,hard,{mg},{"whoosh_fast" if k == 0 else "_"}')
    for ci, ch in enumerate(chapters):
        first = ch["moments"][0]
        card = f'story_card:"{_q(ch["kicker"])}|{_q(ch["line"])}"'
        cut = ("zoom_in", "whip_r", "dip_white", "whip_l", "smash")[ci % 5]  # varied by chapter, never one fixed cycle
        lead = _room_lead(ing, first["media"], first["a"], 2.6, first["b"])
        rows.append(f'  _~2.60,{first["media"]}@{fmt_time(lead)}|quote:2.60,push_slow,{cut},{card},whoosh_fast')
        for m in ch["moments"]:
            mo = Moment(**{k: m[k] for k in ("media", "a", "b", "punch", "label", "stamp", "who", "punch_word") if k in m})
            note = f'story_card:"|{_q(m["note"])}"' if m.get("note") else "_"
            mrows = _mo_rows(ing, mo, beat=(1.4, 3.2), cams=cams, first_mg=note, bright=luma(ing, mo) < DARK)
            big = mo.stamp.rstrip().endswith("!") or m.get("tease")  # "HOW?!" or a cold-open moment
            if not big:  # the shake is for a big reaction; a labelled or quiet punchline lands on a plain smash cut
                mrows = [r.replace(",shake_flash,", ",smash,").replace("+shake_hit", "") for r in mrows]
            mrows = _name_tag(mrows, m.get("who"), cast or {}, named)
            if m.get("wide"):  # captions would sit on a face pushed in close (QA C5): keep the framing wide
                mrows = [re.sub(r",(punch_face|push_face|punch_1[13]\d)(?=[,+])", ",static", r) for r in mrows]
            rows += mrows
    # the end card rides the last live beat: a card past the moment's end can land on silence where the stream stops
    rows = _merge_tail(rows, min_d=2.5)
    c = rows[-1].split(",")
    c[4] = f'story_card:"{_q(end_kicker)}|{_q(end_line)}"'
    rows[-1] = ",".join(c)
    head = _head(title, "16:9", ing, "ref_streamer")
    head = [h if not h.startswith("burn_subs") else "burn_subs: tag" for h in head]
    return "\n".join(head + [f"shots[{len(rows)}]{{at,vis,cam,cut,mg,sfx}}:"] + rows) + "\n"



def _name_tag(rows: list[str], who: str | None, cast: dict, named: set) -> list[str]:
    """A lower third the first time a crew member is on screen (Kanvis' nameplate lens: a viewer new to the crew
    learns who is who). Only for a `who` the spec's `cast` names (name -> role, checked by a person: a wrong name
    is a claim we cannot back), on the first row of the moment without a card; once per person per video."""
    key = (who or "").strip().lower()
    entry = next((v for k, v in cast.items() if k.lower() == key), None) if key else None
    if entry is None or key in named:
        return rows
    for k, r in enumerate(rows):
        c = r.split(",")
        if c[4] in ("_", ""):
            c[4] = f'lower_third:"{_q(next(n for n in cast if n.lower() == key))}|{_q(entry)}"'
            named.add(key)
            return rows[:k] + [",".join(c)] + rows[k + 1:]
    return rows

def load_spec(path: Path) -> dict:
    """top10.json: title, hook, kicker, next, pad [before, after] (long video only), moments[], short{pick,title,hook}."""
    d = json.loads(Path(path).read_text())
    d["moments"] = [Moment(**m) for m in d["moments"]]
    return d


def padded(mo: Moment, pad: list[float]) -> Moment:
    return Moment(**{**mo.__dict__, "a": max(0.0, mo.a - pad[0]), "b": mo.b + pad[1]})


def pad_all(moments: list[Moment], pad: list[float]) -> list[Moment]:
    """Pad every window for context, but never into another moment of the same stream: the overlap is split at
    the midpoint between the two original windows (no footage shown twice outside the replay)."""
    out = [padded(m, pad) for m in moments]
    for i, m in enumerate(moments):
        for j, o in enumerate(moments):
            if i != j and m.media == o.media and m.b <= o.a and out[i].b > out[j].a:
                mid = (m.b + o.a) / 2
                out[i].b, out[j].a = min(out[i].b, mid), max(out[j].a, mid)
    return out
