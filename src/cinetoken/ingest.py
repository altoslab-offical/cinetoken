"""`ct ingest`: zero-token local analysis of a media folder.

speech  : faster-whisper word timestamps -> sentence units (s001...), or an
          `<audio>.align.json` sidecar (written by `ct voice`) that already knows them
silence : Silero VAD (bundled with faster-whisper, ONNX; no torch) -> speech ratio
picture : PySceneDetect AdaptiveDetector -> scene in-points (b-roll, films)
bars    : ffmpeg cropdetect -> burnt-in letter/pillarbox removed before framing
films   : files under a `film/` folder (or a sidecar saying kind: film) also get their
          dialogue transcribed with timestamps, so `ct find` can locate a line
rights  : `<file>.rights.toon` sidecar (written by `ct fetch`) -> rights + source URL
Results are cached per file fingerprint, so re-running after adding one clip only
analyses that clip.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from pathlib import Path

from . import ffmpeg
from .model import Ingest, Media, Sentence, Word

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mts"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".aiff", ".aif"}

TALK_VIDEO_SPEECH = 0.30  # share of duration with speech for a video to count as a talk source
TALK_AUDIO_SPEECH = 0.50

SENT_END = "。！？!?…"
CLAUSE_END = "，,、；;：:"
ZH_TW_PROMPT = "以下是繁體中文的逐字稿，包含標點符號。"

Log = Callable[[str], None]


def fingerprint(p: Path) -> str:
    st = p.stat()
    return f"{st.st_size}:{st.st_mtime_ns}"


_STOP = {"the", "of", "a", "an", "and", "in", "on", "to", "vo", "v", "b", "f", "img", "m"}


def _slug(stem: str) -> str:
    """Short, readable ids: agents write them in every row, so every char is a token."""
    s = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode().lower()
    words = [w for w in re.split(r"[^a-z0-9]+", s) if w and w not in _STOP and not re.fullmatch(r"(19|20)\d\d|\d{3,4}p", w)]
    out = ""
    for w in words:
        if len(out) + len(w) + (1 if out else 0) > 18:
            break
        out = f"{out}_{w}" if out else w
    return out or (words[0][:18] if words else "")


def _is_cjk(text: str) -> bool:
    return any("㐀" <= ch <= "鿿" or "぀" <= ch <= "ヿ" or "가" <= ch <= "힯" for ch in text)


def speech_ratio(path: Path, dur: float) -> float:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    if dur <= 0:
        return 0.0
    probe_s = min(dur, 600.0)
    audio = ffmpeg.decode_audio(path, sr=16000, mono=True, dur=probe_s)
    if audio.size == 0:
        return 0.0
    ts = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=300, speech_pad_ms=100))
    return min(1.0, sum(t["end"] - t["start"] for t in ts) / 16000 / probe_s)


def split_sentences(words: list[Word], *, max_s: float = 7.0) -> list[list[Word]]:
    """Group word timestamps into short, editable sentence units."""
    out: list[list[Word]] = []
    cur: list[Word] = []
    for i, w in enumerate(words):
        cur.append(w)
        dur = cur[-1].end - cur[0].start
        nxt = words[i + 1] if i + 1 < len(words) else None
        gap = (nxt.start - w.end) if nxt else 99.0
        tail = w.w.strip()[-1:] if w.w.strip() else ""
        brk = (
            (tail in SENT_END and dur >= 0.8)
            or (tail in CLAUSE_END and dur >= 3.0)
            or (gap >= 0.35 and dur >= 0.6)
            or dur >= max_s
            or nxt is None
        )
        if brk:
            out.append(cur)
            cur = []
    return out


def spread_words(text: str, start: float, end: float) -> list[Word]:
    """A segment's words timed evenly across it: the fallback when word alignment fails."""
    toks = text.split() if not _is_cjk(text) else list(text.replace(" ", ""))
    if not toks:
        return []
    step = (end - start) / len(toks)
    return [Word(w=(" " + t) if not _is_cjk(t) else t, start=round(start + k * step, 3), end=round(start + (k + 1) * step, 3))
            for k, t in enumerate(toks)]


def transcribe(path: Path, model_name: str, language: str | None, log: Log) -> list[tuple[float, float, str, list[Word]]]:
    from faster_whisper import WhisperModel

    log(f"  transcribing {path.name} with {model_name} (first run downloads the model)")
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    prompt = ZH_TW_PROMPT if language in ("zh", "zh-tw", "zh-TW") else None
    # Decode with our ffmpeg, not faster-whisper's PyAV path: PyAV releases have broken
    # its decode_audio() (unexpected `metadata_errors` kwarg with faster-whisper 1.2.1).
    audio = ffmpeg.decode_audio(path, sr=16000, mono=True)
    def run(word_ts: bool):
        return model.transcribe(
            audio,
            language="zh" if language and language.lower().startswith("zh") else language,
            word_timestamps=word_ts,
            vad_filter=True,
            initial_prompt=prompt,
            beam_size=5,
            condition_on_previous_text=False,  # reduces runaway repetition on long files
        )

    segments, info = run(True)
    try:
        words = [Word(w=w.word, start=round(w.start, 3), end=round(w.end, 3))
                 for seg in segments for w in (seg.words or []) if w.word.strip()]
    except IndexError:  # faster-whisper find_alignment on an empty alignment (seen on GTA stream audio, 2026-12-12)
        log("  word alignment failed; words spread evenly over each segment")
        segments, info = run(False)
        words = [w for seg in segments for w in spread_words(seg.text, seg.start, seg.end)]
    log(f"  {len(words)} words, language={info.language}")
    sents = []
    for grp in split_sentences(words):
        joiner = "" if _is_cjk("".join(x.w for x in grp)) else " "
        text = joiner.join(x.w.strip() for x in grp).strip()
        sents.append((grp[0].start, grp[-1].end, text, grp))
    return sents


_SCENE_SCRIPT = """
import json, sys
from scenedetect import AdaptiveDetector, detect
s = detect(sys.argv[1], AdaptiveDetector(), show_progress=False)
print(json.dumps([[round(a.get_seconds(), 3), round(b.get_seconds(), 3)] for a, b in s]))
"""


def detect_scenes(path: Path, dur: float) -> list[tuple[float, float]]:
    """Scene cuts, run in a child process.

    PyAV (faster-whisper) and OpenCV (PySceneDetect) both bundle libavdevice; loading
    both into one process makes the ObjC runtime warn about duplicate classes and
    possible crashes, so OpenCV never shares a process with PyAV.
    """
    if dur < 4.0:
        return [(0.0, dur)]
    import json
    import subprocess
    import sys

    p = subprocess.run([sys.executable, "-I", "-c", _SCENE_SCRIPT, str(path)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if p.returncode != 0:
        raise RuntimeError(f"scene detection failed for {path.name}: {p.stderr.strip()[-200:]}")
    out = [(a, b) for a, b in json.loads(p.stdout.strip().splitlines()[-1])]
    return out or [(0.0, dur)]


def sidecar(p: Path, suffix: str) -> Path:
    return p.with_name(p.name + suffix)


def read_rights(p: Path) -> dict:
    sc = sidecar(p, ".rights.toon")
    if not sc.exists():
        return {}
    import toon_format

    doc = toon_format.decode(sc.read_text())
    return doc if isinstance(doc, dict) else {}


def detect_bars(path: Path, dur: float) -> str:
    """Burnt-in black bars -> 'w:h:x:y' of the active picture, '' if none."""
    import collections
    import subprocess

    votes: collections.Counter = collections.Counter()
    for frac in (0.12, 0.3, 0.5, 0.7, 0.88):
        p = subprocess.run([ffmpeg._bin("ffmpeg"), "-nostdin", "-hide_banner", "-ss", f"{dur * frac:.2f}", "-i", str(path), "-t", "2",
                            "-vf", "cropdetect=limit=24:round=2:reset=0", "-an", "-f", "null", "-"], capture_output=True, text=True)
        m = re.findall(r"crop=(\d+:\d+:\d+:\d+)", p.stderr)
        if m:
            votes[m[-1]] += 1
    if not votes:
        return ""
    crop = max(votes, key=lambda c: (votes[c], int(c.split(":")[0]) * int(c.split(":")[1])))
    info = ffmpeg.media_info(path)
    w, h = (int(x) for x in crop.split(":")[:2])
    if w >= info["width"] - 8 and h >= info["height"] - 8:
        return ""
    return crop


_FILM_LINES = """
import json, sys, subprocess
import numpy as np
from faster_whisper import WhisperModel
p = subprocess.run(["ffmpeg","-nostdin","-v","error","-i",sys.argv[1],"-vn","-ac","1","-ar","16000","-f","f32le","-"], capture_output=True)
audio = np.frombuffer(p.stdout, dtype=np.float32)
m = WhisperModel(sys.argv[2], device="cpu", compute_type="int8")
segs, info = m.transcribe(audio, language=sys.argv[3] or None, vad_filter=True, beam_size=1, condition_on_previous_text=False)
print(json.dumps([[round(s.start, 2), round(s.end, 2), s.text.strip()] for s in segs]))
"""


def film_lines(path: Path, model: str, language: str | None) -> list[tuple[float, float, str]]:
    """Dialogue with timestamps (segment level), in a child process (PyAV/OpenCV isolation)."""
    import json
    import subprocess
    import sys

    p = subprocess.run([sys.executable, "-I", "-c", _FILM_LINES, str(path), model, language or ""], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if p.returncode != 0:
        raise RuntimeError(f"film transcription failed for {path.name}: {p.stderr.strip()[-200:]}")
    return [(a, b, t) for a, b, t in json.loads(p.stdout.strip().splitlines()[-1]) if t]


def _is_film(p: Path, media_dir: Path, rights: dict) -> bool:
    if rights.get("kind") == "film":
        return True
    return any(part.lower() in ("film", "films", "movie", "movies") for part in p.relative_to(media_dir).parts[:-1])


def ingest(media_dir: Path, previous: Ingest | None, *, model: str = "large-v3-turbo", language: str | None = None,
           film_model: str = "small.en", film_cache: Path | None = None, log: Log = print) -> Ingest:
    """Whisper + analysis hold the machine's heavy-job slot (jobs.heavy) like renders do."""
    from .jobs import heavy, nice

    nice()
    with heavy(f"ingest {media_dir.parent.name}", log=log):
        return _ingest(media_dir, previous, model=model, language=language, film_model=film_model, film_cache=film_cache, log=log)


def _ingest(media_dir: Path, previous: Ingest | None, *, model: str, language: str | None,
            film_model: str, film_cache: Path | None, log: Log) -> Ingest:
    files = sorted(p for p in media_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXT | IMAGE_EXT | AUDIO_EXT and not p.name.startswith(".") and ".part" not in p.suffixes)
    if not files:
        raise FileNotFoundError(f"no media files in {media_dir}")
    prev_media = {m.path: m for m in (previous.media if previous else [])}
    prev_sents: dict[str, list[Sentence]] = {}
    for s in previous.sentences if previous else []:
        prev_sents.setdefault(s.src, []).append(s)

    media: list[Media] = []
    talk_sents: list[tuple[Media, list[tuple[float, float, str, list[Word]]]]] = []
    used_ids: set[str] = set()
    counters: dict[str, int] = {}
    for p in files:
        fp = fingerprint(p)
        old = prev_media.get(str(p.resolve()))
        if old and old.fingerprint == fp:
            log(f"cached  {p.name}")
            m = old.model_copy()
            used_ids.add(m.id)
            media.append(m)
            if m.kind == "talk":
                talk_sents.append((m, [(s.start, s.end, s.text, s.words, s.id, s.cue) for s in prev_sents.get(old.id, [])]))
            continue
        log(f"analyse {p.name}")
        info = ffmpeg.media_info(p)
        ext = p.suffix.lower()
        rights = read_rights(p)
        align = sidecar(p, ".align.json")
        if info["is_image"] or ext in IMAGE_EXT:
            kind, prefix = "image", "img"
            ratio = 0.0
        elif info["has_video"] and _is_film(p, media_dir, rights):
            kind, prefix, ratio = "film", "f", 0.0
        elif not info["has_video"] and align.exists():
            kind, prefix, ratio = "talk", "vo", 1.0
        elif not info["has_video"]:
            ratio = speech_ratio(p, info["dur"]) if info["has_audio"] else 0.0
            kind, prefix = ("talk", "vo") if ratio >= TALK_AUDIO_SPEECH else ("music", "m")
        else:
            ratio = speech_ratio(p, info["dur"]) if info["has_audio"] else 0.0
            kind, prefix = ("talk", "v") if ratio >= TALK_VIDEO_SPEECH else ("broll", "b")
        slug = re.sub(r"[^a-z0-9_]", "", str(rights.get("id", ""))) or _slug(p.stem)
        if not slug:
            counters[prefix] = counters.get(prefix, 0) + 1
            slug = f"{counters[prefix]:02d}"
        mid = f"{prefix}_{slug}"
        n = 2
        while mid in used_ids:
            mid, n = f"{prefix}_{slug}{n}", n + 1
        used_ids.add(mid)
        m = Media(
            id=mid,
            kind=kind,  # type: ignore[arg-type]
            path=str(p.resolve()),
            fingerprint=fp,
            dur=info["dur"],
            has_video=info["has_video"],
            has_audio=info["has_audio"],
            width=info["width"],
            height=info["height"],
            fps=info["fps"],
            color_space=info["color_space"],
            speech_ratio=round(ratio, 3),
            rights=str(rights.get("rights", "")),
            source=str(rights.get("source", "")),
        )
        if kind in ("broll", "film"):
            m.crop = detect_bars(p, m.dur)
            if m.crop:
                log(f"  black bars: active picture {m.crop}")
        cached_film = (film_cache / f"{fp.replace(':', '_')}.json") if film_cache else None
        if kind == "film" and cached_film and cached_film.exists():
            import json

            d = json.loads(cached_film.read_text())
            m.scenes = [tuple(x) for x in d["scenes"]]
            m.lines = [tuple(x) for x in d["lines"]]
            log(f"  film analysis cached: {len(m.scenes)} scenes, {len(m.lines)} lines")
        elif kind == "film":
            log(f"  scenes + dialogue for {p.name} (a feature film takes ~10-15 min on CPU)")
            m.scenes = detect_scenes(p, m.dur)
            m.lines = film_lines(p, film_model, "en" if film_model.endswith(".en") else language)
            if cached_film:
                import json

                cached_film.parent.mkdir(parents=True, exist_ok=True)
                cached_film.write_text(json.dumps({"scenes": m.scenes, "lines": m.lines}))
        elif kind == "broll":
            m.scenes = detect_scenes(p, m.dur)
        if kind == "talk" and align.exists():
            import json

            d = json.loads(align.read_text())
            talk_sents.append((m, [(x["start"], x["end"], x["text"], [], x["id"], x.get("cue", "")) for x in d["sentences"]]))  # type: ignore[arg-type]
            log(f"  {len(d['sentences'])} sentences from {align.name} (no transcription needed)")
        elif kind == "talk":
            talk_sents.append((m, transcribe(p, model, language, log)))
        media.append(m)

    sentences: list[Sentence] = []
    taken: set[str] = {row[4] for _, sents in talk_sents for row in sents if len(row) > 4}
    n = 0
    for m, sents in talk_sents:
        for row in sents:
            start, end, text, words = row[:4]
            if len(row) > 4:
                sid = row[4]
            else:
                n += 1
                while f"s{n:03d}" in taken:
                    n += 1
                sid = f"s{n:03d}"
            sentences.append(Sentence(id=sid, src=m.id, start=start, end=end, text=text, words=words, cue=row[5] if len(row) > 5 else ""))
    return Ingest(media=media, sentences=sentences)
