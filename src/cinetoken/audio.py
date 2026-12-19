"""Audio master: one continuous track for the whole timeline (never segmented).

Buses
  voice : talk ranges spliced sample-accurately (numpy), 6 ms raised-cosine fades at
          every non-continuous join; then high-pass, de-ess, compress, presence EQ
  fx    : SFX placed by *anchor* (a whoosh's RMS peak, a hit's onset lands exactly on
          the picture event), film "quote" clips, per-shot ambience, room tone
  bed   : BGM (a file or a synthesized library bed) looped to length; its 300 Hz-3 kHz
          band is ducked by voice + quotes (band-split sidechain), lows/highs stay;
          smash / riser_vacuum blackouts are gain automation on bed + ambience
master  measured loudness -> gain -> 4x-oversampled limiter -> -14 LUFS, <= -1 dBTP

SFX variation: round-robin over the category's variants with ±3 % pitch and ±1 dB,
deterministic per (row, sfx). This is ordinary sound design (it avoids the
"machine-gun" repetition of one sample), not an attempt to defeat any detector.
"""

from __future__ import annotations

import hashlib
import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import ffmpeg
from .model import Bgm, Edit, Ingest
from .rigs import get_rig
from .timeline import Timeline

SR = 48000
FADE_S = 0.006
TARGET_LUFS = -14.0
LIMIT_DBFS = -1.7  # first-pass sample-peak ceiling at 4x oversampling
TP_MAX = -1.0  # delivered true peak, measured on the AAC the viewer gets
AAC_ARGS = ["-c:a", "aac", "-b:a", "320k", "-ar", "48000"]

SFX_GAIN_DB = {
    "whoosh_fast": -15, "whoosh_heavy": -14, "hit_sub": -9, "braam": -11, "riser_short": -16, "riser_vacuum": -15,
    "sub_drop": -11, "pop_soft": -17, "ui_click": -20, "shutter": -15, "tick_clock": -23, "foley_paper": -17,
    "glitch_zap": -19, "amb_drone": -25, "amb_rain": -25,
}
LOOPED = {"amb_drone", "amb_rain", "tick_clock"}
# meme / comedy sounds play at the streamer's own level (they were -16 dB, about 10 dB under the voice)
MEME_GAIN_DB = -8
SFX_GAIN_DB.update({"crowd_laugh": -11, "crowd_ooh": -10, "crickets": -14, "applause": -12, "sparkle": -12, "harp_heaven": -12, "siren": -12, "alarm_nuke": -12,
                    "drumroll": -12, "bass_boost": -9, "explosion": -9, "gong": -10, "deep_bong": -9})
QUOTE_RMS_DB = -21.0


def _fade(n: int) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))).astype(np.float32)


def build_voice(tl: Timeline, ingest: Ingest) -> np.ndarray:
    media = ingest.media_by_id()
    total = round(tl.total_frames / tl.fps * SR)
    out = np.zeros(total, dtype=np.float32)
    cache: dict[str, np.ndarray] = {}
    fl = max(2, round(FADE_S * SR))
    ramp = _fade(fl)
    rs = tl.voice
    for i, r in enumerate(rs):
        a, b = round(r.tl_start * SR), min(round(r.tl_end * SR), total)
        if r.src is None or b <= a:
            continue
        if r.src not in cache:
            cache[r.src] = ffmpeg.decode_audio(media[r.src].path, sr=SR, mono=True)
        src = cache[r.src]
        s0 = round(r.src_in * SR)
        chunk = np.zeros(b - a, dtype=np.float32)
        avail = src[max(0, s0) : max(0, s0) + (b - a)]
        chunk[: avail.size] = avail
        prev_cont = i > 0 and rs[i - 1].src == r.src and abs(rs[i - 1].src_out - r.src_in) < 1e-4
        next_cont = i + 1 < len(rs) and rs[i + 1].src == r.src and abs(r.src_out - rs[i + 1].src_in) < 1e-4
        k = min(fl, chunk.size // 2)
        if not prev_cont and k:
            chunk[:k] *= ramp[:k]
        if not next_cont and k:
            chunk[-k:] *= ramp[:k][::-1]
        out[a:b] = chunk
    return out


# ---------------------------------------------------------------- fx bus

@dataclass
class SfxEvent:
    row: int
    name: str
    sample: str  # registry id
    file: str
    start: float  # timeline seconds where the sample's first sample plays
    length: float  # seconds to play (looped samples)
    gain_db: float
    rate: float  # playback-rate (pitch) factor


def plan_sfx(edit: Edit, tl: Timeline) -> tuple[list[SfxEvent], list[tuple[float, float]]]:
    """Events + blackout windows (bed/ambience muted) from the shots' sfx and cuts."""
    from .assets import registry
    from .project import assets_dir

    reg = registry()["sfx"]
    root = assets_dir()
    bags: dict[str, list[int]] = {}
    events: list[SfxEvent] = []
    mutes: list[tuple[float, float]] = []
    fps = tl.fps
    from .sfxpick import MEME

    punch = {q.row: q.punch for q in tl.quotes if q.punch is not None}
    for i, shot in enumerate(edit.shots):
        a, b = tl.shot_frames[i]
        cut_t, end_t, mid_t = a / fps, b / fps, (a + b) / 2 / fps
        if shot.cut.kind == "smash" and i > 0:
            mutes.append((max(0.0, cut_t - 0.12), cut_t))
        for k, sx in enumerate(shot.sfx):
            variants = reg.get(sx.name) or []
            if not variants:
                continue
            rng = np.random.default_rng(zlib.crc32(f"{shot.row}:{sx.name}:{k}".encode()))
            bag = bags.setdefault(sx.name, [])
            if not bag:  # shuffle-bag: every variant once before any repeats
                bag.extend(rng.permutation(len(variants)).tolist())
            v = variants[bag.pop()]
            t_evt = {"cut": cut_t, "mid": mid_t, "end": end_t, "punch": min(punch.get(shot.row, end_t), end_t)}[sx.at]
            rate = 1.0 if sx.name in LOOPED else float(rng.uniform(0.97, 1.03))
            if sx.name in LOOPED:
                start, length = cut_t, end_t - cut_t
            else:
                start, length = t_evt - v["anchor_ms"] / 1000 / rate, v["dur_ms"] / 1000 / rate
            events.append(SfxEvent(shot.row, sx.name, v["id"], str(root / v["file"]), start, length,
                                   SFX_GAIN_DB.get(sx.name, MEME_GAIN_DB if sx.name in MEME else -16) + float(rng.uniform(-1, 1)), rate))
            if sx.name == "riser_vacuum":
                mutes.append((max(0.0, end_t - 0.35), end_t))
    return events, mutes


VOICE_OVER_DB = 12.0  # target: voice over game while someone talks (market GTA hits: median 16.6, weakest 4)
VOICE_MAX_CUT_DB = 16.0  # the game stays audible
VOICE_BLEED_DB = 18.0  # a "voice" this far under the rest is separation residue, not speech
BED_REF_DB = -14.0  # the rigs' bed gains assume a track at this RMS; loud masters (-6) sat 3 dB under the voice
_ENV = 0.05  # seconds per envelope step


def _env_steps(x: np.ndarray, n: int, k: int) -> np.ndarray:
    return 10 * np.log10(np.mean(x[: n * k].astype(np.float64).reshape(k, n) ** 2, 1) + 1e-10)


def voice_forward(voc: np.ndarray, rest: np.ndarray) -> np.ndarray:
    """One played stream clip (mono voice + everything else) remixed so the voice sits VOICE_OVER_DB over the game
    while someone talks; between phrases the game returns to its own level. The voice itself is never touched."""
    n = int(_ENV * SR)
    k = len(voc) // n
    if k < 4:
        return voc + rest
    win = np.ones(9) / 9  # 0.45 s: follow phrases, not syllables (no pumping)
    ev, er = _env_steps(voc, n, k), _env_steps(rest, n, k)
    talk = (ev > max(-50.0, float(ev.max()) - 25.0)) & (ev > er - VOICE_BLEED_DB)
    if not talk.any():
        return voc + rest
    hold = np.convolve(talk, np.ones(7), "same") > 0  # +/- 0.15 s: the drop is in place before the first word
    level = np.interp(np.arange(k), np.flatnonzero(talk), ev[talk])  # the voice's level, bridged over short gaps
    level = np.convolve(np.pad(level, 4, "edge"), win, "valid")
    game = np.convolve(np.pad(er, 4, "edge"), win, "valid")
    cut = np.where(hold, np.clip(level - game - VOICE_OVER_DB, -VOICE_MAX_CUT_DB, 0.0), 0.0)
    cut = np.convolve(np.pad(cut, 1, "edge"), np.ones(3) / 3, "valid")
    g = 10 ** (np.interp(np.arange(len(rest)), (np.arange(k) + 0.5) * n, cut) / 20)
    return voc + rest * g.astype(np.float32)


def bed_trim(x: np.ndarray) -> float:
    """dB to take off a track mastered louder than BED_REF_DB (never a boost), so one bed gain fits every track."""
    rms = 20 * np.log10(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-9) if x.size else BED_REF_DB
    return min(0.0, BED_REF_DB - rms)


def lifts_voice(tl: Timeline, q) -> bool:
    """Streamer Shorts that play the stream's own sound. Lines on |stem:vocals already have no game under them."""
    from . import stems

    return tl.rig == "streamer_comedy" and tl.height > tl.width and q.stem != "vocals" and stems.available()


def build_fx(tl: Timeline, ingest: Ingest, events: list[SfxEvent], mutes: list[tuple[float, float]], room_tone_db: float,
             cache_dir: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """-> (fx bus stereo (n, 2), quote-only mono key contribution (n,))."""
    total = round(tl.total_frames / tl.fps * SR)
    fxb = np.zeros((total, 2), np.float32)
    key = np.zeros(total, np.float32)
    cache: dict[str, np.ndarray] = {}
    amb = np.zeros((total, 2), np.float32)
    for e in events:
        if e.file not in cache:
            cache[e.file] = ffmpeg.decode_audio(e.file, sr=SR, mono=False)
        x = cache[e.file]
        if e.rate != 1.0:
            n_out = int(len(x) / e.rate)
            idx = np.arange(n_out) * e.rate
            x = np.stack([np.interp(idx, np.arange(len(x)), x[:, c]) for c in range(2)], 1).astype(np.float32)
        n = int(round(e.length * SR))
        if e.name in LOOPED:
            reps = int(np.ceil(n / max(1, len(x)))) + 1
            x = np.tile(x, (reps, 1))[:n].copy()
            f = min(int(0.3 * SR), n // 3)
            if f:
                x[:f] *= _fade(f)[:, None]
                x[-f:] *= _fade(f)[::-1][:, None]
        else:
            x = x[:n]
        s0 = int(round(e.start * SR))
        a, b = max(0, s0), min(total, s0 + len(x))
        if b <= a:
            continue
        seg = x[a - s0 : b - s0] * (10 ** (e.gain_db / 20))
        (amb if e.name in LOOPED and e.name != "tick_clock" else fxb)[a:b] += seg
    for a_t, b_t in mutes:  # blackout: ambience follows the bed
        a, b = int(a_t * SR), int(b_t * SR)
        amb[a:b] = 0
    fxb += amb
    media = ingest.media_by_id()
    for q in tl.quotes:
        if q.stem == "vocals" and cache_dir is not None:
            from . import stems

            if not stems.available():
                raise RuntimeError("line beats need the dialogue stem model: uv pip install -e '.[stems]' (demucs + torch), or write |stem:full")
            x = stems.dialogue_line(media[q.media].path, q.src_in, q.dur, cache_dir)
        elif cache_dir is not None and lifts_voice(tl, q):
            from . import stems

            parts = stems.stems(media[q.media].path, q.src_in, q.dur, cache_dir)
            x = voice_forward(parts["vocals"].mean(1), parts["rest"].mean(1))
        else:
            x = ffmpeg.decode_audio(media[q.media].path, sr=SR, mono=True, start=q.src_in, dur=q.dur)
        if x.size == 0:
            continue
        rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) or 1e-6
        x = x * (10 ** (QUOTE_RMS_DB / 20) / rms)
        f = min(int(0.04 * SR), x.size // 3)
        if f:
            x[:f] *= _fade(f)
            x[-f:] *= _fade(f)[::-1]
        s0 = int(round(q.tl_start * SR))
        b = min(total, s0 + x.size)
        fxb[s0:b] += x[: b - s0, None]
        key[s0:b] += x[: b - s0]
    if np.isfinite(room_tone_db):
        rng = np.random.default_rng(7)
        n = rng.standard_normal(total).astype(np.float32)
        spec = np.fft.rfft(n)
        f = np.fft.rfftfreq(total, 1 / SR)
        f[0] = 1
        spec /= np.sqrt(f)
        spec[f < 40] = 0
        rt = np.fft.irfft(spec, total).astype(np.float32)
        rt *= 10 ** (room_tone_db / 20) / (np.std(rt) + 1e-12)
        fxb += rt[:, None]
    return fxb, key


# ---------------------------------------------------------------- mix + master

VOICE_CHAIN = (
    "highpass=f=80,deesser=i=0.35,"
    "acompressor=threshold=0.1:ratio=3:attack=5:release=120:makeup=1.6,"
    "equalizer=f=3500:t=q:w=1.2:g=1.5,aformat=sample_rates=48000:channel_layouts=stereo"
)


DENOISE_CHAIN = "afftdn=nr=14:nf=-32:tn=1"  # phone / room recordings: broadband hiss, fan, hum (tracks the noise floor)


def mix_graph(duration: float, bgm: Bgm | None, rig_name: str, has_bgm_input: bool, mutes: list[tuple[float, float]] | None = None,
              denoise: bool = False, bed_trim_db: float = 0.0) -> str:
    """Inputs: 0 voice (raw), 1 bgm, 2 key (voice + quotes), 3 fx bus."""
    r = get_rig(rig_name)
    voice = f"[0:a]{DENOISE_CHAIN + ',' if denoise else ''}{VOICE_CHAIN}[v]"
    fx = "[3:a]aformat=sample_rates=48000:channel_layouts=stereo[fx]"
    if not has_bgm_input or bgm is None:
        return f"{voice};{fx};[2:a]anullsink;[v][fx]amix=inputs=2:normalize=0:duration=first[out]"
    gain = bgm.gain_db if bgm.gain_db is not None else r.bgm_gain_db + bed_trim_db
    fade_out = min(2.5, duration / 3)
    auto = ""
    if mutes:
        cond = "+".join(f"between(t,{a:.4f},{b:.4f})" for a, b in mutes)
        auto = f",volume='if({cond},0.001,1)':eval=frame"
    bed = (
        f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,atrim=0:{duration:.6f},asetpts=N/SR/TB,"
        f"afade=t=in:d={min(1.5, duration / 3):.3f},afade=t=out:st={duration - fade_out:.6f}:d={fade_out:.3f},volume={gain:.2f}dB{auto}[b0]"
    )
    # floor = (1 - wet) + wet * g, with g the compressor's own gain under speech (~-18 dB
    # with ratio 20 for a voice ~20 dB over threshold) -> solve wet for the target floor.
    g = 10 ** (-18 / 20)
    wet = min(1.0, (1 - 10 ** (-r.carve_db / 20)) / (1 - g))
    sc = f"threshold=0.015:ratio=20:attack=15:release=250:knee=4:mix={wet:.4f}"
    if bgm.duck == "carve":
        duck = (
            f"[b0]acrossover=split=300 3000:order=4th[lo][mid][hi];"
            f"[mid][key]sidechaincompress={sc}[midd];"
            f"[lo][midd][hi]amix=inputs=3:normalize=0[bed]"
        )
    elif bgm.duck == "broad":
        duck = f"[b0][key]sidechaincompress={sc}[bed]"
    else:  # no ducking: the key is unused, and an endless apad into anullsink never lets ffmpeg finish (reproduced 2026-12-12)
        return f"{voice};{fx};[2:a]anullsink;{bed};[b0]anull[bed];[v][bed][fx]amix=inputs=3:normalize=0:duration=first[out]"
    # apad on the key: if the key ends before the bed, sidechaincompress stops pulling the
    # mid band, acrossover blocks and amix spins forever at EOF (reproduced, M1 notes).
    return f"{voice};{fx};[2:a]aformat=sample_rates=48000:channel_layouts=stereo,apad[key];{bed};{duck};[v][bed][fx]amix=inputs=3:normalize=0:duration=first[out]"


def _limit_pass(pre: Path, out: Path, gain: float, ceiling_db: float) -> dict[str, float]:
    """Gain + loudness correction passes under one limiter ceiling."""
    limit = 10 ** (ceiling_db / 20)
    res: dict[str, float] = {}
    for _ in range(3):
        ffmpeg.run(["-i", str(pre), "-af",
                    f"volume={gain:.3f}dB,aresample=192000,alimiter=limit={limit:.4f}:attack=1:release=60:level=0:latency=1,aresample=48000",
                    "-c:a", "pcm_f32le", str(out)])
        res = ffmpeg.loudness(out)
        if not np.isfinite(res["I"]) or abs(res["I"] - TARGET_LUFS) <= 0.3:
            break
        gain += TARGET_LUFS - res["I"]  # limiter ate some level: correction pass
    res["gain_db"] = round(gain, 2)
    return res


def aac_true_peak(wav: Path) -> float:
    """True peak of the AAC encode the render will deliver (AAC overshoots the PCM peak)."""
    probe = wav.with_name(wav.stem + ".tp.m4a")
    try:
        ffmpeg.run(["-i", str(wav), *AAC_ARGS, str(probe)])
        return ffmpeg.loudness(probe)["TP"]
    finally:
        probe.unlink(missing_ok=True)


def master(pre: Path, out: Path) -> dict[str, float]:
    """-14 LUFS with the highest limiter ceiling whose AAC encode still lands <= -1 dBTP.

    Starts at LIMIT_DBFS and lowers the ceiling only by the overshoot actually measured
    on the AAC, so dense mixes are not squashed by a fixed worst-case ceiling.
    """
    meas = ffmpeg.loudness(pre)
    gain = TARGET_LUFS - meas["I"] if np.isfinite(meas["I"]) else 0.0
    ceiling = LIMIT_DBFS
    res: dict[str, float] = {}
    for _ in range(4):
        res = _limit_pass(pre, out, gain, ceiling)
        gain = res["gain_db"]
        tp = aac_true_peak(out)
        res["TP_aac"] = round(tp, 2)
        if not np.isfinite(tp) or tp <= TP_MAX - 0.1:
            break
        ceiling -= (tp - TP_MAX) + 0.2
    res["ceiling_db"] = round(ceiling, 2)
    return res


def bgm_path(bgm: Bgm | None, ingest: Ingest) -> str | None:
    if bgm is None:
        return None
    m = ingest.media_by_id().get(bgm.id)
    if m is not None and m.has_audio:
        return m.path
    from .assets import music_path

    p = music_path(bgm.id)
    return str(p) if p else None


SCORE_XFADE = 2.5  # s, equal-power crossfade centred on the change
SCORE_LUFS = -16.0  # every bed is matched to this before mixing, so a change never jumps in level


def score_changes(edit: Edit, tl: Timeline) -> list[tuple[float, str]]:
    """[(start s, music id)]: the header bgm from 0, then each `score:` entry at its sentence's first shot."""
    if not edit.bgm or not edit.score:
        return []
    from .dsl import sid_num

    first: dict[int, float] = {}
    for i, sh in enumerate(edit.shots):
        n = sid_num(sh.at.first or "") if sh.at.first else None
        if n is not None and n not in first:
            j = i  # a chapter card right before the sentence: the music turns on the card, not 2 s after it
            while j > 0 and edit.shots[j - 1].mg and edit.shots[j - 1].mg.type == "chapter_card":
                j -= 1
            first[n] = tl.shot_frames[j][0] / tl.fps
    out = [(0.0, edit.bgm.id)]
    for sid, mid in edit.score:
        t = first.get(sid_num(sid))
        if t is not None and t > 0:
            out.append((t, mid))
    out.sort()
    return [c for k, c in enumerate(out) if k == 0 or c[1] != out[k - 1][1]]  # same bed twice in a row: no change


def score_bed(changes: list[tuple[float, str]], duration: float, ingest: Ingest, out: Path) -> Path:
    """One stereo bed for the whole cut: each music looped over its span, crossfaded at the changes."""
    n = round(duration * SR)
    bed = np.zeros((n, 2), dtype=np.float32)
    xf = round(SCORE_XFADE * SR)
    cache: dict[str, np.ndarray] = {}
    for k, (t, mid) in enumerate(changes):
        a = max(0, round(t * SR) - (xf // 2 if k else 0))
        b = min(n, round(changes[k + 1][0] * SR) + xf // 2) if k + 1 < len(changes) else n
        if b <= a:
            continue
        if mid not in cache:
            path = bgm_path(Bgm(id=mid), ingest)
            x = ffmpeg.decode_audio(path, sr=SR, mono=False) if path else np.zeros((SR, 2), np.float32)
            if len(changes) > 1 and path and np.abs(x).max() > 0:
                lufs = ffmpeg.loudness(path)["I"]
                if np.isfinite(lufs):
                    x = x * np.float32(10 ** ((SCORE_LUFS - lufs) / 20))
            cache[mid] = x
        src = cache[mid]
        seg = np.tile(src, (int(np.ceil((b - a) / max(1, len(src)))) + 1, 1))[: b - a].copy()
        if k:  # fade in over the crossfade (equal power)
            m = min(xf, len(seg))
            seg[:m] *= np.sin(np.linspace(0, np.pi / 2, m, dtype=np.float32))[:, None]
        if k + 1 < len(changes):
            m = min(xf, len(seg))
            seg[-m:] *= np.cos(np.linspace(0, np.pi / 2, m, dtype=np.float32))[:, None]
        bed[a:b] += seg
    ffmpeg.write_wav(out, bed)
    return out


def audio_key(tl: Timeline, ingest: Ingest, bgm: Bgm | None, rig: str, events: list[SfxEvent], mutes, bgm_file: str | None) -> str:
    fps = {m.id: m.fingerprint for m in ingest.media}
    blob = {
        "v": "aud-v2",
        "ranges": [(r.src, fps.get(r.src or "", ""), round(r.src_in, 6), round(r.src_out, 6)) for r in tl.voice],
        "frames": tl.total_frames, "fps": tl.fps,
        "bgm": bgm.model_dump() if bgm else None, "bgm_file": bgm_file,
        "bgm_fp": Path(bgm_file).stat().st_mtime_ns if bgm_file else None,
        "rig": rig, "chain": VOICE_CHAIN, "lim": LIMIT_DBFS, "master": "aac-tp-v1",
        "events": [(e.sample, round(e.start, 5), round(e.length, 5), round(e.gain_db, 3), round(e.rate, 5)) for e in events],
        "mutes": mutes, "quotes": [(q.media, fps.get(q.media), round(q.src_in, 5), round(q.dur, 5), round(q.tl_start, 5), q.stem, q.line) for q in tl.quotes],
        "stems": "htdemucs+hp90+room0.38/0.12",
        "gains": SFX_GAIN_DB, "qrms": QUOTE_RMS_DB,
    }
    if any(lifts_voice(tl, q) for q in tl.quotes):  # only these mixes get a new key
        blob["voice_forward"] = [VOICE_OVER_DB, VOICE_MAX_CUT_DB, VOICE_BLEED_DB, BED_REF_DB]
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:24]


def render_audio(tl: Timeline, ingest: Ingest, edit: Edit, cache: Path) -> tuple[Path, dict]:
    d = cache / "audio"
    d.mkdir(parents=True, exist_ok=True)
    rig = get_rig(tl.rig)
    events, mutes = plan_sfx(edit, tl)
    bfile = bgm_path(edit.bgm, ingest)
    changes = score_changes(edit, tl)
    if len(changes) > 1:
        files = {m: bgm_path(Bgm(id=m), ingest) for _, m in changes}
        sk = hashlib.sha256(json.dumps([changes, SCORE_LUFS, {m: (f, Path(f).stat().st_mtime_ns if f else 0) for m, f in files.items()},
                                        tl.total_frames, tl.fps, SCORE_XFADE]).encode()).hexdigest()[:16]
        bed = d / f"score-{sk}.wav"
        if not bed.exists():
            score_bed(changes, tl.total_frames / tl.fps, ingest, bed)
        bfile = str(bed)
    key = audio_key(tl, ingest, edit.bgm, tl.rig, events, mutes, bfile)
    final = d / f"{key}.wav"
    meta = d / f"{key}.json"
    if final.exists() and meta.exists():
        return final, json.loads(meta.read_text()) | {"cached": True}
    voice_arr = build_voice(tl, ingest)
    fxb, qkey = build_fx(tl, ingest, events, mutes, rig.room_tone_db, cache)
    paths = {n: d / f"{key}.{n}.wav" for n in ("voice", "key", "fx", "pre")}
    ffmpeg.write_wav(paths["voice"], voice_arr)
    ffmpeg.write_wav(paths["key"], voice_arr + qkey)
    ffmpeg.write_wav(paths["fx"], fxb)
    duration = tl.total_frames / tl.fps
    args = ["-i", str(paths["voice"])]
    args += ["-stream_loop", "-1", "-i", bfile] if bfile else ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
    args += ["-i", str(paths["key"]), "-i", str(paths["fx"])]
    trim = 0.0
    if bfile and any(lifts_voice(tl, q) for q in tl.quotes):
        trim = bed_trim(ffmpeg.decode_audio(bfile, sr=SR, mono=True, start=0, dur=duration))
    graph = mix_graph(duration, edit.bgm, tl.rig, bfile is not None, mutes, denoise=edit.denoise, bed_trim_db=trim)
    if not bfile:
        graph = graph.replace("[2:a]anullsink;", "[2:a]anullsink;[1:a]anullsink;")
    ffmpeg.run([*args, "-filter_complex", graph, "-map", "[out]", "-t", f"{duration:.6f}", "-c:a", "pcm_f32le", "-ar", str(SR), str(paths["pre"])], timeout=180 + duration * 2)
    res = master(paths["pre"], final)
    for p in paths.values():
        p.unlink(missing_ok=True)
    res |= {"sfx": len(events), "quotes": len(tl.quotes), "bgm": Path(bfile).stem if bfile else None}
    meta.write_text(json.dumps(res))
    return final, res | {"cached": False}
