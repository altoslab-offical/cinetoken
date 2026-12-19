"""Data models shared by ingest, the CineDSL front-end and the compiler.

Two families:
- Ingest*  : what `ct ingest` learned about the media folder (full precision, JSON on disk).
- Edit/Shot: the CineDSL program after parsing (the IR the compiler consumes).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MediaKind = Literal["talk", "broll", "image", "music", "film"]


class Word(BaseModel):
    w: str
    start: float
    end: float


class Sentence(BaseModel):
    id: str  # s001
    src: str  # media id of the talk source
    start: float  # seconds in source (first word start)
    end: float  # seconds in source (last word end)
    text: str
    words: list[Word] = Field(default_factory=list)
    cue: str = ""  # script stage direction, e.g. "still: close-up hand"

    @property
    def dur(self) -> float:
        return self.end - self.start


class Media(BaseModel):
    id: str
    kind: MediaKind
    path: str  # absolute
    fingerprint: str  # size:mtime_ns, invalidates caches when the file changes
    dur: float
    has_video: bool
    has_audio: bool
    width: int = 0
    height: int = 0
    fps: float = 0.0
    color_space: str = ""  # ffprobe color_space; "" when untagged
    speech_ratio: float = 0.0
    scenes: list[tuple[float, float]] = Field(default_factory=list)
    crop: str = ""  # active picture w:h:x:y when the file has burnt-in black bars
    rights: str = ""  # public_domain | cc0 | owned | licensed | fair_use ("" = unknown -> treated as fair_use)
    source: str = ""  # provenance URL written by `ct fetch`
    lines: list[tuple[float, float, str]] = Field(default_factory=list)  # film dialogue (start, end, text)


def active_aspect(m: "Media") -> float:
    if m.crop:
        w, h = (int(x) for x in m.crop.split(":")[:2])
        return w / h
    return m.width / m.height if m.height else 16 / 9


class Ingest(BaseModel):
    version: int = 1
    media: list[Media] = Field(default_factory=list)
    sentences: list[Sentence] = Field(default_factory=list)

    def media_by_id(self) -> dict[str, Media]:
        return {m.id: m for m in self.media}

    def sentence_index(self) -> dict[str, int]:
        return {s.id: i for i, s in enumerate(self.sentences)}


# ---------------------------------------------------------------- CineDSL IR

AnchorKind = Literal["talk", "gap", "beat"]


class Anchor(BaseModel):
    kind: AnchorKind
    first: str | None = None  # s005 / b12
    last: str | None = None  # s006 / b16 (== first for single)
    seconds: float | None = None  # for gap anchors (_~4)
    part: int | None = None  # s01:2/3 -> part 2 of sentence s01 split in 3 at word pauses
    parts: int | None = None
    line_media: str | None = None  # @f_film@44:03.92~1.66 : a movie-line beat (narrator silent)
    line_in: float | None = None
    stem: str = "vocals"  # vocals = dialogue stem only (score removed) | full = original mix
    stem_set: bool = False  # the row wrote |stem: itself (else the mode picks)


class VisRef(BaseModel):
    id: str  # media id, "talk", "black", "paper", or scene id "f_notld.812"
    in_s: float | None = None  # explicit source in-point (id@12.5 or id@1:23:45.5)
    still: bool = False  # |still : freeze the frame at in_s (enables parallax_3d)
    quote: float | None = None  # |quote:1.6 : play the source's own audio for N seconds
    line: bool = False  # set by a line anchor: picture and audio are the actor's own line
    stem: str = "full"  # vocals | full (quotes keep the mix; line beats default to vocals)
    id2: VisRef | None = None  # a+b : split-screen second picture


VisRef.model_rebuild()


class Cut(BaseModel):
    kind: str  # hard, j, l, smash, or a transition name (dissolve, whip_l, ...)
    offset: float = 0.0  # seconds; +picture lags audio (J), -picture leads (L)
    dur: float = 0.0  # transition length in seconds (0 for cuts)


class Mg(BaseModel):
    type: str
    args: list[str] = Field(default_factory=list)


class Sfx(BaseModel):
    name: str
    at: Literal["cut", "mid", "end", "punch"] = "cut"  # punch: just after the last word of a line beat


class Shot(BaseModel):
    row: int  # 1-based row number, as reported by lint
    at: Anchor
    vis: VisRef
    cam: str
    cut: Cut
    mg: Mg | None = None
    mg3: list[Mg] = Field(default_factory=list)  # in-scene 3D graphics (floating_tag, red_thread, doc_3d_hl)
    sfx: list[Sfx] = Field(default_factory=list)
    zh: str = ""  # burned Chinese caption for this row: 'ray:不行|kai:你才不是|*笑瘋*'


class Bgm(BaseModel):
    id: str
    duck: Literal["carve", "broad", "off"] = "carve"
    snap: Literal["beat", "off"] = "off"
    gain_db: float | None = None


class Edit(BaseModel):
    v: int = 1
    score: list[tuple[str, str]] = Field(default_factory=list)  # (sentence id, music id): the bed changes there
    title: str = ""
    guard: Literal["strict", "rights", "off"] = "strict"  # fair-use discipline for film media
    rig: str = "docu_cold"
    aspect: str = "16:9"
    fps: int = 30
    pace: Literal["tight", "natural"] = "tight"
    burn_subs: Literal[
        "none", "cinema", "trailer", "pop", "pop:bold", "pop:clean", "pop:neon", "pop:cinema", "tag", "zh"
    ] = "none"
    denoise: bool = False  # clean a phone / room voice recording (hum, hiss, sibilance) before the voice chain
    bench: str | None = None  # reference profile (ct bench --save): ct qa B1 compares this cut's edit grammar with it
    gold: str | None = None  # gold profile name (ct gold): ct qa G1 holds this cut to the approved cut's bands
    bgm: Bgm | None = None
    stage_3d: str = "darkroom_fog_v1"
    mode: str = "cinema-essay"
    vo: str | None = None  # narration media id the sentence ids refer to (required when ids repeat across files)
    drop: list[str] = Field(default_factory=list)
    shots: list[Shot] = Field(default_factory=list)
