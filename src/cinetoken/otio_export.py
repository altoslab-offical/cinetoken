"""`ct export` / `ct render --otio`: the compiled timeline as OpenTimelineIO.

Hand-off to a human editor (DaVinci Resolve, Premiere via adapter, Final Cut via
otio-fcpx-xml): every cut lands on the same frame as the render.

Tracks
  V1  picture: film / b-roll clips at their exact source in-points; freezes (|still,
      parallax_3d, J/L holds) as FreezeFrame clips; black/paper cards as Gaps;
      transitions as OTIO Transitions centred on the cut
  V2  motion graphics as GeneratorReference clips (kind cinetoken.mg.<type>, args)
  A1  voice-over ranges   A2 quoted film audio   A3 music bed   A4 sound effects

What does not survive the trip (kept as metadata["cinetoken"] on each clip so
nothing is silently lost): camera moves and depth parallax, the LUT/grain look,
the rendered graphics themselves, ducking automation, SFX pitch variation.
"""

from __future__ import annotations

from pathlib import Path

import opentimelineio as otio

from .audio import bgm_path, plan_sfx
from .issues import has_errors
from .lint import lint_text
from .project import Project
from .timeline import Piece, Timeline


def _rt(sec: float, fps: int) -> otio.opentime.RationalTime:
    return otio.opentime.RationalTime(round(sec * fps), fps)


def _range(start: float, dur: float, fps: int) -> otio.opentime.TimeRange:
    return otio.opentime.TimeRange(_rt(start, fps), _rt(dur, fps))


def _media_ref(path: str, cache: dict[str, otio.schema.ExternalReference]) -> otio.schema.ExternalReference:
    if path not in cache:
        cache[path] = otio.schema.ExternalReference(target_url=Path(path).resolve().as_uri())
    return cache[path].clone()


def _trim(pieces: list[Piece], start: float, dur: float) -> list[tuple[Piece, float, float]]:
    """Sub-span [start, start+dur) of a layer's piece list -> (piece, offset, length)."""
    out, t = [], 0.0
    end = start + dur
    for p in pieces:
        a, b = t, t + p.span
        lo, hi = max(a, start), min(b, end)
        if hi - lo > 1e-6:
            out.append((p, lo - a, hi - lo))
        t = b
    return out


def _clips(parts: list[tuple[Piece, float, float]], fps: int, meta: dict, refs: dict) -> list[otio.core.Item]:
    items: list[otio.core.Item] = []
    for p, off, length in parts:
        n = round(length * fps)
        if n <= 0:
            continue
        if p.kind == "color" or not p.path:
            items.append(otio.schema.Gap(name=p.color or "black", source_range=otio.opentime.TimeRange(duration=otio.opentime.RationalTime(n, fps)), metadata={"cinetoken": meta}))
            continue
        frozen = p.kind in ("still", "parallax", "image") or off < p.hold
        if p.kind == "video" and off < p.hold:  # J/L hold: freeze, then play
            h = min(p.hold - off, length)
            items += _clips([(Piece(**{**p.__dict__, "kind": "still"}), 0.0, h)], fps, meta, refs)
            if length - h > 1e-6:
                items += _clips([(Piece(**{**p.__dict__, "hold": 0.0}), 0.0, length - h)], fps, meta, refs)
            continue
        src_in = p.src_in if frozen else p.src_in + (off - p.hold)
        c = otio.schema.Clip(name=f"{p.media}@{src_in:.2f}", media_reference=_media_ref(p.path, refs),
                             source_range=otio.opentime.TimeRange(_rt(src_in, fps), otio.opentime.RationalTime(n, fps)),
                             metadata={"cinetoken": {**meta, "kind": p.kind, **({"crop": p.crop} if p.crop else {})}})
        if frozen and p.kind != "image":
            c.effects.append(otio.schema.FreezeFrame())
        items.append(c)
    return items


def build_otio(tl: Timeline, edit, ingest, title: str = "") -> otio.schema.Timeline:
    fps = tl.fps
    refs: dict[str, otio.schema.ExternalReference] = {}
    media = ingest.media_by_id()
    T = otio.schema.Timeline(name=title or edit.title or "cinetoken")
    T.global_start_time = otio.opentime.RationalTime(0, fps)
    T.metadata["cinetoken"] = {"rig": tl.rig, "fps": fps, "size": [tl.width, tl.height], "frames": tl.total_frames}

    v1 = otio.schema.Track(name="V1 picture", kind=otio.schema.TrackKind.Video)
    v2 = otio.schema.Track(name="V2 graphics", kind=otio.schema.TrackKind.Video)
    pending: otio.schema.Transition | None = None
    for v in tl.vsegs:
        shot = edit.shots[v.index]
        meta = {"row": v.row, "cam": v.cam, **({"split": True} if v.layer.pieces2 else {})}
        if v.kind == "trans" and v.layer_a is not None:
            F = tl.shot_frames[v.index][0]
            ha, hb = F - v.frame_start, v.frame_start + v.frames - F
            # outgoing tail extends the previous shot up to the cut; the incoming head starts the next
            prev_meta = {"row": edit.shots[v.index - 1].row, "cam": v.layer_a.cam}
            for it in _clips(_trim(v.layer_a.pieces, 0.0, ha / fps), fps, prev_meta, refs):
                v1.append(it)
            pending = otio.schema.Transition(name=v.trans or "dissolve", transition_type=otio.schema.TransitionTypes.SMPTE_Dissolve,
                                             in_offset=otio.opentime.RationalTime(ha, fps), out_offset=otio.opentime.RationalTime(hb, fps),
                                             metadata={"cinetoken": {"kind": v.trans}})
            v1.append(pending)
            for it in _clips(_trim(v.layer.pieces, ha / fps, hb / fps), fps, meta, refs):
                v1.append(it)
            v2.append(otio.schema.Gap(source_range=otio.opentime.TimeRange(duration=otio.opentime.RationalTime(v.frames, fps))))
            continue
        for it in _clips(_trim(v.layer.pieces, 0.0, v.frames / fps), fps, meta, refs):
            v1.append(it)
        if v.mg:
            gen = otio.schema.GeneratorReference(generator_kind=f"cinetoken.mg.{v.mg.type}", parameters={"args": list(v.mg.args)})
            v2.append(otio.schema.Clip(name=f"{v.mg.type}: {' | '.join(v.mg.args)}"[:80], media_reference=gen,
                                       source_range=otio.opentime.TimeRange(otio.opentime.RationalTime(0, fps), otio.opentime.RationalTime(v.frames, fps)),
                                       metadata={"cinetoken": {"row": v.row}}))
        else:
            v2.append(otio.schema.Gap(source_range=otio.opentime.TimeRange(duration=otio.opentime.RationalTime(v.frames, fps))))
        del shot

    def audio_track(name: str, events: list[tuple[float, float, str | None, float, dict]]) -> otio.schema.Track:
        tr = otio.schema.Track(name=name, kind=otio.schema.TrackKind.Audio)
        cur = 0
        for start, dur, path, src_in, meta in sorted(events, key=lambda e: e[0]):
            s_f, n = round(start * fps), round(dur * fps)
            if s_f < cur:  # overlapping events (stacked SFX): trim to stay on one track
                n -= cur - s_f
                src_in += (cur - s_f) / fps
                s_f = cur
            if n <= 0:
                continue
            if s_f > cur:
                tr.append(otio.schema.Gap(source_range=otio.opentime.TimeRange(duration=otio.opentime.RationalTime(s_f - cur, fps))))
            if path:
                tr.append(otio.schema.Clip(name=Path(path).stem, media_reference=_media_ref(path, refs),
                                           source_range=_range(src_in, n / fps, fps), metadata={"cinetoken": meta}))
            else:
                tr.append(otio.schema.Gap(source_range=otio.opentime.TimeRange(duration=otio.opentime.RationalTime(n, fps))))
            cur = s_f + n
        return tr

    a1 = audio_track("A1 voice", [(r.tl_start, r.dur, media[r.src].path if r.src else None, r.src_in, {"shot": r.shot}) for r in tl.voice])
    a2 = audio_track("A2 film quotes", [(q.tl_start, q.dur, q.path, q.src_in, {"row": q.row}) for q in tl.quotes])
    bed = bgm_path(edit.bgm, ingest)
    a3 = audio_track("A3 music", [(0.0, tl.duration, bed, 0.0, {"gain_db": edit.bgm.gain_db if edit.bgm else None, "duck": edit.bgm.duck if edit.bgm else None})] if bed else [])
    events, _ = plan_sfx(edit, tl)
    a4 = audio_track("A4 sfx", [(e.start, e.length, e.file, 0.0, {"row": e.row, "name": e.name, "gain_db": round(e.gain_db, 2), "rate": round(e.rate, 4)}) for e in events])
    for tr in (v1, v2, a1, a2, a3, a4):
        T.tracks.append(tr)
    return T


def export(project: Project, text: str, out: Path) -> Path:
    ingest = project.load_ingest()
    edit, tl, issues = lint_text(text, ingest)
    if has_errors(issues) or tl is None or edit is None or ingest is None:
        raise ValueError("edit has errors; run ct lint")
    T = build_otio(tl, edit, ingest)
    out.parent.mkdir(parents=True, exist_ok=True)
    otio.adapters.write_to_file(T, str(out))
    return out
