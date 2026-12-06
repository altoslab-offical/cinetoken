"""The AI's view of the media: manifest.toon (sentence IDs instead of word timestamps)."""

from __future__ import annotations

import toon_format

from .model import Ingest


def _info(m) -> str:
    bits = []
    if m.width:
        bits.append(f"{m.width}x{m.height}")
    if m.kind in ("talk", "broll") and m.fps:
        bits.append(f"{m.fps:.0f}fps")
    if m.kind == "talk":
        bits.append(f"speech={m.speech_ratio:.2f}" + ("" if m.has_video else " audio-only"))
    if m.kind in ("broll", "film") and len(m.scenes) > 1:
        bits.append(f"scenes={len(m.scenes)}")
    if m.crop:
        bits.append(f"active={m.crop.split(':')[0]}x{m.crop.split(':')[1]}")
    if m.kind == "film":
        bits.append(f"lines={len(m.lines)} rights={m.rights or 'unknown'}")
    return " ".join(bits)


def to_toon(ing: Ingest) -> str:
    doc: dict = {"v": 1}
    doc["media"] = [{"id": m.id, "kind": m.kind, "dur": round(m.dur, 1), "info": _info(m)} for m in ing.media]
    srcs = sorted({s.src for s in ing.sentences})
    single = len(srcs) == 1  # one talk source: name it once instead of on every row
    if single:
        doc["talk_src"] = srcs[0]
    talk = []
    for i, s in enumerate(ing.sentences):
        nxt = ing.sentences[i + 1] if i + 1 < len(ing.sentences) else None
        gap = round(nxt.start - s.end, 1) if nxt and nxt.src == s.src else 0
        row = {"id": s.id, "dur": round(s.dur, 1), "gap": gap, "text": s.text}
        if any(x.cue for x in ing.sentences):
            row = {"id": s.id, "dur": round(s.dur, 1), "gap": gap, "cue": s.cue or "_", "text": s.text}
        if not single:
            row = {"id": s.id, "src": s.src, **{k: v for k, v in row.items() if k != "id"}}
        talk.append(row)
    if talk:
        doc["talk"] = talk
    scenes = [
        {"id": f"{m.id}.{k}", "in": round(a, 1), "dur": round(b - a, 1)}
        for m in ing.media
        if m.kind == "broll" and 1 < len(m.scenes) <= 40
        for k, (a, b) in enumerate(m.scenes, start=1)
    ]
    if scenes:
        doc["scenes"] = scenes
    head = "# CineToken manifest: write shots with these ids; durations are seconds\n"
    films = [m.id for m in ing.media if m.kind == "film"]
    if films:
        head += f"# films ({', '.join(films)}): browse with `ct look <id> 1:20:00-1:25:00`, find a line with `ct find <id> \"words\"`\n"
        head += "# film vis: <id>@h:mm:ss (moving) or <id>@h:mm:ss|still (freeze, parallax_3d); audio muted unless |quote:1.5\n"
    return head + toon_format.encode(doc) + "\n"
