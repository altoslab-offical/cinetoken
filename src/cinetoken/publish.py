"""`ct qa` publish checks: the upload package (title, description, chapters, tags, thumbnail).

Package format (one markdown file per video, default renders/yt/<stem>.md, falling back to renders/yt/metadata.md):

    ## Title
    <the title>
    ## Keyword
    <exact search term; long form only>
    ## Title variants
    - <A/B title 2>
    - <A/B title 3>   (bullet lines only; other lines are notes)
    ## Description
    <free text; chapters as "0:00 Label" lines>
    ## Tags
    a, b, c
    ## Thumbnail
    renders/yt/thumbnail.jpg   (optional; default: thumbnail.jpg next to the package)

These are platform limits and house rules, not a prediction of performance. Platform limits checked here
(YouTube, as documented in its Help Center): title <= 100 chars, description <= 5000 chars, tags <= 500 chars in
total, chapters = first at 0:00, at least 3, each >= 10 s; custom thumbnail 1280x720-class 16:9, < 2 MB, JPG/PNG.
"""

from __future__ import annotations

import re
import struct
from pathlib import Path

from .critique import Check

TITLE_MAX = 100
TITLE_HOUSE = 65          # house rule: the whole title must survive mobile truncation
KEYWORD_WITHIN = 45       # the search keyword must start this early (front-loading, craft/packaging.md)
DESC_MAX = 5000
TAGS_MAX = 500
THUMB_MAX_BYTES = 2 * 1024 * 1024
AI_WORDS = ("delve", "unpack", "tapestry", "testament", "masterclass", "realm", "landscape", "nuance", "visceral",
            "poignant", "palpable", "pivotal", "seamlessly", "meticulously", "undeniably", "moreover", "furthermore",
            "ultimately", "at its core", "let's dive in", "buckle up")
_CH = re.compile(r"^\s*((?:\d+:)?\d{1,2}:\d{2})\s+\S")


def parse_package(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    cur = None
    for line in path.read_text().splitlines():
        m = re.match(r"^##\s+(\w+(?:\s+\w+)?)", line)
        if m:
            cur = m.group(1).lower().replace(" ", "_")
            out[cur] = ""
            continue
        if cur:
            out[cur] += line + "\n"
    return {k: v.strip() for k, v in out.items()}


def _secs(tc: str) -> int:
    n = 0
    for part in tc.split(":"):
        n = n * 60 + int(part)
    return n


def _image_size(p: Path) -> tuple[int, int] | None:
    b = p.read_bytes()
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", b[16:24])
    if b[:2] == b"\xff\xd8":
        i = 2
        while i < len(b) - 9:
            if b[i] != 0xFF:
                i += 1
                continue
            mk = b[i + 1]
            if mk in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", b[i + 5:i + 9])
                return w, h
            i += 2 + struct.unpack(">H", b[i + 2:i + 4])[0]
    return None


def _ai_words(text: str) -> list[str]:
    low = text.lower()
    return [w for w in AI_WORDS if re.search(rf"\b{re.escape(w)}\b", low)]


def check_package(pkg: Path, duration: float, short: bool = False) -> list[Check]:
    if not pkg.exists():
        return [Check("P0", "upload package", False, [f"missing {pkg}: write title/description/tags first (see QUALITY.md)"])]
    d = parse_package(pkg)
    checks = []

    title = (d.get("title") or "").splitlines()[0].strip() if d.get("title") else ""
    out, ok = [f'"{title}" ({len(title)} chars)'], bool(title)
    if not title:
        out.append("no title")
    if len(title) > TITLE_MAX:
        ok = False
        out.append(f"over the platform limit {TITLE_MAX}")
    elif len(title) > TITLE_HOUSE:
        out.append(f"over {TITLE_HOUSE} (warn): the end gets cut on phones")
    if bad := _ai_words(title):
        ok = False
        out.append(f"AI-tell words: {', '.join(bad)} (run humanizer-en-us)")
    kw = (d.get("keyword") or "").splitlines()[0].strip() if d.get("keyword") else ""
    if not short:
        if not kw:
            ok = False
            out.append("no `## Keyword` (the exact search term, usually the film name): see craft/packaging.md")
        elif not (0 <= title.lower().find(kw.lower()) <= KEYWORD_WITHIN):
            ok = False
            out.append(f"keyword '{kw}' must start within the first {KEYWORD_WITHIN} chars of the title (search)")
        variants = [v.strip()[1:].strip() for v in (d.get("title_variants") or d.get("variants") or "").splitlines()
                    if v.strip()[:1] in "-*" and v.strip()[1:].strip()]  # bullets only; other lines are notes
        if len(variants) < 2:
            out.append("fewer than 3 titles (warn): ship 3 different-lens titles for YouTube's A/B test")
        else:
            import difflib

            allt = [title] + variants
            close = [(a, b) for i, a in enumerate(allt) for b in allt[i + 1:] if difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() > 0.8]
            if close:
                out.append(f"near-identical titles (warn): '{close[0][0]}' / '{close[0][1]}': use different lenses")
            for v in variants:
                if len(v) > TITLE_MAX or _ai_words(v):
                    ok = False
                    out.append(f"variant '{v}': over {TITLE_MAX} chars or AI-tell words")
    caps = [w for w in re.findall(r"\b[A-Z]{3,}\b", title) if w not in ("TV", "USA", "FBI", "CIA", "NASA")]
    if len(caps) > 1:
        out.append(f"{len(caps)} ALL-CAPS words (warn): one at most reads as emphasis, more reads as spam")
    checks.append(Check("P1", "title", ok, out))

    desc = d.get("description", "")
    out, ok = [f"{len(desc)} chars"], bool(desc)
    if len(desc) > DESC_MAX:
        ok = False
        out.append(f"over {DESC_MAX}")
    if re.search(r"https?://", desc):
        out.append("has a URL (warn): channels without one-time verification cannot post clickable links; YouTube blocks the save")
    if bad := _ai_words(desc):
        ok = False
        out.append(f"AI-tell words: {', '.join(bad)}")
    chapters = [(_secs(m.group(1)), ln.strip()) for ln in desc.splitlines() if (m := _CH.match(ln))]
    if chapters and not short:
        t = [c[0] for c in chapters]
        prob = []
        if t[0] != 0:
            prob.append("first chapter must be 0:00")
        if len(t) < 3:
            prob.append("needs at least 3 chapters")
        if any(b - a < 10 for a, b in zip(t, t[1:])):
            prob.append("chapters must be >= 10 s apart")
        if t != sorted(t):
            prob.append("chapters out of order")
        if t[-1] >= duration:
            prob.append(f"last chapter {chapters[-1][1]!r} is past the end ({duration:.0f}s)")
        if prob:
            ok = False
        out.append(f"{len(t)} chapters" + (": " + "; ".join(prob) if prob else " ok"))
    checks.append(Check("P2", "description + chapters", ok, out))

    tags = d.get("tags", "")
    n = len(tags.replace("\n", " "))
    checks.append(Check("P3", "tags", n <= TAGS_MAX, [f"{n} chars (max {TAGS_MAX})" + ("" if tags else "; none (fine, tags matter little)")]))

    tline = (d.get("thumbnail") or "").splitlines()[0].strip() if d.get("thumbnail") else ""
    cand = [pkg.parent / "thumbnail.jpg", pkg.parent / "thumbnail.png"]
    if tline:
        tok = tline.split()[0]
        cand = [Path(tok) if Path(tok).is_absolute() else pkg.parent / Path(tok).name, *cand]
    thumb = next((c for c in cand if c.exists()), None)
    if short:
        checks.append(Check("P4", "thumbnail", True, ["Shorts: picked from a frame in the app; make frame 0 count (S1)"]))
    elif thumb is None:
        checks.append(Check("P4", "thumbnail", False, ["no thumbnail.jpg/png next to the package"]))
    else:
        size = _image_size(thumb)
        ok = size is not None and abs(size[0] / size[1] - 16 / 9) < 0.02 and size[0] >= 1280 and thumb.stat().st_size < THUMB_MAX_BYTES
        checks.append(Check("P4", "thumbnail", ok, [f"{thumb.name} {size[0] if size else '?'}x{size[1] if size else '?'}, "
                                                    f"{thumb.stat().st_size // 1024} KB (16:9, >=1280 wide, < 2 MB)"]))
    return checks


def chapters(edit, tl, opening: str = "") -> list[str]:
    """YouTube chapter lines ("0:00 Label") from the edit's chapter cards, at the frame each card starts.
    The first line is always 0:00: the hook (opening label = the hook title, or `opening`)."""
    out = []
    for i, s in enumerate(edit.shots):
        mgs = ([s.mg] if s.mg else []) + list(s.mg3)
        card = next((m for m in mgs if m.type in ("chapter_card", "chapter_pill", "hook_title", "meme_hook", "hook_pop")), None)
        if card is not None and card.type == "hook_pop" and (len(card.args) > 2 and card.args[2] == "hold"):
            card = None if i else card
        if card is None and i:
            continue
        t = tl.shot_frames[i][0] / tl.fps
        if card is not None and card.type in ("chapter_card", "chapter_pill"):
            label = card.args[-1] if card.args else "Chapter"
        elif card is not None and card.type == "hook_pop" and out and card.args and card.args[0].startswith("#"):
            label = " ".join(card.args[:2]).strip()
        elif not out:
            label = opening or (card.args[0] if card is not None and card.args else "Intro")
        else:
            continue
        if out and t - out[-1][0] < 10:  # YouTube: chapters >= 10 s; a short cold open folds into the first chapter
            if len(out) == 1:
                out[0] = (0.0, label)
            continue
        out.append((t, label))
    return [f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{int(t % 60):02d} {label}" if t >= 3600 else f"{int(t // 60)}:{int(t % 60):02d} {label}"
            for t, label in out]
