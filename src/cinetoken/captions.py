"""`ct captions`: an English .srt for YouTube's subtitle upload, timed from the compiled timeline.

Why: captions make the narration searchable text for YouTube and serve viewers watching muted or with CC on
(research notes 2026-12: captions are the most-used editing feature in a 13.5M-clip analysis; uploaded captions
beat auto-captions for names like "Romero"). Narration cues come from the voice-over's word timings mapped through
the timeline; film lines that are already burned in (`sub_clean`) are skipped so CC never doubles them, other film
lines use the film's own transcript.
"""

from __future__ import annotations

import re

from .model import Edit, Ingest
from .timeline import Timeline, select_vo

MAX_CHARS = 84  # two lines of 42 (broadcast norm)
MAX_DUR = 6.0
MIN_DUR = 0.9
GAP_BREAK = 0.6


def _ts(t: float) -> str:
    ms = max(0, round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _clean_caption(text: str) -> str:
    return " ".join(re.sub(r"\s*[—–]\s*", ", ", text).split())


_NO_END = {"THE", "A", "AN", "ON", "IN", "AT", "OF", "TO", "FOR", "WITH", "AND", "OR", "BLACK", "THEIR"}
_NO_START = {"HOLE", "WALL", "ROCKET"}


def _wrap(text: str, width: int = 42) -> str:
    if len(text) <= width:
        return text
    words, best = text.split(), None
    for k in range(1, len(words)):  # prefer sentence boundary, then balanced semantic lines
        a, b = " ".join(words[:k]), " ".join(words[k:])
        if len(a) <= width + 6 and len(b) <= width + 6:
            pen = 20 if (len(words) >= 4 and len(words) - k == 1) else 0
            if words[k - 1].rstrip(".,!?").upper() in _NO_END or words[k].rstrip(".,!?").upper() in _NO_START:
                pen += 12
            if words[k - 1][-1:] in ".!?":
                pen -= 24
            elif k >= 2 and words[k - 1][-1:] == ",":
                pen -= 18
            score = abs(len(a) - len(b)) + pen
            if best is None or score < best[0]:
                best = (score, a, b)
    if best:
        return f"{best[1]}\n{best[2]}"
    import textwrap

    return textwrap.fill(text, width=width, break_long_words=False)


def _timed_words(sent) -> list[tuple[float, float, str]]:
    """(source start, end, display word). Real word timings when the aligner stored them (recorded voice), with the
    script's own spelling when the counts match. Synthetic narration stores only sentence bounds: a TTS voice speaks
    at a steady rate, so words are spread over the sentence by length (+1 per word for the gap)."""
    toks = sent.text.split()
    if sent.words:
        disp = toks if len(toks) == len(sent.words) else [w.w for w in sent.words]
        return [(w.start, w.end, disp[k]) for k, w in enumerate(sent.words)]
    if not toks:
        return []
    weight = [len(t) + 1 for t in toks]
    per = (sent.end - sent.start) / sum(weight)
    out, t = [], sent.start
    for tok, wgt in zip(toks, weight):
        out.append((t, t + per * (wgt - 1), tok))
        t += per * wgt
    return out


def _balanced(run: list, max_chars: int = MAX_CHARS, max_dur: float = MAX_DUR) -> list[list]:
    """Split one sentence into the fewest cues that fit (<= max_chars, <= max_dur), cut points near equal length and
    pulled to a comma when one is close, so no cue is a one-word orphan."""
    text_len = len(" ".join(w[2] for w in run))
    n = max(1, -(-text_len // max_chars), int(-(-(run[-1][1] - run[0][0]) // max_dur)))
    if n == 1:
        return [run]
    cum, c = [], 0
    for w in run:
        c += len(w[2]) + 1
        cum.append(c)
    cuts, prev = [], 0
    for k in range(1, n):
        goal = text_len * k / n
        cands = [i for i in range(prev + 1, len(run)) if len(run) - i >= n - k]
        if not cands:
            break
        best = min(cands, key=lambda i: abs(cum[i - 1] - goal) - (6 if run[i - 1][2].endswith((",", ";", ":")) else 0))
        cuts.append(best)
        prev = best
    edges = [0] + cuts + [len(run)]
    return [run[a:b] for a, b in zip(edges, edges[1:]) if b > a]


def cues(edit: Edit, tl: Timeline, ingest: Ingest, *, max_chars: int = MAX_CHARS, max_dur: float = MAX_DUR) -> list[tuple[float, float, str]]:
    ing, _ = select_vo(ingest, edit.vo)
    words: list[tuple[float, float, str, bool]] = []  # timeline start, end, text, ends a sentence
    by_src: dict[str, list] = {}
    for s in ing.sentences:
        by_src.setdefault(s.src, []).append(s)
    for r in tl.voice:
        if not r.src:
            continue
        for s in by_src.get(r.src, []):
            if s.end <= r.src_in or s.start >= r.src_out:
                continue
            tw = _timed_words(s)
            for k, (ws, we, txt) in enumerate(tw):
                if r.src_in <= (ws + we) / 2 < r.src_out:
                    a = r.tl_start + (ws - r.src_in)
                    words.append((a, a + (we - ws), txt, k == len(tw) - 1))
    words.sort()
    out: list[tuple[float, float, str]] = []
    runs: list[list] = [[]]
    for w in words:  # one run per sentence (or per piece of a sentence the cut separated)
        if runs[-1] and w[0] - runs[-1][-1][1] > GAP_BREAK:
            runs.append([])
        runs[-1].append(w)
        if w[3]:
            runs.append([])
    for run in (r for r in runs if r):
        for chunk in _balanced(run, max_chars=max_chars, max_dur=max_dur):
            out.append((chunk[0][0], chunk[-1][1], " ".join(w[2] for w in chunk)))
    media = ingest.media_by_id()
    burned = {sh.row for sh in edit.shots if sh.mg and sh.mg.type == "sub_clean"}
    for q in tl.quotes:
        if q.row in burned or q.media not in media:
            continue
        said = [t for a, b, t in media[q.media].lines if a < q.src_in + q.dur and b > q.src_in]
        if said:
            out.append((q.tl_start, q.tl_start + q.dur, " ".join(said).strip()))
    out.sort()
    fixed = []
    for k, (a, b, t) in enumerate(out):  # readable minimum, never overlapping the next cue
        nxt = out[k + 1][0] if k + 1 < len(out) else a + MIN_DUR + 10
        b = min(max(b, a + MIN_DUR), nxt - 0.04) if nxt > a + 0.1 else b
        fixed.append((a, max(b, a + 0.3), t))
    return fixed


def srt(edit: Edit, tl: Timeline, ingest: Ingest) -> str:
    return "\n".join(f"{k}\n{_ts(a)} --> {_ts(b)}\n{_wrap(t)}\n" for k, (a, b, t) in enumerate(cues(edit, tl, ingest), 1))


SUPPRESS_MG = {
    "sub_clean",
    "chapter_card",
    "hook_title",
    "kw_pop",
    "end_screen",
    "cta_minimal",
    "motif_compare",
    "lower_third",
    "plot_timeline",
    "palette_bar",
    "split_2x",
    "quote_card",
}


def _ass_ts(t: float) -> str:
    cs = max(0, round(t * 100))
    h, cs = divmod(cs, 360_000)
    m, cs = divmod(cs, 6_000)
    s, cs = divmod(cs, 100)
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def _ass_escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}").replace("\n", r"\N")


def _suppression_windows(edit: Edit, tl: Timeline) -> list[tuple[float, float]]:
    wins: list[tuple[float, float]] = []
    for v in tl.vsegs:
        if v.kind != "body" or v.index >= len(edit.shots):
            continue
        sh = edit.shots[v.index]
        mgs = ([sh.mg] if sh.mg else []) + list(sh.mg3)
        is_bumper = tl.shot_media[v.index] in ("b_brand_intro", "b_end_dual")
        if is_bumper or any(m.type in SUPPRESS_MG for m in mgs):
            wins.append((v.frame_start / tl.fps - 0.05, (v.frame_start + v.frames) / tl.fps + 0.05))
    return wins


def ass(edit: Edit, tl: Timeline, ingest: Ingest, style: str, width: int, height: int) -> str:
    """Styled editorial ASS subtitles (`cinema` for 16:9 essays, `trailer` for 9:16 cinema_box Shorts)."""
    k = min(width, height) / 1080.0
    wins = _suppression_windows(edit, tl)
    if style == "trailer":
        font = "Avenir Next Condensed"
        fs = max(24, round(64 * k))
        bold = -1
        primary = "&H00FFFFFF"
        outline_c = "&H0008080A"
        back_c = "&H80000000"
        outline_w = f"{max(2.0, 4.0 * k):.1f}"
        shadow_w = f"{max(1.2, 2.0 * k):.1f}"
        ml = max(36, round(68 * width / 1080))
        mr = max(36, round(156 * width / 1080))
        mv = max(120, round(470 * height / 1920))
        wrap_w = 18
    else:
        font = "Avenir Next"
        fs = max(16, round(44 * k))
        bold = 0
        primary = "&H00EAF1F4"  # Warm Archival Ivory (#F4F1EA in BGR)
        outline_c = "&H00101012"
        back_c = "&H64000000"
        outline_w = f"{max(1.0, 1.8 * k):.1f}"
        shadow_w = f"{max(0.6, 1.2 * k):.1f}"
        ml = max(30, round(110 * width / 1920))
        mr = max(30, round(110 * width / 1920))
        mv = max(20, round(114 * height / 1080))
        wrap_w = 42

    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 1\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font},{fs},{primary},&H000000FF,{outline_c},{back_c},"
        f"{bold},0,0,0,100,100,0.4,0,1,{outline_w},{shadow_w},2,{ml},{mr},{mv},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = []
    for a, b, txt in cues(edit, tl, ingest):
        mid = 0.5 * (a + b)
        if any(w0 <= mid <= w1 for w0, w1 in wins):
            continue
        cleaned = _clean_caption(txt)
        disp = _wrap(cleaned.upper() if style == "trailer" else cleaned, width=wrap_w)
        lines.append(f"Dialogue: 0,{_ass_ts(a)},{_ass_ts(b)},Default,,0,0,0,,{_ass_escape(disp)}")
    return header + "\n".join(lines) + ("\n" if lines else "")


def _load_font(style: str, size: int, text: str = ""):
    from PIL import ImageFont

    if any("\u3000" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af" for ch in text):  # CJK / Hangul
        hangul = any("\uac00" <= ch <= "\ud7af" for ch in text)
        for path in (("/System/Library/Fonts/AppleSDGothicNeo.ttc", "C:/Windows/Fonts/malgunbd.ttf") if hangul else ()) + (
                "/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Medium.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc", "C:/Windows/Fonts/msjhbd.ttc"):
            try:
                return ImageFont.truetype(path, size, index=0)
            except Exception:
                continue
    if style == "pop":
        for path in ("/System/Library/Fonts/Supplemental/Impact.ttf", "/System/Library/Fonts/Supplemental/Arial Black.ttf",
                     "C:/Windows/Fonts/impact.ttf", "C:/Windows/Fonts/ariblk.ttf"):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    candidates = (
        ["/System/Library/Fonts/Avenir Next Condensed.ttc", "/System/Library/Fonts/HelveticaNeue.ttc"]
        if style == "trailer"
        else ["/System/Library/Fonts/Avenir Next.ttc", "/System/Library/Fonts/HelveticaNeue.ttc"]
    )
    for path in candidates:
        try:
            idx = 1 if (style == "trailer" and "Avenir" in path) else 0
            return ImageFont.truetype(path, size, index=idx)
        except Exception:
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _render_cue_png(png_path, txt: str, style: str, fs: int, wrap_w: int, width: int, band_h: int, max_px: int, tx: int, fill, stroke_c, stroke_w: int) -> None:
    from PIL import Image, ImageDraw, ImageFilter

    wrapped = _wrap(txt, width=wrap_w)
    ty = band_h // 2
    cur_fs = fs
    font = _load_font(style, cur_fs)
    im = Image.new("RGBA", (width, band_h), (0, 0, 0, 0))
    probe_d = ImageDraw.Draw(im)
    sp = max(4, round(cur_fs * 0.22))
    while cur_fs > 14:
        box = probe_d.multiline_textbbox((tx, ty), wrapped, font=font, anchor="mm", align="center", spacing=sp, stroke_width=stroke_w)
        if (box[2] - box[0]) <= max_px and (box[3] - box[1]) <= band_h - 8:
            break
        cur_fs = max(14, cur_fs - 2)
        font = _load_font(style, cur_fs)
        sp = max(3, round(cur_fs * 0.20))
    box = probe_d.multiline_textbbox((tx, ty), wrapped, font=font, anchor="mm", align="center", spacing=sp, stroke_width=stroke_w)
    if style == "cinema":
        probe_d.rounded_rectangle(
            [max(0, round(box[0] - 26)), max(0, round(box[1] - 12)), min(width - 1, round(box[2] + 26)), min(band_h - 1, round(box[3] + 12))],
            radius=8,
            fill=(8, 8, 12, 146),
        )
    shad = Image.new("RGBA", (width, band_h), (0, 0, 0, 0))
    dy = max(2, round(cur_fs * 0.06)) if style == "cinema" else max(4, round(cur_fs * 0.09))
    shad_alpha = (210, 180) if style == "cinema" else (235, 220)
    blur_r = max(1.5, cur_fs * 0.10) if style == "cinema" else max(2.5, cur_fs * 0.11)
    ImageDraw.Draw(shad).multiline_text((tx, ty + dy), wrapped, font=font, fill=(0, 0, 0, shad_alpha[0]), anchor="mm", align="center", spacing=sp, stroke_width=stroke_w + 1, stroke_fill=(0, 0, 0, shad_alpha[1]))
    im = Image.alpha_composite(im, shad.filter(ImageFilter.GaussianBlur(radius=blur_r)))
    ImageDraw.Draw(im).multiline_text((tx, ty), wrapped, font=font, fill=fill, anchor="mm", align="center", spacing=sp, stroke_width=stroke_w, stroke_fill=stroke_c)
    im.save(png_path)


def overlay_layout(edit: Edit, tl: Timeline, ingest: Ingest, style: str, width: int, height: int) -> tuple[dict, list[tuple[float, float, str]]]:
    """Band geometry + text style for a burn style, and the cues that will actually show (shared by render and QA)."""
    k = min(width, height) / 1080.0
    if style == "pop":  # word-by-word short-form captions: 1-3 words, active word highlighted, pop-in
        fs, wrap_w, max_chars, max_dur = max(28, round(92 * k)), 14, 16, 1.3
        band_h = max(60, round(fs * 2.7) // 2 * 2)
        centre = 0.62 if height > width else 0.74
        band_y = max(0, round(height * centre - band_h / 2) // 2 * 2)
        ml = max(36, round(70 * width / 1080))
        mr = max(36, round((190 if height > width else 70) * width / 1080))
        fill, stroke_c, stroke_w = (255, 255, 255, 255), (0, 0, 0, 255), max(5, round(fs * 0.11))
    elif style == "trailer":
        fs, wrap_w, max_chars, max_dur = max(24, round(64 * k)), 18, 34, 2.0
        band_h = max(48, round(fs * 3.4) // 2 * 2)
        band_y = max(0, height - band_h - round(height * 0.245) // 2 * 2)
        ml = max(36, round(68 * width / 1080))
        mr = max(36, round(156 * width / 1080))
        fill, stroke_c, stroke_w = (255, 255, 255, 255), (6, 6, 10, 255), max(4, round(fs * 0.095))
    else:
        fs, wrap_w, max_chars, max_dur = max(16, round(40 * k)), 38, MAX_CHARS, MAX_DUR
        band_h = max(32, round(fs * 3.6) // 2 * 2)
        band_y = max(0, height - band_h - round(height * 0.105) // 2 * 2)
        ml = mr = max(30, round(180 * width / 1920))
        fill, stroke_c, stroke_w = (244, 241, 234, 255), (10, 10, 14, 235), max(2, round(fs * 0.075))

    wins = _suppression_windows(edit, tl)
    active = []
    for a, b, txt in cues(edit, tl, ingest, max_chars=max_chars, max_dur=max_dur):
        mid = 0.5 * (a + b)
        if not any(w0 <= mid <= w1 for w0, w1 in wins):
            cleaned = _clean_caption(txt)
            active.append((a, b, cleaned.upper() if style in ("trailer", "pop") else cleaned))

    if style == "pop":
        active = _pop_chunks(active, max_chars)
    return {"fs": fs, "wrap_w": wrap_w, "band_h": band_h, "band_y": band_y, "ml": ml, "mr": mr,
            "fill": fill, "stroke_c": stroke_c, "stroke_w": stroke_w}, active


def _pop_chunks(cues_in: list[tuple[float, float, str]], max_chars: int) -> list[tuple[float, float, str]]:
    """Pop captions show 1-3 words at a time: a long cue (a streamer's line, a quote) is split into short chunks
    timed by their share of the characters, so the text stays big instead of shrinking to fit."""
    out = []
    for a, b, txt in cues_in:
        words = txt.split()
        chunks, cur = [], []
        for w in words:
            if cur and (len(" ".join(cur + [w])) > max_chars or len(cur) >= 3):
                chunks.append(cur)
                cur = []
            cur.append(w)
        if cur:
            chunks.append(cur)
        if len(chunks) <= 1:
            out.append((a, b, txt))
            continue
        weight = [len(" ".join(c)) + 1 for c in chunks]
        t = a
        for c, wgt in zip(chunks, weight):
            d = (b - a) * wgt / sum(weight)
            out.append((t, t + d, " ".join(c)))
            t += d
    return out


POP_SLOTS = (0.62, 0.68, 0.25, 0.33)  # band centres (share of height) a pop cue may use, in order of preference


# vertical share of a 9:16 frame each graphic occupies (from mg.py): a pop caption never shares it
MG_ZONES: dict[str, tuple[tuple[float, float], ...]] = {
    "chat_toast": ((0.52, 0.78),), "star_rating": ((0.64, 0.82),), "buy_cta": ((0.68, 0.88),), "sub_button": ((0.55, 0.80),),
    "word_pop": ((0.38, 0.52),), "impact_burst": ((0.26, 0.58),), "meme_caption": ((0.12, 0.24), (0.62, 0.76)),
    "pros_cons": ((0.20, 0.52),), "price_tag": ((0.18, 0.36),), "compare_vs": ((0.14, 0.30),), "comedy_pop": ((0.30, 0.55),),
}


def choose_slots(active, L: dict, width: int, height: int, faces: list[list[list[float]]],
                 blocked: list[tuple[tuple[float, float], ...]] | None = None) -> list[float]:
    """Per cue, the first slot whose band covers no face (boxes x,y,w,h,conf in 0-1) and no graphic zone."""
    from .subsafe import _face_hits

    bh = L["band_h"] / height
    text_x = (L["ml"] / width, 1 - L["mr"] / width)
    out = []
    for k, f in enumerate(faces):
        zones = blocked[k] if blocked else ()
        free = [c for c in POP_SLOTS if not any(min(c + bh / 2, z1) - max(c - bh / 2, z0) > 0.01 for z0, z1 in zones)]
        pick = (free or list(POP_SLOTS))[0]
        for c in free:
            if not _face_hits(f, (c - bh / 2, c + bh / 2), text_x):
                pick = c
                break
        out.append(pick)
    return out


def slot_y(c: float, L: dict, height: int) -> int:
    return max(0, round(height * c - L["band_h"] / 2) // 2 * 2)


POP_ACCENT = (255, 230, 0, 255)  # active word
POP_SCALES = (1.16, 1.06)  # first frames of a chunk: pop-in, then 1.0


def _render_pop_png(png_path, words: list[str], active: int, fs: int, width: int, band_h: int, max_px: int, tx: int, stroke_w: int, scale: float = 1.0) -> None:
    """One caption chunk, word `active` in the accent colour, heavy stroke + drop shadow, centred at tx."""
    from PIL import Image, ImageDraw, ImageFilter

    size = max(14, round(fs * scale))
    text = " ".join(words)
    font = _load_font("pop", size, text)
    d = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    sw = max(3, round(stroke_w * scale))
    while size > 14 and d.textbbox((0, 0), text, font=font, stroke_width=sw)[2] > max_px:
        size -= 2
        font = _load_font("pop", size, text)
    space = d.textlength(" ", font=font)
    widths = [d.textlength(w, font=font) for w in words]
    total = sum(widths) + space * (len(words) - 1)
    x, y = tx - total / 2, band_h / 2
    im = Image.new("RGBA", (width, band_h), (0, 0, 0, 0))
    shad = Image.new("RGBA", (width, band_h), (0, 0, 0, 0))
    ds, di = ImageDraw.Draw(shad), ImageDraw.Draw(im)
    for k, (w, wd) in enumerate(zip(words, widths)):
        ds.text((x, y + size * 0.07), w, font=font, fill=(0, 0, 0, 200), anchor="lm", stroke_width=sw + 2, stroke_fill=(0, 0, 0, 200))
        di.text((x, y), w, font=font, fill=POP_ACCENT if k == active else (255, 255, 255, 255), anchor="lm", stroke_width=sw, stroke_fill=(0, 0, 0, 255))
        x += wd + space
    Image.alpha_composite(shad.filter(ImageFilter.GaussianBlur(radius=max(2, size * 0.06))), im).save(png_path)


def _pop_entries(active_cues, d, L, width: int, fps: int, slots: list[float] | None = None, height: int = 0) -> list[tuple[object, float]]:
    """Concat entries for pop captions: per chunk, a pop-in (2 frames) then one image per spoken word.
    With `slots`, every image is the full frame with the band at that cue's slot (captions dodge faces)."""
    from PIL import Image

    band_h, ml, mr, fs = L["band_h"], L["ml"], L["mr"], L["fs"]
    max_px, tx = max(100, width - ml - mr), (ml + (width - mr)) // 2
    blank = d / "blank.png"
    Image.new("RGBA", (width, height if slots else band_h), (0, 0, 0, 0)).save(blank)
    entries, cur, n = [], 0.0, 0

    def _place(png, ci: int) -> None:
        if not slots:
            return
        band = Image.open(png)
        full = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        full.paste(band, (0, slot_y(slots[ci], L, height)))
        full.save(png)

    for ci, (a, b, txt) in enumerate(active_cues):
        words = txt.split()
        if not words:
            continue
        a = max(cur, a)
        if a - cur > 0.02:
            entries.append((blank, a - cur))
        dur = max(0.25, b - a)
        weights = [len(w) + 1 for w in words]
        t_words = [dur * wgt / sum(weights) for wgt in weights]
        frame = 1.0 / fps
        for k, t in enumerate(t_words):
            if k == 0:
                for sc in POP_SCALES:
                    n += 1
                    png = d / f"cue_{n:05d}.png"
                    _render_pop_png(png, words, 0, fs, width, band_h, max_px, tx, L["stroke_w"], sc)
                    _place(png, ci)
                    entries.append((png, frame))
                t -= frame * len(POP_SCALES)
            n += 1
            png = d / f"cue_{n:05d}.png"
            _render_pop_png(png, words, k, fs, width, band_h, max_px, tx, L["stroke_w"])
            _place(png, ci)
            entries.append((png, max(frame, t)))
        cur = a + dur
    return entries


def render_overlay(edit: Edit, tl: Timeline, ingest: Ingest, style: str, width: int, height: int, out_dir,
                   slots: list[float] | None = None) -> tuple[object, int] | None:
    """Render time-indexed transparent caption strip PNGs + FFmpeg concat list (libass-free)."""
    from pathlib import Path
    from PIL import Image

    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    for old_cue in d.glob("cue_*.png"):
        old_cue.unlink()
    L, active = overlay_layout(edit, tl, ingest, style, width, height)
    if not active:
        return None
    fs, wrap_w, band_h, band_y, ml, mr = L["fs"], L["wrap_w"], L["band_h"], L["band_y"], L["ml"], L["mr"]
    fill, stroke_c, stroke_w = L["fill"], L["stroke_c"], L["stroke_w"]

    blank = d / "blank.png"
    Image.new("RGBA", (width, band_h), (0, 0, 0, 0)).save(blank)
    if style == "pop":
        full = slots is not None and len(slots) == len(active)
        entries = _pop_entries(active, d, L, width, tl.fps, slots if full else None, height)
        cur = sum(dur for _, dur in entries)
        if tl.duration - cur > 0.02:
            entries.append((d / "blank.png", tl.duration - cur))
        cat = d / "subs.concat.txt"
        cat.write_text("".join([f"file '{p}'\nduration {dur:.4f}\n" for p, dur in entries] + [f"file '{entries[-1][0]}'\n"]))
        return cat, 0 if full else band_y
    max_px, tx, entries, cur = max(100, width - ml - mr), (ml + (width - mr)) // 2, [], 0.0
    for idx, (a, b, txt) in enumerate(active, 1):
        a = max(cur, a)
        if a - cur > 0.02:
            entries.append((blank, a - cur))
        dur = max(0.25, b - a)
        png = d / f"cue_{idx:04d}.png"
        _render_cue_png(png, txt, style, fs, wrap_w, width, band_h, max_px, tx, fill, stroke_c, stroke_w)
        entries.append((png, dur))
        cur = a + dur
    if tl.duration - cur > 0.02:
        entries.append((blank, tl.duration - cur))

    cat = d / "subs.concat.txt"
    cat.write_text("".join([f"file '{p}'\nduration {dur:.4f}\n" for p, dur in entries] + [f"file '{entries[-1][0]}'\n"]))
    return cat, band_y
