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


_CENSOR = [(re.compile(p, re.I), r) for p, r in [
    (r"\bmotherf\w*", "MF"), (r"\bf+u+c+k", "F*CK"), (r"\bsh+i+t", "SH*T"), (r"\bbitch", "B*TCH"), (r"\bass(hole)?\b", "A**"),
    (r"\bn+i+g+(a|er|ga|gas|guh)\w*", "N****"), (r"\bp+u+s+s+y", "P*SSY"), (r"\bdick\b", "D*CK")]]


def censor(text: str) -> str:
    """Burned captions never spell profanity out (YouTube advertiser-friendly guidelines: strong profanity in
    on-screen text limits ads, worse early in the video)."""
    for rx, r in _CENSOR:
        text = rx.sub(lambda m: r if m.group(0).isupper() else r.lower() if m.group(0).islower() else r.capitalize(), text)
    return text


def _clean_caption(text: str) -> str:
    return censor(" ".join(re.sub(r"\s*[—–]\s*", ", ", text).split()))


_NO_END = {"THE", "A", "AN", "ON", "IN", "AT", "OF", "TO", "FOR", "WITH", "AND", "OR", "BLACK", "THEIR"}
_NO_START = {"HOLE", "WALL", "ROCKET"}


def _cjk(text: str) -> bool:
    return any("\u3000" <= ch <= "\u9fff" for ch in text)


def _wrap_cjk(text: str, width: int) -> str:
    """Chinese has no spaces: two balanced lines, the break pulled to punctuation when one is near."""
    if len(text) <= width:
        return text
    mid = len(text) // 2
    cut = min((k for k in range(2, len(text) - 1) if text[k - 1] in "，。！？、,!? "), key=lambda k: abs(k - mid), default=mid)
    if abs(cut - mid) > 3:
        cut = mid
    return text[:cut].rstrip(" ，,") + "\n" + text[cut:].lstrip(" ")


def _wrap(text: str, width: int = 42) -> str:
    if _cjk(text):
        return _wrap_cjk(text, width)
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


def _cut_cost(run: list, i: int, prev: int) -> float:
    """Extra cost of starting a new cue at word i: low after a comma, high inside a phrase (after "a", "in", "the",
    before a unit after a number: "13 | HOUR") or when the piece would be one word."""
    left, right = run[i - 1][2].upper().rstrip(".,!?;:"), run[i][2].upper().rstrip(".,!?;:")
    cost = -6.0 if run[i - 1][2].endswith((",", ";", ":")) else 0.0
    if left in _NO_END or right in _NO_START or (left.isdigit() and not run[i - 1][2][-1:] in ".,!?"):
        cost += 12
    if (i - prev == 1 and not run[i - 1][2].endswith((",", ".", "!", "?"))) or i == len(run) - 1:
        cost += 8  # "WAIT," alone is a beat; "RED" alone is an orphan
    return cost


def _balanced(run: list, max_chars: int = MAX_CHARS, max_dur: float = MAX_DUR) -> list[list]:
    """Split one sentence into the fewest cues that fit (<= max_chars, <= max_dur), cut points near equal length and
    pulled to a comma when one is close, so no cue is a one-word orphan."""
    text_len = len(" ".join(w[2] for w in run))
    n = max(1, -(-text_len // max_chars), int(-(-(run[-1][1] - run[0][0]) // max_dur)))
    n = min(n, max(1, len(run) // 2))  # two words a cue at least: a slow speaker's line ran "STILL HAS A | RED | FLAG"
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
        best = min(cands, key=lambda i: abs(cum[i - 1] - goal) + _cut_cost(run, i, prev))
        cuts.append(best)
        prev = best
    edges = [0] + cuts + [len(run)]
    return [run[a:b] for a, b in zip(edges, edges[1:]) if b > a]


def cues(edit: Edit, tl: Timeline, ingest: Ingest, *, max_chars: int = MAX_CHARS, max_dur: float = MAX_DUR) -> list[tuple[float, float, str]]:
    ing, _ = select_vo(ingest, edit.vo)
    words: list[tuple[float, float, str, bool, tuple]] = []  # timeline start, end, text, ends a sentence, (source, offset)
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
                    words.append((max(a, r.tl_start), a + (we - ws), txt, k == len(tw) - 1, (r.src, round(r.tl_start - r.src_in, 1))))
    media = ingest.media_by_id()
    burned = {sh.row for sh in edit.shots if sh.mg and sh.mg.type == "sub_clean"}
    talk_quotes = set()
    all_by_src: dict[str, list] = {}
    for s in ingest.sentences:
        all_by_src.setdefault(s.src, []).append(s)
    for q in tl.quotes:  # a line beat / quote from a talk source (stream VOD, podcast): its own word timings
        if q.row in burned or q.media not in media or media[q.media].lines or q.media not in all_by_src:
            continue
        talk_quotes.add(id(q))
        for s in all_by_src[q.media]:
            if s.end <= q.src_in or s.start >= q.src_in + q.dur:
                continue
            tw = _timed_words(s)
            for k, (ws, we, txt) in enumerate(tw):
                if q.src_in <= (ws + we) / 2 < q.src_in + q.dur:
                    a = q.tl_start + (ws - q.src_in)
                    words.append((max(a, q.tl_start), min(a + (we - ws), q.tl_start + q.dur), txt, k == len(tw) - 1, (q.media, round(q.tl_start - q.src_in, 1))))
    words.sort()
    out: list[tuple[float, float, str]] = []
    runs: list[list] = [[]]
    for w in words:  # one run per sentence (or per piece of a sentence the cut separated)
        # a cut that jumps in time (source or timeline offset changes): words either side were said at different moments
        # and never share a caption (2026-12-12: a GTA Short showed a lone "A" and "LIKE THIS. WE?" stitched from two
        # clips). A row split inside one take (a punch-in) keeps the offset, so its sentence stays whole.
        if runs[-1] and (w[0] - runs[-1][-1][1] > GAP_BREAK or w[4] != runs[-1][-1][4]):
            runs.append([])
        runs[-1].append(w)
        if w[3]:
            runs.append([])
    for run in (r for r in runs if r):
        for chunk in _balanced(run, max_chars=max_chars, max_dur=max_dur):
            out.append((chunk[0][0], chunk[-1][1], " ".join(w[2] for w in chunk)))
    for q in tl.quotes:
        if q.row in burned or q.media not in media or id(q) in talk_quotes:
            continue
        said = [t for a, b, t in media[q.media].lines if a < q.src_in + q.dur and b > q.src_in]
        if said:
            out.append((q.tl_start, q.tl_start + q.dur, " ".join(said).strip()))
    out.sort()
    fixed = []
    for k, (a, b, t) in enumerate(out):  # readable minimum, never overlapping the next cue
        nxt = out[k + 1][0] if k + 1 < len(out) else a + MIN_DUR + 10
        b = min(max(b, a + MIN_DUR), nxt - 0.04) if nxt > a + 0.1 else b
        fixed.append((a, max(b, min(a + 0.3, nxt - 0.04)), t))  # the 0.3 s floor never runs into the next cue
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


POP_PRESETS: dict[str, dict] = {
    "pop": {
        "fs_mul": 92, "stroke_frac": 0.11, "fill": (255, 255, 255, 255),
        "stroke_c": (0, 0, 0, 255), "accent": (255, 230, 0, 255),
        "scales": (1.16, 1.06), "blur": 0.06, "drop": 0.07, "font": "pop",
    },
    "pop:bold": {
        "fs_mul": 100, "stroke_frac": 0.13, "fill": (255, 255, 255, 255),
        "stroke_c": (0, 0, 0, 255), "accent": (255, 235, 0, 255),
        "scales": (1.20, 1.08), "blur": 0.05, "drop": 0.09, "font": "pop",
    },
    "pop:clean": {
        "fs_mul": 84, "stroke_frac": 0.08, "fill": (248, 246, 240, 255),
        "stroke_c": (16, 16, 20, 255), "accent": (255, 195, 60, 255),
        "scales": (1.08, 1.03), "blur": 0.04, "drop": 0.06, "font": "tag",
    },
    "pop:neon": {
        "fs_mul": 94, "stroke_frac": 0.12, "fill": (255, 255, 255, 255),
        "stroke_c": (8, 12, 24, 255), "accent": (56, 248, 255, 255),
        "scales": (1.16, 1.06), "blur": 0.07, "drop": 0.07, "font": "pop",
    },
    "pop:cinema": {
        "fs_mul": 82, "stroke_frac": 0.09, "fill": (245, 241, 232, 255),
        "stroke_c": (10, 10, 14, 245), "accent": (245, 198, 85, 255),
        "scales": (1.07, 1.02), "blur": 0.05, "drop": 0.06, "font": "trailer",
    },
}


def is_pop_style(style: str) -> bool:
    """Return True for `pop`, `pop:*` presets, or `tag` word-by-word caption styles."""
    return style == "tag" or style == "pop" or style.startswith("pop:")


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
    if style == "tag":  # heavy, wide caps (owner asked for nicer captions 2026-12-10: DIN Condensed read thin and small)
        for path, idx in (("/System/Library/Fonts/Avenir Next.ttc", 8), ("/System/Library/Fonts/Supplemental/Arial Black.ttf", 0),
                          ("C:/Windows/Fonts/ariblk.ttf", 0), ("/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf", 0)):
            try:
                return ImageFont.truetype(path, size, index=idx)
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
    font = _load_font(style, cur_fs, txt)
    im = Image.new("RGBA", (width, band_h), (0, 0, 0, 0))
    probe_d = ImageDraw.Draw(im)
    sp = max(4, round(cur_fs * 0.22))
    while cur_fs > 14:
        box = probe_d.multiline_textbbox((tx, ty), wrapped, font=font, anchor="mm", align="center", spacing=sp, stroke_width=stroke_w)
        if (box[2] - box[0]) <= max_px and (box[3] - box[1]) <= band_h - 8:
            break
        cur_fs = max(14, cur_fs - 2)
        font = _load_font(style, cur_fs, txt)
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


ZH_SPEAKER_RGB = [(0, 229, 255), (255, 214, 0), (255, 128, 200), (130, 255, 150)]  # by first appearance
ZH_ACTION_RGB = (255, 255, 255)


def zh_cues(edit: Edit, tl: Timeline) -> list[tuple[float, float, str, tuple[int, int, int]]]:
    """Burned Chinese captions from the rows' zh cells: 'ray:不行|kai:你才不是|*笑瘋*'.
    Each part gets a slice of the row's time weighted by its length; a speaker keeps one colour all video,
    stage directions in *stars* are white."""
    speakers: dict[str, tuple[int, int, int]] = {}
    out = []
    for i, sh in enumerate(edit.shots):
        if not sh.zh:
            continue
        a, b = tl.shot_frames[i][0] / tl.fps, tl.shot_frames[i][1] / tl.fps
        parts = [p.strip() for p in sh.zh.split("|") if p.strip()]
        lens = [max(2, len(p.split(":", 1)[-1])) for p in parts]
        t = a
        for p, n in zip(parts, lens):
            d = (b - a) * n / sum(lens)
            who, sep, text = p.partition(":")
            if not sep or not who.isascii() or " " in who.strip():
                who, text = "", p
            text = text.strip()
            if text.startswith("*") or not who:
                rgb = ZH_ACTION_RGB
            else:
                rgb = speakers.setdefault(who.strip().lower(), ZH_SPEAKER_RGB[len(speakers) % len(ZH_SPEAKER_RGB)])
            out.append((t, t + d, text, rgb))
            t += d
    return out


def overlay_layout(edit: Edit, tl: Timeline, ingest: Ingest, style: str, width: int, height: int) -> tuple[dict, list[tuple[float, float, str]]]:
    """Band geometry + text style for a burn style, and the cues that will actually show (shared by render and QA)."""
    k = min(width, height) / 1080.0
    if style == "zh":  # streamer highlight Chinese captions: big, mid-frame, speaker-coloured, thick black edge
        fs = max(28, round(90 * k))
        band_h = max(60, round(fs * 3.0) // 2 * 2)
        band_y = max(0, round(height * (0.56 if height > width else 0.80) - band_h / 2) // 2 * 2)
        ml = mr = max(36, round(60 * width / 1080))
        L = {"fs": fs, "wrap_w": 11, "band_h": band_h, "band_y": band_y, "ml": ml, "mr": mr,
             "fill": (255, 255, 255, 255), "stroke_c": (0, 0, 0, 255), "stroke_w": max(5, round(fs * 0.13))}
        wins = _suppression_windows(edit, tl)
        zc = [c for c in zh_cues(edit, tl) if not any(w0 <= 0.5 * (c[0] + c[1]) <= w1 for w0, w1 in wins)]
        L["colors"] = [c[3] for c in zc]
        return L, [(a, b, t) for a, b, t, _ in zc]
    if style == "tag":  # clip-channel captions as Kai Cenat Live (17M) cuts them, seen 2026-12-10: 1-3 words of white heavy
        # caps, thick black edge, hard drop shadow, the spoken word in yellow; Tommy picked this look over a boxed one
        fs, wrap_w, max_chars, max_dur = max(28, round(96 * k)), 14, 14, 1.2
        band_h = max(60, round(fs * 2.4) // 2 * 2)
        centre = 0.60 if height > width else 0.80
        band_y = max(0, round(height * centre - band_h / 2) // 2 * 2)
        ml = mr = max(36, round(64 * width / 1080))
        fill, stroke_c, stroke_w = (255, 255, 255, 255), (0, 0, 0, 255), max(4, round(fs * 0.10))
    elif style == "pop" or style.startswith("pop:"):  # word-by-word short-form captions with named presets
        preset = POP_PRESETS.get(style, POP_PRESETS["pop"])
        fs, wrap_w, max_chars, max_dur = max(28, round(preset["fs_mul"] * k)), 14, 16, 1.3
        band_h = max(60, round(fs * 2.7) // 2 * 2)
        centre = 0.62 if height > width else 0.74
        band_y = max(0, round(height * centre - band_h / 2) // 2 * 2)
        ml = max(36, round(70 * width / 1080))
        mr = max(36, round((190 if height > width else 70) * width / 1080))
        fill, stroke_c, stroke_w = preset["fill"], preset["stroke_c"], max(4, round(fs * preset["stroke_frac"]))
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
            active.append((a, b, cleaned.upper() if (style == "trailer" or is_pop_style(style)) else cleaned))

    if is_pop_style(style):
        active = _pop_chunks(active, max_chars)
    return {"fs": fs, "wrap_w": wrap_w, "band_h": band_h, "band_y": band_y, "ml": ml, "mr": mr,
            "fill": fill, "stroke_c": stroke_c, "stroke_w": stroke_w, "tag": style == "tag",
            "preset": style if style in POP_PRESETS else "pop"}, active


def _word_groups(words: list[str], max_chars: int) -> list[list[str]]:
    """Fewest groups of 1-3 words (<= max_chars) and, among those, the most even, never ending a group on "a"/"the"/
    "in" or leaving one unpunctuated word alone. Greedy threes cut "STILL HAS A | RED" and "CUZ YOU KNOW | WHAT"
    (13 orphans in 3 Ray Shorts, 2026-12-12)."""
    n = len(words)
    best: list[tuple[float, list[int]] | None] = [None] * (n + 1)  # best[i]: (cost, cut points) covering words[:i]
    best[0] = (0.0, [])
    for i in range(1, n + 1):
        for j in range(max(0, i - 3), i):
            if best[j] is None or (i - j > 1 and len(" ".join(words[j:i])) > max_chars):
                continue
            last = words[i - 1].upper().rstrip(".,!?;:")
            cost = 100.0  # every group costs the most: fewest groups first
            if i - j == 1 and words[i - 1][-1:] not in ",.!?":
                cost += 10  # an orphan word
            if i < n and last in _NO_END:
                cost += 10
            if words[i - 1][-1:] in ",.!?" and i < n:
                cost -= 4  # a group ending at punctuation reads as a phrase
            cand = (best[j][0] + cost, best[j][1] + [i])
            if best[i] is None or cand[0] < best[i][0]:
                best[i] = cand
    cuts = best[n][1] if best[n] else list(range(1, n + 1))
    return [words[a:b] for a, b in zip([0] + cuts, cuts)]


def _pop_chunks(cues_in: list[tuple[float, float, str]], max_chars: int) -> list[tuple[float, float, str]]:
    """Pop captions show 1-3 words at a time: a long cue (a streamer's line, a quote) is split into short chunks
    timed by their share of the characters, so the text stays big instead of shrinking to fit."""
    out = []
    for a, b, txt in cues_in:
        chunks = _word_groups(txt.split(), max_chars)
        if len(chunks) > 1 and (b - a) / len(chunks) < POP_MIN:  # too quick to split: one group reads better than two flashes
            chunks = [txt.split()]
        if len(chunks) <= 1:
            out.append((a, b, txt))
            continue
        weight = [len(" ".join(c)) + 1 for c in chunks]
        t = a
        for c, wgt in zip(chunks, weight):
            d = (b - a) * wgt / sum(weight)
            out.append((t, t + d, " ".join(c)))
            t += d
    return _merge_flashes(out, max_chars)


POP_MIN = 0.3  # a pop group shown for less than this is a flash nobody reads (urus_to_ferrari had 18, 2026-12-12)


def _merge_flashes(cues: list[tuple[float, float, str]], max_chars: int) -> list[tuple[float, float, str]]:
    """Join a group shown < POP_MIN with the one right after it (fast talkers: "YEAH," 0.10 s then "CUZ YOU"), up to 4
    words (5 when one side is a single word), so the eye has time; the audio timing of the pair is kept."""
    out: list[tuple[float, float, str]] = []
    for a, b, t in cues:
        if out:
            pa, pb, pt = out[-1]
            joined = f"{pt} {t}"
            cap = 5 if 1 in (len(pt.split()), len(t.split())) else 4  # a lone "YEAH," may ride on a 4-word group
            if (pb - pa < POP_MIN or b - a < POP_MIN) and a - pb < 0.08 and len(joined.split()) <= cap \
                    and len(joined) <= max_chars + 8:
                out[-1] = (pa, b, joined)
                continue
        out.append((a, b, t))
    return out


POP_SLOTS = (0.62, 0.68, 0.25, 0.33, 0.78, 0.42, 0.50)  # 0.42/0.50 last: under a top card, above a face low in frame (C5 2026-12-13); band centres (share of height) a pop cue may use, in order of preference
FACECAM_POP_SLOTS = (0.40, 0.47, 0.62, 0.68, 0.78, 0.25, 0.33)  # facecam stack: on the seam, or just under a hook card on it, first (streamer above, game faces below)
POP_SLOTS_WIDE = (0.86, 0.92, 0.62, 0.25, 0.12)  # 16:9: faces sit mid-frame (streams, podcasts): subtitle band, lower edge, mid under a lower third; top edge last, for a face call filling the frame
WIDE_ZONES = {"story_card": ((0.0, 0.34),), "action_tag": ((0.74, 0.84),), "lower_third": ((0.72, 0.95),), "hook_pop": ((0.05, 0.40),), "react_stamp": ((0.12, 0.42),)}


# vertical share of a 9:16 frame each graphic occupies (from mg.py): a pop caption never shares it
MG_ZONES: dict[str, tuple[tuple[float, float], ...]] = {
    "chat_toast": ((0.52, 0.78),), "star_rating": ((0.64, 0.82),), "buy_cta": ((0.68, 0.88),), "sub_button": ((0.55, 0.80),),
    "word_pop": ((0.38, 0.52),), "hook_pop": ((0.10, 0.40),), "react_stamp": ((0.22, 0.42),), "action_tag": ((0.47, 0.54),), "impact_burst": ((0.26, 0.58),), "meme_caption": ((0.12, 0.24), (0.62, 0.76)),
    "pros_cons": ((0.20, 0.52),), "price_tag": ((0.18, 0.36),), "compare_vs": ((0.14, 0.30),), "comedy_pop": ((0.14, 0.34),),
    "meme_hook": ((0.12, 0.42),), "chapter_pill": ((0.12, 0.20),), "story_card": ((0.0, 0.36),),
}


def _xy(arg: str, dx: float, dy: float) -> dict[str, float]:
    out = {"x": dx, "y": dy}
    for kv in (arg or "").split(","):
        k, _, v = kv.partition(":")
        try:
            out[k.strip()] = float(v)
        except ValueError:
            pass
    return out


def mg_zones(mg, width: int, height: int) -> tuple[tuple[float, float], ...]:
    """Vertical bands (0-1 of the frame) a shot's graphic covers, so a pop caption takes another slot.
    Graphics placed with x:,y: (arrow_point, spotlight, emoji_pop) block where they were put, label included;
    the rest use their fixed 9:16 layout zones."""
    if mg is None:
        return ()
    V = height > width
    a = list(mg.args) + ["", ""]
    if mg.type == "arrow_point":  # ring at y, arrow + label rising ~150 px above it
        y = _xy(a[0], .5, .5)["y"]
        ring, label = (95 if V else 80) / height, (150 + (170 if V else 140)) / height
        return ((y - label, y + ring + 0.01),)
    if mg.type == "spotlight":
        g = _xy(a[0], .5, .5)
        g.setdefault("r", .18)
        r = g.get("r", .18) * min(width, height) / height
        return ((g["y"] - r - 0.03, g["y"] + r + 0.03),)
    if mg.type == "emoji_pop":
        y = _xy(a[1], .72, .30)["y"]
        h = (190 if V else 150) / height
        return ((y - h * 0.7, y + h * 0.7),)
    if mg.type == "hook_pop" and V:  # sized from its text (mg.py: top 13 %, 128 px, 104 px past 16 chars, 0.98 lh)
        def block(t: str, fs: int) -> float:
            per_line = max(1, int(0.84 * width / (0.5 * fs)))  # Impact caps run ~0.5 em a character
            return -(-len(t) // per_line) * fs * 0.98 if t else 0.0
        h = block(a[0], 104 if len(a[0]) > 16 else 128) + (block(a[1], 92 if len(a[1]) > 16 else 112) + 6 if a[1] else 0)
        top = 0.42 if "low" in (a[2] if len(a) > 2 else "").split() else 0.13  # `low`: over the game band, under a facecam seam
        return ((top - 0.03, top + h / height + 0.02),)
    return MG_ZONES.get(mg.type, ()) if V else WIDE_ZONES.get(mg.type, ())


def choose_slots(active, L: dict, width: int, height: int, faces: list[list[list[float]]],
                 blocked: list[tuple[tuple[float, float], ...]] | None = None, stacked: list[bool] | None = None) -> list[float]:
    """Per cue, the first slot whose band covers no face (boxes x,y,w,h,conf in 0-1) and no graphic zone.
    stacked: per cue, its shot is a 9:16 facecam stack (FACECAM_POP_SLOTS)."""
    from .subsafe import MIN_CONF, OVERLAP, _face_cover, _face_hits, _text_x

    bh = L["band_h"] / height
    text_x = (L["ml"] / width, 1 - L["mr"] / width)
    out = []
    sides = (0, 1, 2) if width > height else (0,)  # 16:9 has room to slide a few words to one side; 9:16 has none
    for k, f in enumerate(faces):
        zones = blocked[k] if blocked else ()
        slots = FACECAM_POP_SLOTS if stacked and stacked[k] and height > width else POP_SLOTS if height > width else POP_SLOTS_WIDE
        free = [c for c in slots if not any(min(c + bh / 2, z1) - max(c - bh / 2, z0) > 0.01 for z0, z1 in zones)]
        pick = (free or list(slots))[0]
        tx = _text_x(active[k][2], L, width) if k < len(active) else text_x
        # centred in every slot first, then slid aside (a face call fills the middle, the corner beside it is empty);
        # half C5's threshold: the detector's box moves a few % between the caption-free frame sampled here and
        # the captioned final C5 samples, so a borderline slot (or a face just under C5's confidence) would flip to a fail
        clear = next((c + side * SIDE for side in sides for c in free
                      if not _face_hits(f, (c - bh / 2, c + bh / 2), side_x(tx, side, L, width), OVERLAP / 2, MIN_CONF - 0.15)), None)
        if clear is None and f and free:  # every slot touches a face: cover the least of it (was: the first slot, mid-face)
            clear = min(free, key=lambda c: _face_cover(f, (c - bh / 2, c + bh / 2), side_x(tx, 0, L, width), MIN_CONF - 0.15))
        pick = pick if clear is None else clear
        out.append(pick)
    return out


SIDE = 10.0  # a slot past SIDE carries a sideways dodge: c + 10 = against the left margin, c + 20 = the right one


def slot_parts(v: float) -> tuple[float, int]:
    """(band centre, side) of a slot: side 0 centred, 1 left, 2 right."""
    side = int(v // SIDE)
    return round(v - side * SIDE, 4), side


def side_x(text_x: tuple[float, float], side: int, L: dict, width: int) -> tuple[float, float]:
    """The text's span (0-1 of the width) once slid to `side`."""
    w = text_x[1] - text_x[0]
    if side == 1:
        return (L["ml"] / width, L["ml"] / width + w)
    if side == 2:
        return (1 - L["mr"] / width - w, 1 - L["mr"] / width)
    return text_x


def slot_y(c: float, L: dict, height: int) -> int:
    return max(0, round(height * slot_parts(c)[0] - L["band_h"] / 2) // 2 * 2)


POP_ACCENT = (255, 230, 0, 255)  # active word
POP_SCALES = (1.16, 1.06)  # first frames of a chunk: pop-in, then 1.0
TAG_ACCENT = (255, 214, 10, 255)  # a warmer yellow than POP_ACCENT: reads as gold, not lemon, next to skin and wood
TAG_SCALES = (1.10, 1.04)  # a softer pop-in: the clip, not the caption, is the show


def _render_pop_png(png_path, words: list[str], active: int, fs: int, width: int, band_h: int, max_px: int, tx: int, stroke_w: int,
                    scale: float = 1.0, font_style: str = "pop", preset_name: str = "pop") -> None:
    """One caption chunk, word `active` in the accent colour, heavy stroke + drop shadow, centred at tx."""
    from PIL import Image, ImageDraw, ImageFilter

    tag = font_style == "tag" and preset_name == "pop"
    if tag:
        accent, blur, drop = TAG_ACCENT, 0.035, 0.08
        fill_c, stroke_c = (255, 255, 255, 255), (0, 0, 0, 255)
        actual_font = "tag"
    else:
        preset = POP_PRESETS.get(preset_name, POP_PRESETS["pop"])
        accent, blur, drop = preset["accent"], preset["blur"], preset["drop"]
        fill_c, stroke_c = preset["fill"], preset["stroke_c"]
        actual_font = preset["font"]
    size = max(14, round(fs * scale))
    text = " ".join(words)
    font = _load_font(actual_font, size, text)
    d = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    sw = max(3, round(stroke_w * scale))
    while size > 14 and d.textbbox((0, 0), text, font=font, stroke_width=sw)[2] > max_px:
        size -= 2
        font = _load_font(actual_font, size, text)
    space = d.textlength(" ", font=font)
    widths = [d.textlength(w, font=font) for w in words]
    total = sum(widths) + space * (len(words) - 1)
    x, y = tx - total / 2, band_h / 2
    im = Image.new("RGBA", (width, band_h), (0, 0, 0, 0))
    shad = Image.new("RGBA", (width, band_h), (0, 0, 0, 0))
    ds, di = ImageDraw.Draw(shad), ImageDraw.Draw(im)
    for k, (w, wd) in enumerate(zip(words, widths)):
        ds.text((x, y + size * drop), w, font=font, fill=(0, 0, 0, 200), anchor="lm", stroke_width=sw + 2, stroke_fill=(0, 0, 0, 200))
        di.text((x, y), w, font=font, fill=accent if k == active else fill_c, anchor="lm", stroke_width=sw, stroke_fill=stroke_c)
        x += wd + space
    Image.alpha_composite(shad.filter(ImageFilter.GaussianBlur(radius=max(2, size * blur))), im).save(png_path)


def _pop_entries(active_cues, d, L, width: int, fps: int, slots: list[float] | None = None, height: int = 0) -> list[tuple[object, float]]:
    """Concat entries for pop captions: per chunk, a pop-in (2 frames) then one image per spoken word.
    With `slots`, every image is the full frame with the band at that cue's slot (captions dodge faces)."""
    from PIL import Image

    band_h, ml, mr, fs = L["band_h"], L["ml"], L["mr"], L["fs"]
    max_px, tx = max(100, width - ml - mr), (ml + (width - mr)) // 2
    blank = d / "blank.png"
    Image.new("RGBA", (width, height if slots else band_h), (0, 0, 0, 0)).save(blank)
    entries, cur, n = [], 0.0, 0
    preset_name = L.get("preset", "pop")
    if L.get("tag"):
        font_style, scales = "tag", TAG_SCALES
    else:
        font_style = "pop"
        scales = POP_PRESETS.get(preset_name, POP_PRESETS["pop"])["scales"]

    def _place(png, ci: int, txt: str) -> None:
        if not slots:
            return
        from .subsafe import _text_x

        band = Image.open(png)
        full = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        tx0 = _text_x(txt, L, width)
        dx = round((side_x(tx0, slot_parts(slots[ci])[1], L, width)[0] - tx0[0]) * width)
        full.paste(band, (dx, slot_y(slots[ci], L, height)), band)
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
                for sc in scales:
                    n += 1
                    png = d / f"cue_{n:05d}.png"
                    _render_pop_png(png, words, 0, fs, width, band_h, max_px, tx, L["stroke_w"], sc, font_style, preset_name)
                    _place(png, ci, txt)
                    entries.append((png, frame))
                t -= frame * len(scales)
            n += 1
            png = d / f"cue_{n:05d}.png"
            _render_pop_png(png, words, k, fs, width, band_h, max_px, tx, L["stroke_w"], 1.0, font_style, preset_name)
            _place(png, ci, txt)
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
    if is_pop_style(style):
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
        col = (*L["colors"][idx - 1], 255) if "colors" in L else fill
        _render_cue_png(png, txt, style, fs, wrap_w, width, band_h, max_px, tx, col, stroke_c, stroke_w)
        entries.append((png, dur))
        cur = a + dur
    if tl.duration - cur > 0.02:
        entries.append((blank, tl.duration - cur))

    cat = d / "subs.concat.txt"
    cat.write_text("".join([f"file '{p}'\nduration {dur:.4f}\n" for p, dur in entries] + [f"file '{entries[-1][0]}'\n"]))
    return cat, band_y
