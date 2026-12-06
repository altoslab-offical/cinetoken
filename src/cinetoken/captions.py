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


def _wrap(text: str, width: int = 42) -> str:
    if len(text) <= width:
        return text
    words, best = text.split(), None
    for k in range(1, len(words)):  # the most even two-line split
        a, b = " ".join(words[:k]), " ".join(words[k:])
        if len(a) <= width + 6 and len(b) <= width + 6:
            score = abs(len(a) - len(b))
            if best is None or score < best[0]:
                best = (score, a, b)
    return f"{best[1]}\n{best[2]}" if best else text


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


def _balanced(run: list) -> list[list]:
    """Split one sentence into the fewest cues that fit (<= 84 chars, <= 6 s), cut points near equal length and
    pulled to a comma when one is close, so no cue is a one-word orphan."""
    text_len = len(" ".join(w[2] for w in run))
    n = max(1, -(-text_len // MAX_CHARS), int(-(-(run[-1][1] - run[0][0]) // MAX_DUR)))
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


def cues(edit: Edit, tl: Timeline, ingest: Ingest) -> list[tuple[float, float, str]]:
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
        for chunk in _balanced(run):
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
