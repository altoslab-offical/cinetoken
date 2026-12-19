"""Market data: what other channels' Shorts get, from public pages only (titles and view counts; no video download).

Owner 2026-12-12: "don't only look at our own numbers, study what others in the market make and optimize from it".
Method: a channel's Shorts page lists its ~48 newest Shorts with view counts. Comparing a channel's hits with its
own misses cancels channel size (a 2M-subscriber channel's flop still outviews our hit), so every Short is scored
as views / its channel's median (`lift`). `report` then compares title features of the top quarter (lift >= 2) with
the bottom quarter (lift <= 0.5) per niche. The same top and bottom lists feed `ct bench` for edit grammar.

Polite by design: one request per channel page, 2 s apart, a normal browser user agent, no cookies, no login.
Labels: everything here is OBSERVED public data; any "why" drawn from it is INFERRED and says so in the report.
"""

from __future__ import annotations

import json
import re
import statistics
import time
import urllib.request
from pathlib import Path

UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131 Safari/537.36"
_MULT = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "k": 1e3, "m": 1e6, "b": 1e9}
_VIEWS = re.compile(r"([\d.,]+)\s*(thousand|million|billion|[kmb])?\s+views?", re.I)
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")


def parse_views(text: str) -> int | None:
    """'..., 20 thousand views - play Short' -> 20000; '1.2M views' -> 1200000; '1,234 views' -> 1234."""
    m = _VIEWS.search(text or "")
    if not m:
        return 1 if re.search(r"\bno views\b", text or "", re.I) else None
    n = float(m[1].replace(",", ""))
    return int(round(n * _MULT.get((m[2] or "").lower(), 1)))


def _walk(o, out: list) -> None:
    if isinstance(o, dict):
        v = o.get("shortsLockupViewModel")
        if v:
            vid = v.get("onTap", {}).get("innertubeCommand", {}).get("reelWatchEndpoint", {}).get("videoId")
            acc = v.get("accessibilityText", "")
            title = v.get("overlayMetadata", {}).get("primaryText", {}).get("content") or acc.rsplit(",", 1)[0]
            out.append({"id": vid, "title": title, "views": parse_views(acc)})
        for x in o.values():
            _walk(x, out)
    elif isinstance(o, list):
        for x in o:
            _walk(x, out)


def parse_shorts_page(html: str) -> list[dict]:
    """Shorts (id, title, views) from a channel's /shorts page HTML, newest first."""
    m = re.search(r"var ytInitialData = (\{.*?\});</script>", html, re.S)
    if not m:
        return []
    out: list[dict] = []
    _walk(json.loads(m[1]), out)
    seen, uniq = set(), []
    for s in out:
        if s["id"] and s["id"] not in seen:
            seen.add(s["id"])
            uniq.append(s)
    return uniq


def fetch_channel(handle: str) -> list[dict]:
    url = f"https://www.youtube.com/{handle.lstrip('/')}/shorts" if handle.startswith("@") else f"https://www.youtube.com/channel/{handle}/shorts"
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return parse_shorts_page(r.read().decode("utf-8", "replace"))


def with_lift(shorts: list[dict]) -> list[dict]:
    """Add lift = views / median views of the channel's listed Shorts (skips the 3 newest: still climbing)."""
    settled = [s for s in shorts[3:] if s.get("views")]
    if len(settled) < 8:
        return []
    med = statistics.median(s["views"] for s in settled)
    return [{**s, "lift": round(s["views"] / med, 2)} for s in settled]


NAME_FIRST = re.compile(r"^(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s|'s\b)")


def title_features(t: str) -> dict:
    words = t.split()
    return {"chars": len(t), "words": len(words), "emoji": len(EMOJI.findall(t)), "has_number": bool(re.search(r"\d", t)),
            "question": "?" in t, "exclaim": "!" in t, "caps_words": sum(1 for w in words if len(w) > 2 and w.isupper()),
            "name_first": bool(NAME_FIRST.match(t)), "quote": bool(re.search(r"[\"“”]", t)),
            "second_person": bool(re.search(r"\b(you|your)\b", t, re.I))}


def collect(niches: dict[str, list[str]], out: Path, pause: float = 2.0) -> dict:
    """niches: {niche: [channel handles]} -> {niche: {handle: [shorts with lift]}}, saved as JSON."""
    data: dict = json.loads(out.read_text()) if out.exists() else {}
    for niche, handles in niches.items():
        for h in handles:
            try:
                rows = with_lift(fetch_channel(h))
            except Exception as e:  # one dead channel never stops the scan
                print(f"skip {h}: {str(e)[:80]}")
                continue
            data.setdefault(niche, {})[h] = rows
            print(f"{niche:8} {h:28} {len(rows):3} Shorts" + (f", median {statistics.median(r['views'] for r in rows):,.0f}" if rows else ""))
            time.sleep(pause)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    return data


MIN_MEDIAN = 1000  # a channel whose Shorts median is under this has no audience yet: its "hits" are noise


STOP = set("the a an and of to in for on at is it his her he she him they with by from this that was are be as or my your i you me we our just its into out up so how what when why who".split())


def topic_words(hits: list[dict], miss: list[dict], min_hits: int = 8) -> list[tuple[str, float, float]]:
    """Words whose share of hit titles most exceeds their share of miss titles (add-one smoothed ratio)."""
    def bag(rows):
        return [set(w for w in re.findall(r"[a-z0-9']+", r["title"].lower()) if w not in STOP and not w.startswith("#") and len(w) > 2) for r in rows]
    bh, bm = bag(hits), bag(miss)
    vocab = set().union(*bh) if bh else set()
    out = []
    for w in vocab:
        nh, nm = sum(w in b for b in bh), sum(w in b for b in bm)
        if nh >= min_hits:
            out.append((w, nh / len(bh), nm / max(1, len(bm)), (nh + 1) / (len(bh) + 2) / ((nm + 1) / (len(bm) + 2))))
    return [(w, a, b) for w, a, b, r in sorted(out, key=lambda x: -x[3])]


def report(data: dict) -> str:
    """Per niche: title features of hits (lift >= 2) vs misses (lift <= 0.5), and the top hits by lift.
    Channels with a median under MIN_MEDIAN views are left out."""
    lines = []
    for niche, chans in data.items():
        chans = {h: rs for h, rs in chans.items() if rs and statistics.median(r["views"] for r in rs) >= MIN_MEDIAN}
        rows = [r for rs in chans.values() for r in rs]
        hits, miss = [r for r in rows if r["lift"] >= 2], [r for r in rows if r["lift"] <= 0.5]
        lines.append(f"## {niche}: {len(chans)} channels, {len(rows)} Shorts, {len(hits)} hits (>= 2x channel median), {len(miss)} misses (<= 0.5x)")
        if len(hits) < 5 or len(miss) < 5:
            lines.append("too few hits or misses to compare\n")
            continue
        fh, fm = [title_features(r["title"]) for r in hits], [title_features(r["title"]) for r in miss]
        lines.append("| feature | hits | misses |\n|---|---|---|")
        for k in fh[0]:
            a = statistics.mean(float(f[k]) for f in fh)
            b = statistics.mean(float(f[k]) for f in fm)
            lines.append(f"| {k} | {a:.2f} | {b:.2f} |")
        lines.append("\nWords in hits more than misses (share of titles, min 8 hit titles; INFERRED: topics, not causes):")
        for w, a, b in topic_words(hits, miss)[:15]:
            lines.append(f"- {w}: {a:.0%} of hits vs {b:.0%} of misses")
        lines.append("\nTop hits by lift:")
        for r in sorted(hits, key=lambda r: -r["lift"])[:12]:
            lines.append(f"- {r['lift']:>5}x {r['views']:>10,}  {r['title']}  (youtu.be/{r['id']})")
        lines.append("")
    return "\n".join(lines)


def pick(data: dict, niche: str, n: int = 8, match: str | None = None) -> tuple[list[dict], list[dict]]:
    """The n highest-lift hits and n lowest-lift misses of a niche, at most 2 of each per channel (one viral
    channel must not define the niche's style). `match`: only titles matching this regex (e.g. "gta" keeps
    a gaming channel's other games out of a GTA benchmark)."""
    chans = {h: rs for h, rs in data.get(niche, {}).items() if rs and statistics.median(r["views"] for r in rs) >= MIN_MEDIAN}

    def take(rows: list[dict]) -> list[dict]:
        per: dict[str, int] = {}
        out = []
        for h, r in rows:
            if per.get(h, 0) < 2:
                per[h] = per.get(h, 0) + 1
                out.append({**r, "channel": h})
            if len(out) >= n:
                break
        return out

    rows = [(h, r) for h, rs in chans.items() for r in rs if not match or re.search(match, r["title"], re.I)]
    return (take(sorted([x for x in rows if x[1]["lift"] >= 2], key=lambda x: -x[1]["lift"])),
            take(sorted([x for x in rows if x[1]["lift"] <= 0.5], key=lambda x: x[1]["lift"])))


def bench_market(rows: list[dict], work: Path, pause: float = 3.0) -> list[dict]:
    """Download each Short at <= 360p into `work`, measure its edit grammar (bench.measure), delete the file.
    Returns rows with a `m` dict of measures. Analysis only: nothing downloaded here is ever cut or published."""
    import subprocess

    from . import bench

    work.mkdir(parents=True, exist_ok=True)
    out = []
    for r in rows:
        f = work / f"{r['id']}.mp4"
        subprocess.run(["yt-dlp", "-q", "--no-warnings", "-f", "b[height<=360]/bv*[height<=360]+ba/b", "--merge-output-format", "mp4",
                        "-o", str(f), "--", f"https://www.youtube.com/shorts/{r['id']}"], capture_output=True)
        if f.exists():
            try:
                out.append({**r, "m": bench.measure(f, log=lambda *a, **k: None)})
            finally:
                f.unlink(missing_ok=True)
        time.sleep(pause)
    return out


def grammar_table(hits: list[dict], miss: list[dict]) -> str:
    """Median of each edit measure for hits vs misses (bench metric names)."""
    keys = [k for k in (hits or miss or [{"m": {}}])[0]["m"]]
    lines = ["| measure | hits | misses |", "|---|---|---|"]
    for k in keys:
        a = [h["m"][k] for h in hits if isinstance(h["m"].get(k), (int, float))]
        b = [h["m"][k] for h in miss if isinstance(h["m"].get(k), (int, float))]
        if a and b:
            lines.append(f"| {k} | {statistics.median(a):.2f} | {statistics.median(b):.2f} |")
    return "\n".join(lines)
