"""`ct fetch`: public-domain / CC0 media with provenance, never unlabelled downloads.

Sources (all public APIs, no keys):
  ia      Internet Archive items (feature_films, prelinger, ...): metadata API, picks
          the largest h.264 MP4 derivative unless --pick names a file
  commons Wikimedia Commons files whose license metadata says Public domain or CC0
  nasa    NASA Image and Video Library (NASA media is generally not copyrighted;
          the API marks exceptions, which we skip)

Every download gets `<file>.rights.toon` (rights, license URL, source page, fetched
date) next to it; `ct ingest` reads it, lint's fair-use guard uses it.

Caveat we print, because it bites recap channels: "public domain" on the source is a
claim by the uploader. Restorations can carry new copyright, and Content ID often
holds bogus claims on popular PD films; keep the source URL to dispute with.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path

UA = "cinetoken-fetch/0.2 (open-source video tool)"
PD_LICENSES = ("publicdomain", "/zero/", "cc0")


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def _download(url: str, dest: Path, log=print) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
        log(f"  {dest.name}: {got / 1e6:.0f} MB" + (f" of {total / 1e6:.0f}" if total else ""))
    tmp.replace(dest)
    return dest


def _sidecar(dest: Path, rights: str, license_url: str, source: str, kind: str | None = None, title: str = "") -> None:
    lines = [f"rights: {rights}", f"license: \"{license_url}\"", f"source: \"{source}\"", f"title: \"{title}\"",
             f"fetched: {_dt.date.today().isoformat()}"] + ([f"kind: {kind}"] if kind else [])
    dest.with_name(dest.name + ".rights.toon").write_text("\n".join(lines) + "\n")


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:48] or "item"


def ia_search(query: str, collection: str = "feature_films", rows: int = 10) -> list[dict]:
    q = f"({query}) AND mediatype:movies" + (f" AND collection:{collection}" if collection else "")
    url = "https://archive.org/advancedsearch.php?" + urllib.parse.urlencode({"q": q, "fl[]": ["identifier", "title", "year", "downloads", "licenseurl"], "rows": rows, "output": "json", "sort[]": "downloads desc"}, doseq=True)
    return _get(url)["response"]["docs"]


def ia_fetch(identifier: str, to: Path, pick: str | None = None, kind: str | None = "film", log=print) -> Path:
    meta = _get(f"https://archive.org/metadata/{urllib.parse.quote(identifier)}")
    md = meta.get("metadata", {})
    lic = str(md.get("licenseurl", ""))
    files = [f for f in meta.get("files", []) if f["name"].lower().endswith(".mp4")]
    if pick:
        files = [f for f in files if pick.lower() in f["name"].lower()]
    if not files:
        raise ValueError(f"no mp4 in {identifier}" + (f" matching {pick!r}" if pick else ""))
    best = max(files, key=lambda f: (int(f.get("height") or 0), int(f.get("size") or 0)))
    dest = to / f"{_slug(str(md.get('title', identifier)))}.mp4"
    if not any(k in lic.lower() for k in PD_LICENSES):
        log(f"  warning: {identifier} carries no public-domain/CC0 license URL ({lic or 'none'}); tagged fair_use")
    log(f"  {best['name']} {int(best.get('size', 0)) / 1e6:.0f} MB {best.get('height')}p")
    _download(f"https://archive.org/download/{urllib.parse.quote(identifier)}/{urllib.parse.quote(best['name'])}", dest, log)
    rights = "public_domain" if any(k in lic.lower() for k in PD_LICENSES) else "fair_use"
    _sidecar(dest, rights, lic, f"https://archive.org/details/{identifier}", kind, str(md.get("title", "")))
    return dest


def commons_fetch(query: str, to: Path, n: int = 5, media: str = "image", log=print) -> list[Path]:
    ext = r"\.(jpe?g|png|tiff?)$" if media == "image" else r"\.(webm|ogv|mp4)$"
    url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({
        "action": "query", "format": "json", "generator": "search", "gsrnamespace": 6, "gsrsearch": query, "gsrlimit": 40,
        "prop": "imageinfo", "iiprop": "url|extmetadata|size"})
    pages = (_get(url).get("query") or {}).get("pages", {})
    out = []
    for pg in sorted(pages.values(), key=lambda p: p.get("index", 0)):
        info = (pg.get("imageinfo") or [{}])[0]
        em = info.get("extmetadata", {})
        lic = (em.get("LicenseShortName", {}).get("value", "") + " " + em.get("LicenseUrl", {}).get("value", "")).strip()
        if not re.search(ext, pg.get("title", ""), re.I):
            continue
        if not re.search(r"public domain|cc0|pdm", lic, re.I):
            continue
        name = _slug(re.sub(r"^File:", "", pg["title"]).rsplit(".", 1)[0]) + "." + pg["title"].rsplit(".", 1)[1].lower()
        dest = _download(info["url"], to / name, log)
        _sidecar(dest, "public_domain" if "public" in lic.lower() else "cc0", em.get("LicenseUrl", {}).get("value", lic), info.get("descriptionurl", ""), None, pg["title"])
        out.append(dest)
        if len(out) >= n:
            break
    return out


def nasa_fetch(query: str, to: Path, n: int = 3, media: str = "video", log=print) -> list[Path]:
    url = "https://images-api.nasa.gov/search?" + urllib.parse.urlencode({"q": query, "media_type": media})
    items = _get(url)["collection"]["items"]
    out = []
    for it in items:
        d = it["data"][0]
        if "copyright" in json.dumps(d).lower():
            continue  # NASA marks third-party material; skip it
        assets = _get(it["href"])
        cands = [u for u in assets if re.search(r"~(orig|large|medium)\.(mp4|jpg|png)$", u)]
        if not cands:
            continue
        u = sorted(cands, key=lambda s: ("orig" not in s, "large" not in s))[0].replace("http://", "https://")
        dest = _download(u, to / f"nasa_{_slug(d.get('nasa_id', 'item'))}.{u.rsplit('.', 1)[1]}", log)
        _sidecar(dest, "public_domain", "https://www.nasa.gov/nasa-brand-center/images-and-media/", f"https://images.nasa.gov/details/{d.get('nasa_id')}", None, d.get("title", ""))
        out.append(dest)
        if len(out) >= n:
            break
    return out
