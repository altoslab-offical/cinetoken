"""CineDSL front-end: text -> Edit IR, collecting every problem as an Issue.

The document is TOON-shaped (key: value meta, one `shots[N]{fields}:` table) but the
parser is our own and deliberately forgiving about things agents get wrong and that
carry no ambiguity:

* `#s01`, `#clip_x`  -> the `#` is dropped (in strict TOON a leading # is a comment)
* `meta:` block      -> flattened; `fair_use_guard` == `guard`; `talk` column == `at`
* quoted text inside a cell (`hook_title:"A, B"`) never splits on its commas
* aliases (push.s, j.4, whip.l, title, hit ...) map to canonical codes; `ct fmt` rewrites
* row count in `shots[N]` is advisory (fmt fixes it)

Parsing never raises on user input; it returns (edit_or_None, issues).
"""

from __future__ import annotations

import re

from . import catalog
from .issues import Issue
from .model import Anchor, Bgm, Cut, Edit, Mg, Sfx, Shot, VisRef

META_KEYS = {"v", "title", "rig", "aspect", "fps", "pace", "burn_subs", "bench", "denoise", "gold", "bgm", "drop", "guard", "look", "stage_3d", "mode", "vo", "score"}
META_ALIASES = {"fair_use_guard": "guard", "version": "v", "stage": "stage_3d", "stage3d": "stage_3d"}
REQUIRED_FIELDS = ("at", "vis", "cam", "cut")
OPTIONAL_FIELDS = ("mg", "sfx", "zh")
FIELD_ALIASES = {"sub": "zh", "cap": "zh", "zh_sub": "zh", "talk": "at", "anchor": "at", "audio": "at", "visual": "vis", "camera": "cam", "cam_3d": "cam", "transition": "cut",
                 "mg_3d": "mg", "fx_mg": "mg", "fx": "sfx"}
NULL = {"_", "", "-", "none"}
BUILTIN_VIS = {"talk", "black", "paper"}
DEFAULT_GAP = 2.0

_HEADER = re.compile(r"^shots\[(\d+)[^\]]*\]\{([^}]*)\}:\s*$")
_SID = re.compile(r"^s(\d+)$")
_AT_RANGE = re.compile(r"^(s\d+)(?:(?:-|\.\.)(s\d+))?$")
_AT_PART = re.compile(r"^(s\d+):(\d)/(\d)$")
_AT_GAP = re.compile(r"^[_\-]?~(\d+(?:\.\d+)?)s?$")
_AT_LINE = re.compile(r"^@([A-Za-z0-9_][A-Za-z0-9_.\-]*?)@([0-9:.]+)~(\d+(?:\.\d+)?)s?(?:\|stem:([a-z_]+))?$")
STEMS = {"vocal_only": "vocals", "vocals": "vocals", "dialogue": "vocals", "full": "full", "off": "full", "mix": "full"}
_VIS = re.compile(r"^([A-Za-z0-9_][A-Za-z0-9_.\-]*?)(?:@([0-9:.]+))?$")
_FPS = {24, 25, 30, 50, 60}


# ---------------------------------------------------------------- low-level lexing

def split_cells(row: str) -> list[str]:
    """Comma split that respects double quotes (backslash escapes inside quotes)."""
    cells, buf, q, esc = [], [], False, False
    for ch in row:
        if esc:
            buf.append(ch)
            esc = False
        elif ch == "\\" and q:
            buf.append(ch)
            esc = True
        elif ch == '"':
            q = not q
            buf.append(ch)
        elif ch == "," and not q:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    cells.append("".join(buf).strip())
    return cells


def unquote(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return s


def _strip_hash(s: str) -> str:
    """`#s01` -> `s01`, `#clip+#still` -> `clip+still`; leaves quoted text alone."""
    out, q = [], False
    for i, ch in enumerate(s):
        if ch == '"':
            q = not q
        if ch == "#" and not q and (i == 0 or s[i - 1] in "+,|: .-") and i + 1 < len(s) and (s[i + 1].isalnum() or s[i + 1] == "_"):
            continue
        out.append(ch)
    return "".join(out)


def _is_comment(line: str) -> bool:
    t = line.strip()
    return t.startswith("#") and (len(t) == 1 or not (t[1].isalnum() or t[1] == "_"))


def parse_time(s: str) -> float | None:
    """12.5 | 1:23 | 1:23:45.5 -> seconds."""
    try:
        parts = [float(x) for x in s.split(":")]
    except ValueError:
        return None
    if not 1 <= len(parts) <= 3:
        return None
    t = 0.0
    for p in parts:
        t = t * 60 + p
    return t


def fmt_time(t: float) -> str:
    if t < 60:
        return f"{t:.2f}".rstrip("0").rstrip(".") or "0"
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    sec = f"{s:05.2f}".rstrip("0").rstrip(".")
    if len(sec.split(".")[0]) < 2:
        sec = "0" + sec
    return f"{int(h)}:{int(m):02d}:{sec}" if h else f"{int(m)}:{sec}"


def sid_num(s: str) -> int | None:
    m = _SID.match(s)
    return int(m[1]) if m else None


# ---------------------------------------------------------------- document

def _split_doc(text: str) -> tuple[dict[str, str], list[str] | None, list[tuple[int, str]], list[Issue]]:
    """-> (meta key->raw value, header fields or None, [(line_no, row text)], issues)."""
    issues: list[Issue] = []
    meta: dict[str, str] = {}
    fields: list[str] | None = None
    rows: list[tuple[int, str]] = []
    declared = None
    in_rows = False
    for ln, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip() or _is_comment(raw):
            continue
        line = _strip_hash(raw.rstrip())
        stripped = line.strip()
        indented = line[:1] in (" ", "\t")
        if in_rows and indented:
            rows.append((ln, stripped))
            continue
        in_rows = False
        if m := _HEADER.match(stripped):
            declared = int(m[1])
            fields = [FIELD_ALIASES.get(f.strip(), f.strip()) for f in m[2].split(",")]
            in_rows = True
            continue
        if stripped in ("meta:", "meta: {}"):
            continue
        key, sep, val = stripped.partition(":")
        if not sep:
            issues.append(Issue("E004", f"line {ln}: expected `key: value`", value=stripped[:40]))
            continue
        key = key.strip()
        if m := re.match(r"^(\w+)\[\d*\]$", key):  # drop[3]: a,b,c
            key = m[1]
        meta[META_ALIASES.get(key, key)] = val.strip()
    if declared is not None and declared != len(rows):
        issues.append(Issue("I202", f"shots[{declared}] declares {declared} rows, found {len(rows)} (ct fmt fixes)"))
    return meta, fields, rows, issues


def parse(text: str) -> tuple[Edit | None, list[Issue]]:
    meta, fields, rows, issues = _split_doc(text)
    edit = Edit()
    for k, raw in meta.items():
        val = unquote(raw)
        if k not in META_KEYS:
            issues.append(Issue("E001", "unknown meta key", field=k, hints=catalog.suggest(k, sorted(META_KEYS))))
        elif k == "v" and val not in ("1", "2"):
            issues.append(Issue("E001", "unsupported CineDSL version", field="v", value=val, hints=["2"]))
        elif k == "title":
            edit.title = val
        elif k == "rig":
            from .rigs import rig_names

            if val in rig_names():
                edit.rig = val
            else:
                issues.append(Issue("E001", "unknown rig", field="rig", value=val, hints=catalog.suggest(val, rig_names())))
        elif k == "aspect":
            val = re.sub(r"^(\d+)\s*[x×/]\s*(\d+)$", r"\1:\2", val)
            if val in catalog.ASPECTS:
                edit.aspect = val
            else:
                issues.append(Issue("E001", "unknown aspect", field="aspect", value=val, hints=list(catalog.ASPECTS)))
        elif k == "fps":
            if val.isdigit() and int(val) in _FPS:
                edit.fps = int(val)
            else:
                issues.append(Issue("E001", "unsupported fps", field="fps", value=val, hints=[str(x) for x in sorted(_FPS)]))
        elif k == "pace":
            if val in ("tight", "natural"):
                edit.pace = val  # type: ignore[assignment]
            else:
                issues.append(Issue("E001", "unknown pace", field="pace", value=val, hints=["tight", "natural"]))
        elif k == "denoise":
            if val in ("on", "off", "true", "false", "yes", "no"):
                edit.denoise = val in ("on", "true", "yes")
            else:
                issues.append(Issue("E001", "denoise is on or off", field="denoise", value=val, hints=["on", "off"]))
        elif k == "bench":
            if re.fullmatch(r"[A-Za-z0-9_\-]+", val or ""):
                edit.bench = val
            else:
                issues.append(Issue("E001", "bench must be a profile name (letters, digits, _ -)", field="bench", value=val))
        elif k == "gold":
            if re.fullmatch(r"[A-Za-z0-9_\-]+", val or ""):
                edit.gold = val
            else:
                issues.append(Issue("E001", "gold must be a profile name (letters, digits, _ -)", field="gold", value=val))
        elif k == "burn_subs":
            valid_subs = ("none", "cinema", "trailer", "pop", "pop:bold", "pop:clean", "pop:neon", "pop:cinema", "tag", "zh")
            if val in valid_subs:
                edit.burn_subs = val  # type: ignore[assignment]
            else:
                issues.append(Issue("E001", "unknown burn_subs", field="burn_subs", value=val, hints=list(valid_subs)))
        elif k == "guard":
            if val in ("strict", "rights", "off"):
                edit.guard = val  # type: ignore[assignment]
            else:
                issues.append(Issue("E001", "unknown guard", field="guard", value=val, hints=["strict", "rights", "off"]))
        elif k == "bgm":
            edit.bgm, bi = _parse_bgm(val)
            issues += bi
        elif k == "vo":
            edit.vo = val.lstrip("#") or None
        elif k == "score":
            for part in [x.strip() for x in val.split(",") if x.strip()]:
                sid, sep, mid = part.partition(":")
                if not sep or not sid.strip() or not mid.strip():
                    issues.append(Issue("E001", "score entries are sentence:music", field="score", value=part, hints=["score: s12:drone_tense,s40:pulse_low"]))
                else:
                    edit.score.append((sid.strip().lstrip("#"), mid.strip().lstrip("#")))
        elif k == "drop":
            edit.drop = [sid for x in val.split(",") if x.strip() for sid in _sid_range(x.strip().lstrip("#"))]
        elif k == "look":
            issues.append(Issue("I203", "look is set by the rig; ignored", field="look", value=val))
        elif k == "mode":
            m = catalog.MODE_ALIASES.get(val, val)
            if m not in catalog.MODES:
                issues.append(Issue("E001", "unknown mode", field="mode", value=val, hints=sorted(catalog.MODES)))
            else:
                edit.mode = m
                if catalog.MODES[m] != "ready":
                    issues.append(Issue("W199", f"mode {m} is {catalog.MODES[m]}: its own effects are substituted (ct catalog mode)", field="mode", value=val))
        elif k == "stage_3d":
            if val in catalog.STAGES_3D:
                edit.stage_3d = val
            else:
                issues.append(Issue("E001", "unknown stage_3d", field="stage_3d", value=val, hints=sorted(catalog.STAGES_3D)))

    if fields is None:
        issues.append(Issue("E004", "missing shots table", hints=["shots[N]{at,vis,cam,cut,mg,sfx}:"]))
        return edit, issues
    for f in fields:
        if f not in REQUIRED_FIELDS + OPTIONAL_FIELDS:
            issues.append(Issue("E001", "unknown shot field", field=f, hints=catalog.suggest(f, list(REQUIRED_FIELDS + OPTIONAL_FIELDS))))
    for f in REQUIRED_FIELDS:
        if f not in fields:
            issues.append(Issue("E004", "missing required shot field", field=f))
    if any(i.code == "E004" for i in issues):
        return edit, issues

    for n, (_, line) in enumerate(rows, start=1):
        cells = split_cells(line)
        if len(cells) != len(fields):
            issues.append(Issue("E004", f"row has {len(cells)} cells, header has {len(fields)}", row=n, value=line[:48],
                                hints=["quote text that contains commas: kw_pop:\"A, B\""]))
            continue
        shot, si = parse_row(n, dict(zip(fields, cells)))
        issues += si
        if shot is not None:
            edit.shots.append(shot)
    if edit.mode == "variety-streamer":  # a stream's crowd, game and room sound is the show: keep the full mix
        for sh in edit.shots:
            if sh.at.line_media and not sh.at.stem_set:
                sh.at.stem = "full"
                if sh.vis is not None and sh.vis.line:
                    sh.vis.stem = "full"
    return edit, issues


def _norm_sid(s: str) -> str:
    return s


def _sid_range(s: str) -> list[str]:
    """`s136-s289` (or `s136-289`) -> every id in between, zero-padded like the first one."""
    m = re.fullmatch(r"s(\d+)-s?(\d+)", s)
    if not m or int(m.group(2)) < int(m.group(1)):
        return [_norm_sid(s)]
    w = len(m.group(1))
    return [f"s{i:0{w}d}" for i in range(int(m.group(1)), int(m.group(2)) + 1)]


def _sid_runs(ids: list[str]) -> list[str]:
    """Inverse of _sid_range for the formatter: consecutive ids collapse to `a-b`."""
    out: list[str] = []
    run: list[str] = []

    def flush():
        if len(run) >= 3:
            out.append(f"{run[0]}-{run[-1]}")
        else:
            out.extend(run)
        run.clear()

    for sid in ids:
        m = re.fullmatch(r"s(\d+)", sid)
        prev = re.fullmatch(r"s(\d+)", run[-1]) if run else None
        if m and prev and int(m.group(1)) == int(prev.group(1)) + 1 and len(m.group(1)) == len(prev.group(1)):
            run.append(sid)
            continue
        flush()
        if m:
            run.append(sid)
        else:
            out.append(sid)
    flush()
    return out


def _parse_bgm(s: str) -> tuple[Bgm | None, list[Issue]]:
    if s in NULL:
        return None, []
    parts = [p.strip() for p in s.split("|")]
    bgm = Bgm(id=parts[0].lstrip("#"))
    issues: list[Issue] = []
    for p in parts[1:]:
        k, sep, v = p.partition("=")
        if not sep:
            k, _, v = p.partition(":")
        v = {"eq_carve": "carve", "on": "beat"}.get(v, v)
        if k == "duck" and v in ("carve", "broad", "off"):
            bgm.duck = v  # type: ignore[assignment]
        elif k in ("snap", "beat_snap") and v in ("beat", "off"):
            bgm.snap = v  # type: ignore[assignment]
        elif k == "gain":
            try:
                bgm.gain_db = float(v.replace("dB", ""))
            except ValueError:
                issues.append(Issue("E001", "bgm gain must be a dB number", field="bgm", value=p, hints=["gain=-18"]))
        elif k == "bed":
            issues.append(Issue("I203", "bed: use sfx amb_drone/amb_rain on the shots that need it", field="bgm", value=p))
        else:
            issues.append(Issue("E001", "unknown bgm option", field="bgm", value=p, hints=["duck=carve|broad|off", "gain=-18"]))
    return bgm, issues


# ---------------------------------------------------------------- one row

def parse_anchor(s: str) -> tuple[Anchor | None, Issue | None]:
    if m := _AT_RANGE.match(s):
        return Anchor(kind="talk", first=m[1], last=m[2] or m[1]), None
    if m := _AT_PART.match(s):
        k, n = int(m[2]), int(m[3])
        if not 1 <= k <= n or not 2 <= n <= 6:
            return None, Issue("E001", "sentence part must be k/n with 1<=k<=n, 2<=n<=6", field="at", value=s, hints=[f"{m[1]}:1/2"])
        return Anchor(kind="talk", first=m[1], last=m[1], part=k, parts=n), None
    if m := _AT_GAP.match(s):
        return Anchor(kind="gap", seconds=float(m[1])), None
    if m := _AT_LINE.match(s):
        t = parse_time(m[2])
        stem = STEMS.get(m[4] or "vocals")
        if t is None or stem is None:
            return None, Issue("E001", "bad line anchor", field="at", value=s, hints=["@f_film@44:03.92~1.66", "@f_film@44:03.92~1.66|stem:full"])
        return Anchor(kind="gap", seconds=float(m[3]), line_media=m[1], line_in=t, stem=stem, stem_set=m[4] is not None), None
    if s in NULL:
        return Anchor(kind="gap", seconds=DEFAULT_GAP), Issue("W110", f"no anchor: {DEFAULT_GAP:g}s gap assumed", field="at", hints=["_~2.5"])
    return None, Issue("E001", "bad anchor", field="at", value=s, hints=["s05", "s05-s07", "s05:1/2", "_~2.5", "@f_film@44:03.92~1.66"])


def parse_vis(s: str) -> tuple[VisRef | None, list[Issue]]:
    issues: list[Issue] = []
    if "+" in s:  # split screen: each side carries its own options (a|still+b)
        a, _, b = s.partition("+")
        v1, i1 = parse_vis(a.strip())
        v2, i2 = parse_vis(b.strip())
        if v1 and v2:
            v1.id2 = v2
        return v1, i1 + i2
    main, *opts = [p.strip() for p in s.split("|")]
    m = _VIS.match(main)
    if not m:
        return None, [Issue("E001", "bad vis", field="vis", value=s, hints=["f_film@1:02:03", "b_city.2", "img_doc", "black"])]
    t = None
    if m[2]:
        t = parse_time(m[2])
        if t is None:
            return None, [Issue("E001", "bad timecode", field="vis", value=m[2], hints=["93.5", "1:33", "1:31:05.5"])]
    v = VisRef(id=m[1], in_s=t)
    for o in opts:
        k, _, val = o.partition(":")
        k = {"quote_audio": "quote"}.get(k, k)
        if k == "still":
            v.still = True
        elif k == "quote":
            num = val.rstrip("s") or "1.5"
            try:
                v.quote = float(num)
            except ValueError:
                issues.append(Issue("E001", "quote needs seconds", field="vis", value=o, hints=["quote:1.6"]))
        else:
            issues.append(Issue("E001", "unknown vis option", field="vis", value=o, hints=["still", "quote:1.6"]))
    return v, issues


PARAM_CAMS = {"zoom_to"}  # zoom_to:x:y[:zoom], x/y 0-1 of the frame


def _param_cam(p: str) -> tuple[str, Issue | None]:
    name, *args = p.split(":")
    try:
        v = [float(x) for x in args]
    except ValueError:
        v = []
    if len(v) not in (2, 3) or not all(0 <= x <= 1 for x in v[:2]) or (len(v) == 3 and not 1.05 <= v[2] <= 4):
        return name, Issue("E001", f"{name} takes x:y (0-1) and an optional zoom 1.05-4", field="cam", value=p, hints=[f"{name}:0.5:0.4:1.8"])
    return p, None


def parse_cam(s: str) -> tuple[str | None, list[Issue]]:
    issues: list[Issue] = []
    parts = []
    for p in (x.strip() for x in s.split("+") if x.strip()):
        if p.split(":")[0] in PARAM_CAMS:
            p, err = _param_cam(p)
            if err:
                issues.append(err)
                continue
        parts.append(catalog.canon("cam", p))
    moves = [p for p in parts if p not in catalog.CAM_MODS]
    mods = [p for p in parts if p in catalog.CAM_MODS]
    for p in parts:
        if p.split(":")[0] not in catalog.CAM:
            issues.append(Issue("E001", "unknown cam", field="cam", value=p, hints=catalog.suggest(p, list(catalog.CAM))))
    if len(moves) > 1:
        issues.append(Issue("E001", "one move per shot (modifiers matte/shake_hit/dutch_3deg chain with +)", field="cam", value=s, hints=[f"{moves[0]}+{mods[0]}" if mods else moves[0]]))
    if moves and moves[0] in catalog.CAM_3D and mods:
        issues.append(Issue("E001", "3D cameras take no 2D modifiers (the 3D stage has its own lens, roll and vignette)", field="cam", value=s, hints=[moves[0]]))
    if issues:
        return None, issues
    move = moves[0] if moves else "static"
    prefix = [m for m in ("cinema_box", "matte") if m in mods]
    chain = prefix + [move] + [m for m in ("dutch_3deg", "shake_hit") if m in mods]
    chain += [m for m in mods if m not in chain]  # look mods + facecam, in the writer's order
    return "+".join(chain), []


def parse_cut(s: str) -> tuple[Cut | None, Issue | None]:
    name, _, d = s.partition("@")
    name = catalog.canon("cut", name)
    if jl := catalog.parse_jl(name):
        kind, sec = jl
        return Cut(kind=kind, offset=sec if kind == "j" else -sec), None
    if name in ("hard", "smash"):
        return Cut(kind=name), None
    if name in catalog.TRANSITIONS:
        dur = catalog.TRANS_DUR[name]
        if d:
            try:
                dur = float(d.rstrip("s"))
            except ValueError:
                return None, Issue("E001", "bad transition length", field="cut", value=s, hints=[f"{name}@0.5"])
        return Cut(kind=name, dur=dur), None
    return None, Issue("E001", "unknown cut", field="cut", value=name, hints=catalog.suggest(name, catalog.cut_pool()))


def parse_mgs(s: str) -> tuple[Mg | None, list[Mg], list[Issue]]:
    """`sub_clean:"..."+floating_tag:"01:42"` -> (the 2D mg, [3D mgs], issues)."""
    flat, extra, issues = None, [], []
    for part in _split_plus(s):
        mg, iss = parse_mg(part.strip())
        if iss:
            issues.append(iss)
        elif mg is None:
            continue
        elif mg.type in catalog.MG_3D:
            extra.append(mg)
        elif flat is None:
            flat = mg
        else:
            issues.append(Issue("E001", "one 2D mg per shot (3D ones may be added with +)", field="mg", value=part, hints=[f"{flat.type}+floating_tag:\"..\""]))
    return flat, extra, issues


def _split_plus(s: str) -> list[str]:
    out, buf, q = [], [], False
    for ch in s:
        if ch == '"':
            q = not q
        if ch == "+" and not q:
            out.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    out.append("".join(buf))
    return out


def parse_mg(s: str) -> tuple[Mg | None, Issue | None]:
    if s in NULL:
        return None, None
    typ, sep, rest = s.partition(":")
    typ = catalog.canon("mg", typ.strip())
    if typ not in catalog.MG:
        return None, Issue("E001", "unknown mg", field="mg", value=typ, hints=catalog.suggest(typ, list(catalog.MG)))
    rest = unquote(rest.strip()) if sep else ""
    sep_char = "|" if "|" in rest or ";" not in rest else ";"  # M1 used ';'
    args = [a.strip() for a in rest.split(sep_char)] if rest else []
    return Mg(type=typ, args=args), None


def parse_sfx(s: str) -> tuple[list[Sfx], list[Issue]]:
    out: list[Sfx] = []
    issues: list[Issue] = []
    if s in NULL:
        return out, issues
    for item in s.split("+"):
        name, _, at = item.strip().partition("@")
        name = catalog.canon("sfx", name)
        if name not in catalog.SFX:
            issues.append(Issue("E001", "unknown sfx", field="sfx", value=name, hints=catalog.suggest(name, list(catalog.SFX))))
        elif at and at not in ("cut", "mid", "end", "punch"):
            issues.append(Issue("E001", "bad sfx anchor", field="sfx", value=item, hints=[f"{name}@cut", f"{name}@mid", f"{name}@end", f"{name}@punch"]))
        else:
            out.append(Sfx(name=name, at=at or catalog.SFX_DEFAULT_AT.get(name, "cut")))  # type: ignore[arg-type]
    return out, issues


def parse_row(n: int, row: dict[str, str]) -> tuple[Shot | None, list[Issue]]:
    issues: list[Issue] = []

    def tag(i: Issue | None) -> None:
        if i is not None:
            i.row = n
            issues.append(i)

    anchor, ai = parse_anchor(unquote(row.get("at", "")))
    tag(ai)
    vis, vi = parse_vis(unquote(row.get("vis", "")))
    for i in vi:
        tag(i)
    cam, ci = parse_cam(unquote(row.get("cam", "")))
    for i in ci:
        tag(i)
    cut, cui = parse_cut(unquote(row.get("cut", "")) or "hard")
    tag(cui)
    mg_raw = row.get("mg", "").strip()
    if len(mg_raw) > 1 and mg_raw[0] == '"' and mg_raw[-1] == '"':  # whole cell TOON-quoted
        mg_raw = unquote(mg_raw)
    mg, mg3, mis = parse_mgs(mg_raw)
    for i in mis:
        tag(i)
    sfx, sis = parse_sfx(unquote(row.get("sfx", "")))
    for i in sis:
        tag(i)
    zh = unquote(row.get("zh", "")).strip()
    zh = "" if zh in NULL else zh
    if anchor is not None and anchor.line_media and vis is not None:
        # a movie-line beat: the picture is the line itself unless the row says otherwise
        if vis.id in ("line", "_", "talk"):
            vis = VisRef(id=anchor.line_media, in_s=anchor.line_in)
        elif vis.in_s is None and vis.id == anchor.line_media:
            vis.in_s = anchor.line_in
        if vis.id == anchor.line_media and vis.in_s is not None and abs(vis.in_s - (anchor.line_in or 0)) > 0.05 and not vis.still:
            tag(Issue("W309", "line picture is not lip-synced to its audio", field="vis", value=fmt_time(vis.in_s), hints=["line"]))
        vis.quote, vis.line, vis.stem = anchor.seconds, True, anchor.stem
    if anchor is None or vis is None or cam is None or cut is None or any(i.level == "E" for i in issues):
        return None, issues
    return Shot(row=n, at=anchor, vis=vis, cam=cam, cut=cut, mg=mg, mg3=mg3, sfx=sfx, zh=zh), issues


# ---------------------------------------------------------------- emit (fmt)

def _q(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def emit_vis(v: VisRef) -> str:
    s = v.id + (f"@{fmt_time(v.in_s)}" if v.in_s is not None else "")
    if v.still:
        s += "|still"
    if v.quote is not None and not v.line:
        s += f"|quote:{v.quote:g}"
    if v.id2:
        s += "+" + emit_vis(v.id2)
    return s


def emit_row(s: Shot, zh_col: bool = False) -> str:
    a = s.at
    if a.line_media:
        at = f"@{a.line_media}@{fmt_time(a.line_in or 0)}~{a.seconds:g}" + ("|stem:full" if a.stem == "full" else "")
    else:
        at = f"_~{a.seconds:g}" if a.kind == "gap" else (f"{a.first}:{a.part}/{a.parts}" if a.part else a.first if a.first == a.last else f"{a.first}-{a.last}")
    vis = emit_vis(s.vis)
    if a.line_media and s.vis.id == a.line_media and s.vis.in_s is not None and abs(s.vis.in_s - (a.line_in or 0)) < 1e-6 and not s.vis.still and not s.vis.id2:
        vis = "line"
    c = s.cut
    if c.kind in ("j", "l"):
        cut = f"{c.kind}{abs(c.offset):g}"
    elif c.kind in catalog.TRANSITIONS and abs(c.dur - catalog.TRANS_DUR[c.kind]) > 1e-6:
        cut = f"{c.kind}@{c.dur:g}"
    else:
        cut = c.kind
    mg = "_"
    if s.mg:
        mg = s.mg.type + (":" + _q("|".join(s.mg.args)) if s.mg.args else "")
    if s.mg3:
        mg = "+".join(([mg] if s.mg else []) + [m.type + (":" + _q("|".join(m.args)) if m.args else "") for m in s.mg3])
    sfx = "+".join(x.name + ("" if x.at == catalog.SFX_DEFAULT_AT.get(x.name, "cut") else f"@{x.at}") for x in s.sfx) or "_"
    return ",".join([at, vis, s.cam, cut, mg, sfx] + ([_q(s.zh) if s.zh else "_"] if zh_col else []))


def emit(edit: Edit) -> str:
    lines = ["v: 1"]
    if edit.title:
        lines.append(f"title: {_q(edit.title)}")
    lines += [f"rig: {edit.rig}", f'aspect: "{edit.aspect}"', f"fps: {edit.fps}", f"pace: {edit.pace}", f"guard: {edit.guard}"]
    if edit.burn_subs != "none":
        lines.append(f"burn_subs: {edit.burn_subs}")
    if edit.denoise:
        lines.append("denoise: on")
    if edit.bench:
        lines.append(f"bench: {edit.bench}")
    if edit.gold:
        lines.append(f"gold: {edit.gold}")
    if edit.mode != "cinema-essay":
        lines.append(f"mode: {edit.mode}")
    if edit.stage_3d != "darkroom_fog_v1":
        lines.append(f"stage_3d: {edit.stage_3d}")
    if edit.vo:
        lines.append(f"vo: {edit.vo}")
    if edit.score:
        lines.append("score: " + ",".join(f"{a}:{b}" for a, b in edit.score))
    if edit.bgm:
        b = edit.bgm
        opts = [f"duck={b.duck}"] + ([f"gain={b.gain_db:g}"] if b.gain_db is not None else [])
        lines.append(f"bgm: {b.id}|{'|'.join(opts)}")
    if edit.drop:
        runs = _sid_runs(edit.drop)
        lines.append(f"drop[{len(runs)}]: {','.join(runs)}")
    zh_col = any(s.zh for s in edit.shots)
    lines.append(f"shots[{len(edit.shots)}]{{at,vis,cam,cut,mg,sfx{',zh' if zh_col else ''}}}:")
    lines += ["  " + emit_row(s, zh_col) for s in edit.shots]
    return "\n".join(lines) + "\n"


def replace_row(text: str, row: int, new_row: str) -> str:
    """Swap the Nth row of the shots table (1-based), keeping everything else byte-identical."""
    lines = text.splitlines(keepends=True)
    header = next((i for i, ln in enumerate(lines) if _HEADER.match(_strip_hash(ln.strip()))), None)
    if header is None:
        raise ValueError("no shots table")
    count = 0
    for i in range(header + 1, len(lines)):
        if not lines[i].strip() or _is_comment(lines[i]):
            continue
        if not lines[i].startswith((" ", "\t")):
            break
        count += 1
        if count == row:
            indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
            nl = "\n" if lines[i].endswith("\n") else ""
            lines[i] = f"{indent}{new_row.strip()}{nl}"
            return "".join(lines)
    raise ValueError(f"row {row} out of range (table has {count} rows)")


def fmt(text: str) -> str:
    """Canonical form: aliases resolved, row count fixed. Raises ValueError on errors."""
    edit, issues = parse(text)
    errs = [i for i in issues if i.level == "E"]
    if edit is None or errs:
        raise ValueError("; ".join(i.render() for i in errs[:3]))
    return emit(edit)
