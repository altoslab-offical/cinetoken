"""N1 variety (style, advisory): is this cut reusing the last videos' effect set?

Owner ask 2026-12-09: "I don't want it to use roughly the same things every time." Each channel (the edit's
`gold:` profile, else its rig) keeps a short history of the effects its QA-passing cuts used, in
~/.cinetoken/history/<channel>.json. N1 reports the share of this cut's effects that the last 3 cuts already
used, advises above SHARE_MAX, and names unused catalog options so the agent has fresh choices.
Effects counted: camera moves + modifiers, transitions, motion graphics, sfx (not hard cuts / static frames).
"""

from __future__ import annotations

import json
import time
import zlib
from pathlib import Path

from . import catalog
from .critique import Check

LOOKBACK = 3
SHARE_MAX = 0.60
KEEP = 12
PLAIN = {"static", "hard", "auto", "_", ""}


def effects(edit) -> set[str]:
    out: set[str] = set()
    for s in edit.shots:
        out |= {f"cam:{part}" for part in (s.cam or "").split("+") if part and part not in PLAIN}
        if s.cut.kind not in ("hard", "j", "l"):
            out.add(f"cut:{s.cut.kind}")
        out |= {f"mg:{m.type}" for m in [s.mg, *s.mg3] if m is not None}
        out |= {f"sfx:{x.name}" for x in s.sfx}
    return out


def channel(edit) -> str:
    return (edit.gold or edit.rig or "default").replace("/", "_")


def _path(ch: str) -> Path:
    from .project import home

    d = home() / "history"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{ch}.json"


def _load(ch: str) -> list[dict]:
    p = _path(ch)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def record(edit, edit_file: Path) -> None:
    """Remember a passing cut's effect set (one entry per edit file; the newest replaces older ones)."""
    ch = channel(edit)
    hist = [h for h in _load(ch) if h.get("edit") != str(edit_file)]
    hist.append({"edit": str(edit_file), "at": time.strftime("%Y-%m-%d %H:%M"), "effects": sorted(effects(edit))})
    _path(ch).write_text(json.dumps(hist[-KEEP:], indent=1), encoding="utf-8")


def _fresh(used: set[str], seed: int, n: int = 6) -> list[str]:
    pool = [f"cam:{k}" for k, (st, _) in catalog.CAM.items() if st == "ok" and k not in PLAIN and k not in catalog.CAM_3D]
    pool += [f"cut:{k}" for k, (st, _) in catalog.CUT.items() if st == "ok" and k in catalog.TRANSITIONS and k not in catalog.TRANS_3D]
    pool += [f"mg:{k}" for k, (st, _) in catalog.MG.items() if st == "ok" and k not in catalog.MG_3D]
    pool += [f"sfx:{k}" for k, (st, _) in catalog.SFX.items() if st == "ok"]
    pool = sorted(x for x in pool if x not in used)
    if not pool:
        return []
    step = 1 + seed % 7
    return [pool[(seed + i * step * 13) % len(pool)] for i in range(min(n, len(pool)))]


def n1_variety(edit, edit_file: Path) -> Check:
    mine = effects(edit)
    prev = [h for h in _load(channel(edit)) if h.get("edit") != str(edit_file)][-LOOKBACK:]
    if not prev or not mine:
        return Check("N1", "variety", True, [f"{len(mine)} effects; no earlier {channel(edit)} cuts on record"])
    recent = set().union(*(set(h.get("effects", [])) for h in prev))
    share = len(mine & recent) / len(mine)
    fresh = _fresh(mine | recent, zlib.crc32(str(edit_file).encode()))
    line = f"{share:.0%} of {len(mine)} effects already used in the last {len(prev)} {channel(edit)} cuts (advise above {SHARE_MAX:.0%})"
    if share <= SHARE_MAX:
        return Check("N1", "variety", True, [line])
    return Check("N1", "variety", False, [line, "repeated: " + ", ".join(sorted(mine & recent)[:12]),
                                          "unused options: " + ", ".join(fresh) + " (ct catalog <cat> for what each does)"])
