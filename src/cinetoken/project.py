"""Where things live on disk."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .model import Ingest


def home() -> Path:
    return Path(os.environ.get("CINETOKEN_HOME", Path.home() / ".cinetoken"))


def assets_dir() -> Path:
    return home() / "assets"


@dataclass
class Project:
    root: Path

    @property
    def dot(self) -> Path:
        return self.root / ".cinetoken"

    @property
    def ingest_path(self) -> Path:
        return self.dot / "ingest.json"

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.toon"

    @property
    def cache(self) -> Path:
        return self.dot / "cache"

    @property
    def renders(self) -> Path:
        return self.root / "renders"

    def output(self, edit_file: Path | str, mode: str) -> Path:
        """renders/final.mp4 for edit.cine; renders/<stem>.final.mp4 for any other edit (shorts never overwrite the long cut)."""
        stem = Path(edit_file).stem
        return self.renders / (f"{mode}.mp4" if stem == "edit" else f"{stem}.{mode}.mp4")

    def load_ingest(self) -> Ingest | None:
        if not self.ingest_path.exists():
            return None
        ing = Ingest.model_validate_json(self.ingest_path.read_text())
        gl = self.root / "glossary.toml"
        return apply_glossary(ing, load_glossary(gl)) if gl.exists() else ing

    def save_ingest(self, ing: Ingest) -> None:
        self.dot.mkdir(parents=True, exist_ok=True)
        tmp = self.ingest_path.with_suffix(".tmp")
        tmp.write_text(ing.model_dump_json(indent=1))
        tmp.replace(self.ingest_path)


def load_glossary(path: Path) -> dict[str, list[str]]:
    """glossary.toml: `"RaKai" = ["Rakhal", "Rokai"]` (canonical = ASR misspellings), any table or top level."""
    import tomllib
    data = tomllib.loads(Path(path).read_text())
    flat = {}
    for k, v in data.items():
        for ck, cv in (v.items() if isinstance(v, dict) else [(k, v)]):
            flat[ck] = [cv] if isinstance(cv, str) else list(cv)
    return flat


def apply_glossary(ing: Ingest, glossary: dict[str, list[str]]) -> Ingest:
    """Fix names the speech recogniser gets wrong, at load time, so captions, cards, hype and find all see the right
    spelling and ingest.json itself stays the recogniser's raw output. A variant with as many words as the canonical
    name is fixed word by word (burned captions); any variant is fixed in the sentence text."""
    import re
    for canon, variants in glossary.items():
        ctoks = canon.split()
        for var in variants:
            vt = var.split()
            rx = re.compile(r"(?<![\w'])" + r"\s+".join(map(re.escape, vt)) + r"(?![\w'])", re.I)
            for s in ing.sentences:
                if not rx.search(s.text):
                    continue
                s.text = rx.sub(canon, s.text)
                if len(vt) == len(ctoks):
                    _fix_words(s.words, vt, ctoks)
    return ing


def _fix_words(words: list, variant: list[str], canon: list[str]) -> None:
    """Rename each run of words that spells `variant`, keeping each word's leading space and trailing punctuation."""
    import re
    bare = [re.sub(r"[^\w']", "", w.w).lower() for w in words]
    want = [t.lower() for t in variant]
    for i in range(len(words) - len(variant) + 1):
        if bare[i:i + len(variant)] != want:
            continue
        for w, c in zip(words[i:i + len(variant)], canon):
            w.w = (" " if w.w.startswith(" ") else "") + c + re.search(r"[^\w']*$", w.w.strip())[0]

