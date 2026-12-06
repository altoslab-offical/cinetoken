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
        return Ingest.model_validate_json(self.ingest_path.read_text())

    def save_ingest(self, ing: Ingest) -> None:
        self.dot.mkdir(parents=True, exist_ok=True)
        tmp = self.ingest_path.with_suffix(".tmp")
        tmp.write_text(ing.model_dump_json(indent=1))
        tmp.replace(self.ingest_path)
