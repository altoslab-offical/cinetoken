"""Site profile persistence for 0-token repeat runs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_PROFILES_DIR = Path(__file__).resolve().parents[2] / "profiles"


@dataclass(slots=True)
class ROIBox:
    x: int
    y: int
    w: int
    h: int
    quarter: int | None = None  # None = persistent across whole video, 0..3 = specific quarter

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)


@dataclass(slots=True)
class SiteProfile:
    domain: str
    engine: str = "auto"  # passthrough | unblend | propainter | lama | delogo | crop
    rois: list[ROIBox] = field(default_factory=list)
    padding: int = 48
    crop_rect: ROIBox | None = None
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "domain": self.domain,
            "engine": self.engine,
            "rois": [asdict(r) for r in self.rois],
            "padding": self.padding,
            "crop_rect": asdict(self.crop_rect) if self.crop_rect else None,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: dict) -> SiteProfile:
        rois = [ROIBox(**r) for r in data.get("rois", [])]
        crop_raw = data.get("crop_rect")
        crop_rect = ROIBox(**crop_raw) if crop_raw else None
        return cls(
            domain=data["domain"],
            engine=data.get("engine", "auto"),
            rois=rois,
            padding=int(data.get("padding", 48)),
            crop_rect=crop_rect,
            notes=data.get("notes", ""),
        )


def domain_from_url(url: str) -> str:
    host = urlparse(url).netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    return host.split(":")[0] or "local"


def profile_path(domain: str, profiles_dir: Path | None = None) -> Path:
    base = profiles_dir or DEFAULT_PROFILES_DIR
    safe = "".join(c if c.isalnum() or c in ".-_" else "_" for c in domain)
    return base / f"{safe}.json"


def load_profile(domain: str, profiles_dir: Path | None = None) -> SiteProfile | None:
    p = profile_path(domain, profiles_dir)
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    return SiteProfile.from_dict(data)


def save_profile(profile: SiteProfile, profiles_dir: Path | None = None) -> Path:
    p = profile_path(profile.domain, profiles_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p
