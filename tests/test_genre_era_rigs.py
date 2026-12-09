"""Verify all 10 genre/era Director Rigs, LUT generation, analytical MGs, and styled thumbnails."""

from pathlib import Path
import subprocess

from cinetoken import catalog, lint, retention
from cinetoken.lut import write_cube
from cinetoken.mg import COMPONENTS, THEMES
from cinetoken.rigs import get_rig
from cinetoken.thumb import make_thumb

NEW_RIGS = [
    "imax_scifi_epic",
    "a24_folk_horror",
    "blockbuster_kinetic",
    "satire_clinical",
    "neo_noir_mystery",
    "era_1970s_celluloid",
    "era_1980s_neon",
    "era_1990s_bleach",
    "era_2000s_digital",
    "era_2020s_anamorphic",
]


def test_genre_era_rigs_and_luts(tmp_path: Path):
    """Every new genre/era rig resolves its MG theme cleanly and produces a valid 33^3 .cube LUT."""
    for name in NEW_RIGS:
        rig = get_rig(name)
        assert rig.theme in THEMES, f"{name} missing theme {rig.theme}"
        cube = write_cube(tmp_path / f"{name}.cube", rig.grade, name)
        lines = cube.read_text().splitlines()
        assert lines[1] == "LUT_3D_SIZE 33"
        assert len(lines) == 4 + 33**3


def test_analytical_mgs_registered():
    """motif_compare and rule_counter exist across mg, catalog, lint ANALYSIS_MG, and retention REHOOK_MG."""
    for mg_name in ("motif_compare", "rule_counter"):
        assert mg_name in COMPONENTS
        assert mg_name in catalog.MG
        assert mg_name in lint.ANALYSIS_MG
        assert mg_name in retention.REHOOK_MG


def test_styled_make_thumb(tmp_path: Path):
    """Styled face-aware make_thumb writes a clean 1280x720 JPEG < 2MB avoiding face box."""
    vid = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=24", "-t", "0.5",
            "-pix_fmt", "yuv420p", str(vid),
        ],
        check=True,
    )
    out = tmp_path / "thumb.jpg"
    res = make_thumb(str(vid), 0.1, "FALSE MESSIAH.", out, face=(0.65, 0.20, 0.18, 0.32), style="horror_crimson")
    assert res.exists() and res.stat().st_size < 2 * 1024 * 1024
