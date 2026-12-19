"""Tests for named short-form caption presets (pop:bold|clean|neon|cinema)."""

from __future__ import annotations

from pathlib import Path

from cinetoken import captions, dsl
from cinetoken.model import Ingest, Media, Sentence, Shot


def _dummy_ingest() -> Ingest:
    return Ingest(
        media=[Media(id="m1", path="m1.mp4", kind="talk", duration=5.0, width=1080, height=1920, fps=30.0)],
        sentences=[Sentence(id="s01", src="m1", start=0.0, end=2.5, text="This changed everything right now")],
    )


def test_all_pop_presets_parse_and_render(tmp_path: Path):
    for preset in ("pop", "pop:bold", "pop:clean", "pop:neon", "pop:cinema"):
        assert captions.is_pop_style(preset)
        text = (
            "v: 1\n"
            f'title: "Test {preset}"\n'
            "mode: shortform-viral\n"
            "aspect: \"9:16\"\n"
            "fps: 30\n"
            f"burn_subs: {preset}\n"
            "shots[1]{at,vis,cam,cut,mg,sfx}:\n"
            "  s01,m1@0:00,static,hard,_,_\n"
        )
        edit, issues = dsl.parse(text)
        assert not [i for i in issues if i.level == "E"], (preset, issues)
        assert edit.burn_subs == preset
        assert preset in captions.POP_PRESETS

        png = tmp_path / f"{preset.replace(':', '_')}.png"
        captions._render_pop_png(png, ["HELLO", "WORLD"], 1, 90, 1080, 240, 900, 540, 8, 1.0, "pop", preset)
        assert png.exists() and png.stat().st_size > 100
    assert not captions.is_pop_style("cinema")
    assert not captions.is_pop_style("zh")
    assert captions.is_pop_style("tag")
