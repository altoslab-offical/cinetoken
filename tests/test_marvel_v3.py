"""Tests for CineToken v3 Marvel transitions, MGs, rig, and W113 diversity lint."""

from __future__ import annotations

import numpy as np

from cinetoken import catalog, fx, lint
from cinetoken.rigs import get_rig


def test_marvel_v3_transitions_and_durations():
    A = np.full((12, 64, 96, 3), 40, dtype=np.uint8)
    A[:, 12:52, 24:64] = [210, 120, 40]
    B = np.full((12, 64, 96, 3), 180, dtype=np.uint8)
    for name in (
        "speed_whip", "comic_wipe", "luma_wipe", "match_cut",
        "trailer_slam", "trailer_zoom", "anamorphic_flash", "whip_streak", "shadow_dissolve",
    ):
        assert name in catalog.CUT
        assert name in catalog.TRANSITIONS
        assert name in catalog.TRANS_DUR
        out = fx.run(name, A, B, seed=42)
        assert out.shape == A.shape and out.dtype == np.uint8
        assert out[0].mean() != out[-1].mean()


def test_marvel_v3_mgs_and_rig():
    assert catalog.MG["location_slam"][0] == "ok"
    assert catalog.MG["freeze_callout"][0] == "ok"
    for rig_name in ("shade_on_marvel_v3", "framevault_marvel_v3"):
        rig = get_rig(rig_name)
        assert rig.theme == "imax_gold"
        assert rig.grade.contrast < 0.20  # prevents muddy dark interior crushing
    assert get_rig("shade_on_essay_v2").theme == "imax_gold"
    assert get_rig("shade_on_trailer_short").theme == "imax_gold"


def test_w113_detects_duplicate_fx_transitions(ingest):
    src = (
        "v: 1\n"
        'title: "Marvel v3 Lint Test"\n'
        "rig: shade_on_marvel_v3\n"
        'aspect: "16:9"\n'
        "fps: 24\n"
        "burn_subs: cinema\n"
        "drop[6]: s005,s006,s007,s008,s009,s010\n"
        "shots[4]{at,vis,cam,cut,mg,sfx}:\n"
        '  s001,talk,push_slow,hard,location_slam:"MILLER\'S PLANET|7 YEARS PER HOUR",_\n'
        '  s002,b_city,pull_slow,speed_whip,freeze_callout:"x:0.5,y:0.4|1 HOUR = 7 YEARS",hit_sub\n'
        "  s003,b_city.2,push_slow,hard,_,_\n"
        "  s004,b_city,punch_115,speed_whip,_,_\n"
    )
    edit, tl, issues = lint.lint_text(src, ingest)
    assert not [i for i in issues if i.level == "E"], issues
    assert any(i.code == "W113" and i.value == "speed_whip" for i in issues)
