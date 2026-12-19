"""ct scorecard (2026-12-12 polish sprint): the four numbers the owner grades, without a render."""
from cinetoken import scorecard


def test_copy_findings_catch_long_titles_long_hooks_repeats_and_same_endings():
    f = scorecard.copy_findings("Ray Waited 13 Hours For GTA 6 And Said It Moves Like 2014 And More Words 😭",
                                ["RAY WAITED 13 HOURS FOR GTA SIX TODAY"], prev_title="Ray Asked If Taiwan Is Bigger 😭")
    assert any("chars" in x for x in f) and any("words" in x for x in f)
    assert any("repeats the title" in x for x in f) and any("like the previous title" in x for x in f)
    assert scorecard.copy_findings("Ray Found A Cheat Code 😭", ["13 HOURS|FOR THIS?"], prev_title="Ray Got Lost 💀") == []


def test_table_reports_means():
    a = scorecard.Score("a", effects={"cam:drift"}, warnings=["W103"], lone=2)
    b = scorecard.Score("b", effects={"cam:drift", "sfx:pop_soft"}, repeat=0.5, short_cues=1, copy=["x"])
    out = scorecard.table([a, b])
    assert "| a | 1 | - | 1 W103 | 0 | 0 |" in out and "**mean** | 1.5 | 50% | 0.5 | 0.0 | 0.0 |" in out
