from __future__ import annotations

from pathlib import Path

from cinetoken import dsl
from cinetoken.lint import lint_text

GOOD = """# cold open
v: 1
rig: docu_cold
aspect: "16:9"
pace: tight
bgm: m_bed|duck=carve
shots[6]{at,vis,cam,cut,mg,sfx}:
  s001,talk,push.f,hard,title:華爾街不敢說的秘密,hit
  s002-s003,b_city.2,pan.r,j.4,_,_
  s004,img_doc,push.s,hard,hl:隱藏負債 4.2 兆;1929,_
  s005-s006,talk,punch,l.3,_,_
  s007-s008,b_city,hand,hard,_,_
  s009-s010,talk,static,hard,_,_
"""


def codes(issues):
    return [i.code for i in issues]


def test_brief_syntax_is_tolerated_and_canonicalised():
    """The brief's own example (# ids, `talk` column, its spellings) parses; what has no
    honest mapping (amb_city, chart_line) is an E001 with a suggestion, never a guess."""
    brief = Path(__file__).parents[1] / "research/toon/brief.toon"
    edit, issues = dsl.parse(brief.read_text())
    bad = {(i.field, i.value) for i in issues if i.level == "E"}
    assert bad == {("sfx", "amb_city"), ("mg", "chart_line")}, bad
    fixed = brief.read_text().replace("amb_city", "amb_drone").replace('chart_line:"2022:100|2024:240|2026:580"', "_")
    edit, issues = dsl.parse(fixed)
    assert edit is not None and not [i for i in issues if i.level == "E"]
    rows = [dsl.emit_row(s) for s in edit.shots]
    assert rows[0].startswith('s01,v_hook_01,push_fast,hard,hook_title:')
    assert rows[2].split(",")[2:4] == ["parallax_3d", "whip_l"] and "quote_card" in rows[2]
    assert rows[4].startswith("s05-s06,b_chart_bg,drift,zoom_in")
    assert edit.shots[5].cut.kind == "burn_fade" and edit.shots[5].at.kind == "gap"


def test_good_program_parses(ingest):
    edit, tl, issues = lint_text(GOOD, ingest)
    errs = [i.render() for i in issues if i.level == "E"]
    assert not errs, errs
    assert len(edit.shots) == 6
    assert edit.shots[1].cut.offset == 0.4 and edit.shots[3].cut.offset == -0.3
    assert edit.shots[2].mg.args == ["隱藏負債 4.2 兆", "1929"]
    assert "I201" in codes(issues)
    assert edit.shots[0].mg.type == "hook_title" and edit.shots[0].cam == "push_fast" and edit.shots[4].cam == "drift"


def test_unknown_codes_get_suggestions(ingest):
    bad = GOOD.replace("pan.r,j.4", "pan_r,whip_x").replace("rig: docu_cold", "rig: docu_cool")
    _, _, issues = lint_text(bad, ingest)
    lines = [i.render() for i in issues]
    assert not any('r2.cam' in l for l in lines), lines  # pan_r is the canonical spelling now
    assert any(l.startswith('E001 r2.cut "whip_x" unknown cut → ') and "whip_l" in l and "whip_r" in l for l in lines), lines
    assert any(l.startswith('E001 meta.rig "docu_cool"') and "docu_cold" in l for l in lines), lines


def test_every_issue_is_one_short_line(ingest):
    bad = GOOD.replace("b_city.2", "b_nyc").replace("s009-s010", "s009-s011")
    _, _, issues = lint_text(bad, ingest)
    for i in issues:
        line = i.render()
        assert "\n" not in line and len(line) < 140, line


def test_unused_sentences_must_be_dropped(ingest):
    text = GOOD.replace("s009-s010,talk,static,hard,_,_\n", "").replace("shots[6]", "shots[5]")
    _, _, issues = lint_text(text, ingest)
    assert "E003" in codes(issues)
    fixed = text.replace("bgm: m_bed|duck=carve", "bgm: m_bed|duck=carve\ndrop[2]: s009,s010")
    _, _, issues = lint_text(fixed, ingest)
    assert "E003" not in codes(issues), [i.render() for i in issues]


def test_double_use_and_overlap(ingest):
    text = GOOD.replace("s004,img_doc", "s003,img_doc")
    _, _, issues = lint_text(text, ingest)
    assert any(i.code == "E003" and "already used" in i.msg for i in issues)


def test_jl_limit_is_enforced(ingest):
    text = GOOD.replace("pan.r,j.4", "pan.r,j.30")
    _, _, issues = lint_text(text, ingest)
    assert any(i.code == "E005" for i in issues)


def test_first_shot_cannot_jl(ingest):
    _, _, issues = lint_text(GOOD.replace("push.f,hard", "push.f,j.2"), ingest)
    assert any(i.code == "E005" and i.row == 1 for i in issues)


def test_no_manifest():
    _, _, issues = lint_text(GOOD, None)
    assert codes(issues) == ["E002"]


def test_monotone_rhythm_and_long_static(ingest):
    rows = "\n".join(f"  s{i:03d},talk,static,hard,_,_" for i in range(1, 11))
    text = f"v: 1\nshots[10]{{at,vis,cam,cut,mg,sfx}}:\n{rows}\n"
    _, _, issues = lint_text(text, ingest)
    # identical framing on the same camera with source jumps -> jump-cut warnings
    assert "W108" in codes(issues)
    long_shot = "v: 1\nshots[1]{at,vis,cam,cut}:\n  s001-s010,talk,static,hard\n"
    _, _, issues = lint_text(long_shot, ingest)
    assert "W101" in codes(issues)


def test_replace_row_keeps_rest_identical():
    out = dsl.replace_row(GOOD, 3, "s004,b_city.3,pull.s,hard,_,_")
    assert out.splitlines()[9] == "  s004,b_city.3,pull.s,hard,_,_"
    assert out.replace("s004,b_city.3,pull.s,hard,_,_", "") == GOOD.replace("s004,img_doc,push.s,hard,hl:隱藏負債 4.2 兆;1929,_", "")


def test_fmt_roundtrip_is_stable():
    once = dsl.fmt(GOOD)
    assert dsl.fmt(once) == once
    edit, issues = dsl.parse(once)
    assert not [i for i in issues if i.level == "E"]
