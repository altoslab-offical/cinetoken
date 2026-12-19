from types import SimpleNamespace as NS

from cinetoken import sfxpick
from cinetoken.dsl import parse_sfx
from cinetoken.sfxpick import MOMENTS, Pick, _moment, apply


def test_moments_read_the_line():
    assert _moment("you a snitch bro")[0] == "busted"
    assert _moment("he bought a lambo")[0] == "money"
    assert _moment("shut your mouth")[0] == "roast"
    assert _moment("nah it's over")[0] == "fail"
    assert _moment("wait what")[0] == "shock"
    assert _moment("why I love having you on campus") is None  # sarcasm is not rizz
    assert all(ss for _, _, _, ss in MOMENTS)


def test_punch_anchor_parses():
    sfx, issues = parse_sfx("vine_boom@punch+whoosh_fast")
    assert not issues and sfx[0].at == "punch"


def test_budget_spacing_and_rotation(monkeypatch):
    shots = [NS(row=k + 1, mg=NS(type="meme_caption", args=["WHAT"])) for k in range(12)]
    tl = NS(fps=30, total_frames=30 * 30, quotes=[], shot_frames=[(k * 75, k * 75 + 75) for k in range(12)])
    picks = sfxpick.suggest(NS(shots=shots), tl, NS(sentences=[]), per_min=16)
    assert len(picks) <= 8
    assert all(b.t - a.t >= sfxpick.MIN_GAP for a, b in zip(picks, picks[1:]))
    assert all(a.sfx != b.sfx for a, b in zip(picks, picks[1:]))


def test_apply_replaces_meme_sounds_and_keeps_others():
    text = "title x\nshots[2]{at,vis,cam,cut,mg,sfx}:\n  _~1,black,static,hard,_,whoosh_fast+vine_boom\n  _~1,black,static,hard,_,bruh_drop\n"
    out = apply(text, [Pick(1, "busted", 4, "", 0.0, "punch", "siren")])
    rows = out.splitlines()[2:]
    assert rows[0].endswith(",whoosh_fast+siren@punch")
    assert rows[1].endswith(",_")


def test_apply_finds_sfx_column_before_zh():
    text = ('shots[1]{at,vis,cam,cut,mg,sfx,zh}:\n'
            '  _~1,black,static,hard,"meme_caption:A,B",vine_boom,"ray:不行|*笑瘋*"\n')
    out = apply(text, [Pick(1, "fail", 3, "", 0.0, "cut", "sad_trombone")])
    assert out.splitlines()[1] == '  _~1,black,static,hard,"meme_caption:A,B",sad_trombone,"ray:不行|*笑瘋*"'
