from types import SimpleNamespace as NS

from cinetoken.captions import ZH_ACTION_RGB, ZH_SPEAKER_RGB, _wrap, zh_cues
from cinetoken.dsl import emit, parse


def test_zh_column_round_trips():
    src = ('title: t\naspect: "9:16"\nburn_subs: zh\nshots[2]{at,vis,cam,cut,mg,sfx,zh}:\n'
           '  _~1.5,black,static,hard,_,_,"ray:不行|kai:你才不是"\n  _~1,black,static,hard,_,_,*笑瘋*\n')
    edit, issues = parse(src)
    assert not [i for i in issues if i.code.startswith("E")], issues
    assert edit.burn_subs == "zh" and edit.shots[0].zh == "ray:不行|kai:你才不是"
    again, _ = parse(emit(edit))
    assert [s.zh for s in again.shots] == [s.zh for s in edit.shots]


def test_speaker_colours_and_action_lines():
    edit = NS(shots=[NS(zh="ray:不行|kai:你才不是"), NS(zh="*笑瘋*"), NS(zh="ray:閉嘴啦！")])
    tl = NS(fps=30, shot_frames=[(0, 45), (45, 75), (75, 105)])
    c = zh_cues(edit, tl)
    assert [x[2] for x in c] == ["不行", "你才不是", "*笑瘋*", "閉嘴啦！"]
    assert c[0][3] == ZH_SPEAKER_RGB[0] and c[1][3] == ZH_SPEAKER_RGB[1] and c[3][3] == ZH_SPEAKER_RGB[0]
    assert c[2][3] == ZH_ACTION_RGB
    assert abs(c[1][1] - 1.5) < 1e-6  # parts share their row's time


def test_chinese_wraps_into_two_lines_at_punctuation():
    w = _wrap("我覺得是因為你耶，你自己想想看吧", 11)
    assert w.count("\n") == 1 and w.split("\n")[0].endswith("耶")


def test_streamer_line_beats_keep_the_full_mix_unless_told():
    src = ('mode: variety-streamer\nshots[2]{at,vis,cam,cut}:\n'
           '  @v1@1:00~1.5,line,static,hard\n  @v1@2:00~1.5|stem:vocals,line,static,hard\n')
    edit, _ = parse(src)
    assert edit.shots[0].at.stem == "full" and edit.shots[1].at.stem == "vocals"
    essay, _ = parse('shots[1]{at,vis,cam,cut}:\n  @v1@1:00~1.5,line,static,hard\n')
    assert essay.shots[0].at.stem == "vocals"


def test_streamer_short_checks_flag_slow_uncaptioned_shorts():
    from cinetoken.lint import streamer_short_checks

    talk = NS(at=NS(kind="talk", line_media=None))
    edit = NS(mode="variety-streamer", aspect="9:16", burn_subs="none", shots=[talk])
    tl = NS(fps=30, total_frames=30 * 18, shot_frames=[(0, 120), (120, 300), (300, 540)], quotes=[])
    codes = {i.code for i in streamer_short_checks(edit, tl)}
    assert codes == {"W341", "W342", "W343"}
    music_only = NS(mode="variety-streamer", aspect="9:16", burn_subs="none", shots=[NS(at=NS(kind="gap", line_media=None))])
    assert "W341" not in {i.code for i in streamer_short_checks(music_only, tl)}  # nothing said, nothing to caption
    fast = NS(fps=30, total_frames=30 * 18, shot_frames=[(k * 45, k * 45 + 45) for k in range(12)])
    assert not streamer_short_checks(NS(mode="variety-streamer", aspect="9:16", burn_subs="pop"), fast)
