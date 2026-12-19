"""Gameplay-first Shorts (2026-12-12): picked by on-screen action, music bed, big hook, no speech captions.

Speech-ranked GTA 6 Shorts landed on pause screens (the streamer talks in menus) and two were pulled; these tests
pin the picture scoring, the edit it writes, and the QA rules that let a music bed count as sound."""
import subprocess

import numpy as np
import pytest

from cinetoken import daily, motion
from cinetoken.model import Ingest, Media


def _frames(kind: str, n: int = 12, h: int = 180, w: int = 160) -> np.ndarray:
    rng = np.random.default_rng(1)
    base = rng.random((h, w)).astype(np.float32) * 0.6 + 0.2  # detailed, sharp, mid-grey picture
    if kind == "static":
        return np.stack([base] * n)
    if kind == "moving":
        return np.stack([np.roll(base, 6 * k, axis=1) for k in range(n)])  # a camera pan
    if kind.startswith("scene:"):  # a different place (own large shapes), the camera panning
        big = np.kron(np.random.default_rng(int(kind[6:])).random((6, 5)), np.ones((h // 6 + 1, w // 5 + 1)))[:h, :w]
        pic = (base * 0.5 + big.astype(np.float32) * 0.5)
        return np.stack([np.roll(pic, 4 * k, axis=1) for k in range(n)])
    if kind == "fade":  # the picture going to black as a whole
        return np.stack([base * (1 - k / n) for k in range(n)])
    if kind == "dark":
        return np.stack([np.roll(base, 6 * k, axis=1) * 0.08 for k in range(n)])
    if kind == "blurred":  # a pause-menu background: smooth, then shifting a little
        smooth = np.tile(np.linspace(0.3, 0.6, w, dtype=np.float32), (h, 1))
        return np.stack([np.roll(smooth, 3 * k, axis=1) for k in range(n)])
    raise ValueError(kind)


def _samples(kinds: list[str], per: int = 4) -> list[motion.Sample]:
    frames = np.concatenate([_frames(k, per) for k in kinds])
    return motion.measure(frames, [k * 0.25 for k in range(len(frames))])


def test_action_scores_moving_play_and_zeroes_frozen_dark_and_blurred_frames():
    mean = lambda kind: np.mean([s.score for s in motion.measure(_frames(kind), np.arange(12) * 0.25)[1:]])
    assert mean("moving") > 0.8
    assert mean("static") < 0.05  # a paused game: menu, map at rest, save screen
    assert mean("dark") == 0.0  # loading / black frame
    assert mean("blurred") == 0.0  # pause-menu blur moves but is not gameplay


def test_best_span_finds_the_action_between_pauses():
    ss = _samples(["static"] * 5 + ["moving"] * 15 + ["blurred"] * 10)  # 1 s per block of 4 samples
    a, b = motion.best_span(ss, lo=10, hi=20)
    assert 4.5 <= a <= 6.0 and 14.0 <= b <= 20.5


def test_segments_jump_past_a_stall_and_never_cycle():
    ss = _samples(["moving"] * 6 + ["static"] * 3 + ["moving"] * 8)
    segs = motion.segments(ss, 0.0, 17.0)
    assert all(0.8 <= e - s <= 3.2 for s, e in segs)
    assert not any(s < 7.5 and e > 7.0 for s, e in segs)  # the stall in the middle is cut out
    lens = [round(e - s, 2) for s, e in segs]
    assert len(set(lens)) > 2  # beat lengths vary (lint W114: no fixed cycle)


def test_hook_lines_split_at_bar_or_the_middle_word():
    assert daily._hook_lines("FLYING IN [GTA 6] HITS DIFFERENT") == ("FLYING IN", "GTA 6 HITS DIFFERENT")
    assert daily._hook_lines("THIS PLANE IS INSANE") == ("THIS PLANE", "IS INSANE")
    assert daily._hook_lines("STORM FLIGHT|IN GTA 6") == ("STORM FLIGHT", "IN GTA 6")
    assert daily._hook_lines("WOW") == ("WOW", "")


def _ing() -> Ingest:
    m = Media(id="v_g_00100", kind="talk", path="/nonexistent.mp4", fingerprint="0:0", dur=60.0, has_video=True, has_audio=True)
    return Ingest(media=[m], sentences=[])


@pytest.fixture
def scored(monkeypatch):
    ss = _samples(["static"] * 4 + ["moving"] * 16 + ["blurred"] * 10)
    monkeypatch.setattr(motion, "samples", lambda path, a, b, fps=4.0: ss)
    monkeypatch.setattr(daily, "luma", lambda ing, mo: 0.5)
    return ss


def test_gameplay_short_plays_the_action_on_a_music_bed_with_hook_and_take(scored):
    mo = daily.Moment(media="v_g_00100", a=0.0, b=30.0, punch=0.0, label="STORM")
    text = daily.gameplay_short(_ing(), mo, "FLYING IN [GTA 6]", "WOULD YOU FLY IT?", "GTA 6 Storm", "ytal_red", facecam=False)
    assert "bgm: ytal_red|duck=off|snap=beat" in text and "burn_subs: none" in text
    rows = [r for r in text.splitlines() if r.startswith("  ")]
    starts = [float(r.split("@")[1].split(",")[0].replace("0:", "", 1)) for r in rows]
    assert min(starts) >= 3.5 and max(starts) < 20.5  # only the moving stretch, never the pause or the blur
    # game-only (facecam=False): +gamebox, no webcam band; the text sits above the box, not "low"
    assert all("+gamebox" in r.split(",")[2] and "+facecam" not in r and "|quote" not in r for r in rows)  # music only
    assert 'hook_pop:"FLYING IN|GTA 6|"' in rows[0] and 'GTA 6|hold"' in rows[1] and "low\"" not in text
    take = [r for r in rows if "WOULD YOU FLY IT?" in r]
    assert take[-1] == rows[-1] and 'WOULD YOU FLY IT?||"' in take[0] and all("||hold" in r for r in take[1:])
    on = sum(float(r.split("~")[1].split(",")[0]) for r in take)
    assert on >= daily._card_need("WOULD YOU FLY IT?")  # the take stays up long enough to read (lint W344)
    total = sum(float(r.split("~")[1].split(",")[0]) for r in rows)
    assert daily.GAME_LEN[0] - 0.01 <= total <= daily.GAME_LEN[1] + 0.01
    cams = [r.split(",")[2].split("+")[0] for r in rows]
    assert all(x != y for x, y in zip(cams, cams[1:]))


def test_gameplay_short_keeps_the_webcam_band_and_low_text_by_default(scored):
    mo = daily.Moment(media="v_g_00100", a=0.0, b=30.0, punch=0.0, label="STORM")
    text = daily.gameplay_short(_ing(), mo, "FLYING IN [GTA 6]", "WOULD YOU FLY IT?", "GTA 6 Storm", "ytal_red")  # default
    rows = [r for r in text.splitlines() if r.startswith("  ")]
    assert all("+facecam" in r.split(",")[2] and "+gamebox" not in r for r in rows)
    assert 'hook_pop:"FLYING IN|GTA 6|low"' in rows[0] and "hold low" in rows[1]


@pytest.mark.slow
def test_gamebox_frame_shows_the_game_sharp_and_never_the_webcam_or_chat(tmp_path, monkeypatch):
    """A 1920x1080 stream with a red webcam inset on the left edge and a blue chat panel on the right: the 9:16
    game-only frame keeps neither, and the game (a fine checkerboard) stays sharp inside the box."""
    import subprocess

    import numpy as np

    from cinetoken import dsl
    from cinetoken.model import Media
    from cinetoken.render import render_video, settings_for
    from cinetoken.timeline import compile_timeline

    monkeypatch.setenv("CINETOKEN_HOME", str(tmp_path / "home"))
    src = tmp_path / "g.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "color=gray:s=1920x1080:r=30:d=3,geq=lum='if(mod(floor(X/6)+floor(Y/6)\\,2)\\,220\\,40)':cb=128:cr=128,"
                    "drawbox=x=0:y=460:w=440:h=260:color=red:t=fill,drawbox=x=1620:y=40:w=280:h=600:color=blue:t=fill",
                    "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", str(src)], check=True)
    ing = Ingest(media=[Media(id="b_g", kind="broll", path=str(src), fingerprint="g", dur=3.0, has_video=True,
                              has_audio=False, width=1920, height=1080, fps=30)], sentences=[])
    edit, issues = dsl.parse('v: 1\nrig: identity\naspect: "9:16"\nfps: 30\nshots[1]{at,vis,cam,cut}:\n  _~1.5,b_g@0:00.5,static+gamebox,hard\n')
    tl, issues = compile_timeline(edit, ing)
    assert tl is not None, [i.render() for i in issues]
    s = settings_for(tl, "final", "x264")
    paths, _ = render_video(tl, ing, s, tmp_path / "cache", workers=1)
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", "0.7", "-i", str(paths[0]), "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    im = np.frombuffer(raw, np.uint8).reshape(s.height, s.width, 3).astype(int)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    assert not ((r > 150) & (g < 90) & (b < 90)).any(), "webcam inset (red) leaked into the frame"
    assert not ((b > 150) & (r < 90) & (g < 90)).any(), "chat panel (blue) leaked into the frame"
    box = im[int(s.height * .3):int(s.height * .7), :, 1]
    bg = im[: int(s.height * .2), :, 1]
    assert box.std() > 60 and bg.std() < box.std() / 3  # sharp checkerboard in the box, blurred copy around it


def test_gameplay_short_with_game_audio_quotes_the_stream_and_ducks_the_bed(scored):
    mo = daily.Moment(media="v_g_00100", a=0.0, b=30.0, punch=0.0, label="STORM")
    text = daily.gameplay_short(_ing(), mo, "A B C", "D", "T", "ytal_red", game_audio=True)
    assert "duck=carve" in text and all("|quote:" in r for r in text.splitlines() if r.startswith("  "))
    assert "burn_subs: pop" in text  # the streamer's words are captioned (every GTA hit had voice + captions)
    assert "burn_subs: none" in daily.gameplay_short(_ing(), mo, "A B C", "D", "T", "ytal_red")  # music bed: nothing to caption


def test_gameplay_short_refuses_a_window_with_too_little_play(monkeypatch):
    monkeypatch.setattr(motion, "samples", lambda path, a, b, fps=4.0: _samples(["static"] * 20 + ["moving"] * 4))
    monkeypatch.setattr(daily, "luma", lambda ing, mo: 0.5)
    with pytest.raises(ValueError, match="live gameplay"):
        daily.gameplay_short(_ing(), daily.Moment("v_g_00100", 0.0, 24.0, 0.0, "X"), "A B", "C", "T", "ytal_red")


def _lint(text):
    from cinetoken.lint import lint_text

    ing = Ingest(media=[Media(id="v_g", kind="talk", path="/nonexistent.mp4", fingerprint="0:0", dur=60.0,
                              has_video=True, has_audio=True, width=1920, height=1080, fps=30)], sentences=[])
    _, _, issues = lint_text(text, ing)
    return {i.code for i in issues}


HEAD = 'v: 1\ntitle: "T"\nmode: variety-streamer\nrig: streamer_comedy\naspect: "9:16"\nfps: 30\nburn_subs: none\n'
ROWS = "shots[3]{at,vis,cam,cut,mg,sfx}:\n  _~1.6,v_g@0:10,static+facecam,hard,_,_\n  _~2.0,v_g@0:12,push_slow+facecam,hard,_,_\n  _~1.8,v_g@0:15,static+facecam,hard,_,_\n"


def test_music_bed_counts_as_sound_for_the_silent_row_and_caption_rules():
    without = _lint(HEAD + ROWS)
    assert "W340" in without  # stream footage with no sound and no bed: a dead hole
    with_bed = _lint(HEAD + "bgm: drone_dark|duck=off\n" + ROWS)
    assert "W340" not in with_bed and "W341" not in with_bed  # music fills it; there is no speech to caption


def test_low_hook_sits_over_the_game_band_not_the_facecam():
    from cinetoken.captions import mg_zones
    from cinetoken.model import Mg

    (z0, _), = mg_zones(Mg(type="hook_pop", args=["FLYING IN", "GTA 6", "low"]), 1080, 1920)
    (t0, _), = mg_zones(Mg(type="hook_pop", args=["FLYING IN", "GTA 6"]), 1080, 1920)
    assert z0 >= 0.38 > t0  # under the seam (render.FACECAM_TOP) vs the usual top third


def _clip(tmp_path, audio: str):
    out = tmp_path / "c.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=90x160:d=4", "-f", "lavfi", "-i", audio,
                    "-t", "4", "-shortest", "-c:v", "libx264", "-c:a", "aac", str(out)], check=True)
    return out


def test_dead_air_check_on_shorts_hears_the_music_and_catches_a_gap(tmp_path):
    from cinetoken.retention import r4_dead_air

    assert r4_dead_air(_clip(tmp_path, "sine=frequency=220:duration=4")).ok
    silent = tmp_path / "s"
    silent.mkdir()
    assert not r4_dead_air(_clip(silent, "anullsrc=r=48000:cl=stereo")).ok


@pytest.mark.parametrize("duck", ["off", "carve", "broad"])
def test_music_bed_mix_finishes_for_every_duck_mode(duck):
    """duck=off (a gameplay cut has no voice to duck under) hung ffmpeg: an endless apad fed anullsink (2026-12-12)."""
    from cinetoken.audio import mix_graph
    from cinetoken.model import Bgm

    srcs = ["anullsrc=r=48000:cl=mono", "sine=f=220:r=48000", "anullsrc=r=48000:cl=mono", "anullsrc=r=48000:cl=stereo"]
    args = ["ffmpeg", "-v", "error", "-y"] + sum([["-f", "lavfi", "-t", "3", "-i", s] for s in srcs], [])
    args += ["-filter_complex", mix_graph(3.0, Bgm(id="x", duck=duck), "streamer_comedy", True), "-map", "[out]", "-f", "null", "-"]
    assert subprocess.run(args, capture_output=True, timeout=30).returncode == 0


def test_review_sheet_never_collapses_to_one_tile():
    from cinetoken.review import TILES, sheet_times

    assert len(sheet_times([(0, 600)], 30, 0.0, 20.0)) == 8  # facecam stack: the cut detector saw one shot
    many = [(k * 30, k * 30 + 30) for k in range(10)]
    assert sheet_times(many, 30, 0.0, 10.0) == [(a + b) / 2 / 30 for a, b in many]  # real shots: one tile each
    assert len(sheet_times([(k, k + 1) for k in range(TILES + 5)], 30, 0.0, 1.0)) == TILES


def test_gameplay_short_finds_a_silent_window_ingested_as_broll(scored):
    m = Media(id="b_g_00100", kind="broll", path="/nonexistent.mp4", fingerprint="0:0", dur=60.0, has_video=True, has_audio=True)
    text = daily.gameplay_short(Ingest(media=[m], sentences=[]), daily.Moment("v_g_00100", 0.0, 30.0, 0.0, "X"),
                                "A B", "C", "T", "ytal_red")
    assert ",b_g_00100@" in text and "v_g_00100" not in text


def test_a_menu_over_a_blurred_game_scores_zero_but_soft_clouds_do_not():
    rng = np.random.default_rng(2)
    sharp = np.stack([np.roll(rng.random((180, 160)).astype(np.float32) * 0.6 + 0.2, 6 * k, axis=1) for k in range(12)])
    wheel = np.stack([np.roll(np.tile(np.linspace(0.3, 0.6, 160, dtype=np.float32), (180, 1)), 3 * k, axis=1) for k in range(4)])
    wheel[:, 40:60, 50:110] = rng.random((4, 20, 60)) > 0.5  # crisp UI boxes on the blur (a weapon wheel)
    ss = motion.measure(np.concatenate([sharp[:6], wheel, sharp[6:]]), np.arange(16) * 0.25)
    assert [s.score == 0 for s in ss[6:10]] == [True] * 4 and all(s.score > 0.5 for s in ss[11:])
    clouds = np.stack([np.roll(np.tile(np.linspace(0.2, 0.8, 160, dtype=np.float32), (180, 1)) + 0.04 * rng.random((180, 160)).astype(np.float32), 5 * k, axis=1) for k in range(12)])
    assert np.mean([s.score for s in motion.measure(clouds, np.arange(12) * 0.25)[1:]]) > 0.3  # soft all through: still play


def test_a_kept_beat_is_trimmed_before_a_menu_frame():
    ss = _samples(["moving"] * 6 + ["static"] * 3 + ["moving"] * 8)  # static (frozen) from 6.0 to 9.0 s
    for s, e in motion.segments(ss, 0.0, 17.0):
        assert not [x for x in ss if s <= x.t < e and x.score < 0.15 and 6.0 <= x.t < 9.0]


def test_cards_are_held_until_readable_and_never_overwrite_another_card():
    rows = ["  @v@1~1.0,line,static,hard,_,_", "  @v@2~0.9,line,static,hard,react_stamp:\"WHAT?!\",_",
            "  @v@3~0.5,line,static,hard,_,_", "  @v@4~0.6,line,static,hard,_,_"]
    out = daily._hold_card(rows, 'hook_pop:"PAY IT OR WAIT?||hold"', 'hook_pop:"PAY IT OR WAIT?||hold"', 2.0, from_end=True)
    assert [r.split(",")[4] for r in out] == ["_", 'react_stamp:"WHAT?!"', 'hook_pop:"PAY IT OR WAIT?||hold"', 'hook_pop:"PAY IT OR WAIT?||hold"']
    assert daily._span([1.0, 1.0, 1.0, 1.0], 2.5, from_end=False, least=2) == {0, 1, 2}
    assert daily._span([1.0, 1.0, 1.0, 1.0], 9.0, from_end=True, room=2) == {2, 3}


def test_lint_flags_a_card_that_leaves_before_it_can_be_read():
    from cinetoken.lint import _card_text, read_need
    assert _card_text(["THIS CAR", "IS SO CLEAN", "hold low"]) == _card_text(["THIS CAR", "IS SO CLEAN", "low"])
    assert read_need("WOW") == 0.8 and read_need("INSURANCE OR PAY IT?") == 1.7 and read_need("") == 0.0
    assert read_need(" ".join(["word"] * 20)) == 3.0  # capped: past ~3 s the card is a paragraph, not a hook


def test_renderer_holds_one_card_across_rows_instead_of_replaying_it():
    from cinetoken.model import Mg
    from cinetoken.render import card_runs
    from cinetoken.timeline import Layer, VSeg
    lay = Layer(pieces=[], cam="static", t0=0.0, shot_dur=1.0)
    a = Mg(type="hook_pop", args=["THIS CAR", "IS SO CLEAN", "low"])
    b = Mg(type="hook_pop", args=["THIS CAR", "IS SO CLEAN", "hold low"])
    c = Mg(type="hook_pop", args=["NEXT", "", "low"])
    segs = [VSeg(index=0, row=1, frame_start=0, frames=30, layer=lay, mg=a), VSeg(index=1, row=2, frame_start=30, frames=40, layer=lay, mg=b),
            VSeg(index=2, row=3, frame_start=70, frames=20, layer=lay, mg=c), VSeg(index=3, row=4, frame_start=90, frames=20, layer=lay)]
    out = card_runs(segs)
    assert [v.mg_run for v in out] == [(0, 70), (30, 70), None, None]
    assert out[1].mg == a  # the second row shows the first row's card, mid-animation, not a fresh copy
    assert out[2].mg == c and out[3].mg is None


def test_name_tag_appears_once_per_cast_member_and_never_for_unlisted_people():
    rows = ["  @v@1~1.0,line,static,hard,story_card:\"|NOTE\",_", "  @v@2~1.5,line,static,hard,_,_"]
    named: set = set()
    out = daily._name_tag(rows, "rakai", {"RaKai": "Ray's roommate"}, named)
    assert out[1].split(",")[4] == 'lower_third:"RaKai|Ray\'s roommate"' and out[0] == rows[0]
    assert daily._name_tag(rows, "rakai", {"RaKai": "Ray's roommate"}, named) == rows  # once per video
    assert daily._name_tag(rows, "agent", {"RaKai": "x"}, set()) == rows  # not in the cast: no guessed names
    assert daily._name_tag(rows, None, {"RaKai": "x"}, set()) == rows


def test_a_caption_running_into_the_end_card_dodges_its_band():
    from types import SimpleNamespace as S
    from cinetoken.subsafe import cue_zones
    card = S(type="comedy_pop", args=["SAFE OR CRAZY?"])
    edit = S(shots=[S(mg=None, mg3=()), S(mg=card, mg3=())])
    tl = S(fps=30, vsegs=[S(index=0, frames=60), S(index=1, frames=60)])
    # cue from 1.0 s to 2.4 s: its middle (1.7 s) is in the shot before the card; its end runs into the card
    assert cue_zones(edit, tl, [0, 60], 1.0, 2.4, 1080, 1920) == ((0.14, 0.34),)
    assert cue_zones(edit, tl, [0, 60], 0.2, 1.0, 1080, 1920) == ()


def test_shots_pick_separate_live_moments_with_a_quick_first_cut():
    ss = _samples(["moving"] * 6 + ["static"] * 5 + ["moving"] * 14 + ["blurred"] * 6)  # 1 s per block
    shots = motion.shots(ss, 0.0, 31.0)
    assert 2 <= len(shots) <= 4 and shots == sorted(shots)
    assert shots[0][1] - shots[0][0] <= 2.6 + 0.01  # first cut by ~3 s (GTA hits 3.9 s, misses 7.0 s)
    assert all(b0 - a1 >= 1.5 - 0.01 for (_, a1), (b0, _) in zip(shots, shots[1:]))  # every cut is a visible jump
    for s, e in shots:  # never the stall (6-11 s) or the pause blur (25-31 s)
        assert not (s < 11.0 and e > 6.0 + 0.5) and e <= 25.0 + 0.01


def test_gameplay_short_with_shots_cuts_between_moments_not_beats(monkeypatch):
    ss = _samples(["static"] * 4 + ["scene:1"] * 7 + ["scene:2"] * 7 + ["scene:3"] * 7 + ["blurred"] * 5)
    monkeypatch.setattr(motion, "samples", lambda path, a, b, fps=4.0: ss)
    monkeypatch.setattr(daily, "luma", lambda ing, mo: 0.5)
    mo = daily.Moment(media="v_g_00100", a=0.0, b=30.0, punch=0.0, label="STORM")
    text = daily.gameplay_short(_ing(), mo, "FLYING IN [GTA 6]", "WOULD YOU FLY IT?", "GTA 6 Storm", "ytal_red", shots=True)
    rows = [r for r in text.splitlines() if r.startswith("  ")]
    durs = [float(r.split("~")[1].split(",")[0]) for r in rows]
    starts = [float(r.split("@")[1].split(",")[0].replace("0:", "", 1)) for r in rows]
    assert 2 <= len(rows) <= 4 and durs[0] <= 3.0
    assert all(s1 - (s0 + d0) >= 1.4 for s0, d0, s1 in zip(starts, durs, starts[1:]))  # jumps, not one take
    assert all("+facecam" in r for r in rows) and daily.GAME_LEN[0] - 0.01 <= sum(durs) <= daily.GAME_LEN[1] + 0.01
    assert 'hook_pop:"FLYING IN|GTA 6|low"' in rows[0] and "WOULD YOU FLY IT?" in rows[-1]
    cams = [r.split(",")[2].split("+")[0] for r in rows]  # tight/wide alternation: a chase cam cut still reads
    assert cams[0] in daily.GP_WIDE + daily.GP_CARD_CAM  # opens wide
    assert not any("hook_pop" in r and r.split(",")[2].split("+")[0] in daily.GP_TIGHT for r in rows)  # W105
    assert all(x != y for x, y in zip(cams, cams[1:]))  # neighbours never share a framing
    assert len({round(d, 1) for d in durs[1:]}) == len(durs) - 1  # later shots differ in length (W109)


def test_shots_refuse_moments_that_look_alike():
    ss = _samples(["static"] * 4 + ["scene:7"] * 16 + ["blurred"] * 10)  # one place the whole time (a chase cam)
    with pytest.raises(ValueError, match="look alike"):
        motion.shots(ss, 0.0, 30.0)
    ok = motion.shots(_samples(["scene:1"] * 6 + ["scene:2"] * 6 + ["scene:3"] * 6), 0.0, 18.0)
    assert len(ok) >= 2


def test_a_fade_to_black_is_not_action():
    fade = motion.measure(_frames("fade"), np.arange(12) * 0.25)
    assert all(s.score == 0.0 for s in fade[1:])
    assert np.mean([s.score for s in motion.measure(_frames("scene:4"), np.arange(12) * 0.25)[1:]]) > 0.5


def test_gameplay_short_takes_editor_written_acts(monkeypatch):
    ss = _samples(["static"] * 4 + ["scene:1"] * 7 + ["scene:2"] * 7 + ["scene:3"] * 7 + ["blurred"] * 5)
    monkeypatch.setattr(motion, "samples", lambda path, a, b, fps=4.0: ss)
    monkeypatch.setattr(daily, "luma", lambda ing, mo: 0.5)
    segs = motion.shots(ss, 0.0, 30.0)
    t = segs[1][0] + 1.0                                    # inside the second shot (no card there)
    mo = daily.Moment(media="v_g_00100", a=0.0, b=30.0, punch=0.0, label="X", acts=((t, "panicking"),))
    text = daily.gameplay_short(_ing(), mo, "A|B", "WHY?", "T", "ytal_red", shots=True, game_audio=True)
    rows = [r for r in text.splitlines() if r.startswith("  ")]
    assert "bench: market_gta_gtagrandtheft_hits" in text
    act = next(r for r in rows if 'action_tag:"*PANICKING*"' in r)
    d = float(act.split("~")[1].split(",")[0])
    assert act.startswith("  _~") and f"|quote:{d:.2f}," in act and d <= daily.ACT_LEN + 0.3  # quote length follows
    assert sum(float(r.split("~")[1].split(",")[0]) for r in rows) == pytest.approx(sum(e - s for s, e in segs), abs=0.05)


def test_hook_pace_follows_the_named_market_profile():
    from cinetoken.bench import load_profile
    gta = load_profile("market_gta_gtagrandtheft_hits")
    assert gta and gta["metrics"]["asl"]["p50"] > 3.0  # GTA hits hold shots ~4-5 s; the streamer 1.8 s target does not apply


def test_gameplay_accents_differ_between_shorts(monkeypatch):
    ss = _samples(["static"] * 4 + ["scene:1"] * 7 + ["scene:2"] * 7 + ["scene:3"] * 7 + ["blurred"] * 5)
    monkeypatch.setattr(motion, "samples", lambda path, a, b, fps=4.0: ss)
    monkeypatch.setattr(daily, "luma", lambda ing, mo: 0.5)
    from cinetoken import dsl, novelty
    looks = []
    for title in ("A", "B", "C", "D", "E", "F"):
        mo = daily.Moment(media="v_g_00100", a=0.0, b=30.0, punch=0.0, label="X")
        text = daily.gameplay_short(_ing(), mo, "HOOK|LINE", "WHY?", title, "ytal_red", shots=True, game_audio=True)
        looks.append(novelty.effects(dsl.parse(text)[0]) - {"cam:facecam", "cam:bright", "mg:hook_pop"})
    assert len({frozenset(x) for x in looks}) >= 5  # six Shorts, (almost) six different accent sets
    again = daily.gameplay_short(_ing(), daily.Moment(media="v_g_00100", a=0.0, b=30.0, punch=0.0, label="X"), "HOOK|LINE", "WHY?", "A", "ytal_red", shots=True, game_audio=True)
    assert novelty.effects(dsl.parse(again)[0]) - {"cam:facecam", "cam:bright", "mg:hook_pop"} == looks[0]  # same Short, same look


def test_clip_edges_move_to_the_gap_between_words():
    words = [(1.0, 1.5, "copy"), (1.6, 2.2, "copy"), (5.0, 5.4, "no")]
    out = daily._snap_to_words([(1.4, 3.0), (5.2, 8.0)], words)
    assert out[0][0] == 1.5 and out[1][0] in (5.0, 5.4)  # off the word, to its nearer end
    assert daily._snap_to_words([(1.2, 3.0)], [(0.5, 1.9, "loooong")]) == [(1.2, 3.0)]  # no gap within reach: kept
