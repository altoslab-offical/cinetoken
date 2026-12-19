"""v1.5.6 daily/gold: line beats, punch timing, gold Short/long structure, caption censor, scan resilience."""
import time

from cinetoken import daily
from cinetoken.captions import censor
from cinetoken.model import Ingest, Media, Sentence, Word


def _ing(words):
    sents = [Sentence(id="s0001", src="v_a", start=words[0][0], end=words[-1][1], text=" ".join(w for _, _, w in words),
                      words=[Word(w=w, start=a, end=b) for a, b, w in words])]
    m = Media(id="v_a", kind="talk", path="/nonexistent.mp4", fingerprint="0:0", dur=60.0, has_video=True, has_audio=True)
    return Ingest(media=[m], sentences=sents)


WORDS = [(10.0, 10.3, "Asian"), (10.3, 10.7, "food,"), (10.8, 11.1, "sometimes"), (11.1, 11.4, "it"), (11.4, 11.8, "tastes"),
         (11.8, 12.1, "like"), (12.1, 12.4, "eating"), (12.4, 12.6, "out"), (12.6, 12.8, "of"), (12.8, 13.4, "aquarium."),
         (14.6, 14.9, "What's"), (14.9, 15.1, "an"), (15.1, 15.7, "aquarium?"), (15.8, 16.3, "Oh"), (16.3, 16.6, "my"), (16.6, 17.0, "god.")]


def test_beats_cut_dead_air_and_cap_length():
    beats = daily._beats(WORDS, 9.5, 17.5)
    assert all(e - s <= daily.BEAT[1] + 0.25 for s, e, _ in beats)
    assert not any(s < 14.4 < e for s, e, _ in beats)  # the 1.2 s pause between 13.4 and 14.6 is cut out


def test_stamp_lands_on_the_punch_word(monkeypatch):
    monkeypatch.setattr(daily, "luma", lambda ing, mo: 0.2)  # dark source: +bright everywhere
    mo = daily.Moment("v_a", 9.8, 17.2, 0.0, "AQUARIUM", stamp="AQUARIUM?!", punch_word="aquarium")
    text = daily.gold_short(_ing(WORDS), mo, "Theo Von Said It", "THEO VON|WENT TOO FAR")
    rows = [r for r in text.splitlines() if r.startswith("  ")]
    assert 'hook_pop:"THEO VON|WENT TOO FAR"' in rows[0] and "|hold" in rows[1]
    k = next(i for i, r in enumerate(rows) if "react_stamp" in r)
    assert rows[k].startswith("  @v_a@12.8~")  # the beat starts on "aquarium."
    assert "|still" in rows[k - 1] and "vine_boom" in rows[k] and "shake_flash" in rows[k]
    assert "SUB FOR DAILY RAY" in rows[-1] and all("+bright" in r for r in rows if r.startswith("  @"))
    assert 'aspect: "9:16"' in text and "burn_subs: pop" in text and "bench: ref_zylok" in text


def test_long_countdown_has_numbered_cards_and_replays(monkeypatch):
    monkeypatch.setattr(daily, "luma", lambda ing, mo: 0.6)
    ing = _ing(WORDS)
    mos = [daily.Moment("v_a", 9.8, 17.2, 12.8, "ONE", stamp="A"), daily.Moment("v_a", 9.8, 17.2, 15.1, "TWO", who="Ray|Car")]
    text, chaps = daily.gold_long(ing, mos, "Top 2", "RAY'S TOP 2", "FUNNIEST", "Next: fails")
    assert chaps == ["#2 ONE", "#1 TWO"]
    assert 'hook_pop:"#2|ONE"' in text and 'hook_pop:"#1|TWO"' in text and 'lower_third:"Ray|Car"' in text
    assert text.count("INSTANT REPLAY") == 2 and 'cta_minimal:"Next: fails"' in text and "+bright" not in text


def test_censor_masks_profanity_only():
    assert censor("What the fuck? Fucking man, shit bro") == "What the f*ck? F*cking man, sh*t bro"
    assert censor("class is lame, damn, assistant") == "class is lame, damn, assistant"


def test_scan_skips_unreadable_videos(monkeypatch):
    calls = []

    def fake_run(args):
        url = args[-1]
        calls.append(url)
        if "/streams" in url or "/videos" in url:
            return "aaa\nbbb\n"
        if url.endswith("aaa"):
            raise RuntimeError("Sign in to confirm your age")
        return f"bbb\tRAY LIVE\t3600\t{int(time.time())}\t20991231\t900000000\tNew Crib"

    monkeypatch.setattr(daily, "_ytdlp", lambda: "yt-dlp")
    monkeypatch.setattr(daily, "_run", fake_run)
    out = daily.scan(["@RayLiveee"], hours=24)
    assert [v["id"] for v in out] == ["bbb"] and out[0]["minutes"] == 60


def test_pad_never_reaches_into_a_neighbouring_moment():
    a = daily.Moment("v_a", 100, 120, 110, "A")
    b = daily.Moment("v_a", 130, 150, 140, "B")
    c = daily.Moment("v_b", 118, 140, 125, "C")
    pa, pb, pc = daily.pad_all([a, b, c], [18, 16])
    assert pa.b == pb.a == 125 and pa.a == 82 and pb.b == 166
    assert (pc.a, pc.b) == (100, 156)  # another stream: padded freely


def test_chapters_fold_a_short_cold_open_into_the_first():
    from types import SimpleNamespace as NS

    from cinetoken.publish import chapters

    mg = lambda *a: NS(type="hook_pop", args=list(a))  # noqa: E731
    shots = [NS(mg=mg("RAY'S TOP 2", "FUNNIEST"), mg3=[]), NS(mg=None, mg3=[]), NS(mg=mg("#2", "ONE"), mg3=[]),
             NS(mg=mg("#2", "ONE", "hold"), mg3=[]), NS(mg=mg("#1", "TWO"), mg3=[])]
    tl = NS(fps=30, shot_frames=[(0, 45), (45, 90), (90, 600), (600, 900), (900, 1200)])
    assert chapters(NS(shots=shots), tl) == ["0:00 #2 ONE", "0:30 #1 TWO"]


def test_wide_pop_captions_sit_in_the_subtitle_band():
    from cinetoken.captions import choose_slots

    L = {"band_h": 248, "ml": 96, "mr": 96, "fs": 92, "wrap_w": 18}  # real 16:9 pop layout
    face_mid = [[0.35, 0.45, 0.3, 0.3, 0.9]]  # x, y, w, h: a face over the 0.62 band
    assert choose_slots([(0, 1, "YO")], L, 1920, 1080, [face_mid]) == [0.86]
    assert choose_slots([(0, 1, "YO")], L, 1920, 1080, [[]], [((0.72, 0.95),)]) == [0.25]  # lower third up: the band is too tall for mid, so top
    low_left = [[0.267, 0.62, 0.107, 0.19, 0.77], [0.27, 0.25, 0.063, 0.112, 0.75]]  # the real 5:47 frame
    assert choose_slots([(0, 1, "F*CKING CRAZY.")], L, 1920, 1080, [low_left]) == [0.92]
    assert choose_slots([(0, 1, "GO?")], L, 1920, 1080, [low_left]) == [0.86]  # a short word clears the face


def test_slur_beats_never_reach_the_audio():
    w = [(1.0, 1.3, "you're"), (1.3, 1.6, "acting"), (1.6, 1.8, "like"), (1.8, 2.0, "a"), (2.0, 2.4, "nigga,"),
         (2.45, 2.7, "break"), (2.7, 2.9, "it"), (2.9, 3.2, "out")]
    beats = daily._beats(w, 0.5, 3.5, (0.4, 0.9))
    assert beats and not any(s < 2.48 and e > 1.92 for s, e, _ in beats)


def test_c5_judges_pop_captions_on_their_own_width():
    from cinetoken.subsafe import _face_hits, _text_x
    L = {"fs": 64, "ml": 96, "wrap_w": 11}
    side_face = [[0.19, 0.55, 0.17, 0.40, 0.9]]  # sits under the band, well left of a short centred word
    x = _text_x("GO?", L, 1920)
    assert x[0] > 0.45 and not _face_hits(side_face, (0.80, 0.92), x)
    assert _face_hits([[0.47, 0.75, 0.1, 0.2, 0.9]], (0.80, 0.92), x)  # a face right under it still fails
    wide = _text_x("THIS IS A MUCH LONGER LINE", L, 1920)
    assert wide[0] >= 96 / 1920 - 1e-9


def test_tag_captions_are_stroked_phrases_with_a_gold_word(tmp_path):
    from PIL import Image
    from cinetoken.captions import TAG_ACCENT, _pop_chunks, _render_pop_png

    chunks = _pop_chunks([(0.0, 2.0, "THEO SAID ASIAN FOOD TASTES LIKE AN AQUARIUM")], 14)
    assert chunks and all(len(t) <= 14 or " " not in t for _, _, t in chunks)
    p = tmp_path / "t.png"
    _render_pop_png(p, ["CAN", "I", "RETURN", "IT?"], 2, 96, 1080, 230, 950, 540, 10, 1.0, "tag")
    px = [Image.open(p).convert("RGBA").getpixel((x, 115)) for x in range(1080)]
    gold = [x for x, c in enumerate(px) if c[3] > 250 and abs(c[0] - TAG_ACCENT[0]) < 8 and abs(c[2] - TAG_ACCENT[2]) < 30]
    white = [x for x, c in enumerate(px) if c[3] > 250 and min(c[:3]) > 245]
    assert gold and white and min(gold) > min(white)  # the active third word is gold, the words before it white
    assert sum(1 for c in px if c[3] > 250 and max(c[:3]) < 10) > 20  # a black edge, not a box: most of the row is clear
    assert sum(1 for c in px if c[3] == 0) > 100  # clear frame left and right of the phrase


def test_short_pace_checks_follow_the_named_bench():
    from cinetoken.lint import streamer_short_checks
    from types import SimpleNamespace as N

    tl = N(shot_frames=[(0, 111), (111, 168), (168, 264), (264, 384), (384, 450), (450, 600)], total_frames=600, fps=30)
    e = lambda bench: N(mode="variety-streamer", aspect="9:16", burn_subs="tag", bench=bench)
    assert {i.code for i in streamer_short_checks(e(None), tl)} >= {"W342", "W343"}  # Zylok pace
    assert not {i.code for i in streamer_short_checks(e("ref_hits"), tl)} & {"W342", "W343"}  # clip-channel hits pace


def test_clip_short_is_market_hit_style(monkeypatch):
    monkeypatch.setattr(daily, "luma", lambda ing, mo: 0.2)  # dark source: +vivid grade
    mo = daily.Moment("v_a", 9.8, 17.2, 0.0, "AQUARIUM", stamp="WHAT?!", punch_word="aquarium")
    text = daily.clip_short(_ing(WORDS), mo, react=mo.stamp)
    rows = [r for r in text.splitlines() if r.startswith("  @")]
    assert 'action_tag:"*AQUARIUM*"' in rows[0]  # context label first, no title card
    assert any('action_tag:"*WHAT?!*"' in r for r in rows[1:])  # reaction label after the punch
    assert not any(x in text for x in ("hook_pop", "react_stamp", "shake_flash", "INSTANT REPLAY", "SUB FOR"))
    shots = [r for r in text.splitlines() if r.startswith("  @") or r.startswith("  _~")]
    k = next(i for i, r in enumerate(shots) if "|still," in r)  # market 2026-12-12: the hush before the punch stays
    assert "vine_boom" in shots[k + 1] and "punch_face" not in shots[k]
    assert float(rows[0].split("~")[1].split(",")[0]) <= daily.FIRST_CUT_MAX  # first cut by 2 s
    assert all("+vivid" in r for r in rows)
    assert "burn_subs: tag" in text and "bench: market_streamer_hits" in text and "pace: natural" in text


def test_clip_window_keeps_the_punch_and_its_reaction():
    mo = daily.Moment("v_a", 0.0, 60.0, 40.0, "X")
    a, b = daily.clip_window(mo, [])
    assert b == 43.5 and b - a == daily.SHORT_LEN[1]


def test_slot_picker_keeps_a_margin_under_the_c5_threshold():
    from cinetoken.captions import POP_SLOTS, choose_slots

    L = {"band_h": 140, "ml": 60, "mr": 60, "fs": 88, "wrap_w": 9}
    face = [[0.31, 0.346, 0.51, 0.284, 0.9]]  # close-up chin at 0.63: the 0.62 band covers ~16% of it (C5 fails at 20%)
    slot = choose_slots([(0.0, 0.5, "BAD.")], L, 1080, 1920, [face])[0]
    assert slot != POP_SLOTS[0]


def test_c5_reads_slots_by_cue_order_when_starts_collide():
    from cinetoken.subsafe import _slot_of

    slots = [(7.873, 0.25), (7.873, 0.62)]  # two cards that start on the same frame
    assert _slot_of(slots, 0, 7.873, 2) == 0.25 and _slot_of(slots, 1, 7.873, 2) == 0.62


def test_story_long_has_cold_open_chapter_cards_and_commentary(monkeypatch):
    monkeypatch.setattr(daily, "luma", lambda ing, mo: 0.6)
    ing = _ing(WORDS)
    m1 = {"media": "v_a", "a": 9.8, "b": 17.2, "punch": 12.8, "label": "ONE", "stamp": "A", "tease": True}
    m2 = {"media": "v_a", "a": 9.8, "b": 17.2, "punch": 15.1, "label": "TWO", "note": "OUR [OWN] WORDS"}
    chapters = [{"kicker": "MOVE-IN", "line": "NO [LIGHTS]", "moments": [m1]}, {"kicker": "CARS", "line": "THE [LAMBO]", "moments": [m2]}]
    text = daily.story_long(ing, chapters, "Ray Moved In", "FOR [MORE]", hook="FIRST [WEEK]")
    rows = [r for r in text.splitlines() if r.startswith("  ")]
    assert rows[0].startswith("  @v_a@12.3~1.20") and 'story_card:"|FIRST [WEEK]"' in rows[0]  # teaser opens on the punch
    assert 'story_card:"MOVE-IN|NO [LIGHTS]"' in rows[1] and 'story_card:"CARS|THE [LAMBO]"' in text
    assert "|quote:2.60" in rows[1] and "|still" not in rows[1]  # the card plays room sound, never dead air
    assert 'story_card:"|OUR [OWN] WORDS"' in text and 'story_card:"SUBSCRIBE|FOR [MORE]"' in rows[-1]
    assert 'aspect: "16:9"' in text and "burn_subs: tag" in text


def test_story_long_shakes_only_big_reactions(monkeypatch):
    monkeypatch.setattr(daily, "luma", lambda ing, mo: 0.6)
    ing = _ing(WORDS)
    big = {"media": "v_a", "a": 9.8, "b": 17.2, "punch": 12.8, "label": "ONE", "stamp": "HOW?!"}
    calm = {"media": "v_a", "a": 9.8, "b": 17.2, "punch": 15.1, "label": "TWO", "stamp": "SO LOW"}
    text = daily.story_long(ing, [{"kicker": "A", "line": "X", "moments": [big]}, {"kicker": "B", "line": "Y", "moments": [calm]}],
                            "Ray Test", "END")
    one, two = text.split('story_card:"B|Y"')
    assert "shake_flash" in one and "shake_flash" not in two and ",smash," in two  # "?!" shakes, a label does not


def test_story_short_carries_our_intro_bridge_and_take(monkeypatch):
    monkeypatch.setattr(daily, "luma", lambda ing, mo: 0.5)
    one = daily.Moment("v_a", 9.8, 13.6, 0.0, "AQUARIUM", stamp="AQUARIUM?!", punch_word="aquarium")
    two = daily.Moment("v_a", 14.4, 17.2, 0.0, "WHAT", stamp="OH NO", punch_word="aquarium?")
    text = daily.story_short(_ing(WORDS), [(one, ""), (two, "THEN HE [ASKED] WHAT IT IS")],
                             "THEO VON [WENT THERE]", "WHO WAS [RIGHT]?", "Ray And Theo Von")
    rows = [r for r in text.splitlines() if r.startswith("  ")]
    assert 'story_card:"|THEO VON [WENT THERE]"' in rows[0] and rows[0].startswith("  @v_a@")  # our card over live footage
    assert any('story_card:"|THEN HE [ASKED] WHAT IT IS"' in r for r in rows[1:-1])
    assert [r for r in rows if r.startswith("  @")][-1].startswith("  @v_a@") and 'story_card:"|WHO WAS [RIGHT]?"' in [r for r in rows if r.startswith("  @")][-1]  # on live footage, no extra card
    assert 'aspect: "9:16"' in text and "burn_subs: tag" in text


def test_story_short_merges_a_tail_too_short_to_read_the_take_on():
    rows = ['  @v_a@20.64~1.72,line,punch_115,hard,_,_', '  @v_a@22.36~0.44,line,punch_130,hard,_,vine_boom']
    assert daily._merge_tail(rows) == ['  @v_a@20.64~2.16,line,punch_115,hard,_,_']
    jump = ['  @v_a@10~1.72,line,static,hard,_,_', '  @v_a@22.36~0.44,line,punch_130,hard,_,_']
    assert daily._merge_tail(jump) == jump  # a jump cut is not a tail: leave it


def test_story_long_end_card_rides_live_sound_and_wide_keeps_faces_clear(monkeypatch):
    monkeypatch.setattr(daily, "luma", lambda ing, mo: 0.6)
    m = {"media": "v_a", "a": 9.8, "b": 17.2, "punch": 12.8, "label": "ONE", "stamp": "HOW?!", "wide": True}
    text = daily.story_long(_ing(WORDS), [{"kicker": "A", "line": "X", "moments": [m]}], "Ray Test", "END")
    rows = [r for r in text.splitlines() if r.startswith("  ")]
    assert rows[-1].startswith("  @v_a@") and 'story_card:"SUBSCRIBE|END"' in rows[-1]  # no card past the stream's end
    assert not any(cam in text for cam in (",punch_face", ",push_face", ",punch_115", ",punch_130"))


def test_story_short_looks_differ_and_unknown_look_is_refused(monkeypatch):
    monkeypatch.setattr(daily, "luma", lambda ing, mo: 0.5)
    one = daily.Moment("v_a", 9.8, 13.6, 0.0, "AQUARIUM", stamp="AQUARIUM?!", punch_word="aquarium")
    two = daily.Moment("v_a", 14.4, 17.2, 0.0, "WHAT", stamp="OH NO", punch_word="aquarium?")
    beats = [(one, ""), (two, "THEN HE ASKED")]
    meme = daily.story_short(_ing(WORDS), beats, "RAY GOT *DENIED*", "WHO WAS RIGHT?", "Ray Test", look="meme")
    pill = daily.story_short(_ing(WORDS), beats, "THE AQUARIUM", "WHO WAS RIGHT?", "Ray Test", look="pill")
    rows = [r for r in meme.splitlines() if r.startswith("  ")]
    assert 'meme_hook:"RAY GOT *DENIED*"' in rows[0] and 'comedy_pop:"WHO WAS RIGHT?"' in [r for r in rows if r.startswith("  @")][-1]
    assert any('story_card:"|THEN HE ASKED"' in r for r in rows)  # bridge notes read the same in every look
    assert "burn_subs: pop" in meme and "burn_subs: pop" in pill
    assert 'chapter_pill:"STORY|THE AQUARIUM"' in pill and 'hook_pop:"WHO WAS RIGHT?||hold"' in pill
    import pytest
    with pytest.raises(ValueError):
        daily.story_short(_ing(WORDS), beats, "A", "B", "Ray Test", look="fancy")


def test_merge_tail_leaves_a_tail_after_a_held_still_alone():
    rows = ['  _~0.34,v_a@11:04.18|still,static,hard,_,_', '  @v_a@11:04.18~0.52,line,punch_face,smash,_,vine_boom']
    assert daily._merge_tail(rows, min_d=2.5) == rows


def test_chapter_card_room_sound_comes_from_speech_not_a_hush():
    ing = _ing([(10.0, 10.5, "yo"), (10.5, 11.0, "bro")])
    assert daily._room_lead(ing, "v_a", 12.0, 2.6) == 9.4  # speech in the 2.6 s before the scene: keep it
    assert daily._room_lead(ing, "v_a", 20.0, 2.6) == 11.0 - 2.6  # 9 s hush before the scene: end on the last words
    assert daily._room_lead(ing, "v_a", 1.0, 2.6) == 0.0
    assert daily._room_lead(ing, "v_a", 0.0, 2.6, 36.0) == 36.0  # a scene at 0 s: room sound from after it, never its own start


def test_wide_captions_go_to_the_top_edge_when_a_face_call_fills_the_frame_but_never_under_a_story_card():
    from cinetoken.captions import choose_slots, mg_zones
    from cinetoken.model import Mg

    L = {"band_h": 230, "ml": 115, "mr": 115, "fs": 96, "wrap_w": 14}  # 16:9 tag layout
    big = [[0.36, 0.26, 0.28, 0.74, 0.9]]  # a FaceTime face from the cap brim to the frame edge
    assert choose_slots([(0, 1, "PARTY?")], L, 1920, 1080, [big]) == [0.12]
    card = mg_zones(Mg(type="story_card", args=["", "LINE"]), 1920, 1080)
    assert choose_slots([(0, 1, "PARTY?")], L, 1920, 1080, [big], [card])[0] != 0.12


def test_wide_captions_slide_beside_a_face_when_every_band_hits_one():
    from cinetoken.captions import choose_slots, side_x, slot_parts

    L = {"band_h": 230, "ml": 115, "mr": 115, "fs": 96, "wrap_w": 14}
    call = [[0.37, 0.30, 0.26, 0.70, 0.9], [0.38, 0.0, 0.06, 0.22, 0.9], [0.03, 0.42, 0.1, 0.25, 0.9]]  # the real 4:11 frame
    (v,) = choose_slots([(0, 1, "PARTY?")], L, 1920, 1080, [call])
    c, side = slot_parts(v)
    assert side in (1, 2) and c in (0.86, 0.92, 0.62, 0.25, 0.12)
    x0, x1 = side_x((0.45, 0.55), side, L, 1920)
    assert abs(x1 - x0 - 0.1) < 1e-9 and (x0 == 115 / 1920 or x1 == 1 - 115 / 1920)
    assert choose_slots([(0, 1, "PARTY?")], L, 1080, 1920, [call])[0] < 10  # 9:16 never slides


def test_story_short_facecam_stacks_every_shot():
    ing = _ing(WORDS)
    mo = daily.Moment(media="v_a", a=10.0, b=14.0, punch=12.0, label="X", stamp="Y")
    text = daily.story_short(ing, [(mo, "")], "INTRO", "TAKE", "T", facecam=True)
    rows = [r for r in text.splitlines() if r.startswith("  ")]
    cams = [r.split(",")[2] for r in rows]
    assert rows and all(c.endswith("+facecam+face_move") for c in cams)  # every shot stacked, the move on the face
    assert len({c.split("+")[0] for c in cams}) > 1 and not any(c.startswith(("punch_face", "push_face", "punch_130")) for c in cams)
    assert "facecam" not in daily.story_short(ing, [(mo, "")], "INTRO", "TAKE", "T")


def test_early_first_cut_splits_a_long_opening_beat_at_a_word_end():
    rows = ['  @v_a@0:10~3.20,line,push_slow,hard,story_card:"|X",whoosh_fast', "  @v_a@0:13.2~1.00,line,static,hard,_,_"]
    words = [(10.0, 10.4, "so"), (10.5, 11.7, "listen"), (12.0, 12.6, "bro")]
    out = daily._early_first_cut(rows, words)
    assert out[0] == '  @v_a@10~1.70,line,push_slow,hard,story_card:"|X",whoosh_fast'  # word end 11.7, card kept
    assert out[1] == "  @v_a@12~1.20,line,punch_115,hard,_,_" and out[2] == rows[1]  # the 0.3 s pause is dropped
    nxt = daily._early_first_cut([rows[0], "  @v_a@0:13.2~1.00,line,punch_115+pop_color,hard,_,_"], words)
    assert nxt[2] == "  @v_a@0:13.2~1.00,line,static+pop_color,hard,_,_"  # never two punch-ins in a row
    assert daily._early_first_cut(rows[1:], words) == rows[1:]  # short first beats stay


def test_short_starts_on_the_first_real_word():
    rows = ['  @v_a@131~2.60,line,push_slow,hard,meme_hook:"X",_', "  @v_a@134.61~1.34,line,static,hard,_,_"]
    words = [(131.01, 131.37, "but"), (131.37, 131.87, "anyway,"), (131.87, 132.15, "check"), (132.15, 132.29, "out")]
    out = daily._trim_lead_filler(rows, words)
    assert out[0] == '  @v_a@2:11.82~1.78,line,push_slow,hard,meme_hook:"X",_' and out[1] == rows[1]
    assert daily._trim_lead_filler(rows, words[2:]) == rows  # already starts on a real word


def test_action_captions_split_the_nearest_free_row():
    rows = ['  @v_a@2.2~1.30,line,static,hard,action_tag:"*CTX*",_', "  @v_a@4.18~2.00,line,push_slow,hard,_,_"]
    out = daily._act_rows(rows, [(3.6, "stares")], [])          # 3.6 s was dead air: lands on the next free row
    assert out[1] == '  @v_a@4.18~1.20,line,push_slow,hard,action_tag:"*STARES*",_'
    assert out[2] == "  @v_a@5.38~0.80,line,push_slow,hard,_,_" and out[0] == rows[0]
    mid = daily._act_rows(["  @v_a@10~4.00,line,static,hard,_,_"], [(11.0, "laughs")], [])
    assert mid == ["  @v_a@10~1.00,line,static,hard,_,_", '  @v_a@11~1.20,line,static,hard,action_tag:"*LAUGHS*",_',
                   "  @v_a@12.2~1.80,line,static,hard,_,_"]
    import pytest
    with pytest.raises(ValueError):
        daily._act_rows(rows[:1], [(3.0, "x")], [])               # only a carded row near: an error, not a drop


def test_cards_never_sit_on_a_130_punch():
    rows = ['  @v_x@1~1.10,line,punch_130+pop_color,hard,comedy_pop:"WOULD YOU RIDE IT?",vine_boom',
            '  @v_x@3~1.00,line,punch_130,hard,_,_']
    out = daily._calm_cards(rows)
    assert out[0].split(",")[2] == "push_slow+pop_color" and out[1] == rows[1]  # card-free rows keep their punch


def test_story_accents_follow_the_short_seed():
    rows = ['  @v_x@1~1.10,line,push_slow+pop_color,hard,_,_', '  @v_x@3~1.00,line,punch_130,hard,_,vine_boom']
    looks = {tuple(daily._vary_story(rows, seed)) for seed in range(40)}
    assert len(looks) >= 6  # five punch sounds x three slow moves
    assert daily._vary_story(rows, 7) == daily._vary_story(rows, 7)


def test_story_cut_edges_leave_words_whole_but_seams_stay():
    words = {"v_x": [(14.06, 14.6, "Oh,"), (20.0, 20.5, "yo")]}
    rows = ["  @v_x@12~2.16,line,static,hard,_,_",       # ends 14.16: inside "Oh," -> back to 14.06
            "  @v_x@19.9~0.3,line,static,hard,_,_",       # ends 20.2 inside "yo", but the next row continues the take
            "  @v_x@20.2~1.0,line,punch_115,hard,_,_"]
    out = daily._snap_rows(rows, words)
    assert out[0].startswith("  @v_x@12~2.06,") and out[1] == rows[1] and out[2] == rows[2]


def test_story_punch_sound_lands_on_the_last_word_and_a_final_punch_gets_a_freeze():
    rows = ["  @v_x@10~1.5,line,static+facecam,hard,_,vine_boom",
            "  @v_x@12~1.0,line,push_slow+facecam,hard,_,_",
            "  @v_x@14~2.0,line,punch_face+shake_hit+facecam,shake_flash,comedy_pop:\"WORTH IT?\",vine_boom"]
    out = daily._vary_story(rows, 3)
    assert out[3].endswith(',comedy_pop:"WORTH IT?",_')  # the end card stays through the freeze
    assert out[0].endswith("@punch") and out[2].endswith("@punch")
    assert len(out) == 4 and "|still,static+facecam," in out[3] and out[3].startswith(f"  _~{daily.FREEZE_TAIL:.2f},v_x@")


def test_facecam_jump_cuts_change_framing_and_stills_keep_the_grade():
    rows = ["  @v_x@1~1.0,line,punch_face+vivid,hard,_,_", "  @v_x@2~1.0,line,punch_115+vivid,hard,_,_",
            "  _~0.34,v_x@3|still,punch_115+vivid,hard,_,_", "  @v_x@3~1.0,line,punch_130+vivid,shake_flash,_,_"]
    cams = [r.split(",")[2] for r in daily._facecam_rows(rows)]
    assert cams[0].split("+")[0] != cams[1].split("+")[0]  # no two rows in a row at one framing
    assert cams[2].startswith("static+") and cams[3].startswith("punch_115+")  # wide beat, then the punch-in
    assert all("+vivid" in c and c.endswith("+facecam+face_move") for c in cams)


def test_facecam_cards_move_off_the_face():
    r = '  @v_x@1~1.0,line,static,hard,meme_hook:"RAY WAITED *ALL NIGHT*",_'
    assert daily._low_card(r).endswith('meme_hook:"RAY WAITED *ALL NIGHT*||low",_')
    assert daily._low_card('x,story_card:"|WHO WAS [RIGHT]?",_').endswith('story_card:"|WHO WAS [RIGHT]?|low",_')
    assert daily._low_card('x,hook_pop:"TAKE||hold",_').endswith('hook_pop:"TAKE||hold low",_')
    assert daily._low_card(daily._low_card('x,comedy_pop:"A",_')) == 'x,comedy_pop:"A|low",_'


def test_card_markup_matches_the_card():
    assert daily.LOOKS["meme"][0]("FOR [GTA 6]") == 'meme_hook:"FOR *GTA 6*"'
    assert daily.LOOKS["pill"][1]("OR [PAY IT]?") == 'hook_pop:"OR PAY IT?||hold"'


def test_lint_flags_brackets_a_card_would_print():
    from cinetoken import dsl, lint

    text = ('v: 1\ntitle: "t"\naspect: "9:16"\nshots[2]{at,vis,cam,cut,mg,sfx}:\n'
            '  _~1.0,black,static,hard,meme_hook:"FOR [GTA 6]",_\n  _~1.0,black,static,hard,story_card:"|FOR [GTA 6]",_\n')
    edit, _ = dsl.parse(text)
    issues = lint.literal_marks(edit)
    assert [i.code for i in issues] == ["W345"] and issues[0].row == edit.shots[0].row


def test_story_hit_camera_varies_by_short():
    rows = ["  @v_x@1~1.0,line,punch_130+pop_color,hard,_,_"]
    got = {daily._vary_story(rows, s)[0].split(",")[2].split("+")[0] for s in range(0, 4096, 256)}
    assert got == set(daily.STORY_HIT_CAM)
