"""v1.5.1: Antigravity's engine requests of 2026-12-09 (docs/REQUESTS.md)."""

from __future__ import annotations

import wave

import numpy as np

from cinetoken import assets, captions, catalog, dsl, flash, synth
from cinetoken.lint import lint_text
from cinetoken.look import find, media_lines
from cinetoken.model import Ingest, Media, Mg, Sentence, Word


def _stream_ingest() -> Ingest:
    """A stream VOD and a separate narration file whose sentence ids both start at s001 (the Ray project's shape)."""
    vod = [Sentence(id=f"s{i:03d}", src="vod", start=10.0 * i, end=10.0 * i + 2.0, text=f"let me snitch number {i}",
                    words=[Word(w=w, start=10.0 * i + 0.4 * k, end=10.0 * i + 0.4 * k + 0.35) for k, w in enumerate(f"let me snitch number {i}".split())])
           for i in range(1, 30)]
    vo = [Sentence(id=f"s{i:03d}", src="vo_x", start=3.0 * i, end=3.0 * i + 2.5, text="narration words here") for i in range(1, 6)]
    return Ingest(media=[
        Media(id="vod", kind="talk", path="/nonexistent/vod.mp4", fingerprint="a", dur=400.0, has_video=True, has_audio=True, width=1920, height=1080, fps=30),
        Media(id="vo_x", kind="talk", path="/nonexistent/vo.wav", fingerprint="b", dur=20.0, has_video=False, has_audio=True),
    ], sentences=vod + vo)


HEAD = 'title: t\nmode: variety-streamer\naspect: "9:16"\nfps: 30\nguard: off\nburn_subs: pop\n'


def test_find_searches_a_talk_sources_sentences():
    ing = _stream_ingest()
    assert len(media_lines(ing, ing.media_by_id()["vod"])) == 29
    hits = find(ing, "vod", "snitch number 7")
    assert hits and "number 7" in hits[0]


def test_drop_accepts_ranges_and_the_formatter_writes_them_back():
    assert dsl._sid_range("s136-s289")[0] == "s136" and len(dsl._sid_range("s136-s289")) == 154
    assert dsl._sid_range("s09-12") == ["s09", "s10", "s11", "s12"]
    assert dsl._sid_runs(["s001", "s002", "s003", "s005"]) == ["s001-s003", "s005"]


def test_line_beat_only_edit_needs_no_vo_and_gets_word_captions():
    ing = _stream_ingest()
    text = HEAD + "shots[2]{at,vis,cam,cut,mg,sfx}:\n  @vod@70.0~2.0,line,punch_face,hard,_,_\n  @vod@120.0~2.0,line,push_face,hard,_,_\n"
    edit, tl, issues = lint_text(text, ing)
    assert tl is not None, [i.render() for i in issues]
    assert not [i for i in issues if i.code in ("E002", "E003")]
    cues = captions.cues(edit, tl, ing)
    assert cues and "snitch" in " ".join(t for _, _, t in cues)


def test_vod_named_in_vo_and_cut_as_line_beats_needs_no_drop_list():
    ing = _stream_ingest()
    text = HEAD + "vo: vod\nshots[2]{at,vis,cam,cut,mg,sfx}:\n  @vod@70.0~2.0,line,punch_face,hard,_,_\n  s003,vod@30,push_face,hard,_,_\n"
    _, tl, issues = lint_text(text, ing)
    assert tl is not None and not [i for i in issues if i.code == "E003"]


def test_positioned_graphics_block_the_caption_slot_they_cover():
    z = captions.mg_zones(Mg(type="arrow_point", args=["x:.42,y:.62", "THE TABLET"]), 1080, 1920)
    assert z and z[0][0] < 0.62 < z[0][1]
    assert captions.mg_zones(Mg(type="arrow_point", args=["x:.42,y:.62"]), 1920, 1080)  # 16:9 too


def test_final_masters_have_a_bitrate_ceiling():
    from cinetoken.render import Settings

    vt = Settings("final", 1080, 1920, 30, "vt", "tetrahedral").encode_args()
    assert "-q:v" not in vt and vt[vt.index("-b:v") + 1] == "16000k" and "-maxrate" in vt
    x264 = Settings("final", 1920, 1080, 24, "x264", "tetrahedral").encode_args()
    assert "-crf" in x264 and "-maxrate" in x264


def test_chapter_card_paper_flash_is_allowed_but_a_dark_plate_is_not():
    f = np.full((40, 18, 32, 3), 60.0, np.float32)
    f += np.random.default_rng(0).uniform(0, 40, f.shape).astype(np.float32)  # textured footage
    f[10:13] = 246.0  # the card's #f6f3ea flash, flat
    f[25:27] = 12.0  # a flat dark logo plate
    hits = flash.find_flashes(f, allowed_micro=[(8, 30)], allowed_white=[(8, 30)])
    assert [h[0] for h in hits] == [25]


def test_new_graphics_and_meme_sounds_are_first_class():
    for code in ("meme_hook", "chapter_pill", "comedy_pop"):
        assert catalog.MG[code][0] == "ok"
    for code in ("fahhh", "metal_pipe", "boowomp", "bruh_real", "cartoon_slip"):
        assert catalog.SFX[code][0] == "ok"
        x = synth.SFX_GEN[code](np.random.default_rng(1))
        assert x.ndim == 2 and np.isfinite(x).all() and 0.1 < np.abs(x).max() <= 1.0


def _wav(p, secs=0.4):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(48000 * secs)) / 48000
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes((np.sin(2 * np.pi * 440 * t) * 12000).astype(np.int16).tobytes())


def test_import_pack_is_additive_by_category(tmp_path, monkeypatch):
    monkeypatch.setenv("CINETOKEN_HOME", str(tmp_path / "home"))
    assets.registry.cache_clear()
    _wav(tmp_path / "a" / "x1.wav")
    _wav(tmp_path / "b" / "metal_pipe" / "p1.wav")
    assets.import_pack(tmp_path / "a", "memes", "fahhh", log=lambda *_: None)
    assets.import_pack(tmp_path / "b", "memes", log=lambda *_: None)  # category from the folder name
    assets.import_pack(tmp_path / "a", "memes", "fahhh", log=lambda *_: None)  # re-import replaces only fahhh
    rows = [r for r in assets._load_rows(assets.assets_dir()) if r.get("pack") == "memes"]
    assert sorted(r["cat"] for r in rows) == ["fahhh", "metal_pipe"]
    assets.registry.cache_clear()


def test_hook_pop_zone_fits_its_text_so_captions_can_sit_above_a_low_face():
    from cinetoken.model import Mg
    one = captions.mg_zones(Mg(type="hook_pop", args=["U-HAUL ROOM?", "", "hold"]), 1080, 1920)[0]
    two = captions.mg_zones(Mg(type="hook_pop", args=["WHO WAS RIGHT ABOUT THE ROOM?", "KAI OR RAY"]), 1080, 1920)[0]
    assert one[1] < 0.25 < two[1]  # one short line leaves the 0.25 caption slot free; a long title with a kicker does not


def test_captions_never_join_words_across_a_cut_or_start_before_the_clip():
    """2026-12-12 GTA Short: a lone "A" and "LIKE THIS. WE?" were stitched from two clips, and a cue started at -0.35 s
    (a word half before the clip's in-point)."""
    ing = _stream_ingest()
    # beat 1 cuts sentence 7 mid-way ("me" starts 0.1 s before the in-point); beat 2 jumps to sentence 12
    text = HEAD + "shots[2]{at,vis,cam,cut,mg,sfx}:\n  @vod@70.5~1.0,line,punch_face,hard,_,_\n  @vod@120.0~1.0,line,push_face,hard,_,_\n"
    edit, tl, issues = lint_text(text, ing)
    assert tl is not None, [i.render() for i in issues]
    cues = captions.cues(edit, tl, ing, max_chars=34, max_dur=2.0)
    assert cues and all(a >= 0 for a, _, _ in cues)
    assert not any("number" in t and "let" in t for _, _, t in cues)  # the two clips' words stay in their own cues
    assert all(b <= nxt + 1e-6 for (_, b, _), (nxt, _, _) in zip(cues, cues[1:]))  # no overlap


def test_a_row_split_inside_one_take_keeps_its_sentence_whole():
    ing = _stream_ingest()  # 70.0-71.0 then 71.0-72.0: the same take cut in two (a punch-in), one sentence
    text = HEAD + "shots[2]{at,vis,cam,cut,mg,sfx}:\n  @vod@70.0~1.0,line,static,hard,_,_\n  @vod@71.0~1.0,line,punch_115,hard,_,_\n"
    edit, tl, issues = lint_text(text, ing)
    assert tl is not None, [i.render() for i in issues]
    cues = captions.cues(edit, tl, ing, max_chars=34, max_dur=2.0)
    assert [t for _, _, t in cues] == ["let me snitch number 7"]


def test_pop_groups_are_even_and_never_strand_a_word():
    g = captions._word_groups
    assert g("STILL HAS A RED".split(), 16) == [["STILL", "HAS"], ["A", "RED"]]  # not "STILL HAS A | RED"
    assert g("CUZ YOU KNOW WHAT".split(), 16) == [["CUZ", "YOU"], ["KNOW", "WHAT"]]
    assert [len(x) for x in g("ONE TWO THREE FOUR FIVE".split(), 16)] in ([3, 2], [2, 3])
    assert g("WAIT, I CAN'T LIE".split(), 16)[0][-1] != "A"
    assert all(len(" ".join(x)) <= 16 or len(x) == 1 for x in g("EXTRAORDINARILY UNBELIEVABLE THINGS".split(), 16))


def test_quick_pop_groups_merge_instead_of_flashing():
    out = captions._pop_chunks([(2.23, 2.33, "YEAH,"), (2.37, 2.79, "CUZ YOU KNOW WHAT")], 16)
    assert all(b - a >= captions.POP_MIN - 1e-6 for a, b, _ in out)  # no 0.1-0.2 s flashes
    assert " ".join(t for _, _, t in out) == "YEAH, CUZ YOU KNOW WHAT"  # every word still shown, in order
    slow = captions._pop_chunks([(0.0, 2.0, "STILL HAS A RED")], 16)
    assert [t for _, _, t in slow] == ["STILL HAS", "A RED"]  # enough time: normal groups


def test_when_every_slot_touches_a_face_the_caption_covers_the_least_of_it():
    L = {"band_h": 200, "ml": 70, "mr": 190, "fs": 92}
    face = [[0.25, 0.40, 0.5, 0.42, 0.99]]  # a big face from 0.40 to 0.82 of the height: every 9:16 slot touches it
    pick = captions.choose_slots([(0.0, 1.0, "LOUIS STICKER")], L, 1080, 1920, [face], [((0.0, 0.36),)])[0]
    assert pick not in (0.62, 0.68)  # not across the eyes and mouth
