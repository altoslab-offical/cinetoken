"""Streamer Shorts: the voice must sit clearly above the game while someone talks (viewer complaint on a GTA Short,
2026-12-13; market hits: voice a median 16.6 dB over the rest, ours -2 to +9)."""
import numpy as np

from cinetoken import audio

SR = audio.SR


def _tone(db: float, secs: float, hz: float) -> np.ndarray:
    t = np.arange(int(secs * SR)) / SR
    return (10 ** (db / 20) * np.sqrt(2) * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def _db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-9))


def _split(voc, rest):
    """The game part of the result: what is left once the untouched voice is taken out."""
    return audio.voice_forward(voc, rest) - voc


def test_the_game_drops_under_speech_and_comes_back_after_it():
    voc = np.concatenate([_tone(-20, 2, 300), np.zeros(2 * SR, np.float32)])
    rest = _tone(-20, 4, 90)
    game = _split(voc, rest)
    assert -20 - _db(game[SR // 2: int(1.5 * SR)]) >= audio.VOICE_OVER_DB - 1  # under the talking
    assert abs(_db(game[int(3.2 * SR):int(3.8 * SR)]) + 20) < 0.5  # full game sound once he stops


def test_a_voice_already_on_top_and_a_clip_without_speech_stay_as_they_were():
    loud, quiet = _tone(-14, 2, 300), _tone(-40, 2, 90)
    assert np.allclose(audio.voice_forward(loud, quiet), loud + quiet, atol=1e-4)
    bleed, engine = _tone(-48, 2, 300), _tone(-18, 2, 90)  # separation residue, not a voice
    assert np.allclose(audio.voice_forward(bleed, engine), bleed + engine, atol=1e-4)


def test_the_cut_is_capped_so_the_game_never_vanishes():
    voc, rest = _tone(-30, 2, 300), _tone(-16, 2, 90)
    assert _db(_split(voc, rest)[SR // 2: SR]) >= -16 - audio.VOICE_MAX_CUT_DB - 0.5


def test_a_loud_master_is_trimmed_to_the_reference_and_a_quiet_one_is_left_alone():
    assert abs(audio.bed_trim(_tone(-6, 1, 200)) + 8) < 0.2
    assert audio.bed_trim(_tone(-20, 1, 200)) == 0.0


def test_the_trim_moves_the_rig_gain_but_not_a_gain_the_edit_wrote():
    from cinetoken.model import Bgm

    rig = audio.get_rig("streamer_comedy").bgm_gain_db
    assert f"volume={rig - 8:.2f}dB" in audio.mix_graph(10, Bgm(id="x", duck="carve"), "streamer_comedy", True, bed_trim_db=-8)
    assert "volume=-12.00dB" in audio.mix_graph(10, Bgm(id="x", duck="carve", gain_db=-12), "streamer_comedy", True, bed_trim_db=-8)


def test_clarity_is_judged_only_while_a_caption_is_up():
    from cinetoken.clarity import voice_over_rest

    voc = np.concatenate([_tone(-20, 2, 300), _tone(-10, 2, 300)])  # 0-2 s the streamer, 2-4 s lyrics in the music
    rest = _tone(-18, 4, 90)
    assert abs(voice_over_rest(voc, rest, [(0.0, 2.0)], SR) + 2) < 0.2
    assert voice_over_rest(voc, rest, [], SR) is None
