import numpy as np

from cinetoken import catalog, synth
from cinetoken.assets import normalize_and_anchor

KIT = ["rizz_shimmer", "deep_bong", "sad_trombone", "rimshot", "crickets", "clown_honk", "bonk", "slap",
       "punch_cartoon", "whip_crack", "fart", "squeak", "tada", "game_over", "victory_jingle", "alert_bang",
       "wrong_chord", "drumroll", "gong", "fanfare", "harp_heaven", "sparkle", "siren", "alarm_nuke",
       "bass_boost", "explosion", "glass_break", "applause", "crowd_ooh", "crowd_laugh"]


def test_every_kit_sound_is_audible_stereo_and_catalogued():
    for code in KIT:
        x, _ = normalize_and_anchor(np.asarray(synth.SFX_GEN[code](np.random.default_rng(1))), code, False)
        assert x.ndim == 2 and x.shape[1] == 2, code
        assert np.isfinite(x).all(), code
        assert 0.05 < np.abs(x).max() <= 1.0, code  # level as saved
        assert 0.1 < len(x) / synth.SR < 6, code
        assert catalog.SFX[code][0] == "ok", code


def test_every_generator_has_a_catalog_entry():
    assert set(synth.SFX_GEN) <= set(catalog.SFX)
