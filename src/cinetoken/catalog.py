"""The code dictionary of CineDSL v1 (brief-style names).

Single source of truth for: which codes exist (lint E001), what each does, which are
only *planned* (lint W199 names the substitute actually rendered), and the aliases
that keep older / shorthand spellings working. `ct catalog <cat>` prints one slice so
an agent never needs the whole table in context.
"""

from __future__ import annotations

import difflib
import re

# code -> (status, what). status "ok" renders today; "plan" is accepted with W199.
CAM: dict[str, tuple[str, str]] = {
    "static": ("ok", "locked frame"),
    "push_slow": ("ok", "creep in 1.00->1.07 over the shot, ease-in-out"),
    "push_fast": ("ok", "punch-in zoom 1.00->1.15 in 0.9s, expo ease-out"),
    "pull_slow": ("ok", "pull back 1.08->1.00, ease-in-out"),
    "pull_fast": ("ok", "reveal pull-back 1.18->1.00 in 1.1s, ease-out"),
    "pan_l": ("ok", "eased pan left across a 1.12 crop"),
    "pan_r": ("ok", "eased pan right across a 1.12 crop"),
    "tilt_u": ("ok", "eased tilt up across a 1.12 crop"),
    "tilt_d": ("ok", "eased tilt down across a 1.12 crop"),
    "punch_115": ("ok", "static 115% axial cut-in, upper-third bias"),
    "punch_130": ("ok", "static 130% cut-in"),
    "drift": ("ok", "handheld breathing drift (summed sines)"),
    "parallax_3d": ("ok", "2.5D depth parallax on a still (needs |still or an image)"),
    "auto": ("ok", "compiler picks a move different from the previous shot"),
    # true-Z 3D camera (WebGL Stage3D: perspective lens, depth of field, motion blur, fog, dust)
    "dolly_3d_in": ("ok", "3D dolly through out-of-focus film strips to a floating screen, ends full frame"),
    "dolly_3d_full": ("ok", "3D push into the floating screen, full frame by 1.5s (movie-line beats)"),
    "pull_to_board": ("ok", "freeze -> print; fast Z pull-back to a lit evidence board, red thread to the next still"),
    "orbit_parallax": ("ok", "12-degree orbit around a depth-displaced mesh of the still (Depth-Anything)"),
    "rack_3d_layers": ("ok", "script page in the foreground, film behind; 0.6s focus pull mid-shot"),
    "dutch_creep_3d": ("ok", "slow Z push, roll creeps to 2.5 deg, vignette closes in"),
    # modifiers: chain with +, e.g. matte+push_slow, punch_115+shake_hit
    "matte": ("ok", "MOD 82% rounded frame over a blurred, darkened copy"),
    "cinema_box": ("ok", "MOD full-width 16:9 widescreen cinema frame inside 9:16 Shorts canvas"),
    "shake_hit": ("ok", "MOD 0.4s damped impact shake at shot start"),
    "dutch_3deg": ("ok", "MOD 3-degree roll"),
    "rack_focus": ("plan", "depth-masked focus pull"),
    "freeze_2s": ("plan", "freeze frame with dimmed background"),
    "ramp_spike": ("plan", "speed ramp 100->320->45%"),
}
CAM_MODS = {"matte", "cinema_box", "shake_hit", "dutch_3deg"}
CAM_SUBST = {"rack_focus": "push_slow", "freeze_2s": "static", "ramp_spike": "push_fast"}

CUT: dict[str, tuple[str, str]] = {
    "hard": ("ok", "straight cut"),
    "jN": ("ok", "J-cut: sound leads picture by N seconds, e.g. j0.4"),
    "lN": ("ok", "L-cut: picture leads, previous sound trails by N s, e.g. l0.3"),
    "smash": ("ok", "hard cut + 120 ms bed blackout before it"),
    "dissolve": ("ok", "eased cross-dissolve 0.5s"),
    "dip_black": ("ok", "dip to black 0.6s (chapter ends)"),
    "dip_white": ("ok", "dip to white 0.5s"),
    "whip_l": ("ok", "whip pan left with motion blur 0.3s (topic shift)"),
    "whip_r": ("ok", "whip pan right with motion blur 0.3s"),
    "zoom_in": ("ok", "cross zoom with radial blur 0.4s (momentum match)"),
    "luma_fade": ("ok", "luminance-threshold melt 0.6s (dreams, eerie shifts)"),
    "burn_fade": ("ok", "35mm film-burn light leak 0.7s (act breaks only)"),
    "glitch_rgb": ("ok", "RGB split + slice tear 0.25s (twists)"),
    "flash_cut": ("ok", "brief warm optical halation flash 0.22s (trailer hits & reveals)"),
    "speed_whip": ("ok", "Marvel kinetic speed-ramp whip 0.26s (escalation & comedy punch)"),
    "comic_wipe": ("ok", "Spider-Verse angled comic-gutter slash wipe 0.32s (contrast shift)"),
    "luma_wipe": ("ok", "directional light-sweep wipe 0.38s (psychological shift)"),
    "match_cut": ("ok", "geometric punch match-cut bridge 0.22s (clue -> payoff)"),
    "trailer_slam": ("ok", "IMAX trailer impact slam: zoom blur -> blackout dip -> snap settle 0.34s"),
    "trailer_zoom": ("ok", "14-tap optical zoom-blur punch through the cut with RGB dispersion 0.34s"),
    "anamorphic_flash": ("ok", "35mm anamorphic lens flare streak + shutter swell + gate jolt 0.26s"),
    "whip_streak": ("ok", "physical whip-pan streak blur + 1.14x optical squeeze 0.26s"),
    "shadow_dissolve": ("ok", "optical shadow-first luminance dissolve with highlight linger 0.50s"),
    "whip_fly_3d": ("ok", "3D fly from screen to screen through the fog, real motion blur 0.6s"),
}
TRANSITIONS = {k for k in CUT if k not in ("hard", "jN", "lN", "smash")}
TRANS_DUR = {"dissolve": 0.5, "dip_black": 0.6, "dip_white": 0.5, "whip_l": 0.20, "whip_r": 0.20,
             "zoom_in": 0.35, "luma_fade": 0.6, "burn_fade": 0.7, "glitch_rgb": 0.25, "flash_cut": 0.22,
             "speed_whip": 0.26, "comic_wipe": 0.32, "luma_wipe": 0.38, "match_cut": 0.22,
             "trailer_slam": 0.34, "trailer_zoom": 0.34, "anamorphic_flash": 0.26,
             "whip_streak": 0.26, "shadow_dissolve": 0.50, "whip_fly_3d": 0.6}
CAM_3D = {"dolly_3d_in", "dolly_3d_full", "pull_to_board", "orbit_parallax", "rack_3d_layers", "dutch_creep_3d"}
TRANS_3D = {"whip_fly_3d"}
STAGES_3D = {"darkroom_fog_v1": "near-black room, light haze, film strips, floating screens",
             "noir_board_v1": "warm-key evidence board (used by pull_to_board)"}

MG: dict[str, tuple[str, str]] = {
    "hook_title": ("ok", 'bold kinetic title  hook_title:"THE HIDDEN FRAME"'),
    "chapter_card": ("ok", 'full-screen chapter break  chapter_card:"PART II|The Cellar"'),
    "kw_pop": ("ok", 'one keyword pop  kw_pop:"PARADOX"'),
    "spotlight": ("ok", 'dim + circle a detail  spotlight:"x:0.52,y:0.68,r:0.18|His ring"'),
    "quote_card": ("ok", 'clipping with marker sweep  quote_card:"QUOTE|SOURCE"'),
    "split_2x": ("ok", 'labels for a split vis a+b  split_2x:"LEFT|RIGHT"'),
    "palette_bar": ("ok", 'live 5-swatch palette of the frame  palette_bar:"COLD SLATE"'),
    "plot_timeline": ("ok", 'chronology  plot_timeline:"NIGHT->CELLAR->DAWN"'),
    "lower_third": ("ok", 'name/role  lower_third:"George A. Romero|Director"'),
    "stamp": ("ok", 'rubber stamp  stamp:"PUBLIC DOMAIN 1968"'),
    "end_screen": ("ok", 'end-screen hold: calm card, frame left free for YouTube elements  end_screen:"NIGHT OF THE LIVING DEAD|Keep watching"'),
    "cta_minimal": ("ok", 'end-screen handoff  cta_minimal:"Next: the remake"'),
    "sub_clean": ("ok", 'clean burnt-in subtitle for a movie line  sub_clean:"The cellar is a death trap."'),
    "floating_tag": ("ok", 'in-scene timecode/character tag (3D cams)  floating_tag:"01:42:18 BEN"'),
    "motif_compare": ("ok", 'setup-vs-payoff analytical frame  motif_compare:"ACT I KEY|ENDING LOCK|HIDDEN CALLBACK"'),
    "rule_counter": ("ok", 'tactical rule/clue gauge slate  rule_counter:"CLUE 02/04|LOCKED DOOR RULE"'),
    "comedy_pop": ("ok", 'bold tilted meme punchline pop-up  comedy_pop:"BRO REALLY SAID THAT"'),
    "chat_toast": ("ok", 'Twitch-style live chat barrage  chat_toast:"W RAY|L KAI|CHAT IS COOKED"'),
    "red_thread": ("ok", 'label card on the evidence-board thread (pull_to_board)  red_thread:"one exit = no exit"'),
    "doc_3d_hl": ("ok", 'foreground script page, first line highlighted (rack_3d_layers)  doc_3d_hl:"LINE|other|other"'),
    "location_slam": ("ok", 'Marvel location & physical-rule slam card  location_slam:"MILLER\'S PLANET|7 YEARS PER HOUR"'),
    "freeze_callout": ("ok", 'graphic-novel freeze callout arrow  freeze_callout:"x:0.55,y:0.42|1 HOUR = 7 YEARS"'),
    "depth_title": ("plan", "title behind the foreground subject"),
    "char_web": ("plan", "character relationship web"),
}
MG_SUBST = {"depth_title": "hook_title", "char_web": None}
MG_3D = {"floating_tag", "red_thread", "doc_3d_hl"}  # drawn inside the 3D scene, combine with one 2D mg via +

SFX: dict[str, tuple[str, str]] = {
    "whoosh_fast": ("ok", "air whoosh, RMS peak lands on the cut"),
    "whoosh_heavy": ("ok", "slow heavy whoosh, peak on the cut"),
    "hit_sub": ("ok", "sub impact on frame 0 of the shot"),
    "braam": ("ok", "low brass-like braam"),
    "riser_short": ("ok", "1.8s riser peaking at the shot's end"),
    "riser_vacuum": ("ok", "riser + 350 ms total blackout before the next cut"),
    "sub_drop": ("ok", "pitch-falling sub drop"),
    "pop_soft": ("ok", "soft UI pop (for kw_pop)"),
    "ui_click": ("ok", "dry click"),
    "shutter": ("ok", "camera shutter (stills, stamps)"),
    "tick_clock": ("ok", "clock ticks across the shot"),
    "foley_paper": ("ok", "paper handling (quote cards)"),
    "glitch_zap": ("ok", "digital zap (glitch cuts)"),
    "vine_boom": ("ok", "comedic punchline sub impact thump"),
    "record_scratch": ("ok", "vinyl record scratch needle stop"),
    "boing_pop": ("ok", "playful cartoon spring boing"),
    "ding_bell": ("ok", "game-show victory bell ding"),
    "bruh_drop": ("ok", "comedic descending tuba/brass drop"),
    "amb_drone": ("ok", "dark drone under this shot only"),
    "amb_rain": ("ok", "rain bed under this shot only"),
}
SFX_DEFAULT_AT = {"riser_short": "end", "riser_vacuum": "end", "tick_clock": "cut", "amb_drone": "cut", "amb_rain": "cut"}

RIG: dict[str, tuple[str, str]] = {
    "essay_noir": ("ok", "analytical essay, neutral-cool, deep blacks, 35mm grain; ASL ~3.6s"),
    "essay_warm": ("ok", "warm print-film essay (2383-like), soft shoulder; ASL ~4.0s"),
    "thriller_dark": ("ok", "high-contrast teal/amber thriller, heavy grain; ASL ~3.1s"),
    "studio_clean": ("ok", "crisp studio contrast, no grain; ASL ~4.2s"),
    "docu_cold": ("ok", "cool documentary (talking head)"),
    "clean_bright": ("ok", "clean commercial"),
    "print_warm": ("ok", "warm print film (talking head)"),
    "fin_contrast": ("ok", "finance high-contrast"),
    "cinemastix_3a_noir": ("ok", "3D essay noir: deep blacks, gentle halation, fine grain; ASL ~3.4s, line beats every 3-5 shots"),
    "streamer_comedy": ("ok", "high-saturation punchy comedic streamer rig; fast ASL ~2.6s, yellow/indigo meme chrome"),
    "identity": ("ok", "no grade, no grain (tests)"),
}

# aliases: older M1 codes and the brief's spellings -> canonical
ALIASES: dict[str, dict[str, str]] = {
    "cam": {"push.s": "push_slow", "push.f": "push_fast", "pull.s": "pull_slow", "pull.f": "pull_fast",
            "pull_reveal": "pull_fast", "pan.l": "pan_l", "pan.r": "pan_r", "tilt.u": "tilt_u", "tilt.d": "tilt_d",
            "punch": "punch_115", "punch2": "punch_130", "punch_112": "punch_115", "hand": "drift",
            "drift_handheld": "drift", "shake": "shake_hit", "para": "parallax_3d", "matte_frame": "matte",
            "dutch": "dutch_3deg", "pan_r_ease": "pan_r", "pan_l_ease": "pan_l", "push_in": "push_slow",
            "zoom_in": "push_fast", "dolly_in_3d": "dolly_3d_in", "dolly_full": "dolly_3d_full", "board_pull": "pull_to_board",
            "orbit_3d": "orbit_parallax", "rack_3d": "rack_3d_layers", "dutch_3d": "dutch_creep_3d"},
    "cut": {"whip.l": "whip_l", "whip.r": "whip_r", "zoom": "zoom_in", "match_zoom": "zoom_in", "luma": "luma_fade",
            "burn": "burn_fade", "glitch": "glitch_rgb", "dip": "dip_black", "fade": "dissolve", "xfade": "dissolve",
            "fade_film_burn": "burn_fade", "film_burn": "burn_fade", "crossfade": "dissolve", "fade_black": "dip_black",
            "whip_3d": "whip_fly_3d", "fly_3d": "whip_fly_3d"},
    "mg": {"title": "hook_title", "chapter": "chapter_card", "quote": "quote_card", "hl": "quote_card",
           "doc_highlight": "quote_card", "split": "split_2x", "cta": "cta_minimal", "lt": "lower_third",
           "caption_focus": "kw_pop", "palette": "palette_bar", "timeline": "plot_timeline",
           "title_impact": "hook_title", "hl_paper": "quote_card", "keyword": "kw_pop",
           "sub": "sub_clean", "subtitle": "sub_clean", "tag": "floating_tag", "thread": "red_thread", "doc_hl": "doc_3d_hl"},
    "sfx": {"whoosh": "whoosh_fast", "whoosh.h": "whoosh_heavy", "hit": "hit_sub", "riser": "riser_short",
            "pop": "pop_soft", "paper": "foley_paper", "tick": "tick_clock", "amb": "amb_drone",
            "braam_end": "braam", "click": "ui_click", "zap": "glitch_zap",
            "paper_flip": "foley_paper", "camera_shutter": "shutter", "impact": "hit_sub"},
}

MODES = {"cinema-essay": "ready", "shortform-viral": "partial", "variety-streamer": "ready", "highlight-edit": "planned",
         "ai-gen-studio": "planned", "explainer-vlog": "planned"}
MODE_ALIASES = {"cinema": "cinema-essay", "essay": "cinema-essay", "shorts": "shortform-viral", "shortform": "shortform-viral", "tiktok": "shortform-viral",
                "variety": "variety-streamer", "streamer": "variety-streamer", "highlight": "highlight-edit", "ai-gen": "ai-gen-studio", "explainer": "explainer-vlog", "vlog": "explainer-vlog"}
ASPECTS = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080), "4:5": (1080, 1350)}
_MODE_WHAT = {"cinema-essay": "film analysis: Stage3D, line beats, fair-use guard", "shortform-viral": "9:16 cutdowns (center reframe; safe-zone guard and word subs planned)",
              "variety-streamer": "stream highlights, facecam split, replay_3x, variety subs", "highlight-edit": "speed ramps, beat-synced impact fx",
              "ai-gen-studio": "generate -> proxy cut -> glitch trim -> upscale", "explainer-vlog": "animated charts, film looks, mascot stage"}
MODE = {k: ({"ready": "ok", "partial": "part"}.get(v, "plan"), _MODE_WHAT[k]) for k, v in MODES.items()}
CATEGORIES = {"cam": CAM, "cut": CUT, "mg": MG, "sfx": SFX, "rig": RIG, "mode": MODE}

_JL = re.compile(r"^([jl])\.?(\d+(?:\.\d+)?)$")


def canon(category: str, code: str) -> str:
    return ALIASES.get(category, {}).get(code, code)


def parse_jl(code: str) -> tuple[str, float] | None:
    """j0.4 / l0.3 (and M1 spellings j.4 / l.3) -> (kind, seconds)."""
    m = _JL.match(code)
    if not m:
        return None
    raw = m[2]
    # M1 wrote tenths without a point (j.4, j4); the brief writes seconds (j0.4)
    sec = float(raw) if ("." in raw and not code[1:].startswith(".")) or raw.startswith("0") else int(raw) / 10.0
    return m[1], sec


def suggest(value: str, pool: list[str], n: int = 3) -> list[str]:
    """Closest known codes, for one-line lint fixes."""
    hits = difflib.get_close_matches(value, pool, n=n, cutoff=0.45)
    if not hits:  # prefix fallback: "whip" -> whip_l, whip_r
        stem = re.split(r"[._]", value)[0]
        hits = [p for p in pool if re.split(r"[._]", p)[0] == stem][:n]
    return hits


def cut_pool() -> list[str]:
    return [k for k in CUT if k not in ("jN", "lN")] + ["j0.4", "l0.3"]


def render_catalog(category: str | None, extra: dict[str, list[dict[str, str]]] | None = None) -> str:
    """TOON tables of the catalog; one category keeps the agent's context small."""
    import toon_format

    cats = [category] if category else list(CATEGORIES)
    out: dict[str, list[dict[str, str]]] = {}
    for c in cats:
        if extra and c in extra:
            out[c] = extra[c]
            continue
        if c not in CATEGORIES:
            raise KeyError(c)
        out[c] = [{"code": k, "st": v[0], "what": v[1]} for k, v in CATEGORIES[c].items()]
    return toon_format.encode(out)
