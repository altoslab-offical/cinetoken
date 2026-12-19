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
    "zoom_to": ("ok", "eased push into a point  zoom_to:0.62:0.30:2.0 (x, y 0-1, zoom; speech bubble, product detail, map)"),
    "scroll_down": ("ok", "webtoon scroll: the whole tall image glides top -> bottom in a centre column over a blurred copy"),
    "scroll_up": ("ok", "webtoon scroll bottom -> top"),
    "punch_face": ("ok", "static 135% cut-in aimed at the main face (reaction beat; face found per shot)"),
    "push_face": ("ok", "eased push 100% -> 128% into the main face over the shot"),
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
    "gamebox": ("ok", "MOD 9:16 game-only: the stream's game area (no webcam, no chat) fit to width over a blurred copy"),
    "facecam": ("ok", "MOD 9:16 streamer stack: the streamer's face (found per shot) on top 38%, gameplay below"),
    "face_move": ("ok", "MOD with facecam: the camera move runs on the face window, not the game (story Shorts follow the streamer)"),
    "teal_orange": ("ok", "MOD blockbuster teal shadows / warm skin"),
    "bleach": ("ok", "MOD bleach bypass: desaturated, hard contrast (war, gritty)"),
    "sepia": ("ok", "MOD old-photo sepia (period flashback)"),
    "night_vision": ("ok", "MOD green night vision + noise (spy, found footage)"),
    "neon": ("ok", "MOD cyberpunk magenta/cyan push"),
    "light_leak": ("ok", "MOD warm film light leak drifting across the frame"),
    "grain": ("ok", "MOD 35 mm grain + gentle vignette (film look on clean digital)"),
    "shake_hit": ("ok", "MOD 0.4s damped impact shake at shot start"),
    "dutch_3deg": ("ok", "MOD 3-degree roll"),
    "rgb_split": ("ok", "MOD chromatic RGB split (hype, glitchy beats)"),
    "vhs": ("ok", "MOD tape look: soft, chroma bleed, scanlines, noise (flashback, retro clip)"),
    "bw": ("ok", "MOD punchy black & white (meme beat, flashback)"),
    "bright": ("ok", "MOD lift dark footage (night car, dim room) to a bright Shorts picture"),
    "vivid": ("ok", "MOD clip-channel grade: bright, saturated, crisp (matches ref_hits; stronger than bright+pop_color)"),
    "pop_color": ("ok", "MOD short-form saturation + sharpness pop"),
    "rack_focus": ("plan", "depth-masked focus pull"),
    # time effects (video shots only; mean speed 1, so the shot uses the same source time as a plain cut)
    "freeze_2s": ("ok", "whole shot frozen on its first frame, slow push (pair with record_scratch / comedy_pop)"),
    "freeze_end": ("ok", "plays 45% of the shot, then freezes with a punch-in (meme freeze before the joke)"),
    "ramp_spike": ("ok", "speed ramp 100% -> 320% -> 27% slow-mo tail, zoom spike (action hit, reveal)"),
    "ramp_slowmo": ("ok", "165% rush into a 35% slow-mo reaction with a slow push (the 'wait for it' beat)"),
    "ramp_rush": ("ok", "60% -> 160% burst -> 60% (comic speed-up, travel, montage)"),
}
CAM_MODS = {"bright", "vivid", "matte", "cinema_box", "gamebox", "shake_hit", "dutch_3deg", "rgb_split", "vhs", "bw", "pop_color", "grain", "light_leak",
            "teal_orange", "bleach", "night_vision", "sepia", "neon", "facecam", "face_move"}
CAM_SUBST = {"rack_focus": "push_slow"}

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
    "slide_up": ("ok", "feed-style vertical swipe with motion blur 0.28s (next clip, next topic)"),
    "zoom_spin": ("ok", "spin + zoom through the cut, rotational blur 0.4s (hype, transformation)"),
    "pixelize": ("ok", "mosaic out -> in 0.4s (game moments, glitches, reveals)"),
    "ripple": ("ok", "radial water ripple dissolve 0.6s (dream, memory, 'wait what')"),
    "circle_open": ("ok", "iris opens onto the next shot 0.45s (cartoon reveal, 'meanwhile')"),
    "shake_flash": ("ok", "impact shake around a white pop 0.24s (reaction hits)"),
    "blink_white": ("ok", "camera-flash blink 0.12s (photo moment, beat drop)"),
    "film_roll": ("ok", "projector frame slip 0.4s (retro, time jump)"),
}
TRANSITIONS = {k for k in CUT if k not in ("hard", "jN", "lN", "smash")}
TRANS_DUR = {"dissolve": 0.5, "dip_black": 0.6, "dip_white": 0.5, "whip_l": 0.20, "whip_r": 0.20,
             "zoom_in": 0.35, "luma_fade": 0.6, "burn_fade": 0.7, "glitch_rgb": 0.25, "flash_cut": 0.22,
             "speed_whip": 0.26, "comic_wipe": 0.32, "luma_wipe": 0.38, "match_cut": 0.22,
             "trailer_slam": 0.34, "trailer_zoom": 0.34, "anamorphic_flash": 0.26,
             "whip_streak": 0.26, "shadow_dissolve": 0.50, "whip_fly_3d": 0.6,
             "slide_up": 0.28, "zoom_spin": 0.40, "pixelize": 0.40, "ripple": 0.60, "circle_open": 0.45,
             "shake_flash": 0.24, "blink_white": 0.12, "film_roll": 0.40}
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
    "comedy_pop": ("ok", 'boxless kinetic punchline: stroked 3D words spring in, *word* = accent  comedy_pop:"BRO REALLY *SAID* THAT"'),
    "meme_hook": ("ok", 'stream/TikTok opener: tag + huge extruded title slammed word by word  meme_hook:"HE GOT *DENIED*|STREAMER U"'),
    "chapter_pill": ("ok", 'chapter marker over live footage (counts for R2 and chapters; no cut to a card)  chapter_pill:"PART 2|THE DENIAL"'),
    "chat_toast": ("ok", 'Twitch-style live chat barrage  chat_toast:"W RAY|L KAI|CHAT IS COOKED"'),
    "red_thread": ("ok", 'label card on the evidence-board thread (pull_to_board)  red_thread:"one exit = no exit"'),
    "doc_3d_hl": ("ok", 'foreground script page, first line highlighted (rack_3d_layers)  doc_3d_hl:"LINE|other|other"'),
    "location_slam": ("ok", 'Marvel location & physical-rule slam card  location_slam:"MILLER\'S PLANET|7 YEARS PER HOUR"'),
    "freeze_callout": ("ok", 'graphic-novel freeze callout arrow  freeze_callout:"x:0.55,y:0.42|1 HOUR = 7 YEARS"'),
    "emoji_pop": ("ok", 'bouncing emoji sticker  emoji_pop:"💀|x:.72,y:.30"'),
    "word_pop": ("ok", 'one huge stroked word slams in (reaction beat)  word_pop:"BRO"  (2nd arg any text = warn color)'),
    "hook_pop": ("ok", 'streamer Short hook: huge white/yellow outlined words pop in, top third (no box)  hook_pop:"THEO VON|VS RAY"  (|hold on the next row: no re-entry)'),
    "story_card": ("ok", 'clip-channel storyline/commentary card: gold kicker pill + white stroked caps, [gold] words  story_card:"DAY 1|THE HOUSE HAS [NO LIGHTS]"'),
    "action_tag": ("ok", 'clip-channel action label: white caps on a black box, mid-frame, for what words cannot say  action_tag:"*LAUGHING*"'),
    "react_stamp": ("ok", 'punchline slam: big yellow outlined word, tilted, upper third (no box)  react_stamp:"AQUARIUM?!"'),
    "meme_caption": ("ok", 'classic Impact top/bottom meme text  meme_caption:"WHEN CHAT SAYS|HE\'S 15"'),
    "censor_bar": ("ok", 'black censor bar over a region  censor_bar:"x:.5,y:.62,w:.5,h:.07|BLEEP"  (pair with sfx bleep)'),
    "arrow_point": ("ok", 'ring + arrow on a detail  arrow_point:"x:.4,y:.55|LOOK AT HIS FACE"'),
    "progress_bar": ("ok", 'retention bar filling over the shot  progress_bar:"PART 2/3"'),
    "sub_button": ("ok", 'subscribe button with a cursor click  sub_button:"Chat Is Cooked"'),
    "price_tag": ("ok", "price slap with struck-out old price  price_tag:\"$29.99|$49.99\""),
    "star_rating": ("ok", "5-star rating card  star_rating:\"4.7|38,000 reviews\""),
    "pros_cons": ("ok", "checklist rows, - for a con  pros_cons:\"+ Charges in 20 min|+ Fits any car|- No case\""),
    "buy_cta": ("ok", "pulsing buy button  buy_cta:\"LINK IN BIO|Amazon finds #12\""),
    "compare_vs": ("ok", "A vs B face-off  compare_vs:\"Dyson/$599|Shark/$199\""),
    "speed_lines": ("ok", "anime speed lines over the shot, optional shout  speed_lines:\"white|NO WAY\"  (black = dark lines)"),
    "impact_burst": ("ok", "comic impact star with a word  impact_burst:\"BAM\""),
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
    "fahhh": ("ok", "despairing falling 'faaah' groan (fails, regret)"),
    "metal_pipe": ("ok", "dropped steel pipe clang, rings and bounces (absurd hit, anticlimax)"),
    "boowomp": ("ok", "sad two-note 'boo-womp' (letdown)"),
    "bruh_real": ("ok", "deadpan voiced 'bruh' (disbelief)"),
    "cartoon_slip": ("ok", "banana-peel slip: rising zip + thud (pratfall, fumble)"),
    "sad_trombone": ("ok", "'wah wah wah waaah' fail (L, letdown)"),
    "rimshot": ("ok", "ba-dum-tss after a bad joke"),
    "crickets": ("ok", "awkward silence (nobody laughs)"),
    "clown_honk": ("ok", "clown horn honk-honk (goofy moment)"),
    "bonk": ("ok", "cartoon head bonk (dumb take, go to jail)"),
    "slap": ("ok", "face slap (roast, reality check)"),
    "punch_cartoon": ("ok", "cartoon punch (verbal KO)"),
    "whip_crack": ("ok", "whip crack (sudden turn, 'whipped')"),
    "fart": ("ok", "cartoon fart (gross-out, cringe)"),
    "squeak": ("ok", "rubber-toy squeak (tiny voice, small W)"),
    "tada": ("ok", "ta-da! (reveal, 'and that's how')"),
    "game_over": ("ok", "8-bit game over (he lost it)"),
    "victory_jingle": ("ok", "8-bit victory (clutch W)"),
    "alert_bang": ("ok", "stealth '!' alert stab (caught, busted)"),
    "wrong_chord": ("ok", "computer error beeps (brain.exe stopped)"),
    "drumroll": ("ok", "snare roll to crash (build-up, results)"),
    "gong": ("ok", "big gong (verdict, dramatic stop)"),
    "fanfare": ("ok", "royal brass fanfare (winner, crowned)"),
    "harp_heaven": ("ok", "heaven's-gate harp (angelic, wholesome)"),
    "sparkle": ("ok", "magic twinkle (glow-up, clean)"),
    "siren": ("ok", "police wail (crime, 'call the cops')"),
    "alarm_nuke": ("ok", "klaxon alarm (danger, chaos incoming)"),
    "bass_boost": ("ok", "distorted 808 boom (bass-boosted hit)"),
    "explosion": ("ok", "explosion boom (mind blown, chaos)"),
    "glass_break": ("ok", "glass shatter (heart broken, rules broken)"),
    "applause": ("ok", "crowd applause (respect, standing ovation)"),
    "crowd_laugh": ("ok", "audience laughing (the joke landed)"),
    "crowd_ooh": ("ok", "crowd 'ooooh' (burn, violation)"),
    "rizz_shimmer": ("ok", "rizz hit: bass bwamp + shimmer (smooth line, aura)"),
    "deep_bong": ("ok", "deep bell bong (dramatic beat, punchline stop)"),
    "amb_drone": ("ok", "dark drone under this shot only"),
    "amb_rain": ("ok", "rain bed under this shot only"),
    "bleep": ("ok", "1 kHz broadcast censor bleep (pair with censor_bar)"),
    "airhorn": ("ok", "stadium air horn x3 (hype, W moments)"),
    "cash_register": ("ok", "ka-ching (prices, deals, money)"),
    "slide_whistle_up": ("ok", "comic rising slide whistle"),
    "slide_whistle_down": ("ok", "comic falling slide whistle (fail, deflate)"),
    "dun_dun": ("ok", "two dramatic low stabs (reveal, 'uh oh')"),
    "error_buzz": ("ok", "wrong-answer buzzer (L moments)"),
    "level_up": ("ok", "8-bit level-up arpeggio (win, unlock, upgrade)"),
    "coin": ("ok", "8-bit coin pickup (small win, point scored)"),
    "notif_ping": ("ok", "phone notification ping (chat, DM)"),
    "heartbeat": ("ok", "two low heartbeat thumps (tension, close call)"),
    "typing": ("ok", "keyboard typing burst (chat, search)"),
    "swish_up": ("ok", "short rising swish (slide_up swipes)"),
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

MODES = {"cinema-essay": "ready", "shortform-viral": "ready", "variety-streamer": "ready", "highlight-edit": "ready",
         "movie-recap": "ready", "manhwa-recap": "ready", "affiliate-product": "ready",
         "ai-gen-studio": "planned", "explainer-vlog": "planned"}
MODE_ALIASES = {"cinema": "cinema-essay", "essay": "cinema-essay", "shorts": "shortform-viral", "shortform": "shortform-viral", "tiktok": "shortform-viral",
                "variety": "variety-streamer", "streamer": "variety-streamer", "highlight": "highlight-edit",
                "recap": "movie-recap", "manhwa": "manhwa-recap", "webtoon": "manhwa-recap", "manga": "manhwa-recap",
                "product": "affiliate-product", "affiliate": "affiliate-product", "amazon": "affiliate-product", "ai-gen": "ai-gen-studio", "explainer": "explainer-vlog", "vlog": "explainer-vlog"}
ASPECTS = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1080, 1080), "4:5": (1080, 1350)}
_MODE_WHAT = {"cinema-essay": "film analysis: Stage3D, line beats, fair-use guard",
              "shortform-viral": "9:16: face reframe, word-pop captions that dodge faces, safe-zone guard, bench mrbeast_shorts",
              "variety-streamer": "stream highlights: ct hype picks moments, facecam stack, face punches, meme graphics, bench ref_streamer",
              "highlight-edit": "speed ramps, freezes, beat snap (bgm snap=beat), impact fx",
              "movie-recap": "fast plot recap over film clips: 1.5-2.5 s cuts, face moves, looks, bench ref_recap",
              "manhwa-recap": "webtoon panels: ct panels, scroll_down, zoom_to bubbles, speed_lines/impact_burst, bench ref_manhwa",
              "affiliate-product": "store images: ct cutout cards, price_tag/star_rating/pros_cons/buy_cta, bench ref_product",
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
