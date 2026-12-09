# Mode 03: variety-streamer (stream VODs, VTubers, variety-show highlights)

Status: **ready (v1.5)** for the edit layer below; the "Planned vocabulary" further down is still planned (lint E001).
Cut stream VODs as footage (`ingest` transcribes them; `ct find` finds lines), `aspect: 9:16`.

## v1.5 workflow (fast, few tokens)
1. `ct hype <vod id>` (MCP `ct_hype`): the 12 loudest / most reactive windows with their transcript. Pick from that
   list instead of reading the whole transcript.
2. Line beats on those moments (`@vod@3:23.2~2.5,line`), narration between them, `burn_subs: pop` (the streamer's own
   lines get word captions too). `+facecam` stacks the face on top of the gameplay; `punch_face` / `push_face` frame
   the reaction with headroom.
3. `bench: mrbeast_shorts` (or `ref_streamer`, Kai Cenat compilation measured 2026-12-09) in the header: QA B1 shows
   which edit numbers are off. Measured 2026-12-09: the sample Ray Short made with v1.5 was on par for 16/17
   metrics against the MrBeast Shorts average, with verdict PASS.

## Edit layer that works today (v1.4): a menu, not a recipe

Pick per beat; never cycle a fixed set (D1 fails rotation; N1 advises when you reuse the last 3 videos' set).
`ct catalog cam|cut|mg|sfx` prints every option with what it is for.

| beat | picture (cam) | transition (cut) | graphic (mg) | sound (sfx) |
|---|---|---|---|---|
| setup / "watch this" | `push_slow`, `ramp_slowmo` | `slide_up` (+`swish_up`), `hard` | `progress_bar`, `arrow_point` | `notif_ping`, `typing` |
| the moment hits | `punch_130+shake_hit`, `ramp_spike` | `shake_flash`, `smash`, `zoom_spin` | `word_pop`, `emoji_pop` | `vine_boom`, `airhorn`, `dun_dun` |
| freeze joke | `freeze_end`, `freeze_2s+bw` | `blink_white` | `meme_caption`, `comedy_pop` | `record_scratch`, `bruh_drop` |
| fail / L | `bw`, `ramp_rush` | `pixelize`, `glitch_rgb` | `word_pop:"L|x"` | `error_buzz`, `slide_whistle_down` |
| win / W | `pop_color`, `rgb_split` | `zoom_spin`, `flash_cut` | `emoji_pop`, `chat_toast` | `level_up`, `coin`, `ding_bell` |
| swear / private info | any | any | `censor_bar` | `bleep` |
| flashback / earlier stream | `vhs`, `bw` | `film_roll`, `ripple` | `stamp` | `glitch_zap` |
| meanwhile / scene change | `pan_l`, `drift` | `circle_open`, `whip_l` | `chapter_card` | `whoosh_fast` |
| end | `push_slow` | `dip_black` | `sub_button`, `cta_minimal` | `ding_bell` |

Time effects (`ramp_*`, `freeze_*`) retime video shots only and keep the shot's source length; source audio under
a ramped shot is not retimed, so keep game/voice audio on an unramped neighbour or cover the ramp with sfx/music.

Rights first: only the user's own streams, or streams whose owner allows clipping. `guard: rights` with a sidecar.

## Planned vocabulary
- `ct ingest --mode stream`: hype markers in `manifest.toon` from RMS spikes, laughter and chat density:
  `[HYPE:9.5|laugh_burst]` per scene, so you never read hours of transcript.
- meta `layout: smart_split_facecam`: facecam located once (face detector), top 35% facecam, bottom 65% gameplay.
- cams `split_track`, `rage_cam_full` (facecam full screen, shake, red grade).
- mg `replay_3x` (0.8 s played 1.0x -> 1.22x mono -> 1.45x shake), `fz_comic:"label"` (freeze, cut-out outline,
  comic speed lines), `vz_sub:"text|style:shock|laugh|question|cocky"` (3-stroke bouncy variety captions).
- sfx pack `--omni`: boing, crow_caw, record_scratch, glass_break, drum_roll, ding (CC0 only).
