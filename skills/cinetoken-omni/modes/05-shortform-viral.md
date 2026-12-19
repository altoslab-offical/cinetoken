# Mode 05: shortform-viral (YouTube Shorts / TikTok / Reels / Douyin)

Status: **ready (v1.5)**. `aspect: 9:16` (face-aware reframe, or `+matte` / `+cinema_box`), every 2D cam/cut/mg/sfx,
line beats, 9:16 layouts for every graphic, and the Shorts gate: S1 hook frame, S2 cadence, S3 length + loop end,
S4 text inside the safe zone, C5 captions off faces; `ct qa` for done.
v1.7: `burn_subs: pop|pop:bold|pop:clean|pop:neon|pop:cinema` = named word-by-word caption presets (1-3 words, active word highlighted, pop-in; streamer lines and movie lines are captioned too; every line dodges faces and graphics).
9:16 auto-reframe smoothly tracks moving subjects across the shot (velocity-clamped 2x `yuv444p` sub-pixel pan). `C6` blocks overlapping graphics or facecam-top collisions. `ct clean` removes corner banners & floating watermarks before ingest (`ct ingest --clean`).
`punch_face` / `push_face` aim the eyes at 40 % height. `+facecam` stacks a streamer's face over the gameplay.
Benchmark: `bench: mrbeast_shorts` (4 MrBeast Shorts measured 2026-12-09: 31.7 cuts/min, 45 % of seconds with text,
text in the first 3 s, 97 % speech). Craft and the cutdown recipe: `craft/shorts.md`.
Still planned: `loop_bridge`, `smart_split_*`.

## Shorts from a long video (the main use today)
1. Pick 1 thesis + 1 film line from the long edit: the line beat and its payoff are the strongest 20–45 s.
2. New file `short_01.cine` in the same project (same VO and film ingest), `aspect: 9:16`, `pace: tight`.
   It renders to `renders/short_01.final.mp4`; package `renders/yt/short_01.md`; done = `ct qa short_01.cine --render` PASS.
3. Frame 0 is the hook: no `black`, no fade, no chapter card. First row = the most striking moving shot + `hook_title`.
4. Cut every 1.5–2.5 s. One idea. End on the line or the payoff, not on a CTA card.
5. Text stays out of the UI zones (bottom 25%, top 12%, right 18%): the 9:16 layouts do this, S4 checks it.
6. Narration: reuse sentences from the long VO (`s12-s14`) or generate a short script with `ct voice`.
   Every narration file numbers from s01, so the header names the one this Short uses: `vo: vo_<name>`.

```
title: "He Called the Cellar a Death Trap"
mode: shortform-viral
rig: cinemastix_3a_noir
aspect: 9:16
fps: 30
pace: tight
guard: strict
vo: vo_harry_was_right
bgm: drone_dark|duck=carve
drop[..]: ...
shots[6]{at,vis,cam,cut,mg,sfx}:
  s10,f_notld@43:06.1|still,matte+push_fast,hard,hook_title:"Who was right?|1968",hit_sub
  @f_notld@44:01.8~3.92,line,dolly_3d_full,hard,sub_clean:"The cellar is the strongest place. — The cellar's a death trap.",_
  s11,f_notld@43:41.1|still,pull_to_board,hard,red_thread:"no place to run",hit_sub
```

## Planned vocabulary
- meta `loop_bridge: seamless`: trim tail silence, crossfade the last word into frame 0, wrap the BGM.
