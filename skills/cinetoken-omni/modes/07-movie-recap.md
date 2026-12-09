# Mode 07: movie-recap (fast plot recap over film clips)

Status: **ready (v1.5)**. Benchmark: `bench: ref_recap` (Movie Recaps channel, 4.07M views, first 8 min measured
2026-12-09: 31.8 cuts/min, average shot 1.9 s, 19 % of seconds with on-screen text, brightness 0.22).

## Recipe
- Narration carries the story; picture changes every 1.5-2.5 s (split sentences `s05:1/2`). Never hold a talking
  scene: show the reaction (`punch_face`, `push_face`), the place (`pan_r`, `pull_fast`), the object (`zoom_to:x:y`).
- One real movie line every 20-40 s (`@film@t~2.2,line`) to let the film breathe. Keep `guard: strict` for public uploads.
- Grade: `studio_clean` or `essay_warm`; dark rigs measured 0.08 brightness against the reference 0.22 (too dark on phones).
  Add `+teal_orange` on big beats, `+bleach` for war, `+sepia` for flashbacks, `+grain` for period films.
- Energy: `ramp_spike` on action, `freeze_end` + `record_scratch` before a twist, `bgm: <id>|snap=beat` so cuts land on music.
- Text is light (reference 19 %): `kw_pop` for names/rules, `hook_title` in the first 3 s, no word captions unless 9:16.
- Score: `ct bench renders/<stem>.final.mp4 --vs ref_recap`, or put `bench: ref_recap` in the header (QA B1).
