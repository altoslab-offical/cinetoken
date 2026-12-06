# Craft: long-form essay and full-length walkthrough (10-30 min)

Load with mode 01 when writing or fixing a long cut. Each rule names the lint/critique code that enforces it, if any.
"Proven here" = it fixed a real defect in a CineToken render. "House rule" = editorial taste, keep unless the user says otherwise.

## 1. Structure: promise, proof, turn

| part | runtime | job | typical rows |
|---|---|---|---|
| Cold open | 0-30 s | show the payoff image first, state the claim in one sentence | 6-10 short rows, `hook_title`, a line beat by ~15 s |
| Part one | to ~40 % | the clue: one scene, one line, played in full | line beat -> `pull_to_board` payoff |
| Part two | to ~70 % | the pressure: the rule the film sets up, shown 2-3 times | montage beats 1.5-3 s, `split_2x` |
| Part three | to the end | the turn: the claim lands on the ending; end on an image, not a summary | the longest shot of the video, then cut |

- Pay off the title before 60 % of runtime, then go one level deeper (house rule, from `contrarian-angle-lab`).
- Chapters (P2): one per part, first at 0:00, >= 10 s apart. Use the same labels in `chapter_card`.

## 2. The line-beat unit (the thing this engine is best at)

Setup sentence -> the actor says it -> the narrator explains why it matters. Every 3-5 rows (C1, W312).

1. `ct quote f_x "death trap"` gives a paste-ready row. Never type a timecode by hand.
2. **Trim the duration to the last word**, not to the next line or the scene cut. C3 fails if the hit lands > 80 ms
   late (proven here: 3 slams were 200-400 ms late until durations were cut to the word end).
3. Put `hit_sub` on the payoff row right after the line (W308 if the line has no payoff).
4. `|stem:vocals` (default) removes the score under the line; C4 measures it (< -45 dB). Use `|stem:full` only when the
   music *is* the point.
5. Line beats: 2-6.5 s (I310 / E301). Shorter than 2 s reads as a glitch; longer than ~5 s needs a cut inside it.

## 3. Picture

- **Cadence.** In the first 15 s, average shot < rig `hook_asl` (~2.8 s). After that alternate 1.5-3 s montage with
  4-5.5 s thesis shots; never three equal lengths in a row (W109). Change the picture at least every `max_hold` (~5.5 s).
- **3D cams on stills, not on moving film.** C2 judges depth only on still-sourced shots; a moving source already moves
  (proven here: the dutch shot on a moving source measured flat no matter what the camera did).
- `dolly_3d_full` for line beats, `pull_to_board` for payoffs, `whip_fly_3d` at most once per part.
- **Stills must be sharp.** Check the preview sheet; move the in-point ±0.5 s off motion blur.
- 4:3 films in 16:9: `+matte` on faces and title cards; plain crop elsewhere.
- Text: one idea per graphic. `kw_pop` = one word. Coordinates of `spotlight` are fractions; verify on the sheet.

## 4. Sound

- Audio is the clock: write rows against sentences, never against seconds.
- One SFX job per hit: `whoosh` on movement, `hit_sub` on a reveal, `riser_short` into a line beat. Within `sfx_per_min`.
- `smash` cut = hard cut + 120 ms bed mute: use it before the single most important line of the video, once.
- VO <= 80 % of runtime (C1); the movie must speak.
- Master: -14 LUFS, <= -1 dBTP (T1). The render does it; never re-normalise by hand.

## 5. Packaging (P1-P4, `contrarian-angle-lab` then `humanizer-en-us`)

- Title <= 60 chars, Saxon words, one claim. Thumbnail text <= 3 words and never repeats the title.
- Description: first two lines restate the hook in plain words; chapters; a source/rights note **as plain text**;
  "Narration: my script, read by a synthetic voice" when the voice is synthetic.
- Real human narration is the strongest YPP signal; offer it every time the user picks a voice.

## 6. Fair-use discipline (lint E30x with `guard: strict`; editorial habits, not legal advice)

- Moving film clip <= 4.5 s (E301); film audio quote <= 2.5 s (E303); never two moving clips of the same film back to back (E302).
- Film footage without narration needs a quote, or W306. Narration >= 60 % of runtime (W307).
- I305 prints film-on-screen %, moving %, VO %, longest moving run, seconds of source audio.
- Content ID can still match; nothing here hides footage from it, and nothing should. Public-domain sources keep their
  `.rights.toon` URL for disputes.

## 7. Picking shots

- `ct look f_x 1:20:00-1:25:00 -n 24`; tile label `f_x.512 1:27:51.47 2.1s` -> write `f_x@1:27:51.6` (a few frames
  after the scene start, to skip dissolves).
- A scene shorter than the shot runs into the next scene: use `|still` or pick a longer scene.
- 3D macros near the end of the film: strips are clamped inside the film (fixed), but check the last 10 s on the sheet.

## 8. Full-length walkthrough with `ct draft` (proven on a 9:56 cut of the whole film, 2026-12-05)

The script carries the edit; `ct draft` writes the rows. Example script: `cinetoken-demo/script/notld_full.txt`.

- Length: ~150 narrated words per finished minute (line beats and chapter cards add ~10 %). 10 min = ~1,400 words.
- One chapter per act of the film (6-12), in film order; `chapter:` on the chapter's first sentence.
- `@time` on a chapter's first sentence and every ~3-6 sentences; without it the picture walks forward through the
  film's scenes from the last cue, so a recap in film order needs few timecodes. `@time still` for a frame you talk over.
- `line:` 2+ per chapter, the words as `ct find` prints them. Short lines are fine when they matter ("Good shot.").
  Put the line **after** the sentence that sets it up; the next sentence is its payoff (W308). A line can also close a
  chapter, right before the next chapter card.
- The film must speak at least 20 % of the runtime (critique C1: voice-over <= 80 %). `ct draft` tightens its run
  limit (23 s down to 12 s) until its estimate is <= 78 % and prints the share; a script with few `line:` cues gets
  many automatic ones.
- `auto line beat` notes: a real line near the story point. `callback line` notes: the film is silent there for
  minutes (a chase, a fire), so an earlier line is echoed. Keep the ones that fit; replace filler (radio chatter that
  says nothing) with your own `line:` cue, which always wins. The more good `line:` cues you write, the fewer
  automatic ones you get.
- Burned-in text (opening titles, end credits): `ct draft --avoid "0:00-2:17,1:33:48-end"`. Without it the picture
  walks into the credits after a late cue. Find the ranges with `ct look` on the first and last 3 minutes.
- Redrafting is cheap (word timings are cached, ~2 s): fix the script cue and `ct draft --force` instead of patching
  dozens of rows by hand. Patch single rows only for picture choices.
