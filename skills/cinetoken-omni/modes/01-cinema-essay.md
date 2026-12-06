# Mode 01: cinema essay (film analysis, ending explained)

Status: implemented. Long-form 16:9; Stage3D 3D cameras; dialogue line beats with the score removed.
Load this file only when `mode: cinema-essay` (the default for `.cine` files without a mode).

## 1. Workflow

1. **Script.** Use `us-essay-scriptwriter` and then `humanizer-en-us`. The format is
   `#s01 [cue] sentence`, with a blank line between paragraphs.
2. **Voice.** Run `ct voice script/x.txt`. This writes `media/vo/vo_x.wav` and exact sentence timings.
   A recorded human take of the same script ingests the same way. A real voice is the strongest YPP signal, so prefer it.
3. **Ingest.** Run `ct ingest media`, then read `manifest.toon`. Note the media ids, film `active=` size and `rights=`.
4. **Pick shots.** Use `ct look` on the ranges the cues point to; tiles are labelled `id.scene timecode length`.
   Use `ct quote` for any line you will play from the film.
5. **Write `edit.cine`.** Full-length walkthroughs (10-30 min, 100+ sentences): put cues in the script
   (`[@1:02:40; line: "exact words"; chapter: The Plan]`, grammar in `craft/long-form.md` section 8) and run
   `ct draft --vo vo_x --out x.cine --title "..." --kicker "Film · year"`; it writes every row, lint-clean, and its
   notes say where to add a `line:` cue. Then patch, never rewrite. Short cuts (< 5 min): one row per sentence by hand,
   or per part of one (`s07:1/2`). A project with more than one narration file needs `vo: vo_x` in the header.
6. **Check and render.** Run `ct lint` until no `E` lines remain, then `ct preview`. Read the sheets and `ct patch` the bad rows.
6b. **Critique (mandatory).** After every preview run `ct critique`, then open `renders/critique/keyframes_3d.png`
   and look at it yourself. Never report a render as done while any C1–C4 line says FAIL.
7. **Finish.** `ct qa edit.cine --render` (final master + the whole gate, `QUALITY.md`). `ct export` if a human editor takes over.

## 2. edit.cine

```
title: "Harry Was Right About the Cellar"
rig: essay_noir          # essay_noir | essay_warm | thriller_dark | studio_clean | <learned>
aspect: 16:9             # 16:9 | 9:16 | 1:1 | 4:5
fps: 24
pace: tight              # tight | natural  (breath kept around each sentence)
guard: strict            # strict | rights | off   (fair-use discipline, see section 4)
bgm: drone_dark|duck=carve
shots[4]{at,vis,cam,cut,mg,sfx}:
  s01:1/2,f_notld@1:32:54.6,push_slow,hard,hook_title:"Harry Was Right|Night of the Living Dead",amb_drone
  s01:2/2,f_notld@1:31:49.2|still,parallax_3d,hard,_,whoosh_fast
  _~1.2,f_notld@1:33:39.97|quote:0.96,static,hard,_,_
  s02,f_notld@43:06.1|still,matte+push_slow,smash,spotlight:"x:.5,y:.36,r:.2|Ben",hit_sub
```

- **`at`** (the audio is the clock) takes one of these forms:
  - `s05` is one sentence.
  - `s05-s07` is a range.
  - `s05:2/3` is part 2 of s05 split in three. Cuts snap to word pauses, so a long sentence can carry 2–3 pictures.
  - `_~1.8` is a gap of 1.8 s with no narration, used for film quotes and chapter cards.
  - Every sentence must be used exactly once, or listed in `drop[N]: s09,s10`.
- **`vis`** takes one of these forms:
  - `id@1:23:45.5` is film or b-roll from that in-point.
  - `|still` freezes the frame.
  - `|quote:1.6` plays the film's own audio for 1.6 s.
  - `a|still+b` is a split screen.
  - Built-ins: `black`, `paper`, `talk`.
- **`cam`** is one move plus modifiers:
  - Moves: `static push_slow push_fast pull_slow pull_fast pan_l pan_r tilt_u tilt_d drift punch_115 punch_130 parallax_3d auto`.
  - Modifiers: `+matte` (rounded frame over a blurred fill; best for 4:3 films and close-ups), `+shake_hit`, `+dutch_3deg`.
  - `parallax_3d` needs a still. It renders real depth from the Depth-Anything model.
- **`cut`** is how the shot comes in:
  - `hard`, `j0.3` / `l0.3` (sound leads or trails), `smash` (hard cut plus a 120 ms bed mute).
  - Transitions are centred on the cut:
    - `dissolve` .5s
    - `dip_black` .6s
    - `dip_white`
    - `whip_l` / `whip_r` .3s
    - `zoom_in`
    - `luma_fade`
    - `burn_fade`
    - `glitch_rgb`
  - Override a duration with `dissolve@0.8`.
- **`mg`** is a motion graphic. Cells containing commas must be quoted.

  | mg | use |
  |---|---|
  | `hook_title:"Title\|kicker"` | open |
  | `chapter_card:"Part one\|Name"` | act breaks, on `black` |
  | `kw_pop:"Word"` | one word, never a sentence |
  | `spotlight:"x:.5,y:.4,r:.2\|Label"` | point at a clue (coordinates are fractions of the 16:9 canvas; check them on the preview sheet) |
  | `quote_card:"text\|who"` | a line on paper |
  | `split_2x:"A\|B"` | labels for an `a+b` split |
  | `plot_timeline:"a -> b -> c"` | chronology |
  | `palette_bar:"Mood"` | colour swatches taken from the frame |
  | `lower_third:"Name\|role"` | names |
  | `stamp:"Text"` | verdict |
  | `cta_minimal:"Next video"` | end screen |

- **`sfx`** effects can be stacked with `+`, and each one anchors at `@cut` (default), `@mid` or `@end`.
  - `whoosh_fast`, `whoosh_heavy`, `hit_sub`, `braam`, `sub_drop`
  - `riser_short` and `riser_vacuum` (ends on the cut, with a 350 ms silence)
  - `pop_soft`, `ui_click`, `shutter`, `tick_clock`, `foley_paper`, `glitch_zap`
  - Ambience beds: `amb_drone`, `amb_rain`
  - Samples rotate and vary slightly in pitch and level so repeats don't sound copy-pasted.

`ct catalog <cat>` marks codes as `ok` or `plan`. Planned codes (`rack_focus freeze_2s ramp_spike depth_title char_web`)
are accepted and substituted, with a W199 warning that says what was rendered instead.

## 2b. Dialogue weave + Stage3D (rig `cinemastix_3a_noir`)

```
rig: cinemastix_3a_noir
stage_3d: darkroom_fog_v1          # darkroom_fog_v1 | noir_board_v1
shots[5]{audio,vis,cam_3d,cut,mg_3d,sfx}:
  s02,f_notld@41:57.2|still,dutch_creep_3d,whip_fly_3d,_,whoosh_heavy
  s03,f_notld@44:15.4,dolly_3d_full,hard,_,riser_short
  @f_notld@44:02~3.56,line,dolly_3d_full,hard,sub_clean:"The cellar is the strongest place.",_
  s04,f_notld@44:05.5|still,pull_to_board,hard,red_thread:"one door = one wall to hold",hit_sub
```

- **The three beats**:
  1. Setup: VO plus `riser_short`.
  2. Line beat: `@film@tc~sec`, vis `line`, `dolly_3d_full`, `sub_clean`. The narrator is silent and the actor's line plays with the score removed. `|stem:full` keeps the original mix.
  3. Payoff: the next sentence on `pull_to_board`, with `red_thread` and `hit_sub`.
- **Line beat duration**:
  - Get the in-point and length from `ct quote`; it prints a line-beat row.
  - The duration must end on the last word. `ct critique` C3 fails if the hit lands more than 80 ms after it.
- **3D cams** take no `+modifiers`:
  - `dolly_3d_in`: screen in fog, past out-of-focus film strips.
  - `dolly_3d_full`: settles full frame. Use it for line beats.
  - `pull_to_board` (needs a still): evidence wall with a red thread.
  - `orbit_parallax` (needs a still): depth mesh, ±6°.
  - `rack_3d_layers`: pairs with `doc_3d_hl`.
  - `dutch_creep_3d`: slow 2.5° roll.
  - The cut `whip_fly_3d` flies between the two screens.
- **3D mgs**: one 2D mg, then any number of 3D mgs joined with `+`.
  - `sub_clean:"text"`
  - `floating_tag:"01:42"`
  - `red_thread:"label"`
  - `doc_3d_hl:"highlight|title|line|line"`
- **Lint**:
  - E301: a line beat longer than 6.5 s.
  - I310: a line beat shorter than 2 s.
  - W308: a line beat with no narrated payoff after it.
  - W312: narration running more than 25 s without a line beat.
  - Aim for a line beat every 3–5 shots, with VO at most 80% of runtime.
- **What stem separation is and is not**: it is a mixing tool for clarity. It is not Content ID evasion and does not make a use fair.

## 3. Craft rules (lint warnings W1xx)

- **Hook.** In the first 15 s, the average shot is shorter than the rig's `hook_asl` (about 2.8 s). Start inside the ending, the clue or the contradiction.
- **Visual change.** Change the picture at least every rig `max_hold` (about 5.5 s). Use a split, a `push_*`, a still with `parallax_3d`, or an mg.
- **Rhythm.** Alternate 1.5–3 s montage beats with 4–5.5 s thesis shots. Never 3 equal-length shots in a row (W109). Keep the coefficient of variation (cv) ≥ the rig's `cv_min`.
- **Transitions.** Effects stay at or below 30% of cuts. Save `dip_black` / `burn_fade` for act breaks. Never the same effect 3× in a row.
- **Mixing.** SFX density stays within the rig's `sfx_per_min`. Ambience beds don't count.
- **Graphics.** No mg over a `punch_130`. Use `chapter_card` on `black`.

## 4. More

Structure, the line-beat unit, picture/sound craft, packaging, fair-use discipline (E30x) and shot picking:
`craft/long-form.md`. Definition of done and upload steps: `QUALITY.md`.
