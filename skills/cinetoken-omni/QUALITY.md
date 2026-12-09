# Quality gate and production line (every mode, every agent)

Read this once per session, after the hub. It defines **done**. Claude, Antigravity, Codex: same bar, same commands.

## 1. Definition of done

A video is done only when **`ct qa <edit>.cine` prints `verdict: PASS`** *and* you have looked at the sheets yourself.
No PASS, no upload, no "it's finished" message. If a check cannot pass, say which one and why. Never weaken a threshold to get a PASS.

**Defects block, style advises** (owner decision 2026-12-09). `FAIL` lines are defects: fix them. `ADVISE` lines are
taste (B1, G1, N1, C1-C3, R1-R3, S1-S2): they print the numbers and a `style x/y` score and never block. Read them, decide,
and say in your report which ones you shipped against on purpose. Aim at premium work, not at the bands.

Look at finished videos with `ct review <video>` (text + one < 1 MB sheet). Never read a .mp4/.mov/.wav file into
the conversation: one session that did read 525 MB of renders and timed out 26 times.

| gate | what | checked by | fail means |
|---|---|---|---|
| G0 | lint has no `E` lines | `ct lint` | the edit does not compile |
| D1 | no mechanical defects: W114 move/transition on a fixed cycle, W116 the same footage twice, W117 narration over a film line | `ct qa` | re-pick by the beat; another source range; move the line |
| N1 | (advise) share of this cut's effects the channel's last 3 passing cuts already used <= 60 %; lists unused options | `ct qa` | swap in fresh moves / transitions / graphics / sfx that fit the beat |
| B1 | (advise) with `bench: <profile>`: this cut's measured edit grammar (cuts/min, shot length, short-shot share, visual + sound events/min, first cut, motion, saturation, brightness, faces, on-screen text, text in the first 3 s, speech, silence) vs the reference creators' AVERAGE: floors at 80 %, ceilings at 125 %. Shipped: mrbeast_long, mrbeast_shorts, ref_streamer, ref_recap, ref_manhwa, ref_product | `ct qa` / `ct bench <video> --vs <profile>` | read the OFF lines; change pace, captions or framing where it serves the video (loudness is shown, not scored) |
| G1 | (advise) with `gold: <profile>`: inside the bands of the owner-approved cut (ASL, VO share, line spacing, narration run, effect ratio and kinds, edit marks and cards per minute, no move/transition rotation, <= 3 s reused footage) | `ct qa` / `ct gold <cut> --check <profile>` | the cut drifted from the approved standard: fix the named metric, never edit the profile |
| V1 | no flash frames: 1-6 frame logo/colour plates or unreadable micro-shots (effect transitions, designed b-roll and card intros excepted) | `ct qa` (render) | move the in/out point off the source cut |
| C5 | burned subtitles (`burn_subs:`) never cover a face (each cue sampled, face detector) | `ct qa` (render) | a wider shot or another frame for that line |
| T1 | frames exact, -14 ±0.5 LUFS, true peak <= -1 dBTP, audio = video length | `ct qa` | re-render (`ct render --verify`) |
| C1 | essay: VO <= 80 %, a film line beat in every 30 s, narration run <= 25 s | `ct critique` | add a line beat / split the run |
| C2 | 3D shots really move in depth (lift >= 1.5x over flat 2D) | `ct critique` + **look at `keyframes_3d.png`** | change the cam or the source |
| C3 | line's last word -> hit < 80 ms | `ct critique` | trim the line duration to the word end (`ct quote`) |
| C4 | score under lines < -45 dB; clip caps | `ct critique` | `|stem:vocals`, shorter clip |
| S1 | Shorts frame 0: not black/flat (luma >= .10, contrast >= .05), no fade-in | `ct critique` | open on the strongest moving shot |
| S2 | Shorts: no shot over 3 s (line beats <= 6.5 s) | `ct critique` | split the row (`s05:1/2`) |
| S3 | Shorts: 9:16, <= 180 s (aim 15-60 s), does not end on black | `ct critique` | cut to one idea |
| S4 | Shorts: every text box outside the UI zones (top 12 %, bottom 25 %, right 18 %), measured from the real layout | `ct critique` | shorten the text; graphics already use 9:16 layouts |
| R1 | long form: first film line or graphic <= 35 s; cold open (first chapter card) <= 60 s | `ct critique` | cue a line/graphic in the first 30 s of the script |
| R2 | long form: chapter cards <= 180 s apart; a re-hook inside 35-65 % of the runtime | `ct critique` | add a `chapter:` cue or a kw/stamp/quote graphic |
| R3 | long form: no narration picture held > 8 s; no static frozen still > 3 s | `ct critique` | split the sentence (`s05:1/2`), give the still a move |
| R4 | long form: no >= 1.5 s stretch below -50 dBFS (dead air) | `ct critique` (render) | check the music bed / gap in the cut |
| L1 | long (16:9) video >= 10:00 (channel rule) | `ct qa` | more chapters and line beats (`craft/long-form.md`); never pad with filler |
| P1 | title <= 100 chars (aim 45-65), no AI-tell words; long form: `## Keyword` starts within the first 45 chars, 2 distinct `## Title variants` for the A/B test | `ct qa` | `craft/packaging.md`, then `contrarian-angle-lab` + `humanizer-en-us` |
| P2 | description <= 5000, chapters: 0:00 first, >= 3, >= 10 s apart, inside the video | `ct qa` | fix the timestamps |
| P3 | tags <= 500 chars | `ct qa` | trim |
| P4 | thumbnail 16:9, >= 1280 wide, < 2 MB, JPG/PNG (long form) | `ct qa` | re-export |

Warnings `(warn)` do not fail the gate but you must mention them to the user. W114/W116/W117 fail `ct qa` (D1):
fix them before a render.

After PASS, `ct stage <video> --to <upload folder>` is the only way into an upload folder (fresh PASS required; writes
the `<video>.qa.json` sidecar the upload scripts check).

## 2. What the numbers cannot see (the human-eye pass, 2 minutes)

Open the preview sheets and `keyframes_3d.png` and check each line. These caught real defects the metrics missed.

1. **Text is readable and whole.** No word cut at a frame edge, no white-on-white, nothing under the Shorts UI
   (bottom 25 %, top 12 %, right 18 % on 9:16). Example defect: a `rack_3d_layers` doc line cropped on the left.
2. **Faces are not cut.** Crops (`+matte`, 9:16 centre fill) keep eyes in frame.
3. **Every still is sharp.** Motion-blurred stills look like errors; move the in-point ±0.5 s.
4. **The line beat shows the speaker** while they speak (vis `line`), and the subtitle matches the words heard.
5. **Each hit lands on something**: a cut, a reveal, a word. A hit on nothing is noise.
6. **The first 5 s make a promise** the title also makes, and the video pays it off before 60 % of runtime.

## 3. Production line (fast, stable, cheap in tokens)

One video = one project folder. Shorts live next to their long cut and reuse its ingest, VO and cache.

```
ct init <dir>                         # once per video
ct voice script/x.txt                 # narration (or drop in a human take)
ct ingest media                       # once; read manifest.toon ONCE
ct quote f_x "line"                   # paste-ready line-beat row; never guess timecodes
# write edit.cine
ct lint edit.cine                     # loop until no E
ct preview edit.cine                  # seconds when cached
ct critique edit.cine                 # read FAIL lines + keyframe sheet only
ct patch edit.cine <row> "<row>"      # fix only the failing rows
ct qa edit.cine --render              # final master + full gate in one call
# shorts: short_01.cine ... in the same folder -> renders/short_01.final.mp4
ct qa short_01.cine --render
```

**Token rules** (each one measured or obvious; follow them):
- Load the hub + this file + **one** mode file + **one** craft file. Never the whole skill folder.
- Read `manifest.toon` once. Use `ct look` (one image) instead of extracting frames. Use `ct quote` instead of reading transcripts.
- After a render, read only `FAIL` lines and the one keyframe sheet; `ct qa` already prints PASS checks as one line each.
- Fix with `ct patch` (one row) rather than rewriting the file; unchanged rows come from cache.
- `ct qa` on an existing 3-min render takes ~25 s (measured). Run it once at the end, not after every patch;
  between patches use `ct preview` + `ct critique`.

**Stability rules**:
- Each edit renders to its own file (`renders/final.mp4` for `edit.cine`, `renders/<stem>.final.mp4` otherwise),
  so a Short never overwrites the long cut.
- 3D clip cache keys depend on the shot's content and on its own camera code, not on its row number: inserting a row
  or editing one 3D macro re-renders only what changed.
- Never edit `stage.js` shared helpers during a production run (it invalidates every 3D clip, ~3 min). Macro-only edits are cheap.
- Long renders (> 2 min) run in the background; do not start a second copy of the same render.

## 4. Upload (needs the user's explicit go-ahead every time)

Package file: `renders/yt/<stem>.md` (`## Title`, `## Keyword`, `## Title variants`, `## Description`, `## Tags`, `## Thumbnail`), checked by P1-P4. Write it with `craft/packaging.md`.
In YouTube Studio:
0. Masters over ~10 MB cannot go through a browser extension's file tool: `ct relay <master> --thumb <jpg>` serves
   them to the Studio tab (step-by-step: engine docs/ANTIGRAVITY.md step 11).
1. Upload the master. Paste title and description. **No URLs** in the description unless the channel is verified for
   external links (YouTube refuses to save the field otherwise); write the source as plain text.
2. Thumbnail: if the file input does not take it (unverified channels cannot set custom thumbnails), tell the user to
   upload `thumbnail.jpg` by hand. Do not loop on it.
3. Audience: "No, not made for kids". AI disclosure: "No" unless the video shows a real person saying or doing what they
   did not, alters real footage of a real event, or shows a realistic scene that never happened. A synthetic narrator
   that impersonates no one is disclosed in the description instead.
4. Checks step: **wait for the copyright check**. Any claim: stop and tell the user; never re-cut to dodge Content ID.
5. Visibility as the user chose. Report the URL.
