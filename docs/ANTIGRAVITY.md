# Making a full movie explainer with CineToken (agent handoff guide)

**Spec version 1.3** (engine `v1.3.0` or later, git tag in the engine folder). 1.3 adds the quality system
below (owner decisions of 2026-12-09, `docs/QUALITY_SYSTEM.md`); read it before step 0. Proven end to end on 2026-12-06: an 11-minute
explainer made with steps 1-8 and published with step 11 passed every gate and Studio's copyright check.
If `ct --version`-style details differ, `git -C <engine> describe --tags` names the engine you are running.

For any agent (Antigravity/Gemini, Claude, Codex) taking over video production. Follow it step by step. Each step
has a command and a "done when" line; never skip to the next step while the current one says FAIL.

**Product.** A 10-30 minute YouTube video that walks a viewer through a whole film, start to end, with one argument
running through it, plus 2-3 Shorts cut from it. English narration (synthetic voice), the film's own dialogue
played at the right moments, chapter cards, a clean -14 LUFS master.

**How the owner starts a job** (paste into Antigravity, opened on the project folder; `ct init <folder>` first and
put the film in `media/film/`):

```
Follow <engine>/docs/ANTIGRAVITY.md steps 0-8 for the film in media/film/.
Names: script/<name>.txt, <name>.cine, renders/yt/<name>.md. Angle: <one sentence, or "pick one in step 2">.
Target length: <10-30> minutes. Stop after step 8 and report; do not upload.
```
To publish after the owner approves the report, the owner pastes:
```
Publish <name> per docs/ANTIGRAVITY.md step 11. Visibility: public.
```
Headless runs (`agy -p`) cannot ask for permissions: allow the `ct` binary, `ffmpeg -nostdin`, `ffprobe` and file
reads of the engine folder up front, or the run ends at the first denied tool.

**Hard rules (the owner set these; breaking one ends the job).**
1. Upload only what the owner authorized (the owner's standing go-ahead covers the scheduled channel queues), and only
   files staged by `ct stage` (rule 6). Never change an already published video's title or thumbnail without the
   owner's go-ahead in chat.
2. Footage: the owner allows YouTube-sourced trailers and clips (decision 2026-12-09). Keep `guard: strict` on film
   cuts. Never use, suggest or build Content ID evasion (mirroring, pitch shift, cropping to dodge matching, etc.).
   If Studio's copyright check shows a claim: stop and report.
3. Never print or copy `.env` contents or API keys. Never put the owner's name or email into any external service,
   report or file you write.
4. Done = `ct qa <edit> --render` prints `verdict: PASS` **and** you looked at the keyframe sheet yourself.
   Do not call a video finished on any other evidence. Every video, every channel, every Short: no exceptions.
5. Never hand-write FFmpeg, and never edit files under `.cinetoken/` (cache) or the engine's `src/`.
   If the engine is wrong or missing something, append it to `<engine>/docs/REQUESTS.md` (step 9); Claude owns the
   engine and picks requests up from there. Do not work around it with a new script.
6. A video reaches an upload folder only through `ct stage <video> --to <folder>`: it refuses anything without a
   fresh QA PASS and writes `<video>.qa.json`. The upload scripts refuse any file without that sidecar. Never copy
   renders by hand, never upload a file from `renders/` directly, never upload in Studio a file that has no sidecar.
7. **Never read a media file into the conversation** (`read_file`/`view_file`/attachments on .mp4 .mov .mkv .webm .wav
   .mp3 .m4a, and no frame dumps). To look at any finished video, yours or another script's: `ct review <video>`
   (text + one < 1 MB sheet); for source footage `ct look`; for a cut `ct critique`'s sheets. Measured why: one session
   read 34 raw renders (525 MB), ran at 383k input tokens a turn with no cache, and timed out 26 times.

## v1.5 tools (2026-12-09, `docs/UPGRADE_v1.5.md`)
- Put `bench: mrbeast_shorts` (Shorts) or `mrbeast_long` / `ref_streamer` / `ref_recap` / `ref_manhwa` / `ref_product` in the header;
  `ct qa` then prints B1 (advice): which edit numbers are below the top creators' average. Fix where it serves the video.
- `burn_subs: pop` for word-by-word captions; `punch_face` / `push_face` / `zoom_to:x:y:z`; `+facecam`; `bgm: id|snap=beat`.
- `ct hype <vod>` lists the 12 strongest moments of a long VOD: pick from it instead of reading the transcript.
- `ct panels` (webtoon strips), `ct cutout` (product images). Mode guides: `modes/07-09`.

## Quality system (owner decisions 2026-12-09; the reason: `docs/QUALITY_SYSTEM.md`)

Quality was unstable because the approved Dune 2 preview was never made the standard: the full-length versions came
out of a builder that picked footage by availability, rotated 6 camera moves and 5 transitions by index, and reused
2-4 minutes of footage per film. These rules stop that.

0. **Defects block, style is yours (owner decision 2026-12-09, `docs/UPGRADE_v1.4.md`).** `ct qa` fails only on
   defects: tech master, flash frames (V1), subtitles on faces (C5), D1 mechanical defects (rotation W114, reused
   footage W116, two voices at once W117), score bleed and clip caps (C4), safe zone (S4), length, package. Taste
   checks (G1 gold bands, C1-C3, R1-R3, S1-S2) print `ADVISE` with the numbers and a `style x/y` score: read them,
   decide, and you may ship against them when the choice is deliberate. Aim at premium work, not at the bands:
   pick effects per beat from the whole catalog (`ct catalog`), and do not reuse the last video's set.
1. **Gold standard per channel.** Every edit names its channel's gold profile in the header: `gold: shade_on` (film).
   `ct qa` G1 compares the cut with the bands measured from the owner-approved cut (pace, narration share, line-beat
   spacing, edit marks and cards per minute) and advises when it leaves them. Ray and fitness get a
   gold once the owner approves a 60 s sample from each (item 6); `ct gold <sample.cine> --name ray|ironframe`.
   Only Claude writes or changes a profile (`~/.cinetoken/profiles/`).
2. **Pictures follow the words.** Each narrated sentence's picture is chosen for what that sentence says: a script cue
   `@time` found with `ct look` / `ct find`, then `ct draft`. A script may build the skeleton (timing, line beats,
   chapter cards), never the picture choice, and never camera moves or transitions by rotation: choose them by the
   beat (hook, reveal, line, breather). `shade_on_v5_builder.py` is retired for picture choice. Lint W114 (rotation),
   W116 (footage shown twice) and W117 (narration over a film line) must be zero before a render.
3. **Two owner checkpoints per long video**, both before the full render:
   (a) the angle + script (`script/<name>.txt`, `ct script-check` PASS);
   (b) the opening 60 s: copy the first rows (hook, brand intro, film setup) into `<name>_open.cine`, run `ct lint`,
   paste the `drop:` line it suggests, `ct preview`, send the owner the preview and its sheets. Full render only after
   the owner says yes. After that the owner sees one sign-off sheet + the QA verdict per video.
4. **Cadence and buffer (film channel).** One long video + 2 Shorts per day. Keep a buffer of 3 days of staged,
   QA-PASS videos. A video that FAILs is never uploaded: that day's slot comes from the buffer and the FAIL goes back
   to be fixed. Shorts are new cuts, never a re-upload or near-duplicate of an earlier Short.
5. **QA reads more now:** V1 flash frames (logo plates / sub-quarter-second shots leaking from source cuts),
   C5 burned subtitles over a face, D1 mechanical defects, plus everything before. Fix every FAIL in the `.cine`
   (in/out points, a wider shot for a subtitled line); weigh every ADVISE.
6. **All three channels are cut with `ct`** (film: cinema-essay; Ray: `mode: variety-streamer`, rig `streamer_comedy`;
   fitness: `mode: explainer-vlog`). Ray long videos have no narration: their value is one story across streams plus
   an edit layer (chapter cards, captions, sfx/meme punctuation, freeze jokes); G1's marks-per-minute floor holds it.
   Until a channel's gold exists, that channel ships only Shorts that pass `ct qa`.
7. **One conversation per channel.** Engine wishes go to `<engine>/docs/REQUESTS.md`, not into new scripts.

Paths: `<engine>` is the folder holding this file's `docs/` (owner's Mac: `/Users/tommy/Desktop/測試專用/cinetoken`).
CLI: `<engine>/.venv/bin/ct` on macOS, `<engine>\.venv\Scripts\ct.exe` on Windows (below just `ct`). One folder per
video project (example: `/Users/tommy/Desktop/測試專用/cinetoken-demo`). Run every command from the project folder.
Windows: install with `install-windows.cmd` (docs/WINDOWS.md). Faces come from OpenCV instead of Apple Vision, the
cards use Windows fonts, and the relay may trigger a Windows Defender Firewall prompt: the owner answers it, not you.

---

## 0. Read (once, in this order; nothing else)

1. `skills/cinetoken-omni/SKILL.md` (hub) and `modes/01-cinema-essay.md`.
2. `skills/cinetoken-omni/QUALITY.md` (gates, human-eye pass, upload steps).
3. `skills/cinetoken-omni/craft/long-form.md`; later `craft/packaging.md` (step 8) and `craft/shorts.md` (step 10).

If your client cannot load skills by name, read the files directly (same content).
Do not read the engine source to "understand" it; `ct <cmd> --help` and `ct catalog <cat>` are the reference.

## 1. Project and footage

```
ct init <project>            # new folder with media/, script/, renders/, AGENTS.md
# put the film in media/film/, then:
ct ingest media              # transcribes the film once; cached afterwards
```
Done when `manifest.toon` lists the film with a duration and dialogue lines (`ct look <film> 0:00-5:00` shows them).

## 2. Watch the film through the tools (research)

Walk the whole runtime in 5-10 minute windows: `ct look <film> 0:00-10:00`, `10:00-20:00`, ... Each call gives one
contact sheet + the dialogue for that window. Write a beat list (time, what happens, who) in `script/notes.md`.
Pick the **argument** (one sentence the whole video proves) and the **ending payoff**. Use the
`contrarian-angle-lab` skill for the angle if the owner did not give one.

Also write down every range with **burned-in text** (opening titles, end credits, logos): you pass them to
`ct draft --avoid` so no automatic picture or line comes from there. Example for this film: `0:00-2:17,1:33:48-end`.

Done when the notes cover the film from first to last scene with timecodes, and list the text ranges.

## 3. Script with cues (the main creative work)

File `script/<name>.txt`, one sentence per line: `#s01 [cues] Sentence.` Blank lines are fine.
Length: 1 minute of video = about 150 words of narration + line beats. 10 min = ~1,300 words (~100 sentences);
20 min = ~2,600 words. Example of a complete, working script: `cinetoken-demo/script/notld_full.txt`.

Structure (house rule, see craft/long-form.md):
- s01-s05: **cold open on the ending or the strongest image** + the question the video answers (<= 30 s).
- 6-12 chapters, in film order, each 1-3 minutes, each with at least 2 real film lines.
- Last chapter: the answer, then a hard final line. No "subscribe", no moral summary.

Cues (inside `[ ]`, separated by `;`, all optional):

| cue | effect |
|---|---|
| `@1:23:45` / `@1:23:45 still` | picture starts at this film time (moving / frozen). Without it, the next scenes after the last cue are used, so a chronological recap needs a timecode only every ~3-6 sentences. |
| `line: "exact words"` | the actor's line plays right after this sentence, cut on the word, score lowered. Copy the words from `ct look` / `ct find <film> "<words>"`; must be in the transcript. |
| `chapter: Title` | numbered chapter card before this sentence ("Part three / Title"). |
| `hook: Title\|kicker` | the opening title on s01. |
| `kw: Word`, `stamp: Text`, `lower: Name\|role`, `quote: text\|who`, `spot: x:.5,y:.4,r:.2\|Label`, `thread: label` | graphics; at most one every ~20 s. |

Writing rules: short spoken sentences (contractions, 6-20 words, a 2-5 word punch after a long one); concrete
actions, not adjectives; run the `humanizer-en-us` rules over the whole script. Every `line:` must be a line a viewer
needs to hear; a line beat every 15-25 s keeps retention (lint W312 fires past 25 s of narration).

Then run `ct script-check script/<name>.txt` (seconds): it predicts the final length from the word count (171 wpm
narrator; cut = narration / 0.786 + 12 s end screen), and flags line cues missing from the transcript, a slow cold
open, AI-tell words, long sentences and a "subscribe" ending.
Done when `ct script-check` prints `verdict: PASS` (predicted >= 10:00) and every chapter has >= 2 `line:` cues.

## 4. Voice + ingest

```
ct voice script/<name>.txt   # ~3 min for a 9-minute voiceover; writes media/vo/vo_<name>.wav + word timings
ct ingest media              # picks up the new voiceover (seconds; the film is cached)
```
Done when `voice:` prints the duration and sentence count, and the count equals your script's sentence count.

## 5. Draft the edit (machine does the rows)

```
ct draft --vo vo_<name> --out <name>.cine --title "<Film> Explained" --kicker "<Film> · <year>" --avoid "<text ranges>"
```
`ct draft` turns the script + cues into a complete, lint-clean `.cine` (hundreds of rows). Its summary line shows the
voice-over share (must end <= 80 %; it aims for <= 78 %). It prints notes: read every one.
- `auto line beat` / `callback line`: it inserted a real film line so the film keeps speaking. Check each one makes
  sense at that point; if it is filler, write your own `line:` cue near there and redraft (`--force`).
- `<sNN> line: ... row skipped` or `no match`: your cued words are not in the transcript; fix them with `ct find`.
Do not hand-write the rows from scratch.

Options: `--depth none|light|full` (3D camera budget; default light), `--shot 3.2` (seconds per picture),
`--end-screen 12` (seconds held at the end for YouTube's end-screen elements; 0 = none).
Music: the draft writes a `score:` header that changes the bed at chapter cards (an arc picked per title, so two
videos do not sound the same). Override any chapter with a `music: <bed>` cue (`ct catalog music`).
The draft writes `vo: vo_<name>` into the header. Keep it: every narration file numbers its sentences from s01, so in
a folder with several voiceovers (long cut, Shorts, older cuts) the header is what tells the engine which one you mean.
Fix problems in the script cue and redraft (`--force`): `ct draft` re-reads the cues from the script, so a cue edit
needs no new voice (seconds once word timings are cached; the first run of a new script takes 1-3 min while it aligns
each film line). Changing a sentence's **words** does need `ct voice` + `ct ingest media` again: the draft says so.

Done when `ct lint <name>.cine` has no errors (warnings are listed; W312 inside a genuinely silent stretch of the
film is acceptable if the notes say no line was found).

## 6. Preview, look, critique, patch (the review loop)

```
ct preview <name>.cine                       # fast low-res render + renders/sheets/*.png
ct critique <name>.cine                      # C1-C4: rhythm, 3D parallax, line timing, music under lines
ct patch <name>.cine <row> "<new row>"       # fix only the rows that are wrong
```
Read every sheet (the images). Look for: wrong scene for the sentence (picture shows something the narration is not
talking about), black or near-black frames, faces cut off, text over faces, two near-identical shots in a row,
burned-in credits, and every `lower:` row: the named person's face must be on screen (fix the cue's `@time`).
Notes that say `word alignment heard '...'`: listen to that row (`ct quote <film> "<words>"` prints the context).
Fix with `ct patch` (one row) or by editing the script cue and redrafting. Re-run preview: unchanged rows are cached.

Done when critique prints no FAIL and you have looked at every sheet.

## 7. Master and gate

```
ct qa <name>.cine --render
```
Renders the master (`renders/<name>.final.mp4`; `edit.cine` renders to `renders/final.mp4`) and runs every gate:
T1 tech (frames, -14 LUFS, true peak, A/V length), C1-C4, P1-P4 (package, step 8). Report in `renders/qa/<name>.json`.

Done when it prints `verdict: PASS`. On FAIL, read only the FAIL lines, fix, and run again.
Then stage it: `ct stage renders/<name>.final.mp4 --to <channel>_READY_TO_UPLOAD/<folder>` (APFS clone, no extra disk;
refused without a fresh PASS). Stage thumbnails and captions the same way.

## 8. Package (title, description, thumbnail)

Read `craft/packaging.md`. Write `renders/yt/<name>.md`:
```
## Title
<Film> Explained: <specific promise>          (45-65 chars, film name first)
## Keyword
<Film>
## Title variants
- <title from a second lens>
- <title from a third lens>
## Description
<2 lines: hook + film name>  ...chapters: paste the output of `ct chapters <name>.cine --opening "<label>"`... rights note,
synthetic-voice disclosure, 2-3 hashtags. No URLs.
## Tags
<comma list>
## Thumbnail
renders/yt/<name>_thumb.jpg     (1280x720, < 2 MB, <= 3 words, never repeats the title)
```
Captions: `ct captions <name>.cine` writes `renders/yt/<name>.en.srt` (narration + film lines not already burned in).
Thumbnail: `ct thumb <film id> --pick <name>.cine --text "<= 3 WORDS" --out renders/yt/<name>_thumb.jpg` scores every
picture the cut shows (readable face via macOS Vision, sharpness, contrast, exposure) and writes the best 3 as
`<name>_thumb_1..3.jpg` (+ `<name>_thumb.jpg` = #1). Look at all three: pick the one whose face belongs to the title's
story (the title says Ben: show Ben), and reject any where the words cover a second face. Keep the other two for
YouTube's Test & Compare (Studio, desktop, up to 3; it picks by watch-time share). `--at <time>` still makes one by hand.
Never gore (YouTube thumbnail policy).
Done when `ct qa` P1-P4 pass. Then **stop and send the owner**: the video path, the package, the QA verdict and the
keyframe sheet. Upload only after the owner says so, and follow QUALITY.md's upload steps (Content ID check before
going public).

## 9. When something breaks

- A gate FAILs and the fix is in the `.cine` or script: fix it there.
- The engine crashes, a gate is clearly wrong, or a feature is missing: do not patch around it. Append to
  `<engine>/docs/REQUESTS.md`: date, project, command, full error, what you expected, the row. Then continue with
  what works.
- Renders are cached by content, so re-running a command is cheap; deleting `.cinetoken/` forces a full re-render
  (slow; only if a cache bug is suspected, and say so in ISSUES.md).

## 10. Shorts (after the long video passes)

Follow `craft/shorts.md`: 2-3 Shorts per long video, each one claim + one line + one payoff, 15-60 s.
Pick a section of the long script with a clear argument and >= 2 film lines (8-12 sentences, e.g. s43-s50), then:
```
ct draft --vo vo_<name> --range s43-s50 --aspect 9:16 --fps 30 --out short_01.cine --title "<hook, <= 5 words>" --avoid "<text ranges>"
ct qa short_01.cine --render         # must PASS (S1-S4, C2-C4); renders/short_01.final.mp4
```
The draft keeps only those sentences (the rest go to `drop:`), cuts every 1.5-3 s, ends on the film line (the loop
point), and the render re-centres each 9:16 shot on the speaker's face (macOS Vision). Look at the frames anyway:
a shot with no face (a back, a hand) keeps the centre crop. Package `renders/yt/short_01.md` (title <= 60 chars,
`#Shorts`, no thumbnail). Upload like step 11 (the file is small: the relay is optional), no end screen.

## 11. Publish (only after the owner's go-ahead in chat, for this video)

Channel facts (2026-12): the owner is signed in to YouTube Studio in the browser. Custom thumbnails need a
phone-verified channel; until the owner verifies, Studio shows a "verify your phone number" dialog: press Cancel,
publish with the auto thumbnail, and tell the owner to upload `renders/yt/<name>_thumb.jpg` later. Never try to verify.

Minimum length for this channel: long videos >= 10:00 (check `ffprobe` duration of the master before uploading).

1. Start the relay (browser extensions cannot hand a 1-2 GB file to a page). Run in the background:
   ```
   ct relay renders/<name>.final.mp4 --thumb renders/yt/<name>_thumb.jpg
   ```
   It prints five JavaScript snippets (`1_arm` ... `5_restore`) and serves the two files on 127.0.0.1 only; it stops
   by itself once both are fetched (or after 15 min). If the first fetch hangs, a macOS firewall prompt for Python is
   waiting for the owner: say so and wait; do not work around it.
2. In the Studio tab: open Create > Upload videos (the upload dialog must be open). Run snippet `1_arm` in the page,
   then **click** the red `CT RELAY` button (a real click; a scripted `window.open` is blocked as a popup).
   Run `2_check`: `got` must equal `want` byte for byte. Then run `3_video`: the upload starts.
3. Details page: title, description (with the chapters), tags from `renders/yt/<name>.md` (type them; tags end with
   a comma). Audience: "No, it's not made for kids". AI disclosure: QUALITY.md section 4 rule 3 (synthetic narrator
   alone = "No", disclosed in the description).
4. Thumbnail (still on Details): run `4_thumb_arm`, click "Upload file" under Thumbnail, then `5_restore`. Phone dialog: see above.
5. Captions: Next to "Video elements" > Add subtitles > Upload file > "With timing" > `renders/yt/<name>.en.srt`
   (a small file: the browser tool's own file upload works). Language: English.
   End screen (same page): Add > the template with one video + subscribe; video = "Best for viewer". The draft left
   the last 12 s calm for it (`end_screen` row); elements must sit inside those 12 s.
6. Next to **Checks**. Wait until the copyright line reads "No issues found" (it starts after SD processing,
   ~3-6 min for 11 minutes). **Any claim or restriction: stop, keep it private, report.** Never re-cut to dodge it.
7. Visibility as the owner said, Publish. Report the URL, the check result, and anything you could not set.
8. Append the result to the project's `HANDOFF.md` or `ISSUES.md` (what failed, with the exact message).

---

## Budget (measured on this machine: Apple Silicon, 16 GB; 11-12 minute cuts)

| step | time |
|---|---|
| `ct voice`, 9-10 min of narration | ~3 min |
| `ct ingest` (film already transcribed) | < 1 s |
| `ct draft`, 100+ sentences | 1-3 min the first time (aligns each film line), seconds after |
| first `ct preview` of a full-length cut | ~8 min (every shot, 3D included); a one-row patch after it ~30 s |
| `ct qa --render`, full-length | 12-19 min (render + every gate); peak memory 2-6 GB |
| `ct qa` again on an existing render | ~1.5 min |
| step 11 publish, 11-min master (1.3 GB) | ~10 min (upload ~3 min, HD processing + copyright check ~6 min) |

Run long commands in the background if your client allows it. `ct` itself runs one heavy job (render, qa, ingest)
per machine and queues the rest ("waiting for another ct job"), and sizes its workers to the free memory, so a
scheduled task and a live session no longer stack renders. Never kill a waiting `ct`; it starts when the slot frees.

Token habits: never paste whole `.cine` files into your context to "check" them (use `ct lint`); read FAIL lines,
not whole reports; one `ct look` / `ct review` image instead of extracting frames or reading videos; patch rows,
do not rewrite files; `/compact` or a new conversation after every 1-2 long videos.
