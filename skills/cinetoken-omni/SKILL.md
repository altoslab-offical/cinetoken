---
name: cinetoken-omni
description: Edit any video with the CineToken engine by writing a compact .cine shot table (CineDSL) and compiling it with ct (CLI) or ct_* MCP tools. Covers film essays, Shorts/TikTok/Reels, streamer/variety highlights, esports/sports highlights, AI-generated footage and explainers/vlogs. Use whenever cutting, editing, reframing or publishing video.
allowed-tools: Read Write Edit Bash
---

# CineToken Omni (hub)

You never write FFmpeg, JSX or millisecond JSON. You write one small text file, `edit.cine`;
the compiler renders frame-exact video. `ct lint` enforces every rule, so when unsure, lint.

## Token budget: load exactly one mode file

1. Decide the mode from the task (table below). Read **only** `modes/<that file>`. Never read all of them.
2. Read `QUALITY.md` once: it defines done (`ct qa` PASS), the human-eye pass and the upload steps.
3. Read **one** craft file when you write or fix a cut: `craft/long-form.md` (16:9 essays) or `craft/shorts.md` (9:16); `craft/packaging.md` before writing the title, thumbnail and description.
4. Read the project's `manifest.toon` once. Use `ct look` (one contact-sheet image) instead of extracting frames, and `ct review <video>` to look at any
   finished video. Never read a media file (.mp4/.mov/.wav) into the conversation.
5. After a render, read only FAIL lines and the sheets, then `ct patch` only the bad rows. Unchanged rows come from cache.

| task | `mode:` | file | status |
|---|---|---|---|
| film / series analysis, ending explained | `cinema-essay` (default) | `modes/01-cinema-essay.md` | ready |
| 9:16 Shorts / TikTok / Reels / Douyin, incl. cutdowns of a long video | `shortform-viral` | `modes/05-shortform-viral.md` | ready |
| streamer VOD / VTuber / variety-show highlights | `variety-streamer` | `modes/03-variety-streamer.md` | ready |
| esports / sports / music-sync montage | `highlight-edit` | `modes/04-highlight-edit.md` | ready |
| fast movie / series plot recap | `movie-recap` | `modes/07-movie-recap.md` | ready |
| manhwa / webtoon / manga recap from panels | `manhwa-recap` | `modes/08-manhwa-recap.md` | ready |
| Amazon / TikTok Shop product video (affiliate) | `affiliate-product` | `modes/09-affiliate-product.md` | ready |
| AI-generated footage: prompt -> proxy -> trim -> upscale | `ai-gen-studio` | `modes/02-ai-gen-studio.md` | planned |
| finance/tech explainer, POV vlog, podcast mascot stage | `explainer-vlog` | `modes/06-explainer-vlog.md` | planned |

**Status means what it says.** A code marked `plan` in `ct catalog` is accepted and *substituted* (lint W199 names what
rendered instead). Vocabulary that a planned mode file lists but the catalog lacks is rejected (E001): do not write it.
Never tell the user a planned effect was rendered. `ct catalog <cat>` is the source of truth.

## Tools (CLI and MCP are the same engine)

| step | CLI | MCP |
|---|---|---|
| new project | `ct init <dir>` | (CLI) |
| analyse media | `ct ingest media [--clean]` | `ct_ingest` |
| remove watermarks (Video 12 v3 invisible-grade ProPainter/LaMa + boundary harmonization + OCR/residual QA) | `ct clean video.mp4 [--quality invisible\|fast] [--json] [--doctor]` | `ct_clean` |
| contact sheet + dialogue of a range | `ct look f_x 1:20:00-1:25:00` | `ct_look` |
| look at any finished video (text + 1 sheet) | `ct review renders/x.mp4` | `ct_review` |
| score a video's edit grammar vs top creators | `ct bench renders/x.mp4 --vs mrbeast_shorts` (`--save NAME` makes a profile from reference videos) | `ct_bench` |
| top moments of a long VOD / podcast (12 lines, not the whole transcript) | `ct hype vod_id` | `ct_hype` |
| webtoon strip -> panel images | `ct panels chapter.png` | (CLI) |
| product image -> cut-out + clean card | `ct cutout item.jpg --size 1080x1920` | (CLI) |
| find a line / word-exact cut | `ct find f_x "death trap"` / `ct quote f_x "..."` | `ct_find` (`exact=true`) |
| script check before voicing (length, cold open, cues, AI tells) | `ct script-check script/x.txt --min 10` | (CLI) |
| narration from a script | `ct voice script/x.txt` | `ct_voice` |
| full-length draft (score arc, end screen) / Short from a range | `ct draft --vo vo_x --out x.cine` / `--range s38-s47 --aspect 9:16` | (CLI) |
| codes and their status | `ct catalog cam` | `ct_catalog` |
| check | `ct lint edit.cine` | `ct_lint` |
| preview + sheets | `ct preview edit.cine` | `ct_render mode=preview` |
| **mandatory self-review** | `ct critique edit.cine --video renders/x.mp4` | `ct_critique` |
| fix one row | `ct patch edit.cine 12 "<row>"` | `ct_patch` |
| master (-14 LUFS, <= -1 dBTP) | `ct render edit.cine --verify` | `ct_render mode=final` |
| **publish gate (definition of done)** | `ct qa edit.cine --render` | `ct_qa render=true` |
| chapter lines for the description | `ct chapters edit.cine` | (CLI) |
| thumbnail (frame + <= 3 words) | `ct thumb f_x --at 1:27:53 --text "DEATH TRAP."` | (CLI) |
| 3 thumbnail candidates from the cut (faces, Test & Compare) | `ct thumb f_x --pick x.cine --text "DEATH TRAP." --out renders/yt/x_thumb.jpg` | (CLI) |
| captions (.srt for upload) | `ct captions x.cine` | (CLI) |
| upload files > 10 MB to Studio | `ct relay renders/x.final.mp4 --thumb renders/yt/x_thumb.jpg` | (CLI) |
| timeline for Resolve/Premiere | `ct export edit.cine` | `ct_render mode=otio` |
| stage to `*_READY_TO_UPLOAD/` (zero-copy APFS CoW; video only after `ct qa` PASS, writes `<video>.qa.json` for the upload scripts) | `ct stage renders/<name>.final.mp4 --to ../X_READY_TO_UPLOAD/ [--move]` | (CLI) |
| hold a cut to the owner-approved standard | header `gold: shade_on`; `ct gold <cut> --check shade_on` | `ct_qa` (G1) |
| hold a cut to top creators (advice, never blocks) | header `bench: mrbeast_shorts` (or mrbeast_long, ref_streamer, ref_recap, ref_manhwa, ref_product) | `ct_qa` (B1) |

Never report a video as done, or upload it, while `ct qa` says FAIL; look at the keyframe sheet yourself.
Each edit renders to its own file: `edit.cine` -> `renders/final.mp4`, `short_01.cine` -> `renders/short_01.final.mp4`.
整理 `renders/*.final.mp4` 至 `*_READY_TO_UPLOAD/` 時**嚴禁使用一般 `cp` 或 `shutil.copy2`**，一律使用 `ct stage`（macOS APFS `cp -c` CoW clone）或 `mv` 避免重複佔用磁碟。

## CineDSL core (shared by every mode)

```
title: "..."
mode: cinema-essay        # picks the rule set lint and critique apply
rig: essay_noir           # look + pacing preset (ct catalog rig)
aspect: 16:9              # 16:9 | 9:16 | 1:1 | 4:5
fps: 24
guard: strict             # fair-use discipline for third-party footage: strict | rights | off
bgm: drone_dark|duck=carve
shots[N]{at,vis,cam,cut,mg,sfx}:
  s01,f_x@1:23:45.5,push_slow,hard,hook_title:"Title|kicker",whoosh_fast
```

- One row per shot, six cells, comma-separated; quote a cell that contains commas. Aim for 12–18 tokens a row.
- Column aliases: `audio`=`at`, `cam_3d`=`cam`, `mg_3d`/`fx_mg`=`mg`. `_` or `-` is an empty cell.
- **at** (the audio is the clock): a narration sentence `s05`, a range `s05-s07`, a part `s05:2/3`,
  a silent gap `_~1.8`, or a film line beat `@f_x@44:02~3.5`. Every sentence is used once or listed in `drop[N]: ...`.
- **vis**: `id@tc`, `id@tc|still`, `a|still+b` (split), `black`, `paper`, `line` (the line beat's own picture).
- **cam**: one move plus `+modifiers`. **cut**: how the shot comes in (`hard`, `j0.3`, `smash`, transitions).
- **mg**: one 2D graphic, then any 3D graphics joined with `+`. **sfx**: stack with `+`, anchor `@cut|@mid|@end`.

## Shared rules

- Third-party footage: commentary carries the video. Never add Content ID evasion (mirroring, pitch-shifting
  someone else's audio, crop games), and never call guard rules legal advice.
- Publishing: write title, description and thumbnail text with `contrarian-angle-lab`, then run `humanizer-en-us`.
  Uploading or publishing on the user's channel needs their explicit go-ahead.
- Real human narration beats synthetic voice for YPP; say so when the user is choosing.
- Channel production (any agent): follow `docs/ANTIGRAVITY.md` "Hard rules" and "Quality system": every edit names
  its channel's `gold:` profile, pictures are chosen per sentence (`ct look` / `ct find` cues, `ct draft`), never by a
  builder's rotation; W114/W116/W117 are zero before a render; video reaches an upload folder only via `ct stage`
  after `ct qa` PASS. Engine wishes go to `docs/REQUESTS.md`.

## Picking moments (measured 2026-12-16)
Use `ct hype <media> --yt <id>` first. Evidence order: viewers' replay curve, then laughter, then shouting. Loudness, speech rate and words like "bro" or "no way" do not predict what people replay. On the 24 Ray videos it was tuned on: 42 % hits, old score 30 %, guessing 17 %. On 17 videos of other streamers it had never seen: 29 %, guessing 15 %. So treat the list as a map and look at each moment. Each line shows why: `[replays top 4%, laugh 0.31]`. A new upload has no curve yet, so run it again after some days before cutting a long video. Read the transcript around each pick for a setup and a payoff before you cut; the score finds the spot, not the story. After changing the scorer run `scripts/pickbench.py`.

## How hired editors of famous streamers cut (measured 2026-12-16)
  - `burn_subs: pop|pop:bold|pop:clean|pop:neon|pop:cinema|tag|zh` (named word-by-word presets; 9:16 smooth subject-following auto-reframe; `C6` layout overlap gate).
- Long cuts: read the `clipcraft` skill's `references/moves.md` and `references/evidence.md` (17 finished videos taken apart). Short version: open on the most striking picture with a voice on it and one line that says where we are (if one picture only, <= 9 s); play a later scene before the title; first minute at least 1.2 times as dense; go between whole picture, face and detail; in long edits caption chosen lines only, in 2 to 4 minute highlights for strangers write out most speech (blind tests), one colour per speaker; the title card says what the video is about, not only the time jump; label skipped time; two to five faces after a payoff; first payoff by 65 %; end on a finished sentence; fix the top 3 issues in one pass.
