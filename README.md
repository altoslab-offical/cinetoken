<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.png">
    <img src="brand/logo-light.png" alt="CineToken" height="96">
  </picture>
</p>

# CineToken

[![windows](https://github.com/altoslab-offical/cinetoken/actions/workflows/windows.yml/badge.svg?branch=main)](https://github.com/altoslab-offical/cinetoken/actions/workflows/windows.yml)

English | [中文](README.zh-TW.md)

**Text in, finished video out.** A video editing compiler for AI agents. The agent writes a short shot table (`edit.cine`); a local compiler renders it into a frame-exact video, and a release gate blocks the upload if the result fails its checks.

There is no UI. Claude Code, Antigravity or any MCP-capable agent drives it through the `ct` command or the MCP tools.

- **People**: read on. The packaged download is [release 1.5.0](https://github.com/altoslab-offical/cinetoken/releases/latest); `main` is ahead of it.
- **Agents**: start at [AGENTS.md](AGENTS.md), then [skills/cinetoken-omni/SKILL.md](skills/cinetoken-omni/SKILL.md), a router that loads one mode file per video type.
- **Design and research**: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Install (once)

**Windows 10/11**: double-click `install-windows.cmd` in the folder. To also register Claude Code / Antigravity, run
`.\install-windows.cmd -Agents` in PowerShell. Details and known differences: [docs/WINDOWS.md](docs/WINDOWS.md).

**macOS**:

```bash
uv venv --python 3.12 && uv pip install -e ".[full]"      # full includes stems (demucs + torch, about 1 GB)
.venv/bin/ct setup                 # downloads models (Kokoro voice, Depth-Anything depth), builds the SFX/music library, checks the environment
bash scripts/install-agents.sh     # shows what it would change; add --yes to register with Claude Code and Antigravity
```

macOS needs FFmpeg (`brew install ffmpeg`) and Google Chrome (used to render motion graphics).

## One video, end to end

```bash
ct init ~/videos/ep01 --title "Harry Was Right"      # new project: media/ script/ edit.cine AGENTS.md .mcp.json
ct fetch ia-search "night of the living dead"        # find public-domain sources (with rights records)
ct script-check script/ep01.txt --min 10           # before voicing: estimated length (>= 10 min), hook, quotes, AI-sounding lines
ct voice script/ep01.txt                             # script -> narration + exact timing per sentence (a human recording can be ingested instead)
ct ingest media                                      # scene detection, dialogue transcription, letterbox detection -> manifest.toon
ct look f_notld 1:20:00-1:25:00                      # a contact sheet plus that stretch of dialogue, for picking shots
ct quote f_notld "the cellar is a death trap"        # word-exact quote cut points, ready for the vis column
ct lint edit.cine                                    # one problem per line, each with a suggested fix
ct preview edit.cine                                 # 360p preview + contact sheet; only changed shots re-render
ct critique edit.cine --video renders/x.mp4          # required self-review: narration share, 3D keyframes, line-to-hit timing, leftover score
ct draft --vo vo_x --out x.cine --avoid 0:00-2:17     # full explainer: a whole .cine from script cues (agent steps in docs/ANTIGRAVITY.md)
ct draft --vo vo_x --out short.cine --range s38-s47 --aspect 9:16   # cut a Short from long-form narration (vertical framing follows faces)
ct chapters x.cine                                    # description chapters, generated from the timeline
ct captions x.cine                                    # .srt for upload (timed from the timeline; burned-in lines are not repeated)
ct thumb f_notld --pick x.cine --text "DEATH TRAP." --out renders/yt/x_thumb.jpg   # 3 thumbnail candidates (Vision face scoring)
ct relay renders/x.final.mp4 --thumb renders/yt/x_thumb.jpg   # local relay for uploading large files to Studio (steps in ANTIGRAVITY.md §11)
ct qa edit.cine --render                              # the release gate (definition of done): lint + master + critique + upload pack; upload only on PASS
ct patch edit.cine 12 "s09,f_notld@41:57.2,drift,hard,_,_"
ct render edit.cine --verify --otio                  # 1080p master (-14 LUFS / <= -1 dBTP) + OTIO for Resolve/Premiere
ct learn-style ref1.mp4 ref2.mp4 --name my_rig       # learn pacing, music levels and grade from reference videos -> rig: my_rig
```

## What a shot table looks like

```
title: "Harry Was Right About the Cellar"
rig: essay_noir
fps: 24
guard: strict
bgm: drone_dark|duck=carve
shots[4]{at,vis,cam,cut,mg,sfx}:
  s01:1/2,f_notld@1:32:54.6,push_slow,hard,hook_title:"Harry Was Right|Night of the Living Dead",amb_drone
  s01:2/2,f_notld@1:31:49.2|still,parallax_3d,hard,_,whoosh_fast
  _~1.2,f_notld@1:33:39.97|quote:0.96,static,hard,_,_
  s02,f_notld@43:06.1|still,matte+push_slow,smash,spotlight:"x:.5,y:.36,r:.2|Ben",hit_sub
```

One row per shot. The columns:

- `at`: which narration line the shot follows. `s01:1/2` splits the first sentence in two, and the split lands on a pause between words.
- `vis`: the picture: a source timecode, a still frame, a quote from the film, or a split screen.
- `cam`: camera move: push, pull, pan, depth parallax, matte.
- `cut`: the transition.
- `mg`: motion graphics.
- `sfx`: sound effects.

`ct catalog` lists every code.

## What it does

| Area | Details |
|---|---|
| Editing | Hard, J/L and smash cuts; dissolve, dip, whip, zoom, luma, burn and glitch transitions, all centred on the cut; sentence splits land on pauses between words |
| Picture | Push, pull, pan, tilt, handheld and face-aimed camera moves; Depth-Anything 2.5D parallax; matte mode; automatic 4:3 letterbox removal; split screen; 4 grades plus grain and vignette; learnable rigs |
| Graphics | 11 cards (hook title, chapter, keyword, spotlight, quote, comparison, timeline, swatch, lower third, stamp, end card), rendered frame by frame in Chrome |
| Sound | Voice chain; music ducked in the voice band; 15 kinds of synthesized SFX (CC0), peak-aligned with slight variation; film quotes; room tone; -14 LUFS master |
| Built for agents | One lint problem per line with a fix; `look` contact sheets; `quote` word-exact cut points; 16 MCP tools; segment cache that re-renders only changed shots |
| V2 3D and dialogue | 7 three.js moves on a real Z axis (depth-of-field bokeh, motion blur, fog, evidence-wall red thread, whip fly-through); HTDemucs pulls clean dialogue so the actor says the line, in a setup -> line -> payoff beat with narration. See `docs/V2-STAGE3D-WEAVE.md` |
| v1.4 short-form layer | Hard defects block upload, style only gets suggestions; one heavy job per machine at a time; `ct review` checks a finished video without loading the mp4 into the conversation; speed ramps, freeze frames, meme cards and SFX. See `docs/UPGRADE_v1.4.md` |
| v1.5 benchmarks against top creators | `ct bench` compares an edit with built-in baselines on up to 21 editing metrics (MrBeast long-form and Shorts, streams, film explainers, manhwa, products, game highlights), and `ct qa` B1 gives suggestions; word-by-word captions move off faces; face-aimed camera moves, facecam layout, cuts on the music beat; `ct hype` (highlights), `ct panels` (manhwa panels), `ct cutout` (product cutouts). See `docs/UPGRADE_v1.5.md` |
| 9:16 tracking and captions | Face tracking with a speed limit so the frame never snaps; named word-by-word caption styles; a layout check for overlapping text and the facecam safe area |
| Footage cleanup (optional) | `ct clean` removes burned-in overlays such as logos and watermarks. Only for footage you own or are licensed to edit. Separate install; see [docs/VIDCLEAN.md](docs/VIDCLEAN.md) |
| Handoff | OTIO export (V1 picture, V2 graphics, A1–A4 sound) with frame counts matching the master |

## Honest limits

- **The fair-use guard is editing discipline, not legal advice.**
  - Lint rules E30x keep commentary the main subject and list the numbers a reviewer will ask about (I305).
  - It does not promise to avoid Content ID matches and offers no way around them.
- **Public-domain films get false copyright claims too.** Popular public-domain films often carry false Content ID claims; dispute them with the source URL in `.rights.toon`.
- **YPP reviews the originality of the whole channel.** However well this tool cuts, it does not replace a real argument and a real voice. Kokoro narration is the weakest link; record the same script yourself and `ct ingest` aligns it.
- **Separated dialogue is still the film's audio, and Content ID can still match it.** Dialogue separation is a mixing tool for clearer lines, not a way around matching.
  HTDemucs is labelled MIT, but its weights were trained on research datasets; check before commercial use.
- **Planned codes are substituted, and the substitution is stated.** `rack_focus`, `depth_title` and `char_web` render as stand-ins, and lint gives W199 saying what was used.
- **Benchmark scores measure editing technique, not content.** The built-in baselines are small (1 to 19 videos each; MrBeast: 3 long videos and 4 Shorts) and store numbers only, no video; ideas, shooting and budget are not measured.

## Tests

```bash
.venv/bin/python -m pytest -q                 # everything, including real FFmpeg renders
.venv/bin/python -m pytest -q -m "not slow"   # skips the real renders
```

The suite covers the shot-table parser, timeline, fair-use rules, transitions, camera moves, sound anchors, OTIO, MCP and the release gate.
CI runs it on a clean Windows machine on every push.
