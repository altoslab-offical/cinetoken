# Mode 02: ai-gen-studio (generate, cut, then upscale)

Status: **planned; the codes below are not in the parser yet (lint E001) (M5)**. Today: generated clips can be dropped in `media/broll` and cut like any footage.

## Planned pipeline (`ct gen-cut`)
1. `gen_assets[N]{id,prompt,motion,continuity_ref}` table in `edit.cine`; a backend adapter (Veo, Kling, Runway,
   ComfyUI, any CLI) renders 360p/540p proxies, chaining `first_frame`/`last_frame` for continuity.
2. `glitch_trim: auto`: drop the tail where Laplacian sharpness falls or optical flow tears (typically the last 0.5–1.2 s).
3. Cut and lint on proxies.
4. Upscale only the frame ranges the final timeline uses (Real-ESRGAN / Video2X, local or remote), swap them in, re-mux.
- critique G1: no kept frame inside a detected glitch tail; only used ranges went to the upscaler.
- Backend credentials stay in the user's environment; never write keys into `.cine` files or logs.
