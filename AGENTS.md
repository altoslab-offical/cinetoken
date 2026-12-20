# AGENTS.md — CineToken v1.7 AI Execution Contract

> For Claude Code, Codex, Antigravity, Cursor, or any MCP-compatible coding/video agent.
> **Goal:** Maximum visual/audio quality, minimum token burn, zero guesswork.

## 1. One-time Setup & Health Check

```bash
# 1) Core editor (Python 3.12 + FFmpeg + Chrome)
uv venv --python 3.12 && uv pip install -e ".[full]"
.venv/bin/ct setup

# 2) Invisible-grade watermark removal runtime (isolated venv; keeps torch < 2.9 in core venv)
bash scripts/setup-vidclean.sh

# 3) Verify BOTH engines before starting any job
.venv/bin/ct clean --doctor   # must print ok: True (propainter_ready + lama_ready)
```

- On Windows: run `install-windows.cmd` (`-Agents` registers Claude Code / Antigravity). Override `CINETOKEN_VIDCLEAN_PYTHON` if using a custom venv path.
- Never install `vidclean` AI deps into CineToken's core `.venv` (breaks `torchaudio`/`htdemucs` torch pin).

## 2. Token-Saving Rules (MANDATORY)

Read this before touching any media file. Violating rule #1 burned **383k input tokens/turn** in earlier logs.

1. **NEVER read `.mp4`, `.mov`, `.wav`, or full word-level transcript JSON into context.**
   - Inspect footage via `ct look <id> <start>-<end>` (1 compact contact sheet JPEG + dialogue lines).
   - Inspect finished videos via `ct review <video.mp4>` (text stats + 1 sheet) or `*_verify.jpg`.
   - Read `manifest.toon` ONCE per project (20× smaller than WhisperX JSON).
2. **Load ONLY ONE mode file** from `skills/cinetoken-omni/modes/` — never read all mode files. Read `QUALITY.md` once. Read one craft file (`craft/shorts.md` or `craft/long-form.md`).
3. **Never write raw FFmpeg / Remotion JSX / millisecond JSON.** Write a compact `.cine` shot table (`edit.cine`, ~12–18 tokens/row) and let `ct` compile it.
4. **Patch, never rewrite:** after `ct preview` / `ct qa`, read only `FAIL` lines and the sheet, then `ct patch edit.cine <row> "<new row>"`. Unchanged segments hit content cache.
5. **1 video = 1 clean session.** Context snowballs across turns; reset/compact between videos.
6. **Target budget (2-min video):** ~50k–80k billed tokens (batched/Flash+Pro split) or ~130k–210k standard loop. All heavy media steps (`ct clean`, `ct ingest`, `ct voice`, `ct lint`, `ct render`, `ct qa`) cost **0 LLM tokens**.

## 3. Core Workflows (CLI = MCP)

| Job | Exact command / MCP tool |
|---|---|
| Watermark removal doctor | `ct clean --doctor` |
| Invisible-grade watermark removal | `ct clean input.mp4 --quality invisible --json` (`ct_clean`) |
| Ingest + auto-clean | `ct ingest media --clean` (`ct_ingest`) |
| Find moments in long VOD | `ct hype <id> [--yt <yt_id>]` (`ct_hype`) |
| Inspect visual range | `ct look <id> 1:20:00-1:25:00` (`ct_look`) |
| Exact dialogue cut point | `ct quote <id> "exact line"` (`ct_find exact=true`) |
| Auto-draft `.cine` | `ct draft --vo vo_x --out short.cine --range s1-s10 --aspect 9:16` |
| Validate edit table | `ct lint edit.cine` (`ct_lint`) |
| Preview + contact sheet | `ct preview edit.cine` (`ct_render mode=preview`) |
| Self-critique | `ct critique edit.cine --video renders/x.mp4` (`ct_critique`) |
| Single-row fix | `ct patch edit.cine 12 "<row>"` (`ct_patch`) |
| Publish gate (Definition of Done) | `ct qa edit.cine --render` (`ct_qa render=true`) |
| Zero-copy stage to upload dir | `ct stage renders/x.final.mp4 --to ../READY/` |

Full deep playbook (quality standards, caption presets, tracking reframe, `C6` layout gate, bumper removal, troubleshooting): **[docs/AI_AGENT_GUIDE.md](docs/AI_AGENT_GUIDE.md)**.

## 4. Hardware & Concurrency Guardrails (16 GB Apple Silicon / MPS)

- **NEVER run two PyTorch/MPS GPU jobs concurrently.** `ct clean` automatically acquires `jobs.heavy()` lock and enforces:
  - `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45`
  - `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.25`
- ProPainter clips are automatically chunked (`<= 20` kf / `<= 18` frames outside-in at `<= 384×208` / `<= 384×192` / `<= 384×176`) so peak VRAM stays well under the 16 GB ceiling.
- Keep cached `*_sprites.npz` / `*_traj.npz` in `--work-dir` when iterating on the same raw file.

## 5. Definition of Done (Never Skip)

- **Watermark removal (`ct clean`)**:
  1. JSON reports **`verdict: "PASS"`** — NEVER deliver on `FAIL` or `WARN`. Must satisfy ALL gates:
     - `ffprobe.ok: true` (exact dimensions, audio intact, `dur_diff <= 1.0s`)
     - `corner_hits: 0` (every-frame top L/R corner banner scan)
     - `brand_hits: 0` (`OCR(max_side=1280)` full-video audit)
     - `icon_hits: 0` (3-anchor strict mango emblem detector)
     - `logo_dropouts: 0` (active floating-logo frames must be visibly cleaned)
     - `flicker_pass: true` (`logo_flicker_ratio <= 1.15`, `logo_max_jump_ratio <= 2.2`, `banner_flicker_ratio <= 1.15` — catches 15 Hz stale-frame paste bugs & 2D boiling)
     - `residual_pass: true` (`residual_max <= 0.35`, `residual_p99 < 0.25`)
  2. You **personally open and visually inspect** `*_verify.jpg` AND `*_flicker_strip.jpg` (6 consecutive floating-logo frames) to confirm zero ghosting, zero shimmer/oval flashes, zero missed corner banners, zero untouched animated center bumpers/fade-in dots, and intact hands/heads/subtitles.
  3. On videos with repeating animated bumpers, verify the opening `0–5s` (including fade-in dots & morph swirl shards!) AND every periodic occurrence — never trust a single mid-video spot-check.
- **Edited video (`ct qa --render`)**:
  1. `ct qa` prints `PASS` (including `C6` layout overlap & facecam-top check, loudness `-14 LUFS`, `<= -1 dBTP`).
  2. Visually inspect the `ct review` contact sheet before reporting done or staging.
- **Always inspect cleaned in-scene brand props carefully** (chest-pocket badges, doors, wall signs): `prop_clean.py` uses Apple Vision person/face protection on macOS (`torchvision` LRASPP fallback elsewhere) so overlapping heads/hands stay intact; if an extreme occlusion or 3D shot still leaks, report honestly instead of over-masking actors.
- **Never run `git push` or upload/publish to a user's channel** without explicit approval.
