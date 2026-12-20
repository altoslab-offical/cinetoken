# AGENTS.md — CineToken v1.8 AI Execution Contract

> For Antigravity (primary zero-API workflow), Claude Code, Codex, Cursor, or any MCP-compatible agent.
> **Goal:** 0-leak watermark removal, maximum visual/audio quality, minimum token burn, **zero external API keys required**.

## 1. One-time Setup & Health Check

```bash
# 1) Core editor (Python 3.12 + FFmpeg + Chrome)
uv venv --python 3.12 && uv pip install -e ".[full]"
.venv/bin/ct setup

# 2) Invisible-grade watermark removal runtime (isolated venv; keeps torch < 2.9 in core venv)
bash scripts/setup-vidclean.sh

# 3) Verify BOTH engines before starting any job (no GEMINI_API_KEY needed!)
.venv/bin/ct clean --doctor   # must print ok: True, sam2_ready: True, zero_api_mode: True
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
| Watermark Stage 1 (BT.709 CRF 15 base) | `tools/vidclean/.venv/bin/vidclean clean in.mp4 --out base.mp4 --vlm agent --json` |
| **v3.1 Phase 1**: Export discover sheets | `vidclean plan-sheets base.mp4 --out-dir _work/discover --json` |
| **v3.1 Phase 2**: Non-destructive CRF 10 patches | `vidclean render-patches base.mp4 --plan edit_plan.json --patch-dir _work/patches [--only-shots "a:b"] [--extra-dilate 12] --json` |
| **v3.1 Phase 3**: 1:1 crop-zoom + 1fps audit | `vidclean audit-patches base.mp4 --patch-dir _work/patches --out-dir _work/audit [--only-shots "a:b"] [--skip-full] --fps 1.0 --json` |
| **v3.1 Phase 4**: Single-pass CRF 15 + fidelity gate | `vidclean finalize base.mp4 --patch-dir _work/patches --out final.mp4 --raw-ref in.mp4 --json` |
| Export discover/anchor/audit sheets (v3 compat) | `vidclean sheets work.mp4 --mode discover\|anchors\|audit [--grid] --out-dir <dir> --json` |
| Apply local SAM 2.1 Tiny (MPS) | `vidclean sam2-apply work.mp4 --boxes boxes.json --out work.mp4 [--extra-dilate 12] --hw --json` |
| UI-overlap Nano Banana roundtrip | `vidclean ui-export ...` -> built-in `image-generator` -> `vidclean ui-apply ...` |
| Watermark removal (single-call CLI) | `ct clean input.mp4 --quality invisible --json` (`ct_clean`) |
| Optional headless Gemini API mode | `export GEMINI_API_KEY=...` + `vidclean clean in.mp4 --vlm on --hw --json` |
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

- **Watermark removal v3.1 (Non-Destructive Zero-API SOP — MANDATORY before shipping)**:
  1. **NEVER repeatedly re-encode the full video** (destroys sharpness and drifts BT.709 color). Build `base.mp4` once with exact BT.709 pipes (`scale=flags=accurate_rnd+full_chroma_int` + `setparams=` + `libx264 -crf 15`).
  2. **Plan once**: run `vidclean plan-sheets` -> fan out across 3–4 parallel vision subagents (`Gemini Helium (Medium)`) to produce `edit_plan.json` covering all `sam2` (props), `solid_lama` (swirls/seams/blobs), `bumper_propainter` (periodic bumpers), and `ref_transplant` (`ui_overlap` clean frame or Nano Banana `ref_image` PNG).
  3. **Render disjoint CRF 10 chunks**: run `vidclean render-patches` (supports `--only-shots` for fast single-shot rework). Category precision masks in `sam2_tracker.py` automatically run `multimask_output=True` + bright yellow/green logo core union (prevents dropping half of two-part logos), non-flooding `shirt` anomaly growth (`kf_stride=3`, runaway guard, subtitle protection), `door` strict non-pink warm-tan hand guard, and `wall` 45px warm halo + 24px dark text capture.
  4. **Dual-tier blind audit (ZERO full-video encode)**: run `vidclean audit-patches` -> fan out **ALL Suite A 1:1 native `BEFORE | AFTER` crop-zoom sheets AND Suite B 1fps full-video sheets** across 4 parallel vision subagents. Rework ONLY failing spans via `--only-shots ... --extra-dilate 12` until 0 HIGH defects and 0 visible watermarks/gray tails/face erasures.
  5. **Finalize once + hard fidelity gate**: run `vidclean finalize ... --raw-ref input.mp4`. Must print **`fidelity.passed: true`** (`untouched_tiles_4x4_best60` with `max_lag=1`, `PSNR >= 39 dB`, `SSIM >= 0.975`, `max_bgr_drift <= 3.0`; target `>= 41 dB / >= 0.980 / <= 1.5`) and `ffprobe` must show all 4 BT.709 tags (`bt709/bt709/bt709/tv`).
- **Edited video (`ct qa --render`)**:
  1. `ct qa` prints `PASS` (including `C6` layout overlap & facecam-top check, loudness `-14 LUFS`, `<= -1 dBTP`).
  2. Visually inspect the `ct review` contact sheet before reporting done or staging.
- **Always inspect cleaned in-scene brand props carefully** (chest-pocket badges, doors, wall signs): `prop_clean.py` uses Apple Vision person/face protection on macOS (`torchvision` LRASPP fallback elsewhere) so overlapping heads/hands stay intact; if an extreme occlusion or 3D shot still leaks, report honestly instead of over-masking actors.
- **Never run `git push` or upload/publish to a user's channel** without explicit approval.
