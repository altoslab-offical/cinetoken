# AGENTS.md — CineToken v1.8.2 + vidclean V5.4d AI Execution Contract

> **First read:** [AI_ONBOARDING.md](AI_ONBOARDING.md) (complete architecture logic, setup, workflow, and Astra 6.3 pitfalls).
> For Antigravity (primary zero-API workflow), Claude Code, Codex, Cursor, or any MCP-compatible agent.
> **Goal:** 0-leak watermark removal, maximum visual/audio quality, bit-exact audio, minimum token burn, **zero external API keys required**.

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
| **V5.4d Default Entry** (lossless `FFV1 bgr0` + color-exact pipe + single GPU lock) | `bash scripts/run-vidclean-v5.sh in.mp4 out.mp4 _work/job [--plan shots.json]` |
| **V5.4d Batch Mode** | `bash scripts/run-vidclean-v4.sh --dir raw_dir out_dir _work/batch` |
| **V5.4d Shot-level Repair** (same-shot keyframes/donors) | `vidclean shot-plan in.mp4 --plan shots.json --out out.mp4 --work-dir _work/fix` |
| **V5.4d Grid Texture Audit** | `vidclean audit-encoded out.mp4 --step 3 --report _work/grid.json` |
| **V5.4d Mandatory Delivery Gate (fail-closed)** | `vidclean verify-delivery src.mp4 out.mp4 --plan shots.json --out-dir _work/qa --ocr-step 3 --json` |
| Watermark Stage 1 (BT.709 CRF 15 base, v3.4 compat) | `tools/vidclean/.venv/bin/vidclean clean in.mp4 --out base.mp4 --vlm agent --json` |
| **v3.4 Phase 0.5**: 1-pass upfront localization (360p@30fps VT + ANE OCR + shape matcher) | `vidclean localize in.mp4 --out-dir _work/loc [--template mango.png] --json` |
| **v3.4 Phase 1**: Export discover sheets | `vidclean plan-sheets base.mp4 --out-dir _work/discover --json` |
| **v3.4 Pre-flight**: Validate `edit_plan.json` | `vidclean validate-plan base.mp4 --plan edit_plan.json --json` |
| **v3.4 Phase 2**: Incremental CRF 10 patches (`planar_biharmonic`, `aligned_plate`, `floating_unblend`, `face_donor`, stride-1 `floating_sweep`) | `vidclean render-patches base.mp4 --plan edit_plan.json --patch-dir _work/patches [--only-shots "a:b"] [--force] --json` |
| **v3.4 Phase 3**: 1:1 crop-zoom + 1fps + `suspicious_frames` | `vidclean audit-patches base.mp4 --patch-dir _work/patches --out-dir _work/audit [--only-shots "a:b"] [--extra-frames "60,120"] [--skip-full] --fps 1.0 --json` |
| **v3.4 Phase 4**: Single-pass CRF 15 + fidelity gate | `vidclean finalize base.mp4 --patch-dir _work/patches --out final.mp4 --raw-ref in.mp4 --json` |
| **v3.4 Mandatory Gate**: 30fps every-frame + bipolar floating leak scan | `vidclean scan-leaks final.mp4 --out-dir _work/scan_final [--template float_tmpl.png] --json` |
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

Full deep playbook: **[docs/VIDCLEAN_HANDOFF_SOP.md](docs/VIDCLEAN_HANDOFF_SOP.md)** (交接防呆與高速修正 SOP 必讀) | **[docs/AI_AGENT_GUIDE.md](docs/AI_AGENT_GUIDE.md)** (剪輯、字幕、追蹤、排錯).

## 4. Hardware & Concurrency Guardrails (16 GB Apple Silicon / MPS)

- **NEVER run two PyTorch/MPS GPU jobs concurrently.** `ct clean` automatically acquires `jobs.heavy()` lock and enforces:
  - `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45`
  - `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.25`
- ProPainter clips are automatically chunked (`<= 20` kf / `<= 18` frames outside-in at `<= 384×208` / `<= 384×192` / `<= 384×176`) so peak VRAM stays well under the 16 GB ceiling.
- Keep cached `*_sprites.npz` / `*_traj.npz` in `--work-dir` when iterating on the same raw file.

## 5. Definition of Done (Never Skip)

- **Watermark removal V5.4d (Astra 6.3 Hardened Delivery Gate — see [AI_ONBOARDING.md](AI_ONBOARDING.md) & [docs/VIDCLEAN_HANDOFF_SOP.md](docs/VIDCLEAN_HANDOFF_SOP.md))**:
  1. **Use `run-vidclean-v5.sh` / `vidclean.v4.io` color-exact pipes** (lossless `FFV1 bgr0` intermediates + single `libx264 CRF 16` encode). Never use `cv2.VideoCapture` for color-tagged sources (`smpte170m` double-shift) and never claim 4/4 `bt709` when source tags are `unknown`.
  2. **MUST pass `vidclean verify-delivery <src.mp4> <candidate.mp4> --plan <shots.json> --out-dir <qa_dir> --ocr-step 3 --json` with exit code `0`** (fail-closed):
     - Full **64-char ADTS audio SHA-256** exact match (`delivery.verify_audio_exact()`).
     - **Apple Vision OCR positive control** (`"TEST 2026 HELLO"`) must pass before forward/flipped OCR runs (prevents silent `[]` false PASS in restricted sandboxes).
     - **`delivery.audit_temporal_seams()`**: zero unexpected boundary jumps (`start-1->start`, `end->end+1`) and zero 3-frame ping-pong flicker reversals.
     - **TRUE 1:1 native strips** (`delivery.export_native_1to1_strip()`, zero `cv2.resize`) + exact `bytes / mib / decimal_mb`.
  3. **Do NOT trust `untouched_psnr` alone** (best 9/16 tiles can mask a wiped hand/face). Visually inspect ALL TRUE 1:1 strips + actual `.mp4` playback (hands, faces, eyeglass frames, subtitles, neon backgrounds, corners). When republishing Releases, delete superseded rejected assets.
- **Watermark removal v3.4 (Patch Layer workflow when doing complex multi-logo rework)**:
  1. **NEVER repeatedly re-encode the full video** (destroys sharpness and drifts BT.709 color). Build `base.mp4` once with exact BT.709 pipes (`scale=flags=accurate_rnd+full_chroma_int` + `setparams=` + `libx264 -crf 15`). `--vlm agent` automatically skips heuristic `remove_inscene_props` and secondary `touch_up` to protect `base.mp4`.
  2. **Plan once + `validate-plan`**: run `vidclean plan-sheets` -> fan out across 3–4 parallel vision subagents (`Gemini Helium (Medium)`) to produce `edit_plan.json` (ALL 4 modes accept `roi_px`/`roi_2d`/`box_2d`) -> MUST pass `vidclean validate-plan` (`ok: true`) before rendering.
  3. **Render disjoint CRF 10 chunks with `spec_hash` incremental cache**: run `vidclean render-patches` (unchanged spans hit cache, deleted spans auto-prune, rework completes in 15–45s per batch; `clean_bumper_entry_swirls` runs automatically with `max_area_px=95000` face safety).
  4. **Dual-tier blind audit (ZERO full-video encode)**: run `vidclean audit-patches` -> check `suspicious_frames` first, then fan out **ALL Suite A 1:1 native `BEFORE | AFTER` crop-zoom sheets AND Suite B 1fps full-video sheets** across 4 parallel vision subagents. Batch-fix failing spans in `edit_plan.json` and re-run `render-patches` + `audit-patches --only-shots ... --skip-full` (max 2 rounds).
  5. **Finalize once + hard fidelity, 30fps leak & video-native QA gates**: run `vidclean finalize ... --raw-ref input.mp4` (`fidelity.passed: true`, `PSNR >= 39 dB`, `SSIM >= 0.975`, `max_bgr_drift <= 3.0`, 4/4 color tags) AND **`vidclean scan-leaks final.mp4 --out-dir _work/scan_final [--template float_tmpl.png]`** (all-frame yellow+green, dual-polarity floating logo, plus v3.4.3 `flicker_spans` & `yellow_popin_spans` with `k=1,2`). For `黄果漫剧` dark-capsule floating pills, `vidclean clean` auto-routes to `engines/pill_dual.py` (`stride=1` avoided / shot-donor + adaptive-keyframe LaMa, `-fps_mode passthrough` frame alignment, subtitle protection). Always verify rendered `.mp4` clips directly in motion (opening, banner switches, subtitle crossings, tail; `0.4×` slow-mo reel) — optionally paired with `gemini-api decide -m gemini-decision-2` 15s clip sweeps (`$0.10/1M input`, `0 output tokens`, requires `gemini-api auth login`). `ct clean --doctor` enforces `ffmpeg_ready` + `sam2_ready`.
- **Edited video (`ct qa --render`)**:
  1. `ct qa` prints `PASS` (including `C6` layout overlap & facecam-top check, loudness `-14 LUFS`, `<= -1 dBTP`).
  2. Visually inspect the `ct review` contact sheet before reporting done or staging.
- **Always inspect cleaned in-scene brand props carefully** (chest-pocket badges, doors, wall signs): `prop_clean.py` uses Apple Vision person/face protection on macOS (`torchvision` LRASPP fallback elsewhere) so overlapping heads/hands stay intact; if an extreme occlusion or 3D shot still leaks, report honestly instead of over-masking actors.
- **Never run `git push` or upload/publish to a user's channel** without explicit approval.
