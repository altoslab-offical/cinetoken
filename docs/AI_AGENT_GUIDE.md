# CineToken v1.8 — AI Agent Operational Playbook

> Detailed guide for Antigravity (zero-API native v3 workflow), Claude Code, Codex, Cursor, and MCP agents.
> Start with [../AGENTS.md](../AGENTS.md) for the short contract.

---

## 0. Architecture & Why It Saves 10–20× Tokens

CineToken is a **segment-graph video compiler**, not an FFmpeg/JSX code generator:

- **Input side:** `ct ingest` produces `manifest.toon` (sentence-level IDs + shot tags) — ~20× fewer tokens than word-level WhisperX JSON (`3,578` vs `72,023` tok on a 6.8-min video).
- **Edit side:** agents write a compact `.cine` shot table (`edit.cine`, 6 comma-separated cells per row) — ~18× fewer tokens than explicit timeline JSON (`1,410` vs `25,539` tok on 60 shots).
- **Review side:** agents inspect **one JPEG contact sheet** (`ct look`, `ct review`, `ct clean` `*_verify.jpg`) instead of loading `.mp4` files into context.
- **Cache side:** unchanged `.cine` segments reuse cached renders; `ct clean` caches verified `PASS` outputs by content-hash key (`path + size + mtime_ns + params`).
- **Two-venv isolation:** CineToken's core `.venv` keeps `torch < 2.9` for HTDemucs/`torchaudio`; `tools/vidclean/.venv` runs ProPainter + LaMa MPS inference through `src/cinetoken/clean.py` subprocess JSON bridge + `jobs.heavy()` file lock.

### Measured 2-Minute Video Token Budget

| Workflow | Turns | Billed Tokens (with Prompt Cache) | Approx. Cost (USD / TWD) |
|---|---:|---:|---|
| Ultra-lean batched (script + Flash runner, Pro only for `.cine` + sheet QA) | 2–3 | ~50k – 80k | Flash < $0.01 / Sonnet $0.06–$0.12 |
| Standard auto-edit (`ct draft` + `ct look` + 1 `ct patch` + `ct qa`) | 4–6 | ~130k – 210k | ~$0.25 (~8 TWD blended) |
| Bespoke polish (rewrite + humanizer + multi-pass `ct patch` + thumbnail) | 10–15 | ~400k – 620k | ~$0.35–$2.80 |
| **Anti-pattern** (raw `.mp4` / word-level JSON in context) | many | 3M – 10M+ | $10 – $50+ (**DO NOT DO THIS**) |

**Zero-token local steps:** `ct clean`, `ct ingest`, `ct voice`, `ct lint`, `ct preview`, `ct render`, `ct qa`, `ct stage`.

---

## 1. Environment Setup (macOS Apple Silicon & Windows)

```bash
# Core CineToken (requires FFmpeg + Google Chrome)
uv venv --python 3.12 && uv pip install -e ".[full]"
.venv/bin/ct setup

# Optional: register MCP server + skills with Claude Code / Antigravity
bash scripts/install-agents.sh --yes

# Invisible-grade watermark removal runtime (isolated venv + ~1 GB model weights)
bash scripts/setup-vidclean.sh

# Health check — must print ok: True before running ct clean
.venv/bin/ct clean --doctor
```

Optional overrides:
- `export CINETOKEN_VIDCLEAN_PYTHON=/path/to/vidclean/.venv/bin/python`
- `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45` & `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.25` (set automatically by `src/cinetoken/clean.py` and `vidclean.cli` to prevent 16 GB Apple Silicon wired-memory stalls).

---

## 2. Job A — Invisible-Grade Watermark Removal (`ct clean` / `ct_clean`)

Use this whenever source footage has corner banners, drifting semi-transparent logos, opaque-pill watermarks, or repeating animated center bumpers.

### Commands

```bash
# Standard invisible-grade clean (returns compact JSON + verify sheet)
.venv/bin/ct clean input.mp4 --quality invisible --json

# Explicit output, work dir (caches *_sprites.npz & *_traj.npz), and fast preview clip
.venv/bin/ct clean input.mp4 --work-dir ./_work --start 0 --duration 10 --out smoke.mp4 --json

# Force re-run ignoring PASS cache
.venv/bin/ct clean input.mp4 --quality invisible --force --json

# Integrate directly during project ingest
.venv/bin/ct ingest media --clean
```

MCP equivalent: `ct_clean(video, quality="invisible", mode="auto", rois=..., start=..., duration=..., force=...)`.

### v3.4 Non-Destructive Zero-Trace Workflow (PRIMARY — Zero API, Zero Quality Loss)

> **Full handoff manual, root-cause postmortem, `v3.4` VFX modes, `edit_plan.json` template & troubleshooting tree:** **[VIDCLEAN_HANDOFF_SOP.md](VIDCLEAN_HANDOFF_SOP.md)**.

**New in v3.4 (`upfront_localize.py` + `vfx_clean.py`):**
- `vidclean localize in.mp4 --out-dir _work/loc --json` — single-pass VideoToolbox `360p@30fps` stream (shot cuts, cluster overview `scene_overview.jpg`, parallel Apple Vision ANE normal+mirrored OCR, polarity-invariant gradient-orientation mango matcher). Measured **91.44s** on 9m08s 1080p video with 0 VLM tokens.
- 4 zero-trace restoration modes in `edit_plan.json`:
  - `planar_biharmonic` (`mask_mode: "planar_outlier"`, `outlier_de`, `delta_e_max`, grain transfer, outward-only cosine feather) — flat/gradient doors & dark leaf tips without flat-rectangle seams.
  - `aligned_plate` (ECC homography or `static_shift` + `static_shift_after_frame` + `fill_left_fg`, IQR exposure match, guided-filter matte) — preserves 1px hair/nose touching carved pillar logos.
  - `floating_unblend` (clamped Huber IRLS `T ∈ [0.45, 1.02]`, temporal unoccluded background estimation, `mask_image`, quadratic `fit_trajectory`) — lossless inversion for pure linear translucent logos.
  - `face_donor` (Vision face landmarks with `base_frames` fallback, audio-energy Viterbi DP, 4-level Laplacian blend) — sharp talking mouth/teeth over opaque center bumpers; `bumper.py` raised to `max_side=576` with non-periodic retention.
- Upgraded stride-1 `floating_sweep` (`mask_image`, `fit_trajectory`, `pp_max_side=480..576` safe for 16 GB Apple Silicon MPS). `solid_lama` now defaults `temporal_ema: false` to avoid surface smearing.

Always prefer the v3.2 Patch Layer workflow over repeated in-place re-encodes (repeated `5M` VideoToolbox passes caused `PSNR 17.82 dB / SSIM 0.6938 / -28.5` darkening, whereas v3.1/v3.2 preserves **`PSNR 46.05 dB / SSIM 0.9860 / BGR drift 0.56`** with full `bt709/bt709/bt709/tv` metadata):

1. **Build `base.mp4` once** with exact BT.709 pipes (`scale=flags=accurate_rnd+full_chroma_int` + `setparams=` + `libx264 -crf 15 -preset fast`; `hw` floor `max(12M, 2.5× bitrate)`). In `--vlm agent` mode, heuristic `remove_inscene_props` and secondary `touch_up` are skipped automatically to prevent extra full-video re-encodes, and `clean_bumper_entry_swirls` runs automatically with `max_area_px=95000` face safety:
   ```bash
   tools/vidclean/.venv/bin/vidclean clean input.mp4 --out base.mp4 --vlm agent --json
   ```
2. **Phase 1 — Discover once (`plan-sheets`) + Fail-fast `validate-plan`**:
   ```bash
   tools/vidclean/.venv/bin/vidclean plan-sheets base.mp4 --out-dir _work/discover --json
   tools/vidclean/.venv/bin/vidclean validate-plan base.mp4 --plan edit_plan.json --json
   ```
   Fan out sheets across 3–4 parallel vision subagents (`Gemini Helium (Medium)`) and emit `edit_plan.json` (modes: `sam2`, `solid_lama`, `bumper_propainter`, `ref_transplant` with optional `ref_image` PNG for Nano Banana cleaned UI frames). All 4 modes accept `roi_px`/`rois_px`/`roi_2d`/`rois_2d`/`box_2d`; `validate-plan` catches inverted boxes, bad modes, out-of-range frames, and missing `ref_frame`/`ref_image` before rendering.
3. **Phase 2 — Render disjoint `CRF 10` patch chunks (`render-patches`)**:
   ```bash
   PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.25 \
     tools/vidclean/.venv/bin/vidclean render-patches base.mp4 --plan edit_plan.json --patch-dir _work/patches --json
   ```
   - Merges overlapping shots by `(layer, order)` into single disjoint spans (never double-encodes or touches `base.mp4`).
   - **Incremental `spec_hash` cache + stale-span pruning**: re-running after editing `edit_plan.json` skips unchanged chunks (`spans_cached`), re-renders only modified spans (15–45s), and deletes removed chunks (`spans_pruned`). Pass `--force` to bypass cache.
   - Uses single-pass `iter_frame_spans_exact` (`select=` batches of 20) + `multimask_output=True` + bright yellow/green logo core union + safe non-flooding `shirt` anomaly mask (`kf_stride=3`, runaway area/width cap, subtitle guard) + `door` strict non-pink hand guard + `wall` 45px warm halo & 24px dark text union + automatic `clean_bumper_entry_swirls` (`start+8..start+23`, `max_area_px=95000`).
4. **Phase 3 — Dual-Tier Blind Audit (`audit-patches`, ZERO full encode)**:
   ```bash
   tools/vidclean/.venv/bin/vidclean audit-patches base.mp4 --patch-dir _work/patches --out-dir _work/audit --fps 1.0 --extra-frames "60,120" --json
   ```
   - **0-token `suspicious_frames`**: `audit_manifest.json` flags top yellow+green brand clusters across top corners and mid-frame before you even fan out.
   - **Suite A (`zoom_sheet_*.jpg`)**: 1:1 native-resolution `480×360` `BEFORE | AFTER` crops (3 frames per patched shot) so even 20px gray shirt tails or tiny edge tips are unmistakable.
   - **Suite B (`audit_sheet_*.jpg`)**: full-video 1fps `4×4` contact sheets composited on the fly in bounded `select=` batches (`<= 120` frames per call so long videos never hit `ARG_MAX`).
   - Use `--only-shots "a:b" --skip-full` during targeted rework loops (max 2 rounds).
5. **Phase 4 — Single-Pass Finalize + Fidelity & 30fps Leak Hard Gates (`finalize` + `scan-leaks`)**:
   ```bash
   tools/vidclean/.venv/bin/vidclean finalize base.mp4 --patch-dir _work/patches --out final_clean.mp4 --raw-ref input.mp4 --json
   tools/vidclean/.venv/bin/vidclean scan-leaks final_clean.mp4 --out-dir _work/scan_final --template _work/float_tmpl.png --float-step 6 --float-thresh 0.22 --json
   ```
   - Splices all chunks ONCE via exact BT.709 decode/encode + `libx264 -crf 15 -preset fast` + `-c:a copy` + `+faststart`.
   - Automatically runs `verify_fidelity` (`untouched_tiles_4x4_best60` with `max_lag=1` auto-alignment) and fails non-zero if `PSNR < 39 dB`, `SSIM < 0.975`, or `max_bgr_drift > 3.0`.
   - `scan-leaks` scans **ALL 30fps frames** for yellow+adjacent-green bouncing mangos/doors/tails + dual-polarity floating logo leaks (catches dark-on-dark inverted watermarks missed by single-polarity matching). Inspect `leaks_proof.jpg` before shipping!

### v3 Zero-API Antigravity-Native Workflow (Legacy Compat — No `GEMINI_API_KEY` Required)

Use this recipe whenever a video has in-scene brand props (doors, shirt badges, bokeh wall signs, halos, UI-overlap dialog text) inside Antigravity:

1. **Stage 1 + Stage 2B locally (`--vlm agent`)**:
   ```bash
   tools/vidclean/.venv/bin/vidclean clean input.mp4 --out work.mp4 --vlm agent --hw --json
   ```
   - Removes static corner banners (LaMa + DIS + EMA), floating moving logos (adaptive-stride ProPainter), and periodic center bumpers (`bumper.py` with exit-envelope lock + inner-zone phase-shift `_yg_mask` guard).
   - **Critical safety rule**: NEVER overwrite a wide bumper ROI directly from RAW — only patch strictly inside the calibrated watermark mask so top-left banners and floating logos are never re-injected.
2. **Full-video shot discovery (`sheets --mode discover`)**:
   ```bash
   vidclean sheets work.mp4 --mode discover --out-dir _work/discover --json
   ```
   - Fan out `discover_sheet_*.jpg` across **3–4 parallel vision subagents** (`Gemini Helium (Medium)` / equivalent) with high-recall prompting to flag every shot containing any brand element (even partial, blurred, mirrored, embossed, or peeking behind subtitles/hands).
3. **Gridded anchor boxing (`sheets --mode anchors --grid`)**:
   ```bash
   vidclean sheets work.mp4 --mode anchors --shots "1016:1083,3024:3101" --stride 48 --grid --out-dir _work/anchors --json
   ```
   - Each image carries a cyan `0..1000` normalized ruler grid (step 100). Vision subagents emit `boxes.json`:
     ```json
     {"shots":[{"start":3024,"end":3101,"anchors":[{"frame":3098,"detections":[{"box_2d":[302,430,500,610],"category":"door","has_foreground_hand_or_head":true,"label":"pink door logo"}]}]}]}
     ```
   - Allowed categories: `door`, `shirt`, `wall`, `bumper`, `floating`, `corner`, `ui_overlap`.
   - Always set `has_foreground_hand_or_head: true` when fingers/hand/head/hair touch or overlap the logo (triggers negative SAM 2.1 points + RGB/Hue skin or Apple Vision face protection).
4. **Local SAM 2.1 Tiny (MPS) propagation + LaMa/DIS/EMA (`sam2-apply`)**:
   ```bash
   PYTORCH_ENABLE_MPS_FALLBACK=1 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.25 \
     vidclean sam2-apply work.mp4 --boxes _work/boxes.json --out work.mp4 --work-dir _work --hw --json
   ```
   - Applies category-specific safety margins: `wall` (+40px warm halo arc + `(25,25)` dilate), `shirt` (+`0.35*bh` rightward metallic tail capture + `(19,19)` dilate), `door` (convex hull + `(13,13)` dilate minus hand skin guard).
5. **Plot-critical UI-overlap restoration (`ui-export` / `ui-apply`)**:
   - First check if an unoccluded clean frame exists within the same shot (`[-25, +35]` frames); if so, template-align and feather-blend the clean text directly (zero hallucination!).
   - Otherwise export 16:9 keyframes with `vidclean ui-export`, edit them with Antigravity's built-in `image-generator` (Nano Banana) to erase only the brand watermark while preserving exact CJK/ASCII glyphs, inspect every edited PNG, and splice back with `vidclean ui-apply`.
6. **Mandatory full-video 1fps blind audit (`sheets --mode audit`) & rework loop**:
   ```bash
   vidclean sheets work.mp4 --mode audit --fps 1.0 --extra-frames "117,118,3090,5325,5484,9945" --out-dir _work/audit --json
   ```
   - Fan out ALL `audit_sheet_*.jpg` across **4 parallel vision subagents** without telling them which frames were patched.
   - For ANY remaining defect (even 1 frame), extract gridded anchors, tighten the box, re-run `vidclean sam2-apply --extra-dilate 12`, and re-verify visually until **0 visual defects**.

### Optional Headless Gemini API Mode (`--vlm on`)

For non-Antigravity CI or unattended batch processing:
```bash
uv pip install --python tools/vidclean/.venv/bin/python -e "tools/vidclean[ai,vlm-api]"
export GEMINI_API_KEY="YOUR_KEY"
tools/vidclean/.venv/bin/vidclean clean input.mp4 --vlm on --hw --json
```
Uses `gemini-3.5-flash-lite` ↔ `gemini-3.1-flash-lite` contact-sheet discovery/confirmation + optional Paid-Tier `gemini-nano-banana-3` UI editing.

### What the Base Engine Does Automatically (Stage 1 + Stage 2 + Fallback Stage 3/4)

1. **Stage 1 — Static Top Banners + Adaptive-Stride ProPainter Floating Logo (`tracked_dual.py`):**
   - Calibrates static corner banners (`L/R`), refines floating logo sprites (`*_sprites.npz`, with L/R mirror-symmetry + `convexHull` rim healing to eliminate clipped crescent edges), and tracks trajectory (`*_traj.npz`). Reuses cached `.npz` files across runs in `--work-dir`.
   - **Static corner banners (`LaMa` + DIS flow + EMA):** runs keyframe LaMa (`stride=6` static / `3` motion, cut-aware), fast linear blend when `kf_mad < 2.5`, 0.5× `DISOPTICAL_FLOW_PRESET_FAST` bidirectional warp when moving, and border-gated EMA (`0.82/0.18`) for `<0.85×` flicker.
   - **ALL `quality="invisible"` floating logos (`choose_dual_logo_mode` → `"propainter"`):** routes even semi-transparent logos (`alpha < 0.45`) through **MPS-safe Adaptive-Stride ProPainter + 0.5× DIS bidirectional optical-flow interpolation** (`<= 384×176`, `<= 20` kf/chunk, `raft_iters=4, neighbor_len=8, neighbor_stride=8, ref_stride=12`, `np.isfinite` guard, `torch.mps.empty_cache()`). Eliminates 2D single-frame boiling/shimmer and stale-frame reuse paste bugs permanently. Bridges low-contrast trajectory-present dropouts automatically.
   - **Opaque-pill bevel detection (`dark_in > 0.15`):** expands capsule logos with dark inner borders via `MORPH_CLOSE(19×19)` + hole fill + `dilate(23×23)`.
   - **Outward boundary harmonization (`harmonize_inpaint_patch`) + subtitle protection (`solid_rect=False`):** prevents rectangular seams and keeps dark-outlined dialogue intact.
2. **Stage 2 — Periodic Animated Center Bumpers, Fade-In Dots & Morph Swirls (`bumper.py`):**
   - Fast FFmpeg 2fps scaled scan pipe detects repeating yellow+green center bumpers and filters out stray wall signs via periodic gap clustering (rejects permanent colorbars `>70%` hits).
   - Pads periodic windows (`pre=32f`, `post=16f`) and calibrates cross-occurrence RGB std consensus masks (`std < 22.0`) **PLUS** cross-occurrence warm/yellow/white-swirl diff voting (`>= 60%`, `std < 72.0`) to catch flying fade-in dots and ±0.5f phase-shifted reveal swirl shards.
   - Runs **15fps strided outside-in ProPainter (`<= 18` frames/call at `<= 384×192`)** + 0.5× DIS optical-flow midpoint interpolation, splitting on shot cuts so textures never warp across scenes.
3. **Stage 3 — Shot-Level In-Scene Brand Prop Removal (`prop_clean.py`):**
   - Fast FFmpeg `160×90` shot-cut partitioning (diff + histogram correlation catches zoom-in cuts).
   - Multi-cue discovery on 3+ samples/shot: `OCR(max_side=1280)` (`is_brand` + `is_partial_brand_near_yellow`) + **3-anchor `detect_strict_mango_emblems`** (triangle-in-mango, small leaf+orange+OCR, uniform light-fabric shirt-pocket badge — zero warm-room/foliage FP spam).
   - Keeps small (`<= 2.5%` area) and large (`> 2.5%` area) props in separate tracks (plus a midpoint clothing re-check pass) so shirt badges never get swallowed by wall-sign tracks.
   - **Bidirectional per-shot template tracking** propagates occluded boxes (e.g. hand grabbing doorknob) from adjacent clear frames.
   - **Foreground person/face protection:** macOS Apple Vision `VNGeneratePersonSegmentationRequest` (`Balanced`, Neural Engine accelerated; `torchvision` LRASPP MobileNetV3 fallback on Linux/Windows).
     - Background / object props (wall signs, doors): subtract dilated full person mask (keeps heads, hair, hands, fingers 100% intact).
     - On-clothing props (shirt pocket badges): subtract ONLY detected face rectangles (`VNDetectFaceRectanglesRequest`, avoiding YCrCb skin false positives on warm badges/pink doors!).
     - Always subtracts subtitle protection mask.
   - Cleans ONLY flagged prop shots with adaptive-stride / outside-in ProPainter (`<= 384×208`, `<= 18` kf/chunk).
4. **Stage 4 — Strict Zero-Leak Release Gate (`verify.py`):**
   - `ffprobe` parity (`width/height` exact, audio intact, `dur_diff <= 1.0s`).
   - `corner_banner_audit`: **every-frame** top L/R corner scan (`corner_hits == 0`).
   - `ocr_audit`: `max_side=1280` Apple Vision OCR + 3-anchor `detect_strict_mango_emblems` (`brand_hits == 0`, `icon_hits == 0`).
   - `residual_report`: raw vs clean Sobel correlation along trajectory (`residual_p99 < 0.25`, `residual_max <= 0.35`).
   - `flicker_and_dropout_audit`: dense consecutive 24f bursts checking `logo_flicker_ratio <= 1.15`, `logo_max_jump_ratio <= 2.2` (immediately fails on 15 Hz stale-frame oval pastes!), `banner_flicker_ratio <= 1.15`, and `logo_dropouts == 0` (excluding raw bumper explosions).
   - Saves compact `*_verify.jpg` (`RAW | CLEAN | DIFF ×4`) + `*_flicker_strip.jpg` (6 consecutive floating-logo frames).

### Mandatory Verification Before Delivering Any Cleaned Video

1. Check JSON output — **NEVER ship unless `verdict == "PASS"`**:
   - `verdict == "PASS"`
   - `metrics.ffprobe.ok == true`
   - `metrics.corner_hits == 0`
   - `metrics.brand_hits == 0`
   - `metrics.icon_hits == 0`
   - `metrics.logo_dropouts == 0`
   - `metrics.flicker_pass == true` (`logo_flicker_ratio <= 1.15`, `logo_max_jump_ratio <= 2.2`, `banner_flicker_ratio <= 1.15`)
   - `metrics.residual_pass == true`
2. **Smoke-test first on new watermark layouts:** run `--start 0 --duration 6`, open `*_verify.jpg` and `*_flicker_strip.jpg`, verify quality, then run the full file.
3. **Full-video eye check:** inspect `*_verify.jpg`, `*_flicker_strip.jpg`, opening frames (`0–5s` including fade-in dots & morph swirls), every periodic bumper, and any cleaned prop shots (shirts, doors, wall signs). Never declare spotless from a single mid-video frame!
4. **Honest boundary on extreme occlusions:** if a brand logo is heavily occluded/blurred or fused into complex motion where automated checks still flag `FAIL`, report the exact frames transparently instead of delivering a defective video or over-masking actors.

---

## 3. Job B — 9:16 Viral Shorts / TikTok / Reels (`shortform-viral`)

Read `skills/cinetoken-omni/modes/05-shortform-viral.md` and `skills/cinetoken-omni/craft/shorts.md`.

```bash
# 1) Create project & ingest (add --clean if raw footage has watermarks)
ct init ~/videos/short01 --title "Demo Short"
cd ~/videos/short01
ct ingest media --clean

# 2) Find high-replay / high-reaction moments (compact 12-line output)
ct hype <media_id> [--yt <youtube_id>]

# 3) Auto-draft a 9:16 .cine cut (or write edit.cine directly)
ct draft --vo vo_x --out short.cine --range s38-s47 --aspect 9:16

# 4) Lint (0 errors, resolve W114/W116/W117) -> Preview -> Look at sheet -> Patch
ct lint short.cine
ct preview short.cine
ct patch short.cine 4 "s40,f_x@12:34.2,punch_115,hard,_,whoosh_fast"

# 5) Mandatory publish gate + zero-copy APFS staging
ct qa short.cine --render
ct review renders/short.final.mp4
ct stage renders/short.final.mp4 --to ../READY_TO_UPLOAD/
```

### CineToken v1.7 Short-Form Upgrades

- **Smooth 9:16 subject-following auto-reframe:** multi-sample outlier-filtered tracking (`Layer.track_x`) with velocity clamp (`<= 0.22/s`) rendered via 2× `yuv444p` `exact=1` sub-pixel crop — eliminates horizontal jitter.
- **Named word-by-word caption presets:** set `burn_subs:` header in `.cine` to one of:
  - `pop` (default energetic punch)
  - `pop:bold` (heavy outline, high retention on busy backgrounds)
  - `pop:clean` (minimal crisp sans)
  - `pop:neon` (high-contrast gaming/night clips)
  - `pop:cinema` (editorial film-essay feel)
  - `tag` / `zh` (label / CJK modes)
- **`C6` zero-ms layout QA gate:** `ct qa` mathematically verifies graphics, captions, and facecam-top safe zones never overlap before spending render time.
- **Anti-repetition look rotation:** non-facecam accent grades rotate automatically across batch builds without corrupting facecam skin tones.

---

## 4. Job C — Long-Form Film Essay / Recap (`cinema-essay` / `movie-recap`)

Read `skills/cinetoken-omni/modes/01-cinema-essay.md` (or `07-movie-recap.md`) + `craft/long-form.md` + `craft/packaging.md`.

```bash
ct init ~/videos/ep01 --title "Why The Ending Works"
cd ~/videos/ep01
ct script-check script/ep01.txt --min 10
ct voice script/ep01.txt          # or record real human VO and run ct ingest
ct ingest media
ct look f_movie 1:20:00-1:25:00   # 1 contact sheet + dialogue
ct quote f_movie "exact spoken line"
ct draft --vo vo_ep01 --out edit.cine
ct lint edit.cine
ct preview edit.cine
ct critique edit.cine --video renders/preview.mp4
ct qa edit.cine --render          # renders 1080p master (-14 LUFS, <= -1 dBTP) + gates
ct chapters edit.cine             # YouTube description timestamps
ct captions edit.cine             # upload .srt
ct thumb f_movie --pick edit.cine --text "DEATH TRAP." --out renders/yt/thumb.jpg
ct stage renders/final.mp4 --to ../READY_TO_UPLOAD/
```

---

## 5. Complete CLI ↔ MCP Tool Map

| Capability | CLI | MCP Tool |
|---|---|---|
| Watermark removal | `ct clean <video> [--quality invisible\|fast] [--doctor] [--json]` | `ct_clean` |
| Media ingest | `ct ingest <dir> [--clean]` | `ct_ingest` |
| Contact sheet + dialogue | `ct look <id> <start>-<end>` | `ct_look` |
| Review rendered video | `ct review <video>` | `ct_review` |
| Benchmark vs top creators | `ct bench <video> --vs mrbeast_shorts` | `ct_bench` |
| Top moments of VOD | `ct hype <id> [--yt <yt_id>]` | `ct_hype` |
| Dialogue search / exact quote | `ct find <id> "..."` / `ct quote <id> "..."` | `ct_find` (`exact=true`) |
| Voiceover generation | `ct voice script/x.txt` | `ct_voice` |
| Catalog of valid codes | `ct catalog [cat]` | `ct_catalog` |
| Lint `.cine` | `ct lint edit.cine` | `ct_lint` |
| Preview / master / OTIO | `ct preview` / `ct render` / `ct export` | `ct_render` |
| Self-review critique | `ct critique edit.cine --video <mp4>` | `ct_critique` |
| Patch one shot row | `ct patch edit.cine <row> "<cells>"` | `ct_patch` |
| Publish QA gate | `ct qa edit.cine --render` | `ct_qa` |
| Zero-copy stage | `ct stage renders/x.final.mp4 --to ../READY/` | (CLI) |

---

## 6. Troubleshooting Matrix

| Symptom | Cause | Fix |
|---|---|---|
| `MPS backend out of memory` on Mac 16 GB | Two GPU jobs running OR ProPainter chunk too large | Kill concurrent Python/MPS jobs; verify `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45`; `bumper.py` automatically chunks `<= 24` frames at `<= 624×272`. |
| `ct clean --doctor` says `ok: False` | `tools/vidclean/.venv` missing or weights not downloaded | Run `bash scripts/setup-vidclean.sh`, or set `CINETOKEN_VIDCLEAN_PYTHON`. |
| `ffprobe` duration mismatch `~0.6s` | VFR source video packet duration rounding | Handled automatically (`dur_diff <= 1.0s` parity tolerance). Verify audio sync in `*_verify.jpg`. |
| Gray outline around opaque pill logo | Bevel border missed by alpha threshold | Handled by `dark_in > 0.15` pill detection (`MORPH_CLOSE(19×19)` + hole fill + `dilate(23×23)`). Ensure `quality="invisible"`. |
| Rectangular seam / color flicker on cleaned logo | Patch brightness differs from neighbors | Handled by `harmonize_inpaint_patch` outer ring (`m_d27 & ~m_d7`) + Gaussian feathering. |
| Repeating 2–3s yellow/green logo mid-video | Injected animated center bumper (not tracked corner logo) | Handled automatically by `vidclean/bumper.py` in `quality="invisible"` full-file runs. Double-check `f=0..150` opening! |
| Corner banner skipped when subtitle overlaps corner | OCR title box overlapped banner ROI | Use `build_dark_outline_protect_mask(..., solid_rect=False)` subtracting only dark-outlined white glyphs while zeroing yellow/green logo pixels. |
| Actor's shirt/wall still shows brand text | Heuristic OCR/HSV missed blurred/mirrored/tiny badge | Use the v3 Zero-API workflow: `vidclean sheets --mode discover` -> Helium scan -> `--mode anchors --grid` -> `vidclean sam2-apply`. |
| `ui_overlap` text blurred after bumper removal | Bumper overlapped plot-critical hologram/dialog UI | Do NOT exempt white pixels inside the bumper mask; align a clean unoccluded same-shot frame OR use `vidclean ui-export` + Nano Banana `image-generator` + `vidclean ui-apply`. |
| Top-left banner reappeared inside bumper window | Wide bumper ROI overwritten from RAW | Never copy RAW over a wide ROI; patch strictly inside the calibrated watermark mask. |
| `torch` / `torchaudio` conflict after pip install | Installed `vidclean` deps into main CineToken `.venv` | Keep `vidclean` strictly in `tools/vidclean/.venv` via `scripts/setup-vidclean.sh`. |
