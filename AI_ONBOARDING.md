# AI Onboarding & Handoff Guide — CineToken + vidclean V5.4d

> **給接手方 AI Agent（Antigravity / Claude Code / Codex / Cursor）的單一入口指南。**  
> 讀完這一份文件，你就能直接理解整套系統的邏輯、環境安裝、操作指令、品質紅線與五輪實戰踩坑防呆，直接上手執行並產出可交貨母帶。

---

## 1. 這是什麼？（一分鐘理解全貌）

這個 repo 包含兩套整合工具：
1. **CineToken**：文字鏡頭表（`.cine`）編譯成影片的剪輯引擎（`ct` CLI / MCP）。
2. **`vidclean`（目前最新標準：V5.4d）**：預設 **Zero-API（免外部 API 金鑰）** 的無痕去浮水印引擎，主打**原畫質不糊、色彩不偏移、音軌 bit-exact 不變動、無接縫閃爍**。

> 兩套環境**必須分開安裝**（CineToken 核心 `.venv` 與 `tools/vidclean/.venv`），避免 `torch` 版本衝突。

---

## 2. 核心設計邏輯（為什麼這樣設計，絕對不能打破）

我們在實際交付與 5 輪獨立盲審（Astra 6.3 `gpt-6.3-astra` 驗收，`10767` 與 `18149` 最終 `VERDICT: ACCEPT (SHIP)` / `BLOCKERS: NONE`）中，歸納出 6 條系統級設計原則：

1. **全無損中繼 + 單次終端編碼**
   - 中間階段（`s1/s3/s4/s5`）全程使用無損 `FFV1 bgr0`（`-g 1`），只有最後 `final_encode` 才壓縮一次 `libx264 CRF 16 slow`。
   - **禁止**把整部 MP4 反覆用有損編碼解壓重壓（舊版實測曾讓 PSNR 掉到 `17.82 dB`、顏色漂移 `-28.5`；改為單次封裝後可達 `~47–52 dB`）。
2. **色彩矩陣精確管線（防止靜默偏色）**
   - OpenCV `VideoCapture` 會忽略 `smpte170m` 等色彩標籤，造成 double matrix shift。
   - **所有讀寫一律走 `vidclean.v4.io` 色彩精確 pipe**，並忠實保留來源片的 `color_space / primaries / transfer / range`（來源是 `unknown` 就維持 `unknown`，**不要**硬標或虛報四項 `bt709`）。
3. **音軌直拷 + 完整 64 碼 SHA-256 驗證**
   - 輸出必須 stream-copy 音軌，並透過 `delivery.verify_audio_exact()` 比對 **完整 64 碼 ADTS SHA-256**，不是只比前 12 碼，不符直接 fail-closed。
4. **局部修補優先，不動未污染區域**
   - 只針對真正有浮水印/瑕疵的鏡頭與時間窗修補，利用 `spec_hash` 增量快取與 `shot-plan` / `patch_layer` 只重算改動區段，絕不為了修 1 秒瑕疵而破壞其餘 99% 乾淨畫面。
   - 靜態無遮擋鏡頭優先使用同鏡頭乾淨幀（donor / plate），比 AI 重繪更銳利且零幻覺。
5. **高分數指標不等於沒壞畫面，必跑 fail-closed 組合硬閘門**
   - `untouched_psnr` 只採計最好的 9/16 區塊，曾發生「整隻手背被抹掉但 PSNR 仍 >49 dB」的假高分。
   - 因此交貨前一律強制跑 `vidclean verify-delivery`，一次驗證：結構、完整 ADTS 音軌、OCR 正控制、邊界跳變／乒乓閃爍、並輸出**零縮放 TRUE 1:1 原生裁切對照圖**。
6. **省 Token 與硬體紀律**
   - **禁止**把整部 `.mp4` / `.mov` / `.wav` 或龐大逐字稿 JSON 直接讀進 LLM context。看畫面一律用聯絡表／1:1 裁切圖，跑工具一律用 `--json` 看摘要。
   - 16 GB Apple Silicon（MPS）機器**禁止同時跑兩個 GPU/PyTorch 任務**；腳本已內建鎖 `/tmp/vidclean_gpu.lock` 與 `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45` / `LOW=0.25`。

---

## 3. 建議讀檔順序（AI 省 Token 指南）

| 優先順序 | 檔案 | 用途 |
|---|---|---|
| **1（必讀）** | `AI_ONBOARDING.md`（本檔） | 全貌、邏輯、標準流程、防呆總表 |
| **2（必讀）** | `AGENTS.md` | AI 執行合約、省 Token 規則、硬體鎖、DoD |
| **3（遇問題查）** | `docs/VIDCLEAN_HANDOFF_SOP.md` | 細部排錯、v3.4/v4/v5.4d 參數、`edit_plan.json` 範本 |
| **4（版本脈絡）** | `HANDOFF.md` | 最新 `v5.4d` 改動與歷次實測紀錄 |
| **5（深潛才讀）** | `docs/VIDCLEAN_V5_HELIUM_PLAYBOOK.md` | 完整逐幀修片手冊與文末 Astra 6.3 實戰附錄（檔案大，按章節查，不要一次全讀） |
| **6（純剪輯任務）** | `docs/AI_AGENT_GUIDE.md` | CineToken `.cine` 剪輯、短影音、字幕、MCP 對照表 |

---

## 4. 5 分鐘開箱與環境檢查

### macOS（Apple Silicon 建議）

```bash
# 1. 安裝核心剪輯環境（前置需求：ffmpeg、git、Google Chrome）
uv venv --python 3.12 && uv pip install -e ".[full]"
.venv/bin/ct setup
bash scripts/install-agents.sh --yes   # 選配：註冊 MCP/skill 到 Claude Code / Antigravity

# 2. 安裝獨立去浮水印環境（ProPainter + LaMa + SAM 2.1 Tiny）
bash scripts/setup-vidclean.sh

# 3. 健康檢查（5 項必須全 True，且不需 GEMINI_API_KEY）
.venv/bin/ct clean --doctor
```

確認 `.venv/bin/ct clean --doctor` 輸出：
- `ok: True`
- `ffmpeg_ready: True`
- `propainter_ready: True`
- `lama_ready: True`
- `sam2_ready: True`
- `zero_api_mode: True`

### Windows 10/11

雙擊 `install-windows.cmd`（要順便註冊 Agent 在 PowerShell 跑 `.\install-windows.cmd -Agents`）。若使用自訂 venv 路徑，設定環境變數 `CINETOKEN_VIDCLEAN_PYTHON`。細節見 `docs/WINDOWS.md`。

### 6 秒冒煙測試（確認硬體、色彩與 OCR 正常）

```bash
tools/vidclean/.venv/bin/vidclean clean <input.mp4> \
  --out _work/smoke.mp4 --start 0 --duration 6 --vlm agent --json
```

> **重要提醒**：`vidclean verify-delivery` 內的 Apple Vision OCR 正控制必須在有 macOS Vision XPC 權限的本機 venv 執行；若在受限沙盒裡跑，正控制會**主動 fail-closed 報錯**（`OCR_POSITIVE_CONTROL_EMPTY`），不會默默假裝 `0 hits`。

---

## 5. 標準作業流程（照著做就能上手）

### Step 1：跑 V5 主管線（自動偵測 CUDA / MPS / CPU + 單 GPU 鎖）

```bash
# 單片處理（預設自動清理已完成的無損 FFV1 中繼檔）
bash scripts/run-vidclean-v5.sh <input.mp4> <candidate.mp4> _work/job01

# 帶已審核過的 shots.json 修補計畫
bash scripts/run-vidclean-v5.sh <input.mp4> <candidate.mp4> _work/job01 --plan <shots.json>

# 批次處理整個資料夾
bash scripts/run-vidclean-v4.sh --dir <raw_dir> <out_dir> _work/batch
```

常用旗標：
- `--keep-intermediates`：保留無損 FFV1 中繼檔以便局部返工（磁碟夠建議先留著，驗收完再刪）。
- `--max-heal N`：自動修復輪數（預設 `1`，`0` 跳過）。
- `--ocr-step N`：G3 正/鏡像 OCR 抽幀步距（預設 `3`）。

> 註：`scripts/run-vidclean-v5.sh` 是轉呼叫 `scripts/run-vidclean-v4.sh` 的統一入口，內建 `cwd=/tmp` 防遮蔽 Python stdlib `profile`、單 GPU 鎖、MPS 安全水位線。

### Step 2：如果自動輸出還有局部瑕疵（精準返工，不要重跑全片）

依瑕疵類型選工具：
- **指定鏡頭用同鏡頭乾淨幀／donor 修補**：
  ```bash
  tools/vidclean/.venv/bin/vidclean shot-plan <input.mp4> --plan <shots.json> \
    --out <candidate.mp4> --work-dir _work/shot_fix
  ```
- **檢查編碼後是否殘留持續性網格紋理（checkerboard / grid artifact）**：
  ```bash
  tools/vidclean/.venv/bin/vidclean audit-encoded <candidate.mp4> --step 3 \
    --report _work/grid_audit.json
  ```
- **複雜多浮水印／Patch Layer 局部返工（v3.4 四階段增量流程）**：
  1. `vidclean localize <in.mp4> --out-dir _work/loc --json`（360p 一次定位）
  2. 編輯 `edit_plan.json` 後跑 `vidclean validate-plan <base.mp4> --plan edit_plan.json --json`
  3. `vidclean render-patches <base.mp4> --plan edit_plan.json --patch-dir _work/patches --json`（只重算改動 span）
  4. `vidclean audit-patches <base.mp4> --patch-dir _work/patches --out-dir _work/audit --only-shots "a:b" --skip-full --json`
  5. `vidclean finalize <base.mp4> --patch-dir _work/patches --out <candidate.mp4> --raw-ref <in.mp4> --json`
  6. `vidclean scan-leaks <candidate.mp4> --out-dir _work/scan_final --json`

詳細模式參數（`planar_biharmonic`、`aligned_plate`、`floating_unblend`、`face_donor`、`floating_sweep`）見 `docs/VIDCLEAN_HANDOFF_SOP.md`。

### Step 3（交貨硬閘門，絕對不可跳過）：執行 `vidclean verify-delivery`

```bash
tools/vidclean/.venv/bin/vidclean verify-delivery <src.mp4> <candidate.mp4> \
  --plan <shots.json> --out-dir <qa_dir> --ocr-step 3 --json
```

它會一次跑完並輸出 `<qa_dir>/delivery_audit.json` 與真 1:1 裁切圖：
- `g0_structure`：幀數、FPS、解析度、色彩標籤、`untouched_psnr`、lag
- `audio_exact`：**完整 64 碼 ADTS SHA-256** 比對
- `g3_ocr`：先跑 `"TEST 2026 HELLO"` 正控制，通過後才掃正/鏡像 OCR
- `seam_audit`（有 `--plan` 時）：檢查每個修復窗的邊界跳變（`boundary_jump`）與 3 幀乒乓閃爍（`pingpong_flicker`）
- `proof_strips`（有 `--plan` 時）：零縮放 TRUE 1:1 原生像素裁切圖（禁止 `cv2.resize`），同時記錄精確 `bytes / mib / decimal_mb`

**退出碼判定**：只有全關卡 `PASS` 才會回傳 **exit code `0`**；任何一項失敗都回傳 **`1`**，禁止覆蓋正式母帶或對外發布。

### Step 4：人工／視覺 Proxy 最後複核（必做）

即使 CLI exit `0`，仍須親自看：
1. `<qa_dir>` 裡每一張 **TRUE 1:1** 裁切圖（重點：手、臉、髮絲、眼鏡框、字幕邊緣、霓虹背景、角落接縫）。
2. 直接播放實際 `.mp4` 片段（開場、浮水印切換瞬間、字幕交錯、尾段），不要只看縮圖。
3. 若出現 `grid_review` 警示或極端靜態開場 `lag_nonzero=1`（如 `10767 f1` 近乎平手的微差），**保留原始 gate JSON 不竄改**，附上人工複核證據說明。

---

## 6. Astra 6.3 五輪驗收踩出的 6 大真坑（必避清單）

| # | 曾經發生的真實問題 | 根本原因 | 已固化的防呆／正確做法 |
|---|---|---|---|
| **1** | 局部手背被整片抹掉，但 `untouched_psnr` 仍 `> 49 dB` | `gate_structure` 只取最好的 9/16 區塊平均，掩蓋小範圍毀損 | 禁單靠 PSNR 交貨；必用 `verify-delivery` 的 TRUE 1:1 裁切圖 + 邊界連續檢查 |
| **2** | Apple Vision OCR 靜默回空 `[]`，把失敗當成 `0 hits PASS` | 權限/沙盒失敗時 `ocrmac` 吞掉錯誤回 `[]` | `gates.verify_ocr_positive_control()` 必先測 `"TEST 2026 HELLO"`，空結果直接 fail-closed |
| **3** | 音軌驗證只比對 SHA-256 前 12 碼 | 截斷 hash 不符合嚴格 bit-exact 稽核標準 | `delivery.verify_audio_exact()` 改比對完整 64 碼 ADTS SHA-256 |
| **4** | 修復窗邊界突然變暗／跳變、霓虹或背景出現 3 幀乒乓閃爍 | 硬切修復窗邊界、在移動髮絲／眼鏡框上混用舊版修補或 `stride=12` 硬接（曾讓眼鏡框對比從 `73.16` 崩至 `0.16`） | `delivery.audit_temporal_seams()` 自動抓 `boundary_jump` 與 `pingpong_flicker`；移動邊緣禁用硬切／混舊版，改用線性漸變過渡 |
| **5** | OpenCV 讀寫導致色彩矩陣二次偏移（PSNR 掉 ~7 dB） | `cv2.VideoCapture` 忽視 `smpte170m` 等標籤 | 一律改用 `vidclean.v4.io` 色彩精確 pipe，保留原始四項色彩標籤（含 `unknown`） |
| **6** | 宣稱與實檔不一致（縮圖冒充原生圖、`MiB/MB` 混用、舊版被拒檔案未刪） | 匯出對照圖誤用 `cv2.resize`；更新 Release 忘了清舊 asset | `export_native_1to1_strip()` 強制零縮放並記錄 `native_1to1: true`；報告同時列 `bytes / mib / decimal_mb`；重發 Release 時刪除被拒舊檔 |

---

## 7. 交貨定義（Definition of Done Checklist）

在回覆「完成／可交貨」前，以下全部打勾：

- [ ] `.venv/bin/ct clean --doctor` 全項 `True`
- [ ] 使用 `vidclean.v4.io` / `run-vidclean-v5.sh` 色彩精確管線，未反覆有損重編全片
- [ ] `tools/vidclean/.venv/bin/vidclean verify-delivery ... --json` 回傳 **exit `0`**
- [ ] 完整 64 碼 ADTS 音軌 SHA-256 與來源片一致
- [ ] OCR 正控制 `"TEST 2026 HELLO"` 通過，正/鏡像殘留 `0`
- [ ] 所有修復窗 `boundary_jump` / `pingpong_flicker` 通過（無突然明暗跳變與閃爍）
- [ ] 親自檢查完所有 TRUE 1:1 裁切圖與動態 `.mp4` 片段（重點檢查人手、人臉、眼鏡框、字幕、霓虹、角落）
- [ ] 若是重發版本，已註明基底來源（是否從原片或舊母帶重修），並刪除被拒的舊版 Release assets
- [ ] 報告中明確列出精確檔名、`bytes / MiB / decimal MB`、完整 SHA-256 與任何人工覆核例外
