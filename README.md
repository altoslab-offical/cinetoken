<p align="center"><img src="brand/logo-light.png" alt="CineToken" height="96"></p>

# CineToken v1.8.2 (with vidclean V5.4d Zero-API Watermark Removal)

> **🤖 接手方 AI 第一步請直接讀 [AI_ONBOARDING.md](AI_ONBOARDING.md)**（一頁看懂完整架構邏輯、安裝、V5.4d 標準流程、`verify-delivery` fail-closed 交貨硬閘門、以及 Astra 6.3 五輪驗收踩出的 6 大防呆鐵律）。

**Text in, finished video out.**

給 AI 用的剪輯編譯器 + **內建 `vidclean` V5.4d 無痕去浮水印引擎（`ct clean` / `vidclean`）**：
- **V5.4d 預設主線（品質優先、Zero-API）**：`bash scripts/run-vidclean-v5.sh <in.mp4> <out.mp4> _work/job [--plan <shots.json>]`（全無損 `FFV1 bgr0` 中繼 + `vidclean.v4.io` 色彩精確 pipe + 單次 `libx264 CRF 16` 封裝 + 單 GPU 鎖）→ 交貨前必跑 **`tools/vidclean/.venv/bin/vidclean verify-delivery <src.mp4> <out.mp4> --plan <shots.json> --out-dir <qa_dir> --ocr-step 3 --json`**（完整 64 碼 ADTS 音軌 SHA-256、Apple Vision OCR 正控制、邊界跳變／3 幀乒乓閃爍偵測、零縮放 TRUE 1:1 裁切圖，任一失敗直接 exit `1`）。
- **v3.4 增量局部修補（複雜多浮水印）**：`vidclean localize` 單次 360p@30fps 預先定位 → `validate-plan` 秒級預檢 → 非破壞性 `CRF 10` disjoint patch chunks（支援 `planar_biharmonic`、`aligned_plate`、`floating_unblend`、`face_donor` 與高解析 stride-1 `floating_sweep`，`spec_hash` 增量快取）→ 1:1 原解析度 `BEFORE | AFTER` 審核 + 30fps `scan-leaks` → 單次封裝。
- **選配無人值守 API 模式**：設定 `GEMINI_API_KEY` 後可加 `--vlm on` 全自動 CLI 執行。

- **AI 接手單一入口（必讀）**：[AI_ONBOARDING.md](AI_ONBOARDING.md)（架構邏輯、5 分鐘上手、V5.4d 硬閘門、6 大真實踩坑總表）
- **AI Agent 執行合約**：[AGENTS.md](AGENTS.md)（短合約：省 Token 紀律、硬體鎖、DoD）
- **去浮水印交接細部手冊**：[docs/VIDCLEAN_HANDOFF_SOP.md](docs/VIDCLEAN_HANDOFF_SOP.md)（Astra 6.3 鐵律、`edit_plan.json` 範本、30 秒排錯表）
- **最新改動紀錄**：[HANDOFF.md](HANDOFF.md)（`v5.4d` 整合明細）｜**逐幀修片長手冊**：[docs/VIDCLEAN_V5_HELIUM_PLAYBOOK.md](docs/VIDCLEAN_V5_HELIUM_PLAYBOOK.md)
- **AI 詳細剪輯操作手冊**：[docs/AI_AGENT_GUIDE.md](docs/AI_AGENT_GUIDE.md)（9:16 短影音、長片解說、CLI↔MCP 對照表）
- 設計與研究見 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)；片型技能總機見 [skills/cinetoken-omni/SKILL.md](skills/cinetoken-omni/SKILL.md)（依片型只載入一個 mode 檔）。

## 安裝（一次）

**Windows 10/11**：雙擊資料夾裡的 `install-windows.cmd`（要一起註冊 Claude Code / Antigravity 的話，在 PowerShell 跑
`.\install-windows.cmd -Agents`）。細節與已知差異見 [docs/WINDOWS.md](docs/WINDOWS.md)。

**macOS（Apple Silicon 建議）**：

```bash
# 1. 核心剪輯引擎（需先裝 FFmpeg 與 Google Chrome）
uv venv --python 3.12 && uv pip install -e ".[full]"      # full 含 stems（demucs + torch < 2.9，約 1 GB）
.venv/bin/ct setup                                        # 下載模型、建立音效/音樂庫、檢查環境
bash scripts/install-agents.sh --yes                      # 註冊 MCP 與 skill 到 Claude Code / Antigravity

# 2. 無痕級去浮水印引擎（獨立 venv，避免衝突主環境 torch 版本）
bash scripts/setup-vidclean.sh
.venv/bin/ct clean --doctor                               # 確認 ok: True（ProPainter + LaMa 就緒）
```

## 去浮水印（v3.2 非破壞性四階段工作流，零 API、零畫質劣化）

> 完整開箱驗收、7 大踩坑復盤與秒級返工 SOP 見 **[docs/VIDCLEAN_HANDOFF_SOP.md](docs/VIDCLEAN_HANDOFF_SOP.md)**。

```bash
# 0. 健康檢查（確認 ffmpeg + ProPainter + LaMa + SAM 2.1 Tiny 全數就緒，ok: true）
.venv/bin/ct clean --doctor

# 1. Phase 1 (底片 + 一次掃描 + 預檢)：建立乾淨底片（精確 BT.709 / libx264 CRF 15）並驗證 edit_plan.json
tools/vidclean/.venv/bin/vidclean clean input.mp4 --out base.mp4 --vlm agent --json
tools/vidclean/.venv/bin/vidclean plan-sheets base.mp4 --out-dir _work/discover --json
tools/vidclean/.venv/bin/vidclean validate-plan base.mp4 --plan edit_plan.json --json

# 2. Phase 2 (非破壞性 Patch Layer)：spec_hash 增量快取 + 自動清過期 chunk（絕不重編 base.mp4）
#    支援 sam2 / solid_lama / bumper_propainter（預設自動清進場漩渦）/ ref_transplant（含 ref_image PNG）
tools/vidclean/.venv/bin/vidclean render-patches base.mp4 --plan edit_plan.json --patch-dir _work/patches --json

# 3. Phase 3 (雙軌零漏檢審核，免重編全片)：
#    Suite A = 每個修補鏡頭 3 幀 1:1 原解析度 BEFORE|AFTER 放大圖
#    Suite B = 全片 1fps 4x4 總掃描表 + 0-token suspicious_frames 黃綠叢集預篩
tools/vidclean/.venv/bin/vidclean audit-patches base.mp4 --patch-dir _work/patches --out-dir _work/audit --fps 1.0 --json
# 局部重修（批次改 edit_plan.json 後重跑 render-patches 會自動只算改動段，再快速複檢放大圖）：
tools/vidclean/.venv/bin/vidclean audit-patches base.mp4 --patch-dir _work/patches --out-dir _work/audit_rework --only-shots "3024:3101" --skip-full --json

# 4. Phase 4 (單次封裝 + 自動保真硬關卡 + 30fps 全片零漏檢掃描)
tools/vidclean/.venv/bin/vidclean finalize base.mp4 --patch-dir _work/patches --out final_clean.mp4 --raw-ref input.mp4 --json
tools/vidclean/.venv/bin/vidclean scan-leaks final_clean.mp4 --out-dir _work/scan_final --template _work/float_tmpl.png --json
```

> 舊版單次 CLI 流程（`sheets --mode anchors --grid` / `sam2-apply` / `ui-export` / `ui-apply`）完整保留向下相容。
> 實測（1080p 9m08s 影片）：從舊版多次重編的 `PSNR 17.82 dB / SSIM 0.6938 / BGR -28.5` 提升至 **`PSNR 46.05 dB / SSIM 0.9860 / BGR drift 0.56`**（4/4 BT.709 色彩標籤齊全）。

> **選配無人值守 CLI 模式**：非 Antigravity 環境若想一鍵全自動，可 `uv pip install -e "tools/vidclean[ai,vlm-api]"`、`export GEMINI_API_KEY=...` 並改用 `--vlm on`。
> 完整細節見 [AGENTS.md](AGENTS.md) 與 [docs/AI_AGENT_GUIDE.md](docs/AI_AGENT_GUIDE.md)。

- **全無痕時序修補（零閃爍）**：頂角靜態橫幅走 **LaMa 關鍵幀 + DIS 光流 / 線性內插 + EMA**（`<0.85×` 閃爍比）；所有 `quality=invisible` 移動浮水印（含 `alpha < 0.45` 半透明）一律走 **自適應步距 ProPainter + 雙向 DIS 光流內插** 與 L/R 鏡像對稱 `convexHull` 修邊，徹底消滅 2D 抖動與舊幀誤貼。
- **週期動畫轉場與開場黃點（`vidclean/bumper.py`）**：FFmpeg 2fps 週期偵測精準鎖定重複轉場（濾掉牆面招牌誤報），跨次一致性投票同步遮除開場彈跳黃點與變形波紋碎片，再以 15fps 由外向內漸進式 ProPainter（`<= 18` 幀/段）清除。
- **場景內品牌道具自動清除（`vidclean/prop_clean.py`）**：FFmpeg 切鏡 + `OCR(1280)` + 三錨點嚴格芒果徽章偵測 + 鏡頭內雙向追蹤（手遮粉門也能定位）；macOS 透過 **Apple Vision 人像分割**（其他系統自動退回 `torchvision` LRASPP）保護人頭/髮絲/手指，胸口小徽章走衣物獨立追蹤僅保護人臉框，背景道具扣完整人像。
- **嚴格零漏檢發布關卡（`verify.py`）**：必須同時滿足 `ffprobe.ok`、逐幀頂角 `corner_hits == 0`、`brand_hits == 0`、`icon_hits == 0`、`logo_dropouts == 0`、`flicker_pass == true`（平均閃爍 `<= 1.15×`、單幀跳變 `<= 2.2×`）、`residual_pass == true`，並親自檢查 `<out>_verify.jpg` 與 `<out>_flicker_strip.jpg`。

## 一支片的流程

```bash
ct init ~/videos/ep01 --title "Harry Was Right"      # 建專案：media/ script/ edit.cine AGENTS.md .mcp.json
ct fetch ia-search "night of the living dead"        # 找公有領域片源（會附 rights 標記）
ct script-check script/ep01.txt --min 10           # 配音前：預估長度（≥10 分）、開場、引用台詞、AI 腔
ct voice script/ep01.txt                             # 腳本 → 旁白 + 每句精確時間（真人錄音也能直接 ingest）
ct ingest media                                      # 場景偵測、對白轉錄、黑邊偵測 → manifest.toon
ct look f_notld 1:20:00-1:25:00                      # 一張縮圖表 + 該段對白，挑鏡頭用
ct quote f_notld "the cellar is a death trap"        # 逐字精準的引用切點，可直接貼進 vis 欄
ct lint edit.cine                                    # 一行一個問題，附修正建議
ct preview edit.cine                                 # 360p 預覽 + 縮圖表；改過的鏡頭才重渲
ct critique edit.cine --video renders/x.mp4          # 強制自審：旁白占比、3D 關鍵幀、台詞→重擊時間差、配樂殘留
ct draft --vo vo_x --out x.cine --avoid 0:00-2:17     # 全片講解：從腳本提示產生整份 .cine（agent 步驟見 docs/ANTIGRAVITY.md）
ct draft --vo vo_x --out short.cine --range s38-s47 --aspect 9:16   # 從長片旁白切 Short（直式自動對準人臉）
ct chapters x.cine                                    # 說明欄章節時間碼（直接從時間軸產生）
ct captions x.cine                                    # 上傳用 .srt（時間取自時間軸，燒進畫面的台詞不重複）
ct thumb f_notld --pick x.cine --text "DEATH TRAP." --out renders/yt/x_thumb.jpg   # 3 張縮圖候選（Vision 人臉評分）
ct relay renders/x.final.mp4 --thumb renders/yt/x_thumb.jpg   # 大檔上傳到 Studio 的本機中繼（步驟見 ANTIGRAVITY.md §11）
ct qa edit.cine --render                              # 上架關卡（完成的定義）：lint + 母帶 + critique + 上架包，PASS 才能上傳
ct patch edit.cine 12 "s09,f_notld@41:57.2,drift,hard,_,_"
ct render edit.cine --verify --otio                  # 1080p 成片（-14 LUFS / ≤ -1 dBTP）+ 給 Resolve/Premiere 的 OTIO
ct learn-style ref1.mp4 ref2.mp4 --name my_rig       # 從參考影片學節奏、音樂電平、調色 → rig: my_rig
```

## 鏡頭表長什麼樣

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

一列一鏡，各欄意思如下：

- `at`：這一鏡跟著哪句旁白。`s01:1/2` 是把第一句切成兩半，切點會自動對到字與字之間的停頓。
- `vis`：畫面，可以是片源時間碼、靜止幀、原片引用，或分割畫面。
- `cam`：運鏡，包括推、拉、搖、景深視差、外框。
- `cut`：轉場。
- `mg`：動態圖卡。
- `sfx`：音效。

完整代號用 `ct catalog` 查。

## 能做什麼

| 類別 | 內容 |
|---|---|
| 剪輯 | 硬切、J/L 切、smash；轉場 dissolve、dip、whip、zoom、luma、burn、glitch，都以剪點為中心；子句切分對齊字間停頓 |
| 畫面 | 12 種運鏡；Depth-Anything 2.5D 視差；外框模式；4:3 黑邊自動去除；分割畫面；4 種調色風格加顆粒、暗角；可學習的 rig |
| 圖卡 | 11 種（開場標題、章節卡、關鍵字、聚光圈、引言卡、對比、時間軸、色票、人名條、印章、片尾卡），在 Chrome 中逐幀渲染 |
| 聲音 | 人聲處理鏈；音樂人聲頻段挖谷；15 類程式合成音效（CC0），依峰值對齊並帶輕微變化；原片引用；室內底噪；-14 LUFS 母帶 |
| 給 AI 用 | 一行一個 lint 問題附修正建議；`look` 縮圖表；`quote` 逐字切點；10 個 MCP 工具；分段快取，只重渲改過的鏡頭 |
| V2 3D 與台詞 | three.js 真 Z 軸運鏡（景深散景、動態模糊、霧、證據牆紅線、whip 飛越），共 7 種；用 HTDemucs 抽出乾淨台詞讓演員親口說，配旁白鋪陳 → 台詞 → 收束的節拍。詳見 `docs/V2-STAGE3D-WEAVE.md` |
| v1.4 短影音層 | 硬傷擋上傳、風格只給建議；一台機器同時只跑一個重工作；`ct review` 看成片不必把 mp4 讀進對話；變速、定格、迷因圖卡與音效。詳見 `docs/UPGRADE_v1.4.md` |
| v1.5 對標頂級創作者 | `ct bench` 用 17 項剪輯指標對比內建基準（MrBeast 長片／Shorts、實況、電影解說、韓漫、商品），`ct qa` B1 給建議；逐字彈跳字幕會自動避開人臉；人臉運鏡、facecam 版型、音樂拍點對齊；`ct hype`（精華）、`ct panels`（韓漫切格）、`ct cutout`（商品去背）。詳見 `docs/UPGRADE_v1.5.md` |
| v1.7 無痕去浮水印 + 9:16 追蹤 + C6 | 整合 `ct clean` / `ct_clean` / `ct ingest --clean`（ProPainter + LaMa + 外環色溫平衡 + 膠囊邊框修正 + 動畫置中浮水印自動清除）；9:16 速度限制平滑人臉追蹤運鏡（`track_x`）；具名彈跳字幕預設（`burn_subs: pop\|pop:bold\|pop:clean\|pop:neon\|pop:cinema`）；零毫秒 `C6` 版面重疊與 facecam 安全區 QA。詳見 `docs/AI_AGENT_GUIDE.md` |
| 交接 | OTIO 匯出（V1 畫面、V2 圖卡、A1–A4 聲音），幀數與成片一致 |

## 誠實的限制

- **合理使用（fair use）防護是剪輯紀律，不是法律意見。**
  - lint 的 E30x 規則讓評論成為影片主體，並列出審查者會問的數字（I305）。
  - 它不保證不被 Content ID 比對到，也不提供任何規避手法。
- **公有領域片也會被誤報版權。** 熱門的公有領域片常有不實的 Content ID 聲明，申訴時用 `.rights.toon` 裡的來源網址。
- **YPP 審的是整個頻道的原創性。** 這個工具剪得再好，也取代不了真正的論點和真人聲音。Kokoro 合成旁白是最弱的一環，建議用同一份腳本自己錄音，`ct ingest` 會自動對齊。
- **分離出的台詞仍是電影原音，Content ID 仍可能比對到。** 台詞分離是混音工具，用來讓對白清楚，不是規避手段。
  HTDemucs 官方標示為 MIT，但權重的訓練資料是研究用資料集，商用前請自行確認。
- **規劃中的代號會被替代並明確告知。** `rack_focus`、`depth_title`、`char_web` 會以替代效果渲染，lint 給 W199 並說明用了什麼。
- **對標分數量的是剪輯手法，不是內容。** 內建基準的樣本少（MrBeast 長片 3 支、Shorts 4 支，其他類型各 1 支），只存數字、不含影片；點子、拍攝與製作預算量不到。

## 測試

```bash
.venv/bin/python -m pytest -q     # 543 項（快速組；另有 tools/vidclean 10 項回歸單元測試）：DSL、時間軸、合理使用規則、轉場、音效錨點、OTIO、MCP、
                                  # 四段式無痕去浮水印（防閃爍/開場黃點/場景道具人像保護/跳變門檻）、平滑追蹤與 C6 版面門檻
```
