<p align="center"><img src="brand/logo-light.png" alt="CineToken" height="96"></p>

# CineToken v1.7

**Text in, finished video out.**

給 AI 用的剪輯編譯器 + **內建無痕級去浮水印引擎（`ct clean` / `ct_clean`）**：AI 寫一張很短的鏡頭表（`edit.cine`），本地編譯器把它剪成逐幀精準的成片。
不需要 UI。Claude Code、Codex、Antigravity，或任何支援 MCP 的 agent，都透過 `ct` 指令或 MCP 工具操作。

- **AI Agent 入口（必讀）**：[AGENTS.md](AGENTS.md)（短合約：省 Token 紀律、硬體鎖、驗收標準）
- **AI 詳細操作手冊**：[docs/AI_AGENT_GUIDE.md](docs/AI_AGENT_GUIDE.md)（無痕去浮水印、9:16 短影音、長片解說、CLI↔MCP 對照表、排錯表）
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

## 去浮水印（`ct clean` / Video 12 v3 標準）

```bash
# 自動偵測角落橫幅 + 漂浮半透明 logo + 週期性置中動畫浮水印，並輸出單張前後對比接觸表
.venv/bin/ct clean input.mp4 --quality invisible --json
# MCP: ct_clean(video="input.mp4", quality="invisible")
# 或匯入素材時自動去浮水印：
.venv/bin/ct ingest media --clean
```

- **自動分流**：重度遮擋（`alpha >= 0.45`）走 **ProPainter** 光流時序修補；輕度半透明（`< 0.45`）走緊密輪廓 **LaMa** + 外環色溫平衡。
- **不透明膠囊邊框修正**：`dark_in > 0.15` 自動擴張覆蓋灰黑邊框。
- **動畫置中浮水印自動偵測與移除**：`vidclean/bumper.py` 在 `quality=invisible` 下自動偵測並用由外向內漸進式 ProPainter（`<= 24` 幀/段）清除，不爆 16 GB MPS 記憶體。
- **完成必過關卡**：`ffprobe` 一致性、`brand_hits == 0`、`icon_hits == 0`、`residual_max <= 0.30`，並親自檢查 `<out>_verify.jpg` 接觸表。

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
.venv/bin/python -m pytest -q     # 543 項（快速組；另有 tools/vidclean 8 項單元測試）：DSL、時間軸、合理使用規則、轉場、音效錨點、OTIO、MCP、
                                  # 去浮水印橋接與動畫置中浮水印偵測、平滑追蹤與 C6 版面門檻，外加真實 FFmpeg 逐幀/逐樣本驗證
```
