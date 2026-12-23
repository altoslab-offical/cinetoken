<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.png">
    <img src="brand/logo-light.png" alt="CineToken" height="96">
  </picture>
</p>

# CineToken（中文）

[English](README.md) | 中文

給 AI 用的剪輯編譯器：AI 寫一張很短的鏡頭表（`edit.cine`），本地編譯器把它剪成逐幀精準的成片，檢查沒過就不能上傳。
不需要 UI。Claude Code、Antigravity，或任何支援 MCP 的 agent，都透過 `ct` 指令或 MCP 工具來操作。

- **一般讀者**：往下看。打包好的下載檔是 [1.5.0 版](https://github.com/altoslab-offical/cinetoken/releases/latest)，`main` 的內容比它新。
- **接手的 AI**：先讀 [AI_ONBOARDING.md](AI_ONBOARDING.md) 和 [AGENTS.md](AGENTS.md)，再看 [skills/cinetoken-omni/SKILL.md](skills/cinetoken-omni/SKILL.md)（總機：依片型只載入一個 mode 檔）。最新改動在 [HANDOFF.md](HANDOFF.md)。
- **設計與研究**：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 安裝（一次）

**Windows 10/11**：雙擊資料夾裡的 `install-windows.cmd`（要一起註冊 Claude Code / Antigravity 的話，在 PowerShell 跑
`.\install-windows.cmd -Agents`）。細節與已知差異見 [docs/WINDOWS.md](docs/WINDOWS.md)。

**macOS**：

```bash
uv venv --python 3.12 && uv pip install -e ".[full]"      # full 含 stems（demucs + torch，約 1 GB）
.venv/bin/ct setup                 # 下載模型（Kokoro 語音、Depth-Anything 深度），建立音效/音樂庫，檢查環境
bash scripts/install-agents.sh     # 先看會改什麼；加 --yes 才會註冊到 Claude Code 和 Antigravity
```

macOS 需要先裝 FFmpeg（`brew install ffmpeg`）和 Google Chrome（用來渲染動態圖卡）。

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
| 畫面 | 推、拉、搖、俯仰、手持與對準人臉的運鏡；Depth-Anything 2.5D 視差；外框模式；4:3 黑邊自動去除；分割畫面；4 種調色風格加顆粒、暗角；可學習的 rig |
| 圖卡 | 11 種（開場標題、章節卡、關鍵字、聚光圈、引言卡、對比、時間軸、色票、人名條、印章、片尾卡），在 Chrome 中逐幀渲染 |
| 聲音 | 人聲處理鏈；音樂人聲頻段挖谷；15 類程式合成音效（CC0），依峰值對齊並帶輕微變化；原片引用；室內底噪；-14 LUFS 母帶 |
| 給 AI 用 | 一行一個 lint 問題附修正建議；`look` 縮圖表；`quote` 逐字切點；16 個 MCP 工具；分段快取，只重渲改過的鏡頭 |
| V2 3D 與台詞 | three.js 真 Z 軸運鏡（景深散景、動態模糊、霧、證據牆紅線、whip 飛越），共 7 種；用 HTDemucs 抽出乾淨台詞讓演員親口說，配旁白鋪陳 → 台詞 → 收束的節拍。詳見 `docs/V2-STAGE3D-WEAVE.md` |
| v1.4 短影音層 | 硬傷擋上傳、風格只給建議；一台機器同時只跑一個重工作；`ct review` 看成片不必把 mp4 讀進對話；變速、定格、迷因圖卡與音效。詳見 `docs/UPGRADE_v1.4.md` |
| v1.5 對標頂級創作者 | `ct bench` 用最多 21 項剪輯指標對比內建基準（MrBeast 長片／Shorts、實況、電影解說、韓漫、商品、遊戲精華），`ct qa` B1 給建議；逐字彈跳字幕會自動避開人臉；人臉運鏡、facecam 版型、音樂拍點對齊；`ct hype`（精華）、`ct panels`（韓漫切格）、`ct cutout`（商品去背）。詳見 `docs/UPGRADE_v1.5.md` |
| 9:16 追蹤與字幕 | 人臉追蹤有限速，畫面不會突然跳動；多種逐字字幕樣式；檢查文字重疊與 facecam 安全區 |
| 素材清理（選配） | `ct clean` 去除燒進畫面的標誌、浮水印等疊圖。只能用在自己擁有或有權編輯的素材。需另外安裝，見 [docs/VIDCLEAN.md](docs/VIDCLEAN.md) |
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
- **對標分數量的是剪輯手法，不是內容。** 內建基準的樣本少（每組 1 到 19 支；MrBeast 長片 3 支、Shorts 4 支），只存數字、不含影片；點子、拍攝與製作預算量不到。

## 測試

```bash
.venv/bin/python -m pytest -q                 # 全部，包含真實 FFmpeg 渲染
.venv/bin/python -m pytest -q -m "not slow"   # 略過真實渲染
```

涵蓋鏡頭表解析、時間軸、合理使用規則、轉場、運鏡、音效錨點、OTIO、MCP 和上架關卡。每次推送都會在乾淨的 Windows 機器上跑。
