# CineToken 架構對齊報告 v0.1

> 日期：2026-12-05 ｜ 實測機器：MacBook（Apple M3、16 GB、macOS 26.6、FFmpeg 8.0.1 Homebrew 版）
> 證據標記：**[實測]** = 本次在你電腦上跑過；**[查證]** = 讀過一手來源；**[推論]** = 有根據但還沒驗證；**[待核]** = 動工前必須再查。
> 所有實驗腳本都在 `cinetoken/research/`，可以重跑。

---

## 0. 結論（先讀這段）

1. **CineToken 不該是「FFmpeg 為主、HyperFrames 只做疊加層」，而是「分段混合編譯器」。** CineDSL 先編譯成一張 *Segment Graph*（段落圖）。純素材段走 FFmpeg（快），有動態圖卡或 GLSL 轉場的時間窗才送 HyperFrames／WebGL。各段用相同編碼參數輸出後，以 `concat -c copy` 拼接；音訊從頭到尾是一條連續軌，獨立處理。這樣同時解決三件事：不產生幾十 GB 暫存檔、可以只重渲一個鏡頭（`ct_patch`）、J/L-Cut 不會被分段邊界切斷。**[實測]** 6 段拼接只花 0.16 秒，總幀數 1800/1800 完全吻合。
2. **Token 省下來，主要靠語意壓縮（預設代號 + 片段 ID），TOON 語法只是錦上添花。** 同一支約 7 分鐘、60 鏡頭的片子：顯式 JSON 時間軸 25,539 tok，Remotion TSX 9,616，語意 JSON 2,242，CineDSL(TOON) 1,410。顯式 JSON→語意 JSON 降了 **7.8 倍**，語意 JSON→TOON 只再降 **1.6 倍**。**[實測]** 真正的大戶在輸入端：字級轉錄 72,023 tok，句級 `manifest.toon` 只要 3,578（**20 倍**）。
3. **Brief 裡的範例語法跑不動。** TOON 規定 `#` 開頭的整行是註解，所以 `#s01,...` 每一列都被當成註解吃掉，官方解析器會直接報錯 `Expected 6 tabular rows, but got 1`。**[實測]** v1 改用不帶 `#` 的 ID（`s01`），見 §4。
4. **HyperFrames 已經是 96k★ 的完整 AI 剪輯框架，不只是圖卡庫。** 它的目錄有 456 個元件，包含 whip-pan、light-leak、grain、25+ 款字幕、12 款名條、圖表、count-up、camera-shake、x-post 等。**[查證]** 所以 Layer 3 的動態圖卡**不要重造**，CineToken 只做「代號 → HF 元件」的別名表加參數 schema。CineToken 自己的價值放在：本地預處理、省 token 的 DSL、FFmpeg 快速主幹、混音、節奏健檢、OTIO 交接。
5. **YPP 這一塊要重新定位。** YouTube 的審查是**人工看整個頻道**（主題、熱門片、最新片、metadata），不是比對音效波形。**[查證]** 「±4% Pitch 微擾、消除指紋」對審查沒有幫助，而且這個方向本身就是在規避偵測，所以不採用。保留「變體輪替」是為了**觀眾聽覺疲勞**這個工藝理由。`ct lint` 的定位改成「節奏工藝健檢」，**不宣稱能保證過 YPP**。真正決定過審的是內容原創性，這只能靠你的觀點與腳本，工具給不了。

**需要你拍板的 4 件事在 §7。**

---

## 1. 兩則貼文學到什麼，以及怎麼用進 CineToken

### 1.1 @2363yzzy（阿阳）的開源影片工具清單

這篇是生態地圖。我逐一查了 GitHub，**有 4 個連結是錯的，但專案本身存在**：

| 貼文寫的 | 實際位置 | 星數 / 授權 | 跟 CineToken 的關係 |
|---|---|---|---|
| leaf-sanren/SeeCut | **YeJe-cpu/SeeCut** | 559★ / 未標準化 | ★ 最值得學（見下） |
| editroom/editroom | **robbietilton/Editroom** | 1,970★ / MIT | Mac 原生 NLE，內建 MCP，可當人工微調的落點 |
| heygen/hyperframes | **heygen-com/hyperframes** | 95,948★ / Apache-2.0 | 動態圖卡與 shader 轉場的後端 |
| vibe-motion/vibe-motion-skills | **vibe-motion/skills** | 2,437★ | 單點動效 Skill 參考 |
| gbro/gbro-collage-broll | **pyang5166/gbro-collage-broll** | 2,104★ | 拼貼 B-roll 風格參考 |
| pyJianYingDraft | GuanYixuan/pyJianYingDraft | 5,167★ / Apache-2.0 | 匯出剪映草稿，可做第二個交接格式 |
| faster-whisper | SYSTRAN/faster-whisper | 27,234★ / MIT | Layer 1 轉錄 |

> 貼文提到的「Gemini 4 / Neon / Carbon / Antigravity」是 2026 年後的產品名，我沒有逐一驗證。**[待核]**

**從 SeeCut 學到三個具體設計（直接採用）：**
- **「AI 看自己剪的片」形成迴圈**：先渲染、再看、再改。CineToken 的 `ct preview` 會輸出**一張接觸表圖**加一段文字節奏報告，讓 Claude 不用看整支影片也能做品質檢查。
- **評審要用兩兩比較，不要打絕對分。** SeeCut 實測發現同一支片換個提示詞，絕對分數會大幅漂移；「A 和 B 哪支好」比較穩，而且要**交換位置各跑一次，兩次都贏才算贏**。M4 的自動評審照這個做。
- **先跑 20–30 秒樣片，再跑全片。** SeeCut 一支 25 秒樣片要跑約 1 小時，主因是 AI 看影片太慢。CineToken 的應對：看片前先用**零成本的本地規則**擋掉硬傷（`ct lint`），AI 只看接觸表。

### 1.2 @poteto（lauren）：把寫給 Agent 的文字換成可執行的檢查

核心主張：給 agent 看的 prose 規則，凡是能機械化檢查的，都應該改寫成型別、lint、測試，再把 prose 刪掉；剩下的文字要用**盲測消融實驗**證明它真的有用。

**落到 CineToken 的四條設計原則：**
1. **規則活在 `ct lint` 裡，不活在 Skill 文件裡。** 「每 6 秒要有視覺變化」「同一轉場不得連用 3 次以上」都寫成 lint 規則（§4.4）。Agent 違規時拿到的是一行錯誤碼，不需要事先讀一大段規範。
2. **Skill 文件設硬上限（≤ 60 行）**，只寫 lint 抓不到的判斷，例如「什麼情緒的句子配什麼運鏡」。
3. **代號表不常駐 context。** `ct_catalog(category)` 按需查詢；lint 遇到打錯的代號，會直接回「最接近的 3 個候選」，agent 不必先背整張表。
4. **M4 做消融實驗。** 三種條件：A 完整 Skill、B 只有領域規則、C 沒有 Skill；每種條件 3 次獨立重複，盲評成片。沒有贏過預先登記門檻的文字一律刪掉。

---

## 2. Brief 裡需要修正的假設

| # | Brief 的假設 | 實際情況 | 證據 | v1 改成 |
|---|---|---|---|---|
| 1 | `#s01` 當片段 ID | TOON 把 `#` 開頭的整行當註解，範例解析失敗 | [實測] 官方 `@toon-format/toon@4.4.0` 報錯 | ID 不加 `#`：`s01`、`v_host` |
| 2 | TOON 能省 75–90% token | TOON 對 compact JSON 只省約 14%（官方 benchmark 2,474 vs 2,892 tok）；大頭來自語意壓縮 | [查證]+[實測] §4.5 | 省 token 的主力放在**預設代號 + ID**，TOON 是載體 |
| 3 | 用 `ffmpeg-gl-transition` 整合 gl-transitions | 2024-07 起沒再更新、**沒有授權宣告**、要自己 patch 並編譯 FFmpeg；Homebrew 版也沒有 libplacebo | [查證] | 兩層：常用轉場走 FFmpeg 內建 `xfade`；特殊轉場走 WebGL（HF `shader-transitions` 或自寫 runner），只渲染轉場那 0.5–1 秒 |
| 4 | gl-transitions 有 70+ 款 | 現在有 **481 款**，除 2 款是 BSD 外全部 MIT | [查證] | 精選 20 款做代號；`gl:<名稱>` 保留直接呼叫的逃生口 |
| 5 | HyperFrames 是圖卡渲染器 | 已是完整框架：456 個目錄元件、透明輸出（ProRes 4444 / VP9 alpha）、MCP、音訊混音 | [查證] | 只寫轉接層，不重造元件 |
| 6 | 避開 Remotion 是因為授權費 | Remotion 對 **≤3 人的組織免費，含自動化與商用**；超過才收費（Automators：$0.01/次渲染，月低消 $100） | [查證] | 選 HF 的理由改成：HTML 撰寫模式、Apache 授權、現成目錄，**不是**授權費 |
| 7 | 音效 ±4% Pitch 微擾可以「消除指紋」防 YPP | YPP 是人工審頻道整體；這個做法也屬於規避偵測 | [查證] YouTube 政策原文 | 保留變體輪替，理由改成工藝；不做規避 |
| 8 | 2027 新制 8,000 小時 | **屬實**：2027-02-01 起，**新申請者**需 365 天內 8,000 小時，或 90 天內 2,000 萬 Shorts 觀看；已在 YPP 的不受影響 | [查證] YouTube 官方 Blog | 寫進 README 背景說明 |
| 9 | Resolve 21.1+ MCP | 屬實，但**只有 Studio 付費版**才有 | [查證] | 交接主走 OTIO/FCPXML 匯入（免費版也能用）；MCP 當加分項 |
| 10 | AgX、hald-clut 當開源 LUT 來源 | EaryChow/AgX **沒有授權宣告**；cedeber/hald-clut 是 **GPL-3.0** | [查證] | Core Pack 的 LUT **全部用程式數學生成**，產出物授權乾淨（§5） |
| 11 | `warm_kodak_2383.cube` | 「Kodak 2383」是商標，加上我們做不出真實片基特性，用這個名字會誤導 | [推論] | 改名 `print_warm`，描述寫「暖調印片風格」 |
| 12 | 匯入音效先 `silenceremove` 再找峰值 | -50 dB 固定門檻會**吃掉 whoosh 的前段漸強**，峰值位置從 420 ms 跑到 230 ms | [實測] | 門檻改成「相對峰值 -60 dB」，並且**先裁切、再算錨點** |
| 13 | FFmpeg 內建 noise 就是 35mm 顆粒 | `noise` 是逐像素白噪，沒有顆粒大小，也不會隨亮度變化 | [推論] | init 時預生成 4 秒的顆粒板（多尺度噪聲加模糊），以 softlight 疊加；HF 的 `grain-overlay` 當高階選項 |
| 14 | 1080p/4K 60fps 終渲 | HF 官方：4K 每幀約慢 4 倍；60fps 讓幀數加倍，對口播片幾乎沒有價值 | [查證] | 預設 1080p30；4K/60 改為明確選項 |

---

## 3. 技術選型與串接（回答 Q1）

### 3.1 整體資料流

```
素材夾 ─► ct ingest（本地、零 token）
           faster-whisper 字級時間戳 + Silero VAD + PySceneDetect + librosa 節拍
           └─► manifest.toon（句級 ID、鏡頭 ID、拍點 ID）  ← AI 只讀這個
                                    │
AI 寫 ─► edit.cine（CineDSL / TOON） │
                                    ▼
          ct lint ──（一行錯誤碼）──► 回給 AI 修
                                    ▼
          編譯器：DSL → IR（正規 JSON）→ Segment Graph
                                    ▼
   ┌───────────── 視訊：一段一段算 ─────────────┐   ┌── 音訊：一條連續軌 ──┐
   │ B 段（素材本體）：FFmpeg                    │   │ 人聲鏈 + J/L 偏移     │
   │  decode→裁切/運鏡→LUT→[圖卡alpha]→顆粒→編碼 │   │ BGM 分頻挖谷          │
   │ T 段（轉場窗）：xfade 或 WebGL(GLSL)        │   │ SFX 依 anchor_ms 對齊 │
   │ M 圖卡窗：HyperFrames → alpha → 疊回 B 段   │   │ 兩階段響度 -14 LUFS   │
   └────────── 段快取（內容雜湊）───────────────┘   └───────────────────────┘
                                    ▼
          concat -c copy（視訊）+ mux（音訊）─► final.mp4 ／ .otio ／ .fcpxml
```

**三個關鍵決定：**

- **視訊分段、音訊連續。** J-Cut 的聲音提早 0.4 秒進場，會跨過視訊的段落邊界。如果音訊也跟著分段，接縫一定會出問題；音訊全片只算一次，30 秒的混音圖只要約 1 秒 [實測]，成本可以忽略。
- **疊加順序：素材 → LUT → 圖卡 → 顆粒。** 圖卡放在 LUT 之後，品牌色才不會被調色改掉；顆粒放在最上層，素材和圖卡才會「長在同一張底片上」。這是電影感的關鍵細節，Brief 沒有提到。
- **每段的快取鍵 = hash（段 IR + 素材指紋 + 預設庫版本）。** 改一個鏡頭，只有那個 B 段和相鄰的兩個 T 段會失效。這就是 `ct_patch` 的實作方式，不必另外寫一套局部重渲邏輯。

### 3.2 M3 實測數據（1080p30，60 秒素材）

| 測試 | 速度（× 即時） | 讀法 |
|---|---|---|
| 只解碼 | 41.8× | 解碼不是瓶頸 |
| 解碼 + VideoToolbox 編碼（無濾鏡） | 6.7× | 走 CPU 幀時的上限 |
| + 運鏡（scale eval=frame） | 6.7× | 幾乎免費 |
| + 顆粒 `noise` | 6.5× | 幾乎免費 |
| + `lut3d` tetrahedral | **3.3×** | **主要瓶頸** |
| + `lut3d` nearest | 4.9× | 預覽用 |
| 完整主幹（運鏡 + LUT + 顆粒）→ h264_vt | **1.9×** | 8 分鐘片約 4.2 分鐘 |
| 同上 → hevc_vt / libx264 veryfast | 1.7× / 1.5× | 硬體編碼優勢不大，瓶頸在濾鏡 |
| 4 / 6 段平行 | 2.2× / 2.2× | **平行沒用**：lut3d 已經多執行緒跑滿 CPU |
| 360p 代理（完整主幹） | 9.7× | 8 分鐘片預覽約 50 秒 |
| `xfade` 兩片段轉場 | 3.2× | 可以接受 |
| RGBA raw pipe 疊加（含 LUT） | 2.9× | Pipe 本身不是瓶頸 |
| ProRes 4444 疊加檔（不含 LUT） | 4.4× | — |
| 60 秒透明圖卡編碼：ProRes 4444 / VP9 alpha | 1.4× ／ 4.5×；65.6 MB ／ 0.3 MB | 圖卡很稀疏，用 VP9 更快更小 |
| 6 段 `concat -c copy` | 0.16 秒，1800/1800 幀 | ct_patch 拼接幾乎是零成本 |

**回答「怎麼用 Pipe 避免幾十 GB 暫存」：**
- 主幹（B 段）**完全不產生無損中間檔**，解碼後直接編成最終格式（固定 GOP、IDR 開頭、`-bf 0`），可以直接拼接。
- 圖卡**只渲染它出現的時間窗**。15 張卡約 60 秒，不是整支 8 分鐘。60 秒的 VP9 alpha 只有 0.3 MB，所以「pipe 還是檔案」對磁碟的影響不大。我的建議是**先用檔案**（可快取、好除錯），等實測顯示 HF 渲染快到讓磁碟 I/O 變成瓶頸再換 pipe。這是雙向門，隨時可以換。
- **真正的效能槓桿是 LUT。** 如果之後 1.9× 不夠用，升級路徑依序是：① 預覽用 nearest；② 自編 FFmpeg，加 libplacebo（Vulkan/MoltenVK）走 GPU；③ 寫一個小的 Swift/Metal 濾鏡程式，讀寫 raw pipe。M1 不做，先量真實素材再決定。

**FFmpeg 子程序一定要加 `-nostdin`。** [實測] 實驗時 FFmpeg 會讀走父程序的 stdin，讓後續腳本卡死，這是批次管線很常見的地雷。

### 3.3 單向門 / 雙向門

| 決定 | 門 | 說明 |
|---|---|---|
| CineDSL 語法 | **單向（偏）**：agent 提示與舊專案都會依賴它 | 考慮過 3 案：語意 JSON、TOON 表格、自創逐行 DSL。選 TOON：有官方解析器、長度與欄位驗證、LLM 熟悉。**逃生口**：DSL 底下有正規 JSON IR，兩邊可以無損互轉，文件帶 `v: 1`，提供 `ct migrate` |
| 核心語言 = Python（不是你預設的 TS） | 中（重寫成本高，但編譯器是純函式） | 5 個重依賴中有 4 個是 Python（faster-whisper、Silero、PySceneDetect、librosa；OTIO 也是 Python 優先）。HF 用 Node 子程序呼叫。**逃生口**：IR 是 JSON Schema，TS 版可以共用 |
| HyperFrames 依賴 | 雙向 | 圖卡代號透過 adapter 對應；要換 Remotion 或自寫 renderer，只需改 adapter |
| 交接格式 OTIO | 雙向 | OTIO 是中介，FCPXML 和剪映草稿都只是 adapter |

---

## 4. CineDSL v1.0 規格

### 4.1 文件結構（合法 TOON，已用官方解析器驗證）

```
# 整行註解是合法 TOON
v: 1
rig: docu_cold
aspect: "16:9"
bgm: m01|duck=carve|snap=beat
shots[6]{at,vis,cam,cut,mg,sfx}:
  s01,v_hook,push.f,hard,title:華爾街不敢說的秘密,hit+riser
  s02,b_nyse,pan.r,j.4,_,amb
  s03,img_fed,para,whip.l,hl:隱藏負債 4.2 兆;1929,whoosh+paper
  s04,v_host,punch,l.3,lt:聯準會季度報告,pop
  s05-s06,b_chart,hand,zoom,line:2022=100;2024=240;2026=580,tick
  _~4,v_outro,pull.s,burn,cta:訂閱追蹤深度解析,braam
```
[實測] 官方解析器讀取成功，6 列，全文 222 tok。官方解析器能接受儲存格裡沒加引號的 `:`；`ct fmt` 會輸出加引號的正規形式。

### 4.2 欄位文法

| 欄 | 意義 | 文法 | 例 |
|---|---|---|---|
| `at` | 這一鏡「跟著什麼走」（時間錨點） | `sNN`（句）｜`sNN-sMM`（句段）｜`_~秒`（無口播）｜`bNN-bMM`（拍點段，蒙太奇用） | `s05-s06`、`_~4`、`b12-b16` |
| `vis` | 畫面素材 | `id` ｜ `id@入點秒` ｜ `talk`（回到主口播機位） | `b_nyse`、`v_host@12.5` |
| `cam` | 運鏡 | `push.s/f` `pull.s/f` `pan.l/r` `tilt.u/d` `punch`(115%) `punch2`(130%) `hand` `shake` `para`(2.5D) `static` `auto` | `push.f` |
| `cut` | **進入這一鏡**的方式 | `hard` `j.N` `l.N`（N = 0.1 秒單位）、`whip.l/r` `zoom` `glitch` `luma` `burn` `dip` `match` `gl:名稱` | `j.4` = 聲音提早 0.4 秒 |
| `mg` | 動態圖卡 | `類型:參數;參數` ｜ `_` | `line:2022=100;2024=240` |
| `sfx` | 音效 | `名稱+名稱`，可加 `@cut`（預設）`@mid` `@end` | `whoosh+paper` |

設計重點：
- **每一列都不寫時間數字。** 時長由 `at` 指向的口播片段推導，AI 寫的是「這句話配什麼畫面」，不是毫秒。
- **`rig` 一次掛整套風格**：LUT、顆粒強度、字體、字幕樣式、混音曲線、預設緩動曲線 `cubic-bezier(0.22,1,0.36,1)`。
- **空值用 `_`，不用 `-`。** `-` 在 TOON 會被當成清單標記而強制加引號，徒增 token。[實測]

### 4.3 代號字典（v1 起始集，`ct_catalog` 按需查）

- **rig**：`docu_cold`、`clean_bright`、`print_warm`、`fin_contrast`
- **mg**（對應 HF 目錄元件 [查證]）：`title`→headline-slam、`lt`→lt-clean-bar 等 12 款、`hl`→marker-highlight + 背景壓暗、`line`/`bar`→data-chart / animated-bar-chart、`count`→count-up、`chapter`→titlecard-lockup、`quote`→testimonial-card、`split`→comparison-split、`xpost`→x-post、`news`→news-ticker、`cta`→cta-close、`cap`（逐字字幕）→caption-editorial-emphasis 等 25 款
- **cut 的 GLSL 層**（gl-transitions，MIT）：`whip.*`→WhipPan、`zoom`→CrossZoom、`glitch`→GlitchMemories、`luma`→LuminanceMelt、`burn`→FilmBurn、`warp`→CrossWarp
- **sfx 類別**：`whoosh` `whoosh.h` `hit` `riser` `pop` `paper` `tick` `shutter` `braam` `amb` `type`

### 4.4 `ct lint` 規則（一行一錯，約 15 tok）

格式：`代碼 r列.欄 "值" 訊息 → 建議`，例：`E001 r3.cut "whip_x" unknown → whip.l|whip.r|wipe`

| 碼 | 檢查 |
|---|---|
| E001 | 未知代號（附編輯距離最近的 3 個候選） |
| E002 | 素材 ID 不在 manifest |
| E003 | `at` 錨點倒序、重疊或跳號（漏用的句子要明確寫 `drop: s07,s08`） |
| E004 | TOON 列數或欄數不符（解析器原生錯誤，改寫成短格式） |
| E005 | J/L 偏移大於相鄰鏡長的 40% |
| W101 | 超過 6 秒沒有任何視覺狀態改變（自動建議補 `hand` 或 `punch`） |
| W102 | 鏡長變異係數 < 0.25（節奏呆板） |
| W103 | 同一轉場連用超過 3 次；非 `hard` 的轉場占比超過 30%（轉場過度是廉價感的頭號來源） |
| W104 | 音效密度超過每分鐘 N 個（依 rig 而定） |
| W105 | 圖卡同時超過 1 張，或圖卡與 punch-in 同一鏡衝突 |
| I201 | 節奏報告：ASL、σ、最長靜止秒數、轉場和音效的重複率 |

### 4.5 Token 實測（回答 Q2）

測試片：60 鏡、15 張圖卡、43 個音效、120 句口播、1,729 字，約 6.8 分鐘（產生器想湊 8 分鐘，但句長取樣只到 410 秒）。Tokenizer 用 **o200k**（GPT-4o 系列）當代理指標，Claude 的 tokenizer 數字會不同，但**倍率可以參考**。[實測]

**AI 要寫出的時間軸（輸出端）**

| 格式 | Tokens | 相對 CineDSL |
|---|---:|---:|
| 顯式時間軸 JSON（pretty，含關鍵幀與毫秒） | 25,539 | 18.1× |
| 同上 minified | 17,384 | 12.3× |
| Remotion TSX（**未計**元件原始碼，實際更多） | 9,616 | 6.8× |
| 語意 JSON（同樣用預設代號，minified） | 2,242 | 1.6× |
| **CineDSL (TOON)** | **1,410** | 1.0× |

**AI 要讀的素材索引（輸入端）**

| 格式 | Tokens |
|---|---:|
| WhisperX 字級 JSON | 72,023 |
| **manifest.toon（句級 ID + 鏡頭標籤）** | **3,578**（約 1/20） |

**解讀：** 輸出端 1,410 tok 對任何模型都很便宜。整個剪輯迴圈真正的 token 成本有三塊：讀 manifest、讀 lint 錯誤、看片。這三塊的設計分別是：句級 ID、一行一錯、單張接觸表圖。所以 TOON 的貢獻是「穩定、可驗證的表格」，省 token 的主力是語意壓縮。

---

## 5. 資產彈藥庫與 `cinetoken init-assets`（回答 Q3 + 補充規格）

### 5.1 授權分層

| 包 | 內容 | 來源與授權 | 狀態 |
|---|---|---|---|
| **Core Open**（可再散佈，隨 repo 或 init 下載） | 轉場 shader | gl-transitions，MIT（2 款 BSD） | [查證] |
| | LUT | **程式數學生成**（colour-science BSD-3 輔助計算），產出物屬本專案 | [推論] 最乾淨的路 |
| | 顆粒板 | init 時用 FFmpeg 生成 | 自產 |
| | UI 音效 | Kenney Interface / Impact Sounds，CC0 | [待核] 直連 ZIP 網址 |
| | 字體 | Noto Sans/Serif TC、jf 粉圓、LXGW WenKai TC，皆 OFL-1.1（可隨程式散佈，不可單獨販售） | [待核] 各版本授權檔 |
| | whoosh / riser / hit | Freesound **僅限 CC0 篩選**，用 API 抓 | [待核] 下載原檔可能需要 OAuth2，需要你申請 API key |
| | 翻紙 / 快門 | BigSoundBank | [待核] 授權條款 |
| **Local Pro**（只放本機，**永不提交**） | 99Sounds、Sonniss GDC Bundle、Grainzilla | 允許免費商用，但**禁止再散佈** | [待核] 各包條款 |

`.gitignore` 預設排除 `~/.cinetoken/assets/pro/`。`registry.toon` 每筆資產都記錄 `src` 和 `license`，`ct lint` 會檢查成片用到的資產授權欄位。

### 5.2 `registry.toon` schema

```
assets[3]{id,cat,file,dur_ms,anchor_ms,anchor,lufs_s,license,src}:
  whoosh_fast_03,whoosh,sfx/whoosh_fast/03.wav,812,402,peak,-18.2,CC0,freesound:123456
  hit_sub_01,hit,sfx/hit_sub/01.wav,1450,8,onset,-12.0,CC0,kenney:impact
  riser_short_02,riser,sfx/riser_short/02.wav,2200,2050,peak,-16.5,local-pro,99sounds
```

### 5.3 錨點偵測（補充規格的重點，已做原型）

**錨點類型依音效類別而定**，不能一律取「能量最高點」：

| 類別 | 錨點 | 原因 |
|---|---|---|
| whoosh | RMS 包絡峰值（10 ms 窗、3 點平滑） | 風聲最響的一刻要對準切點 |
| riser | 峰值，通常接近尾端 | 拉升音的頂點要咬在切點上，所以要往前推整整一個 riser 的長度 |
| hit / braam / pop | **起音點（onset）**（≥ 峰值 -6 dB 的第一幀） | 打擊音的「瞬間」比峰值早，用峰值對齊會晚半拍 |

[實測] 原型 `research/ffmpeg/anchor.py` 只用 FFmpeg `astats`，不依賴 numpy：
- 合成 whoosh：真實峰值 540 ms，偵測到 520 ms（誤差 -20 ms，小於 30fps 的 1 幀）
- 合成 hit：真實起音 50 ms，偵測到 60 ms

**處理順序（重要）：** 解碼 → 單聲道分析 → **以相對峰值 -60 dB 為門檻裁頭** → 保留 10 ms 前導 → 以短期 LUFS 正規化到類別目標 → 峰值天花板 -3 dBFS → **最後才算 anchor_ms**。
[實測] 用 Brief 的固定 -50 dB 門檻，會把 whoosh 前段 190 ms 的漸強裁掉，峰值從 420 ms 變成 230 ms。

**為什麼不是只做峰值正規化到 -3 dB：** 峰值相同的兩個音效，聽起來的響度可能差 10 dB 以上（短促的 hit 對上綿長的 riser）。所以先依**短期響度**對齊類別目標，再用 -3 dBFS 封頂。

### 5.4 `import-pack` 自動分類

1. 先依檔名與資料夾的關鍵字分類，中英對照（whoosh/swoosh/風聲、impact/hit/撞擊…）。
2. 關鍵字對不上時，用音訊特徵判斷：時長、起音斜率、頻譜重心、包絡形狀。例如「起音陡且短」判為 hit，「單調上升且長」判為 riser。
3. 信心低的檔案放進 `_unsorted/`，**不猜**，讓你手動歸類。

### 5.5 變體輪替（取代「微擾防指紋」）

同類別內做**不重複洗牌**（shuffle-bag），保證同一支片裡相鄰兩次不抽到同一個變體。Pitch ±2% 只用在同一個變體 30 秒內重複出現時，避免聽覺疲勞，**預設關閉**。

---

## 6. 分階段藍圖（回答 Q4）

每個里程碑都有**可自動驗證的驗收標準**，照 poteto 原則：能測的就不寫成 prose。

### M1｜核心 CLI + 音畫快剪（先做）
- `uv` 專案（Python 3.12），`ct ingest`：faster-whisper 字級時間戳、Silero VAD 標記氣口、PySceneDetect，輸出 `manifest.toon`
- CineDSL 解析器（官方 TOON 解析器 + pydantic schema）、`ct lint` E001–E005、`ct fmt`
- 編譯器 → Segment Graph → FFmpeg B 段：hard/J/L 切、運鏡預設（含緩動）、LUT、顆粒
- 連續音訊軌：J/L 偏移、人聲鏈、BGM 分頻挖谷、兩階段 loudnorm
- `ct preview`（360p + 接觸表）、`ct render final`、段快取 + concat
- `init-assets` Core v0：生成 LUT、顆粒板、Kenney UI 音效、字體
- **驗收**：
  - 拼接後幀數 = 理論值
  - 8 分鐘音畫漂移 < 1 幀
  - 響度 -14 ± 0.5 LUFS，TP ≤ -1.0 dBTP
  - 8 分鐘口播的 manifest ≤ 4k tok
  - 改一鏡重渲 < 10 秒
  - 用**一支你的真實素材**（3–5 分鐘）跑完全流程

### M2｜轉場 + 混音工程
- 轉場兩層：`xfade` 層 + GLSL 層。**先做 spike 比較** HF `shader-transitions` 和自寫 headless WebGL runner 的速度，再二選一
- SFX registry 加 anchor_ms、shuffle-bag、`import-pack`
- Room tone 鋪底、librosa 拍點網格 + `snap=beat`、變速坡道
- **驗收**：
  - SFX 錨點對齊誤差 ≤ 1 幀
  - 轉場段可單獨重渲
  - 挖谷深度與頻段由自動測試量測（沿用本次方法）

### M3｜HyperFrames 動態圖卡引擎
- 先升級 Node 到 22.19+（你目前是 20.19.4，**HF 跑不起來**）[實測]
- mg 代號 → HF 元件 adapter（15 款起步，每款都有參數 schema 和範例）
- 圖卡時間窗渲染成 alpha → 疊回 B 段。用實測數據決定走檔案還是 pipe
- 逐字重點字幕（直接用 manifest 的字級時間）、以人臉為錨的 punch-in（macOS Vision 或 MediaPipe）、9:16 智慧重構圖
- **驗收**：
  - 15 款圖卡各有 golden frame 快照測試
  - 字幕與語音偏差 ≤ 2 幀

### M4｜節奏健檢 + Agent 介面
- `ct lint` W1xx / I201 節奏報告，`ct_patch`
- MCP server（FastMCP），只開 4 個工具；**工具定義總長 ≤ 600 tok**，量測寫進 CI
- Skill ≤ 60 行，加上 OTIO / FCPXML 匯出（可再加剪映草稿 adapter）
- **消融評估**：A/B/C 三條件 × 3 次重複，兩兩盲評並交換位置，預先登記刪減門檻
- **驗收**：
  - Resolve（免費版）能匯入 `.otio` / `.fcpxml`，剪點誤差 0 幀
  - 消融報告產出，未達門檻的 Skill 段落已刪除

---

## 7. 需要你拍板的事

1. **目標使用者與片型。** 我從範例推斷是「你自己做中文財經／紀實類 YouTube 長片，以真人口播為主、B-roll 為輔」。如果是數字人、純旁白無臉頻道，或 Shorts 為主，M1 的優先順序會不同。
2. **核心用 Python**（偏離你的 TS 預設，理由見 §3.3）。HF 那層用 Node。
3. **YPP 定位改成「節奏工藝健檢」**，拿掉「消除指紋」的設計（§0 第 5 點）。
4. **M3 前把 Node 升級到 22.19+**，可能影響你其他用 Node 20 的專案。

---

## 附錄 A：重現實驗

```bash
cd cinetoken/research/toon && npm i && node bench.mjs && node t.mjs && node t2.mjs
cd ../ffmpeg && python3 bench.py && python3 iso.py && python3 par.py && python3 anchor.py whoosh.wav peak
```
（FFmpeg 實驗需要的測試素材，在 `bench.py` 開頭用 `testsrc2` / `mandelbrot` 生成。）

## 附錄 B：本次修正過的自我錯誤

- 第一次量 BGM 挖谷只量到 -1.2 dB，原因是**量測方法錯了**：180 Hz 的人聲漏進量測頻帶。改成只量 BGM 床後，得到中頻 -6.8 dB、低頻和高頻 0.0 dB，挖谷是有效的。
- 我原本假設「單次 loudnorm 會抹平挖谷」，實測**不成立**（三種處理方式都是 -6.7 至 -6.8 dB）。仍然採用兩階段 linear 模式，理由是**輸出可重現**，不是因為它比較安全。

## 來源

- 貼文：[阿阳 @2363yzzy](https://x.com/2363yzzy/status/2128993502004703563)、[lauren @poteto](https://x.com/poteto/status/2128595523787431957)
- [YouTube 營利政策（Inauthentic content）](https://support.google.com/youtube/answer/1311392)
- [YouTube Blog：2027 YPP 變更](https://blog.youtube/news-and-events/youtube-partner-program-updates-2027-new-opportunities-earn/)
- [HyperFrames](https://github.com/heygen-com/hyperframes)、[TOON](https://github.com/toon-format/toon)、[TOON Spec](https://github.com/toon-format/spec/blob/main/SPEC.md)
- [gl-transitions](https://github.com/gl-transitions/gl-transitions)、[ffmpeg-gl-transition](https://github.com/transitive-bullshit/ffmpeg-gl-transition)
- [Remotion 授權 FAQ](https://www.remotion.dev/docs/license/faq)、[Remotion 定價](https://www.remotion.dev/docs/license/pricing)
- [Resolve 21.1 加入 MCP（Digital Production）](https://digitalproduction.com/2026/09/08/resolve-21-1-adds-mcp-and-finally-gets-presets/)、[CG Channel](https://www.cgchannel.com/2026/09/blackmagic-design-releases-resolve-21-1/)
- [SeeCut](https://github.com/YeJe-cpu/SeeCut)、[Editroom](https://github.com/robbietilton/Editroom)、[OpenTimelineIO](https://github.com/AcademySoftwareFoundation/OpenTimelineIO)

## v0.2 實作差異（2026-12-05）

- **轉場不用 GLSL，改用 numpy**（`fx.py`）。轉場窗口是獨立的 segment，以剪點為中心，兩側內容用同一個 shot-time resolver 產生，所以運鏡能穿過轉場而不跳。
- **圖卡用 HTML/CSS，在系統 Chrome 中逐幀 seek**（`mg.py`），不用 HyperFrames。原因有兩個：HyperFrames 需要 Node ≥ 22.19，本機是 20；而 seek 本身就是確定性的。
- **2.5D 視差用 Depth-Anything V2 small ONNX，在 CPU 上算**（`parallax.py`）。前景先膨脹再 remap，避免邊緣撕裂。
- **CineDSL v2 新增三種寫法**：
  - 子句錨點 `sNN:k/n`，切點吸附到字間停頓。
  - 分割畫面每側各自帶選項 `a|still+b`。
  - 原片引用 `|quote:d`，引用音訊另走 fx bus，也會觸發音樂的 sidechain 壓低。
- **合理使用防護改在 lint 實作**（E301/E302/E303/W306/W307/I305）。它是剪輯紀律，不做任何 Content ID 規避。
- **agent 介面**：MCP（10 個工具）、`skills/` 下 5 個 skill、`ct init` 產生 AGENTS.md 和 .mcp.json。
