# VidClean V4 Quality-First 架構規格書（Opus 5.5 審查簡報）

> 狀態：`REVIEW_READY`（透過 `/grill-me` Q1–Q5 與 Tommy 鎖定；尚未動程式碼，待 `/compact` 後切至 **Claude Opus 5.5** 進行最終架構把關再進入 Phase 1 實作。）
> 日期：`2026-12-21`｜硬體基準：Apple M3 16GB（一次僅允許 1 個 MPS 程序）

---

## 1. 鑑識摘要：為何 Video 12 成功，以及 `10767` / `18149` 踩到的真實缺陷

### Video 12（`12_神瞳觉醒_EP1_clean.mp4`，`720×1254`，`30fps`，`207.9s`，`6,238f`，Dec 19 `02:37`）
- **原片難度完全不同**：直屏、**無中央飛入橘子 bumper**、僅單側左上角標（`416×144`）、浮動標較小且高不透明（`103×205, max_alpha=0.68, valid=100%`）。
- **當時做法**（commit `b6f7894` & `transcript_full.jsonl` L1333/L1360/L1476）：全片 ~30 分鐘純時序 `ProPainter` + `16.4%` 緊緻筆畫遮罩 + `_harmonize_inpaint_patch` + `ocr_audit(step=3)`（2,080 幀）+ 100% 逐幀閃動掃描（`spikes > 15 = 0`）。

### 後續影片（`10767` `2m16s` 橫屏、`18149` `2m51s` 動漫）暴露的 7 個真實缺陷
1. **`0:01 / 1:01 / 2:01` 橘子飛入漏清**（`f=29..32`、`1830..1832`、`3629..3632`，每處 4 幀 `0.13s`）：`pad_pre=12` 從 `a-12=33` 才開始清，硬切掉 `a-16` 進場橘子。被 1 fps MP4 `read_file` 與 `step=15` 純文字 OCR 雙重漏抓；30fps 全幀掃描 14 秒即抓出全部 3 處。
2. **`0:02` 中央 bumper 果凍晃動**：v3.5 把時序 `_MovingProPainterRunner` 換成單幀 `_BatchedLamaMPS`，導致逐幀重畫不連續。
3. **`0:05` 臉頰透明殘影**：在 H.264/HEVC 4:2:0 DCT 有損片源上用物理反解 `inpaint`（`(I - a*W)/(1-a)`）當最終輸出，1–2px 字邊必閃。實測 7.5s A/B：`inpaint` `logo_flicker_ratio=1.224`（FAIL）、`lama_tight` `1.166 / max_jump=4.941`（FAIL）、**`propainter` `1.116 / max_jump=1.216`（PASS）**。
4. **`0:40` 鏡像 `huangguoai.com` lead-in 漏清**（`f=1202..1222`）：`_compute_present_mask` 在 `>30f` 錨點空隙後丟掉前導幀（已在工作樹補 `±30f` 擴張 + 回歸測試，`max_grad_corr 0.954 → 0.040`）。
5. **`1:08` 嘴巴抹平 / `0:05` 閉眼**：舊 `sprite_pp_masks`（`close_11 + FILLED + convexHull + dilate 15`）把整塊臉塗成磚塊，丟光筆畫間真實五官。改用細筆畫原生遮罩（`alpha > 0.035, dilate(7,7)`, `512×256, scale=0.85`）後，真實張眼、睫毛與說話嘴型完全恢復（已在工作樹鎖定）。
6. **`10767` 原片燒死的第三方浮水印**：`荔枝短剧 lizdj001.com`（正/鏡像皆有，如 `f=2970`, `f=3255` 及手機畫面左上角）。
7. **多代 H.264 重編碼畫質折損**（`fidelity PSNR=36.94, SSIM=0.9697, max_bgr_drift=6.17`）：`run_tracked_dual` → `bumper._stream_replace` → `touch_up` 各自做一次有損編碼，並出現 `lag=±1` 幀偏移。

---

## 2. `/grill-me` 已鎖定決策（Q1–Q5）

| 題目 | 鎖定決策 |
|---|---|
| **Q1 協作與上下文** | 先輸出本精簡規格書 → `/compact` → UI 切換至 **Claude Opus 5.5** 審查架構後再動工 |
| **Q2 品質 vs 速度** | **兩階段路線**：**Phase 1 純品質優先**（2 分鐘 720p 允許 20–30 分鐘，零妥協產出黃金基準）；過關後才進 **Phase 2 衝 `< 5 分鐘`**（強制回歸對標 Phase 1 零退化） |
| **Q3 清除範圍** | **預設「全站短劇品牌清除」**：黃果 4 種浮水印＋任何泛用 `.com/.cn/.tv/.net` 網址與 `短剧\|漫剧\|剧场` 字樣（正/鏡像皆清，含 `荔枝短剧 lizdj001.com`），嚴格保護對白字幕 |
| **Q4 品管防呆迴圈** | **0-Token 本地 30fps 硬門檻 + Auto-Heal（最多 2 輪局部 ProPainter 補修）**；未全過必須 `exit != 0`（嚴禁假 PASS）；最後自動生成一張高密度放大檢驗圖供 AI 低 token 抽查 |
| **Q5 驗收與交付順序** | Phase 1 鎖定 **真人 `10767`（全清含荔枝短剧）＋動漫 `18149`** 兩支 2 分鐘片 → Tommy 手機親眼驗收 → 先交付可重跑公開 repo `altoslab-offical/cinetoken`（含一鍵安裝、`AGENTS.md`/`HANDOFF.md`、`ZERO_HITS`）→ 再進 Phase 2 加速 |

---

## 3. V4 品質優先架構藍圖（6 大模組）

- **M1 — 動態 30fps Bumper 邊界（`bumper.py`）**
  - 以時域中值背景為基準，自偵測視窗向前掃最高 `60f`、向後掃最高 `36f` 抓取瞬時橘黃圓球／芒果（`H∈[8,40], S≥140, V≥160`），自動展開 `[first_orb - 6, last_orb + 6]`。
  - 全程使用時序 `_MovingProPainterRunner` + `y_band` 人臉保護（嚴禁單幀 LaMa 取代）。
- **M2 — 細筆畫時序浮動標（`tracked_dual.py`）**
  - 零雲霧 DIS-flow donor sprite + `±30f` `_compute_present_mask` + 細筆畫 `sprite_pp_masks`（`alpha > 0.035, dilate(7,7)`，**禁 `close_11`/`FILLED`/`convexHull`**）+ `512×256, scale=0.85` ProPainter。
- **M3 — 動漫霧面玻璃膠囊（`pill_dual.py`）**
  - 針對 `18149` 評估「Stage-1 中性玻璃物理反解去半透明黑底 + Stage-2 細筆畫時序 ProPainter 去白字」，確保平塗漸層與角色線條無灰塊、無閃爍。
- **M4 — 全站短劇泛用二次清除（`brand_ocr.py` + `touchup.py`）**
  - 正向 + 水平翻轉（`cv2.flip`）雙向 Apple Vision OCR，偵測 `.com/.cn/.tv/.net` 網址與 `短剧|漫剧|剧场`（排除底部對白字幕帶與真實手機對話 UI），同鏡頭追蹤區間後走時序 ProPainter 清除。
- **M5 — 單次最終編碼架構（Single-Encode Compositing）**
  - 中間階段（`tracked_dual` → `bumper` → `pill`/`secondary brand` → `auto-heal`）統一走無損／`FFV1`（或 patch-map 疊合）避免多代 H.264 劣化，最後只做**唯一一次 `CRF 16 BT.709`** 編碼（目標 `PSNR > 42 dB`, `lag == 0`）。
- **M6 — 0-Token 30fps 零盲區硬門檻 + Auto-Heal（`verify.py` + `pipeline.py`）**
  1. **Gate 1（100% 30fps, `step=1`）**：瞬時橘黃圓球與 bumper 殘留掃描（目標 `0` 幀命中）
  2. **Gate 2（100% 30fps, `step=1`）**：軌跡＋轉場 `±40f` 梯度相關性漏清掃描（`0` 幀 `>= 0.22`）
  3. **Gate 3（`step=3` 密集雙向 OCR，對標 Video 12）**：黃果＋泛用短劇品牌／網址（`0` 命中）
  4. **Gate 4（Anti-Voldemort 細節門檻）**：筆畫間非浮水印縫隙之 Laplacian 方差保留率
  5. **Gate 5（Auto-Heal 最多 2 輪）**：自動擷取失敗區間送 ProPainter 局部補修並重跑受影響門檻；第 2 輪後仍失敗 → **硬 `exit != 0`**
  6. **Gate 6（密集證明圖）**：自動輸出高密度 15–30fps 放大 contact sheet（每段 bumper `a-20..a+10` 每 2 幀、每個 logo lead-in、最低細節幀），供最終 ~2k-token AI 人工目檢。

---

## 4. 請 Claude Opus 5.5 審查的 4 個關鍵設計問題

1. **Bumper 高速進場橘球（M1）**：`f=29..32` 橘球跨臉或單幀位移 `>100px` 時，改用逐幀瞬時色差 `|I - med_bg|` + 緊緻膨脹遮罩，還有哪些邊界誤傷或漏抓風險（例如橘色衣服／手機殼）？
2. **泛用第三方品牌 vs 手機 UI / 字幕（M4）**：要穩定抓出正／鏡像 `荔枝短剧 lizdj001.com` 且**零誤傷**真實微信聊天文字與台詞字幕，最乾淨的規則組合是什麼（重複出現率、半透明特徵、外框輪廓、位置穩定度）？
3. **動漫 `18149` 霧面玻璃膠囊（M3）**：在 Phase 1 不限時前提下，移除「半透明深色玻璃膠囊 + 亮白字」的最佳無灰塊、無閃爍路線是什麼（兩階段 unblend+ProPainter vs 純細筆畫／整塊膠囊時序 ProPainter）？
4. **Gate 盲區與 M3 單次無損管線（M5/M6）**：Gate 1–6 還有什麼肉眼明顯瑕疵可能漏網（例如 `< 0.22` 的淡影、ProPainter 時域微閃、遮罩邊緣 halo、動態嘴巴導致 raw `flicker_ratio` 誤報）？另外在 16GB M3 上用 `FFV1`（或無損 patch list）做單次最終 `CRF 16 BT.709` 編碼，哪個記憶體與磁碟開銷最穩？

---

## 4.5 Opus 5.5 審查定案（2026-12-21，已據此實作 `src/vidclean/v4/`）

### Q1 M1 橘球 — 規格的 `|I - med_bg|` + `S≥140,V≥160` 兩處都是錯的
- **觀測事實**：`10767` 橘球不是 4 幀，是 `f=27/28` 半透明淡入 → `f=29..54` 掠過臉頰、停在頭頂盤旋 → `f=55` 炸成 swirl 進 bumper（約 28 幀）。`f=1827..1845`、`f=3629..3661` 同型。桌上還有一支**橘色手機**（正是你擔心的誤傷物）。
- 時域中值背景在她轉頭時整片臉都是殘差 → 臉部誤傷；`S≥140,V≥160` 會漏掉淡入幀（半透明時飽和度被背景稀釋）。
- **定案**：參考幀 = **DIS 光流 warp 後的 t±4/±8 中值**（跟著場景動的東西殘差≈0，橘色手機/衣服天然歸零）× 橘黃色 × 緊緻形狀 × **≥3 幀軌跡連結**，且軌跡必須「始於 bumper onset 之前、終於 onset 附近、中位速度 ≥4px/f」才算球（swirl 粒子歸 bumper.py；靜態角標被速度門擋掉）。淡入/淡出靠軌跡外插 + 降門檻（殘差≥9、S≥40）補抓，再加 ±2 幀 guard。遮罩 = 固定半徑（強偵測中位數）圓 + 運動掃掠膠囊（蓋 motion blur）+ 葉子上延；**獨立於 bumper ROI**（球會飛出 bumper 框）用原生解析度時序 ProPainter 補。

### Q2 M4 第三方品牌 — 「OCR 規則組合」本身就是錯的問題
- **觀測事實**：`荔枝短剧 lizdj001.com` 是**鏡像、白字暗邊、線性漂移**（`vx=1.5625, vy=0.875 px/f`，每 1800f 從左上角出發斜穿全畫面，`f≈976..1712`、`f≈2776..3512` 兩趟），跨剪接點連續；只有在亮手機畫面上 OCR 讀得到，在臉/頭髮上 NCC 只有 0.2–0.5 → **OCR 召回率先天只覆蓋亮背景**，用 OCR 決定清哪裡必漏。
- **定案**：OCR（正向＋`cv2.flip`）**只負責 discovery**；清除只認「**glyph 模板鎖定**」：梯度 NCC 全片掃描 → RANSAC 擬合螢幕空間運動模型（靜止或等速）→ 移動型沿模型延伸整趟 → **跨 ≥2 個鏡頭存活**（浮水印穿越剪接點，台詞/UI 不會）。字幕/微信文字永遠不會被遮：它們根本對不上品牌字形模板。對白帶（`y≥0.80H`）只接受硬 URL 證據當種子。無法鎖定的命中**不做框塗抹**，直接留給 G3 硬失敗。

### Q3 M3 動漫玻璃膠囊 — 兩階段方向對，但順序與遮罩定義要改
- **觀測事實**：v3.5.5 proof 圖殘留青色外框 + Telea 糊塊 + 過亮 glow。根因：(a) 外框不在遮罩；(b) 殘留走 `cv2.inpaint(TELEA)` = 必糊；(c) unblend 套用到高頻 alpha 邊緣（4:2:0 chroma 半解析度 → 邊緣 ±4px 必錯）。
- **定案（Donor-first 三層）**：Tier A **真實像素 donor**（同鏡頭、膠囊移開時的同位置像素，flow 對齊 + 多 donor 中值 + ring 驗證；若遮罩碰字幕帶，donor 限同一句字幕期間）→ Tier B **只在平滑玻璃內部**做 unblend（距文字/外框 ≥3px luma、≥4px chroma）→ Tier C 剩下的文字/外框細筆畫走**時序 ProPainter（原生解析度）**。**禁 Telea、禁整塊膠囊 ProPainter**（靜態鏡頭無傳播源 → 灰塊）。

### Q4 Gate 盲區 + M5
- 盲區與補法：①單幀 `<0.22` 淡影 → **15 幀堆疊 NCC**（√N 提升 SNR，`≥0.12` 失敗）；②ProPainter 微閃 / 嘴巴誤報 → **用 RAW 算光流的 flow-compensated temporal error ratio**（真實嘴型被補償，只剩補洞閃爍）；③遮罩 halo → 改區 vs ring 的 Laplacian 保留率；④**lag 偏移** → 每個抽樣幀比對 raw `i-1/i/i+1`，最佳必須是 `i`；⑤所有 I/O 改 **ffmpeg 順序解碼**，全面禁止 `cv2.set(POS_FRAMES)`（HEVC/H.264 B-frame seek 不準就是 `lag=±1` 的來源）；⑥色彩：「CRF16 **BT.709**」對 `18149` 是錯的（來源 `smpte170m`），最終編碼一律**跟隨來源矩陣/range**。
- Auto-Heal 不能「同引擎再跑一次」（確定性 → 同樣失敗）：每輪遮罩擴張 + 更長上下文；OCR-only 命中不自動塗抹。
- **M5 定案：FFV1 `bgr0` 全 intra（.mp4 容器）**，實測 BGR→FFV1→BGR **0 誤差**（ffmpeg pipe 與 cv2 皆然），串流處理 RAM 近零、磁碟約數 GB/階段；patch-list 是 Phase 2 的提速題，不是品質題。最終只做一次 `libx264 CRF16 slow`。

## 5. 現有工作區與資產路徑（供零重複探索）

- **主專案（未提交 v3.5+v3.6 工作樹，44/44 unit tests OK）**：`tools/vidclean/`
- **Python 虛擬環境**：`tools/vidclean/.venv/bin/python`
- **測試原片與快取**：
  - 真人 `10767`：`/tmp/v_live_v35/raw_sfw.mp4`（`136.0s`, `4,082f`；sprites/traj 快取於 `<work>/`）
  - 動漫 `18149`：`/tmp/v18149_v35/raw_sfw.mp4`（`171.71s`）
  - 黃金直屏對照 `12`：`<local>/12_ref_clean.mp4`（`720×1254`, `207.9s`）
- **既有參考**：`<qa>/first_2s_every2f.jpg`（`f=29..32` 橘子證據）、`<qa>/ab_cheek_mouth.jpg`（細筆畫 vs 磚塊遮罩）、`<work>/ocr_audit_v36_final.jpg`（`lizdj001.com` 證據）、internal v3.6 handoff notes
