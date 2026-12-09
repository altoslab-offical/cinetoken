# CineToken v1.5：對標頂級創作者（2026-12-09）

Tommy 的要求：把剪片軟體做到能應付之後任何剪片需求，並用 QA 驗證「用這個工具剪的片，剪輯手法能跟 MrBeast 這種頂級 KOL 匹敵」。

## 產品鏡頭

| | |
|---|---|
| Who | Antigravity／Claude 替 Tommy 剪四類片：Ray 實況主、電影解說、韓漫二創、美國聯盟行銷商品片 |
| What | 之前沒有客觀尺可以回答「剪得夠不夠頂級」；字幕、人臉構圖、節拍、韓漫／商品素材處理都缺 |
| Must | 量得出來的對標基準（B1）；MrBeast 風逐字字幕；人臉追蹤運鏡；四類各一條可用流程 |
| Metric | 樣片對參考創作者平均值的達標項數（17 項剪輯語法指標） |
| MinVal | 四類各剪一支樣片，跑 `ct bench` + `ct qa --render` |

## 新功能

| 功能 | 用法 |
|---|---|
| 對標量測 | `ct bench video.mp4 --vs mrbeast_shorts`；`--save NAME` 從參考片建 profile；header `bench: <profile>` 讓 `ct qa` 出 B1（只建議、不擋） |
| 內建 profile | mrbeast_long、mrbeast_shorts、ref_streamer、ref_recap、ref_manhwa、ref_product（只存數字，參考影片量完已刪） |
| 逐字彈跳字幕 | `burn_subs: pop`：1–3 字、當前字黃色、2 幀彈入；每句自動挑不擋臉、不擋圖卡的位置（C5 用同一份位置驗） |
| 人臉運鏡 | `punch_face`、`push_face`（眼睛對到 40% 高）、`zoom_to:x:y[:z]` |
| 實況主版型 | `+facecam`：上 38% 人臉、下方遊戲畫面 |
| 7 種 look | `+teal_orange` `+bleach` `+sepia` `+bw` `+pop_color` `+grain` 等，疊在 LUT 之後 |
| 節拍對齊 | `bgm: id|snap=beat`：硬切移到音樂拍點（≤0.15 s，不產生 <0.45 s 的鏡頭；J/L 切與轉場不動） |
| 降噪 | header `denoise: on`（afftdn） |
| 精華挑選 | `ct hype vod_id`：用音量、起音、反應詞、語速找出最強的 12 段，不必讀整份逐字稿 |
| 韓漫 | `ct panels strip.png` 依留白切格；`scroll_down/up` 長圖捲動；`speed_lines`、`impact_burst` |
| 商品 | `ct cutout img.jpg` 去背（macOS Vision）+ 漸層卡；`price_tag` `star_rating` `pros_cons` `buy_cta` `compare_vs` |
| 新 mode | movie-recap、manhwa-recap、affiliate-product；shortform-viral、variety-streamer、highlight-edit 升為 ready |

## 量測方法（bench.py）

- 17 項計分指標：每分鐘切數、平均／中位鏡長、<1 s 鏡頭比例、最長鏡、每分鐘視覺事件、第一刀時間、前 30 s 切數、
  鏡內動態、飽和度、亮度、有臉秒數、有字秒數、前 3 s 有字、語音比例、靜音比例、每分鐘音效事件。響度只顯示不計分。
- 門檻：下限 = 參考平均 × 0.80，上限 = 參考平均 × 1.25；「區間」型指標用參考 min/max 外擴 15%（至少 ±30%）。
- 切點偵測：RGB 差 ≥ 38，或「亮度結構相關性 < 0.45 且 RGB 差 ≥ 4」。後者是 v1.5 收尾時加的：暗場電影的硬切
  RGB 差常只有 10–20，舊偵測把 1.6 s 的鏡頭量成 4.7 s。人工抽查 6/6 新增切點都是真切。全部參考 profile 已用新偵測重量。
- `active_region()` 去掉靜態模板外框（16:9 外框包 9:16 影片），否則商品片量到 0 切。
- 記憶體：10 分鐘影片峰值約 617 MB（uint8 幀、2000 幀分塊、10 s 分塊 flux、`jobs.heavy` 排隊）。

## 驗證結果（2026-12-09，OBSERVED）

| 樣片 | 對標 | 達標 | 沒達標的項 |
|---|---|---|---|
| Ray Short（37 s, 9:16） | mrbeast_shorts | 16/17 | <1 s 鏡頭 68%（素材本身有內部剪接） |
| Dune 2 電影解說（38 s） | ref_recap | 14/17 | 亮度 0.14（電影本身暗）、文字 11%、<1 s 鏡頭 26% |
| 韓漫（15 s，合成格） | ref_manhwa | 14/17 | 前 30 s 切數、<1 s 鏡頭、亮度 |
| 商品（10 s，Apple 圖示當商品） | ref_product | 14/17 | 無人臉、靜音 13%、<1 s 鏡頭 |

- 測試：快速 358 項 + 慢速 8 項全過。
- Ray Short `ct qa --render`：PASS，style 3/5。
- 樣片：`../CINETOKEN_V15_SAMPLES/`，分數在 `bench_scores.txt`。

## 誠實的限制

- B1 量的是「剪輯語法」（節奏、字、臉、聲音密度）。MrBeast 的點子、製作預算、拍攝素材，工具給不了。
- 參考 profile 樣本少：MrBeast 長片 3 支、Shorts 4 支，其他類型各 1 支。單支參考的區間偏窄，數字當方向，不當法律。
- 韓漫與商品樣片沒有真實素材（用合成格、系統圖示），流程通了，但美感要用真素材再看一次。
- 功能清單參考剪映／CapCut 公開的特效分類整理，未複製任何素材。
