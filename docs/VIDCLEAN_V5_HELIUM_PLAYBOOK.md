# CineToken V5｜Astra 6.3 → Antigravity Gemini Helium 完整執行與驗收手冊

**交接日期：2026-12-22**  
**接手執行者：Antigravity / Gemini Helium**  
**目標環境：Apple Silicon M3、16 GB Unified Memory、macOS**  
**目前交付狀態：🔴 HOLD — 兩支 V5 候選影片均已產生，尚未符合正式交貨條件。**

---

> **Tommy 的最高原則**
>
> 1. 品質具有最高優先權。成品必須能直接交貨，讓正常觀眾看不出任何修復痕跡。
> 2. 完整保留原影片的畫質、流暢度、人物表情、頭髮、眼睛、嘴型、字幕、物件細節、音軌、幀數與色彩。
> 3. 浮水印、移動文字、飛球、插播、格紋、殘字、接縫、閃爍，任何一項仍可察覺，都必須繼續處理。
> 4. 在上述條件全部成立的前提下，盡可能縮短處理時間、降低記憶體與重算成本。
> 5. 不得透過降低解析度、降低幀率、放寬驗收門檻、跳過檢查，或隱瞞未解決問題來取得速度。
> 6. 自動化檢查與實際動態觀看都必須完成。任何一方發現真實問題，都具有阻止交貨的效力。

本手冊已依照指定 repo、09 時段主 session、八份子代理 session、現有 `/tmp` 產物、原始碼及實際影片的唯讀檢查結果整理。

**本次沒有修改程式碼、沒有重新轉檔、沒有建立或更新報告檔、沒有 commit、沒有 push、沒有發布影片。** 我額外對現有影片進行了唯讀解碼、雜湊、音訊封包、時間戳及畫質分析，找出前次交接紀錄未涵蓋的問題。

## 證據標記

全文使用以下標記，Helium 接手後必須沿用。

| 標記 | 意義 |
|---|---|
| **OBSERVED** | 本次直接讀取檔案、程式碼、影像或唯讀量測確認的事實 |
| **HISTORICAL** | 前次 session、子代理或歷史 log 記錄，可能屬於較早候選版本 |
| **INFERRED** | 依據現有證據推論，仍需實測確認 |
| **RECOMMENDED** | 我建議 Helium 接下來執行的方法與門檻 |
| **UNVERIFIED** | 尚未取得足夠證據 |
| **BLOCKER** | 未解決前不得宣告完成或正式交貨 |

下方所有會產生檔案、修補影片、執行測試、提交程式碼或操作 GitHub 的命令，都是**提供 Helium 後續執行的指引**，本次沒有執行這些寫入操作。

---

# 第一章｜目前精確交接狀態（Exact State Snapshot）

## 1.1 先讀這張表，避免接手後操作錯誤

這次交接最重要的發現，是前次留下的部分 QA 報告已經和最後一版影片脫離。

| 項目 | 10767 真人短劇 | 18149 動漫 |
|---|---|---|
| 候選 MP4 | 已存在 | 已存在 |
| V4 母帶 | 已找到 | 已找到 |
| 未處理的原始影片 | 未找到 | 未找到 |
| 現有 JSON verdict | `REVIEW` | `REVIEW` |
| JSON 與目前 MP4 SHA-256 一致 | ✅ | ❌ |
| 舊 JSON 格紋候選 | 20 段 | 122 段 |
| 舊 JSON 門檻 | 0.42 | 0.22 |
| **本次以現行程式唯讀檢查格紋候選** | **63 段** | **124 段** |
| 本次 G0 | **FAIL，1 個 lag 判定** | PASS |
| 本次完整解碼 | 4,082 / 4,082 | 4,123 / 4,123 |
| 音訊封包一致 | ✅ | ✅ |
| 影像 PTS 與封包 duration 一致 | ✅ | ✅ |
| 色彩 metadata | 與母帶一致 | 多出兩個 BT.709 標籤 |
| 本次抽樣 Fidelity | PASS | PASS |
| 動態肉眼全片驗收 | 未驗證 | 未驗證 |
| 新版 G1–G5 全部完成 | 未驗證 | 未驗證 |
| Portal 互動驗收 | 未驗證 | 未驗證 |
| GitHub V5 正式發布 | 未確認 | 未確認 |
| 最終結論 | **HOLD** | **HOLD** |

### Helium 首要任務

不要立刻重跑整套 V5。

目前最有效率的順序是：

1. 保留現有候選影片與所有可用快取。
2. 重新建立與現有 MP4 雜湊一致的 QA 證據。
3. 解決 10767 的 G0 首幀偏移判定。
4. 驗收 18149 最新版眼睛、人物移開後的髮絲與背景。
5. 驗收兩片所有格紋候選與歷史高風險區域。
6. 只修實際驗出的問題。
7. 完成最終音畫與瀏覽器驗收。
8. 才執行 GitHub 發布。

---

## 1.2 工作目錄、Python 與 Git 狀態

### OBSERVED｜主要路徑

| 用途 | 路徑 |
|---|---|
| CineToken 本機 repo | `<HOME>/Desktop/測試專用/cinetoken` |
| VidClean 原始碼 | `<HOME>/Desktop/測試專用/cinetoken/tools/vidclean/src/vidclean` |
| V4/V5 核心 | `<HOME>/Desktop/測試專用/cinetoken/tools/vidclean/src/vidclean/v4` |
| 測試 | `<HOME>/Desktop/測試專用/cinetoken/tools/vidclean/tests` |
| 已使用的 VidClean Python | `<HOME>/.gemini/antigravity/scratch/vidclean/.venv/bin/python` |
| 主要暫存工作目錄 | `/tmp/vidclean5.MK188X` |
| 已複製的輸出 | `<HOME>/Documents/Codex/2026-12-22/1/outputs` |
| V4 母帶 | `<HOME>/Downloads/vidclean` |
| 公開版 repo 工作副本 | `/tmp/vidclean5.MK188X/public` |
| 影片預覽 repo 工作副本 | `/tmp/vidclean5.MK188X/portal` |
| 前次 session | `<HOME>/.codex/sessions/2026/12/22/rollout-2026-12-22T09-*.jsonl` |

### OBSERVED｜Git 狀態

#### A. 本機主要 repo

```text
Branch: main
HEAD: fe3142c03a641ac52db075b3c7c91bb35e4a6964
```

最後 commit：

```text
feat(vidclean): v4.0 lossless FFV1 pipeline, G0-G6 gates,
static donor speedup & handoff runner
```

目前沒有設定名為 `origin` 的 remote。

因此：

- 本機 repo 用來保留完整開發歷史與本機交接資料。
- 公開 repo 必須獨立清洗同步。
- 不要替本機 repo 隨便加上公開 remote，再把所有歷史一起推上去。

#### B. 公開版 CineToken

```text
Directory: /tmp/vidclean5.MK188X/public
Branch: main
HEAD: e249fba8bda8f96166944cd256cc47047ff26c2e
Remote: altoslab-offical/cinetoken
```

本次檢查時工作樹乾淨。

七個已追蹤且本次修改的檔案，其修改前版本與公開副本對應檔案逐一相同。這代表目前適合採用指定檔案同步，無須整個 repo 覆蓋。

#### C. 影片 Portal

```text
Directory: /tmp/vidclean5.MK188X/portal
Branch: main
HEAD: 4f763f7c025c9a84a9b65fc666bcf38d34912c70
Remote: altoslab-offical/vidclean-transfers
```

目前 Git 狀態：

```text
A  10767_v5.mp4
MM 18149.html
AM 18149_v5.mp4
MM index.html
```

而且存在：

```text
/tmp/vidclean5.MK188X/portal/.git/index.lock
```

**BLOCKER：暫存區與工作樹不一致。**

目前暫存區裡的 18149 是較早版本，若直接 commit，可能發布錯片。

前次主 session 最後一個工具呼叫內包含 `git add`、commit 和 push 命令，但沒有足夠的成功回傳證據。現在本機 HEAD 仍然停在 V4，不能宣稱 V5 已成功推送。

後續請使用第二章的乾淨發布工作副本流程，先保留這份 Portal 現場。

---

## 1.3 前次 session 與子代理工作分配

### OBSERVED / HISTORICAL

| Session 開始時間 | 工作內容 | 接手時應注意 |
|---|---|---|
| 09:00:01 | 主代理整合、根因分析、實片修復、測試、預覽與發布準備 | 最後發布未確認成功 |
| 09:06:04 | `LazyFrameMasks`、左右模板、膠囊追蹤快取 | 已整合進工作樹 |
| 09:06:12 | `artifacts.py`、格紋檢測、完整失敗清單 | 初版門檻後來已調整 |
| 09:06:22 | `static_reuse`、固定遮罩加速 | 已整合進 `fill.py` |
| 09:06:29 | 尋找兩支未處理原片 | 指定位置查無原片 |
| 09:07:42 | 18149 杯身、手指、珍珠與字幕局部分析 | 最後實際整合由主代理完成 |
| 09:07:52 | 10767 木櫃白字與飛球局部 donor | 實際邏輯在 `/tmp/.../live/` |
| 09:15:29 | `repair.py`、局部解碼、快取、seek、cut 安全 | 已接入主流程 |
| 09:15:38 | 320px 格紋檢測校準 | 現行門檻 0.22 |

### HISTORICAL｜為什麼需要做 V5

前次主代理從 Antigravity 歷史紀錄整理的耗時如下。

| 舊流程 | 10767 | 18149 |
|---|---:|---:|
| 黃果角標、浮動標 | 39.5 分鐘 | 角標約 67 分鐘 |
| 浮動膠囊 | — | 中斷約 91 分鐘，重跑 157.5 分鐘 |
| 第三方浮水印 | 50.8 分鐘 | 19.7 分鐘 |
| 三輪全片 QA | 30.0 分鐘 | 27.7 分鐘 |
| 自動修復 | 13.0 分鐘 | 9.0 分鐘 |
| 已統計累積 | 約 2 小時 52 分 | 約 6 小時 12 分 |

歷史紀錄還出現過：

```text
Unified Memory       16 GB
Swap 使用量          約 19,948 MB
Python 程序          約 13 GB
```

以及只需修一幀，整體卻又花費 13 分 37 秒的案例。

這些數據解釋了 V5 的設計方向：

- 局部修改只重算必要範圍。
- 不把每幀全解析度遮罩長期常駐 RAM。
- 優先使用真實可見背景。
- 保存能安全重用的快取。
- 把多次昂貴的整片中間轉檔降到最低。
- 所有正式判定都回到最後交付的影片重新驗證。

這些是歷史耗時與本次優化動機，不能拿來宣稱 V5 已對任意新影片達到固定倍數的加速。

---

## 1.4 本次新增與修改的全部 17 個檔案

共計：

- 7 個修改中的追蹤檔案。
- 10 個新增但尚未 commit 的檔案。
- 其中 5 個為新增測試檔。

### 1.4.1 `scripts/run-vidclean-v5.sh`

**狀態：新增。**

```bash
#!/usr/bin/env bash
set -euo pipefail
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run-vidclean-v4.sh" "$@"
```

#### 作用

提供統一的 V5 操作入口。

實際執行會轉交給 `run-vidclean-v4.sh`，共用 GPU 鎖、環境變數、路徑處理及錯誤碼管理。

#### 重要限制

`v5.sh` 目前是入口包裝器。

不能因為檔名叫 V5，就假設它具有完全獨立的 V5 引擎，或者預設會套用 10767、18149 在 `/tmp` 中的特殊修復。

---

### 1.4.2 `scripts/run-vidclean-v4.sh`

**狀態：修改。**

#### 核心功能

| 項目 | 現行行為 |
|---|---|
| `acquire_lock()` | 取得單一重型處理程序鎖 |
| `detect_device()` | 偵測 CUDA、MPS、CPU |
| `run_one()` | 執行單片，統一路徑與 CLI |
| `print_summary()` | 輸出最新一輪 gate 結果 |
| `--plan` | 指定 shot-plan JSON |
| `--max-heal` | 預設 1 |
| `--ocr-step` | 預設 3 |
| `--keep-intermediates` | 保留可供返工的中繼檔 |
| `--dir` | 批次處理 |

#### 已解決的問題

1. 避免主 repo 的 Python 環境缺少 vidclean 依賴時直接失敗。
2. 支援 Antigravity 現有獨立 Python。
3. 限制同時只能有一個 VidClean GPU 工作。
4. 避免中斷後錯讀上次的 `v4_report.json`。
5. 支援以 JSON 指定已知修復範圍。
6. 避免不明 lock 直接被整個刪除。

#### 重要參數

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45
PYTORCH_MPS_LOW_WATERMARK_RATIO=0.25
```

鎖路徑：

```text
/tmp/vidclean_gpu.lock
```

#### Helium 必須知道

- `--plan` 僅支援單片。
- `--plan` 會走 `shot-plan`，不會繼續跑完整 tracked pipeline。
- `--plan` 分支不使用一般路徑的 `--max-heal` 與 `--ocr-step`。
- 正常的 `REVIEW` 可能回傳 exit code 2。
- 批次模式將非零狀態算入失敗總數，必須逐片解析報告。
- 批次輸出檔名目前仍有 `_clean_v4.mp4`，不能單靠名稱判斷流程版本。

---

### 1.4.3 `tools/vidclean/src/vidclean/cli.py`

**狀態：修改。**

新增或調整的核心入口：

#### `cmd_shot_plan()`

讀入 JSON 陣列後呼叫：

```python
render_plan(args.input, args.out, args.work_dir, plan)
```

處理人工確認過的局部矩形、donor 或關鍵幀補畫。

產物：

```text
<work_dir>/plan_report.json
```

退出碼：

```text
2 = REVIEW
1 = FAIL
```

目前這個入口沒有自動 PASS 的成功路徑。

#### `cmd_audit_encoded()`

對已編碼影片進行格紋候選稽核。

```bash
python -m vidclean.cli audit-encoded \
  input.mp4 \
  --step 3 \
  --report audit.json
```

退出碼：

```text
0 = 沒有持續格紋候選，且解碼完整
2 = 解碼完整，但有候選待審
1 = 解碼等硬性條件失敗
```

#### `cmd_v4()` 與 `build_parser()`

目前支援：

```text
vidclean v5
vidclean v4
```

兩者共用 `run_v4()`。

```text
0 = PASS
2 = REVIEW
1 = FAIL
```

`--max-heal` 預設從過去的 2 改為 1。

在現行 `run.py` 中，正數代表允許一次局部預修流程，傳入 2 不代表真的執行兩輪完整修復。

---

### 1.4.4 `v4/artifacts.py`

**狀態：新增。**

核心函式：

```python
grid_artifact_score(frame, roi=None)
audit_encoded_video(
    video,
    sample_step=3,
    min_score=0.22,
    min_run=3,
    rois=None,
)
```

#### 解決的根本問題

過去浮水印消失後，模型可能留下：

- 規律棋盤格。
- 週期性的直橫紋。
- 重複紋理。
- 局部壓縮狀補畫痕跡。

舊 OCR、浮水印模板與一般 PSNR 可能全部未抓到這類瑕疵。

#### 現行演算法

1. 取指定 ROI。
2. 將最長邊限制在 320 px。
3. 使用灰階與 Gaussian Blur 去除大範圍亮度變化。
4. 計算高頻殘差。
5. 分別統計 X、Y 方向的邊緣能量。
6. 計算不同像素間距的正規化相關性。
7. 取兩軸較弱的一邊作為整體分數。
8. 需符合雙軸能量及分數門檻。
9. 同一 ROI 連續三個以上採樣點才形成一段 `run`。

關鍵參數：

```text
最大分析邊長      320 px
Gaussian sigma   3.0
週期搜尋          6–32 px，依 ROI 大小縮限
score threshold   0.22
X edge minimum    1.0
Y edge minimum    1.0
sample_step       3
min_run           3
```

對 1280×720 影片，預設四個 ROI：

```text
左上 TL  [0,   0,   512,  252]
右上 TR  [768, 0,   1280, 252]
左下 BL  [0,   468, 512,  720]
右下 BR  [768, 468, 1280, 720]
```

#### 限制

- `0.22` 是此次縮圖版本校準後的候選門檻。
- 它不是通用的視覺缺陷真值。
- 320px 計算會失去部分細線與細小格紋。
- 人物線稿、字幕外框、窗框、規律背景都有機會觸發。
- 預設四角未完整覆蓋畫面中央。
- 三幀採樣可能漏一幀或兩幀的問題。

特別注意：

```python
decode_complete = (
    n_decoded > 0
    and (expected_frames == 0 or n_decoded + 1 >= expected_frames)
)
```

格紋工具允許一幀推算誤差，因此最終交付仍要另外要求精確幀數相等。

---

### 1.4.5 `v4/delivery.py`

**狀態：新增。**

核心函式：

```python
write_report(path, data)
validate_paths(src, dst)
validate_source(src, info)
gate_encoded(src, dst, info)
render_plan(src, dst, work, plan, transform=None, *, crf=15)
```

#### `write_report()`

使用暫存 JSON 再替換正式檔案，降低寫到一半留下破損報告的機率。

#### `validate_paths()`

拒絕輸入與輸出指向同一檔案，包括可識別的同一實體檔案。

#### `validate_source()`

目前拒絕：

- 已知 PQ HDR：`smpte2084`。
- 已知 HLG：`arib-std-b67`。
- 奇數寬高。
- 無法通過 `_probe_cfr()` 的來源。

#### `gate_encoded()`

組合：

```python
gate_structure(...)
audit_encoded_video(...)
fingerprint(...)
```

額外確認尺寸與 FPS。

#### `render_plan()`

執行順序：

```text
來源檢查
→ 建立 Plates
→ 每幀套用 Plates.apply()
→ 套用可選的自訂 transform()
→ final_encode()
→ gate_encoded()
→ 寫入 plan_report.json
```

預設：

```text
CRF=15
preset=fast
```

兩支現有 V5 特殊候選使用的是：

```text
CRF=14
```

#### 最重要的 verdict 邏輯

```python
"REVIEW"
if (
    g0_structure["passed"]
    and grid_review["decode_complete"]
    and not plates.rejected
)
else "FAIL"
```

所以：

- G0 PASS、格紋有候選，仍可能是 REVIEW。
- G0 PASS、格紋零候選，仍然是 REVIEW。
- 缺乏完整品牌模板、實際播放驗收與完整 G1–G5 證據時，不會直接 PASS。
- `grid_review.passed=False` 並非 `shot-plan` 進入 REVIEW 的唯一原因。

這是合理的保守設計，請保留。

---

### 1.4.6 `v4/plates.py`

**狀態：新增。**

核心函式與類別：

```python
fingerprint(path)
feather(box, width, height, radius=12)
composite(frame, box, patch, weight)

class Plates:
    __init__()
    _anchor()
    prepare()
    apply()
    close()
```

#### 解決的根本問題

固定角標或固定區域長時間遮住背景時，逐幀重新跑模型容易產生：

- 每幀不同的補畫紋理。
- 背景忽明忽暗。
- 不必要的 GPU 使用。
- 極長的生成時間。

`Plates` 只保存局部關鍵幀修復結果，讓中間影格使用相鄰補畫結果內插。

#### 關鍵參數

| 參數 | 現行行為 |
|---|---|
| `start` | 起始幀，包含 |
| `end` | 結束幀，包含 |
| `box` | `[x1,y1,x2,y2]`，右下不包含 |
| `stride` | 預設 12，可用範圍 1–120 |
| `feather` | 預設 12，正整數 |
| `donor` | 已確認乾淨的來源幀 |
| `protect` | 原始座標系的保護多邊形 |

#### Donor 判定

有指定 `donor` 時，會比對補片羽化邊界。

```text
border alpha < 0.12
median(abs(delta)) <= 6
95th percentile(abs(delta)) <= 22
```

超過門檻會加入：

```python
plates.rejected
```

符合條件時還會做局部曝光差的中位數補償。

#### 無 donor 時

使用 `_LamaRunner`，取額外背景上下文：

```text
左右各最多 170 px
上下各最多 234 px
```

只保存修復 ROI 到 PNG 快取。

快取路徑：

```text
<work>/plates/<source_sha256>/<anchor_key>.png
```

目前記憶體內最近使用的 anchor 最多保留 8 個。

#### `protect` 的關鍵特性

支援讓多邊形內部保留原始像素，羽化朝修復側進行。

但它是每個 plan entry 一個固定多邊形。

**沒有原生逐幀追蹤眼睛的能力。**

人物移動時必須：

- 拆分時間區間。
- 改用逐幀保護遮罩。
- 或撰寫具備追蹤能力的 `transform()`。

---

### 1.4.7 `v4/repair.py`

**狀態：新增。**

核心函式：

```python
_probe_cfr()
_codec_name()
_frame_count()
_read_window()
_source_fingerprint()
_mask_fingerprint()
_cache_key()
_load_cache()
_save_cache()
validate_patches()
_groups()
repair_windows()
```

#### 解決的根本問題

即使只有一幀殘留，舊方法仍可能重新執行：

```text
整支影片解碼
→ 整片模型修復
→ 整片轉檔
→ 多輪完整 QA
```

新方法只為修補區域讀取必要的前後影格，並回傳局部 patch。

#### 預設 API

```python
repair_windows(
    pp,
    stage,
    info,
    masks,
    cuts,
    cache_dir,
    context=6,
    chunk=24,
    max_side=640,
    pad=20,
    feather=1.2,
)
```

回傳：

```python
{
    frame_number: [
        (x, y, crop_array),
    ]
}
```

#### 窗口安全

- 確認檔案存在。
- 確認 CFR。
- 確認遮罩尺寸符合影片。
- 排除空遮罩。
- 依連續幀和 cut 分組。
- 限制上下文不得跨鏡頭。
- 保護尾幀不越界。
- 檢查解碼輸出的 byte 數是否完整。
- 缺任何必要 patch 時拋出 `RepairError`。

#### Seek 區分

| 來源 codec | 現行處理 |
|---|---|
| `ffv1` | input 前 seek |
| `rawvideo` | input 前 seek |
| `png` | input 前 seek |
| H.264、HEVC 等 | input 後 seek |

後者可能仍需從較早位置解碼，不能保證所有格式都只有窗口長度的 CPU 成本。

#### 快取

```text
REPAIR_VERSION = repair-v1
```

使用：

```python
np.savez_compressed(...)
np.load(..., allow_pickle=False)
```

cache key 涵蓋：

- 來源路徑與檔案特徵。
- 核心修補幀。
- 上下文範圍。
- 遮罩內容。
- cut。
- chunk。
- 最大尺寸。
- pad。
- feather。

#### `validate_patches()`

檢查：

```text
每個必要幀是否有 patch
遮罩外變更數量
實際變更像素
缺失或失敗幀
```

允許原遮罩通過 `7×7` dilation 形成的三像素支援區，以容納正常羽化。

**注意：這只證明修改範圍受控，無法證明模型補出的內容自然。**

---

### 1.4.8 `v4/fill.py`

**狀態：修改。**

核心函式：

```python
_try_static_donor_fill()
_is_static_outside_union()
_static_reuse_key()
_reuse_static_patch()
_fill_chunk()
fill_masked()
_inpaint_with_backoff()
_retry_nan()
_split_and_crossfade()
_release_mps()
```

#### A. `static_donor`

適用於固定鏡頭，浮水印在移動，背景曾於其他影格露出。

判定條件包括：

```text
遮罩外 median difference < 2.0
遮罩外 P95 difference < 6.0
至少 99% 的目標像素具備至少 3 個有效 donor
```

使用真實背景取樣中位數補回。

若成立，跳過 ProPainter。

#### B. `static_reuse`

固定角標始終遮住同一片背景時，可能無法從其他幀找到乾淨 donor。

此時第一次透過模型建立穩定 seed，後續符合條件的 chunk 可以重用。

保守條件包括：

```text
遮罩變動像素 <= max(4, mask_size × 0.0005)
環帶有效像素 >= 50
環帶平均差 < 1.0
環帶中位差 < 2.0
環帶 P95 差 < 8.0
```

cache key 同時包含遮罩幾何與環帶內容。

遇到新鏡頭會清空該次 reuse cache。

#### C. 實際統計欄位

```python
stats = {
    "static_donor_chunks": 0,
    "static_reuse_seeds": 0,
    "static_reuse_chunks": 0,
    "propainter_chunks": 0,
    "static_cache_entries": 0,
}
```

#### D. MPS / CPU 設定

現行 `_inpaint_params()`：

```python
{
    "raft_iters": 6,
    "neighbor_len": 6,
    "neighbor_stride": 4,
    "ref_stride": 10,
}
```

CUDA 路徑的前兩項為 8。

#### 重要限制

`static_reuse` 仍依賴局部穩定性判定。

如果鏡頭內有臉、手、頭髮或移動物件經過，即使大背景靜止也可能不適用。

**速度提升必須同時搭配動態鑑別。**

---

### 1.4.9 `v4/gates.py`

**狀態：修改。**

核心函式：

```python
_tile_psnr()
gate_structure()
gate_orb_bumper()
gate_sprite_residue()
gate_ocr()
gate_detail_temporal()
build_proof_sheet()
```

#### G0：結構與保真度

現行程式檢查：

```text
來源幀數 == 輸出幀數
寬高一致
抽樣 lag_nonzero == 0
平均 untouched_psnr >= 42.0 dB
音軌存在狀態一致
原本具有明確數值的色彩標籤一致
```

`delivery.gate_encoded()` 再補 FPS 與尺寸檢查。

G0 現在使用三幀 ring buffer，避免大批完整解碼圖片同時常駐記憶體。

預設抽 48 個位置。

畫面切割為 `4×4` tiles，取較高 PSNR 的約 60% 區域計算。

**這不是全畫面 PSNR，也不是浮水印區域的畫質證明。**

#### G1：飛球與插播

檢查：

- Orb 軌跡。
- Bumper 色彩叢集。
- 黃果圖示。
- 插播前後的可能殘留。

沒有偵測到 bumper windows 時，主流程可能記錄 `skipped=True`，需確認原片真的無該類內容。

#### G2：浮動標與第三方模板

主要預設：

```text
per_thr   0.22
stack_thr 0.12
stack_n   15
```

逐幀相關性與堆疊後的殘留都要檢查。

#### G3：OCR

執行：

- 正常畫面辨識。
- 水平翻轉後辨識。
- 品牌詞比對。
- 第三方詞比對。
- 圖示偵測。

預設：

```text
step=3
workers=4
```

正式高風險驗收建議 `step=1`。

#### G4：細節保留

主要邏輯包含局部 Laplacian 紋理與周圍環帶比較。

現行相關條件：

```text
ratio < 0.12 → warning
ratio < 0.08 → detail flag
```

只有符合面積、亮度、周圍紋理等條件的區域才會觸發。

因此純平塗動漫、髮絲尖端、眼睛細線可能仍需人工判定。

#### G5：時序穩定

現行主要警示條件：

```text
fter > 2.2
e_in > 5.0
```

透過光流、修復區與周圍環帶的時序誤差比較。

#### G6：Proof Sheet

產生代表性畫面供觀看。

G6 用來幫助定位，不可單靠拼圖宣告整片完成。

#### 本次重要修正

先前部分函式只保留前面有限數量的失敗。現行 `gates.py` 保留完整：

- `fail_frames`
- `stack_fail_end_frames`
- `hits`
- `icon_frames`
- `flags`
- `warn_flags`

讓後續的局部修復可以涵蓋完整失敗清單。

---

### 1.4.10 `v4/io.py`

**狀態：修改。**

核心函式：

```python
iter_frames()
read_frames()
count_frames()
apply_patches()
stream_patch()
final_encode()
```

#### 重要行為

`final_encode()` 支援逐幀：

```python
transform(t, frame)
```

使用：

```text
指定來源 FPS
來源匹配色彩轉換
來源音訊 copy
H.264
aq-mode=3
deblock=-1,-1
faststart
```

先寫入：

```text
<filename>.partial.mp4
```

再確認：

```text
實際送入編碼器的幀數
來源影片封包幀數
輸出影片封包幀數
```

全部相符才替換目標。

因此後續修復流程可以在最終編碼時即時套用已完成的 patch，避免為每個問題額外產生一次整片有損影片。

---

### 1.4.11 `v4/pill_v4.py`

**狀態：修改。**

核心類別與函式：

```python
LazyFrameMasks
_SideAwareLazyMasks
_cache_signature()
_save_track()
_read_track()
_track()
pill_and_banner_masks()
restore_subtitles()
fill_pill_stage()
```

#### 原始記憶體問題

以目前 18149 為例：

```text
1280 × 720 × 4,123 × 1 byte
= 3,799,756,800 bytes
≈ 3.54 GiB
```

光一份完整逐幀 uint8 遮罩，就需要約 3.54 GiB。

若左右角標、膠囊與其他遮罩各保存一份，加上模型、RGB 影格、光流與 macOS 系統使用量，很容易造成大量 swap。

#### 現行優化

改為：

```text
小型模板
＋ 每幀座標
＋ 必要時才物化完整遮罩
```

支援常用 Mapping 操作：

```python
masks[t]
masks.get(t)
masks.items()
masks.keys()
t in masks
```

左右模板分開，不直接 union 成一個大型遮罩。

保留 dilation halo 與邊界裁切。

#### 快取版本

```text
_TRACK_CACHE_VERSION = 2
```

簽章包含：

- 檔案大小。
- mtime。
- 開頭與結尾內容特徵。
- 影片尺寸。
- FPS。
- cache 版本。

#### 尚需小心的限制

`restore_subtitles()` 仍有對 `unresolved` 清單做數量限制的程式碼，部分路徑分別截到 50 或 60 筆。

所以最終不能只以：

```python
len(report["unresolved"])
```

宣稱精確知道全片所有字幕失敗總數。

至少要一併檢查：

```text
frames
restored
direct_restored
unresolved
```

若數量不一致，必須補充逐段驗收，或於後續開發時改善完整紀錄。

---

### 1.4.12 `v4/run.py`

**狀態：修改。**

這是 tracked pipeline 的主要整合檔。

核心：

```python
_PP
_shot_map()
_fill_stage()
stage_logo()
stage_bumper()
stage_third_party()
SpriteMasks
_build_probes()
_run_gates()
_repair_masks()
_logo_stage()
_cleanup_intermediates()
run_v4()
```

#### 實際流程

```text
計算來源 SHA-256
        ↓
建立 v5-<hash前24碼> 工作目錄
        ↓
鏡頭切點分析與 shots.json
        ↓
S1 Logo / Banner / Glass pill
        ↓
S3 Bumper / Orb
        ↓
S4 Third-party overlay
        ↓
G1 / G2 預掃
        ↓
repair_windows 局部修補
        ↓
單次 final_encode
        ↓
最終 MP4 執行 G0–G5、格紋稽核
        ↓
G6 Proof Sheet
        ↓
PASS / REVIEW / FAIL
```

#### 重要快取與檔案

```text
<work>/v5-<hash>/
├── shots.json
├── logo.json
├── s1_logo.mp4
├── s3_bumper.mp4
├── s4_thirdparty.mp4
├── pill_track.npz
├── third-<stage_hash>/
├── patches/
└── g6_proof.jpg
```

最外層報告仍使用：

```text
<work>/v4_report.json
```

副檔名為 `.mp4` 的中間檔，不應只依副檔名推斷其實際 codec。需使用 `ffprobe` 確認。

#### 現行 verdict

有任一硬檢查失敗：

```text
FAIL
```

硬檢查全部通過，但有以下情況之一：

```text
字幕 unresolved
沒有可用 probes
格紋候選存在
```

則：

```text
REVIEW
```

以上皆無問題才可能：

```text
PASS
```

沒有 `--keep-intermediates` 時，只有 PASS 才會進入自動清理。

**本案收尾和新影片開發初期，一律建議保留 intermediates，直到最終人工驗收完成。**

---

## 1.5 五份新增測試

| 測試檔 | 數量 | 驗證內容 |
|---|---:|---|
| `test_artifacts.py` | 4 | 漸層不誤判、持續棋盤格、常數投影、空解碼拒絕 |
| `test_delivery.py` | 2 | donor 真實像素還原、快取、保護區、輸出及追蹤序列化 |
| `test_fastfill.py` | 4 | 靜態 seed 重用、動態拒絕、切鏡失效、遮罩外保護 |
| `test_lazy_masks.py` | 3 | 延遲遮罩、左右模板、來源變更使快取失效 |
| `test_repair.py` | 4 | 局部窗口、快取命中、遮罩變動、cut、CFR 拒絕 |

合計 17 個新增測試方法。

### HISTORICAL｜前次完整測試結果

位置：

```text
/tmp/vidclean5.MK188X/finaltests.log
```

原始結尾：

```text
Ran 89 tests in 18.357s

OK (skipped=1)
```

精確解讀：

```text
88 通過
1 跳過
0 已記錄 failure
0 已記錄 error
```

跳過項目：

```text
test_detect_mango_leaf_icons_real_frames
Optional local reference videos not present
```

另外部分測試紀錄有 `ResourceWarning`。

**本次沒有重跑測試。** 這份 log 是先前程式版本的執行證據，Helium 完成後續修改後需重新執行。

---

## 1.6 影片與關鍵產物完整盤點

### A. 10767 真人影片

母帶：

```text
<HOME>/Downloads/vidclean/10767_沉默的羔羊_EP1_clean_v4.mp4
```

V5：

[10767_v5.mp4](</tmp/vidclean5.MK188X/10767_v5.mp4>)

| 項目 | 數值 |
|---|---|
| 檔案大小 | 44,424,564 bytes |
| 解析度 | 1280×720 |
| FPS | 30/1 |
| 影片 | H.264、yuv420p |
| 影格數 | 4,082 |
| 視訊長度 | 136.066667 秒 |
| 音訊 | AAC、48 kHz、雙聲道 |
| 音訊封包 | 6,376 |
| 音訊長度 | 136.012667 秒 |
| Color space | bt709 |
| Color primaries | bt709 |
| Color transfer | bt709 |
| Range | tv |

V4 SHA-256：

```text
3234074b08e71ff2aab69012e143017fb2ee3efa6a68e1ac37bf1fa728679306
```

V5 SHA-256：

```text
12141db3c8f20afd6f5a83eef0e336ebfbe6aa9ba800058b837e6efbac59675f
```

目前以下三份內容一致：

```text
/tmp/vidclean5.MK188X/10767_v5.mp4
/tmp/vidclean5.MK188X/portal/10767_v5.mp4
<HOME>/Documents/Codex/2026-12-22/1/outputs/10767_v5.mp4
```

---

### B. 18149 動漫影片

母帶：

```text
<HOME>/Downloads/vidclean/18149_女友的朋友_EP1_clean_v4.mp4
```

V5：

[18149_v5.mp4](</tmp/vidclean5.MK188X/18149_v5.mp4>)

| 項目 | 數值 |
|---|---|
| 檔案大小 | 66,601,087 bytes |
| 解析度 | 1280×720 |
| FPS | 24/1 |
| 影片 | H.264、yuv420p |
| 影格數 | 4,123 |
| 視訊長度 | 171.791667 秒 |
| 音訊 | AAC、44.1 kHz、雙聲道 |
| 音訊封包 | 7,395 |
| 音訊長度 | 171.711565 秒 |
| Color space | smpte170m |
| Range | tv |

V4 SHA-256：

```text
05c11504ac8d0856fc7e8b77e95122c7fe738c47307a7d6add3698917c5c36f9
```

目前 V5 SHA-256：

```text
e096406f15528a41ba4808e56d0c7e78a93ea0314281bbf14cefbd438afe5e8a
```

目前以下三份內容一致：

```text
/tmp/vidclean5.MK188X/18149_v5.mp4
/tmp/vidclean5.MK188X/portal/18149_v5.mp4
<HOME>/Documents/Codex/2026-12-22/1/outputs/18149_v5.mp4
```

#### BLOCKER｜18149 色彩標籤

| 標籤 | V4 | 目前 V5 |
|---|---|---|
| `color_space` | smpte170m | smpte170m |
| `color_range` | tv | tv |
| `color_primaries` | 未提供 | bt709 |
| `color_transfer` | 未提供 | bt709 |

原因可從 `encode.py` 的 `_resolve_color_params()` 找到。

HD 來源缺失 primaries 或 transfer 時，現行程式可能採用 BT.709 fallback。

本次測量的畫面色彩平均漂移很小，但 metadata 已經發生變化。

Helium 不可直接向 Tommy 宣稱「所有色彩標籤完全一致」。

---

## 1.7 QA 報告與版本差異

### `/tmp/vidclean5.MK188X/10767.json`

[查看 10767.json](</tmp/vidclean5.MK188X/10767.json>)

HISTORICAL：

```json
{
  "mode": "shot_plan",
  "anchors_created": 0,
  "cache_hits": 0,
  "donor_rejected": [],
  "render_s": 194.89,
  "elapsed_s": 506.94,
  "verdict": "REVIEW"
}
```

G0：

```json
{
  "passed": true,
  "frames_raw": 4082,
  "frames_out": 4082,
  "lag_nonzero": 0,
  "untouched_psnr": 52.55,
  "min_psnr": 47.92,
  "color": ["bt709", "tv"],
  "audio": true,
  "dimensions_fps_ok": true
}
```

Grid：

```text
sample_step       3
min_score         0.42
samples           538
runs              20
n_decoded         4082
expected_frames   4082
decode_complete   true
passed            false
```

其 `plan` 為空陣列。

這是因為真人版使用自訂 `livefix.fix()` 進行修復，沒有透過一般 `Plates` entries。

因此 `anchors_created=0` 不代表沒有修影片。

---

### `/tmp/vidclean5.MK188X/18149.json`

[查看 18149.json](</tmp/vidclean5.MK188X/18149.json>)

HISTORICAL：

```json
{
  "mode": "shot_plan",
  "anchors_created": 0,
  "cache_hits": 395,
  "donor_rejected": [],
  "render_s": 34.05,
  "elapsed_s": 78.08,
  "verdict": "REVIEW"
}
```

G0：

```json
{
  "passed": true,
  "frames_raw": 4123,
  "frames_out": 4123,
  "lag_nonzero": 0,
  "untouched_psnr": 50.62,
  "min_psnr": 46.99,
  "color": ["smpte170m", "tv"],
  "audio": true,
  "dimensions_fps_ok": true
}
```

Grid：

```text
sample_step       3
min_score         0.22
samples           3354
runs              122
n_decoded         4123
expected_frames   4123
decode_complete   true
passed            false
```

但其記錄的影片 SHA-256 為：

```text
31cd7f686868dc2884692d1d02c0de1fba7e3c113053e48c1a3d384c5fd7d325
```

和目前最新的：

```text
e096406f15528a41ba4808e56d0c7e78a93ea0314281bbf14cefbd438afe5e8a
```

不同。

**這份報告屬於眼睛保護區尚未縮短到 f2327 的上一版候選。**

---

### `/tmp/vidclean5.MK188X/plan_report.json`

[查看 plan_report.json](</tmp/vidclean5.MK188X/plan_report.json>)

本次確認：

```text
18149.json
plan_report.json
```

兩者本身的 SHA-256 完全相同：

```text
6845cb9cd89b2711b376d96a0e47f628592229e0e8381235cb4f6ac6de99282b
```

代表兩者都是同一份較早的 18149 報告。

它不是兩片合併報告。

`render_plan()` 每次都寫固定名稱 `plan_report.json`，若不同影片使用同一工作目錄便可能相互覆蓋。

後續一律分開：

```text
work/10767/
work/18149/
```

---

### `/tmp/vidclean5.MK188X/finalproof.log`

[查看 finalproof.log](</tmp/vidclean5.MK188X/finalproof.log>)

HISTORICAL 已確認：

```text
10767  4082 frames  audio exact
18149  4123 frames  audio exact
```

合計：

```text
8205 frames
```

18149 右上問題區域：

```text
f723–770
ROI=[995,0,1205,76]
```

當時的平均高頻殘差標準差：

```text
V4  4.595174958
V5  0.812896414
```

約降低 82.3%。

這是局部規律高頻紋理明顯下降的證據。

不能直接解讀為整體畫質提升 82.3%，也不能證明沒有過度平滑。

#### 歷史 temporal delta 的優先檢查幀

18149：

```text
1386, 358, 3454, 2930, 2853, 2061
720, 3347, 3363, 2175, 192, 1442
```

10767：

```text
3343, 4052, 4037, 3538, 2827, 621
28, 1599, 3537, 1233, 27, 1236
```

這些只是高優先級候選，部分可能是正常剪接。

#### 重要限制

`finalproof.log` 早於最新版 18149 的最後一次重新輸出。

不能將整份歷史 proof 當成最新版影片的完整驗收。

---

### `/tmp/vidclean5.MK188X/auditqa.json`

[查看 auditqa.json](</tmp/vidclean5.MK188X/auditqa.json>)

```json
{
  "passed": true,
  "sample_step": 3,
  "min_score": 0.22,
  "samples": [],
  "runs": [],
  "n_decoded": 48,
  "expected_frames": 48,
  "decode_complete": true,
  "sha256": "d936cdeb5412147cc4040432ed59c8c71411cae6616a97eb1fc92c052cdd66f6"
}
```

這份 PASS 屬於：

```text
qatest.mp4
```

它是 48 幀合成測試影片。

相對應：

```text
qa.avi
qa.json
qatest.mp4
qawork/plan_report.json
```

測試用途是驗證：

- 指定 donor。
- 局部遮罩。
- 完整輸出。
- CLI audit。
- 沒有格紋時的正常結果。

**絕對不能把這份 PASS 當作 10767 或 18149 已過關。**

---

### `/tmp/vidclean5.MK188X/qa.md`

[查看 qa.md](</tmp/vidclean5.MK188X/qa.md>)

記載的是 Portal 驗收需求。

它要求手機使用者可以：

- 從首頁定位到 31.5 秒。
- 切換 V4、V5。
- 切換時保留時間。
- 慢速播放。
- 切回 V5 繼續觀看。
- 清楚分辨版本。
- 理解 V4 舊版的壓縮程度不同。
- 播放另外一片時停止前片。
- 載入失敗可以重新整理或下載。

它是驗收清單，並沒有記載這些互動已實際通過。

---

## 1.8 本次新增的唯讀實片驗證結果

這批結果是對目前實際存在的 MP4 與現行程式直接量測。

### A. `gate_encoded()` 結果

| 指標 | 10767 | 18149 |
|---|---:|---:|
| 解碼幀數 | 4,082 | 4,123 |
| FPS/尺寸 | PASS | PASS |
| G0 | **FAIL** | PASS |
| `lag_nonzero` | **1** | 0 |
| `untouched_psnr` | 52.49 | 50.62 |
| `min_psnr` | 47.93 | 46.99 |
| 格紋採樣間距 | 3 | 3 |
| 格紋門檻 | 0.22 | 0.22 |
| 格紋 samples | 1,881 | 3,344 |
| 格紋 runs | **63** | **124** |
| `decode_complete` | true | true |

這次沒有寫入新報告，所以這些數值存在於本次對話工具結果，Helium 必須依第二章重新保存正式證據。

### B. `verify_fidelity()` 結果

本次以 `max_lag=0`，針對高風險影格和頭尾幀進行抽樣。

| 指標 | 10767 | 18149 |
|---|---:|---:|
| 抽樣幀數 | 24 | 27 |
| 平均 PSNR | 52.48 dB | 51.38 dB |
| 最低抽樣 PSNR | 47.64 dB | 46.37 dB |
| 平均 SSIM | 0.9957 | 0.9943 |
| 最低抽樣 SSIM | 0.9912 | 0.9908 |
| 最大 BGR 漂移 | 0.16 | 0.16 |
| Fidelity | PASS | PASS |

使用的是 `untouched_tiles_4x4_best60` 模式。

這批數據表示未變更區域的畫質保留良好，仍需另驗修復 ROI。

### C. 音訊與封包

本次確認兩片 V4/V5：

- 音訊封包數一致。
- AAC 封包內容雜湊序列一致。
- 音訊時間戳及 duration 集合一致。
- 視訊時間戳及 duration 集合一致。
- 來源與輸出 FPS 一致。

這些比單純 `has_audio=True` 更有意義。

但仍需實際觀看說話與口型同步，確認內容沒有發生局部錯幀。

---

## 1.9 10767 第 1 幀 G0 失敗的精確原因

**BLOCKER。**

現行 `gate_structure()` 在 48 個抽樣點中，有一個位置不符合 `lag=0`。

發生位置：

```text
f1
t=0.033333 秒
```

逐一比對 V5 第 1 幀與 V4 鄰近幀：

| V4 參考幀 | Lag | Tile PSNR |
|---|---:|---:|
| f0 | -1 | 54.06362 |
| f1 | 0 | 53.84834 |
| f2 | +1 | 53.83859 |

現行邏輯容忍：

```text
0.15 dB
```

實際差距：

```text
54.06362 - 53.84834
= 0.21528 dB
```

超過容忍範圍，因此 G0 記錄 `lag_nonzero=1`。

然而本次另確認：

```text
V4 f0 與 f1 平均絕對像素差約 0.0913
V4 f1 與 f2 平均絕對像素差約 0.0521
```

兩幀本身非常接近。

而且：

- f2 至 f32 沒有再出現超過現行門檻的 lag 候選。
- 前 34 幀中，V5 沒有相鄰兩幀完全相同的情況。
- 音訊與視訊 PTS 比對一致。
- f27 的局部飛球修補並未造成後續持續偏移。

### INFERRED

這個案例高度疑似近靜止開場中，由壓縮差異造成的單點誤判。

### 但目前不能直接放行

原因是：

- G0 已實際回傳 FAIL。
- 單一低動態幀的真實時間內容仍未取得充分獨立證據。
- 歷史 JSON 的抽樣方法與目前版本不同。

**不要為了修正這個數字直接新增或刪除影格。**

請依第二章的首幀專項檢查處理。

---

## 1.10 20 段／122 段格紋警告的精確原因

### 先更正一個重要認知

這兩份 JSON 的候選並非全部位於：

```text
[0,0,512,252]
```

那只是第一個預設 ROI。

### HISTORICAL｜報告原值

| ROI | 10767，門檻 0.42 | 18149，門檻 0.22 |
|---|---:|---:|
| 左上 | 6 | 28 |
| 右上 | 0 | 31 |
| 左下 | 4 | 28 |
| 右下 | 10 | 35 |
| **合計** | **20** | **122** |

### OBSERVED｜目前影片，統一門檻 0.22

| ROI | 10767 | 18149 |
|---|---:|---:|
| 左上 | 12 | 28 |
| 右上 | 11 | 33 |
| 左下 | 15 | 28 |
| 右下 | 25 | 35 |
| **合計** | **63** | **124** |

10767 的差異主要來自門檻及分析程式版本。

18149 還包含最後一版影片已經變更的因素。

### 什麼是已知真問題？

| 位置 | 歷史缺陷 | 確認程度 |
|---|---|---|
| 18149 f723–770 | 右上規律格紋 | V4 明確真問題 |
| 18149 f723–957 | 杯身文字、手部模糊 | V4 明確真問題 |
| 18149 約 91 秒 | 眼睛被補畫侵入 | 前次 V5 中間版真問題 |
| 18149 f2328 之後 | 固定保護區殘留三角格紋 | 前次 V5 中間版真問題 |
| 10767 f1224–1292 | 移動白字殘影 | V4 明確真問題 |
| 10767 f27 | 開場球形或葉片殘影 | V4 明確真問題 |
| 10767 f3626 | 手機區域球形殘影 | V4 已定位問題 |

### 什麼可能是誤報？

- 動漫髮絲重複線條。
- 字幕白色字芯與黑色描邊。
- 真人辦公室窗框。
- 衣物細紋。
- 有規律的牆面、窗簾、背景。
- H.264 始終存在的細微壓縮紋理。
- 原片本來就有的自然週期性圖案。

但目前**沒有完成所有候選逐段人工裁決，因此不能誠實地宣稱 63 或 124 段中各有幾段已證明為誤報。**

### 具體例子

18149 目前的右上大 ROI：

```text
[768,0,1280,252]
```

本次量測：

| Frame | V4 格紋分數 | V5 格紋分數 |
|---|---:|---:|
| 723 | 0.2660 | 0.2214 |
| 756 | 0.2693 | 0.2573 |
| 770 | 0.2666 | 0.2780 |
| 2190 | 0.7202 | 0.5965 |
| 2327 | 0.4995 | 0.4681 |
| 2328 | 0.5064 | 0.4286 |
| 2340 | 0.7740 | 0.7877 |
| 2470 | 0.6554 | 0.4046 |

同時，更精確的問題位置：

```text
[995,0,1205,76]
f723–770
```

本次以來源匹配色彩解碼計算的高頻殘差標準差：

```text
V4  4.5863
V5  0.8598
```

下降約 81.3%。

這表明大 ROI 分數可能受到非修復內容影響。

所以不能因為 f770 分數略升，就直接把整個背景再次重畫；也不能因為小 ROI 高頻下降，就認定完全自然。

兩者都必須搭配原尺寸 crop 與實際動態觀看。

---

## 1.11 `/tmp/vidclean5.MK188X/` 其他關鍵檔案

### 主要工作檔

| 檔案 | 用途 |
|---|---|
| `media.py` | 兩片 V5 實際候選生成邏輯 |
| `plan.json` | 18149 基礎 67 個角標處理 entries |
| `cuts.json` | 18149 的 118 個候選切點 |
| `keys.py` | 歷史 anchor 預生成程式 |
| `keys.log`、`keys2.log` | anchor 預生成耗時與命中記錄 |
| `plates/` | 原始影片 SHA 綁定的局部 anchor PNG |
| `proof.py` | 歷史整片影格、音訊、ROI 與 timeline 驗證 |
| `inspect2.py` | 眼睛與人物移開後對比 |
| `check3.py` | f2328 前後切換專項對比 |
| `check.py` | 動漫局部修補抽樣 |
| `verifycup.py` | 杯身、珍珠、字幕修補候選檢查 |
| `portalgen.py` | 歷史 Portal 產生器 |
| `checkportal.js` | Portal 使用的互動程式 |
| `anti2.log` | 前次請 Antigravity 協尋原片的逾時紀錄 |

`plates/` 的 18149 SHA 目錄目前有 396 份 PNG 快取。

應優先保留。

### 特別危險的歷史腳本

```text
edit.py
change.py
integrate.py
finish.py
pillcache.py
commands.py
```

其中根目錄的 `edit.py` 是前次用來修改 repo 程式碼的文字替換腳本。

**不是影片逐幀修補 API。**

它包含 `write_text()` 與字串替換，直接重新執行有機會重複插入程式碼。

下列兩者也要分清楚：

```text
/tmp/vidclean5.MK188X/finish.py
/tmp/vidclean5.MK188X/cup/finish.py
```

只有後者是目前杯身影片修補模組。

### 日誌

| 檔案 | 用途與限制 |
|---|---|
| `liveencode.log` | 10767 歷史編碼結果 |
| `animeencode.log` | 18149 較早編碼紀錄 |
| `finalanime.log` | 18149 上一版完整候選報告摘要 |
| `releaseanime.log` | 最新眼睛保護區切段後的輸出過程 |
| `proof.log` | 較早 proof |
| `finalproof.log` | 前次完整兩片 proof |
| `finaltests.log` | 89 tests，skipped=1 |

`releaseanime.log` 目前只有局部模板匹配輸出，未看到完整的最終 verdict 摘要。

`releaseproof.log` 在本次檢查時不存在。

因此最新版的驗收必須重建。

---

## 1.12 所有重要對比圖

### 真人片

| 圖片 | 查看目的 |
|---|---|
| [10767roi.jpg](</tmp/vidclean5.MK188X/10767roi.jpg>) | 開場、眼睛、木櫃、嘴型、手機對比 |
| [10767timeline.jpg](</tmp/vidclean5.MK188X/10767timeline.jpg>) | 全片時間軸概覽 |
| [cabinet_before_after.jpg](</tmp/vidclean5.MK188X/live/cabinet_before_after.jpg>) | 木櫃多幀原圖與 donor 修補 |
| [orb_27_before_after.jpg](</tmp/vidclean5.MK188X/live/orb_27_before_after.jpg>) | 開場殘影 |
| [orb_3626_before_after.jpg](</tmp/vidclean5.MK188X/live/orb_3626_before_after.jpg>) | 手機殘影 |

### 動漫片

| 圖片 | 查看目的 |
|---|---|
| [18149roi.jpg](</tmp/vidclean5.MK188X/18149roi.jpg>) | 角落、杯身、字幕、手部、頭髮 |
| [18149timeline.jpg](</tmp/vidclean5.MK188X/18149timeline.jpg>) | 全片概覽 |
| [pairs.jpg](</tmp/vidclean5.MK188X/pairs.jpg>) | 最新眼睛與人物移開後的 V4/V5 對照 |
| [post.jpg](</tmp/vidclean5.MK188X/post.jpg>) | `pairs.jpg` 的縮小檢視 |
| [pairs3.jpg](</tmp/vidclean5.MK188X/pairs3.jpg>) | f2304–2340 切段前的局部對照 |
| [pp3.jpg](</tmp/vidclean5.MK188X/pp3.jpg>) | `pairs3.jpg` 縮圖 |
| [verifycup.jpg](</tmp/vidclean5.MK188X/verifycup.jpg>) | 杯身、手指、字幕多幀檢查 |
| [cups.jpg](</tmp/vidclean5.MK188X/cups.jpg>) | 杯身原始定位分析 |
| [corners0.jpg](</tmp/vidclean5.MK188X/corners0.jpg>) | V4 前半段左右上角 |
| [corners60.jpg](</tmp/vidclean5.MK188X/corners60.jpg>) | V4 後半段左右上角 |
| [trial.jpg](</tmp/vidclean5.MK188X/trial.jpg>) | 早期 LaMa 局部 A/B |
| [new723.jpg](</tmp/vidclean5.MK188X/new723.jpg>) | f723 試修 |
| [new756.jpg](</tmp/vidclean5.MK188X/new756.jpg>) | f756 試修 |
| [new765.jpg](</tmp/vidclean5.MK188X/new765.jpg>) | f765 字幕試修 |
| [new882.jpg](</tmp/vidclean5.MK188X/new882.jpg>) | f882 試修 |
| [new950.jpg](</tmp/vidclean5.MK188X/new950.jpg>) | f950 試修 |

其他：

```text
ban.jpg
hand.jpg
small.jpg
small2.jpg
```

屬於前次診斷與中間候選檢查材料。

### 關鍵提醒

- `proof.py` 的 ROI 拼圖會縮放影像。
- `verifycup.jpg` 是局部處理函式的抽樣，不等於最新版最終 MP4。
- `pairs3.jpg` 早於最後的 f2328 切段修復。
- `pairs.jpg`、`post.jpg` 是最後一次切段後的重要對照，但抽樣仍不等於連續播放。
- 所有正式交付對比應重新從最終 SHA 對應影片建立。

---

# 第二章｜接手當下立刻執行的收尾 SOP

## 2.1 Step 0：保護現場

### RECOMMENDED

先建立統一環境。

下方命令採 Bash 語法，建議先進入：

```bash
bash
```

```bash
set -euo pipefail

export ROOT="<HOME>/Desktop/測試專用/cinetoken"
export D="/tmp/vidclean5.MK188X"
export OUT="<HOME>/Documents/Codex/2026-12-22/1/outputs"

export PY="$HOME/.gemini/antigravity/scratch/vidclean/.venv/bin/python"

export PYTHONPATH="$ROOT/tools/vidclean/src"
export V="$PYTHONPATH/vidclean/v4"

export CINETOKEN_VIDCLEAN_PYTHON="$PY"

export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45
export PYTORCH_MPS_LOW_WATERMARK_RATIO=0.25

export LIVE_SRC="$HOME/Downloads/vidclean/10767_沉默的羔羊_EP1_clean_v4.mp4"
export ANIME_SRC="$HOME/Downloads/vidclean/18149_女友的朋友_EP1_clean_v4.mp4"

export LIVE_V5="$D/10767_v5.mp4"
export ANIME_V5="$D/18149_v5.mp4"

cd "$ROOT"

test -x "$PY"
test -f "$LIVE_SRC"
test -f "$ANIME_SRC"
test -f "$LIVE_V5"
test -f "$ANIME_V5"

git status --short
git rev-parse HEAD

git -C "$D/public" status -sb
git -C "$D/portal" status -sb

df -h "$D"
sysctl vm.swapusage
memory_pressure
```

### 建立新的驗收目錄

```bash
export QA="$(mktemp -d /tmp/vidclean5-helium-qa.XXXXXX)"

mkdir -p \
  "$QA/10767" \
  "$QA/18149" \
  "$QA/evidence" \
  "$QA/patches" \
  "$QA/release"

printf 'QA=%s\n' "$QA"
```

不可直接拿原本 `D` 當新的測試與實驗輸出根目錄。

### 凍結來源與候選雜湊

```bash
shasum -a 256 \
  "$LIVE_SRC" \
  "$ANIME_SRC" \
  "$LIVE_V5" \
  "$ANIME_V5" \
  "$D/10767.json" \
  "$D/18149.json" \
  "$D/plan_report.json" \
  "$D/media.py" \
  "$D/live/livefix.py" \
  "$D/live/live_donors.npz" \
  "$D/cup/cup.py" \
  "$D/cup/finish.py" \
  "$D/plan.json" \
  > "$QA/baseline.sha256"

cat "$QA/baseline.sha256"
```

確認副本：

```bash
cmp "$LIVE_V5" "$D/portal/10767_v5.mp4"
cmp "$ANIME_V5" "$D/portal/18149_v5.mp4"

cmp "$LIVE_V5" "$OUT/10767_v5.mp4"
cmp "$ANIME_V5" "$OUT/18149_v5.mp4"
```

### 備份重要暫存腳本

```bash
mkdir -p "$QA/snapshot/live" "$QA/snapshot/cup"

cp -p \
  "$D/media.py" \
  "$D/proof.py" \
  "$D/plan.json" \
  "$D/cuts.json" \
  "$D/qa.md" \
  "$D/checkportal.js" \
  "$QA/snapshot/"

cp -p \
  "$D/live/livefix.py" \
  "$D/live/live_donors.npz" \
  "$D/live/live_qa.py" \
  "$QA/snapshot/live/"

cp -p \
  "$D/cup/cup.py" \
  "$D/cup/finish.py" \
  "$QA/snapshot/cup/"
```

正式收尾前，應另將必要工作材料保留到有權限的持久私人目錄。

`/tmp` 可能在系統重啟或清理後消失。

---

## 2.2 Step 1：確認執行環境

```bash
cd "$ROOT"

.venv/bin/ct clean --doctor
```

要求：

```text
ok: True
sam2_ready: True
ffmpeg_ready: True
zero_api_mode: True
```

確認實際載入的程式碼：

```bash
"$PY" - <<'PY'
import sys
import cv2
import numpy
import vidclean
import vidclean.v4.delivery as delivery
import vidclean.v4.repair as repair
import vidclean.v4.plates as plates

print("Python", sys.executable)
print("OpenCV", cv2.__version__)
print("NumPy", numpy.__version__)
print("VidClean", vidclean.__file__)
print("delivery", delivery.__file__)
print("repair", repair.__file__)
print("plates", plates.__file__)
PY
```

必須確認核心模組來自：

```text
<HOME>/Desktop/測試專用/cinetoken/tools/vidclean/src/
```

如果實際載入的是另一份舊版安裝套件，先修正 `PYTHONPATH`。

不要直接在 CineToken 核心 `.venv` 安裝 VidClean 的所有 AI dependencies。

---

## 2.3 Step 2：重新執行程式測試

```bash
cd "$ROOT"

"$PY" -m unittest discover \
  -s "$ROOT/tools/vidclean/tests" \
  -v \
  > "$QA/tests.log" 2>&1

tail -20 "$QA/tests.log"
```

檢查：

```bash
grep -nE 'FAIL|ERROR|skipped|ResourceWarning' \
  "$QA/tests.log" || true
```

最低要求：

- 無新增 failure。
- 無 error。
- 所有新增測試正常執行。
- 跳過測試要列明原因。
- 真實參考影片測試缺失，不可視為真實素材已驗證。
- 若後續調整 G0、保護區或快取，補上該問題的針對性 regression test。

---

## 2.4 Step 3：重新建立真實影片 QA 報告

這個步驟只需分析目前影片，不需要影片重新編碼。

### 3A. G0、Grid、Fidelity、SHA 綁定

```bash
cd "$ROOT"

"$PY" - <<'PY'
import os
import json
import collections
from pathlib import Path

import cv2

from vidclean.probe import probe_video
from vidclean.encode import verify_fidelity
from vidclean.v4.delivery import gate_encoded, write_report
from vidclean.v4.plates import fingerprint

cv2.setNumThreads(1)

qa = Path(os.environ["QA"])

jobs = {
    "10767": (
        Path(os.environ["LIVE_SRC"]),
        Path(os.environ["LIVE_V5"]),
        [
            0, 26, 27, 28, 152, 594, 1203, 1223,
            1224, 1226, 1230, 1256, 1291, 1292,
            1293, 1944, 2061, 2562, 3625, 3626,
            3627, 3718, 4029, 4081,
        ],
    ),
    "18149": (
        Path(os.environ["ANIME_SRC"]),
        Path(os.environ["ANIME_V5"]),
        [
            0, 360, 555, 723, 756, 765, 770,
            829, 830, 891, 957, 958, 1176,
            1560, 1968, 2172, 2190, 2316,
            2327, 2328, 2329, 2340, 2470,
            2550, 2614, 3000, 4122,
        ],
    ),
}

for code, (src, dst, picks) in jobs.items():
    info = probe_video(src)
    report = gate_encoded(src, dst, info)

    report["input_sha256"] = fingerprint(src)
    report["output_sha256"] = fingerprint(dst)

    report["fidelity"] = verify_fidelity(
        src,
        dst,
        sample_frames=picks,
        max_lag=0,
        min_psnr=39,
        min_ssim=0.975,
        max_bgr_drift=3.0,
    )

    report["review_status"] = "PENDING_MANUAL_REVIEW"

    grid = report["grid_review"]

    print("\n", code)
    print("SHA", report["output_sha256"])
    print("G0", report["g0_structure"])
    print("Decoded", grid["n_decoded"])
    print("Grid runs", len(grid["runs"]))
    print("ROI distribution", collections.Counter(
        tuple(item["roi"]) for item in grid["runs"]
    ))

    print("Fidelity", {
        k: v for k, v in report["fidelity"].items()
        if k != "frames"
    })

    write_report(qa / code / "encoded_review.json", report)
PY
```

### 預期結果

若影片與程式碼仍未變更，結果應接近本次：

```text
10767
  G0 passed=False
  lag_nonzero=1
  untouched_psnr=52.49
  grid runs=63

18149
  G0 passed=True
  lag_nonzero=0
  untouched_psnr=50.62
  grid runs=124
```

如果實際結果不同，先比對：

- SHA-256。
- Python module 實際位置。
- OpenCV / FFmpeg 版本。
- 程式碼修改。
- fps、色彩解碼。
- 參數。

不要為了得到相同數字修改門檻。

---

### 3B. 音訊與影像 PTS 精確比對

```bash
"$PY" - <<'PY'
import os
import json
import hashlib
import subprocess
from pathlib import Path

qa = Path(os.environ["QA"])

def probe(path, *args):
    return json.loads(subprocess.check_output([
        "ffprobe", "-v", "error",
        *args,
        "-of", "json",
        str(path),
    ]))

def streams(path):
    return probe(path, "-show_streams")["streams"]

def packets(path, selector, audio=False):
    args = [
        "-select_streams", selector,
        "-show_packets",
        "-show_entries",
        "packet=pts_time,duration_time,data_hash",
    ]

    if audio:
        args += ["-show_data_hash", "sha256"]

    return probe(path, *args).get("packets", [])

def timing(rows):
    return sorted(
        (
            r.get("pts_time", ""),
            r.get("duration_time", ""),
        )
        for r in rows
    )

def audio_digest(rows):
    return hashlib.sha256(
        "".join(r["data_hash"] for r in rows).encode()
    ).hexdigest()

jobs = [
    ("10767", Path(os.environ["LIVE_SRC"]),
              Path(os.environ["LIVE_V5"])),
    ("18149", Path(os.environ["ANIME_SRC"]),
              Path(os.environ["ANIME_V5"])),
]

for code, src, dst in jobs:
    sa, sb = streams(src), streams(dst)

    av = packets(src, "v:0")
    bv = packets(dst, "v:0")

    aa = packets(src, "a:0", True)
    ba = packets(dst, "a:0", True)

    result = {
        "video_packets_src": len(av),
        "video_packets_dst": len(bv),
        "video_timing_equal": timing(av) == timing(bv),
        "audio_packets_src": len(aa),
        "audio_packets_dst": len(ba),
        "audio_timing_equal": timing(aa) == timing(ba),
        "audio_digest_src": audio_digest(aa),
        "audio_digest_dst": audio_digest(ba),
        "audio_data_equal": audio_digest(aa) == audio_digest(ba),
        "audio_stream_count_equal": (
            sum(s["codec_type"] == "audio" for s in sa)
            == sum(s["codec_type"] == "audio" for s in sb)
        ),
    }

    print(code, result)

    (qa / code / "packet_integrity.json").write_text(
        json.dumps(result, indent=2)
    )

    assert len(av) == len(bv)
    assert timing(av) == timing(bv)
    assert len(aa) == len(ba)
    assert timing(aa) == timing(ba)
    assert audio_digest(aa) == audio_digest(ba)
    assert result["audio_stream_count_equal"]
PY
```

以上針對目前兩片的單一音軌。

未來若有多音軌，必須逐個 `a:0`、`a:1` 等比對，並保留各音軌的語言、用途、聲道及必要的 metadata。

---

## 2.5 Step 4：10767 第 1 幀專項驗收

### 重現 G0 的判定

```bash
"$PY" - <<'PY'
import os
from pathlib import Path

import cv2
import numpy as np

from vidclean.probe import probe_video
from vidclean.v4.io import iter_frames
from vidclean.v4.gates import _tile_psnr

src = Path(os.environ["LIVE_SRC"])
dst = Path(os.environ["LIVE_V5"])

a = dict(iter_frames(src, probe_video(src), stop=33))
b = dict(iter_frames(dst, probe_video(dst), stop=33))

for t in range(1, 33):
    sc = {
        k: round(float(_tile_psnr(a[t+k], b[t])), 5)
        for k in (-1, 0, 1)
    }

    print(
        t,
        sc,
        "raw_delta",
        round(float(cv2.absdiff(a[t-1], a[t]).mean()), 5),
        "out_delta",
        round(float(cv2.absdiff(b[t-1], b[t]).mean()), 5),
        "duplicate",
        np.array_equal(b[t-1], b[t]),
    )
PY
```

### 需要確認四件事

1. f0–f10 是否真的有重複、停格或提早顯示。
2. f0、f1、f2 是否都屬於幾乎不動的自然開場。
3. 進入明顯動作時，口型、手部、畫面活動是否和 V4 同步。
4. 封包 PTS、duration、幀數是否維持一致。

### 判定方式

| 情況 | 處置 |
|---|---|
| 真有漏幀或重複幀 | FAIL，回到來源修正 |
| 多個連續有明顯運動的影格偏移 | FAIL |
| 只有單一低動態幀異常，其他證據一致 | 高度疑似誤報，建立額外證據 |
| 無法判斷 | HOLD |

若證實是 detector 的低動態誤報：

- 保留原本 G0 FAIL。
- 將「低動態且不可辨別」與「明確錯幀」分離。
- 補負面測試，包括真實一幀偏移、重複幀、漏幀。
- 通過測試後才調整判定邏輯。
- 不可單純把 `0.15` 放寬到 `0.3`，讓這次數字變綠。

---

## 2.6 Step 5：建立全部格紋候選清單

### 產出可逐項簽核的 CSV

```bash
"$PY" - <<'PY'
import os
import csv
import json
from pathlib import Path

qa = Path(os.environ["QA"])

for code, fps in [("10767", 30), ("18149", 24)]:
    report = json.loads(
        (qa / code / "encoded_review.json").read_text()
    )

    grid = report["grid_review"]

    target = qa / code / "grid_review.csv"

    with target.open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f)

        out.writerow([
            "id",
            "output_sha256",
            "start_frame",
            "end_frame",
            "start_seconds",
            "end_seconds",
            "roi",
            "sample_count",
            "peak_frame",
            "peak_score",
            "decision",
            "reason",
            "evidence",
            "reviewer",
        ])

        for i, run in enumerate(grid["runs"], 1):
            selected = [
                s for s in grid["samples"]
                if s["roi"] == run["roi"]
                and run["start"] <= s["frame"] <= run["end"]
            ]

            peak = max(selected, key=lambda s: s["score"])

            out.writerow([
                f"{code}-{i:03}",
                report["output_sha256"],
                run["start"],
                run["end"],
                round(run["start"] / fps, 4),
                round(run["end"] / fps, 4),
                str(run["roi"]),
                run["count"],
                peak["frame"],
                peak["score"],
                "PENDING",
                "",
                "",
                "",
            ])

    print(code, len(grid["runs"]), target)
PY
```

### 每段只允許以下裁決

| Decision | 定義 |
|---|---|
| `CONFIRMED_DEFECT` | 確認可見格紋、殘留、接縫或補畫問題 |
| `FALSE_POSITIVE` | 已有對照證據證明是自然圖像內容 |
| `SOURCE_ARTIFACT` | V4 或原片原本就存在的缺陷 |
| `FIXED_RECHECKED` | 已修復，且在新 SHA 上重新驗證 |
| `PENDING` | 尚未判定 |
| `BLOCKED` | 缺少原始資料或無法可靠判斷 |

`SOURCE_ARTIFACT` 仍要看是否違反 Tommy 的成品品質要求。

例如 V4 已經有格紋，而 V5 完整保留該格紋，依然不符合本案交付需求。

### 實際審查順序

第一輪：

```text
每段 start
每段峰值 peak
每段 midpoint
每段 end
前後各 3 幀
```

第二輪：

所有與：

```text
頭髮、眼睛、臉部、字幕、手指、杯身、
原浮水印移動區、轉場、飛球
```

相交的區域，逐幀審查。

第三輪：

正常速度觀看整段並慢放。

大量候選可以依同一鏡頭合併觀看，CSV 中每個候選仍需保留個別裁決與證據位置。

---

## 2.7 Step 6：生成原尺寸 BEFORE / AFTER 對照圖

以下命令適合產生高風險幀的無縮放 PNG。

不重新編碼影片。

```bash
"$PY" - <<'PY'
import os
from pathlib import Path

import cv2
import numpy as np

from vidclean.probe import probe_video
from vidclean.v4.io import iter_frames

cv2.setNumThreads(1)

qa = Path(os.environ["QA"])

jobs = {
    "10767": {
        "src": Path(os.environ["LIVE_SRC"]),
        "dst": Path(os.environ["LIVE_V5"]),
        "groups": [
            ("opening", [0,1,2,3,24,25,26,27,28,29,30],
             (270,266,670,470)),

            ("face", [125,144,152,156,160,180,210,250,290],
             (205,90,1075,612)),

            ("cabinet", [
                1200,1202,1203,1212,1222,1223,1224,
                1226,1230,1238,1246,1256,1265,
                1285,1289,1290,1291,1292,1293,1295,1304,
             ], (0,0,438,200)),

            ("mouth", [2035,2050,2060,2061,2070,2080,2085,2110],
             (205,90,1075,612)),

            ("phone", [3624,3625,3626,3627,3628],
             (256,210,666,428)),
        ],
    },

    "18149": {
        "src": Path(os.environ["ANIME_SRC"]),
        "dst": Path(os.environ["ANIME_V5"]),
        "groups": [
            ("corner30", [719,720,721,722,723,724,730,
                          740,748,756,760,765,770,780,891,957,958],
             (840,0,1280,180)),

            ("grid_exact", [723,730,740,748,756,760,765,770],
             (995,0,1205,76)),

            ("cup_hand", [723,730,740,748,756,760,761,
                          765,780,810,824,829,830,
                          840,842,870,882,891,910,930,950,955,957],
             (355,490,955,720)),

            ("hair", [555,958,1090,1147,1173,1174,1176,
                      1200,1238,1239,1260,1560,1776,1968],
             (0,0,1280,252)),

            ("eye", [2171,2172,2181,2190,2210,2250,
                     2300,2304,2310,2316,2321,2324,
                     2327,2328,2329,2330,2333,2336,
                     2340,2380,2430,2470,2500,2550,2614,2615,2616],
             (840,0,1280,180)),
        ],
    },
}

for code, job in jobs.items():
    groups = job["groups"]

    wanted = {}
    for name, frames, box in groups:
        for t in frames:
            wanted.setdefault(t, []).append((name, box))

    src = job["src"]
    dst = job["dst"]

    a = iter_frames(src, probe_video(src), stop=max(wanted))
    b = iter_frames(dst, probe_video(dst), stop=max(wanted))

    completed = set()

    for (ta, raw), (tb, out) in zip(a, b):
        assert ta == tb

        if ta not in wanted:
            continue

        completed.add(ta)

        for name, (x1,y1,x2,y2) in wanted[ta]:
            before = raw[y1:y2, x1:x2]
            after = out[y1:y2, x1:x2]

            diff = cv2.absdiff(before, after)
            diff = np.clip(
                diff.astype(np.uint16) * 4, 0, 255
            ).astype(np.uint8)

            pair = np.hstack([before, after, diff])

            directory = qa / code / "native" / name
            directory.mkdir(parents=True, exist_ok=True)

            target = directory / f"f{ta:05}.png"

            assert cv2.imwrite(str(target), pair)

    assert completed == set(wanted), sorted(set(wanted)-completed)
    print(code, "native comparison complete")
PY
```

每張圖依序為：

```text
左：V4 母帶
中：目前 V5
右：差異圖 ×4
```

右側差異圖只供定位變更區域。

不能因為差異圖中看得到變化就自動判定有問題，也不能以差異圖取代正常觀看。

---

## 2.8 10767 真人逐項驗收細節

### A. f27 開場飛球

```text
FPS       30
Frame     27
Time      0.900 秒
修復 ROI  [418,325,520,429]
觀看 ROI  [270,266,670,470]
Donor     f26
```

原始碼：

```text
$D/live/livefix.py
$D/live/live_qa.py
```

實際邏輯：

```python
if frame_number == 27:
    return composite(
        frame,
        OPENING_ORB,
        OPENING_DONOR,
        OPENING_FEATHER,
        OPENING_BORDER,
    )
```

#### 必看

```text
f24–30
正常速度 0–2 秒
0.5×
逐幀
```

#### PASS

- 飛球外緣、葉片、半透明圓影皆消失。
- 背景人物沒有突然停止。
- 窗戶與辦公室透視連續。
- 看不到方形補片。
- f26 → f27 → f28 沒有亮度跳動。

#### FAIL

- 只有一幀仍存在圓形亮影。
- 修復時人物位置短暫倒退。
- 補片像是固定貼紙。
- 邊緣有白框或模糊雲霧。

---

### B. f152–160 眼睛

```text
約 5.07–5.33 秒
觀看 ROI [205,90,1075,612]
```

這是較早版本曾發生眼睛被補成閉眼的高風險位置。

#### 必看

```text
f125–290
尤其 f144、152、156、160、180
```

核對：

- 上下眼皮。
- 虹膜、眼白。
- 眉毛與眼角。
- 移動文字原本經過的方向。
- 臉部光影是否持續。

#### PASS

眼睛自然張合、眼神與 V4 一致，不因遮罩產生多餘眨眼或眼皮黏合。

---

### C. 約 41 秒木櫃移動白字

這是 10767 最重要的驗收位置之一。

```text
真實修復幀    f1224–1292
時間          40.800–43.067 秒
修復 ROI      [33,60,374,144]
觀看 ROI      [0,0,438,200]
Donor frames  f1295–1304
```

#### 實際修復原理

從同一個鏡頭後面的 10 個乾淨畫面取得木櫃區域：

```python
donor = np.median(
    np.stack([
        source[n][cabinet]
        for n in range(1295, 1305)
    ]),
    axis=0,
)
```

使用：

```text
10 px 羽化
邊界距離 <=4 作曝光檢查
邊界中位絕對差 <=6
依邊界中位數補償曝光
最後 4 幀降低 opacity
```

尾段邏輯：

```python
fade = min(1.0, (END_FRAME-frame_number+1)/4)
```

#### 必看影格

```text
1200
1202
1203
1212
1222
1223
1224
1226
1230
1238
1246
1256
1265
1285
1289
1290
1291
1292
1293
1295
1304
```

尤其：

- f1226 白字最明顯的位置。
- f1256 延伸白色帶狀殘影。
- f1290–1293 補片退出。
- f1202–1222 舊的鏡像網址殘留風險。

#### PASS

- 木紋、櫃門直線、水平接縫均連續。
- 白字不再浮動。
- 沒有淡淡矩形區塊。
- 沒有突然變亮或變暗。
- 人物移動到前景時沒有被木紋遮住。
- 每幀都符合，不只抽幾張好看的圖。

#### 必須額外驗證

`livefix.composite()` 遇到：

```python
np.median(np.abs(edge_difference)) > 6
```

會直接回傳未修改的原幀。

此行為目前不會自動記入 `plates.rejected`。

所以不能看到：

```text
donor_rejected=[]
```

就認定真人所有目標幀都成功修補。

應額外確認 69 個櫃門目標幀是否都實際發生預期變更。

---

### D. f2050–2085 嘴巴與牙齒

```text
約 68.33–69.50 秒
觀看範圍 f2035–2110
```

要求：

- 嘴巴不是補成一團膚色。
- 嘴唇開合和台詞同步。
- 牙齒、嘴角、下巴沒有時序拖影。
- 不可把嘴型變化誤判為模型閃爍再抹平。

---

### E. f3626 手機區飛球

```text
時間       120.867 秒
修復 ROI   [388,263,505,376]
觀看 ROI   [256,210,666,428]
Donor      f3625
```

必看：

```text
f3624–3628
```

要求：

- 手機畫面原本的白色背景維持。
- 圓形殘影消失。
- UI 邊界、螢幕文字與反光不能被一起擦掉。
- 不能有前一幀畫面的停留感。

---

## 2.9 18149 動漫逐項驗收細節

### A. 30 秒右上角舊版格紋

```text
FPS             24
問題開始         f723 = 30.125 秒
代表幀           f756 = 31.500 秒
早期問題窗口     f723–770
完整鏡頭         f723–957
角標修復 ROI     [936,0,1280,116]
精確紋理 ROI     [995,0,1205,76]
擴大觀看 ROI     [840,0,1280,180]
```

`plan.json` 對應 entry：

```json
{
  "start": 723,
  "end": 957,
  "box": [936, 0, 1280, 116],
  "stride": 12,
  "feather": 15
}
```

#### 驗收順序

1. 看 V4 f756 原尺寸。
2. 看 V5 f756 原尺寸。
3. 同樣比較 f723、730、740、748、760、765、770。
4. 連續播放 f719–780。
5. 再播放 f723–957。
6. 特別看 f957 → f958 換鏡頭。

#### PASS

- 規律格紋消失。
- 右上角亮度漸層自然。
- 修復區沒有筆直的水平或垂直接縫。
- 不會每隔 12 幀出現一個新的形狀。
- 隨人物、攝影機變化，背景與遮罩邊界不會像固定貼紙。
- 角落不會被處理成過度光滑的灰色塊。

#### FAIL

- 格紋只是變淡，0.5× 仍看得出。
- 固定區域跟其他畫面畫質差距太大。
- 關鍵幀之間交叉淡化形成鬼影。
- 牆壁或背景亮暗呈現呼吸感。
- 原本角色髮絲被羽化吃掉。

---

### B. 約 30–40 秒杯身、珍珠、手指與字幕

```text
Frame range     f723–957
觀看 ROI        [355,490,955,720]
杯身動態 ROI    由 _cup_anchor() 決定
```

實際修補：

```text
$D/cup/cup.py
$D/cup/finish.py
$D/media.py
```

#### 杯子追蹤原理

`_cup_anchor()` 在：

```text
[280,300,720,660]
```

尋找藍色吸管。

HSV：

```text
Hue         92–112
Saturation  >=115
Value       >=115
```

Connected component：

```text
area >=300
height >=40
anchor x 有合理範圍
```

錨點約為吸管下緣。

本次從現有 V4 實測：

| Frame | Anchor X | Anchor Y |
|---|---:|---:|
| 723 | 413 | 399 |
| 730 | 419 | 401 |
| 740 | 445 | 423 |
| 748 | 448 | 426 |
| 756 | 449 | 426 |
| 760 | 449 | 426 |
| 780 | 450 | 426 |
| 824 | 465 | 444 |
| 829 | 520 | 477 |
| 830 | 502 | 487 |
| 840 | 505 | 499 |
| 891 | 505 | 501 |
| 957 | 505 | 501 |

#### 現行局部文字修補工作範圍

```python
left = x
top = y + 135
width = 160
height = 85
```

例如 f756：

```text
[449,561,609,646]
```

例如 f891：

```text
[505,636,665,721]
```

最後一個 Y 會受到畫面底部 720 裁切。

#### 字幕保護

`cup/finish.py` 使用：

```python
subtitle = cv2.dilate(
    ((saturation < 58) & (gray > 202)).astype("uint8"),
    np.ones((9,9), "uint8"),
)
```

並於最後：

```python
alpha[subtitle > 0] = 0
```

這一步非常重要。

先前版本只保護白色字芯，仍可能讓黑色描邊被修復範圍吃掉。現在擴大了保護範圍。

#### 杯身幾何遮罩切段

```text
f723–829
f830–957
```

使用不同的局部多邊形。

目前使用的補色基底：

```python
[152.,175.,203.]
```

再加上水平的小幅漸層。

這是針對本片材質建立的設定，不能原封不動套用到其他影片。

#### 必看影格

```text
723
730
740
748
756
760
761
765
780
810
824
829
830
840
842
870
882
891
910
930
950
955
957
```

#### 必看動態區間

```text
f723–765
f810–850
f880–920
f940–958
```

#### PASS

1. 手指之間的杯身不再有可辨識文字。
2. 沒有一兩幀深色字痕重新跑出來。
3. 手指邊緣連續，指節與皮膚輪廓清晰。
4. 珍珠大小與位置自然。
5. 珍珠不會突然消失或多出一顆。
6. 杯底透明度與陰影自然。
7. 中英文字幕字芯完整。
8. 字幕黑色外框完整。
9. 文字出現和消失時，杯身不閃爍。
10. 杯身不會像貼了一塊固定色紙。

#### 特別風險：f829 → f830

本次量測該處 anchor 位置發生明顯改變，同時修補多邊形也更換。

必須連續檢查：

```text
f824–840
```

確認 anchor 變化來自實際物件移動，沒有發生吸管誤追蹤或補色不連續。

---

### C. f723–760 男生手部

`media.py` 使用：

```text
Reference frame    f891
模板 ROI           [645,516,815,588]
搜尋 ROI           [595,460,865,620]
實際修補 ROI       [683,583,914,690] + dx,dy
```

判定：

```python
cv2.TM_SQDIFF_NORMED
score < 0.008
```

羽化：

```text
13 px
```

字幕保護：

```text
gray > 220
9×9 dilation
```

歷史 log 顯示代表採樣的匹配值：

```text
f724  0.003017
f728  0.001630
f732  0.002335
f736  0.005045
f740  0.004448
f744  0.001803
f748  0.001571
f752  0.001233
f756  0.004125
f760  0.003346
```

皆低於 0.008。

但這只是模板相似度。

#### PASS

- 握拳手部指節完整。
- 衣袖與手部關係自然。
- 原本的紋理模糊消失。
- 手部沒有被固定在同一姿勢而與身體錯位。
- `Oh dear,` 等字幕與描邊不受影響。
- f760 → f761 不出現突然變化。

---

### D. 約 49 秒的髮頂與角標

```text
f1176 = 49 秒
```

`keys.py` 基礎 plan 特別跳過：

```text
1174 <= start < 1239
```

這類區間包含人物頭部與上角高風險內容。

必查：

```text
f1147
f1173
f1174
f1176
f1200
f1238
f1239
f1260
```

原尺寸觀看：

```text
[0,0,1280,252]
```

在 100% 顯示比例下檢查：

- 髮頂自然曲線。
- 頭髮是否被切成平頂。
- 髮絲尖端是否突然消失。
- 頭頂是否出現一條固定的橫線。
- 補畫背景是否覆蓋角色。
- 是否仍有角標格紋未修乾淨。

**此段即使 grid 或 OCR 完全沒有警告，也必須觀看。**

---

### E. 82 秒移動橫幅

```text
f1968 = 82 秒
```

必看：

```text
f1920–2020
f2058–2075
```

檢查：

- 左右角標切換。
- 長條橫幅尾端。
- 頭髮與橫幅交界。
- 原浮水印消失前後的殘影。
- 是否存在左右模板使用錯誤造成的過度遮罩。

---

### F. 91 秒眼睛保護及人物移開後三角格紋

這是 18149 最新版最重要的驗收位置。

```text
FPS             24
問題鏡頭         f2172–2615
開始時間         90.500 秒
代表幀           f2190 = 91.250 秒
修復 ROI         [892,0,1280,118]
觀看 ROI         [840,0,1280,180]
```

#### 前次問題演變

第一版：

```text
完整右上矩形修補
→ 修復範圍侵入眼睛輪廓
```

第二版：

```text
加入固定眼睛保護多邊形
→ 眼睛得以保留
→ 人物移開後留下原本的三角形格紋
```

最後一版：

```text
f2172–2327 啟用保護
f2328–2615 移除固定保護
```

實際 `media.py`：

```python
if e["start"] == 2172:
    entries.append(dict(e, start=2328))
    e["end"] = 2327

    e["protect"] = [
        [850, 0],
        [969, 0],
        [1090, 80],
        [1118, 125],
        [850, 125],
    ]

    e["feather"] = 36
```

等效的最終計畫應理解為：

```json
[
  {
    "start": 2172,
    "end": 2327,
    "box": [892, 0, 1280, 118],
    "stride": 12,
    "feather": 36,
    "protect": [
      [850, 0],
      [969, 0],
      [1090, 80],
      [1118, 125],
      [850, 125]
    ]
  },
  {
    "start": 2328,
    "end": 2615,
    "box": [892, 0, 1280, 118],
    "stride": 12,
    "feather": 15
  }
]
```

#### OBSERVED｜本次實際影片的保護區變化

本次將多邊形內部的 V4 與現有 V5 進行比較。

| Frame | 保護區內平均絕對差 | P99 差異 |
|---|---:|---:|
| 2190 | 0.856 | 4 |
| 2210 | 0.888 | 4 |
| 2250 | 0.808 | 4 |
| 2316 | 0.578 | 3 |
| 2324 | 0.847 | 3 |
| 2327 | 0.711 | 3 |
| **2328** | **6.390** | **44** |
| 2329 | 5.874 | 42 |
| 2330 | 5.334 | 39 |
| 2340 | 5.950 | 30 |
| 2470 | 13.750 | 61 |
| 2500 | 20.072 | 77 |

這提供直接證據，說明最新影片在 f2328 開始確實改變了先前固定保護區內的內容。

這和舊報告記錄的長時間保護不同。

但變更幅度增加，也代表需要額外驗證是否出現突變或過度補畫。

#### 必看 f2328 前後

```text
2304
2310
2316
2321
2324
2327
2328
2329
2330
2333
2336
2340
```

必須逐幀看：

```text
f2316–2340
```

#### 必看人物重新出現

```text
2380
2430
2470
2500
2550
2614
2615
2616
```

從本次看到的 [pairs.jpg](</tmp/vidclean5.MK188X/pairs.jpg>)，V5 右上原本明顯的格紋已經大幅減輕，眼睛輪廓也比先前侵入式修補更完整。

但 f2470、2500 等位置的頭髮與背景重建仍應列入高優先級動態檢查。

#### PASS

- 眼角、眼皮與眉毛線條連續。
- 頭髮移動方向合理。
- f2328 前後無三角形殘留。
- f2327 → f2328 無突兀的亮度切換。
- 人物移開後不留下固定形狀。
- 人物重新進入時，髮絲與眼睛不被新補片侵入。

#### FAIL

任何一項成立即不放行：

- 眼睛局部變形。
- 眼睛被擦掉。
- 補片把頭髮壓成平頂。
- 三角形格紋仍然可見。
- 右上角變成一大塊均勻黑色。
- 切段時有一道閃光。
- 畫面有明顯柔焦矩形。

---

## 2.10 Step 7：完整 OCR、飛球、格紋、閃爍與細節稽核

### A. 格紋全幀補掃

現行 `gate_encoded()` 是 step=3，可再對最終候選補一次 step=1：

```bash
for code in 10767 18149
do
  file="$D/${code}_v5.mp4"

  rc=0

  "$PY" -m vidclean.cli audit-encoded \
    "$file" \
    --step 1 \
    --report "$QA/$code/grid_step1.json" \
    || rc=$?

  printf '%s audit-encoded exit=%s\n' "$code" "$rc"

  if [ "$rc" -ne 0 ] && [ "$rc" -ne 2 ]; then
    exit "$rc"
  fi
done
```

step=1 的 run 數量不能與 step=3 的候選數量直接比較。

它們採樣定義不同。

### B. 全幀顏色、閃爍、飛球候選掃描

```bash
for code in 10767 18149
do
  "$PY" -m vidclean.cli scan-leaks \
    "$D/${code}_v5.mp4" \
    --out-dir "$QA/$code/scan_final" \
    --float-step 1 \
    --json \
    > "$QA/$code/scan_final_summary.json"
done
```

若手上有經確認的浮動標模板，再加：

```bash
--template "/absolute/path/to/verified_template.png"
```

重要：

未提供模板時，`floating_spans=[]` 不代表已經完成所有浮動標模板檢測。

現行 `scan-leaks` 的 CLI 即使掃到問題也可能回傳 0。

必須解析內容。

```bash
"$PY" - <<'PY'
import os
import json
from pathlib import Path

qa = Path(os.environ["QA"])

for code in ("10767", "18149"):
    p = qa / code / "scan_final" / "leaks.json"
    d = json.loads(p.read_text())

    print(code, "frames_scanned", d["frames_scanned"])

    for k in (
        "yg_spans",
        "corner_frames",
        "floating_spans",
        "flicker_spans",
        "yellow_popin_spans",
    ):
        print(k, len(d.get(k, [])))
PY
```

### C. 補 G3、G4、G5

對兩支目前的 V4 修復候選，可直接使用現有 API。

```bash
"$PY" - <<'PY'
import os
from pathlib import Path

import cv2

from vidclean.probe import probe_video
from vidclean.v4 import gates
from vidclean.v4.run import _shot_map
from vidclean.v4.delivery import write_report
from vidclean.v4.plates import fingerprint

cv2.setNumThreads(1)

qa = Path(os.environ["QA"])

jobs = [
    ("10767", Path(os.environ["LIVE_SRC"]),
              Path(os.environ["LIVE_V5"])),
    ("18149", Path(os.environ["ANIME_SRC"]),
              Path(os.environ["ANIME_V5"])),
]

for code, src, dst in jobs:
    info = probe_video(src)
    cuts, _ = _shot_map(src, info)

    ocr = gates.gate_ocr(
        dst,
        probe_video(dst),
        qa / code / "ocr_hits.jpg",
        step=1,
        workers=1,
    )

    dt = gates.gate_detail_temporal(
        src,
        dst,
        info,
        step=1,
        cuts=cuts,
    )

    result = {
        "input_sha256": fingerprint(src),
        "output_sha256": fingerprint(dst),
        "cut_count": len(cuts),
        "g3_ocr": ocr,
        "g4_detail": dt["detail"],
        "g5_temporal": dt["temporal"],
    }

    write_report(
        qa / code / "ocr_detail_temporal.json",
        result,
    )

    print(code, {
        "ocr": ocr["passed"],
        "ocr_samples": ocr["sampled"],
        "detail": dt["detail"]["n_flags"],
        "temporal": dt["temporal"]["n_flags"],
    })
PY
```

使用單一 OCR worker 是針對此機器的保守起點。

通過 CPU、記憶體與結果對照後才提高 worker 數。

### D. G1、G2 的證據缺口

目前使用 V4 成品作為來源，已經沒有原始 watermark 軌跡與完整原始模板。

因此：

- 可重新偵測可見的殘留。
- 可對已知 bumper 位置做獨立檢查。
- 可從經授權、實際具備該品牌的素材取得模板。
- 必須記錄哪些品牌模板已取得、哪些缺失。

不可自行建立空的 probes 清單，再把回傳的預設 `passed=True` 當作完整品牌驗證。

---

## 2.11 Step 8：Portal 瀏覽器驗收 SOP

### OBSERVED｜目前 Portal 結構

```text
portal/
├── index.html
├── 18149.html
├── 10586.html
├── 10767_v5.mp4
├── 18149_v5.mp4
├── 10767_mobile_v4.mp4
├── 18149_mobile_v4.mp4
└── 其他歷史預覽與 proof
```

目前首頁包含兩片，18149 專頁只顯示動漫片。

`checkportal.js` 與兩個 HTML 內嵌的 JavaScript 經本次比對一致。

### 特別提醒

`checkportal.js` 是 Portal 的實際互動程式。

它不是 Playwright 測試，也不是執行以下指令就能完成的驗收：

```bash
node checkportal.js
```

程式依賴瀏覽器的 `document` 與 `HTMLVideoElement`。

---

### A. 建立本機預覽

建議只提供公開靜態資產，避免將 `.git`、私人 QA 目錄一起暴露。

```bash
mkdir -p "$QA/site"

cp -p \
  "$D/portal/index.html" \
  "$D/portal/18149.html" \
  "$D/portal/10586.html" \
  "$QA/site/"

for file in "$D"/portal/*.mp4 "$D"/portal/*.jpg
do
  [ -f "$file" ] || continue
  cp -p "$file" "$QA/site/"
done
```

啟動本機服務：

```bash
"$PY" -m http.server 8787 \
  --bind 127.0.0.1 \
  --directory "$QA/site"
```

測試網址：

```text
http://127.0.0.1:8787/
http://127.0.0.1:8787/18149.html
```

注意 Python 的簡易 HTTP Server 在不同版本下，影片 range request 支援可能不足。

若 seek 不穩定，需辨別是 Portal JS 問題還是本機伺服器不支援位元組範圍請求，再使用支援 Range 的既有靜態伺服器驗證。

### B. 瀏覽器限制

依 Tommy 的操作規範：

- 使用既有 Codex Chrome Extension 驗收通路。
- 使用測試專用或 agent tab。
- 不搶使用者目前工作視窗。
- 不使用 Chrome DevTools MCP、直接 CDP、另開 Chrome binary、Playwright browser 或 Safari 來繞過既定測試限制。
- 若 Helium 環境無法取得規定的 Chrome 驗收通路，記錄 `visual UX 未驗證`。
- 不可因 HTML 與 JS 靜態檢查通過就宣稱瀏覽器已測。

---

### C. Portal 必測清單

#### P01｜首頁版本辨識

**操作**

1. 開啟首頁。
2. 觀察兩個播放器。
3. 查看 V4/V5 按鈕狀態。
4. 閱讀版本說明。

**通過條件**

- 預設為 V5。
- 可以分辨哪個版本正在顯示。
- `aria-pressed` 狀態與畫面一致。
- 使用者可看見「V4 母帶修復版」與「V4 手機預覽壓縮不同」。
- 裝置較窄時文字沒有被截斷。

---

#### P02｜31.5 秒同時間切換

**操作**

1. 尋找 18149。
2. 點擊 `0:31 右上角與字幕`。
3. 確認定位在 31.5 秒附近。
4. 暫停。
5. 切到 V4。
6. 等待載入完成。
7. 再切回 V5。

**PASS**

- 不跳回 0 秒。
- 畫面仍為相同鏡頭。
- 暫停狀態維持。
- 可以辨認右上角與杯子的差異。
- 若有正常 seek 容差，建議落在一幀附近，最慢也不應跳到明顯不同的畫面。

現行 JS 依賴：

```javascript
pending = {
  t: video.currentTime,
  playing: !video.paused,
  rate: video.playbackRate
}
```

在 `loadedmetadata` 恢復：

```javascript
video.currentTime = Math.min(t, video.duration)
video.playbackRate = rate
```

這條路徑必須實際操作。

---

#### P03｜播放中切版本

1. 開始播放 18149。
2. 播到 31.5 秒附近。
3. 播放中切換 V4。
4. 再切回 V5。

**PASS**

- 恢復先前時間。
- 保留播放意圖。
- 若瀏覽器限制自動播放，會顯示「請點影片上的播放鍵繼續」。
- 不會只切換按鈕顏色而影片未切換。
- 不會音畫重播或多個音源重疊。

---

#### P04｜0.5× 慢放

1. 點慢放。
2. 播放 10 秒真實時間。
3. 確認影片大約前進 5 秒。
4. 在慢放中切換 V4、V5。
5. 再點一次恢復正常速度。

**PASS**

```text
1.0 → 0.5 → 版本切換保留 0.5 → 1.0
```

按鈕 `aria-pressed` 與實際播放速度一致。

---

#### P05｜兩片互停

1. 播放 10767。
2. 再播放 18149。
3. 再回去播放 10767。

**PASS**

同時只有一個影片播放，其他影片暫停。

當前程式監聽：

```javascript
video.addEventListener('play', ...)
```

仍需確認慢網路與切版本時不會出現延遲重啟另一個播放器的競態。

---

#### P06｜快速連續操作

1. 快速切換 `V5 → V4 → V5`。
2. 載入期間按另一個章節。
3. 載入期間點慢放。
4. 再按播放或暫停。

**PASS**

- 最後顯示版本與最後一次操作一致。
- 不會回到最早的時間。
- 不會卡死。
- 不會顯示錯誤版本的時間或畫面。

這是 `pending` 物件最容易出錯的地方。

---

#### P07｜載入失敗與復原

在獨立測試副本中建立失敗案例，不能破壞原 Portal。

```bash
mkdir -p "$QA/site-failure"

cp -p \
  "$QA/site/index.html" \
  "$QA/site/18149.html" \
  "$QA/site-failure/"

cp -p \
  "$QA/site/10767_v5.mp4" \
  "$QA/site/18149_v5.mp4" \
  "$QA/site-failure/"
```

此測試副本刻意不提供 V4。

另啟動：

```bash
"$PY" -m http.server 8788 \
  --bind 127.0.0.1 \
  --directory "$QA/site-failure"
```

操作：

1. 開始播放 V5。
2. 切換 V4。
3. 等待錯誤。
4. 點回 V5。
5. 測試下載與重新整理。

預期錯誤提示：

```text
影片載入失敗，請重新整理或下載 V5。
```

**PASS**

- 明確說明載入失敗。
- V5 正常時可以切回。
- 原本可用的下載連結正常。
- 可以重新整理重試。
- 錯誤時不會誤導使用者當前影片已成功載入。

**OBSERVED 的功能限制：目前沒有專門的「重試」按鈕。**

現有 fallback 主要依賴重新整理與下載 V5。

若連 V5 本身也不存在，下載同一 URL 也可能失敗。這部分需另測，必要時提供獨立的既有 Release 下載來源。

---

#### P08｜所有章節

10767：

| 按鈕時間 | 驗收目的 |
|---|---|
| 0.45s | 開場飛球 |
| 4.8s | 臉部與眼睛 |
| 40.4s | 木櫃白字 |
| 67.7s | 嘴型 |
| 120.4s | 手機飛球 |

18149：

| 按鈕時間 | 驗收目的 |
|---|---|
| 0s | 左上角 |
| 29.9s | 手持杯 |
| 31.5s | 格紋與字幕 |
| 49s | 頭髮 |
| 82s | 移動橫幅 |
| 91.25s | 眼睛輪廓 |
| 125s | 畫面切換 |

每一個都要確認：

- 按鈕存在。
- 可以點擊。
- 跳轉到正確章節。
- 顯示對應內容。
- V4/V5 切換後仍可使用。

目前 `portalgen.py` 原始資料未包含後來手動加入的 91.25 秒入口。

**不可直接重跑舊版 `portalgen.py` 把它覆蓋掉。**

---

#### P09｜手機與鍵盤

至少記錄：

```text
Chrome 桌機
手機寬度直式
手機寬度橫式
實際手機裝置
```

檢查：

- 觸控範圍。
- 橫向溢出。
- 全螢幕退出、返回。
- 速度與版本切換。
- 影片上下切換時的音訊。
- Tab、Enter、Space。
- 螢幕閱讀器可讀狀態。
- 實際下載檔案與候選 SHA 一致。

桌機模擬手機只能算 responsive evidence，不能代替實際手機播放驗收。

---

## 2.12 Step 9：發現問題時的局部增量修補

### 最重要的技術邊界

目前必須區分三件事：

| 工作 | 是否能只做局部 |
|---|---|
| 重新生成指定影格的模型 patch | 可以 |
| 重新生成特定區域的 LaMa anchor | 可以 |
| 原尺寸局部 A/B，完全不建立長影片 | 可以 |
| 將新 patch 安全套進最終完整 H.264 MP4 | 現行 V5 仍需一次完整最終編碼 |
| 直接用 `run-vidclean-v5.sh --plan` 修改原 V5 的幾幀且完全不碰其他編碼幀 | 目前不支援 |

**嚴禁承諾已經完成真正的 H.264 局部位元流無損替換。**

`repair.py` 優化的是 AI 推論、解碼窗口與局部修補成本。

目前的 `final_encode()` 仍會順序處理整片，這是為了保持來源時間軸與音軌一致。

正確節奏：

```text
局部修正
→ 局部 A/B
→ 再局部修正
→ 局部 A/B
→ 全部確認後一次封裝
→ 最終影片 QA
```

---

### 範本 A：用 `Plates.apply()` 只測 f2328–2340

這個範本不會重新輸出影片，只生成對比 PNG 與必要 anchor。

```bash
export PATCH_PREVIEW="$QA/18149/plate_preview"

mkdir -p "$PATCH_PREVIEW"

"$PY" - <<'PY'
import os
from pathlib import Path

import cv2
import numpy as np

from vidclean.probe import probe_video
from vidclean.v4.io import iter_frames
from vidclean.v4.plates import Plates

src = Path(os.environ["ANIME_SRC"])
d = Path(os.environ["D"])
out = Path(os.environ["PATCH_PREVIEW"])

entries = [
    {
        "start": 2328,
        "end": 2615,
        "box": [892,0,1280,118],
        "stride": 12,
        "feather": 15,
    }
]

selected = {
    2327,2328,2329,2330,2333,2336,2340
}

p = Plates(src, entries, d / "plates")

try:
    for t, frame in iter_frames(
        src,
        probe_video(src),
        stop=max(selected),
    ):
        if t not in selected:
            continue

        transformed = p.apply(t, frame.copy())

        before = frame[:180,840:1280]
        after = transformed[:180,840:1280]

        pair = np.hstack([before,after])

        assert cv2.imwrite(
            str(out / f"f{t:05}.png"),
            pair,
        )

    print("generated", p.generated)
    print("cache_hits", p.hits)
    print("rejected", p.rejected)
finally:
    p.close()
PY
```

若要測新的 `stride`、`box`、`feather`：

- 每次只改一個影響結果的因素。
- A/B 使用同一批幀。
- 保留舊版結果。
- 不要直接重跑整部動漫。

---

### 範本 B：依真實眼睛位置拆分保護區

目前版本已採用 f2328 分段。

若後續驗收發現眉毛或眼睛在 f2328 仍有部分被侵入，不建議直接延長整段固定多邊形。

可建立新的局部候選。

```python
entries = [
    {
        "start": 2172,
        "end": 2315,
        "box": [892, 0, 1280, 118],
        "stride": 12,
        "feather": 36,
        "protect": [
            [850, 0],
            [969, 0],
            [1090, 80],
            [1118, 125],
            [850, 125],
        ],
    },
    {
        "start": 2316,
        "end": 2327,
        "box": [892, 0, 1280, 118],
        "stride": 6,
        "feather": 24,
        "protect": [
            [850, 0],
            [969, 0],
            [1090, 80],
            [1118, 125],
            [850, 125],
        ],
    },
    {
        "start": 2328,
        "end": 2615,
        "box": [892, 0, 1280, 118],
        "stride": 12,
        "feather": 15,
    },
]
```

這是**實驗範本，未實測**。

如果需要真正的動態保護，必須讓保護範圍隨角色位置改變。

---

### 範本 C：使用動態保護遮罩

適用於：

- 眼睛移動。
- 嘴型移動。
- 手指遮住杯身。
- 頭髮進入角標區。
- 字幕出現後離開。

```python
import cv2
import numpy as np

def restore_protected_pixels(
    original,
    repaired,
    protect_mask,
    radius=4,
):
    if original.shape != repaired.shape:
        raise ValueError("frame shape mismatch")

    if protect_mask.shape != original.shape[:2]:
        raise ValueError("mask shape mismatch")

    mask = (protect_mask > 0).astype(np.uint8)

    if not mask.any():
        return repaired

    outside = 1 - mask

    distance = cv2.distanceTransform(
        outside,
        cv2.DIST_L2,
        5,
    )

    k = np.clip(
        distance / max(1, radius),
        0,
        1,
    )

    weight = k * k * (3 - 2 * k)
    weight = weight[..., None]

    result = (
        original.astype(np.float32)
        + (
            repaired.astype(np.float32)
            - original.astype(np.float32)
        ) * weight
    )

    result = np.rint(result).clip(0,255).astype(np.uint8)

    assert np.array_equal(
        result[mask > 0],
        original[mask > 0],
    )

    return result
```

使用方式：

```python
def transform(t, original):
    before = original.copy()

    repaired = plates.apply(t, original.copy())

    protect = verified_protect_masks.get(t)

    if protect is not None:
        repaired = restore_protected_pixels(
            before,
            repaired,
            protect,
            radius=4,
        )

    return repaired
```

其中 `verified_protect_masks` 必須來自已驗證的逐幀遮罩。

不可直接把完整原始浮水印區域都當作保護區，否則會把浮水印一起還原。

---

### 範本 D：用 `repair_windows()` 只重算指定影格

適用於 AI 修復真的失敗，需要局部跑 ProPainter 的情況。

先準備：

```text
<QA>/masks/
├── 2328.png
├── 2329.png
└── 2330.png
```

每個 mask：

```text
尺寸 1280×720
單通道 grayscale
白色 255 表示要修補
黑色 0 表示保留
```

**先完成手工或追蹤遮罩確認，不能直接拿以下幀號當成必須重畫。**

```bash
export STAGE="$ANIME_SRC"
export MASK_DIR="$QA/masks"

mkdir -p "$QA/patches/18149"
```

如果未來有完整 FFV1 stage，優先將 `STAGE` 指向該無損中繼。

目前範例使用 V4 母帶。

```bash
"$PY" - <<'PY'
import os
import json
from pathlib import Path

import cv2
import numpy as np

from vidclean.probe import probe_video
from vidclean.v4.run import _PP
from vidclean.v4.repair import (
    repair_windows,
    validate_patches,
    _read_window,
)
from vidclean.v4.io import apply_patches
from vidclean.v4.delivery import write_report

stage = Path(os.environ["STAGE"])
mask_dir = Path(os.environ["MASK_DIR"])
qa = Path(os.environ["QA"])
d = Path(os.environ["D"])

info = probe_video(stage)

masks = {}

for p in sorted(mask_dir.glob("*.png")):
    t = int(p.stem)

    mask = cv2.imread(
        str(p),
        cv2.IMREAD_GRAYSCALE,
    )

    if mask is None:
        raise RuntimeError(p)

    if mask.shape != (info.height, info.width):
        raise RuntimeError(("invalid mask", p, mask.shape))

    mask = np.where(
        mask > 127,
        255,
        0,
    ).astype(np.uint8)

    if mask.any():
        masks[t] = mask

if not masks:
    raise RuntimeError("No reviewed repair masks supplied")

cuts = set(json.loads(
    (d / "cuts.json").read_text()
))

cache = qa / "patches" / "18149"

try:
    patches = repair_windows(
        _PP.get(),
        stage,
        info,
        masks,
        cuts,
        cache,
        context=6,
        chunk=12,
        max_side=640,
        pad=20,
        feather=1.2,
    )
finally:
    _PP.release()

targets = sorted(masks)

if targets[-1] - targets[0] > 60:
    raise RuntimeError(
        "Split distant repair groups before preview validation"
    )

frames = _read_window(
    stage,
    info,
    targets[0],
    targets[-1],
)

report = validate_patches(
    frames,
    patches,
    masks,
)

write_report(
    qa / "18149" / "patch_validation.json",
    report,
)

print(report)

assert report["passed"]
assert report["outside_changed_pixels"] == 0
assert report["changed_mask_pixels"] > 0

preview = qa / "18149" / "repair_preview"
preview.mkdir(parents=True, exist_ok=True)

for t in targets:
    before = frames[t]
    after = apply_patches(before, patches[t])

    pair = np.hstack([
        before[:180,840:],
        after[:180,840:],
    ])

    assert cv2.imwrite(
        str(preview / f"f{t:05}.png"),
        pair,
    )
PY
```

#### 注意

這段 Python 使用 `_PP.get()`，直接調用 Python API 不會自動取得 Shell runner 的 GPU 鎖。

啟動前確認沒有其他 GPU 工作，並在執行環境中採用與 runner 相同的單工作鎖管理。

目前 API 使用內部函式 `_read_window()`、`_PP`，因此程式版本必須固定。

---

### 範本 E：如何整合到目前兩支候選

最佳實作方式是建立新的候選 driver，保留原本的 `media.py`。

```bash
mkdir -p "$QA/driver"

cp -p "$D/media.py" "$QA/driver/media_candidate.py"
```

在新 driver 中保留：

```python
livefix.fix(...)
cup.fix(...)
anime(...)
```

以及已有必要的 plates entries。

然後只在指定時段插入新的修復。

整合示意：

```python
def final_transform(t, frame):
    frame = existing_transform(t, frame)

    if t in approved_patches:
        frame = apply_patches(
            frame,
            approved_patches[t],
        )

    return frame
```

最後：

```python
report = render_plan(
    src,
    candidate_output,
    candidate_work_dir,
    final_entries,
    final_transform,
    crf=14,
)
```

#### 重要限制

若新 patch 來源是 V4 母帶，但套用位置已經被其他 `Plates` 或 `transform` 改過，矩形 crop 可能把前面的修補覆蓋。

正確處理應為其中之一：

1. 在一致的處理階段生成 patch。
2. 只套用核准 mask 內的有效像素。
3. 重新安排修復順序。
4. 保護重疊區域。
5. 若有必要，用局部無損中間影格重建該段。

不允許直接把整張 V5 反覆作為下一次有損輸入，形成：

```text
V4 → V5 → V5.1 → V5.2 → V5.3
```

應維持：

```text
V4 母帶
 ├── 候選 A
 ├── 候選 B
 └── 最終核准版
```

---

### 範本 F：一般 JSON 計畫執行

只適用於純 `Plates` 計畫。

```bash
rc=0

bash "$ROOT/scripts/run-vidclean-v5.sh" \
  "$ANIME_SRC" \
  "$QA/18149/plate_candidate.mp4" \
  "$QA/18149/plate_work" \
  --plan "$QA/18149/approved_plan.json" \
  || rc=$?

printf 'shot-plan rc=%s\n' "$rc"

if [ "$rc" -ne 2 ]; then
  printf 'Inspect the report before continuing.\n'
fi
```

這條命令：

- 可以重用相同工作目錄中的 anchor。
- 會輸出完整候選。
- 不會自動載入 `/tmp` 的 `cup.fix()`。
- 不會自動載入 `livefix.fix()`。
- 不會自動套用 `media.py` 後來新增的眼睛切段。
- 預設 CRF 為 15。

因此它不能直接完整重現本次兩支特殊 V5。

---

## 2.13 Step 10：正式發布流程

### 發布前硬門檻

以下任何一項未完成，發布狀態保持 HOLD。

```text
[ ] 最終影片檔名與 SHA 已固定
[ ] 原始來源與輸出版本正確
[ ] 10767 G0 首幀問題已解決
[ ] 18149 色彩 metadata 已有明確處置
[ ] 全片幀數與 PTS 一致
[ ] 音訊逐軌一致
[ ] Fidelity 達標
[ ] G1–G5 已檢查且證據完整
[ ] 缺少的模板與檢查已補足或明確記錄
[ ] 所有格紋候選已裁決
[ ] 所有舊問題已逐項回歸
[ ] 已完整觀看正常速度影片
[ ] 已慢放高風險時段
[ ] 已檢查原尺寸 ROI
[ ] Portal 版本切換、慢放、跳轉、互停、失敗復原通過
[ ] 發布目的地及素材公開範圍已確認
[ ] 正式上傳的檔案與驗收 SHA 相同
```

---

### A. 本機 CineToken commit

先建立明確檔案清單。

```bash
cd "$ROOT"

FILES=(
  scripts/run-vidclean-v4.sh
  scripts/run-vidclean-v5.sh

  tools/vidclean/src/vidclean/cli.py

  tools/vidclean/src/vidclean/v4/artifacts.py
  tools/vidclean/src/vidclean/v4/delivery.py
  tools/vidclean/src/vidclean/v4/plates.py
  tools/vidclean/src/vidclean/v4/repair.py
  tools/vidclean/src/vidclean/v4/fill.py
  tools/vidclean/src/vidclean/v4/gates.py
  tools/vidclean/src/vidclean/v4/io.py
  tools/vidclean/src/vidclean/v4/pill_v4.py
  tools/vidclean/src/vidclean/v4/run.py

  tools/vidclean/tests/test_artifacts.py
  tools/vidclean/tests/test_delivery.py
  tools/vidclean/tests/test_fastfill.py
  tools/vidclean/tests/test_lazy_masks.py
  tools/vidclean/tests/test_repair.py
)

git status --short
git diff --check

for f in "${FILES[@]}"
do
  test -f "$f"
done
```

確認暫存區沒有其他人的修改：

```bash
git diff --cached --name-status
```

若已有本案之外的 staged changes，先停止混合提交，保留他人工作。

確認可提交後：

```bash
git add -- "${FILES[@]}"

git diff --cached --check
git diff --cached --stat
git diff --cached --name-status
```

建議 commit：

```bash
git commit -m \
  "feat(vidclean): add cached shot-local repairs, lazy masks and encoded-video review gates"
```

```bash
git rev-parse HEAD
git status --short
```

若後續新增了正式的使用文件、CLI 功能或測試，必須另外審核後加入清單。

不要把 `/tmp` 特定影片的個案 driver、影片與 donor 一起提交至公開程式 repo。

---

### B. 同步公開版 `altoslab-offical/cinetoken`

公開目的地：

[altoslab-offical/cinetoken](https://github.com/altoslab-offical/cinetoken)

注意拼法是：

```text
altoslab-offical
```

不要自行改成 `altoslab-official`，也不要推到其他帳號。

#### 1. 重新確認遠端狀態

```bash
export PUBLIC="$D/public"

git -C "$PUBLIC" status -sb
git -C "$PUBLIC" remote -v
git -C "$PUBLIC" branch -vv

gh repo view altoslab-offical/cinetoken \
  --json nameWithOwner,isPrivate,defaultBranchRef,url
```

若工作副本乾淨，且遠端正確：

```bash
git -C "$PUBLIC" fetch origin

git -C "$PUBLIC" merge --ff-only origin/main
```

若存在未預期的 diverged history，停止並檢查，不使用 force push。

#### 2. 保留公開 `HANDOFF.md`

```bash
export PUBLIC_HANDOFF_SHA="$(
  shasum -a 256 "$PUBLIC/HANDOFF.md" | awk '{print $1}'
)"

printf '%s\n' "$PUBLIC_HANDOFF_SHA"
```

禁止：

```text
整個本機 repo rsync 覆蓋 public/
本機 .git 歷史覆蓋 public/.git
本機 HANDOFF.md 覆蓋公開 HANDOFF.md
本機 HANDOFF_V36.md 直接發布
```

#### 3. 指定檔案同步

```bash
cd "$ROOT"

for f in "${FILES[@]}"
do
  mkdir -p "$PUBLIC/$(dirname "$f")"
  cp -p "$ROOT/$f" "$PUBLIC/$f"
done
```

確認：

```bash
test "$PUBLIC_HANDOFF_SHA" = "$(
  shasum -a 256 "$PUBLIC/HANDOFF.md" | awk '{print $1}'
)"
```

#### 4. 清洗項目

至少審查：

```text
<HOME>/
私人絕對路徑
/tmp 與個案名稱
使用者識別資訊
API key
GitHub token
Cookie
Session ID
私人影片來源
本機下載網址
登入資訊
影片、音訊、截圖
模型權重
快取、venv
內部 session 或子代理紀錄
```

現行 runner 包含：

```bash
$HOME/.gemini/antigravity/scratch/vidclean/.venv/bin/python
```

這不是硬編碼 Tommy 的私人絕對路徑，但屬於特定工作環境 fallback。

公開版應決定是否保留這個 fallback，或只使用通用的：

```text
CINETOKEN_VIDCLEAN_PYTHON
tools/vidclean/.venv/bin/python
```

若有公開版專屬調整，需在公開副本重新測試。

#### 5. `ZERO_HITS`

```bash
cd "$PUBLIC"

git add -- "${FILES[@]}"

git diff --cached --check
git diff --cached --name-status

PATTERN='(/Users/[^/]+/|/private/tmp/vidclean5|/tmp/vidclean5|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,}|BEGIN (RSA |OPENSSH |EC )?PRIVATE KEY|Bearer [A-Za-z0-9._-]{20,})'

rc=0

git grep --cached -IlE "$PATTERN" \
  -- "${FILES[@]}" \
  > "$QA/public-sensitive-hits.txt" \
  || rc=$?

case "$rc" in
  0)
    printf 'BLOCK: sensitive patterns detected\n'
    cat "$QA/public-sensitive-hits.txt"
    exit 1
    ;;
  1)
    printf 'ZERO_HITS for the reviewed pattern set\n'
    ;;
  *)
    printf 'BLOCK: secret scan failed\n'
    exit "$rc"
    ;;
esac
```

另檢查變更內容：

```bash
git diff --cached --name-only | grep -Ei \
  '(\.env|\.mp4|\.mov|\.wav|\.npz|\.npy|\.pt|\.pth|\.ckpt|\.pem|\.key|\.jsonl|__pycache__|\.venv)' \
  && {
    printf 'BLOCK: unexpected private or binary files\n'
    exit 1
  } || true
```

最後仍要由人閱讀：

```bash
git diff --cached
```

`ZERO_HITS` 只能代表指定掃描規則沒有命中，不能被描述為完整資安認證。

#### 6. 在公開副本重跑測試

```bash
cd "$PUBLIC"

PYTHONPATH="$PUBLIC/tools/vidclean/src" \
  "$PY" -m unittest discover \
  -s "$PUBLIC/tools/vidclean/tests" \
  -v \
  > "$QA/public-tests.log" 2>&1

tail -15 "$QA/public-tests.log"
```

#### 7. Commit 與 push

在發布授權確定、所有檢查完成後：

```bash
git -C "$PUBLIC" \
  -c user.name=altoslab-offical \
  -c user.email=267993232+altoslab-offical@users.noreply.github.com \
  commit \
  -m "feat(vidclean): add incremental repairs and verified output review"

git -C "$PUBLIC" push origin main
```

#### 8. 遠端回讀

```bash
LOCAL_PUBLIC_SHA="$(git -C "$PUBLIC" rev-parse HEAD)"

REMOTE_PUBLIC_SHA="$(
  gh api repos/altoslab-offical/cinetoken/commits/main \
    --jq '.sha'
)"

printf 'local=%s\nremote=%s\n' \
  "$LOCAL_PUBLIC_SHA" "$REMOTE_PUBLIC_SHA"

test "$LOCAL_PUBLIC_SHA" = "$REMOTE_PUBLIC_SHA"
```

還要確認遠端檔案不是舊版，以及公開 `HANDOFF.md` 未被私人版本覆蓋。

---

### C. 更新 `altoslab-offical/vidclean-transfers`

目的地：

[vidclean-transfers](https://github.com/altoslab-offical/vidclean-transfers)

歷史 Pages 地址：

[https://altoslab-offical.github.io/vidclean-transfers/](https://altoslab-offical.github.io/vidclean-transfers/)

歷史 Release：

[旧版 v20261221-dual-v35](https://github.com/altoslab-offical/vidclean-transfers/releases/tag/v20261221-dual-v35)

上述是既有交接資料中的地址，**本次未連線確認其目前線上內容與可見性**。

#### 1. 先確認內容公開授權與目的地

```bash
export TRANSFER_REPO="altoslab-offical/vidclean-transfers"

gh repo view "$TRANSFER_REPO" \
  --json nameWithOwner,isPrivate,defaultBranchRef,url

gh release list \
  --repo "$TRANSFER_REPO" \
  --limit 20

gh api "repos/$TRANSFER_REPO/pages" \
  --jq '{url:.html_url,status:.status,source:.source}'
```

`portal/README.md` 有歷史私人傳檔描述。

因此不可單靠目錄名稱或舊 README 推斷實際對外可見性。確認現行 Pages 與 Release 的公開範圍符合 Tommy 授權後再發布。

#### 2. 避免現有 `.git/index.lock` 與舊 staged MP4

目前暫存區的 18149 SHA：

```text
f2491a6d1ee0e75249e6e1ce2b96045ca8e126572bd8e4a1e06ecbfc2550deb2
```

與工作樹最新版的：

```text
e096406f15528a41ba4808e56d0c7e78a93ea0314281bbf14cefbd438afe5e8a
```

不一致。

建議保留原工作副本，重新取得乾淨 checkout：

```bash
export RELEASE_PORTAL="$QA/release/vidclean-transfers"

gh repo clone \
  "$TRANSFER_REPO" \
  "$RELEASE_PORTAL" \
  -- --branch main

git -C "$RELEASE_PORTAL" status -sb
git -C "$RELEASE_PORTAL" log -3 --oneline
```

不要未確認使用中程序就直接刪除原 `index.lock`。

#### 3. 複製最終核准檔案

此處的 `LIVE_V5`、`ANIME_V5` 必須已更新為最終驗收通過的候選。

```bash
cp -p \
  "$D/portal/index.html" \
  "$D/portal/18149.html" \
  "$RELEASE_PORTAL/"

cp -p \
  "$LIVE_V5" \
  "$RELEASE_PORTAL/10767_v5.mp4"

cp -p \
  "$ANIME_V5" \
  "$RELEASE_PORTAL/18149_v5.mp4"
```

確認：

```bash
cmp "$LIVE_V5" \
  "$RELEASE_PORTAL/10767_v5.mp4"

cmp "$ANIME_V5" \
  "$RELEASE_PORTAL/18149_v5.mp4"
```

確認舊版對照影片仍在：

```bash
test -f "$RELEASE_PORTAL/10767_mobile_v4.mp4"
test -f "$RELEASE_PORTAL/18149_mobile_v4.mp4"
```

#### 4. 正式發布前更新頁面說明

目前頁面標示：

```text
V5 預覽版 · 待驗收
```

只有在完成最終驗收後，才改成：

```text
V5 修復版 · 已完成本次驗收
```

仍保留：

```text
影片以 V4 母帶為底進行局部修復。
V4 對照為手機預覽版，壓縮程度不同。
原本完全被遮住的背景，部分為推估重建。
```

#### 5. 只提交授權的四個檔案

```bash
cd "$RELEASE_PORTAL"

git add -- \
  index.html \
  18149.html \
  10767_v5.mp4 \
  18149_v5.mp4

git diff --cached --check
git diff --cached --stat
git diff --cached --name-status
```

用 staged 內容重新計算雜湊：

```bash
git show :10767_v5.mp4 | shasum -a 256
git show :18149_v5.mp4 | shasum -a 256
```

逐一與驗收 SHA 一致才繼續。

#### 6. Commit 與 push

```bash
git \
  -c user.name=altoslab-offical \
  -c user.email=267993232+altoslab-offical@users.noreply.github.com \
  commit \
  -m "Publish reviewed V5 repairs with synchronized V4 comparison"

git push origin main
```

#### 7. 建立獨立 V5 Release

新版本使用新的 tag，保留 V4 回退能力。

建議：

```bash
export TAG="v$(date +%Y%m%d)-dual-v5"
```

先檢查是否已存在：

```bash
gh release list \
  --repo "$TRANSFER_REPO" \
  --limit 30
```

若 tag 已被使用，不覆寫既有成果，改用新的修訂號。

建立 checksum：

```bash
cd "$RELEASE_PORTAL"

shasum -a 256 \
  10767_v5.mp4 \
  18149_v5.mp4 \
  > SHA256SUMS.txt
```

建立草稿：

```bash
gh release create "$TAG" \
  10767_v5.mp4 \
  18149_v5.mp4 \
  SHA256SUMS.txt \
  --repo "$TRANSFER_REPO" \
  --target "$(git rev-parse HEAD)" \
  --title "VidClean V5 — 10767 / 18149" \
  --notes "兩支影片以 V4 母帶為基礎進行局部修復。保留來源解析度、幀率與音訊。完整檔案校驗值請見 SHA256SUMS.txt。" \
  --draft
```

核對：

```bash
gh release view "$TAG" \
  --repo "$TRANSFER_REPO" \
  --json tagName,isDraft,url,assets
```

從草稿下載回驗：

```bash
mkdir -p "$QA/release/readback"

gh release download "$TAG" \
  --repo "$TRANSFER_REPO" \
  --dir "$QA/release/readback"

cd "$QA/release/readback"

shasum -a 256 -c SHA256SUMS.txt
```

確認無誤才能正式發布：

```bash
gh release edit "$TAG" \
  --repo "$TRANSFER_REPO" \
  --draft=false
```

#### 8. Pages 與 Release 遠端驗收

需要實際確認：

```text
[ ] main 遠端 commit SHA 一致
[ ] Pages 部署完成
[ ] 手機首頁載入成功
[ ] 兩片都能播放
[ ] 31.5 秒切換沒有回零
[ ] 91.25 秒章節存在
[ ] 0.5× 運作
[ ] 互停運作
[ ] V5 下載檔雜湊正確
[ ] Release 完整下載 SHA 正確
[ ] 舊版本仍可回退
```

`git push` 成功只代表原始資料已推到 GitHub。

Pages 成功部署、播放器可用、Release 可下載，是三個另外需要驗證的結果。

---

# 第三章｜未來任何新影片的萬用決策樹與執行合約

## 3.1 先定義萬用流程的能力邊界

Tommy 要求未來各種影片都能套用這套方法。

這個需求應落實為：

**任何影片都能進入相同的探測、分類、選擇引擎、局部驗證、修復、交貨流程。**

對於技術上不支援或缺乏可靠重建依據的影片，系統必須能誠實地停止或選擇其他合適的路徑。

目前 V5 不能保證單一命令對所有：

- HDR。
- VFR。
- 10-bit。
- 4K。
- 直式手機影片。
- 多音軌。
- 動態鏡頭。
- 被不透明遮罩完全覆蓋的複雜人臉。

都能自動達到完美品質。

這些限制不應隱藏。

---

## 3.2 萬用流程總覽

```mermaid
flowchart TD
    A[取得有權處理的原始影片] --> B[來源探測與雜湊]
    B --> C{來源格式可安全處理}
    C -- 否 --> D[保留原始格式並建立專用流程]
    C -- 是 --> E[切鏡與浮水印分類]
    E --> F[建立逐鏡頭計畫與保護區]
    F --> G{曾出現真實乾淨背景}
    G -- 是 --> H[同鏡頭 donor 或對齊背景]
    G -- 否 --> I{背景與遮罩固定}
    I -- 是 --> J[Plates 或 static reuse]
    I -- 否 --> K[時序 ProPainter 或物件追蹤修復]
    H --> L[局部 A/B]
    J --> L
    K --> L
    L --> M{原尺寸與動態驗收}
    M -- 不通過 --> N[只修失敗區域]
    N --> L
    M -- 通過 --> O[一次最終編碼與來源音訊保留]
    O --> P[結構 保真 OCR 格紋 閃爍 字幕全檢]
    P --> Q{完整成品可交貨}
    Q -- 否 --> N
    Q -- 是 --> R[凍結 SHA 與交付證據]
    R --> S[依授權發布]
```

---

## 3.3 Phase 0：來源探測

```bash
export SRC="/absolute/path/to/input.mp4"
export JOB="$(mktemp -d /tmp/vidclean-job.XXXXXX)"

mkdir -p \
  "$JOB/source" \
  "$JOB/analysis" \
  "$JOB/plans" \
  "$JOB/cache" \
  "$JOB/patches" \
  "$JOB/qa" \
  "$JOB/output"

shasum -a 256 "$SRC" > "$JOB/source/source.sha256"

ffprobe \
  -v error \
  -show_format \
  -show_streams \
  -of json \
  "$SRC" \
  > "$JOB/source/ffprobe.json"
```

### 必查資訊

| 類別 | 欄位 |
|---|---|
| 尺寸 | width、height、SAR、DAR |
| 方向 | rotation、display matrix |
| 影格率 | r_frame_rate、avg_frame_rate |
| 時間 | duration、start_time、time_base、PTS |
| 編碼 | codec、profile、pix_fmt、bit depth |
| 色彩 | matrix、primaries、transfer、range |
| 音訊 | codec、sample rate、channels、stream count |
| 字幕 | embedded streams、burned-in subtitles |
| 原始資料 | SHA-256、檔案大小、來源版本 |

### 額外 CFR 量測

現行 `_probe_cfr()` 只針對起始部分的 48 個封包做保守檢查。

對長影片、手機錄影及螢幕錄影，應另外檢查完整 PTS。

```bash
"$PY" - <<'PY'
import os
import json
import subprocess
from collections import Counter
from fractions import Fraction

src = os.environ["SRC"]

d = json.loads(subprocess.check_output([
    "ffprobe", "-v", "error",
    "-select_streams", "v:0",
    "-show_packets",
    "-show_entries", "packet=pts,duration",
    "-of", "json",
    src,
]))

packets = d.get("packets", [])

pts = sorted(
    int(p["pts"])
    for p in packets
    if "pts" in p
)

delta = Counter(
    b-a for a,b in zip(pts,pts[1:])
)

durations = Counter(
    p.get("duration", "unknown") for p in packets
)

print("video packets", len(packets))
print("PTS count", len(pts))
print("PTS delta", delta.most_common(12))
print("packet duration", durations.most_common(12))
print("duplicate PTS", len(pts)-len(set(pts)))
PY
```

不同 time base 下，正常的 fractional FPS 可能存在交替時間刻度。

不可只因發現兩種 delta 就自動判定 VFR，需依原始 FPS 與時間基準驗證。

---

## 3.4 Phase 1：依不同影片型態選擇路徑

### A. 真人 / 動漫

| 類型 | 主要風險 | 優先選擇 |
|---|---|---|
| 真人對話 | 眼睛、牙齒、臉部紋理 | 真實 donor、thin-stroke、時序修補 |
| 真人快速運動 | 運動模糊、物體遮擋 | 追蹤與 ProPainter |
| 動漫平塗背景 | 格紋、色帶、漸層 | 同色材質、Plates、保守 donor |
| 動漫人物 | 線稿、髮絲、眼皮 | 幾何保護、逐幀追蹤 |
| 手機 UI | 小字、圖示、細直線 | 精準 ROI、真實 UI 對照 |
| 固定簡報或螢幕 | 靜態背景、細字 | static donor、固定 plate |
| 遊戲畫面 | HUD、血條、移動文字 | 分離 UI 與動態背景 |
| 實景物件文字 | 透視、手指、材質 | 物件追蹤、局部材質修補 |

---

### B. 直式 / 橫式

所有修補座標均以實際解碼後的影像方向為準。

建議在分析階段使用正規化座標：

```python
def normalized_box_to_pixels(box, width, height):
    x1, y1, x2, y2 = box

    coords = [
        round(x1 * width),
        round(y1 * height),
        round(x2 * width),
        round(y2 * height),
    ]

    a,b,c,d = coords

    if not (
        0 <= a < c <= width
        and 0 <= b < d <= height
    ):
        raise ValueError(coords)

    return coords
```

禁止直接將：

```text
[892,0,1280,118]
```

複製到所有影片。

直式影片要另外查看：

- 靠近臉部的上方品牌字樣。
- 中央浮動文字。
- 右側社群操作區。
- 底部字幕。
- 直向重新縮放造成的文字失真。

目前 `scan-leaks` 內有固定 `320×180` 分析路徑。

用於 9:16 影片時可能改變形狀比例，必須以原比例 ROI 補驗。

---

### C. 有沒有插播、飛球

如果存在：

```text
圓形黃橘球
綠葉圖案
動畫飛入
中央插播
退場旋轉
半透明尾跡
```

優先：

```text
detect_center_bumpers
detect_orb_tracks
track_masks
stage_bumper
gate_orb_bumper
scan-leaks
```

檢查範圍必須超過視覺上最明顯的中央插播部分。

至少涵蓋：

- 第一顆飛球出現前。
- 所有快速進場幀。
- 插播主體。
- 退場最後一幀。
- 退場後的短時間殘影。

使用來源幀率逐幀檢查。

尤其某些飛球只會出現一幀，step=3 會漏。

---

### D. 有沒有玻璃膠囊

若出現：

- 半透明黑色長條。
- 圓角 pill。
- 霧面玻璃底。
- 左右方向切換的浮動文字。

優先檢查：

```python
_has_pill_watermark()
pill_and_banner_masks()
fill_pill_stage()
restore_subtitles()
```

分開處理三個部分：

1. 膠囊底色與透明背景。
2. 品牌文字與圖示。
3. 文字下方原始人物、髮絲及字幕。

不能把整個膠囊 bounding box 當成完全不透明物體。

---

### E. 有沒有第三方燒死文字

必須檢查：

```text
左上角
右上角
鏡像網址
中間浮動文字
片名文字
衣服或物件字樣
杯身、門、牆面、胸前徽章
```

啟用：

```python
stage_third_party()
_discover_and_lock()
SpriteMasks
SpriteProbe
gate_ocr()
```

辨識清楚需要移除的品牌與應該保留的內容。

不能將所有可辨識文字都當作浮水印。

應保留：

- 劇情需要的文件。
- 角色手機內容。
- 原始字幕。
- 場景原有招牌，除非已明確指定處理。
- 劇情重要的 UI 和文字。

---

### F. 有沒有字幕重疊

字幕永遠是獨立的保護圖層。

檢查：

```text
白色字芯
黑色描邊
陰影
抗鋸齒邊緣
半透明字幕底
彩色字
雙語字幕
字幕淡入淡出
```

若字幕完全被不透明標誌遮住，需尋找：

- 同一句字幕出現的前後乾淨影格。
- 可用字幕流。
- 已知且可信的字幕來源。
- 原始無標影片。

不得自行捏造被遮住的字詞並聲稱已還原。

---

## 3.5 Phase 2：建立鏡頭計畫

### 先執行來源定位

```bash
"$PY" -m vidclean.cli localize \
  "$SRC" \
  --out-dir "$JOB/analysis/localize" \
  --json \
  > "$JOB/analysis/localize_summary.json"
```

若有已確認的模板：

```bash
"$PY" -m vidclean.cli localize \
  "$SRC" \
  --template "$JOB/analysis/verified_template.png" \
  --out-dir "$JOB/analysis/localize" \
  --json \
  > "$JOB/analysis/localize_summary.json"
```

### 建立鏡頭切點

```bash
"$PY" - <<'PY'
import os
import json
from pathlib import Path

from vidclean.probe import probe_video
from vidclean.v4.run import _shot_map

src = Path(os.environ["SRC"])
job = Path(os.environ["JOB"])

info = probe_video(src)

cuts, shot_of = _shot_map(src, info)

boundaries = [0, *sorted(cuts), len(shot_of)]

shots = []

for i, (a,b) in enumerate(
    zip(boundaries, boundaries[1:])
):
    shots.append({
        "shot_id": i,
        "start": a,
        "end": b-1,
        "duration_frames": b-a,
        "decision": "PENDING",
    })

(job / "analysis" / "shots.json").write_text(
    json.dumps(shots, indent=2)
)

print("cuts", len(cuts))
print("shots", len(shots))
PY
```

`_shot_map()` 目前使用縮到 `64×36` 的灰階平均差異，門檻為 28。

它可能：

- 漏掉淡入淡出。
- 將快速運動誤認成 cut。
- 漏掉相似構圖的場景切換。
- 將閃白切成多個短鏡頭。

所以切點是需要確認的候選，不能直接當作任何影片都正確的分鏡真值。

---

## 3.6 Phase 3：可使用的 shot_plan JSON

### A. 現行 CLI 真正接受的 JSON

```json
[
  {
    "start": 0,
    "end": 119,
    "box": [0, 0, 360, 110],
    "stride": 12,
    "feather": 15
  },
  {
    "start": 120,
    "end": 179,
    "box": [920, 0, 1280, 120],
    "donor": 185,
    "feather": 12
  },
  {
    "start": 240,
    "end": 289,
    "box": [900, 0, 1280, 125],
    "stride": 6,
    "feather": 24,
    "protect": [
      [900, 0],
      [1000, 0],
      [1060, 75],
      [1040, 120],
      [900, 120]
    ]
  }
]
```

**這是結構範例，座標與 donor 未經新影片驗證。**

第二筆的 donor f185 必須確認與目標同鏡頭，且該位置實際乾淨。

新影片使用前一律重新定位。

執行：

```bash
rc=0

bash "$ROOT/scripts/run-vidclean-v5.sh" \
  "$SRC" \
  "$JOB/output/candidate.mp4" \
  "$JOB/cache/shot_plan" \
  --plan "$JOB/plans/shot_plan.json" \
  || rc=$?

printf 'shot-plan exit=%s\n' "$rc"
```

---

### B. 建議的完整人工規劃格式

未來需要更完整的引擎選擇、狀態追蹤與品質記錄時，可以在工作目錄使用以下規劃檔。

**這份擴充格式不是現行 `shot-plan` CLI 可直接讀取的 schema。**

```json
{
  "schema": "vidclean-review-plan/1",
  "source_sha256": "REPLACE_WITH_SOURCE_SHA256",
  "width": 1280,
  "height": 720,
  "fps": "24/1",
  "frame_semantics": "zero_based_inclusive",
  "box_semantics": "xyxy_exclusive",
  "shots": [
    {
      "id": "S001",
      "start": 0,
      "end": 119,
      "content": "anime",
      "camera": "static",
      "overlay": "fixed_corner_banner",
      "engine": "plates",
      "box": [0, 0, 360, 110],
      "stride": 12,
      "feather": 15,
      "risk": [
        "hair",
        "gradient",
        "grid"
      ],
      "review_frames": [
        0,
        1,
        30,
        60,
        90,
        118,
        119
      ],
      "acceptance": {
        "logo": "PENDING",
        "grid": "PENDING",
        "temporal": "PENDING",
        "detail": "PENDING"
      }
    },
    {
      "id": "S002",
      "start": 120,
      "end": 239,
      "content": "live_action",
      "camera": "moving",
      "overlay": "floating_text",
      "engine": "propainter",
      "protect": [
        "eyes",
        "mouth",
        "subtitle"
      ],
      "mask_source": "reviewed_tracking",
      "review_frames": [
        120,
        145,
        170,
        200,
        239
      ],
      "status": "PENDING"
    }
  ]
}
```

用途：

- 保存真正的決策理由。
- 記錄每個鏡頭使用的技術。
- 限制跨鏡頭 donor。
- 追蹤待驗證位置。
- 保存未通過項目。

### C. 將擴充計畫轉成現行 Plates JSON

```python
import json
from pathlib import Path

review = json.loads(
    Path("review_plan.json").read_text()
)

entries = []

for shot in review["shots"]:
    if shot["engine"] != "plates":
        continue

    item = {
        "start": shot["start"],
        "end": shot["end"],
        "box": shot["box"],
        "stride": shot.get("stride", 12),
        "feather": shot.get("feather", 12),
    }

    if "donor" in shot:
        item["donor"] = shot["donor"]

    if "protect_polygon" in shot:
        item["protect"] = shot["protect_polygon"]

    entries.append(item)

if not entries:
    raise ValueError("No reviewed plate entries")

Path("shot_plan.json").write_text(
    json.dumps(entries, indent=2)
)
```

其他引擎的項目必須各自編排執行，不能因轉換時跳過就被當成已完成。

---

## 3.7 Phase 4：引擎選擇決策表

| 情況 | 第一選擇 | 第二選擇 | 禁忌 |
|---|---|---|---|
| 同鏡頭可看到乾淨背景 | 真實 donor | 對齊 donor | 不必要的 AI 重畫 |
| 固定鏡頭、浮水印會移動 | `static_donor` | ProPainter | 靜態貼上一整塊不同曝光影格 |
| 固定鏡頭、角標一直遮住 | `static_reuse` / Plates | 局部 LaMa | 每幀獨立生成不同背景 |
| 動漫平塗角落 | Plates | 材質推估 | 任意抹平角色線條 |
| 真人臉上細字 | 細筆畫遮罩＋時序修復 | 對齊臉部 donor | 整塊矩形填滿 |
| 中央飛球 | 時序 ProPainter | 同鏡頭背景 donor | 單幀 LaMa 連續重畫 |
| 半透明膠囊 | `pill_v4` | 局部時序修補 | 遮罩整塊蓋過字幕 |
| 移動物件字樣 | 追蹤＋材質修補 | 對齊 donor | 跨物件或跨鏡頭取樣 |
| 字幕重疊 | 字芯外框保護 | 同字幕 donor | 先抹字幕再猜文字 |
| 髮絲/手指跨過 | 動態保護遮罩 | 分段 plates | 全時段固定多邊形 |
| 長影片記憶體壓力 | LazyFrameMasks | 分段、快取 | 全片完整 NumPy 影格 |

---

## 3.8 Phase 5：通用 tracked pipeline 執行

適合確定有黃果相關浮水印、角標、膠囊等，且目前引擎支援的來源。

```bash
rc=0

bash "$ROOT/scripts/run-vidclean-v5.sh" \
  "$SRC" \
  "$JOB/output/candidate.mp4" \
  "$JOB/work" \
  --keep-intermediates \
  --max-heal 1 \
  --ocr-step 3 \
  > "$JOB/work.log" 2>&1 \
  || rc=$?

printf 'Return code=%s\n' "$rc"

tail -30 "$JOB/work.log"
```

判定：

```bash
case "$rc" in
  0)
    printf 'Automated gates passed. Continue manual review.\n'
    ;;
  2)
    printf 'REVIEW required. Inspect the report.\n'
    ;;
  *)
    printf 'FAIL. Preserve intermediates and diagnose.\n'
    ;;
esac
```

檢查：

```text
$JOB/work/v4_report.json
```

正式交付前若需要對最終候選執行完整 OCR，優先以獨立 `gate_ocr(step=1)` 即可，避免只為提高 OCR 頻率就重新處理整片。

---

## 3.9 Phase 6：局部驗收與最終封裝

### 修補優先順序

```text
1. 人物或原始內容被破壞
2. 仍存在浮水印、網址、品牌
3. 飛球或插播殘影
4. 字幕缺損
5. 格紋或接縫
6. 時序閃爍
7. 局部過度柔化與材質問題
8. 其他細節
```

任何等級都需處理。排列只決定先看哪個問題。

### 最終封裝契約

- 使用原始來源音軌。
- 保持來源原始 FPS。
- 不新增幀。
- 不刪幀。
- 不重新產生聲音。
- 不任意更改矩陣或範圍。
- 中繼優先無損。
- 最後一次有損編碼完成後，再對最終檔驗證。
- 驗收後不得再進行未驗證的轉檔。

---

## 3.10 效率優化策略與建議順序

### 原則

提升效率應優先消除重複運算、無意義的 I/O 與錯誤返工。

### P0｜立即可用

| 優化 | 預期效益 | 品質保護 |
|---|---|---|
| 同鏡頭真實 donor | 跳過大量 AI 推論 | 加入曝光與動態檢查 |
| `LazyFrameMasks` | 降低常駐 RAM | 邊界、dilation 對照 |
| `repair_windows` | 小問題只計算小窗口 | 幀索引、cut、外部像素檢查 |
| Anchor PNG cache | 重試不重算相同區域 | SHA 與模型版本綁定 |
| 單次 final encode | 減少重複有損壓縮 | 最終影片重新 QA |
| 保留有效中繼 | 中斷後續跑 | 中繼 fingerprint |
| 一次只跑一個 MPS 工作 | 降低 swap 與 OOM | 監控記憶體壓力 |

---

### P1｜後續最值得開發

#### 1. 將多個 QA 合併為共用解碼串流

目前：

```text
G0 解碼
Grid 再解碼
OCR 再解碼
G4/G5 再解碼
scan-leaks 再解碼
proof 再解碼
```

建議未來發展為：

```text
一次讀取原片與成品
        ↓
共同影格分配
        ├── G0
        ├── Grid
        ├── OCR
        ├── G4/G5
        ├── Leak scan
        └── Proof sampling
```

這項優化可以減少重複 CPU 解碼與 I/O。

限制：

- 不能為了共用串流變成無上限 queue。
- OCR 必須有最大待處理數量。
- G0、G5 必須保持正確時間軸。
- 所有分析輔助縮圖不得取代原尺寸修復。

#### 2. 將完整計畫與證據納入 manifest

建議保存：

```json
{
  "input_sha256": "...",
  "output_sha256": "...",
  "engine_commit": "...",
  "plan_sha256": "...",
  "model_version": "...",
  "cache_version": "...",
  "parameters": {},
  "review_status": "...",
  "evidence_files": []
}
```

本次 18149 報告失配正是需要改善的案例。

#### 3. 將暫存 transform 正式模組化

目前：

```text
live/livefix.py
cup/cup.py
cup/finish.py
media.py
```

依賴特定影片。

未來可拆出通用能力：

- 多影格 median donor。
- 預先驗證的單幀 donor。
- 物件追蹤後的局部材質修補。
- 動態多邊形保護。
- 字幕字芯、外框保護。
- 分段 `transform` 編排。

個案座標與人物內容留在私人專案計畫中。

#### 4. 明確記錄被拒絕的自訂補片

目前 `livefix` 和 `cup.fix()` 有部分直接回傳原幀的安全行為。

未來應紀錄：

```text
requested_frames
applied_frames
anchor_missing
donor_mismatch
subtitle_protected
skipped_reason
```

讓 Helium 不會把「沒有套用」誤認為「成功修復」。

---

### P2｜經 A/B 驗證後再做

| 優化 | 必須先證明 |
|---|---|
| 自適應 anchor stride | 不增加鬼影與閃爍 |
| 光流對齊 donor | 不讓人物錯位 |
| 依內容調整 ProPainter 上下文 | 不造成細節破壞 |
| CPU 多程序 OCR | RAM、swap 仍穩定 |
| 分段可續跑輸出 | 幀數、音軌、色彩、接縫完全一致 |
| 更快速編碼設定 | 同等視覺品質與相同驗收門檻 |
| 局部 GPU batching | 不提升 OOM、swap 與 temporal error |

---

### 不允許的假加速

```text
降低最終解析度
24fps 轉 12fps 再補幀
降低原始幀率
跳過單幀掃描
全片使用低解析度補畫
使用更大的模糊遮罩掩蓋問題
缺模板仍宣稱品牌檢測通過
將 REVIEW 顯示成 PASS
直接調高格紋門檻
刪除前後失敗紀錄
用手機縮圖取代原尺寸檢查
```

---

### 正確的效率量測

每片至少記錄：

```text
影片長度
總幀數
總耗時
各 stage 耗時
AI 實際修補幀數
static_donor_chunks
static_reuse_chunks
propainter_chunks
anchor 建立數
anchor 命中數
repair cache 命中率
峰值記憶體
swap 增量
完整重新編碼次數
人工發現問題數
返工次數
```

例如：

```text
歷史 18149
render_s=34.05
elapsed_s=78.08
cache_hits=395
```

只能證明該次具有大量既有快取的 V4 修復候選執行成本。

不能拿來宣稱「任何 3 分鐘原片只要 78 秒即可完全去除所有浮水印」。

---

# 第四章｜Helium 防踩坑鐵律（IF / THEN / VERIFY）

以下規則必須視為交貨前的實際操作限制。

## 4.1 影片來源與版本

| IF | THEN | VERIFY |
|---|---|---|
| 找不到未處理原片 | 明確標記為既有母帶修復 | 提供來源檔名、SHA |
| 找到多份同名影片 | 逐份核對 SHA、幀數、尺寸 | 不使用未確認的 `glob()[0]` |
| JSON 的 output SHA 與 MP4 不同 | 將報告標成過期 | 對目前 MP4 重建 QA |
| 同一工作目錄處理多片 | 分開報告及快取目錄 | 每片報告指向正確來源 |
| 已修復影片又需要微調 | 回到原始來源或無損中繼 | 不形成多代有損重編碼 |
| 僅有手機預覽 | 限制其用途為觀看 | 不作最高畫質母帶 |

---

## 4.2 字幕字芯與外框

### 坑 01｜白色字仍在，但黑邊消失

**IF**

遮罩與字幕交疊，肉眼看到白字還在，但黑色描邊、陰影消失。

**THEN**

不能只用 `gray > 220` 作保護。

需確認：

```text
亮度
飽和度
描邊
字形連通性
字幕陰影
抗鋸齒
```

使用適當 dilation，並在最後 composite 階段再次將保護區 alpha 清零。

**VERIFY**

- f756、765、810 等字幕重疊位置。
- 100% 原尺寸。
- 中英雙語逐字比對。
- 字芯與描邊均完整。
- 字幕淡入淡出沒有額外閃動。

---

### 坑 02｜保護字幕同時把品牌白字保留

**IF**

浮水印與字幕都是白字。

**THEN**

不可直接將整片所有亮色像素都保護。

分開：

- 字幕位置。
- 字幕時間範圍。
- 文字形態。
- 品牌模板。
- 物件軌跡。

**VERIFY**

字幕保留的同時，品牌殘字也必須消失。

---

## 4.3 眼睛、臉部與頭髮

### 坑 03｜固定保護區在人移開後留下三角形

**IF**

眼睛已移出原保護區。

**THEN**

結束保護區、拆分 shot entry，或改為動態追蹤。

目前案例：

```text
f2172–2327 保護
f2328–2615 解除固定保護
```

**VERIFY**

逐幀檢查：

```text
f2316–2340
```

再看人物重新進入：

```text
f2430–2615
```

---

### 坑 04｜臉部整塊被抹平

**IF**

浮水印只是細筆畫，遮罩卻使用：

```text
convexHull
FILLED contour
大面積 closing
完整 bounding box
```

**THEN**

優先改用細筆畫遮罩。

歷史有效基準：

```text
alpha > 0.035
dilate 7×7
ProPainter 512×256
scale 0.85
```

上述數值是已知案例基準，需依新片實際像素比例驗證。

**VERIFY**

- 眼睛是否維持張開。
- 嘴唇是否自然。
- 牙齒是否連續。
- 每條未被遮住的真實臉部細節是否保留。

---

### 坑 05｜格紋消失但髮頂削平

**IF**

右上或左上角標清除後，人物頭頂出現不自然的水平切線。

**THEN**

停止擴大矩形補畫。

改用：

- 頭部保護輪廓。
- 同鏡頭 donor。
- 時間分段。
- 追蹤式遮罩。
- 保留髮絲的局部修補。

**VERIFY**

頭部移進、移出 ROI 時，頭髮曲率與輪廓必須連續。

---

## 4.4 格紋與紋理

### 坑 06｜320px 縮圖後沿用舊門檻

**IF**

格紋檢測由原解析度改為 320px 分析。

**THEN**

使用目前校準後的候選門檻 `0.22`，保存雙軸週期與能量條件。

不得再盲目套用歷史：

```text
0.55
0.42
```

**VERIFY**

使用 known-positive：

```text
18149 V4
f723–770
右上角
```

確認偵測器仍有能力找到已知缺陷。

再用平滑漸層、自然窗框與動漫線稿檢查誤報。

---

### 坑 07｜偵測器標了 100 多段就全部重畫

**IF**

`grid_review.passed=False`。

**THEN**

先看 run、ROI、頻率、峰值與原始 V4 對照。

**VERIFY**

只有在自然場景對照與動態觀看證實為真缺陷後才修補。

大 ROI 分數高、精確 defect ROI 已乾淨的案例，不能整個畫面重畫。

---

### 坑 08｜高頻數值降低就判定成功

**IF**

局部高頻殘差從 4.5 降到 0.8。

**THEN**

另檢查是否：

- 把頭髮抹平。
- 擦掉背景應有細節。
- 產生模糊雲。
- 形成一塊固定純色。

**VERIFY**

局部補畫區和周圍材質一致，邊界自然，動態時無畫質跳變。

---

## 4.5 Seek、幀數與時間軸

### 坑 09｜所有 codec 都使用同一個快速 seek

**IF**

來源為 FFV1、rawvideo、PNG 等可靠全幀內來源。

**THEN**

可使用輸入前 seek 加速局部讀取。

**VERIFY**

窗口頭尾幀與順序完整解碼相同。

---

### 坑 10｜H.264/HEVC 使用 input seek 後假設幀號一定正確

**IF**

來源為長 GOP、可能存在 B-frame 的影片。

**THEN**

使用可靠解碼與窗口驗證。

目前 `repair.py` 使用輸入後 seek。

**VERIFY**

將窗口首、中、尾至少三個位置與順序解碼逐像素對照。

如果無法證實完全一致，改用可信任的順序解碼或先建立無損可索引的 stage。

---

### 坑 11｜只看 `nb_frames`

**IF**

`nb_frames` 顯示正確。

**THEN**

另驗：

```text
實際逐幀解碼
封包數
PTS
duration
時間軸順序
頭尾幀
```

**VERIFY**

全部相符才稱為無掉幀。

---

### 坑 12｜低動態畫面造成假 lag

**IF**

G0 lag 異常只出現在接近靜止的單一幀。

**THEN**

比對：

- ±1 frame PSNR。
- 相鄰原始幀差。
- PTS。
- 連續位置是否偏移。
- 有運動的後續幀。

**VERIFY**

必須能排除真實錯幀，並建立能抓住真實錯誤的 regression test。

不可直接刪除該檢查。

---

## 4.6 M3 16GB 記憶體與 swap

### 坑 13｜只看 Python RSS 就判定安全

**IF**

單一程序 RSS 不高，但電腦明顯變慢。

**THEN**

檢查整個系統：

```bash
memory_pressure
sysctl vm.swapusage
vm_stat

ps -axo pid,ppid,rss,%cpu,etime,command \
  | grep -E 'python|vidclean|ffmpeg'
```

MPS 使用 unified memory，單一 Python RSS 不一定呈現全部記憶體壓力。

**VERIFY**

要看到 swap 趨勢、memory pressure、實際每秒完成幀數一起穩定。

---

### 坑 14｜同時重跑多個重量模型

**IF**

已有 ProPainter、LaMa、SAM 或其他重型 MPS 任務。

**THEN**

排隊，禁止另外啟動第二個 GPU 工作。

可以同時處理適度 CPU 工作，例如：

- 文字報告。
- JSON 檢查。
- 清單整理。
- 小量既有截圖審查。

但 CPU QA 也不能把 RAM 塞滿。

**VERIFY**

```bash
ls -la /tmp/vidclean_gpu.lock
cat /tmp/vidclean_gpu.lock/pid
```

必要時比對該 PID 的實際程序。

不清楚 lock 來源時，不直接刪除。

---

### 坑 15｜長影片全部放入 RAM

**IF**

程式建立：

```python
all_frames = list(iter_frames(...))
```

或：

```python
masks = {
    t: np.zeros((height,width))
    for t in range(frame_count)
}
```

**THEN**

改為：

```text
LazyFrameMasks
ring buffer
bounded window
逐鏡頭快取
局部 crop
有限 queue
```

**VERIFY**

隨影片長度增加，必要的模型工作記憶體應主要受到 chunk、context、crop 尺寸限制。

---

### 坑 16｜swap 持續上升

建議的保守操作策略，並非現行程式自動硬門檻：

| 現象 | 建議操作 |
|---|---|
| 綠色壓力、swap 穩定 | 正常執行 |
| swap 持續增加 | 停止新工作，降低 batch |
| 壓力變黃且吞吐下降 | 完成目前安全窗口後縮小 chunk |
| 壓力持續偏高或出現 OOM | 保存可用快取，停止重型任務並診斷 |
| 大量 swap 且速度低於預期 | 不再疊加 GPU 工作，檢查影格持有與遮罩物化 |

處理順序：

```text
減少同時存在的工作
→ 減少 batch
→ 減少 chunk
→ 減少持有完整幀
→ 裁切更準確的 ROI
→ 改善 cache
→ 有必要才評估降低模型當次推論尺寸
```

最後一項必須經品質 A/B。

---

## 4.7 杯身、手指與珍珠

### 坑 17｜杯身文字消失，珍珠也一起消失

**IF**

遮罩涵蓋杯身下緣、黑色珍珠或手指。

**THEN**

先建立獨立保護：

```text
手指遮罩
珍珠區域
杯底輪廓
吸管
字幕
```

只處理確認的文字帶。

**VERIFY**

在動態播放中，珍珠數量、大小、位置沒有忽明忽暗。

---

### 坑 18｜杯身顏色看似乾淨，實際有貼紙感

**IF**

使用固定 RGB/BGR 色值覆蓋文字區。

**THEN**

比較周圍：

- 亮度漸層。
- 材質顆粒。
- 陰影。
- 杯面曲率。
- 動作造成的顏色變化。

**VERIFY**

原尺寸觀看時不能辨認出多邊形補片邊界。

---

### 坑 19｜追蹤失敗卻無聲返回原幀

**IF**

```python
_cup_anchor(frame) is None
```

或 donor 品質條件不符。

**THEN**

記錄失敗幀號。

不可單純：

```python
return frame
```

後就視為全片已處理。

**VERIFY**

```text
目標幀數
成功處理幀數
合理跳過幀數
需要人工複驗幀數
```

四者必須能對帳。

---

## 4.8 快取與重算

### 坑 20｜快取命中就代表內容正確

**IF**

來源、模型、mask、演算法、框、切點或鄰近上下文已改變。

**THEN**

檢查 cache key 是否涵蓋該變更。

若沒有，例如目前某些 anchor cache 未完整包含模型權重版本，使用新的版本化工作目錄。

**VERIFY**

第一次重新計算與第二次 cache hit 結果一致。

---

### 坑 21｜不同鏡頭共用背景

**IF**

補片來自不同鏡頭，即使物件看起來相似。

**THEN**

拒絕直接使用。

**VERIFY**

相機位置、透視、照明、背景物件與人物遮擋都吻合。

---

### 坑 22｜把所有問題都接回整片 runner

**IF**

已確認僅 f1226、f2328 等局部位置需要返工。

**THEN**

先用 `repair_windows()` 或 `Plates.apply()`。

**VERIFY**

只新增必要的 patch/anchor，未變更區域保持快取命中。

---

## 4.9 交付與發布

### 坑 23｜JSON 寫 REVIEW 卻對 Tommy 說 PASS

**IF**

任何主要報告為：

```text
FAIL
REVIEW
PENDING
```

**THEN**

保留原值，說明原因、已驗證部分和未解決部分。

**VERIFY**

機器 verdict、人工裁決、最終交付結論各自有明確欄位。

---

### 坑 24｜測試片 PASS 被當成實片 PASS

**IF**

報告只解碼 48 幀，而實片應為 4,082 或 4,123 幀。

**THEN**

立即檢查 `output_sha256` 與來源檔名。

**VERIFY**

合成測試與實片驗收使用不同目錄、不同識別。

---

### 坑 25｜只看接觸表

**IF**

一張拼圖看起來很漂亮。

**THEN**

仍必須實際播放：

- 開場。
- 每次角標切換。
- 所有動態品牌。
- 字幕交疊。
- 臉部。
- 修補前後。
- 結尾。

**VERIFY**

1×、0.5×、重點位置 0.4× 或逐幀、100% 原尺寸均已檢查。

---

### 坑 26｜GitHub push 含有錯誤版本

**IF**

工作樹和 staged 狀態不同，例如：

```text
AM
MM
```

**THEN**

分別檢查：

```bash
git status --short
git diff --stat
git diff --cached --stat
git show :18149_v5.mp4 | shasum -a 256
```

**VERIFY**

實際 staged blob 與最終核准 SHA 一致。

---

### 坑 27｜只取得 GitHub push 成功回應

**IF**

push 已成功。

**THEN**

繼續驗證：

```text
Remote commit
Release asset
Pages deployment
實際下載
播放器
手機
```

**VERIFY**

使用者真的能進入頁面、看影片、切版本、下載正確檔案。

---

# 第五章｜交付標準與誠實揭露規範

## 5.1 最終交貨 Definition of Done

Helium 對每一支影片都必須完成以下五大類。

### A. 檔案完整性

| 指標 | 正式門檻 |
|---|---|
| 輸出解析度 | 與核准來源一致 |
| FPS | 與來源一致 |
| 幀數 | 精確相等 |
| PTS | 符合來源時間軸 |
| 掉幀 | 0 |
| 非預期重複幀 | 0 |
| 音軌數 | 一致 |
| 音訊內容 | 原音訊 copy 時逐軌封包一致 |
| 聲道與採樣率 | 一致 |
| 首尾內容 | 完整 |
| 解碼 | 完整且無錯誤 |

---

### B. 畫質保真度

現行 repo 的量化門檻：

| 指標 | 要求 |
|---|---:|
| G0 `untouched_psnr` | ≥42 dB |
| Fidelity PSNR | ≥39 dB |
| Fidelity SSIM | ≥0.975 |
| `max_bgr_drift` | ≤3.0 |
| `lag_nonzero` | 0，或有完整證據解決 detector 誤判後重新驗證 |
| 尺寸與 FPS | PASS |
| 色彩 | 保留明確來源標籤，缺失或補值需揭露 |

若來源足夠乾淨，應以目前案例約 50 dB 以上的未變更區域結果作為品質比較參考。

不可因達到最低數值就忽略可見的新失真。

---

### C. 零舊問題回歸

```text
[ ] 固定角標完全清除
[ ] 移動浮水印完全清除
[ ] 鏡像網址完全清除
[ ] 飛球完全清除
[ ] 插播完全清除
[ ] 進場與退場尾跡完全清除
[ ] 玻璃膠囊無殘留
[ ] 第三方燒死文字無殘留
[ ] 杯身無殘字
[ ] 珍珠無異常閃爍
[ ] 手指完整
[ ] 頭髮未削平
[ ] 眼睛未被擦掉
[ ] 口型與牙齒完整
[ ] 臉部皮膚紋理自然
[ ] 字幕字芯未缺失
[ ] 字幕外框未缺失
[ ] 無格紋
[ ] 無補片接縫
[ ] 無色塊
[ ] 無柔焦雲霧
[ ] 無不自然重影
[ ] 無明顯時間軸閃爍
```

任何肉眼可以辨識的舊問題都需回到局部修復。

---

### D. 實際觀看

最低觀看要求：

| 驗收方法 | 要求 |
|---|---|
| 1× 全片 | 完整看完 |
| 0.5× | 所有高風險區 |
| 0.4× 或更精細逐幀 | 飛球、進出場、字幕、頭髮與交界 |
| 100% 原尺寸 crop | 所有修復區 |
| 新舊 A/B | 必須同幀對照 |
| 實際播放器 | 確認播放與音畫正常 |
| 手機 | 交付手機預覽時必須確認實際手機使用體驗 |

若只完成圖片或數據審查，就寫：

```text
原尺寸靜態抽樣已檢查。
全片動態驗收未完成。
```

不得寫：

```text
全部肉眼無痕。
```

---

### E. 發布完整性

```text
[ ] 本機 commit 已確認
[ ] 公開版同步檔案審核
[ ] 保留公開 HANDOFF.md
[ ] ZERO_HITS 有掃描範圍與結果
[ ] 公開副本測試通過
[ ] 遠端 commit SHA 回讀
[ ] Release tag 與 asset 正確
[ ] Release 下載校驗一致
[ ] Pages 部署成功
[ ] 頁面實際可播放
[ ] 手機下載可用
[ ] 舊版本可回退
```

---

## 5.2 交付給 Tommy 必附的證據

### A. 影片資料表

每支成品至少列出：

```text
片名
影片識別碼
來源版本
輸出版本
解析度
影片 FPS
影片長度
幀數
音訊 codec
聲道
採樣率
色彩標籤
來源 SHA-256
輸出 SHA-256
```

### B. 品質資料表

```text
G0 結果
G1 飛球與插播
G2 浮水印模板
G3 OCR
G4 細節
G5 閃爍
G6 對比圖
Grid candidates
Confirmed defects
False positives
Pending reviews
PSNR
SSIM
BGR drift
音訊封包一致性
```

### C. 必附對比截圖

10767：

```text
f27      開場飛球
f152     眼睛
f1226    木櫃文字
f1256    木櫃白帶
f1292    木櫃收尾
f2061    嘴型
f3626    手機飛球
```

18149：

```text
f723     格紋進場
f756     格紋＋杯身＋手部＋字幕
f765     雙語字幕
f829     杯子移動
f830     遮罩切換
f891     杯身／手部
f1176    頭髮
f1968    移動橫幅
f2190    眼睛
f2327    保護區最後一幀
f2328    移除固定保護第一幀
f2340    三角格紋
f2470    耳朵與髮絲
f2500    人物重新進入
```

每張應有：

```text
Frame number
Timestamp
Source version
Output version
ROI
BEFORE
AFTER
```

必要時增加差異圖，禁止用縮放、銳化、降噪或修圖去掩蓋原始比較結果。

---

## 5.3 最終人工裁決格式

建議保留原始自動化報告，另外建立人工交付判定。

```json
{
  "schema": "vidclean-final-review/1",
  "video_id": "18149",
  "source_type": "V4_MASTER_REPAIR",
  "input_sha256": "ACTUAL_INPUT_SHA256",
  "output_sha256": "ACTUAL_OUTPUT_SHA256",
  "engine_commit": "ACTUAL_COMMIT",
  "machine_verdict": "REVIEW",
  "manual_verdict": "PENDING",
  "release_decision": "HOLD",
  "structure": {
    "frames_equal": null,
    "pts_equal": null,
    "audio_packets_equal": null,
    "color_review": "PENDING"
  },
  "visual": {
    "full_speed_watch": false,
    "slow_motion_watch": false,
    "native_roi_review": false,
    "subtitle_review": false,
    "face_review": false,
    "grid_review": false
  },
  "candidates": {
    "grid_runs": null,
    "confirmed_defects": null,
    "false_positives": null,
    "source_artifacts": null,
    "pending": null
  },
  "limitations": [],
  "evidence": [],
  "reviewer": "Gemini Helium"
}
```

只有真正完成驗證才能填入結果。

未知項目使用：

```json
null
```

或：

```text
UNVERIFIED
```

不可用 0 代表沒有檢查到的資料。

---

## 5.4 V4 母帶修復版與原始影片重做版的差異

這一段必須向 Tommy 清楚揭露。

### 本次 10767、18149

實際來源：

```text
V4 已清除浮水印的 H.264 母帶
```

接下來進行：

```text
局部背景修補
人物細節保護
格紋修復
杯身材質修復
白字殘影移除
眼睛保護區切段
重新輸出
```

因此應標為：

> **V5｜V4 母帶局部修復版**

### 若取得未處理的原片

才可以建立：

```text
未處理原片
→ 重新定位所有浮水印
→ 無損中繼
→ 真實 donor 與時序重建
→ 單次最終有損編碼
→ 全套驗收
```

並標示：

> **V5｜原始影片重新處理版**

### 為什麼這項差異重要

V4 母帶已經存在：

- 之前模型生成的背景。
- 部分過度模糊區域。
- 可能已經缺失的髮絲。
- 原有壓縮損失。
- 已經被覆蓋而無法直接還原的內容。

如果某段原始眼睛、頭髮或手指像素早已被 V4 擦掉，V5 可以合理重建觀感，但不能證明精確恢復原本從未取得的像素。

這是資料來源本身的限制。

---

## 5.5 正確的交付用語

### 可以使用

當相關結果確實已驗證時：

> 已完成最終影片的完整幀數、音訊封包與時間軸核對。所有已知舊問題均已逐段回歸，另完成正常速度全片觀看、重點區域慢放及原尺寸對照。未發現仍可辨識的品牌殘留、格紋、字幕缺損或人物修復異常。

如果有自動化誤報：

> 格紋檢測產生 X 段候選。已逐段對照來源及成品，其中 Y 段確認為自然紋理，Z 段已修復並重新驗收，未裁決項目為 0。

如為 V4 修復版：

> 本次以既有 V4 母帶為基礎進行局部修復。完全被遮住的部分背景使用同鏡頭素材或推估方式重建，未取得原始無浮水印畫面作逐像素比對。

### 不可使用

沒有充分證據時，不要說：

```text
100% 完美還原原始像素
所有影片都能自動處理
完全零失真
所有品牌模板都已通過
肉眼絕對看不出來
一鍵適用任何影片
全部測試通過
已完成 GitHub 發布
```

尤其不能使用：

```text
自動化 FAIL，但我覺得看起來還行，所以 PASS。
```

若自動化發生誤判，先拿出可重現證據並保留原始結果。

---

## 5.6 最終交付回覆模板

Helium 可以直接使用下列格式，將所有空格換成實測值。

```markdown
# CineToken V5 最終交付

## 交付結果

10767：［PASS / HOLD］
18149：［PASS / HOLD］

本次來源為［原片 / V4 母帶局部修復版］。

## 影片預覽與下載

- 手機雙片對照頁
- 10767 完整影片
- 18149 完整影片
- GitHub Release
- CineToken 公開程式碼

## 已修復項目

### 10767

- 開場球形殘影
- 木櫃移動白字
- 手機區域殘影
- 眼睛與嘴型回歸檢查

### 18149

- 右上角規律格紋
- 杯身殘字
- 珍珠與手指保護
- 中文字幕與英文字幕描邊
- 頭髮輪廓
- 眼睛保護區
- 人物移開後的三角格紋

## 驗收數據

| 項目 | 10767 | 18149 |
|---|---:|---:|
| 原始幀數 | | |
| 最終幀數 | | |
| FPS | | |
| 音訊封包相同 | | |
| PTS 相同 | | |
| PSNR | | |
| SSIM | | |
| 最大色彩漂移 | | |
| OCR 確認殘留 | | |
| 浮水印確認殘留 | | |
| 格紋確認缺陷 | | |
| 未裁決候選 | | |
| 全片正常速度觀看 | | |
| 慢放驗收 | | |
| 手機驗收 | | |

## 效率

- 來源分析時間
- 模型實際修補幀數
- 快取命中
- 重算窗口數量
- 最終編碼時間
- 完整 QA 時間
- 峰值記憶體與 swap

## 證據

- 原尺寸 BEFORE / AFTER
- 眼睛、頭髮與字幕專項截圖
- QA 報告
- SHA256SUMS
- GitHub commit SHA
- Release 遠端下載校驗

## 限制與未驗證事項

［如實填寫，沒有實際驗證的項目不得刪除］
```

---

# 附錄 A｜Helium 開始工作的最短執行清單

如果 Helium 只能先讀一頁，請讀這一頁，再依對應章節展開。

| 優先級 | 工作 | 完成條件 |
|---|---|---|
| P0 | 備份 `$D` 核心修補腳本與 donor | 可從目前 V4 重建 |
| P0 | 保存兩片最終候選 SHA | 三份副本一致 |
| P0 | 重新產生 `encoded_review.json` | 與現有影片 SHA 完全相符 |
| P0 | 解決 10767 f1 lag | 排除真實掉幀或錯幀 |
| P0 | 確認 18149 色彩 metadata | 有明確處置與比較證據 |
| P0 | 驗收 18149 f2316–2340 | 無三角格紋、切換閃爍 |
| P0 | 驗收 18149 f2470–2615 | 無髮絲與人物破壞 |
| P0 | 驗收 f723–957 杯身、字幕、珍珠 | 無殘字、無閃爍、無缺字 |
| P0 | 驗收 10767 f1224–1292 | 移動白字完全消失 |
| P0 | 補完全部 G1–G5 與 Grid 清單 | 無未裁決真問題 |
| P1 | 僅修確認失敗的影格 | 模型工作局部化 |
| P1 | 一次最終封裝 | 無多代有損重編碼 |
| P1 | 全片正常速度及重點慢放 | 動態品質符合交付要求 |
| P1 | Portal 實際操作 | 切換、慢放、互停、fallback 通過 |
| P1 | 本機與公開副本測試 | 無新增失敗 |
| P1 | 公開版清洗與 commit | 保留 HANDOFF、ZERO_HITS |
| P1 | Release + Pages | 遠端下載 SHA 與手機播放確認 |

---

# 附錄 B｜交接給 Gemini Helium 的直接指令

以下可直接貼進 Antigravity 的工作 session。

```text
你現在接手 Tommy 的 CineToken V5 專案。

請先閱讀完整 Astra 6.3 → Gemini Helium 交接手冊，
依照 repo 現況和影片實際證據工作。

最高原則：

1. 成品質量最重要，必須達到能直接交貨、
   正常觀看完全不會察覺修復痕跡的標準。

2. 必須保留畫質、流暢度、FPS、幀數、音軌、
   色彩、字幕、眼睛、嘴型、臉部、頭髮、
   手指、物件形狀和場景細節。

3. 不允許任何可見浮水印、飛球、插播、殘字、
   格紋、接縫、閃爍、髮頂削平、珍珠消失、
   字幕缺損或眼睛被修掉。

4. 在品質全部達標的前提下提高效率。
   優先使用同鏡頭真實 donor、局部增量修補、
   LazyFrameMasks、anchor cache、repair cache、
   無損中繼與單次最終編碼。

5. 禁止為了數字好看降低品質門檻或跳過驗收。

工作位置：

ROOT=<HOME>/Desktop/測試專用/cinetoken
D=/tmp/vidclean5.MK188X
PY=<HOME>/.gemini/antigravity/scratch/vidclean/.venv/bin/python
PYTHONPATH=$ROOT/tools/vidclean/src

目前已有兩支 V5 候選：

10767_v5.mp4
18149_v5.mp4

兩支都是 V4 母帶局部修復版。
未取得原始未處理影片。

接手第一步不要重跑整套轉檔。

先保留現有成果、
核對 SHA、建立獨立 QA 工作目錄、
重新建立與目前影片一致的 QA 報告。

舊 10767.json 的 20 段格紋使用 0.42；
現行 0.22 實測為 63 段。
目前 G0 在 f1 出現單一 lag 判定，
需檢查是否為近靜止開場的誤報。

舊 18149.json 的 122 段對應上一版影片。
目前實際 MP4 SHA 與報告不同。
現行程式實測為 124 段。
最新實片在 f2328 解除固定眼睛保護區。
請重新驗收，尤其 f2316–2340、
f2470–2615 及髮絲和背景。

18149 的 V4 沒有 primaries 和 transfer，
目前 V5 補成 bt709。
請確認色彩 metadata 與實際播放。

10767 重點：

f27 開場殘影
f152–160 眼睛
f1202–1222 鏡像殘字
f1224–1292 木櫃移動白字
f2050–2085 嘴型
f3626 手機殘影

18149 重點：

f723–770 右上格紋
f723–957 杯身、珍珠、字幕及手部
f829–830 杯身遮罩切換
f1174–1239 頭髮
f1968 移動橫幅
f2172–2327 眼睛保護
f2328–2615 人物移開後的背景恢復

重要：

$D/media.py 才是目前兩片實際影片處理 driver。
$D/edit.py 是歷史程式碼修改工具，
禁止直接重新執行。

$D/live/livefix.py
$D/live/live_donors.npz
$D/cup/cup.py
$D/cup/finish.py
$D/plan.json
$D/plates/

以上都是重現現有結果的重要材料。

單獨執行 run-vidclean-v5.sh --plan
不會自動套用這些個案 transform。

不得讓兩個 PyTorch/MPS 工作同時運行。

最終驗收必須包含：

來源和成品 SHA
精確幀數與 PTS
音訊逐軌封包比對
PSNR、SSIM、BGR drift
G0–G5
Grid 候選逐段裁決
OCR 正向與翻轉
飛球與插播全幀掃描
正常速度整片觀看
高風險區慢放及原尺寸 crop
手機 Portal 實際互動測試

發布前注意：

本機 repo 目前沒有 origin。
公開版需獨立同步至
altoslab-offical/cinetoken。

保留公開版 HANDOFF.md，
排除私人檔案、影片、快取、路徑、
憑證及內部 session，完成 ZERO_HITS。

Portal repo 是
altoslab-offical/vidclean-transfers。

目前 $D/portal/.git/index.lock 存在，
Git 暫存區的 18149 不是最新工作樹版本。
不可直接 commit 原 portal 暫存內容。

建議另取乾淨 checkout，
只帶入最終核准的 HTML 與兩支 MP4。

保留既有 V4 Release 與回退能力。
建立新的 V5 Release，
更新 Pages 並完成遠端下載 SHA 驗證。

全部結果必須區分：

OBSERVED
HISTORICAL
INFERRED
UNVERIFIED

任何真實缺陷未解決即 HOLD。
不得將 REVIEW、FAIL 或未執行描述為 PASS。

完成後提供 Tommy 可直接觀看的預覽、
完整下載、原尺寸前後比較、實測數據、
GitHub commit 與 Release 連結。
```

---

# 最後交接結論

目前 V5 已經建立出具有實際價值的局部修復與效率優化能力，包括延遲遮罩、固定背景重用、局部窗口修補、關鍵幀快取、動態內容保護與最終影片稽核。

兩支候選影片也已存在，且本次額外確認了：

- **8,205 幀全部可完整解碼。**
- **兩片音訊封包內容與來源一致。**
- **兩片影像及音訊的時間戳比對一致。**
- **抽樣 SSIM 均超過 0.994。**
- **抽樣最大 BGR 漂移均為 0.16。**
- **18149 原本明顯的右上格紋，精確問題區的高頻殘差下降約 81%。**
- **18149 最新實片確實在 f2328 改變固定眼睛保護區的處理。**

但 10767 的 G0 首幀判定、18149 報告失配與色彩 metadata、格紋候選逐段裁決、完整動態觀看、Portal 實際操作及 GitHub V5 發布仍未全部完成。

**因此交給 Helium 的正式狀態維持 HOLD。**

接下來最值得做的是保留目前有效成果，補齊可靠驗收，針對真正存在的瑕疵進行最小範圍修復。只要還有任何讓 Tommy 一眼看出來的問題，就繼續處理，直到影片真正達到可以直接交貨的品質。


---

## Addendum: Astra 6.3 Five-Round Acceptance Hardening (V5.4d Verified, 2026-12-22)

Applied and independently verified on `10767_v5.mp4` (`4082f`, `bt709/tv`, `12141db3c8f2...`) and `18149_v54d.mp4` (`4123f`, `smpte170m/unknown/unknown/tv`, `8d3d717cdd0f...`, **`VERDICT: ACCEPT (SHIP)` / `BLOCKERS: NONE`**).

### Mandatory Automated Command Before Any Delivery
```bash
tools/vidclean/.venv/bin/vidclean verify-delivery <src.mp4> <candidate.mp4> --plan <shots.json> --out-dir <qa_dir> --json
```
- **Fail-closed OCR positive control** (`gates.verify_ocr_positive_control`): prevents silent `[]` Vision errors (`ocrmac` returns `[]` on `(False, None)`) from passing G3.
- **Full 64-char ADTS audio SHA-256** (`delivery.verify_audio_exact`): never truncate audio hash checks to 12 chars.
- **Temporal seam & ping-pong flicker audit** (`delivery.audit_temporal_seams`): checks `start-1 -> start`, `end -> end+1` block MAD spikes and 3-frame `bright->dark->bright` reversals inside every repaired window.
- **TRUE 1:1 native pixel proof strips** (`delivery.export_native_1to1_strip`): zero `cv2.resize`; never label resized montages as "100% native 1:1".
- **Exact size & honest disclosures**: report `bytes`, `MiB`, and decimal `MB`; preserve source color tags (`smpte170m / unknown / unknown / tv` must not be mislabeled as full BT.709); delete superseded/rejected Release assets after uploading replacements; always state whether V5 was built from raw downloads or an earlier clean master.

### Key Visual Repair Guardrails Learned From `18149`
1. **Never rely on `untouched_psnr` alone** — it averages the best 9/16 tiles and can stay `>49 dB` even when an entire hand (`f2880`) is erased.
2. **Never blend `stride=12` or older smeared outputs across moving character outlines / eyeglass frames** — `V5_old` mixed into `f2475` collapsed black eyeglass frame contrast from `73.16` to `0.16`.
3. **Match adjacent frame Y-plane slopes across every repair boundary** — hard cutoffs caused single-frame pops at `f2439->2440` (`61.90 -> 0.23`), `f2479->2480` (`28.12 -> 9.57`), `f2637->2638` (`14.55 -> 1.38`), and `f2641->2642` (`51.12 -> 1.21`).
4. **Always use color-exact `vidclean.v4.io` pipes** — never round-trip `smpte170m` frames through `cv2.VideoCapture` + bare `ffmpeg bgr24->yuv420p` (dropped PSNR by ~7 dB).
5. **Stabilize neon/glow edges with wide-sigma smooth non-binary masks + temporal mean** — prevents 6px checkerboard sparkle (`f1484 MAD 22.64 -> 1.83`, `f1485 22.09 -> 0.72`).
