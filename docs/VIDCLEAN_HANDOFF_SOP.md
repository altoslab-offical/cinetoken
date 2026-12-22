# vidclean v3.4 交接操作手冊與防呆 SOP（Zero-Logo + 原畫質清晰）

> **適用對象**：接手本產品的工程師與其 AI Agent（Antigravity / Claude Code / Codex / Cursor）。  
> **核心目標**：**100% 無痕看不到 Logo**、**原畫質清晰不色偏**、**單次 360p 掃描定位全部 5 類浮水印**、**單輪局部返工 15–45 秒內完成**、**預設免外部 API 金鑰（Zero-API）**。  
> **鐵律**：**絕對不要對整部影片反覆重編碼；絕對不要跳過 `localize` / `validate-plan`、`zoom_sheet` 1:1 放大審核與 `verify_fidelity` + 30fps `scan-leaks` 硬關卡。**

### v5.4d Astra 6.3 五輪獨立驗收防呆鐵律（2026-12-22，交接必守）

> **一鍵交貨硬閘門**：任何候選母帶覆蓋正式檔或對外發布前，**必跑**：
> ```bash
> tools/vidclean/.venv/bin/vidclean verify-delivery <src.mp4> <candidate.mp4> --plan <shots.json> --out-dir <qa_dir> --json
> ```
> 任何一項硬閘門失敗都會回傳 **non-zero exit code**（fail-closed，禁止複製進母帶或網站）。

| # | Astra 實戰抓到的真缺陷（`18149` 5 輪驗收） | 必守防呆規則（已寫入程式碼） |
|---|---|---|
| **1** | **`untouched_psnr` 假高分掩蓋局部誤刪**（`f2880` 手背整片抹掉但 PSNR 仍 49 dB） | `untouched_psnr` 只採計最好的 9/16 區塊，**不可單靠它判定通過**；必用 `verify-delivery` 輸出之 **零縮放 1:1 原生裁切圖**（禁止對宣稱「100% 原生」的圖跑 `cv2.resize`）與邊界前後連續檢查。 |
| **2** | **Apple Vision OCR 靜默回空 `[]` 假 PASS**（沙盒／權限失敗時 `ocrmac` 吞掉錯誤回 `[]`） | `gates.verify_ocr_positive_control()` 強制先測合成字 `TEST 2026 HELLO`；失敗直接回傳 `passed: False, error: "OCR_POSITIVE_CONTROL_EMPTY"`，絕不允許空結果當 PASS。 |
| **3** | **音軌比對只取 SHA-256 前 12 碼** | `delivery.verify_audio_exact()` 改比對 **完整 64 碼** ADTS 音軌 SHA-256，不符直接讓 `g0_structure.passed = False` 攔截交貨。 |
| **4** | **單幀接縫跳變與 3 幀乒乓閃爍**（`f2439→2440` 突黑、`f2479→2480` 跳暗、`f1480–1486` 霓虹明暗交替、`f2640–2642` 黑塊突消） | `delivery.audit_temporal_seams()` 自動掃描每個修復窗的 `start-1→start`、`end→end+1` 16×16 區塊跳變與 3 幀往返振盪；修復遮罩**禁用**在移動人物／眼鏡框（`f2475` 對比曾從 `73.16` 崩至 `0.16`）上混用 `V5_old` 或 `stride=12` 硬切。 |
| **5** | **二次重編造成色彩矩陣偏移**（OpenCV `VideoCapture` 忽視 `smpte170m` 造成 PSNR 掉 7 dB） | 讀寫一律走 `vidclean.v4.io.iter_frames` / `final_encode` 色彩精確 pipe，保留原始 `color_space / primaries / transfer / range` 標籤（含 `unknown` 不得虛報四項 `bt709`）。 |
| **6** | **對外宣稱與實際檔案不一致** | Release／報告須區分 `MiB` 與十進位 `MB`、誠實標註是否以舊母帶為底重修（非原始檔）、`grid_review` 警示須人工覆核、`10767 f1` 類靜態開場 `lag_nonzero=1` 保留原始 `false` 並附人工覆核紀錄；重新發布時**務必刪除舊版被拒的 Release assets**。 |

### v4.0 品質優先＋高速量產（2026-12，目前預設入口）

> **一鍵交接腳本**：單片 `bash scripts/run-vidclean-v4.sh input.mp4 out_clean_v4.mp4`；批次 `bash scripts/run-vidclean-v4.sh --dir ./raw ./clean`（自動偵測 `CUDA / MPS / CPU`、單 GPU 鎖 `/tmp/vidclean_gpu.lock`、`cwd=/tmp` 防遮蔽 stdlib `profile`、預設自動清理已結束的無損中繼檔，加 `--keep-intermediates` 才保留）。

| 升級項目 | 核心機制 | 品質／速度收益 |
|---|---|---|
| **全無損中繼＋單次 CRF 16 封裝** | `s1/s3/s4/s5` 全程 `FFV1 bgr0`（`-g 1`），只有最後 `final_encode` 壓一次 `libx264 CRF 16 slow`＋原色彩空間／音軌 copy | 零世代畫質劣化，`untouched_psnr ~49 dB`、`lag=0` |
| **G0–G6 硬閘門＋自動修復（<=2 輪）** | G0 結構、G1 飛球/插播（含 `detect_strict_mango_emblems`）、G2 雙向 Sprite 殘影、G3 正/鏡像 OCR、G4 四向非重疊 Laplacian、G5 `min(RAW, OUT)` 光流時域閃爍（`0.5×` DIS 加速 ~4×）、G6 拼圖 | 0-token 全片把關，自動濾掉輕微 G5 雜訊避免無意義重算 |
| **16GB M3 防 Swap Thrash＋裝置自適應** | MPS 預設 `HIGH=0.45 / LOW=0.25`＋`raft_iters=6, neighbor_len=6`（CUDA 自動升 `8/8`），每批結束主動 `_release_mps()` | 避免 20GB SSD swap 拖慢，大幅縮短長片耗時 |
| **靜態鏡頭無遮擋 Donor 快速直填** | `_try_static_donor_fill`：遮罩外 `diff med<2.0 / p95<6.0` 且 `>=99%` 像素有 `>=3` donor 幀時，直接 `nanmedian`＋1.2px 羽化略過 ProPainter | 靜態鏡頭零 GPU 耗時且比 AI 重畫更銳利 |

### v3.4 新增：1-Pass 預先全片定位 + 4 大零痕 VFX 引擎（2026-12）

| 新能力 | 指令 / Mode | 適用場景與關鍵參數 | 實測表現（1080p 9m08s M3 16GB） |
|---|---|---|---|
| **1-Pass 預先定位** | `vidclean localize in.mp4 --out-dir _work/loc --json` | 單條 VideoToolbox `360p@30fps` 串流一次完成切鏡偵測、場景分群（`scene_overview.jpg`）、Apple Vision ANE 正/鏡像 OCR、梯度方向芒果比對 | **91.44s** 掃完全片 16,440+ 幀、158 鏡、16 群，零 VLM Token 消耗 |
| **雙調和紋理修復** | `planar_biharmonic` | 平面／微漸層門板貼紙與深棕葉尖殘留；必用 `mask_mode: "planar_outlier"`（`outlier_de: 4.2` 吞掉橘色柔暈）＋ `delta_e_max` 排除異色鉸鏈＋外向羽化＋雜訊回填（取代會留方框痕的 `rect` + EMA） | 徹底消滅粉紅門方框接縫與葉尖殘留 |
| **靜態／對齊乾淨板** | `aligned_plate` | 人物髮絲／鼻尖緊貼牆柱雕刻 Logo（避開 `516×384` 分割誤吃鼻樑）；支援 `ECC` 單應性對齊，或靜態機位 `static_shift: [dx, dy]` + `static_shift_after_frame` + `fill_left_fg: true`（`CLOSE 7×7` 不橋接芒果）＋ IQR 亮度校正 | 1px 級髮絲鼻尖保留、天然大理石紋理無痕 |
| **多幀物理反解 Unblend** | `floating_unblend` | 純線性半透明／紅色／鏡像浮水印；Huber IRLS（`T ∈ [0.45, 1.02]`）＋ 同鏡頭時域無遮擋背景估計（`_estimate_temporal_bg`）＋ `mask_image` / `fit_trajectory` | 合成紅字壓粉底 PSNR `> 35 dB`（動態紋理混合浮水印改用 `floating_sweep`） |
| **同鏡嘴型移植** | `face_donor` | 置中不透明大插播蓋住說話嘴部／下巴；`bumper.py` 已升為 `max_side=576` 保原比例＋取消週期過濾；搭配 Vision 五官定位（含 `base_frames` 回退）＋ AAC 音量 Viterbi DP（已修 `audio_env` 偏移切片）＋ 4 層 Laplacian 金字塔融合 | `f=12696..12718` 糊臉救回銳利牙齒、唇紋與鎖骨 |
| **高解析 Stride-1 浮動清除** | `floating_sweep` | 含動態散景紋理／移動門鉸後方的鏡像浮動浮水印；新增 `mask_image`、`fit_trajectory: true`（二次多項式平滑軌跡）、`pp_max_side: 480..576`（16GB M3 安全上限；寬高比偏高之長段建議 `<= 480`，勿用 `768` 避免 `sparse_transformer` OOM） | 黃銅門鉸＋紅字殘影徹底清除、無半月邊 |

> **重要防呆**：`patch_layer.py` `solid_lama` 已將舊版無條件 `0.45 * prev_ema` 改為預設關閉（`temporal_ema: false`），避免移動表面拖出鬼影；單一 MPS 進程同時執行，16GB Apple Silicon 建議 `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.65` 且 `pp_max_side <= 576`（40f+ 高長寬比區域用 `480`）。

### v3.4.3 流暢度優先升級 + 黃果漫劇膠囊引擎 + 原生影片 QA（2026-12）

| 升級項目 | 修改模組 | 核心根因與防呆解法 | 實測數據 |
|---|---|---|---|
| **全面禁用 `stride=2` 奇偶脈動** | `bumper.py`、`tracked_dual.py`、`patch_layer.py` | 舊版 `use_stride2` / `base_step=2` 交替 ProPainter 與 DIS 光流內插，在皮膚與蕾絲造成 15Hz 閃動 → 全改 **`stride=1`**（`bumper.py` `max_side=480`、`pad_pre=45`；`tracked_dual.py` `raft_iters=2, neighbor_len=5, neighbor_stride=6, ref_stride=10`） | `unittest 41/41 OK`、`pytest 4/4` |
| **免綠葉純黃閃動球清除** | `bumper.py` `temporal_popin_orb_mask` | 2–3 幀純黃色彈跳圓點沒有綠葉像素，舊版 `yg_bouncing_mango_mask`（`green < 8` 直接 return）與窄窗 `entry_swirls` 雙雙漏網 → 新增同鏡頭時域突出偵測（`k=3,6`，無綠葉需求），連跑 2 pass，並強化單/雙次插播 `calibrate_bumper_masks_single` | 合成 2f 純黃球（0 綠像素）精準清除、靜態黃色道具 0 誤傷 |
| **30fps 閃爍＋純黃彈出自動閘門** | `patch_layer.py` `scan_video_leaks` | 在既有 `320×180` FFmpeg pipe（零額外解碼成本）用 5 幀環形緩衝（`k=1,2`）同時計算 `flicker_spans` 與 `yellow_popin_spans`（排除字幕帶 `y>=0.80*h`），自動輸出最差峰值到 `leaks_proof.jpg` | `18149` 9.76s 掃完全片 4,196 幀 |
| **黃果漫劇膠囊浮水印引擎** | `engines/pill_dual.py`（自動 fallback）＋ `brand_ocr.py` | `黄果漫剧`（`huangguoac.com`/`hgac13.com`）採交替角落橫幅＋深色圓角膠囊浮動條，`tracked_dual` 大圖 OCR 會失敗 → 新增 `pill_dual.py`（`craft_score: 100 / 0 warnings`）：同鏡頭無遮擋像素移植＋自適應關鍵幀滿解析度 LaMa、**`-fps_mode passthrough`** 杜絕 `lag=1` 邊界 1 幀漏閃、`m_f`（遮罩內 1.0 無 4% 滲色）、`y>=0.82*h` 白字＋黑邊字幕保護遮罩 | **`18149`（`1280×720` 24fps、`171.71s` / `4,121` 幀）**：鎖定率 **`99.7%`**、`48.10 dB PSNR / 0.9921 SSIM / 0.20 BGR drift`、**`0` 品牌 OCR hit / `0` 邊界漏閃**（`f=1312` icon_hit 為 KTV 霓虹誤報）；比全 ProPainter 版（55m+ 未完）快上 ~4× |
| **原生動態影片 QA（取代只看靜態拼圖）** | 人工／Agent 驗收流程 | 靜態 Contact Sheet 難抓瞬閃與字幕微抹 → 交片前必直接切出實際 `.mp4` 片段（開局、L/R 切換、字幕重疊、尾段＋`0.4×` 慢動作精華）以影片視覺檢查；選配 `gemini-api decide -m gemini-decision-2` 逐 15 秒段輸出 `watermark_visible` / `flicker_or_artifact` 校準機率（`$0.10/1M input`、`0 output tokens`，需先執行 `gemini-api auth login` 啟用 `generativelanguage.googleapis.com` 權限） | `18149` 抓出 `lag=1` 邊界 5 單幀、字幕重疊 719 幀與 `171.7s` 後外插真人廣告 |

---

## 1. 交接開箱 5 分鐘驗收（Day-1 Smoke Test）

### 1.1 安裝與隔離環境（切勿裝進 CineToken 主 `.venv`）

```bash
# 1) 核心剪輯引擎（需先安裝 ffmpeg、git 與 Google Chrome）
uv venv --python 3.12 && uv pip install -e ".[full]"
.venv/bin/ct setup

# 2) 無痕去浮水印獨立環境（ProPainter + LaMa + SAM 2.1 Tiny，已內建環境與 import 檢查）
bash scripts/setup-vidclean.sh

# 3) 交接健康檢查（5 項必須全為 True 才准開工）
.venv/bin/ct clean --doctor
```

必檢輸出：
- `ok: True`
- `ffmpeg_ready: True`
- `propainter_ready: True`
- `lama_ready: True`
- `sam2_ready: True`（v3.2 已納入 `ok` 判定；若為 `False` 代表缺 SAM 2.1 權重或套件，會直接擋下）
- `zero_api_mode: True`（免 `GEMINI_API_KEY`）

> 若使用 Windows 或自訂 Python 路徑，請設定環境變數 `CINETOKEN_VIDCLEAN_PYTHON=/path/to/vidclean/.venv/bin/python`。

### 1.2 6 秒冒煙測試（驗證硬體、色彩與速度）

```bash
tools/vidclean/.venv/bin/vidclean clean input.mp4 --out _work/smoke.mp4 --start 0 --duration 6 --vlm agent --json
```

確認：
1. `verdict == "PASS"` 且 `brand_hits == 0`、`icon_hits == 0`、`corner_hits == 0`。
2. `ffprobe` 顯示 4 項色彩標籤齊全：`bt709 / bt709 / bt709 / tv`（HD 素材）。
3. 打開 `_work/smoke_verify.jpg`，確認 `RAW | CLEAN | DIFF x4` 無殘影、無矩形邊界色差。

---

## 2. 實戰踩坑復盤（7 大根因 → v3.2 程式防呆對照表）

本次實戰處理 1080p 9m08s 複雜多浮水印影片時踩遍所有坑，v3.2 已將每個教訓直接寫死進程式碼與自動關卡，避免接手後重蹈覆轍：

| # | 曾經踩過的痛點 | 根本原因 | v3.2 程式級防呆解法 |
|---|---|---|---|
| **1** | **畫質變糊、顏色變暗**（實測舊版 `v7`：`PSNR 17.82 dB` / `SSIM 0.6938` / `BGR drift -28.5` / `3.99 Mbps`） | 多次把整片用硬編 `5M VideoToolbox` 反覆解碼重編，加上 FFmpeg pipe 缺 BT.709 矩陣與 `setparams` | **非破壞性 Patch Layer + 單次 `CRF 15` 封裝**：`base.mp4` 只建一次，所有修補獨立存 `CRF 10` chunk；`finalize` 單次接合並自動跑 `verify_fidelity` 硬關卡（實測 `v8`：**`PSNR 46.05 dB` / `SSIM 0.9860` / `BGR drift 0.56` / `6.84 Mbps`**） |
| **2** | **只看 4×4 縮圖漏掉 20px 灰尾與微殘影** | 整片 Contact Sheet 縮小後，白襯衫邊緣的淡灰殘字與小角落碎點根本看不見 | **`audit-patches` Suite A（1:1 原解析度 `480×360` `BEFORE \| AFTER` 放大圖）+ 0-token `suspicious_frames` 黃綠叢集預篩**；每支修補鏡頭強制抽 3 幀放大對比 |
| **3** | **改 3 個鏡頭卻重算整片、舊 chunk 殘留** | 缺乏段落級快取與過期清理，每次微調都在空等與覆蓋錯誤 | **`render-patches` 內建 `spec_hash` 增量快取 + stale-span pruning**：只重渲設定有變的 span（實務 15–45 秒）；從 `edit_plan.json` 刪掉的鏡頭會自動刪除對應舊 chunk |
| **4** | **`box_2d`（0..1000）與 `box_px`（像素）混用** | 視覺代理給歸一化 `[ymin,xmin,ymax,xmax]`，部分模式只吃像素 `[x1,y1,x2,y2]`，造成座標顛倒或框到錯位 | **全 4 種模式統一支援 `roi_px / rois_px / roi_2d / rois_2d / box_2d`**，並在 `render-patches` 開跑前自動呼叫 **`validate-plan`**，一秒攔截顛倒框、越界幀、缺參考幀、未知模式 |
| **5** | **雙元件 Logo 漏半邊、衣服淹沒、人臉誤擦、進場黃點殘留** | 單一 SAM2 mask 掉半邊；襯衫 `convexHull` 吃到暗背景；`bumper` 沒上限擦掉人臉；進場飛入黃點漩渦未自動呼叫清除 | `sam2_tracker.py`：`multimask_output=True` + `_brand_yg_union`、非膨脹 `_build_shirt_anomaly_mask`（字幕區排除 + 右向延伸）、`door` 用 `_strict_non_pink_hand_mask`；`bumper.py`：人臉安全上限 `max_area_px=95000` + **預設自動呼叫 `clean_bumper_entry_swirls`** |
| **6** | **透明劇情 UI 與插播重疊被糊掉** | 一般 inpaint 會連同底下要保留的劇情文字一起抹糊 | **`ref_transplant` 模式**：優先拿同鏡頭無遮擋乾淨幀直接羽化移植；若整段都被遮擋，才用內建 `image-generator` 修 **1 張** PNG 透過 `ref_image` 移植，零文字幻覺 |
| **7** | **單一 Agent 串行看圖超慢又漏看** | 一張一張讀圖耗時且上下文爆表 | **3–4 路平行視覺子代理分工 + 0-token 腳本預篩**：9 分鐘 1080p 複雜片標準總工時壓在 **15–25 分鐘** |
| **8** | **暗場景黑色／反極性浮動浮水印漏掉**（如暗車門、黑色長椅、短褲等） | `tracked_dual.py` Sobel 樣板比對只取正相關（`max_val`），暗字／反相浮水印相關係數變負值直接被丟棄 | **雙極性 `_match_sobel_bipolar`（正負相關皆抓）** + `traj_ver` 升為 `5` 自動失效舊快取；事後 `floating_sweep` 支援逐幀雙極性追蹤修補 |
| **9** | **1fps 視覺盲審漏掉 1–16 幀跳動芒果與尾幀** | 每 30 幀抽 1 幀會直接跨過進場跳動大芒果（`off=28..44`）、10 幀開門鏡頭、與 5 幀插播尾幀 | **`bumper.py` `yg_bouncing_mango_mask` 預設逐幀清除 + 加寬 `pad_pre=45, pad_post=24`**；交貨前必過 **30fps 逐幀 `scan-leaks` 硬關卡**（同時掃黃綠相鄰叢集 + 雙極性浮動樣板） |

---

## 3. 黃金高速作業 SOP（4 階段 + 秒級返工迴圈）

```mermaid
flowchart LR
    P0["Phase 0: base.mp4<br/>(BT.709 CRF 15 只建一次)"] --> P1["Phase 1: plan-sheets<br/>(3-4 路平行掃描 -> edit_plan.json)"]
    P1 --> VP["validate-plan<br/>(秒級預檢 0 token)"]
    VP --> P2["Phase 2: render-patches<br/>(CRF 10 + spec_hash 快取)"]
    P2 --> P3["Phase 3: audit-patches<br/>(Suite A 1:1 + Suite B 1fps + suspicious)"]
    P3 -->|有缺陷: 改 JSON 並重跑| P2
    P3 -->|0 HIGH 缺陷| P4["Phase 4: finalize<br/>(單次 CRF 15 + verify_fidelity gate)"]
```

### 步驟與可直接複製指令

#### Phase 0 — 建立唯一乾淨底片（只做一次）
```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 \
  tools/vidclean/.venv/bin/vidclean clean input.mp4 \
  --out _work/base.mp4 \
  --work-dir _work \
  --vlm agent --json
```
- **v3.2 重要保護**：`--vlm agent` 模式會自動跳過啟發式 `remove_inscene_props` 與二次 `touch_up`，避免多做一次全片重編碼與半殘遮罩污染 `base.mp4`。
- 已自動清除頂角靜態橫幅、浮動移動 Logo 與週期置中插播（含預設自動清除進場飛入黃點漩渦）。

#### Phase 1 — 一次看片、標註全部目標、預檢 Plan
```bash
# 匯出全片鏡頭接觸表（只跑一次）
tools/vidclean/.venv/bin/vidclean plan-sheets _work/base.mp4 --out-dir _work/discover --json
```
- 將 `_work/discover/discover_sheet_*.jpg` **平行派給 3–4 路視覺子代理**（推薦 `Gemini Helium (Medium)` / Flash 級模型），一次列齊所有仍可見品牌元素（門、襯衫胸標、牆面反光、模糊/鏡像/字幕邊角、透明 UI 重疊、進場殘影）產出 `_work/edit_plan.json`。
- 若遇到 `ui_overlap` 且同鏡頭無乾淨幀：只匯出 **1 張** 關鍵幀，交給內建 `image-generator` 單幀擦除 Logo 後存成 PNG，填入 `ref_image`。
- **強制預檢（< 1 秒，擋掉 99% 低級座標錯誤）**：
```bash
tools/vidclean/.venv/bin/vidclean validate-plan _work/base.mp4 --plan _work/edit_plan.json --json
```
必須看到 `"ok": true` 才進入 Phase 2。

#### Phase 2 — 非破壞性 `CRF 10` Patch Layer（支援 `spec_hash` 增量快取）
```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 \
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45 \
PYTORCH_MPS_LOW_WATERMARK_RATIO=0.25 \
  tools/vidclean/.venv/bin/vidclean render-patches _work/base.mp4 \
  --plan _work/edit_plan.json \
  --patch-dir _work/patches --json
```
- `base.mp4` **永不被改寫**。
- 每次改動 `_work/edit_plan.json` 後**直接重跑同一行指令**即可：`spec_hash` 相同的 span 會顯示 `spans_cached` 直接跳過，只重渲你改過的那幾段；刪掉的 span 會自動從 `chunks/` 移除（`spans_pruned`）。
- 強制全重算才加 `--force`。
- 若想先針對單一區間測試加大膨脹（不更新 hash）：加 `--only-shots "3024:3101" --extra-dilate 12`。

#### Phase 3 — 雙軌零漏檢盲審（免重編全片）
```bash
tools/vidclean/.venv/bin/vidclean audit-patches _work/base.mp4 \
  --patch-dir _work/patches \
  --out-dir _work/audit \
  --fps 1.0 \
  --extra-frames "60,120" --json
```
- **先看 `audit_manifest.json` 裡的 `suspicious_frames`**（0-token 自動標出黃綠叢集最高分幀），優先排查。
- **Suite A (`zoom_sheet_*.jpg`)**：每個修補鏡頭 3 幀 1:1 原解析度 `480×360` `BEFORE | AFTER` 並排放大，專抓 20px 襯衫灰尾、手遮邊緣與小殘點。
- **Suite B (`audit_sheet_*.jpg`)**：全片 1fps 4×4 總掃描表（即時由 `base + chunks` 合成，免重編全片），派 **4 路平行視覺子代理盲審**（不要告訴審查者哪些幀被修過）。
- 支援長片自動分批 `select=`（每批 ≤ 120 幀），30–60 分鐘影片也不會爆 FFmpeg 參數上限。

#### 秒級局部返工迴圈（目標：每輪 15–45 秒，**上限 2 輪**）
1. 彙整審查報告中所有缺陷幀，**一次批次改進 `_work/edit_plan.json`**（切忌改一幀跑一輪）。
2. 重跑 `validate-plan` → `render-patches`（自動吃 `spec_hash` 快取，只重算改動的 span）。
3. 針對返工段快速複檢放大圖（免重產全片 Suite B）：
```bash
tools/vidclean/.venv/bin/vidclean audit-patches _work/base.mp4 \
  --patch-dir _work/patches \
  --out-dir _work/audit_rework \
  --only-shots "3024:3101,8120:8200" \
  --skip-full --json
```
4. 若同一鏡頭 2 輪後仍漏：改用更緊的 `roi_2d` 或 `solid_lama` (`mask_mode: "bright_and_warm"`, `dilate_px: 19`) 或 `ref_transplant`；切忌盲目把 `extra_dilate` 飆到 30+ 破壞背景與人臉。

#### Phase 4 — 單次 BT.709 `CRF 15` 封裝 + 保真關卡 + **30fps 全片零漏檢掃描**
```bash
tools/vidclean/.venv/bin/vidclean finalize _work/base.mp4 \
  --patch-dir _work/patches \
  --out final_clean.mp4 \
  --raw-ref input.mp4 --json

# 強制 30fps 全片零漏檢關卡（抓 1-16 幀跳動芒果、尾幀、開門漏標 + 雙極性浮動水印）
tools/vidclean/.venv/bin/vidclean scan-leaks final_clean.mp4 \
  --out-dir _work/scan_final \
  --template _work/float_tmpl.png \
  --float-step 6 --float-thresh 0.22 --json
```
- 單次接合所有 `CRF 10` chunks → `libx264 -crf 15 -preset fast` + `-c:a copy` + `+faststart` + 明確 BT.709 標籤。
- 自動產生 `final_clean.fidelity.json`，未達門檻直接回傳 **non-zero exit code** 擋下交貨。
- 必須打開 `_work/scan_final/leaks_proof.jpg` 確認：剩餘 `yg_spans` 只能是真實場景物體（如黃綠計程車），**0 個跳動芒果、0 個尾幀、0 個浮水印**，才准交片。

---

### 3.1 `edit_plan.json` 完整範本（4 種 Mode）

所有支援 ROI 的 mode 皆可自由使用 `roi_px` / `rois_px`（像素 `[x1,y1,x2,y2]`）或 `roi_2d` / `rois_2d` / `box_2d`（0..1000 歸一化 `[ymin,xmin,ymax,xmax]`）：

```json
{
  "shots": [
    {
      "id": "s001_door",
      "mode": "sam2",
      "start": 3024,
      "end": 3101,
      "anchors": [
        {
          "frame": 3061,
          "detections": [
            {
              "box_2d": [302, 430, 500, 610],
              "category": "door",
              "has_foreground_hand_or_head": true,
              "label": "pink door logo"
            }
          ]
        }
      ]
    },
    {
      "id": "s002_shirt_tail",
      "mode": "solid_lama",
      "start": 8120,
      "end": 8200,
      "roi_2d": [410, 590, 520, 740],
      "mask_mode": "bright_and_warm",
      "dilate_px": 17,
      "fg_protect": "face"
    },
    {
      "id": "s003_bumper",
      "mode": "bumper_propainter",
      "group": "main_bumper",
      "start": 90,
      "end": 165,
      "clean_swirls": true,
      "swirl_start_off": 8,
      "swirl_end_off": 23,
      "swirl_dilate_px": 21
    },
    {
      "id": "s004_ui_overlap",
      "mode": "ref_transplant",
      "start": 5460,
      "end": 5525,
      "roi_2d": [220, 280, 680, 700],
      "ref_image": "_work/w4_clean_ref_5518.png",
      "blend_mode": "full_roi",
      "feather_px": 15
    }
  ]
}
```

| 欄位 / Mode | 用途 | 關鍵注意事項 |
|---|---|---|
| `sam2` | 移動或有遮擋的品牌道具（`door` / `shirt` / `wall` / `floating`） | 人手/臉重疊務必設 `has_foreground_hand_or_head: true` |
| `solid_lama` | 定點殘點、灰尾、小黃點、進場波紋 | `mask_mode`: `brand_hsv` / `white_swirl` / `dark_blob` / `bright_and_warm` / `rect`；`fg_protect`: `none` / `face` / `hand` |
| `bumper_propainter` | 週期出現的動畫置中插播 | 同版式共用 `group`（≥3 次自動跨次校準）；`clean_swirls: true` 預設啟用 |
| `ref_transplant` | 透明劇情 UI、 hologram、字幕與 Logo 重疊 | 優先用同鏡頭乾淨 `ref_frame`；整段無乾淨幀才用 `ref_image` PNG |

---

### 3.2 推薦平行分工與時程基準（9 分鐘 1080p 實務參考）

| 階段 | 執行角色 / 工具 | 預期耗時 | LLM Token |
|---|---|---:|---:|
| Phase 0 `base.mp4` | 本機 GPU/MPS（**禁止雙開 GPU 任務**） | 5–8 min | **0** |
| Phase 1 `plan-sheets` + 掃描 | 3–4 路平行 `Gemini Helium (Medium)` / Flash | 2–3 min | 低（僅看 Contact Sheet） |
| `validate-plan` | 本機 CPU | < 1 s | **0** |
| Phase 2 `render-patches` | 本機 MPS（單一程序，自動鎖 `jobs.heavy()`） | 4–8 min | **0** |
| Phase 3 `audit-patches` + 盲審 | 本機合成 + 4 路平行視覺子代理 | 2–3 min | 低 |
| 局部返工（1 輪） | 批次改 JSON → `render-patches` 快取 → `--skip-full` 放大複檢 | **15–45 s / 批** | 極低 |
| Phase 4 `finalize` | 本機 CPU（單次 `libx264 CRF 15`）+ 自動驗證 | 1.5–3 min | **0** |

**硬體護欄（16 GB Apple Silicon）**：
- **永遠不要同時開兩個 PyTorch/MPS 任務**。
- 固定保留環境變數：`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45`、`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.25`。
- 1 支影片 = 1 個乾淨對話 session，避免 context 滾雪球。

---

## 4. 絕對品質紅線（Zero-Logo + 原畫質清晰交貨關卡）

**以下 6 項機器關卡 + 4 項肉眼檢查全部通過，才准交付給客戶：**

### 機器必過（`finalize` 自動擋關）
1. `fidelity.passed == true`（`untouched_tiles_4x4_best60`，自動 `max_lag=1` 對齊）
2. `avg_psnr >= 39.0 dB`（建議標準 **`>= 41.0 dB`**；實測 `v8 = 46.05 dB`）
3. `avg_ssim >= 0.975`（建議標準 **`>= 0.980`**；實測 `v8 = 0.9860`）
4. `max_bgr_drift <= 3.0`（建議標準 **`<= 1.5`**；實測 `v8 = 0.56`）
5. `ffprobe` 4 項色彩標籤齊全：`bt709 / bt709 / bt709 / tv`（HD 素材）
6. 解析度與原始一致、音軌完整（`-c:a copy`）、總時長誤差 `<= 1.0s`

### 肉眼必查（嚴禁只看中段 1 幀）
1. **開場 0–5 秒**（`f=0..150`）：飛入黃點、變形白色漩渦、頂角橫幅必須 0 殘留。
2. **所有 `zoom_sheet_*.jpg`（1:1 原解析度）**：白襯衫胸口右緣灰尾、粉門/道具邊緣、人手手指與人臉五官必須完整無誤抹。
3. **所有 `ui_overlap` 透明劇情文字**：每個字必須清晰可讀，不得出現 AI 幻覺錯字或糊塊。
4. **交付前做 1 張最終 `RAW | FINAL` 最難幀證明圖**：涵蓋開場、襯衫、門/牆面、UI 重疊、大插播人臉與結尾鏡頭。

> **誠實邊界**：若遇到極端動態遮擋（如高速 3D 翻轉與品牌字體完全融在一起）導致自動修補仍會傷到人臉或無法徹底消乾淨，請明確回報具體幀號與時間碼，不要硬蓋人臉或假裝已完全清除。

---

## 5. 30 秒排錯決策樹

| 症狀 | 原因 | 一行指令 / 解法 |
|---|---|---|
| `ct clean --doctor` 回報 `ok: False` | 缺 `ffmpeg`、`sam2`、`ProPainter` 或 `LaMa` 權重 | 看哪個欄位是 `False`，重跑 `bash scripts/setup-vidclean.sh` |
| `validate-plan` 報 `out of bounds or inverted` | `box_2d`（`ymin,xmin,ymax,xmax`）與 `box_px`（`x1,y1,x2,y2`）寫反或填錯 | 改欄位名或修正座標順序後重跑 `validate-plan` |
| 某段改完 `edit_plan.json` 好像沒生效 | 檢查該 shot 的 `[start, end)` 或 `--only-shots` 是否漏涵蓋 | 直接重跑 `render-patches`（會自動算新 `spec_hash`）；必要時加 `--force` |
| 舊版本修壞的殘片還混在成片裡 | v3.1 前舊版沒自動清理已刪 span | 升級 v3.2 後不帶 `--only-shots` 重跑一次 `render-patches`，看 `spans_pruned` |
| `audit_manifest.json` 仍有 `suspicious_frames` | 漏標的黃綠商標或殘留灰尾 | 用 `audit-patches --extra-frames "..."` 抓出來核對，確認是真殘留就補進 `edit_plan.json` |
| 畫面比原片暗 / 偏綠 / 變糊 | 繞過 `finalize` 用了舊腳本多次轉碼，或用了 `5M VideoToolbox` | 從原始 `raw` 重建一次 `base.mp4`，改走 Phase 1–4 單次 `CRF 15` `finalize` |
| `MPS backend out of memory` | 同時開了兩個 GPU 任務 | 關掉多餘 Python 程序，確認 `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.45` |
| 進場還有黃點/白色漩渦飛過去 | 該插播不在自動偵測窗或被設成 `clean_swirls: false` | 在 `edit_plan.json` 加 `bumper_propainter`（保持 `clean_swirls: true`）或用 `solid_lama` (`mask_mode: "bright_and_warm"`) |
