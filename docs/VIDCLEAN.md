# 素材清理（vidclean）

> `ct clean` removes burned-in overlays from footage. Use it only on footage you own or are licensed to edit.
> 只能用在自己擁有或有權編輯的素材。

給 AI 用的剪輯編譯器 + **內建 `vidclean` V5.4d 無痕去浮水印引擎（`ct clean` / `vidclean`）**：
- **V5.4d 預設主線（品質優先、Zero-API）**：`bash scripts/run-vidclean-v5.sh <in.mp4> <out.mp4> _work/job [--plan <shots.json>]`（全無損 `FFV1 bgr0` 中繼 + `vidclean.v4.io` 色彩精確 pipe + 單次 `libx264 CRF 16` 封裝 + 單 GPU 鎖）→ 交貨前必跑 **`tools/vidclean/.venv/bin/vidclean verify-delivery <src.mp4> <out.mp4> --plan <shots.json> --out-dir <qa_dir> --ocr-step 3 --json`**（完整 64 碼 ADTS 音軌 SHA-256、Apple Vision OCR 正控制、邊界跳變／3 幀乒乓閃爍偵測、零縮放 TRUE 1:1 裁切圖，任一失敗直接 exit `1`）。
- **v3.4 增量局部修補（複雜多浮水印）**：`vidclean localize` 單次 360p@30fps 預先定位 → `validate-plan` 秒級預檢 → 非破壞性 `CRF 10` disjoint patch chunks（支援 `planar_biharmonic`、`aligned_plate`、`floating_unblend`、`face_donor` 與高解析 stride-1 `floating_sweep`，`spec_hash` 增量快取）→ 1:1 原解析度 `BEFORE | AFTER` 審核 + 30fps `scan-leaks` → 單次封裝。
- **選配無人值守 API 模式**：設定 `GEMINI_API_KEY` 後可加 `--vlm on` 全自動 CLI 執行。

- **去浮水印交接細部手冊**：[docs/VIDCLEAN_HANDOFF_SOP.md](VIDCLEAN_HANDOFF_SOP.md)｜**逐幀修片長手冊**：[docs/VIDCLEAN_V5_HELIUM_PLAYBOOK.md](VIDCLEAN_V5_HELIUM_PLAYBOOK.md)

## 安裝

```bash
# 2. 無痕級去浮水印引擎（獨立 venv，避免衝突主環境 torch 版本）
bash scripts/setup-vidclean.sh
.venv/bin/ct clean --doctor                               # 確認 ok: True（ProPainter + LaMa 就緒）
```

## 去浮水印（v3.2 非破壞性四階段工作流，零 API、零畫質劣化）

> 完整開箱驗收、7 大踩坑復盤與秒級返工 SOP 見 **[docs/VIDCLEAN_HANDOFF_SOP.md](VIDCLEAN_HANDOFF_SOP.md)**。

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
> 完整細節見 [AGENTS.md](../AGENTS.md) 與 [docs/AI_AGENT_GUIDE.md](AI_AGENT_GUIDE.md)。

- **全無痕時序修補（零閃爍）**：頂角靜態橫幅走 **LaMa 關鍵幀 + DIS 光流 / 線性內插 + EMA**（`<0.85×` 閃爍比）；所有 `quality=invisible` 移動浮水印（含 `alpha < 0.45` 半透明）一律走 **自適應步距 ProPainter + 雙向 DIS 光流內插** 與 L/R 鏡像對稱 `convexHull` 修邊，徹底消滅 2D 抖動與舊幀誤貼。
- **週期動畫轉場與開場黃點（`vidclean/bumper.py`）**：FFmpeg 2fps 週期偵測精準鎖定重複轉場（濾掉牆面招牌誤報），跨次一致性投票同步遮除開場彈跳黃點與變形波紋碎片，再以 15fps 由外向內漸進式 ProPainter（`<= 18` 幀/段）清除。
- **場景內品牌道具自動清除（`vidclean/prop_clean.py`）**：FFmpeg 切鏡 + `OCR(1280)` + 三錨點嚴格芒果徽章偵測 + 鏡頭內雙向追蹤（手遮粉門也能定位）；macOS 透過 **Apple Vision 人像分割**（其他系統自動退回 `torchvision` LRASPP）保護人頭/髮絲/手指，胸口小徽章走衣物獨立追蹤僅保護人臉框，背景道具扣完整人像。
- **嚴格零漏檢發布關卡（`verify.py`）**：必須同時滿足 `ffprobe.ok`、逐幀頂角 `corner_hits == 0`、`brand_hits == 0`、`icon_hits == 0`、`logo_dropouts == 0`、`flicker_pass == true`（平均閃爍 `<= 1.15×`、單幀跳變 `<= 2.2×`）、`residual_pass == true`，並親自檢查 `<out>_verify.jpg` 與 `<out>_flicker_strip.jpg`。
