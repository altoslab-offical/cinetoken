# HANDOFF — CineToken

## v5.4d（2026-12-22）：Astra 6.3 獨立五輪驗收防呆整合（交接必用）
- **`10767` + `18149` 已通過 `gpt-6.3-astra` 最終獨立簽核：`VERDICT: ACCEPT (SHIP)` / `BLOCKERS: NONE`**（已發布至 Release `v20261222-v5` 與手機對照頁）。
- 將 Astra 5 輪驗收揪出的所有實戰缺口直接固化進 `tools/vidclean` 硬閘門，確保接手方 `anti` 套用後達同樣品質：
  1. **`gates.verify_ocr_positive_control()`**：`gate_ocr()` 開跑前強制測合成字 `TEST 2026 HELLO`，防 Apple Vision 靜默回空 `[]` 誤判 PASS（`ocrmac` 吞錯問題）。
  2. **`delivery.verify_audio_exact()`**：比對 **完整 64 碼** ADTS 音軌 SHA-256（不再只比前 12 碼），不符直接 fail-closed。
  3. **`delivery.audit_temporal_seams()`**：自動抓邊界單幀跳變（`boundary_jump`）與 3 幀乒乓閃爍（`pingpong_flicker`），精準攔截 `f2439→2440`、`f2479→2480`、`f1480–1486`、`f2640–2642` 類事故。
  4. **`delivery.export_native_1to1_strip()`**：嚴格無縮放 **TRUE 1:1 原生裁切圖**（禁用 `cv2.resize`），報告同時記錄精確 `bytes / mib / decimal_mb`。
  5. **新 CLI 指令 `vidclean verify-delivery <src.mp4> <out.mp4> --plan <shots.json> --out-dir <qa_dir> --json`**：一鍵跑完上述全部硬閘門，任一失敗直接回傳 exit code `1`；`render_plan` 同步納入 `audio_exact` 與 `seam_audit`。
  6. 新增 [docs/VIDCLEAN_HANDOFF_SOP.md](docs/VIDCLEAN_HANDOFF_SOP.md) 頂部 **v5.4d Astra 6.3 防呆鐵律**、[docs/VIDCLEAN_V5_HELIUM_PLAYBOOK.md](docs/VIDCLEAN_V5_HELIUM_PLAYBOOK.md) 尾部實戰附錄與 `tests/test_astra_gates.py`。

## v1.8.1（2026-12-21）：vidclean v3.2 非破壞性 Patch Layer 與交接 SOP
- 針對交接開箱、修正效率與零漏檢畫質全面稽核，補齊 7 項真實缺口：
  1. `clean_bumper_entry_swirls` 接線進 `remove_center_bumpers` 與 `patch_layer._apply_bumper_shot`（預設自動清除，加 `max_area_px=95000` 人臉安全上限與 `touched_out` 記錄）。
  2. `patch_layer.py` 全 4 種模式統一支援 `roi_px / rois_px / roi_2d / rois_2d / box_2d`，並新增 `validate-plan` CLI 秒級預檢（擋下顛倒框、越界幀、缺參考幀、未知模式）。
  3. `render-patches` 新增 per-span `spec_hash` 增量快取與自動清理已刪 span（改動少數鏡頭只需 15–45 秒；`--force` 可強制全重算）。
  4. `audit-patches` 新增 `--extra-frames`、長片 `select=` 分批（每批 `<= 120` 幀防 `ARG_MAX`）、以及 0-token `suspicious_frames` 黃綠叢集預篩。
  5. `pipeline.py` 在 `--vlm agent` 模式自動跳過啟發式 `remove_inscene_props` 與二次 `touch_up` 保護 `base.mp4`；完整影片自動執行 `verify_fidelity` 並寫入 report（`format_report` 同步顯示）。
  6. `clean.doctor()` 改將 `ffmpeg_ready` 與 `sam2_ready` 納入 `ok` 判定（不再假綠燈）；`scripts/setup-vidclean.sh` 加入 preflight 檢查與結尾 import/CLI smoke test。
  7. 新增完整繁體中文交接手冊 [docs/VIDCLEAN_HANDOFF_SOP.md](docs/VIDCLEAN_HANDOFF_SOP.md)（5 分鐘開箱、7 大踩坑復盤、4 階段高速返工 SOP、`edit_plan.json` 範本、絕對品質紅線、30 秒排錯表），同步更新 `AGENTS.md` / `README.md` / `docs/AI_AGENT_GUIDE.md` / `mcp_server.py`。
- 實測對照基準（1080p 9m08s 複雜多浮水印影片）：`PSNR 17.82 dB → 46.05 dB`、`SSIM 0.6938 → 0.9860`、`max_bgr_drift -28.5 → 0.56`、4/4 `bt709/tv`。

## v1.5 對標頂級創作者（2026-12-09）
- **設計與結果**：`docs/UPGRADE_v1.5.md`。
- **新模組**：`bench.py`（+ `vision.swift`）、`focus.py`、`hype.py`、`beats.py`、`stills.py`（+ `cutout.swift`）、`bench_profiles/`。
- **新指令**：`ct bench`、`ct hype`、`ct panels`、`ct cutout`；MCP `ct_bench`、`ct_hype`；QA B1（只建議）。
- **render cache VERSION = seg-v6**：運鏡或渲染輸出改了就要再加版號（cam 字串不變時快取不會失效）。
- **驗證**：358 快速 + 8 慢速測試全過；四類樣片 14–16/17 達標（`../CINETOKEN_V15_SAMPLES/bench_scores.txt`）。
- **清理**：參考影片（177 MB）量完已刪，只留 profile 數字；Ray EP04 專案裡的 zz_ 測試檔與測試快取已刪。
- **未做**：沒有 push 到公開 repo（v1.4、v1.5 都等 Tommy 點頭）；韓漫／商品還沒用真素材剪過。
- **已知**：Ray 原本的腳本 TP 會到 +1.3 dBTP，靠 master 限幅；bench 的單支參考 profile 樣本薄。

## 狀態（2026-12-05，v0.2；V2 見下節）
- **v0.2 已完成。** brief 的模組大都做完了：learn-style、fetch、ingest、CineDSL v2、init-assets、fair-use guard、MCP、OTIO；學參考頻道的 `ct learn-style` 也有了。
- **測試：118 項全過**，包含真實 FFmpeg 的逐幀、逐樣本驗證和端對端流程。
- **Demo 成片**：`cinetoken-demo/renders/final.mp4`。片源是 Night of the Living Dead（1968，公有領域），2:28，52 鏡。
- **還沒發生的事**：
  - 專案不是 git repo，沒有 commit。
  - 沒有上傳 YouTube。

## V2：Stage3D 與 Dialogue Stem Weave（2026-12-05）
- **設計文件**：`docs/V2-STAGE3D-WEAVE.md`。
- **新模組**：
  - `stage3d/`：three.js 加無頭 Chrome，跑真 GPU。
  - `stems.py`：HTDemucs 分離台詞。
  - `critique.py`：`ct critique`，MCP 端是 `ct_critique`。
- **新規則**：
  - 台詞拍語法 `@film@tc~dur`。
  - 3D 圖卡用 `+` 疊在 2D 圖卡後面。
  - rig `cinemastix_3a_noir`。
  - Lint 新增 E301（台詞）、I310、W308、I311、W312。
- **新安裝的套件**：
  - three r170（MIT），已 vendor 進 repo。
  - demucs 4.0.1、torch 2.8、torchaudio 2.8。
  - htdemucs 權重，下載到 `~/.cache/torch/hub`。
- **測試片**：`cinetoken-3d-test/renders/test3d_45s.mp4`。critique 報告在 `renders/critique/`。
- **等 Tommy 確認「3A 感」之後**才套用到整支長片，目前還沒套。
- **測試**：`tests/test_stage3d_weave.py`，17 項。
- **測試順手修掉的 bug**：W312 原本只在片長超過 50 s 或已經有台詞拍時才檢查。

## Omni V4（2026-12-05）
- **計畫**：`docs/OMNI-V4-PLAN.md`，含架構、素材授權清單、M1–M5。下一步建議先做 M1 短影音。
- **已實作**
  - skill 總機 `skills/cinetoken-omni/`：每次只載入 1 個 mode 檔。
  - `mode:` meta 欄位與 `ct catalog mode`。
  - `fx_mg` 欄位別名。
- **cinetoken-director 已併入** `modes/01-cinema-essay.md`。
  - 舊的 symlink 已由 `install-agents.sh` 移除。
  - 舊檔移到 scratchpad，未刪除。
- **修掉的 bug**：片尾鏡頭的「底片條」會向片長之外取幀，導致 ffmpeg 失敗。現在把取幀時間夾在片長內，並補了測試。
- **完整版 V2**：`cinetoken-demo/edit_v2.cine`，輸出 `renders/final_v2.mp4`。
  - 上架資料在 `renders/yt/`。
  - 頻道是 FrameVault Recaps（UCORej5o…）。

## 品質關卡 + 產線優化（2026-12-05 晚）
- **已發布**：https://youtu.be/fPuU8h1cwAY（公開，FrameVault Recaps）。YouTube 版權檢查「未發現任何問題」。
  - 說明欄拿掉了 archive.org 連結：頻道沒做一次性驗證時，YouTube 不讓含外部連結的說明存檔。
  - **自訂縮圖沒套上**：程式填檔被 YouTube 忽略 3 次（上傳視窗 2 次、編輯頁 1 次）。[推論] 頻道還沒驗證，自訂縮圖要手動上傳。
- **完成的定義 = `ct qa` PASS**（`src/cinetoken/qa.py`，CLI `ct qa`，MCP `ct_qa`）
  - G0 lint；T1 母帶（幀數、-14 LUFS、TP ≤ -1、音畫等長）；依 mode 跑 critique；P1–P4 上架包（`publish.py`）。
  - Shorts 檢查 S1 首幀、S2 節奏、S3 長度與結尾（`critique.py`）；9:16 或 `mode: shortform-viral` 自動套用。
  - 上架包格式：`renders/yt/<stem>.md`（`## Title / Description / Tags / Thumbnail`）。
- **文件（給所有 agent）**：`skills/cinetoken-omni/QUALITY.md`（關卡、人眼檢查、產線、上架步驟）、`craft/long-form.md`、`craft/shorts.md`。
  - mode 01 的合理使用與挑鏡頭兩節搬到 `craft/long-form.md`，按需讀取。
- **速度與穩定性**（都有測試或實測）
  - critique 取幀改成先 seek 再解碼：同一支片 `ct qa` 從 4 分 49 秒降到 25 秒，逐像素比對 6 幀差異 0。
  - C4 量測改用 demucs `shifts=0`：之前每次跑結果差到 8 dB（隨機位移），現在兩次相同。
  - Stage3D 快取改成「共用程式 + 自己的 macro」雜湊：只改一個 3D 鏡頭函式時，只重渲用到它的片段。改共用程式或 whip 仍全部重渲。
  - 3D 亂數種子改用畫面內容，不再用列號。
  - 每個 edit 有自己的輸出檔：`short_01.cine` → `renders/short_01.final.mp4`，不會蓋掉長片。
- **測試**：快速測試 159 passed（新增 `tests/test_qa_gate.py` 10 個）。
- **第一支 Short**：`cinetoken-demo/short_01.cine` → `renders/short_01.final.mp4`（32 秒，1080x1920）。
  - 第一次 qa 抓到 3 個問題：兩鏡超過 3 秒、台詞到重擊晚 93 ms、C2 誤判（沒有靜幀 3D 鏡頭時不該 FAIL，已修）。修完 qa PASS，含重渲 51 秒。
  - **人眼檢查沒過**：`hook_title` 在底部 25%、`stamp` 在頂部 12%（Shorts 介面會蓋住）；3D 鏡頭在 9:16 是小螢幕浮在黑底。要靠 M1 safe_zone 與 9:16 版面修，還沒上傳。

## 全片講解 + Antigravity 交接（2026-12-05 深夜）
- **`ct draft`（`src/cinetoken/draft.py`）**：腳本 + 提示（`@時間`、`line:`、`chapter:`…）→ 整支 lint 乾淨的 `.cine`。
  - 實測：107 句、10 章的全片腳本 → 215 列、9:56 成片。冷啟動 1 分 51 秒（對齊 33 句台詞），之後重跑 1.7 秒（`look._words` 磁碟快取）。
  - 修掉：寫手指定的短台詞被丟掉（"Good shot." 0.8 秒；現在指定台詞下限 0.6 秒，自動台詞仍 1.8 秒）；`@` 動態提示接在動態鏡頭後（E302）；分段後片段超過 4.5 秒（E301）。
  - 已知取捨：同一部片時 E302 強制動靜交替，加上台詞後的收束鏡固定用靜幀，約 70% 是帶運鏡的靜幀。這是 `guard: strict` 的設計。
- **多旁白檔撞號（真 bug，已修，有測試）**：同資料夾有兩個旁白檔時，句子編號都從 s01 起，時間軸把兩邊的起訖混用，造成零長度鏡頭；而且新增旁白會讓舊的 edit 全部 E003。
  - 修法：`.cine` 檔頭 `vo: <旁白 id>`（`timeline.select_vo`）。編號撞號又沒寫 `vo:` → E002 並列出可選的檔。`ct draft` 會自動寫入。demo 的 `edit.cine`、`short_01.cine` 已補上 `vo: vo_harry_was_right`。
- **全片壓力測試（4 輪，loop 到 PASS）**：`cinetoken-demo/notld_full.cine` → `renders/notld_full.final.mp4`。
  - 規格：11:09，1080p24，56 個台詞段，10 章；`ct qa` 全部 PASS（T1、C1–C4、P1–P4）。
  - 資源：完整渲染加 QA 約 12–15 分鐘，最高記憶體 2–5.8 GB（16 GB 機器）。
  - demucs 連跑 8 段都維持在 1 GB，沒有洩漏。[未測] 30 分鐘版本。
  - 每一輪抓到並修掉的真 bug（都有測試）：
    1. 多旁白撞號（見上）。
    2. C1 有 60 秒片段聽不到原片：在原片沒台詞的段落，改回頭借前 15 分鐘的台詞（`callback line`）。
    3. C3 擊點晚到 215 ms：Whisper 的字尾偏晚，改用跟 C3 相同的 demucs 人聲包絡來切（`look.stem_word_end`）。
    4. C1 旁白占比 83%：`ct draft` 改成逐步收緊長度上限，直到 ≤ 78%。
    5. 人眼檢查才抓到的兩個：同一句台詞重複播 3 次（改用時間區間去重），以及開場跑進片尾字幕（新增 `--avoid` 片段範圍）。
  - 新指令：`ct chapters <edit>`，直接從時間軸產生說明欄的章節時間碼。
- **代理實測（交接是否可行）**：Antigravity 的 Gemini 4 全系列額度用完（429 Individual quota，約 2026-12-08 中午重置），改派一個沒看過對話的 Claude Sonnet 5.5，只給 `docs/ANTIGRAVITY.md`。
  - 結果：它自己選論點，做出 11:58 的全片講解（`cinetoken-agtest/renders/walkthrough.final.mp4`）；`ct qa` PASS，我另外重跑驗證也 PASS，沒有越權改檔。
  - 它寫的 `ISSUES.md` 抓到 5 個問題，都已修好並補上測試：
    1. 改提示要整段重配音 → `refresh_cues` 改從腳本讀提示。
    2. 字幕用了 ASR 聽錯的字 → 字幕改用提示原文，差太多就留註記。
    3. C2「0 個量測也 PASS」的措辭 → 改成明寫「未量測」。
    4. 縮圖不能加字 → 新增 `ct thumb`。
    5. 指南缺實測時間 → 已補上。
  - 測試環境：`cinetoken-agtest/` 是 git 測試資料夾，`.claude/settings.local.json` 只對這個資料夾放行 ct/ffmpeg 等指令。
  - [未測] 真正的 Antigravity 跑完整流程：等額度重置。headless 時要先放行工具；路徑含中文時，讀檔的放行規則可能比對不到。
- **W308 放寬**：台詞後面直接接章節卡（作為該章收尾）不再警告。
- **標題 SEO（P1）**：長片要 `## Keyword`，且要出現在標題前 45 字元內；`## Title variants` 放 A/B 測試的另外 2 個標題，只認 `-` 開頭的列。規則在 `craft/packaging.md`。
  - 已發布影片的上架包補了 Keyword 與 2 個替代標題；**線上標題沒改**，要改或開 A/B 測試需要 Tommy 點頭。
- **給 Antigravity 的指南**：`docs/ANTIGRAVITY.md`（步驟 0–10，每步有指令與完成條件）。`AGENTS.md` 範本也指向它。
- **測試**：快速測試 164 passed。

## 第二支上架：全片講解（2026-12-06）

- 檔案 `cinetoken-demo/renders/notld_full.final.mp4`（11:09，1.33 GB，ct qa PASS），影片 https://youtu.be/3XLXwcUsh44 ，2026-12-06 已**公開**；Studio 著作權檢查「未發現任何問題」。
- 標題／說明（含 11 個章節時間碼）／標記照 `renders/yt/notld_full.md`；非兒童專屬；AI 揭露選「否」（四種情況都不符；合成旁白已寫在說明欄）。
- **自訂縮圖被擋：頻道要先完成電話驗證**（YouTube 規定，只能由擁有者本人做）。驗證後到 Studio 上傳 `renders/yt/notld_full_thumb.jpg`。
- 大檔上傳方式：Chrome 擴充的 file_upload 上限 10 MB。改用本機中繼：一個只回傳兩個指定檔案的 127.0.0.1 小 server，
  Studio 頁面用「點擊開啟的彈出視窗」載入它，彈出頁把 File 用 postMessage 傳回 Studio（只收 127.0.0.1:8765 來源），
  再用 DataTransfer 塞進上傳框。直接 fetch localhost 會被 Studio 的 CSP 擋。腳本：session scratchpad 的 serve.py；現已產品化為 `ct relay`。

## v1.4 升級（2026-12-09）：放寬風格、擴充特效、省 token、省記憶體

計畫與決策：`docs/UPGRADE_v1.4.md`。Tommy 的四個選擇：
- QA 只讓硬傷擋上傳，風格只給建議。
- 先做 Ray。
- 商品片做美國 Amazon／TikTok Shop，素材用官方圖片。
- 特效全部自己寫或用開源授權素材。

**本次做的（都有測試，`tests/test_v14_upgrade.py`）**
- **QA 分兩層**
  - 風格類檢查（G1、N1、C1–C3、R1–R3、S1–S2）未通過時只顯示 `ADVISE`，並給一個 `style x/y` 分數。
  - 硬傷才判 FAIL。新增 D1：把 W114、W116、W117 從原本的 G1 移出來，改列為硬傷。
  - `ct stage` 只認硬傷的判定。
- **單機只跑一個重工作**（`jobs.heavy`）
  - render、qa、ingest 一次只能跑一個，其他的排隊等。
  - 同時開的 worker 數依剩餘記憶體決定（`jobs.workers`），並降低程序優先權。
  - 可用 `CINETOKEN_JOBS` 和 `CINETOKEN_WORKERS` 調整。
- **`ct review <video>`／`ct_review`**
  - 任何影片都能看，產出一段文字摘要加一張小於 1 MB 的聯絡表。
  - ANTIGRAVITY.md 規則 7：不准把媒體檔讀進對話。
- **時間特效**（`timefx.py`）
  - `ramp_spike`、`ramp_slowmo`、`ramp_rush`：平均速度維持 1，所以用掉的原片秒數不變。
  - `freeze_2s`、`freeze_end`。
- **調色修飾**
  - `rgb_split`、`vhs`、`bw`、`pop_color`，在調色之後才套用。
- **轉場 8 種**
  - `slide_up`、`zoom_spin`、`pixelize`、`ripple`、`circle_open`、`shake_flash`、`blink_white`、`film_roll`。
- **動態圖卡 7 種**
  - `emoji_pop`、`word_pop`、`meme_caption`、`censor_bar`、`arrow_point`、`progress_bar`、`sub_button`。
- **音效 13 種**（自己合成，CC0）
  - `bleep`、`airhorn`、`cash_register`、`slide_whistle_up`／`slide_whistle_down`、`dun_dun`、`error_buzz`、`level_up`、`coin`、`notif_ping`、`heartbeat`、`typing`、`swish_up`。
- **N1 多樣性**
  - 每個頻道的歷史紀錄存在 `~/.cinetoken/history/<channel>.json`。
  - 這支片和前 3 支重複超過 60% 時給建議，並列出還沒用過的選項。
- **給 Antigravity 的效果菜單**
  - `modes/03-variety-streamer.md` 新增「依段落選」的效果菜單，是建議，不是規定。

**實測結果**
- 全套測試 308 passed。
- 新效果在 Dune 2 素材上實際算圖、看過畫面：ramp、freeze、bw（彩度量測接近 0）、8 種轉場、7 種圖卡都正常。
- `ct review` 處理一支 39 MB 的 Ray Short：輸出 6 行文字加一張 92 KB 的圖，耗時 2.7 秒。
- 一支 Short 算圖時的記憶體峰值：從 1.57 GB 降到 1.24 GB（剩餘 4.1 GB 時開 4 個 worker）。
- 跨程序排隊實測可用：第二個 render 等了 3.2 秒，等第一個做完才開始。

**順手發現（還沒修，屬於 Ray 自己的腳本，不是 ct 的問題）**
- `CIC_EP26_StreamerU_Thought_Ray_Was_15_v5.mp4` 響度 -10 LUFS、true peak +1.3 dBTP，已經爆音。

**還沒做**
- 電影：LUT 組、底片顆粒、漏光。
- 韓漫：切格、垂直捲動運鏡。
- 商品片：去背、價格標籤、評分星星、比較表。
- 9:16 臉部鏡頭分割版面。
- 跟著節拍剪。

## 品質穩定系統（2026-12-09，v1.3.0）

起因：Tommy 在 Antigravity「電影解說」session 43 批訊息裡反覆抓同類問題（PPT 感 6 次、你沒自己看 5 次、字幕 4 次…）。
根因已查證：核准的 `dune2_shade_on_v5` 從沒被定成標準；之後的完整版由 `shade_on_v5_builder.py` 依「片段可用性」配畫面、
運鏡 6 種／轉場 5 種依序輪播，三部完整版各重複用了 178–250 秒畫面。決策與理由：`docs/QUALITY_SYSTEM.md`（/grill-me 八題）。

做了什麼（全部有測試，`tests/test_quality_system.py`）：
- 收下 Antigravity 的 22 檔引擎修改（f404db7，原樣），再修：限幅器固定 -3.6 dBFS → 從 -1.7 起、只依 AAC 實測過衝往下調（`audio.master`）。
- `ct gold <cut> --name X` 把核准片量成帶寬，寫到 `~/.cinetoken/profiles/X.json`；`gold: X` 表頭 → `ct qa` G1。
  已建 `shade_on`（來自 dune2_shade_on_v5）。金樣片本身旁白 92%、單段旁白 60 s，違反家規，所以帶寬上限被家規封頂（≤80%、≤30 s）。
- QA 新閘：V1 閃幀（logo 色板／少於 7 幀的碎鏡；特效轉場、品牌片頭等非電影素材、字卡進場不算），C5 燒錄字幕壓臉（每句取樣＋臉偵測）。
- Lint 新警告：W114 運鏡／轉場固定循環、W116 同段畫面重用、W117 旁白壓到電影台詞；W113 提示改成「依段落選」，不再叫人輪播。
- C3 不再讓沒有台詞段的 9:16 預告式 Short 失敗。
- `ct stage` 只收 QA PASS 且報告比影片新的影片，寫 `<video>.qa.json`；兩支上傳腳本（`cinetoken-interstellar/scripts/yt_api_upload.py`、
  `~/gta6-shorts/scripts/studio_batch_uploader.py`）沒有 sidecar 就拒絕；`yt_api_upload.py` 預設改 private。原檔備份在 session scratchpad。
- `docs/ANTIGRAVITY.md` 1.3：規則 1/2/5/6 改寫（YT 片源允許、引擎需求寫 `docs/REQUESTS.md`、只能 `ct stage` 進上傳夾）＋品質系統 7 條。

實測（OBSERVED）：dune2_v5_full 跑完整 `ct qa`：G1 FAIL（ASL、旁白 88%、轉場比、重用 178 s）、C5 FAIL（3 句壓臉）、V1 PASS；
注入 3 幀橘色板到真實 Short → V1 抓到；5 支真實成片 V1 無誤報。全套 255 passed（含慢測 8）。

影響（要讓 Tommy 知道）：目前 READY 夾裡的影片都沒有 sidecar，Ray 與 Shade On 的排程上傳會全部被擋，直到重剪並 PASS。

公開版（2026-12-09，Tommy 同意）：快照 commit 5d36f57（noreply 作者）推到 main，tag v1.3.0，
下載 https://github.com/altoslab-offical/cinetoken/releases/download/v1.3.0/cinetoken-1.3.0-windows.zip 。
推之前掃過 email／頻道 ID／金鑰：SKILL.md 裡 Antigravity 加的舊 Shade On 流程（含頻道 ID、叫人用 builder）已改成指向品質系統，本機也一起改了。

未做：Ray／健身的 60 秒金樣片（等 Antigravity 剪、Tommy 核准）；Ray 目前用 `~/gta6-shorts` 自己的腳本，還沒改用 `ct`。

## Windows 版（2026-12-06，v1.2.0）

Tommy 要「讓 Windows 也能用」。打包結果：`dist/cinetoken-1.2.0-windows.zip`，內容是 `git archive` 匯出的 v1.2.0，加上
`uv.lock`；使用者雙擊 `install-windows.cmd` 安裝，說明見 `docs/WINDOWS.md`。

**公開發布（2026-12-06，Tommy 指定公開）**：repo https://github.com/altoslab-offical/cinetoken ，
下載 https://github.com/altoslab-offical/cinetoken/releases/download/v1.2.0/cinetoken-1.2.0-windows.zip 。
推上去的是單一 commit 的快照，作者 email 是 GitHub noreply，不帶本機歷史，因為本機 commit 的作者欄位有私人 Gmail。
本機 repo 沒有設定 remote；之後要更新，用同樣做法推快照，不要直接 `git push` 本機的歷史。

**改了什麼，以及為什麼**
- 人臉偵測改成可替換：Mac 用 Apple Vision，其他平台用 OpenCV YuNet（`faces_cv.py`）。模型由 `ct setup` 下載，0.23 MB，MIT 授權。
  OpenCV 5 已經不附 Haar cascade，所以沒有免下載的選項。`CINETOKEN_FACES=vision|opencv` 可以強制指定其中一個。
- Windows 預設用 ANSI code page 讀寫檔案，所以 `ct` 會用 `-P -X utf8` 重新啟動自己一次。
  `-P` 防止專案資料夾裡的同名 .py 被當成模組載入，安全審查提出，已實測擋住。
- `.mcp.json` 在 Windows 指向 `ct.exe`。hard link 失敗時改成複製檔案（exFAT、網路磁碟）。
  縮圖表在 Windows 用 Consolas，圖卡的窄體字補上 Bahnschrift。
- 新增 `uv.lock`。stems 的套件版本鎖在實測過的 torch／torchaudio 2.8、demucs 4.0.x，因為 torchaudio 2.9 以後拿掉了 I/O backend。
- 縮圖文字現在避開所有人臉，不只最大那張：置中會蓋到臉時，改放上方或下方。之前候選 2 的 Tom 被字蓋住，已修好。
- mg 的快取 key 加入 BASE_CSS。之前改 CSS 不會讓舊的圖卡重新渲染，這是潛在 bug；已比對過，Mac 上圖卡版面完全相同。

**驗證**
- 快速測試 188 passed、慢速測試 8 passed（Mac）。
- 對照 `uv.lock` 逐套件檢查：每個依賴在 win_amd64 / cp312 都有 wheel，只有 demucs 是純 Python sdist。
- OpenCV 和 Vision 對照：341 張畫格裡，兩邊都偵測到人臉的有 200 張，主臉中心差的中位數是 1.2%。
- [實測] GitHub Actions windows-latest：uv sync、FFmpeg、Chrome、ct setup 都成功；測試 195 passed、1 skipped（e2e 需要 macOS `say` 產生測試語音）。
- [未測] 一般使用者的 Windows 電腦，從雙擊 install-windows.cmd 開始跑完整流程（含模型下載與 winget）。
  推不推、用公開還是私人 repo，由 Tommy 決定。

## 剪片工具打磨（2026-12-06，v1.0.0 → v1.0.1 之後的 commit）

**版本**：tag `v1.0.0`、`v1.0.1`；Antigravity 交接 spec 是 `docs/ANTIGRAVITY.md` 1.1（§11 上架），對應 tag `v1.1.0`。快速測試 184 passed、1 skipped。

| 新功能 | 指令 / 位置 | 為什麼 |
|---|---|---|
| 大檔上傳中繼 | `ct relay`（`relay.py`） | Chrome 擴充 10 MB 上限、Studio CSP 擋 localhost。路徑帶隨機 token，並檢查 Host（防 DNS rebinding），每個檔被取一次就關 |
| L1 長度關卡 | `qa.py` | 長片未滿 10:00 直接 FAIL |
| R1–R4 留存關卡 | `retention.py`，接在 critique | 35 秒內要打斷、60 秒內要有冷開場；章節卡間隔 ≤ 180 秒；靜止停留 ≤ 8 秒（凍結 ≤ 3 秒）；靜音 ≥ 1.5 秒算死空 |
| 分章配樂 | `score:` 標頭、`music:` 提示、自動弧線；`audio.score_bed` | 換章交叉淡化 2.5 秒，各段響度都拉到 -16 LUFS。新增 4 種音樂床 |
| 片尾畫面 | `end_screen` 圖卡、`draft --end-screen 12` | 留給 YouTube 結束畫面元素；C1 不把它算進去 |
| 字幕 | `ct captions` → `renders/yt/<stem>.en.srt` | 時間取自時間軸。合成旁白沒有逐字時間，依字長估計；燒進畫面的台詞跳過 |
| 縮圖候選 | `ct thumb --pick`（`thumbpick.py`、`faces.swift`） | 只從片中實際出現的畫面挑 3 張，彼此 ≥ 30 秒；用 macOS Vision 人臉與 capture quality 評分；字放在臉的另一側 |
| 腳本預檢 | `ct script-check --min 10` | 配音前就能抓長度不足（171 wpm × 1/0.786 + 12 秒）、冷開場太長、台詞不在逐字稿、AI 腔 |
| 長片切 Shorts | `ct draft --range s38-s47 --aspect 9:16` | 直式依人臉重構圖（`reframe.py`，3:4 視窗，結果快取）；Short 結尾的 loop 點不套 C3/W308 |

**實測**：
- `notld_v2`（11:21）全部關卡 PASS，從快取重渲 136 秒。
- `short_cellar`（37.6 秒）PASS，21 個鏡頭裡 16 個重新對準人臉，肉眼確認 Harry 在畫面中央。
- notld_full 的腳本 script-check 結果是 PASS 加 4 個警告，預估 11:20。

**風險與未做**：
- 縮圖文字只避開最大的那張臉，旁邊第二張臉可能被蓋到，spec 要求 agent 看過三張候選。
- Vision 的品質分數每次跑略有差異，候選排名可能會變。
- relay 測試在 venv Python 會被 macOS 防火牆彈窗擋住，所以測試會跳過並說明原因；已改用系統 Python 驗證過。
- 2026-12-06 Tommy 同意後，已把 `notld_full.en.srt`（136 段，最後一段結束在 11:09）以「英文」軌上傳到 3XLXwcUsh44 並發布；YouTube 自動產生的英文（美國）軌仍在。
- 已上架影片還沒有自訂縮圖（要先完成電話驗證）。修改公開影片前要先問 Tommy。
- Antigravity 還沒有實際跑過一次（配額）。

## 全域註冊（2026-12-05 已執行 install-agents.sh --yes）
- **[實測] Claude Code**：MCP `cinetoken` 是 user scope，狀態 Connected；5 個 skill 已 symlink 到 `~/.claude/skills`，新 session 會列出來。
- **[實測] Antigravity**：`~/.gemini/antigravity/mcp_config.json` 已加入 `cinetoken`，原檔備份在 `.bak.<時間戳>`；skills 已 symlink 到 `~/.agents/skills`。
- **[未測] Antigravity 實際載入**：需要重開 Antigravity 確認。

## 新模組（src/cinetoken）
| 模組 | 職責 |
|---|---|
| `look.py` | `look` 縮圖表 + 對白；`find`；`quote_cut` 用 Whisper 逐字時間戳切出精準引用 |
| `voice.py` | Kokoro-82M 逐句合成；邊界已知，寫 `.align.json`，ingest 直接讀，跳過轉錄 |
| `fetch.py` | Internet Archive / Wikimedia Commons / NASA，只收 PD/CC0，並寫 `.rights.toon` |
| `mg.py` | 11 種 HTML/CSS 圖卡，Playwright 逐幀 seek，非動畫區段用 hard link |
| `fx.py` | numpy 轉場（9 種），以剪點為中心 |
| `parallax.py` | Depth-Anything V2 ONNX，cv2 remap 做 2.5D 視差 |
| `synth.py` / `assets.py` | 程式合成音效與音樂床（CC0）、峰值/起音錨點、shuffle-bag、`import-pack` |
| `otio_export.py` | V1/V2/A1–A4；靜止幀轉 FreezeFrame；運鏡、調色記在 metadata |
| `learn_style.py` | 從參考片量測場景、語速、音樂電平、調色，產出 `.rig.toon` |
| `mcp_server.py` | 10 個工具，mcp 2.x 的 `MCPServer`，stdio，log 全走 stderr |
| `setup.py` | `ct setup`（下載模型、建資產庫、doctor）、`ct init`（專案骨架） |

## 這次的決定
- **長句可切成多鏡**：新增 `s07:1/2` 子句錨點，切點吸附到 ±0.6 秒內最安靜的 10 ms，句子音訊保持連續。沒有這個，片的節奏無法達到 hook 的要求。
- **分割畫面每側各自帶選項**：寫成 `a|still+b`。舊寫法 `a+b|still` 現在會把 `|still` 套到 b。
- **原片引用改用 `ct quote` 找切點**：`ct find` 的時間只到段落層級，實測會偏 0.5–4 秒，「Good shot」甚至抓成別句。
- **E302（同片動態鏡頭不得相鄰）是強制規則**：所以 demo 交錯使用靜止幀、視差和分析圖卡。
- **brief 的拼法盡量收**（`title_impact`、`hl_paper`、`fade_film_burn`……）。沒有誠實對應的（`amb_city`、`chart_line`）給 E001 加建議，不硬猜。
- **SFX「防偵測微隨機」只做成正常的音效變化**：沒有任何 Content ID 規避功能，skill 和 AGENTS.md 都明文禁止。

## 這次修掉的真 bug（都有測試）
- **色彩偏移 4–5/255**：輸出經過 RGB 調色兩次往返，swscale 預設捨入會累積誤差。修法是加 `accurate_rnd+full_chroma_int`，誤差降到 ±1。
- **`luma_fade` 遮罩方向寫反**：暗部在第一幀就整片切換。
- **parallax 的 `cv2.remap` 型別錯誤**：float64 map 要轉成 float32。
- **逐幀測試的編碼方式失效**：舊的 YUV 編碼在 RGB 管線裡會被截斷，改用 RGB 安全的值。

## 驗證狀態
- **[實測] 鏡頭數與節奏**：用 learn-style 反推 demo 片，偵測到 52/52 鏡，ASL 2.86 vs 2.9 秒，音樂電平 −17.6 vs −18 dB。
- **[實測] 原片引用**：成片音軌經 Whisper 回聽，3 段引用逐字正確，34 句旁白完整，子句切點聽不出接縫。
- **[實測] OTIO**：V1 長度 3564 幀，與成片相同。
- **[實測] MCP**：用真的 stdio client 跑過，10 個工具都在；`ct_look` 回傳圖片；`ct_patch` 遇到錯誤的列會拒寫。
- **[實測] 預覽渲染速度**：148 秒的片首次預覽 57 秒；改幾鏡後重渲 6–17 秒。
- **[推論] learn-style 的調色數值只能當起點**：片源本身的光線影響比頻道調色大。
- **[未測]**
  - Antigravity 實際載入 skills 的路徑。腳本假設是 `~/.agents/skills`，依據是該資料夾已存在、內含共用 skills。
  - 真人錄音旁白。
  - 超過 10 分鐘的長片記憶體用量（9:56 的全片測試見上節）。

## 下一步
- 用真人錄音重做 demo 旁白，YPP 最關鍵的一步。
- 頻道品牌：現名 FrameVault Recaps 違反 brand-namer 規則（`-Vault`、`Recaps`），建議跑 brand-namer-us。
- 9:16 Shorts：已做人臉重構圖並實測（見「剪片工具打磨」）。待決定：是否上架 short_cellar / notld_v2。
- planned 代號：`rack_focus`、`freeze_2s`、`ramp_spike`、`depth_title`、`char_web`。
