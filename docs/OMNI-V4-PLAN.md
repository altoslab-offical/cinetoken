# CineToken Omni (V4) 工程落地報告

日期：2026-12-05。
- **已完成**：Hub 路由、mode 中繼欄位、Antigravity 註冊。
- **其餘**：都是規劃，照下面的 M1–M5 順序做。

## 0. 結論先講

- **地基不重寫**：DSL → Timeline → 片段圖 → mux 這條管線已經是共用核心。Stage3D、圖卡、音訊 DSP、critique 都掛在上面。
- **新增方式**：6 種片型各自是一個「mode 插件」，只加三樣東西：
  - lint 規則；
  - critique 檢查；
  - catalog 代號。
- **不改的部分**：時間軸和渲染器。這樣模式之間不會互相污染。
- **YPP 和效益**：從每支長片衍生 2–3 支 Shorts（M1），投報率最高。
  - 同一份素材、同一份旁白、同一個快取，邊際成本約等於一次 9:16 重渲。
  - 這件事應該排在綜藝、電競之前做。

## 1. 架構：一個核心，六個 mode 插件

```
            .cine (CineDSL, TOON)              mode: <x>  ← 決定載入哪組規則
                  │
     dsl.parse ── catalog (cam/cut/mg/sfx/rig/mode，標 ok / part / plan)
                  │
     timeline.compile（音訊即時鐘，絕對幀格）
                  │
     lint = 共用規則 + MODE_RULES[mode]          critique = 共用 + MODE_CHECKS[mode]
                  │
     render 片段圖
       ├─ 2D: ffmpeg pipe + numpy 轉場 + Playwright 圖卡（HyperFrames 式逐幀 seek）
       ├─ 3D: Stage3D（three.js / WebGL，headless Chrome，真 GPU）
       ├─ 音訊: VO 鏈、HTDemucs 台詞分離、SFX 峰值對齊、-14 LUFS 母帶
       └─（M4）光流補幀 RIFE / minterpolate；（M5）生成後端 adapter、超分佇列
                  │
     mux（concat -c copy，只重渲改過的片段）
```

### 插件邊界

每個 mode 只能新增下面這些東西：
- `catalog` 代號；
- `lint` 規則：寫在 `rules/<mode>.py`，以 `MODE_RULES` 註冊；
- `critique` 檢查；
- render 端的效果：新的 cam、cut、mg、fx 函式。

規則：
- **不准改**時間軸語意。
- **不准在**共用規則裡加 `if mode == ...`。
- **測試**：每個 mode 要有一組自己的快速測試。

## 2. 省 Token 路由（已完成）

```
skills/cinetoken-omni/
├── SKILL.md   77 行：路由表、工具表、共用 DSL 文法、共用規則
└── modes/
    ├── 01-cinema-essay.md      ready（原 cinetoken-director 全部內容）
    ├── 02-ai-gen-studio.md     planned
    ├── 03-variety-streamer.md  planned
    ├── 04-highlight-edit.md    planned
    ├── 05-shortform-viral.md   partial（9:16 可用；S4 安全區檢查與 9:16 版面已完成；逐詞字幕、循環未做）
    └── 06-explainer-vlog.md    planned
```

- **剪一支片的固定成本**：
  - Hub 約 1.2k token；
  - 一個 mode 檔：電影 mode 約 2.5k，其他都在 0.5k 以下；
  - 再加 `manifest.toon` 一次。
- **建議改法**：01 檔內容最多，可以再把「挑鏡頭」和「合理使用」拆成按需讀的附錄，把 01 壓到約 1.2k。屬於 [推論]，還沒量。
- **已實作**：
  - `mode:` 已是正式中繼欄位。
  - `ct catalog mode` 會列出每個模式的狀態。
  - 選到未完成的模式時 lint 給 W199，不會假裝已經做好。
- **已實測**：
  - Claude Code 的 `~/.claude/skills` 和 Antigravity 的 `~/.agents/skills` 都已 symlink 到 `cinetoken-omni`，MCP 已註冊。
  - 舊的 `cinetoken-director` 連結已移除，內容搬到 `modes/01-cinema-essay.md`，避免兩個 skill 搶觸發。

## 3. 免費可商用素材擴充包（`ct init-assets --omni`，M1 做）

只收授權寫在官方頁面上的來源；下載時把 license 寫進 sidecar。

| 類別 | 來源 | 授權 | 狀態 |
|---|---|---|---|
| 綜藝音效（彈簧、叮、摔、鼓點、唱盤刮擦、玻璃碎） | 程式合成（現有 `synth.py` 擴充）＋ Freesound 只篩 CC0 | CC0 | 合成可直接做；Freesound 需要使用者自己的 API key |
| 電競重低音、破風 | 程式合成（sub drop、noise whoosh 已有） | CC0（自產） | 可直接做 |
| 英文標題字體 | Anton、Bebas Neue、Oswald（Google Fonts） | SIL OFL 1.1 | [已知] 可商用、可嵌入影片 |
| 等寬字體 | JetBrains Mono | OFL 1.1 | [已知] |
| 中日韓字體 | 思源黑體 / 思源宋體（Noto Sans/Serif CJK） | OFL 1.1 | [已知] |
| 中文綜藝字體 | 站酷快樂體、站酷高端黑等 | 站酷自訂免費商用授權 | [需逐一確認] 每款條款不同，下載前讀授權頁 |

**不收的來源**：Sonniss GDC 包、YouTube 音效庫。前者授權不是 CC0，後者的條款不允許再散布，所以不放進自動下載。

## 4. 里程碑

先後順序依「對 YPP 的投報 ÷ 工程量」排，和 spec 原始順序稍有不同，理由寫在每列。

| M | 內容 | 驗收 | 理由 |
|---|---|---|---|
| **M1 短影音** | `safe_zone` 守門（lint E + critique 文字框碰撞）、逐詞字幕 4 種皮膚（VO 本來就有逐字時間）、`loop_bridge`、第 0 幀檢查、`ct shorts <edit> --n 3`（從長片自動挑「台詞 → 收束」段落，輸出 3 支 9:16）、`init-assets --omni` | 3 支 Shorts 通過 S1–S3；每支 < 2 分鐘渲染 | 每支長片多 2–3 次曝光，幾乎零新素材成本 |
| ↳ M1 進度（2026-12-05） | 已完成：S1–S4 critique（S4 量實際文字框）、所有 mg 的 9:16 版面、Stage3D 直式填滿、`ct qa`。未做：`safe_zone` meta（改由 S4 檢查取代）、逐詞字幕、`loop_bridge`、`ct shorts` 自動挑段、`init-assets --omni` | short_01 qa PASS | — |
| **M2 電影變色龍** | 7 種 genre rig（調色、轉場、SFX 組）；25 種轉場補齊（`occlusion_wipe`、`neg_flash`、`flashlight`、`datamosh`、`microfiche`） | 每個 genre 一支 30 秒樣片過 critique | 長片主力，直接提升品質 |
| **M3 實況綜藝** | `ingest --mode stream` 高能雷達、facecam 偵測與雙區分割、`replay_3x`、`fz_comic`、`vz_sub` | 1 小時 VOD 在 5 分鐘內產出 hype 排名；1 支 9:16 精華 | 要有權利來源（自己的直播或授權） |
| **M4 電競變速** | beat 偵測、`vel_ramp` 光流補幀、`bass_shake_rgb`、`hud_zoom` | 慢動作段沒有重複幀（critique H1） | 依賴 RIFE / ncnn 安裝 |
| **M5 AI 自產自剪** | 生成後端 adapter、`glitch_trim`、只送用到的區間去超分 | 剃掉的尾段可驗證，超分只處理用到的幀 | 依賴外部 API 和費用，最後做 |

## 5. 誠實的限制

- **重複使用內容（reused content）**：YPP 審的是整個頻道。同一部公有領域片做多支 Shorts 沒問題，但每支都要有自己的論點或觀點，不能只是剪片。
- **合成旁白**：Kokoro 是最弱的一環。用自己的聲音錄同一份腳本，`ct ingest` 會自動對齊，這是 YPP 最強的訊號。
- **實況、電競素材**：只能用自己的或已授權的。工具不做任何 Content ID 規避。
- **繁重環節**：每種 mode 的重活（facecam 偵測、光流、超分）都要另外裝模型。M3–M5 開工前會先列出要裝什麼、多大、什麼授權。
