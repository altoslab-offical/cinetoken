# CineToken V2：Stage3D 與 Dialogue Stem Weave

狀態：2026-12-05 已實作，45 秒測試片待 Tommy 確認。整支長片尚未套用。

## 1. 舊版問題：2D 縮放與「原片音軌全砍光」出在哪

| 位置 | 做法 | 問題 |
|---|---|---|
| `camera.py:96-103` | 整幀做 scale/crop 縮放，dutch 也只是整幀旋轉 | 畫面內沒有視差，看起來像 PPT |
| `render.py:166-220` | fill-crop、matte、grade 都在 2D 平面 | 沒有景深，也沒有 Z 軸 |
| `parallax.py` | Depth-Anything 加 cv2 remap，做 2.5D 位移 | 只有一層深度貼圖：邊緣會拉絲，鏡頭不能真的穿過空間 |
| `lint.py:29-30, 151-155, 177` | quote 上限 2.5 s，W307 | 規則上就把電影台詞壓到最短 |
| `audio.py:134-173, 207` | 原片聲音只走 quote；其餘鏡頭全靜音 | v0.2 demo 旁白占 92%，原片聲音只有 4.6 s |

## 2. Stage3D

`src/cinetoken/stage3d/` 用 three.js r170（MIT）。架構如下：

- **執行環境**：無頭系統 Chrome，WebGL 走 ANGLE → Metal，跑在真 GPU 上。
- **逐幀定址**：Python 每個鏡頭窗口送一份 JSON spec，再逐幀呼叫 `ctFrame(k)`，結果是決定性的。
- **素材**：Playwright 的 `page.route` 直接從磁碟供檔，不需要 HTTP server。
- **回讀**：`toDataURL` PNG，1080p 約 75 ms。

### 每幀管線

1. **動態模糊**
   - N 個子幀累加，180° 快門。
   - N = clamp(ceil(畫面最大位移 px / 2.5), 1, 32)；preview 品質上限 8。
2. **景深**
   - 薄透鏡 CoC = f²/(N(F−f)) / 感光高度 × H，感光高度 = 20.25 mm（Super 35）。
   - 在半解析度做 Gustafsson scatter-as-gather，再依模糊量合成。
3. **灰塵**：灰塵是獨立一個 pass，有自己的散景圓盤和深度測試，逐子幀累加。
4. **光暈與色調**：bloom 加暖色 halation，再做軟肩色調曲線（knee 0.78），最後輸出 sRGB 並加 dither。
5. **霧**：霧由附近的光源照亮（共用 SCATTER 光源陣列），所以只在螢幕或燈附近發亮，不會整片泛白。

### 與既有管線的接法

- 3D 窗口輸出成 mp4（x264 crf 12，bt709）。
- 這支 mp4 再當成 `video` piece、`cam=static` 回到原本的片段圖，所以 LUT、顆粒、暗角和 2D 圖卡的套法與 2D 鏡頭一樣。
- 快取鍵包含 spec、素材 mtime 和 `stage.js` 雜湊。

### 運鏡

| 代號 | 內容 |
|---|---|
| `dolly_3d_in` | 40 mm；從 3.4 倍距離推到滿版；前景有失焦的底片條，f/1.8 |
| `dolly_3d_full` | 1.5 s 內從 1.75 倍距離收到滿版；台詞拍用，自動貼時間碼標籤 |
| `pull_to_board` | 主畫面先保持自發光（與上一鏡無縫），0.45 s 內轉成被打光的照片。outExpo 急拉到證據牆：圖釘、陰影、紅線逐步拉出、標籤卡、歷史照片 |
| `orbit_parallax` | ±6°，50 mm；Depth-Anything 位移網格，浮雕量 0.55 |
| `rack_3d_layers` | 前景文件逐行高亮；鏡頭中段在 0.6 s 內以屈光度插值跟焦 |
| `dutch_creep_3d` | 滾轉 −2.5°，inQuad；暗角 0.18 → 0.7 |
| `whip_fly_3d`（轉場） | 從 A 螢幕飛到 B 螢幕。起點和終點取相鄰鏡頭在剪點時的相機狀態，所以銜接無縫；途中穿過一排漂浮的證據螢幕 |

## 3. Dialogue Stem Weave

- **錨點語法**：`@media@tc~dur[|stem:vocal_only|full]`。沿用 gap + quote 機制，`vis=line` 代表對嘴畫面。
- **分離**：`stems.py` 用 HTDemucs。台詞前後各多取 2 s 上下文，取 vocals 軌。
- **處理**：90 Hz 高通，再加合成小房間殘響（RT60 0.38 s，濕聲 12%）。
- **快取**：存成 `.npz`。
- **授權**
  - [已查證] Demucs 程式碼是 MIT；官方 README 寫「released under the MIT license」，作者在 HF 的權重卡也標 MIT。
  - [不確定] 權重用 MUSDB-HQ（研究資料集）訓練；有一個搜尋來源聲稱是 CC BY-NC，與官方說法衝突。
  - 結論：如果要做商業發佈，請自行再確認一次。
- **敘事節拍**
  1. 鋪陳：旁白加 `riser_short`。
  2. 台詞：旁白靜音，`dolly_3d_full` 加 `sub_clean`，BGM 繼續。
  3. 收束：`pull_to_board` 加 `red_thread`，`hit_sub` 落在最後一個字。
- **Lint 規則**

  | 代碼 | 觸發條件 |
  |---|---|
  | E301 | 台詞拍超過 6.5 s |
  | I310 | 台詞拍短於 2 s |
  | W308 | 台詞拍後面沒有旁白收束 |
  | I311 | 台詞拍不是用滿版鏡頭 |
  | W312 | 旁白連續超過 rig 的 `vo_run_max`（25 s） |

## 4. `ct critique`（每次 preview 後強制執行）

| 檢查 | 量什麼 | 門檻 |
|---|---|---|
| C1 weave | 旁白占比；任一 30 s 視窗內是否有台詞拍 | ≤ 80%；每個視窗都要有 |
| C2 3D | 12 格關鍵幀圖（**必須人眼看**）。視差：Farneback 光流取 16 px 區塊平均，做穩健仿射擬合，取殘差第 90 百分位 ÷ 平均光流；**只評來源是靜止幀的鏡頭**，因為動態原片裡演員自己的動作也是非仿射的。景深分層 = 16 格 Laplacian 變異數的 log10(max/median) | 視差中位數 ≥ 0.30，且是同一幀做 2D 縮放旋轉對照值的 1.5 倍以上；分層中位數 ≥ 0.6；低於 1.5 倍的鏡頭點名列為 near-flat |
| C3 slam | 台詞最後一個字的結束點（人聲軌包絡），到下一個 hit_sub / braam | < 80 ms |
| C4 stems | 把成片台詞段重新分離，量非人聲 RMS；片段長度上限 | < −45 dBFS；長度在上限內 |

- **2D 對照組**：同一幀做純 2D zoom + roll。實測中位數 0.22，3D 鏡頭是 0.66（倍數 ×1.9）。
  舊版指標的對照組是 0.39，分不出真假 3D，已經換掉。

## 5. 限制

- 分離後的台詞仍然是電影原音，Content ID 照樣可能比對到。這是混音工具，不是規避手段。
- 合理使用是法律判斷，guard 只是編輯紀律。
- 旁白目前是 Kokoro 合成；真人錄音仍然是 YPP 最強的訊號。
- 3D 渲染 1080p 約每幀 140 ms，加上子幀，一支 10 分鐘的片要估數十分鐘。
