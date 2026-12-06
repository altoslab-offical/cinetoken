# 在 Windows 上使用 CineToken

適用：Windows 10（1809 以後）或 Windows 11，64 位元。硬碟要留約 8 GB（Python 套件約 3 GB、模型約 0.5 GB，其餘是渲染快取）。

## 安裝（一次，約 15–30 分鐘，看網速）

1. 解壓縮 `cinetoken-<版本>-windows.zip`，放在路徑不要太深的位置，例如 `C:\cinetoken`。
2. 雙擊 `install-windows.cmd`。
   - winget 第一次使用時，會問你是否同意它的條款，請自己回答。
   - 要一起註冊到 Claude Code 和 Antigravity，改在 PowerShell 跑：`.\install-windows.cmd -Agents`
   - 先不下載模型：`.\install-windows.cmd -NoModels`（之後再跑 `.venv\Scripts\ct.exe setup` 補）
3. 最後一行是綠字 `CineToken is ready` 就完成了。如果是黃字，照它列出的 MISSING 項目補齊，再跑：
   `.venv\Scripts\ct.exe setup --check`

安裝腳本會依序做這些事，已經裝過的會跳過，可以重跑：

| 步驟 | 內容 |
|---|---|
| uv | Python 管理工具（winget 安裝）；它會自己帶 Python 3.12，不動系統的 Python |
| FFmpeg | `winget install Gyan.FFmpeg` |
| 引擎 | `uv sync --all-extras`：照 `uv.lock` 裝固定版本（含語音、轉錄、對白分離） |
| 瀏覽器 | 有 Google Chrome 就直接用；沒有的話，會下載 Playwright 的 Chromium |
| 模型與素材庫 | `ct setup`：Kokoro 語音、Depth-Anything 深度、YuNet 人臉，並建音效／音樂庫 |
| `-Agents` | Claude Code 的 MCP 和 skills 用 junction 連結，不需要系統管理員權限；Antigravity 的 `mcp_config.json` 會先備份再改 |

## 開始一支片

```powershell
C:\cinetoken\.venv\Scripts\ct.exe init C:\videos\ep01 --title "Harry Was Right"
```

接著在 Antigravity 開啟 `C:\videos\ep01`，貼上 `docs\ANTIGRAVITY.md` 開頭那段指令，把 `<engine>` 換成 `C:\cinetoken`。

## 和 Mac 版的差異

| 項目 | Windows | 影響 |
|---|---|---|
| 人臉偵測（縮圖候選、Shorts 構圖） | OpenCV YuNet；Mac 是 Apple Vision | [實測，在 Mac 上用同一個偵測器] notld 的 341 張畫格裡，兩邊都找到人臉的有 200 張，主臉中心位置中位數差 1.2% 畫寬。品質分數只看正臉程度，比 Vision 粗，三張縮圖候選仍要用眼睛挑 |
| 圖卡字型 | Bahnschrift／Arial／Georgia；Mac 是 Avenir／Didot | 版面相同，字形外觀不同 |
| 預覽編碼 | libx264；Mac 用 VideoToolbox 硬體編碼 | 預覽比 Mac 慢 |
| `ct relay`（大檔上傳 Studio） | 第一次跑可能跳出 Windows 防火牆視窗 | 要由你本人決定是否允許 |

## 疑難排解

- **裝完說找不到 uv 或 ffmpeg**：開一個新的 PowerShell 視窗再跑一次安裝（PATH 要在新視窗才生效）。
- **成片寫入失敗（PermissionError）**：成片正在播放器裡開著，Windows 不讓覆寫。關掉播放器再渲染一次。
- **亂碼**：一律用 `ct.exe` 執行，它會自己切到 UTF-8；不要用系統的 `python` 直接匯入引擎。
- **防毒軟體很慢**：可以把專案資料夾的 `.cinetoken\cache` 加進 Defender 的排除清單，要不要加由你決定。

## 驗證狀態

- [實測] 每個依賴套件在 Windows x64 / Python 3.12 都有可直接安裝的版本，唯一例外是 demucs，它是純 Python，從原始碼安裝也不需要編譯器（依 `uv.lock` 逐項檢查）。
- [實測，在 Mac 上] UTF-8 重新啟動、OpenCV 人臉偵測、縮圖避開所有人臉、`-P` 防止專案資料夾內的檔案被當成模組載入。
- [未測] 還沒在真的 Windows 電腦上從頭裝過一次。`.github/workflows/windows.yml` 會在 GitHub 的 Windows 機器上跑完整測試，但要先把引擎推到 GitHub 才會執行。
