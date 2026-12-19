# vidclean

可複用的本機零 Token 影片下載＋分級高畫質去浮水印 CLI 工具（Apple Silicon / macOS 優化）。

## 常用指令

```bash
# 1. 初次針對某網站：下載 + 自動偵測（避開下方字幕）+ 產出拼貼預覽圖與 5 秒修復預覽
uv run vidclean run "https://example.com/video/123" --preview-only

# 2. 確認無誤後全片輸出（L0 無浮水印則自動 -c copy 零損直通；否則高精度局部修復）
uv run vidclean run "https://example.com/video/123" --yes

# 3. 之後同網站 0-token 全自動套用已儲存 profile
uv run vidclean run "https://example.com/video/456" --auto

# 4. 直接處理本機檔案 + 手動指定浮水印座標 (x,y,w,h)
uv run vidclean run --input ~/Downloads/raw.mp4 --roi 1600,30,280,70 --yes

# 5. 若遇到不透明複雜浮水印才需啟用 AI 光流修復（首次需下載權重）
uv sync --extra ai
uv run vidclean setup-ai
```
