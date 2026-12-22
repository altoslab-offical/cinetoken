#!/usr/bin/env bash
set -euo pipefail

# Setup isolated vidclean (ProPainter + LaMa watermark removal) runtime for CineToken.
# Keeps CineToken's main .venv torch version (<2.9 for HTDemucs/torchaudio) untouched.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VC_DIR="$ROOT/tools/vidclean"
VENV_DIR="$VC_DIR/.venv"

if [ ! -f "$VC_DIR/pyproject.toml" ]; then
  echo "ERROR: $VC_DIR/pyproject.toml not found." >&2
  exit 1
fi

for cmd in ffmpeg git; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "ERROR: '$cmd' is required. Install via Homebrew (macOS: brew install $cmd) or apt (Linux: sudo apt install $cmd)." >&2
    exit 1
  fi
done

echo "[1/4] Creating isolated Python 3.12 environment at $VENV_DIR ..."
if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.12 "$VENV_DIR"
  uv pip install --python "$VENV_DIR/bin/python" -e "$VC_DIR[ai]"
  SAM2_BUILD_CUDA=0 uv pip install --python "$VENV_DIR/bin/python" --no-build-isolation "git+https://github.com/facebookresearch/sam2.git"
else
  PYBIN="$(command -v python3.12 || command -v python3)"
  "$PYBIN" -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install --upgrade pip
  "$VENV_DIR/bin/pip" install -e "$VC_DIR[ai]"
  SAM2_BUILD_CUDA=0 "$VENV_DIR/bin/pip" install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git"
fi

echo "[2/4] Downloading ProPainter & LaMa weights to ~/.cache/vidclean ..."
"$VENV_DIR/bin/vidclean" setup-ai

echo "[3/4] Downloading SAM 2.1 Tiny checkpoint (149 MB, Apple Silicon MPS) ..."
"$VENV_DIR/bin/python" -c "from vidclean.sam2_tracker import ensure_sam2_checkpoint; print('SAM2 ready:', ensure_sam2_checkpoint())"

echo "[4/4] Verifying imports, CLI, and CineToken bridge (NO external Gemini API key required) ..."
"$VENV_DIR/bin/vidclean" --help >/dev/null
"$VENV_DIR/bin/python" -c "
import cv2, torch, sam2
import vidclean.engines.roi_inpaint, vidclean.patch_layer, vidclean.v4.run, vidclean.v4.gates, vidclean.v4.pill_v4, vidclean.v4.orb, vidclean.v4.fill
dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
print(f'vidclean v4 imports OK (device={dev})')
"
if [ -x "$ROOT/.venv/bin/ct" ]; then
  "$ROOT/.venv/bin/ct" clean --doctor
else
  echo "Main CineToken .venv not found yet. Once installed, verify with: .venv/bin/ct clean --doctor"
fi
echo "Done. Quick V4 run: bash scripts/run-vidclean-v4.sh input.mp4 output_clean_v4.mp4"
echo "Batch V4 run: bash scripts/run-vidclean-v4.sh --dir ./raw ./clean"
echo "Optional headless API mode: export GEMINI_API_KEY=... (NOT required inside Antigravity)."
echo "Optional override: export CINETOKEN_VIDCLEAN_PYTHON=$VENV_DIR/bin/python"
