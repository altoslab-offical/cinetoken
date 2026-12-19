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

echo "[1/3] Creating isolated Python 3.12 environment at $VENV_DIR ..."
if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.12 "$VENV_DIR"
  uv pip install --python "$VENV_DIR/bin/python" -e "$VC_DIR[ai]"
else
  PYBIN="$(command -v python3.12 || command -v python3)"
  "$PYBIN" -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install --upgrade pip
  "$VENV_DIR/bin/pip" install -e "$VC_DIR[ai]"
fi

echo "[2/3] Downloading ProPainter & LaMa weights to ~/.cache/vidclean ..."
"$VENV_DIR/bin/vidclean" setup-ai

echo "[3/3] Checking CineToken bridge status ..."
if [ -x "$ROOT/.venv/bin/ct" ]; then
  "$ROOT/.venv/bin/ct" clean --doctor
else
  echo "Main CineToken .venv not found yet. Once installed, verify with: .venv/bin/ct clean --doctor"
fi
echo "Done. Optional override: export CINETOKEN_VIDCLEAN_PYTHON=$VENV_DIR/bin/python"
