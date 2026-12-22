#!/usr/bin/env bash
set -euo pipefail

# High-quality + high-speed VidClean V4 runner (single file or batch --dir).
# Enforces 1 GPU/MPS process at a time, safe 16GB MPS watermarks, cwd=/tmp, and auto-cleanup.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PY="${CINETOKEN_VIDCLEAN_PYTHON:-$ROOT/tools/vidclean/.venv/bin/python}"
if [ ! -x "$PY" ] && [ -z "${CINETOKEN_VIDCLEAN_PYTHON:-}" ] && [ -x "$HOME/.gemini/antigravity/scratch/vidclean/.venv/bin/python" ]; then
  PY="$HOME/.gemini/antigravity/scratch/vidclean/.venv/bin/python"
fi
LOCK_DIR="/tmp/vidclean_gpu.lock"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/run-vidclean-v5.sh <input.mp4> <output.mp4> [work_dir] --plan <shots.json>
  bash scripts/run-vidclean-v4.sh <input.mp4> <output.mp4> [work_dir] [--keep-intermediates] [--max-heal N] [--ocr-step N]
  bash scripts/run-vidclean-v4.sh --dir <raw_dir> <out_dir> [work_root] [--keep-intermediates] [--max-heal N] [--ocr-step N]
EOF
  exit 2
}

[ "$#" -ge 2 ] || usage
if [ ! -x "$PY" ]; then
  echo "ERROR: vidclean Python not found at $PY. Run: bash scripts/setup-vidclean.sh" >&2
  exit 1
fi

PLAN=""
KEEP_FLAG=""
MAX_HEAL=1
OCR_STEP=3
MODE="single"
POSITIONAL=()

while [ "$#" -gt 0 ]; do
  case "$1" in
    --plan) PLAN="$2"; shift 2 ;;
    --dir) MODE="batch"; shift ;;
    --keep-intermediates) KEEP_FLAG="--keep-intermediates"; shift ;;
    --max-heal) MAX_HEAL="$2"; shift 2 ;;
    --ocr-step) OCR_STEP="$2"; shift 2 ;;
    -h|--help) usage ;;
    *) POSITIONAL+=("$1"); shift ;;
  esac
done

[ "${#POSITIONAL[@]}" -ge 2 ] || usage

if [ -n "$PLAN" ]; then
  [ "$MODE" = single ] && [ -f "$PLAN" ] || { echo "A shot plan requires a single input and an existing plan file" >&2; exit 1; }
  PLAN="$(cd "$(dirname "$PLAN")" && pwd)/$(basename "$PLAN")"
fi

acquire_lock() {
  if mkdir "$LOCK_DIR" 2>/dev/null; then
    echo "$$" > "$LOCK_DIR/pid"
  else
    local old_pid
    old_pid="$(cat "$LOCK_DIR/pid" 2>/dev/null || true)"
    if [ -n "$old_pid" ] && kill -0 "$old_pid" 2>/dev/null; then
      echo "ERROR: another vidclean GPU job is active (pid=$old_pid, lock=$LOCK_DIR)." >&2
      exit 3
    fi
    [ -n "$old_pid" ] || { echo "Busy or unknown lock directory"; exit 3; }
    rm -f "$LOCK_DIR/pid"
    rmdir "$LOCK_DIR"
    mkdir "$LOCK_DIR"
    echo "$$" > "$LOCK_DIR/pid"
  fi
  trap 'rm -f "$LOCK_DIR/pid"; rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT
  trap 'exit 130' INT TERM
}

detect_device() {
  "$PY" -c "
import torch
if torch.cuda.is_available():
    print('cuda')
elif getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
    print('mps')
else:
    print('cpu')
" 2>/dev/null || echo "cpu"
}

print_summary() {
  local report="$1"
  "$PY" -c "
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    print('[summary] missing report:', p); raise SystemExit(0)
r = json.loads(p.read_text())
last_k = sorted([k for k in r if k.startswith('gates_round')])[-1]
g = r[last_k]
g0 = r.get('g0_structure', {})
print(f\"  verdict={r.get('verdict')} elapsed={r.get('elapsed_s')}s intermediates_removed={r.get('intermediates_removed', 0)}\")
print(f\"  G0={g0.get('passed')} ({g0.get('frames_out')}/{g0.get('frames_raw')}, lag={g0.get('lag_nonzero')}, psnr={g0.get('untouched_psnr')})\")
for k in ('g1_orb_bumper','g2_sprites','g3_ocr','g4_detail','g5_temporal'):
    v = g.get(k, {})
    print(f\"  {k}={v.get('passed')}\")
print(f\"  proof={r.get('proof_sheet')}\")
" "$report"
}

run_one() {
  local src="$1" dst="$2" work="$3"
  mkdir -p "$(dirname "$dst")" "$work"
  echo "[run-vidclean-v5] device=$DEVICE src=$src -> dst=$dst (work=$work)"
  local rc=0
  src="$(cd "$(dirname "$src")" && pwd)/$(basename "$src")"
  dst="$(cd "$(dirname "$dst")" && pwd)/$(basename "$dst")"
  work="$(cd "$work" && pwd)"
  touch "$work/.started"
  local extra=()
  [ -n "$KEEP_FLAG" ] && extra+=("$KEEP_FLAG")
  (
    cd /tmp
    if [ -n "$PLAN" ]; then
      PYTHONPATH="$ROOT/tools/vidclean/src" exec "$PY" -m vidclean.cli shot-plan "$src" --out "$dst" --work-dir "$work" --plan "$PLAN"
    fi
    PYTHONPATH="$ROOT/tools/vidclean/src" \
    "$PY" -m vidclean.cli v5 "$src" --out "$dst" --work-dir "$work" \
      --max-heal "$MAX_HEAL" --ocr-step "$OCR_STEP" ${extra[@]+"${extra[@]}"}
  ) || rc=$?
  if [ -z "$PLAN" ] && [ -f "$work/v4_report.json" ] && [ "$work/v4_report.json" -nt "$work/.started" ]; then
    print_summary "$work/v4_report.json"
  fi
  return "$rc"
}

acquire_lock
DEVICE="$(detect_device)"
export PYTORCH_ENABLE_MPS_FALLBACK=1
if [ "$DEVICE" = "mps" ]; then
  export PYTORCH_MPS_HIGH_WATERMARK_RATIO="${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.45}"
  export PYTORCH_MPS_LOW_WATERMARK_RATIO="${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.25}"
fi

if [ "$MODE" = "single" ]; then
  SRC="${POSITIONAL[0]}"
  DST="${POSITIONAL[1]}"
  WORK="${POSITIONAL[2]:-/tmp/vidclean_v4_$(basename "${SRC%.*}")}"
  run_one "$SRC" "$DST" "$WORK"
else
  RAW_DIR="${POSITIONAL[0]}"
  OUT_DIR="${POSITIONAL[1]}"
  WORK_ROOT="${POSITIONAL[2]:-/tmp/vidclean_v4_batch}"
  shopt -s nullglob
  FILES=("$RAW_DIR"/*.mp4 "$RAW_DIR"/*.mkv "$RAW_DIR"/*.mov)
  [ "${#FILES[@]}" -gt 0 ] || { echo "ERROR: no video files in $RAW_DIR" >&2; exit 2; }
  mkdir -p "$OUT_DIR" "$WORK_ROOT"
  FAILS=0
  for f in "${FILES[@]}"; do
    base="$(basename "${f%.*}")"
    run_one "$f" "$OUT_DIR/${base}_clean_v4.mp4" "$WORK_ROOT/$base" || FAILS=$((FAILS + 1))
  done
  echo "[run-vidclean-v5] batch finished: total=${#FILES[@]} failed=$FAILS"
  [ "$FAILS" -eq 0 ]
fi
