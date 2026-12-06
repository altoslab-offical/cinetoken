#!/usr/bin/env bash
# Register CineToken with Claude Code and Antigravity (user-wide).
#   bash scripts/install-agents.sh          # show what would change
#   bash scripts/install-agents.sh --yes    # do it (backs up any JSON it edits)
# Changes: (1) Claude Code user-scope MCP server "cinetoken"; (2) skill symlinks in
# ~/.claude/skills; (3) Antigravity MCP config (if its folder exists); (4) ~/.agents/skills symlinks (if present).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CT="$ROOT/.venv/bin/ct"
APPLY=0; [[ "${1:-}" == "--yes" ]] && APPLY=1
SKILLS=(cinetoken-omni us-essay-scriptwriter humanizer-en-us contrarian-angle-lab brand-namer-us)
run() { if (( APPLY )); then echo "+ $*"; "$@"; else echo "would: $*"; fi; }

[[ -x "$CT" ]] || { echo "missing $CT: run 'uv sync --all-extras' (or pip install -e '.[full]') in $ROOT first"; exit 1; }

# 1. Claude Code
if command -v claude >/dev/null; then
  if claude mcp get cinetoken >/dev/null 2>&1; then echo "claude: MCP server cinetoken already registered"
  else run claude mcp add --scope user cinetoken -- "$CT" mcp; fi
else echo "claude CLI not found; projects made by 'ct init' still carry their own .mcp.json"; fi
for s in "${SKILLS[@]}"; do
  dst="$HOME/.claude/skills/$s"
  if [[ -e "$dst" && ! -L "$dst" ]]; then echo "skip $dst (exists, not a symlink)"; continue; fi
  run mkdir -p "$HOME/.claude/skills"; run ln -sfn "$ROOT/skills/$s" "$dst"
done

# 2. Antigravity (paths per Antigravity's docs at time of writing; check yours if this skips)
AG="$HOME/.gemini/antigravity"
if [[ -d "$AG" ]]; then
  CFG="$AG/mcp_config.json"
  if (( APPLY )); then
    [[ -f "$CFG" ]] && cp "$CFG" "$CFG.bak.$(date +%s)"
    python3 - "$CFG" "$CT" <<'PY'
import json, sys, pathlib
p = pathlib.Path(sys.argv[1]); d = json.loads(p.read_text()) if p.exists() and p.read_text().strip() else {}
d.setdefault("mcpServers", {})["cinetoken"] = {"command": sys.argv[2], "args": ["mcp"]}
p.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n"); print("+ wrote", p)
PY
  else echo "would: add mcpServers.cinetoken to $CFG (backup first)"; fi
else echo "Antigravity folder $AG not found: in Antigravity, add an MCP server with command '$CT' and args ['mcp']"; fi
# 3. Shared agent skills folder (~/.agents/skills: read by Antigravity/Codex-style agents on this machine)
if [[ -d "$HOME/.agents/skills" ]]; then
  for s in "${SKILLS[@]}"; do
    dst="$HOME/.agents/skills/$s"
    if [[ -e "$dst" && ! -L "$dst" ]]; then echo "skip $dst (exists, not a symlink)"; continue; fi
    run ln -sfn "$ROOT/skills/$s" "$dst"
  done
fi
# 4. Retired skill names (cinetoken-director became cinetoken-omni/modes/01-cinema-essay.md): drop stale symlinks only
for d in "$HOME/.claude/skills" "$HOME/.agents/skills"; do
  if [[ -L "$d/cinetoken-director" ]]; then run rm "$d/cinetoken-director"; fi
done
(( APPLY )) || echo "dry run only; re-run with --yes to apply"
