"""Add the cinetoken MCP server to an agent's JSON config (Antigravity's mcp_config.json), keeping every other entry.

Usage: python agent_mcp_config.py <config.json> <path to ct / ct.exe>. Used by install-windows.ps1; the caller backs the
file up first.
"""

import json
import pathlib
import sys

cfg, ct = pathlib.Path(sys.argv[1]), sys.argv[2]
text = cfg.read_text(encoding="utf-8-sig") if cfg.exists() else ""
data = json.loads(text) if text.strip() else {}
data.setdefault("mcpServers", {})["cinetoken"] = {"command": ct, "args": ["mcp"]}
cfg.parent.mkdir(parents=True, exist_ok=True)
cfg.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", cfg)
