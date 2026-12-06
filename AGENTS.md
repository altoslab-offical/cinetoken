# CineToken engine (this repo)

Using it to cut a video? Read `skills/cinetoken-omni/SKILL.md` (it tells you which one mode file to load); projects come from `ct init <dir>`.
Changing the engine? Read `docs/ARCHITECTURE.md` first (DSL -> Timeline -> segment graph -> mux).

- Code: `src/cinetoken/` (dsl, timeline, lint, render, audio, mg, fx, parallax, ingest, look, voice, otio_export, learn_style, mcp_server).
- Tests: `.venv/bin/python -m pytest -q` (fast; Windows: `.venv\Scripts\python`); `-m slow` renders real media.
- Cross-platform: macOS and Windows 10/11. Read/write text as UTF-8 (the CLI relaunches in UTF-8 mode on Windows),
  build ffmpeg filter paths with `/` and escaped `:`, never rely on symlinks or Apple-only APIs without a fallback.
- Invariants: total frames == round(audio duration * fps); every picture cut on the absolute frame grid;
  segment cache key covers every input that changes pixels; stdout of `ct mcp` is protocol-only (log to stderr).
- Never add Content ID evasion (mirroring, pitch-shifting film audio, crop tricks): lint E30x is editorial discipline only.
