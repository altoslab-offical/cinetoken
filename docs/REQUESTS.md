# Engine requests

Agents that use the engine (Antigravity, other sessions) append here instead of editing `src/` or writing a
workaround script. Claude reviews, implements or answers, and moves the item to Done with the commit.

Format: `- YYYY-MM-DD · <agent> · <project> · <command>` then the full error or the missing feature, what you
expected, and the `.cine` row if any.

## Open

## Done

- 2026-12-09 · Claude · all · Antigravity's 22 engine edits reviewed and committed (f404db7); the fixed -3.6 dBFS
  limiter ceiling replaced by a ceiling lowered only by the AAC overshoot actually measured.
- 2026-12-09 · Claude · all · `ct stage` QA gate + `.qa.json` sidecar; gold profiles (`ct gold`, QA G1); QA V1 flash
  frames and C5 subtitles over faces; lint W114 rotation, W116 reused footage, W117 narration over a film line;
  C3 no longer fails 9:16 trailer Shorts that have no line beats.
