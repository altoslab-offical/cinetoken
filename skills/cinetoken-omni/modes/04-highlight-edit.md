# Mode 04: highlight-edit (esports, sports, music-sync montages)

Status: **planned; the codes below are not in the parser yet (lint E001) (M4)**. Today: hard cuts, `smash`, `punch_*`, `shake_hit`, `glitch_rgb`, `dip_white`, SFX on
`@cut`. No speed changes yet. Rights: the user's own gameplay or licensed footage; music must be cleared (CC0 or licensed).

## Planned vocabulary
- meta `beat_snap: on`: detect beats in the BGM; anchor `@beat_drop`, `@beat:n` in `at`.
- cam `vel_ramp_drop` / `ramp_killshot`: 260% -> 20% (optical-flow frames via RIFE or `minterpolate`, never dropped
  or duplicated frames) -> 100% on the hit frame.
- mg/fx `bass_shake_rgb` (0.2 s damped shake + radial blur + RGB split + 2-frame flash), `hud_zoom:"x,y,r"`.
- critique H1: slow-motion segments have interpolated frames (no duplicate-frame runs).
