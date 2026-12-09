# Mode 04: highlight-edit (esports, sports, music-sync montages)

Status: **ready (v1.5)**: `bgm: <id>|snap=beat` moves hard cuts onto the music's beat (within 0.15 s, never a
shot under 0.45 s; J/L cuts and transitions stay put); speed ramps `ramp_spike` `ramp_slowmo` `ramp_rush`; freezes
`freeze_2s` `freeze_end`; `zoom_to:x:y:z` for the HUD/kill feed; `impact_burst`, `speed_lines`, `shake_flash`, `blink_white`.
The planned vocabulary below is the next step (optical-flow slow motion, beat anchors in `at`). Rights: the user's own gameplay or licensed footage; music must be cleared (CC0 or licensed).

## Planned vocabulary
- meta `beat_snap: on`: detect beats in the BGM; anchor `@beat_drop`, `@beat:n` in `at`.
- cam `vel_ramp_drop` / `ramp_killshot`: 260% -> 20% (optical-flow frames via RIFE or `minterpolate`, never dropped
  or duplicated frames) -> 100% on the hit frame.
- mg/fx `bass_shake_rgb` (0.2 s damped shake + radial blur + RGB split + 2-frame flash), `hud_zoom:"x,y,r"`.
- critique H1: slow-motion segments have interpolated frames (no duplicate-frame runs).
