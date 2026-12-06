# Mode 03: variety-streamer (stream VODs, VTubers, variety-show highlights)

Status: **planned (M3)**. None of the codes below exist yet: lint rejects them (E001). Do not write them into a `.cine`.
Today: cut stream VODs as plain footage (`ingest` transcribes them; `ct find` finds lines; `smash`, `punch_130`,
`shake_hit`, `kw_pop`, `stamp`, SFX all work) and use `aspect: 9:16` with a center crop.

Rights first: only the user's own streams, or streams whose owner allows clipping. `guard: rights` with a sidecar.

## Planned vocabulary
- `ct ingest --mode stream`: hype markers in `manifest.toon` from RMS spikes, laughter and chat density:
  `[HYPE:9.5|laugh_burst]` per scene, so you never read hours of transcript.
- meta `layout: smart_split_facecam`: facecam located once (face detector), top 35% facecam, bottom 65% gameplay.
- cams `split_track`, `rage_cam_full` (facecam full screen, shake, red grade).
- mg `replay_3x` (0.8 s played 1.0x -> 1.22x mono -> 1.45x shake), `fz_comic:"label"` (freeze, cut-out outline,
  comic speed lines), `vz_sub:"text|style:shock|laugh|question|cocky"` (3-stroke bouncy variety captions).
- sfx pack `--omni`: boing, crow_caw, record_scratch, glass_break, drum_roll, ding (CC0 only).
