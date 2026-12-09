# Mode 08: manhwa-recap (webtoon / manhwa / manga recaps)

Status: **ready (v1.5)**. Benchmark: `bench: ref_manhwa` (Ash Manhwa Teller, first 8 min measured 2026-12-09:
19.8 cuts/min, average shot 3.0 s, 4 % on-screen text, 13 % faces, brightness 0.51).

## Pipeline
1. `ct panels <strip.png | folder> --project .` cuts long vertical strips at the white/black gutters into
   `media/img/panel_###.png` and prints `scroll_down` for tall panels, `push_slow` for wide ones. Then `ct ingest media`.
2. One panel (or one region of it) per beat, about 3 s:
   - tall panel: `scroll_down` (16:9: a centred column over a blurred copy; 9:16: full width; always glides).
   - speech bubble / face / item: `zoom_to:x:y:1.6-2.2` (x, y 0-1 of the frame).
   - power-up / hit: `punch_130+shake_hit`, mg `speed_lines:"white|NO WAY"` or `impact_burst:"BAM"`, sfx `hit_sub`, `dun_dun`.
   - flashback: `+sepia` or `+bw`, cut `film_roll`; system window / status: `glitch_rgb` cut, sfx `level_up`.
3. Narration is the whole soundtrack (reference: 100 % speech). Keep text rare: the art is the text.

Rights: use chapters you have the right to use (official promo art, licensed, or your own); this is not a way around
a publisher's rights.
