# Mode 09: affiliate-product (Amazon / TikTok Shop finds)

Status: **ready (v1.5)**. Benchmark: `bench: ref_product` (Awesome Finds "TikTok made me buy it", 4.0M views,
first 6 min measured 2026-12-09: 9.2 cuts/min, average shot 6.4 s, text on screen 99 % of the time, faces 21 %).

## Pipeline
1. Official store images (white background) -> `ct cutout img1.jpg img2.jpg --project . --size 1080x1920` writes
   `*_cut.png` (transparent; Apple Vision subject mask on macOS 14+, else a white-background key) and `*_card.png`
   (centred on a gradient with a soft shadow). `ct ingest media`.
2. Per product, 6-15 s: hook (problem or price) -> 2-3 detail beats (`zoom_to:x:y:2` on the part that matters) ->
   proof (`star_rating:"4.7|38,000 reviews"`) -> price (`price_tag:"$29.99|$49.99"` + `cash_register`) ->
   `pros_cons:"+ ...|+ ...|- ..."` -> `buy_cta:"LINK IN BIO|Amazon find #12"`. `compare_vs:"THIS/$29|STORE/$79"` for dupes.
3. `burn_subs: pop` (text is on screen almost all the time in the reference); captions dodge the graphics by themselves.
4. Your own hands/face with the product beats any image (reference: faces 21 % of seconds). Images-only videos measure 0 %.

Claims: prices, ratings and review counts must be copied from the live listing on the day you publish; add the
affiliate disclosure the platform requires (#ad / "commission earned").
