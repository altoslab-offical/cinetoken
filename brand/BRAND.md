# CineToken brand

**Name:** CineToken. **Tagline:** Text in, finished video out.
**One line for a resume:** CineToken: a video-editing compiler that AI agents drive. An agent writes one short text
file; CineToken renders a frame-exact Short or long video and refuses to publish until its quality gates pass.

## The mark
Five rounded bars, lines of text, whose lengths draw a right-pointing play button: the edit is text, and the text
plays. The middle bar is the accent: the line being rendered. The bars sit on the triangle's centroid (x0 = 44 of 128),
so the mark looks centred although its bars start left.

| File | Use |
|---|---|
| `mark.svg`, `mark-512.png`, `mark-1024.png` | app icon, avatar, favicon (readable down to 16 px) |
| `mark-light.svg` | on dark slides where a white tile reads better |
| `logo-light.svg` / `.png` | wordmark lockup on white (resume, README, docs) |
| `logo-dark.svg` / `.png` | lockup on dark backgrounds |

## Colours
| Name | Hex | Use |
|---|---|---|
| Ink | `#111113` | tile, text on light |
| Signal | `#FF5A36` | the accent bar and "Token"; one accent per layout |
| Paper | `#FFFFFF` | bars, text on dark |

## Type
Wordmark: Inter Bold (wght 700, opsz 32), tracking -2 %, outlined to paths, so no font file is needed to display it.
Inter is © The Inter Project Authors, SIL Open Font License 1.1, which allows outlined use in a logo.

## Rules
Keep the tile's corner radius at 22 % of its size. Clear space around the lockup: half the tile's height. Do not
recolour the bars, add glows or gradients, or set the wordmark in another font.

Regenerate: `brand/make_brand.py` (fontTools) writes the SVGs; the PNGs are a headless Chrome render of them.
