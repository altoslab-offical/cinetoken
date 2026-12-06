# Craft: titles, thumbnails, descriptions (search + click)

Load before writing `renders/yt/<stem>.md`. Checked by `ct qa` P1-P4. Then run `contrarian-angle-lab` for the angle and
`humanizer-en-us` on every line. Sources: YouTube Help "A/B test titles & thumbnails" (official); keyword placement from
SEO guides (Search Engine Land, vidIQ: industry practice, not YouTube policy).

## 1. The two jobs of a title

1. **Be found**: the words people type. For film channels that is the film's exact name, often with the year, and a
   search term (`Explained`, `Ending Explained`, `Full Story`, `Recap`). Put it **first** (P1 checks the keyword sits in
   the first 45 characters).
2. **Be clicked**: one specific promise the video pays off before 60 % of runtime: a contradiction, a hidden rule, a
   verdict, a number. Saxon words (trap, lied, shot, wrong), not Latinate ones (ambiguity, juxtaposition).

Pattern: `<Film (Year)> <search term>: <specific hook>`; 45-65 characters; the hook makes sense to someone who has
NOT seen the film (no character names they don't know yet, unless the name is famous).

| weak | why | strong |
|---|---|---|
| Night of the Living Dead: Harry Was Right | "Harry" means nothing before you watch | Night of the Living Dead Explained: The Rule That Killed Ben |
| Night of the Living Dead Full Movie Recap | keyword only, no promise | Night of the Living Dead (1968) Full Story: Nobody Was Supposed to Survive |
| The Shocking Ending You Never Noticed | no keyword, vague hype | Night of the Living Dead's Ending Was Set Up 50 Minutes Early |

## 2. Always ship three titles (A/B test)

YouTube Studio tests up to **three titles and/or thumbnails** and keeps the one with the most **watch time** (official
Help page; long videos only, not Shorts). Write three titles from **different lenses**, not three wordings of one idea
(near-identical variants make the test run long with no winner):

1. Search-first: keyword + plain promise ("... Explained: Every Rule the Movie Invented").
2. Consensus flip: "... Ending Isn't Cruel. It's the Most Logical Scene."
3. Micro-clue / hidden rule: "The Line at 44:03 That Decides How Night of the Living Dead Ends".

Put them in the package under `## Title` (the one you publish first) and `## Title variants` (the other two).
After upload, the user starts the A/B test in Studio (we do not start it without their go-ahead).

## 3. Thumbnail

- 1280x720, < 2 MB (P4). One face or one object, big, high contrast; readable at phone size.
- Text <= 3 words and **never repeats the title** ("DEATH TRAP." next to a title about Ben's rule).
- Make it with `ct thumb <film id> --pick <stem>.cine --text "<= 3 words" --out renders/yt/<stem>_thumb.jpg`: three
  candidates from the cut's own pictures, ranked by a readable face (macOS Vision: size, light, capture quality),
  sharpness, contrast; the words go on the side away from the face. Choose the face the title is about; keep the
  other two for Test & Compare. `--at <time>` makes a single one by hand.
- Faces sell: about 7 in 10 breakout long-form videos show a human face (vidIQ, 500 videos, 2026; descriptive, not
  causal). A face looking down or in shadow does not read at 168 px wide: the picker penalises both.
  (frame, black bars cropped, heavy type on a dark gradient, 1280x720 < 2 MB).
- YouTube's thumbnail policy: no gore, graphic violence or shock images, even when the film shows them. Pick a face,
  a weapon, a door, a window: menace, not injury.
- A second and third thumbnail for the A/B test when the channel can upload custom thumbnails.

## 4. Description

- First two lines: the hook restated in plain words + the film name again (they show in search results).
- Chapters (P2): 0:00 first, >= 3, >= 10 s apart. Never type the times: paste `ct chapters <edit> --opening "<label>"`
  (read from the compiled timeline; re-run it after any redraft). Full-length videos have 6-12.
- Rights note as plain text, synthetic-voice disclosure when the voice is synthetic, 2-3 hashtags at the end.
- No URLs until the channel is verified for external links (YouTube refuses to save them).

## 5. Shorts

Title = the question or the claim, <= 60 chars, film name if it fits; no A/B test available. The first frame is the
thumbnail in most surfaces: S1 already checks it is not black or flat.
