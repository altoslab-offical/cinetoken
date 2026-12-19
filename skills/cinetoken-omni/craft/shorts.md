# Craft: Shorts / TikTok / Reels (9:16)

Load with mode 05. Enforced by `ct critique` S1-S3 and `ct qa`. Thresholds are house rules unless marked as platform limits.

## 1. The cutdown recipe (2-3 Shorts per long video, near-zero extra cost)

Same project folder, same ingest, same VO, same cache. Each Short is `short_01.cine`, `short_02.cine`, ...
and renders to `renders/short_01.final.mp4` (never overwrites the long cut).

1. From the long edit, list its line beats. Each line beat + the payoff after it is a Short candidate.
2. Pick the 2-3 whose line works **without context** (a viewer who never saw the film still gets it).
3. Each Short = one claim, one line, one payoff. Nothing else.
4. Reuse narration sentences (`s12-s14`) or write 2-4 new sentences (`ct voice script/short_01.txt`) when the long
   version's setup is too slow. A Short is not a trailer for the long video; it must be complete.
5. Draft it from the long narration: `ct draft --vo vo_<long> --range s43-s50 --aspect 9:16 --fps 30 --out
   short_01.cine --title "<hook>"` (only those sentences; cuts every 1.5-3 s; ends on the line; no chapter cards).
   The render re-centres every 9:16 shot on the largest face (reframe.py, macOS Vision): check the frames for
   shots with no face. Then `ct qa short_01.cine --render`.
6. Package: `renders/yt/short_01.md` (title + 1-2 line description; no chapters).

## 2. Shapes that work (pick one per Short)

| shape | row plan | length |
|---|---|---|
| **Line -> twist** | hook question (text) -> the line (`line`, `dolly_3d_full`) -> 1 sentence that flips it -> payoff image | 20-35 s |
| **Myth -> proof** | "Everyone thinks X" on the most striking frame -> 2-3 fast proofs (1.5-2 s each) -> the line that settles it | 30-50 s |
| **One detail** | frozen frame + `spotlight` on the clue -> why it matters in 2 sentences -> the scene it pays off | 20-40 s |

## 3. Rules (and the check that enforces them)

- **Frame 0 is the hook (S1).** No black, no fade-in, no chapter card. Open on the most striking *moving* shot with
  `hook_title` text; most people start with the sound off, so the first shot carries text (S1 warns if not).
- **Cadence (S2).** A visual change every 1.5-3 s; no shot over 3 s except a line beat (<= 6.5 s).
  Split long sentences: `s05:1/2`, `s05:2/2` on two pictures.
- **Length (S3).** Platform limit: YouTube Shorts <= 180 s. House target 15-60 s. One idea; cut everything else.
- **End on the payoff (S3).** No black, no "subscribe" card, no fade out. The last frame should make the first frame
  make sense again, so the loop replays naturally.
- **Text placement (S4, machine-checked).** No text box in the bottom 25 % (caption + buttons), the top 12 %, or the
  right 18 % (action rail). S4 measures the real rendered text boxes; every graphic has a 9:16 layout, so a FAIL means
  a long text (shorten it) rather than a wrong position.
- **Faces survive the crop.** 9:16 centre-crops the film; check eyes are in frame on the sheet, use `+matte` on 4:3
  close-ups.
- **Sound.** Same master (-14 LUFS, T1). Hits on cuts, line beats with the score removed, BGM ducked under words.
- **fps 30** for Shorts (smoother on phones); 24 is fine for the film itself.

## 3b. 9:16 status (2026-12-05)

- Fixed: `hook_title`, `stamp`, `kw_pop`, `quote_card`, `lower_third`, `chapter_card`, `plot_timeline`, `spotlight`
  and the rest have 9:16 layouts inside the safe zone; 3D cams fill the vertical frame (cover, not a 16:9 screen in a void).
- Still human-eye: faces cut by the centre crop (check the sheet; `+matte` on 4:3 close-ups).

## 4. Packaging

- Title <= 60 chars, the claim or the question; no hashtags needed in the title. Description: 1-2 lines + 2-3 hashtags.
- The thumbnail is a frame chosen in the app: make frame 0 or the payoff frame worth choosing.
- Publish Shorts 1-3 days after the long video and link the long one from the Short in the app (related video).

## 5. Ready in v1.7 vs Not built yet
- Ready: `burn_subs: pop|pop:bold|pop:clean|pop:neon|pop:cinema`, smooth subject-following 9:16 auto-reframe, `C6` layout overlap gate, `ct clean` / `ct ingest --clean`.
- Not built yet (lint E001 if you write them): `loop_bridge`. Never tell the user unbuilt effects were rendered.
