---
name: us-essay-scriptwriter
description: Writes sharp, witty, high-retention American English movie essay and ending-explained voiceover scripts pre-segmented with #sXX anchors for CineToken editing. Use when outlining or writing video scripts.
---

# US Movie Essay Scriptwriter (CineToken-Ready)

## 1. Structural Storytelling Laws
1. **Zero-Fluff Cold Open (0–15s):** Start Sentence 1 inside a specific frame, timestamp, or contradiction.
   - *BANNED:* "Hey guys", "In 2019, director...", "Have you ever wondered...", dictionary definitions.
2. **The "But / Therefore" Engine (South Park Rule):**
   - Never chain paragraphs with *"And then this happens... and then..."* (causes viewer drop-off and violates Fair Use as mere plot summary).
   - Connect every beat via **BUT** (contradiction/clue) or **THEREFORE** (consequence/deduction).
3. **65/35 Transformative Ratio (Fair Use Shield):**
   - Maximum 35% describing what happens onscreen; minimum 65% analyzing *why* the director staged it that way, spotting visual patterns, or injecting dry, conversational commentary.
4. **90-Second Open Loops:** Plant a concrete micro-question before closing each section (*"That explains the letter—but it creates a much bigger problem in the basement scene."*).
5. **Dry Conversational Wit:** Sound like a sharp, slightly obsessed friend talking over a late-night drink—use occasional deadpan parenthetical asides, never forced dad jokes or exclamation-mark hype.

## 2. Direct `CineToken` Beat Formatting
Write spoken voiceover segmented into natural 3–6 second breath beats (`#s01`, `#s02`...) with a bracketed 2–4 word visual/evidence cue so `cinetoken-omni` compiles timelines with minimal tokens:

```text
#s01 [clip: ring vanish frame] At two hours and seventeen minutes into Inception, Dom Cobb's wedding ring vanishes for twelve frames.
#s02 [still: close-up hand] That isn't a continuity error.
#s03 [doc: shooting script p.84] Nolan planted it in the shooting script three years earlier—and once you spot the rule, the spinning top at the end stops mattering entirely.
```

After drafting, ALWAYS pass the script silently through `humanizer-en-us` rules before final output.
