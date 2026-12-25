---
status: live
topic: music-generation
---

# Can our chain carry a great tune? First result (2026-12-25)

First part of `2026-12-25-composer-capability-test.md`. Run: `exp_output/pipeline_runs/2026-12-25-known-tunes/`.
**The tunes come through. Whether they sound better than our own quick tune waits for Kirill's ear.**

Three public-domain tunes (Korobeiniki in Russian; Ode to Joy and Auld Lang Syne in English), CHiAKi's voice with plain held chords, pop and rock, eight takes each: 48 covers.
Our quick tune from the genre scan went through the same chain and is the comparison.

| Tune | Words, pop / rock | Notes right, pop / rock | Computer's music score, pop / rock | Takes with a skipped line (of 16) |
|---|---|---|---|---|
| Korobeiniki | 0.69 / 0.72 | 0.84 / 0.90 | 4.11 / 3.95 | 4 |
| Ode to Joy | 0.94 / 0.91 | 0.84 / 0.87 | 4.13 / 4.09 | 1 |
| Auld Lang Syne | 0.90 / 0.86 | 0.89 / 0.89 | 4.06 / 4.06 | 6 |
| Our quick tune | 0.95 / 0.97 | 0.85 / 0.87 | 4.04 / 4.03 | 0 |

Medians of eight takes. Words by sound; music score is SongEval, 1 to 5.

## What it says

- **The chain keeps a famous tune as well as ours:** 84-90 % of the notes.
- **The computer judge hardly separates them** (3.95 to 4.13). So either the tunes really come out equally good, or this judge cannot hear the difference. It must not decide.
- **Korobeiniki loses words** («зазнобушка», «ситцы», «погожу», «рожь»). Old words and quick syllables are the likely reason, not tested: speed and vocabulary change together.
  "Auld" is lost in most takes too: the recogniser may simply not know it.

## A mistake found on the way

The ranking first counted silence after the last sung note as holes, because the end time was not given. With the right end (`scripts/rank_all.sh`) the holes fell and the order changed, so the listening set uses the corrected order.

## Time

| Step | Seconds |
|---|---|
| Voice, one song | 110 and 144 |
| Eight covers | 27-41 |
| Checking 16 takes | 134-185 |

**Checking a take takes about 10 s, making it about 4 s.** If we make generation faster, the checks become the wait.

## Listening

`exp_output/fundamentals_acceptance/listen_2026-12-25_known_tunes/` (not in git): `1_songs/` has nine files, one of them twice; `2_what_the_generator_was_given/` has voice and chords only, to hear after.
For each song: is it worth hearing again (1-5), and what spoils it? Answers: `results/listening_answers.txt` in the run folder.

People like tunes they know, so "the famous ones win" would not fully prove that our composing is weak.
