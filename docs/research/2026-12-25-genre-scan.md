---
status: live
topic: music-generation
---

# Genre scan: does a caption alone give us a new genre? (2026-12-25)

Follows `2026-12-25-wider-genres.md`. Question: with a guide that has no band patterns, does the generator play the
genre the caption asks for, and do the words and the tune hold? **Words and tune: yes. Genre: partly by our weak
judge; waits for Kirill's ear.** Run folder: `exp_output/pipeline_runs/2026-12-25-genre-scan/`.

## Setup

- One new 8-line Russian tune: even eighths, C major, 112 bpm, common pop chords, "Umka" on dotted quarters.
- Guides: **V** = CHiAKi voice only. **H** = the same plus plain held chords, 11 dB under the voice, no rhythm.
- Captions: pop, disco, bossa nova, funk, reggae, rock (`scripts/cover.py`). Settings from the recipe: K=3, cover
  strength 1.0, jitter off, acute, seeds 1-8. 96 covers.
- Free takes for comparison: same captions and words, no guide, 8 per genre.

## Words and tune

| Genre | V words | V notes right | H words | H notes right |
|---|---|---|---|---|
| Pop | 0.97 | 0.82 | 0.86 | 0.85 |
| Disco | 0.95 | 0.84 | 0.97 | 0.88 |
| Bossa nova | 0.97 | 0.84 | 0.97 | 0.84 |
| Funk | 0.93 | 0.86 | 0.97 | 0.84 |
| Reggae | 0.97 | 0.82 | 0.97 | 0.83 |
| Rock | 1.00 | 0.86 | 0.90 | 0.87 |

Medians of 8 takes, words by sound. 2 skipped lines in 96 takes. 87 of 96 takes fail no gate. "Umka" is misheard by the
recogniser in 24 of 96 takes, mostly the same seeds (3, 5, 7); it is a poor judge of this name.

This is much better than the jingle (0.62). Tune, words, tempo, key and feel all differ, so we cannot say which helped.

## Genre

Judge: CLAP `clap-htsat-unfused`, choosing among the six names, each score compared with the average inside the same
guide type. Right picks out of 8 (guessing: 1.3):

| | Pop | Disco | Bossa | Funk | Reggae | Rock | All of 48 |
|---|---|---|---|---|---|---|---|
| Free takes | 7 | 1 | 1 | 5 | 3 | 8 | 25 |
| V | 5 | 3 | 5 | 1 | 5 | 8 | 27 |
| H | 7 | 0 | 2 | 2 | 4 | 7 | 22 |

- The caption does change the sound; rock and pop are the most distinct.
- The judge is weak: it fails on disco and bossa even in free takes. A low number there is not proof against a genre.
  It also took our jazz jingle for blues in the control.
- Without the comparison to the average it says "pop" or "bossa nova" for nearly everything.
- `larger_clap_music` was tried first and dropped: in our setup it cannot tell noise from piano
  (`scripts/judge_control.py`).

## The band

| | Band against voice | Drum-like hits per second |
|---|---|---|
| Free takes (3 per genre) | +4 to +8 dB | 2.1 to 4.8 |
| V | -5 to -2 dB | 1.2 to 1.9 |
| H | -1 to +1 dB | 1.3 to 2.2 |

- **The guide thins the band.** The covers are quieter and less rhythmic than what the generator plays freely, most of
  all in funk (4.8 hits a second free, about 2 with a guide).
- **With V the band is silent before the first and after the last sung note.** No gaps between, on a tune without
  long rests. H removes the silent start and end.

Likely reason (not tested): K=3 starts from the guide's own sound, so what is empty in the guide stays partly empty.

## Listening

`exp_output/fundamentals_acceptance/listen_2026-12-25_genre_scan/`, seed 1 everywhere: `1_guess_the_genre` (H),
`2_same_order_voice_only_guide` (V), `3_same_order_no_guide` (free). Answers: `results/listening_answers.txt`.

## What follows

- Recognised by ear with H: the genre needs a profile, a caption and songs, no band code.
- Recognised only in the free take: the generator knows it, the guide holds it back. Try simple drums in the guide, or K=2.
- Not recognised even free: change the caption or leave the genre.
