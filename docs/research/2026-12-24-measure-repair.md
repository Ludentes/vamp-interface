---
status: live
topic: music-generation
---

# Repairing the measures, the line rule and the guide length (2026-12-24)

Kirill, 2026-12-24: "Start on the measurements and fixes". Background: `docs/number-guide/findings.md` and `docs/number-guide/judges.md`.
**The sections *Design* and *Rule for the tune gate* were written and committed before any new score was looked at (eb0fcfb3).** The results stand after them.

## What is wrong today

- **Tune.** The gate `melody_shape` asks for kappa of at least 0.50. Our recent songs reach 0.30-0.48, also songs Kirill accepted. Kappa works frame by frame, so consonants, gaps and slides count as wrong. We did not know whether the gate or the songs are at fault.
- **Random noise.** The pitch reader adds up to 20 cents of random noise to every value, so the same file gets another score each time.
- **Words.** A word that is only *written* differently («будит» as «будет») counts as lost.
- **Long, sparse lines** lose their words. The rule stands in a document, not in the code.
- **Guide length.** ComfyUI cuts a rest from both ends of the guide; our jazz covers run 18 ms early.

## Design

Test bench version 1.5.

1. **Pitch reader:** no added noise. The reader's steps are 20 cents wide, so rounding alone is at most 10 cents off; the noise could add 20 more.
2. **New numbers in `melody`:** `notes_right`: for each note of the score, the middle pitch the voice sings inside it (time shift and key as already found by the bench); right if within half a semitone; share of the notes that have a readable pitch (at least 5 frames of 10 ms). `notes_readable`: share of all notes with such a pitch.
   `notes_right_shuffled`: the same for the same pitches in shuffled order (mean of 20). Kappa stays as a reported number.
3. **Words:** `word_recall` stays exactly as it is, so old results stay comparable. New: `word_recall_sound`, where a word also counts as found if what was written *sounds* the same (rules for Russian: unstressed vowels, voicing at the end of a word and in clusters; English: the CMU dictionary). Sounds are compared in place, along the whole text,
   so a moved word boundary («экраны, всё» written «экран и все») is found too. New: the lists `lost_words` and `same_sound_words`. The list is printed for the ear; the rules do not decide what was sung.
4. **Line rule:** the build reports for every sung line its length and its notes per second, and warns above 11 s or below 1.0 note per second. A warning, not a stop: it comes from one blues.
5. **Guide length:** silence is added at the end up to a multiple of 10 latent frames (19,200 samples, 0.4 s): codes take 5 frames, the generator 2. Then nothing is cut at the start.

## Rule for the tune gate, fixed now

The new gate is `notes_right` of at least **0.75**: three of four readable notes. It replaces the kappa gate only if all four hold:

1. The same file scored several times gives the same number.
2. All four takes Kirill accepted pass: jazz `v6d_s7` and `v5sq_s2`, blues `b3f_s3` and `b3fh_s3`.
3. Wrong tunes fail: the same takes against the shuffled notes and against the score of another song, no exception.
4. It notices damage: with 30 % of the score's notes moved by 1 to 3 semitones, at least 9 of 10 takes that passed before now fail.

If one fails, the number is reported and gates nothing. Covers made without the guide in the start (K = 0, where the tune was lost) are scored too and reported, but do not decide.

**For the sound rule:** the Russian and English takes of the rounding test are scored; every word it rescues is listed here. A rescued word whose two spellings do *not* sound the same is a mistake of the rule and must be fixed or the rule dropped.

# Results

## The tune gate: all four conditions hold

Data: `exp_output/number_guide/measures/calibration.json`, made by `scripts/number_guide/calibrate_notes.py`.

| Condition | Result |
|---|---|
| 1. Same file, same number | yes, 5 readings of each of the 4 accepted takes are identical |
| 2. Accepted takes pass (0.75) | `v6d_s7` 0.975, `v5sq_s2` 0.805, `b3f_s3` 0.913, `b3fh_s3` 0.944 |
| 3. Wrong tunes fail | highest shuffled 0.32, highest other song 0.34. In a stricter test the bench searched its own best time shift and key for each of 340 shuffled scores: highest 0.33 (`realigned.json`) |
| 4. 30 % of the notes damaged | 51 of 51 fail |

| Takes | Notes right, median (range) | Readable | Old kappa | Pass |
|---|---|---|---|---|
| Accepted by Kirill (4) | 0.928 (0.805-0.975) | 0.988 | 0.447 | 4 |
| Jazz, ComfyUI's / authors' rounding (8 + 8) | 0.877 / 0.913 | 0.992 | 0.357 / 0.391 | 16 |
| Blues, ComfyUI's / authors' | 0.869 / 0.797 | 1.000 | 0.284 / 0.244 | 8 / 7 |
| English, ComfyUI's / authors' | 0.884 / 0.913 | 0.99 | 0.439 / 0.488 | 16 |
| Older covers, K = 2 (8) | 0.970 | 0.979 | 0.795 | 8 |
| Older covers, K = 1 (4) | 0.883 | 0.945 | 0.620 | 4 |
| Older covers, K = 0 (4) | 0.772 (0.600-0.806) | 0.885 | 0.406 | 3 |

So `melody_notes` replaces `melody_shape`. All four accepted takes had a kappa below the old limit of 0.50 this time.

**What the gate does not tell:**

- It finds a wrong tune, not a loose one. Three of four K = 0 covers pass. This document said above that their tune "was lost"; that was too strong: most of their notes are right, with more gaps and looser time.
- Small damage passes: with about 10 % of the notes moved, most takes still pass. Condition 4 is also partly arithmetic: whoever moves 30 % of the notes leaves about 0.7. So the gate means "at least three of four notes", nothing finer. To compare takes, use the number itself.
- Added after the data, so only provisional: `notes_readable` of at least 0.75. Without it a voice that sings three right notes and then nothing would pass (found by the code review).

## Words by sound

16 takes per song (rounding test, first recogniser). All rescued words, with the number of takes:

- **Jazz:** «будит» 13 (written «будет»), «экраны» 6 («экран и»), «витрина» 2 and «рада» 2 («витринарада»), «свет» 1 («свед»), «рассказ» 1 («расказ»).
- **Blues:** «киоск, а» 15 («киоска»), «музее» 6 («музеи»), «динозавр» 2 («адинозавр»), «завис» 2, «этаж» 1, «пультов» 1 («пультав»).
- **English:** "it" 1 ("still in it" as "still knit").

The first version made four false rescues in real takes («тот» from «метод», «орёт» from «прорет») and mixed soft and hard consonants (лук, люк). The independent review found this (`exp_output/number_guide/reviews/measures/code-review.md`); now every sound of the heard word must be explained, and the cases are tests.
**Ruling:** «ношу́» written as «нашу» still counts as the same sound, because the recogniser writes no stress. The list is for the ear anyway.

**What is really lost in most takes** (of 16): jazz none; blues «киоск» 16 (in «киоск, и где»), «и» 16, «за» 12, «Умке» 11, «в» 10, «завис» 9; English "'em" 16, "ten at" 15, "Umka's" 15, "Umka" 14, "old" 9, "in" 9. These places need other words, not more seeds.
Command: `bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.word_report HARNESS_DIR`.

## Line rule and guide length

- The build writes `line_rule` into `score.json` and prints a warning. On what we have built: every line of the failed blues at 60 and 76 bpm warns; none of the current jazz, blues and English songs. The older v3 songs, which were sung clearly, get 1 to 3 warnings on 24 lines (0.96 notes per second): the density limit lies at the edge.
- A real jazz guide built again has 3,168,000 samples (66.0 s), nothing left over. The final fade ends up to 0.4 s later. Old guides stay as they are. The new length means other noise, so the same seed gives another take: it starts with the next song.

## What stays open

- Results made before version 1.5 have no `notes_right`; the gate is skipped there. Score a take again before comparing it with new ones. Kappa, pitch accuracy and register can move a little, because the noise is gone; `word_recall` is unchanged.
- `picks.py` in old experiment folders still ranks by kappa and does not see dropouts. The next song needs a ranking on the new numbers.
- The buzz limit is unchanged and provisional. It is a hint, not proof. **Found later the same day:** bench 1.5 reads buzz 0.7 to 1.9 dB higher than 1.4 on the same takes, so the limit of 8 is too strict now and old and new buzz numbers cannot be compared (`2026-12-24-rewrite-lost-words.md`).
