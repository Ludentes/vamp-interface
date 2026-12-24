---
status: live
topic: music-generation
---

# Repairing the measures, the line rule and the guide length (2026-12-24)

Kirill, 2026-12-24: "Start on the measurements and fixes". Background: `docs/number-guide/findings.md` and `docs/number-guide/judges.md`.
**The design and the rule below were written and committed before any new score was looked at.**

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
