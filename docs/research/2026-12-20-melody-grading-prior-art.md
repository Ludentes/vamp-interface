---
status: live
topic: music-generation
---

# Melody writing and grading: what already exists, and what changes for us

Kirill, 2026-12-20: "This seems to be basics that we are inventing. There should be papers and code for all
this already." He was right. Two prior-art surveys (subagent reports, full text and saved sources):

- `sources/2026-12-20-melody-eval-prior-art/report.md`: judging symbolic melodies (42 sources).
- `sources/2026-12-20-lyric-melody-prior-art/report.md`: lyric-to-melody systems and lyric-melody fit rules
  (65 sources).

This doc is the synthesis, one spike run on it, and the plan. It supersedes the *Next steps* of
`2026-12-20-music-theory-basics.md`.

## What we reinvented

- **Corpus-relative calibration** (our `phrase_corpus.py`: "flag a draft where real songs rarely are") is
  FANTASTIC's second-order features (Müllensiefen 2009), already ported to Python in **melody-features**
  (Whyatt & Harrison, Cambridge; pip, MIT, pushed 2026-12-16) and **AMADS** (MIT, v1.4.0). The same feature
  family predicted earworms and hooks.
- **Hand-coded melodic features** (short-note share, leap recovery, step approach, repetition): a small subset
  of the 200+ features in melody-features (FANTASTIC, MIDI Toolbox, Narmour, melodic attraction, tonal
  tension, jSymbolic2).
- **"Sounds finished" and "knows where it's going"**: the best-evidenced model is IDyOM (Pearce), a
  statistical model of melodic expectation: a heard phrase boundary has low surprise on its last note and
  rising uncertainty after it; a wandering melody is surprising and uncertain throughout. Maintained Lisp code
  (GPL) and a Python re-implementation (IDyOMpy, GPL).
- **Phrase segmentation**: LBDM (Cambouropoulos), Grouper (Temperley), IDyOM boundaries, all with published
  agreement with human phrase marks on Essen (F1 0.58-0.66).
- **A pop corpus with phrase labels**, the gap our theory doc named: POP909 with two human phrase-label files
  per song (Dai, Zhang & Dannenberg 2020, MIT). Its published statistics back our rules for pop: V-I at
  0.84-0.94 of phrase-ending chord changes against 0.47 elsewhere, longer notes at phrase ends, degree 1 at
  section ends.
- **The complaints themselves have names**: *broken phrases*, *missed rests*, *punctuation-cadence mismatch*,
  *function words on strong beats*, *lyric-melody structure mismatch*. ReLyMe (Microsoft muzic, MIT) has a
  standalone English scorer for these in about 200 lines; TeleMelody maps a period to a full cadence and a
  comma to a half cadence; ROC gives lines with the same syllable pattern the same melody.

## What does not exist

- A symbolic-melody judge validated against per-song "is it good / finished" ratings. The one meta-evaluation
  found (Armor 2021) has every objective metric below r = 0.3 with human judgments. No paper reports a
  correlation between lyric-fit rules and human ratings either; the rules moved in the same direction as MOS
  in ablations.
- An open lyric-to-melody model for Russian, or a Russian lyric-melody corpus. The open English models are
  weak: in the one independent listening test SongComposer came last (MOS 2.92, real songs 3.50,
  TeleMelody+ReLyMe 3.26). SongGLM has the best numbers but no released weights.
- Public code for Larson's forces, Margulis's model or GTTM analysis (Hamanaka).

## One direct conflict with our scorer

`score_spec.py` *penalises* repetition: `literal_repeat` counts lines that repeat an earlier line exactly,
`development` gives zero credit to an exact match, and `duration_entropy` rewards varied note lengths. The
prior art says the opposite for lines with matching syllable patterns (ROC's structure rule, ReLyMe's
structure reward, Pattison's "roadmaps", Dai 2022: real phrases use fewer distinct rhythms than random ones).
Our own n = 8 listening correlated repetition positively with Kirill's ratings. The drafters were briefed
against this scorer, so we were steering them towards "every line different", which sounds like a list of
words.

## Spike: does the melody itself mark the lyric lines?

`exp_output/song_spec/spike_lbdm/lbdm_lines.py`. LBDM boundary strength before every note (the algorithm
transcribed from AMADS, whose own function loses its result: it writes to copies of the notes), for the eight
rated drafts and for 386 Essen folk songs. Three measures: line-start strength over inside strength; of the K
strongest boundaries (K = line starts), the share at line starts; the share of inside notes stronger than the
median line start.

| Draft | Rating | Start/inside | Top-K precision (Essen percentile) |
|---|---|---|---|
| Claude en_A | 5 | 5.84 | 0.86 (97th) |
| YuE2 ru_s5 | 5 | 9.29 | 0.86 (97th) |
| YuE2 en_s5 | 5 | 4.40 | 0.43 (39th) |
| Claude ru_A | 4.5 | 5.40 | 0.57 (58th) |
| Kimi ru_A | 4.5 | 5.63 | 0.57 (58th) |
| YuE2 ru_s2 | 4 | 4.84 | 0.57 (58th) |
| Kimi en_C | 3 | 4.16 | 0.57 (58th) |
| YuE2 en_s3 | 3 | 5.65 | 0.43 (39th) |

Essen medians: start/inside 4.26, top-K precision 0.50.

- No draft breaks inside its lines more than folk songs do, so "a collection of words" is not a crude
  segmentation failure.
- The two drafts Kirill singled out ("the first one that sounds like a proper melody", "probably the best")
  are the only two whose strongest melodic breaks fall almost all at line ends (97th percentile).
- All three measures point the predicted way (Spearman +0.42, +0.44, -0.54; n = 8, none significant). That is
  more than our phrase checker managed (near zero), and it is a published model, not ours.

## Plan

**Writing (repair, not replace).**
1. Fix the scorer conflict: stop penalising exact repeats between lines whose syllable and stress patterns
   match; replace the duration-variety reward with a within-phrase motif measure (Dai 2022).
2. Add the missing lyric-fit rules, porting ReLyMe's English scorer and running it unchanged on the English
   drafts as a second grader: function words off strong beats, melodic peaks on stressed or content
   syllables, no rest or long note inside a word or short phrase, line-end contour and cadence by punctuation.
3. Put the craft rules in the drafting brief (Pattison's phrasing pages, TeleMelody's punctuation-cadence
   mapping), then a repair loop: score, list per-line violations, the LLM rewrites only those bars, rescore,
   up to three rounds. Re-ranking by these rules alone raised intelligibility from 2.94 to 3.32 in ReLyMe.

**Grading.**
4. Use melody-features for features and corpus-relative typicality instead of growing `phrase_check.py`;
   keep our code only for what is per lyric line or needs the chords.
5. Recalibrate on POP909 (pop, human phrase labels) instead of folk songs and chorales.
6. Add IDyOM surprise and uncertainty per line, and LBDM / IDyOM boundaries against line ends.
7. Listening: ROC's order (melody on placeholder syllables first, then with the lyrics), one synth for every
   draft, pairwise per line; nothing gates drafts until it agrees with more than eight ratings.

Not chosen: SongComposer, SongGLM, CSL-L2M (no Russian, no weights, or Chinese only). TeleMelody (English,
MIT, small) and ROC (the only system its authors call language-independent) stay as options if the repair
loop fails.
