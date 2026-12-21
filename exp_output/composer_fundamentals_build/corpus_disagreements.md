# When in Rome corpus: chords where harmony disagrees with the analyst

Task 14, 2026-12-21, re-measured after slice-1 review fix round 1. Fixture `tests/fixtures/when_in_rome/` (six Schubert songs, CC BY-SA 4.0).
Run: `.venv-music/bin/python -I -m pytest tests/music_spec/test_harmony_corpus.py -q -s`.

Rates: applied 39/56 = 0.696 (was 26/56 = 0.464; still just below 0.7), mixture 26/32 = 0.812, aug6 3/10 = 0.300, all 68/98 = 0.694 (was 0.561); FLOOR 0.69 (was 0.56).
Rules were not tuned to the corpus: the rise comes from the review's fixes (confirmation past restatements and a cadential six-four, no mediant reading for dominant and diminished sevenths, targets spelled from the chord's own letter).

## Patterns left

- vii°7/V going to the target over a common tone (A#dim7 -> E/B in E without the V after it in the same run, Adim7/C) reads common-tone diminished.
- An applied chord whose target follows only after a change of annotated key, or after another chord, stays chromatic (A7 in G, Edim7/Bb in Eb).
- V/vi as a major triad followed by something other than vi reads mediant or chromatic.
- Augmented sixths: Ger65 not preceded by T/S or not followed by V; an It6 spelled C7 reads as a tritone substitute; a Fr43 reads as V43/V.
- Mixture is read only in major keys: a major tonic or IV inside a minor key reads chromatic.

## Every disagreement (count, analyst's kind, piece: their figure in key as our symbol: our kind, our figure)

- 4x applied Die-schone-Mullerin-D-795-18-Trockne-Blumen: viio7/V in E as A#dim7: common_tone ct°7
- 4x applied 4-Lieder-Op-96-1-Die-Sterne-D-939: viio43/ii in Eb as Edim7/Bb: chromatic #i°43
- 3x applied Schwanengesang-D-957-05-Aufenthalt: V7/V in G as A7: chromatic II7
- 2x mixture Schwanengesang-D-957-05-Aufenthalt: IV64 in Em as A/E: chromatic IV64
- 2x mixture Schwanengesang-D-957-05-Aufenthalt: I in Em as E: chromatic I
- 2x mixture Op-59-3-Du-bist-die-Ruh: viio65 in Bb as Adim7/C: common_tone ct°7
- 2x aug6 Die-schone-Mullerin-D-795-18-Trockne-Blumen: It6 in Em as C7: tritone_sub subV7/V
- 2x aug6 Die-schone-Mullerin-D-795-12-Pause: Ger65 in Bb as Gb7: chromatic bVI7
- 2x applied Die-schone-Mullerin-D-795-18-Trockne-Blumen: V/vi in E as G#: mediant III
- 2x applied Die-schone-Mullerin-D-795-18-Trockne-Blumen: V/vi in E as G#: chromatic III
- 1x aug6 Schwanengesang-D-957-05-Aufenthalt: Ger65 in G as Eb7: chromatic bVI7
- 1x aug6 Schwanengesang-D-957-05-Aufenthalt: Ger65 in Em as C7: chromatic VI7
- 1x aug6 Die-schone-Mullerin-D-795-12-Pause: Fr43 in Bbm as C7b5/Gb: applied V43/V
- 1x applied Schwanengesang-D-957-05-Aufenthalt: viiø7/V in Em as A#m7b5: chromatic #ivø7
- 1x applied Schwanengesang-D-957-05-Aufenthalt: V65/V in G as A7/C#: chromatic II65
