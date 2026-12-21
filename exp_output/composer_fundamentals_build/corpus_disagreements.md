# When in Rome corpus: chords where harmony disagrees with the analyst

Task 14, 2026-12-21, for the slice reviewer. Fixture `tests/fixtures/when_in_rome/` (six Schubert songs, CC BY-SA 4.0).
Run: `.venv-music/bin/python -I -m pytest tests/music_spec/test_harmony_corpus.py -q -s`.

Rates: applied 26/56 = 0.464 (below 0.7), mixture 26/32 = 0.812, aug6 3/10 = 0.300, all 55/98 = 0.561; FLOOR 0.56.
Rules were not tuned to the corpus (plan Task 14 Step 4).

## Patterns seen

- An applied chord resolving through a cadential six-four (V65/V, then I64, then V) is not confirmed: the rule wants the target next.
- A held chord restated (music21 writes it once per bar; a lead sheet may write `D7 | D7 G`) leaves the first copy unconfirmed: the applied, tritone and aug6 rules look only at the very next chord. The test merges restatements; the validators would flag `D7 | D7 G` ("D7 is V7/V: it should go to G"). Candidate fix: look past repeats of the same symbol.
- vii°7/V and vii°/V (A#dim7, A#dim in E) read as common-tone or mediant: the common-tone and mediant rules fire before, or the target is not the next chord.
- Augmented sixths that the rule misses: Ger65 not preceded by T/S or not followed by V; an It6 spelled as C7 read as a tritone substitute; a Fr43 read as V43/V.
- Mixture: a major tonic (Picardy-like) or IV inside a minor key reads chromatic, not mixture (mixture is read only in major keys).

## Every disagreement (count, analyst's kind, piece: their figure in key as our symbol: our kind, our figure)

- 4x applied Die-schone-Mullerin-D-795-18-Trockne-Blumen: viio7/V in E as A#dim7: common_tone ct°7
- 4x applied 4-Lieder-Op-96-1-Die-Sterne-D-939: viio43/ii in Eb as Edim7/Bb: chromatic #i°43
- 4x applied 4-Lieder-Op-96-1-Die-Sterne-D-939: V65/V in Eb as F7/A: mediant II65
- 4x applied 4-Lieder-Op-96-1-Die-Sterne-D-939: V43/vi in Eb as G7/D: mediant III43
- 3x applied Schwanengesang-D-957-05-Aufenthalt: V7/V in G as A7: chromatic II7
- 3x applied Die-schone-Mullerin-D-795-18-Trockne-Blumen: viio6/V in E as A#dim/C#: mediant #iv°6
- 2x mixture Schwanengesang-D-957-05-Aufenthalt: IV64 in Em as A/E: chromatic IV64
- 2x mixture Schwanengesang-D-957-05-Aufenthalt: I in Em as E: chromatic I
- 2x mixture Op-59-3-Du-bist-die-Ruh: viio65 in Bb as Adim7/C: common_tone ct°7
- 2x aug6 Die-schone-Mullerin-D-795-18-Trockne-Blumen: It6 in Em as C7: tritone_sub subV7/V
- 2x aug6 Die-schone-Mullerin-D-795-12-Pause: Ger65 in Bb as Gb7: chromatic bVI7
- 2x applied Schwanengesang-D-957-05-Aufenthalt: V65/V in Bm as C#7/E#: chromatic II65
- 2x applied Die-schone-Mullerin-D-795-18-Trockne-Blumen: V/vi in E as G#: mediant III
- 2x applied Die-schone-Mullerin-D-795-18-Trockne-Blumen: V/vi in E as G#: chromatic III
- 1x aug6 Schwanengesang-D-957-05-Aufenthalt: Ger65 in G as Eb7: chromatic bVI7
- 1x aug6 Schwanengesang-D-957-05-Aufenthalt: Ger65 in Em as C7: chromatic VI7
- 1x aug6 Die-schone-Mullerin-D-795-12-Pause: Fr43 in Bbm as C7b5/Gb: applied V43/V
- 1x applied Schwanengesang-D-957-05-Aufenthalt: viiø7/V in Em as A#m7b5: chromatic #ivø7
- 1x applied Schwanengesang-D-957-05-Aufenthalt: V65/V in G as A7/C#: chromatic II65
