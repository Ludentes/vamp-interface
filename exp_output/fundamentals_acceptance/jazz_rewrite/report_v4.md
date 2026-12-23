# Jazz song v4: report of the second fix round

132 bpm, G minor with a B flat major bridge, 32 bars. Not heard; no audio rendered. v2 and v3 are unchanged.
Answers to the review: `review/round-2/responses.md`. Rebuild and recheck: `run_checks_v4.sh`.

Rhythm, chords, keys and tempo are those of v3. The pitches of both square answers in the A sections are new.

## Checks

### `jazz_ru_v4`

```
validate_plan: 0 violations
validate_harmony: 0 violations
validate_skeleton: 0 violations
validate_rhythm: 0 violations
validate_surface: 0 violations

jazz_ru_v4                   pass=True  text=1.00 melody=0.82 rhythm=0.78 harmony=0.89

exp_output/fundamentals_acceptance/jazz_rewrite/jazz_ru_v4.abc: 0/8 lines flagged
  - lines that end over the home or dominant chord: 38 % of lines (real songs: median 71 %; 4 % of real songs this low)


bpm 132; 122 syllables; median 0.45 s, mean 0.40, shortest 0.23, longest 0.68
share of sung time on syllables > 1 s: 0%; > 0.7 s: 0%
phrase rates 2.37-2.71 syllables/s; rests 0.23-0.91 s
stresses 60: on beats 48 (1 or 3: 36), pushed 12 (20%)
range MIDI 67-79 (12 st); --tessitura 67: shift -3, range 64-76, median 67
HARD RULES: all pass
```

### `jazz_ru_v4_square`

```
validate_plan: 0 violations
validate_harmony: 0 violations
validate_skeleton: 0 violations
validate_rhythm: 0 violations
validate_surface: 0 violations

jazz_ru_v4_square            pass=True  text=1.00 melody=0.82 rhythm=0.77 harmony=0.90

exp_output/fundamentals_acceptance/jazz_rewrite/jazz_ru_v4_square.abc: 0/8 lines flagged
  - lines that end over the home or dominant chord: 38 % of lines (real songs: median 71 %; 4 % of real songs this low)


bpm 132; 122 syllables; median 0.45 s, mean 0.41, shortest 0.23, longest 0.68
share of sung time on syllables > 1 s: 0%; > 0.7 s: 0%
phrase rates 2.35-2.71 syllables/s; rests 0.23-0.68 s
stresses 60: on beats 60 (1 or 3: 48), pushed 0 (0%)
range MIDI 67-79 (12 st); --tessitura 67: shift -3, range 64-76, median 67
HARD RULES: all pass
```

The two versions have the same words, chords and pitches (compared token by token). The score stage ran for both.
`score_spec` melody fell from 0.88 to 0.82: the square answers now move by thirds and fourths, not by steps. That is the
price of keeping the stresses.

## Doubts

- «Всё у вас» is plain but slightly empty; «при вас» is warmer and was blocked by the consonant rule.
- «Встанет рядом» follows «свет», so for a moment the light could be the one standing.
- «Гостю распахнуты двери» still says nothing about the network; it is there as the open museum, and for the rhyme.
- The square answers now use the same falling pairs as the shifted halves. That binds the tune, and it may also make it sameish.
- «Сейчас», «портрет», «музей» end on a low long note after a higher short one. By rule it passes; the ear decides.
