# Jazz song v3: report of the fix round

132 bpm, G minor with a B flat major bridge, 32 bars. Not heard; no audio rendered. v2 files are unchanged.
Answers to the review: `review/round-1/responses.md`. Rebuild and recheck: `run_checks_v3.sh`.

## Tune changes against v2

- End of each shifted half: 2 + 2 eighths and a quarter rest became 3 + 2 and an eighth rest (six places).
- Last note: 4 eighths became 3.
- Pitches, chords, keys, tempo and the bridge rhythm are the same as v2.

## Checks

### `jazz_ru_v3`

```
validate_plan: 0 violations
validate_harmony: 0 violations
validate_skeleton: 0 violations
validate_rhythm: 0 violations
validate_surface: 0 violations

jazz_ru_v3                   pass=True  text=1.00 melody=0.88 rhythm=0.78 harmony=0.89

exp_output/fundamentals_acceptance/jazz_rewrite/jazz_ru_v3.abc: 0/8 lines flagged
  - lines that end over the home or dominant chord: 38 % of lines (real songs: median 71 %; 4 % of real songs this low)


bpm 132; 122 syllables; median 0.45 s, mean 0.40, shortest 0.23, longest 0.68
share of sung time on syllables > 1 s: 0%; > 0.7 s: 0%
phrase rates 2.37-2.71 syllables/s; rests 0.23-0.91 s
stresses 60: on beats 48 (1 or 3: 36), pushed 12 (20%)
range MIDI 67-79 (12 st); --tessitura 67: shift -3, range 64-76, median 67
HARD RULES: all pass
```

### `jazz_ru_v3_square`

```
validate_plan: 0 violations
validate_harmony: 0 violations
validate_skeleton: 0 violations
validate_rhythm: 0 violations
validate_surface: 0 violations

jazz_ru_v3_square            pass=True  text=1.00 melody=0.88 rhythm=0.77 harmony=0.90

exp_output/fundamentals_acceptance/jazz_rewrite/jazz_ru_v3_square.abc: 0/8 lines flagged
  - lines that end over the home or dominant chord: 38 % of lines (real songs: median 71 %; 4 % of real songs this low)


bpm 132; 122 syllables; median 0.45 s, mean 0.41, shortest 0.23, longest 0.68
share of sung time on syllables > 1 s: 0%; > 0.7 s: 0%
phrase rates 2.35-2.71 syllables/s; rests 0.23-0.68 s
stresses 60: on beats 60 (1 or 3: 48), pushed 0 (0%)
range MIDI 67-79 (12 st); --tessitura 67: shift -3, range 64-76, median 67
HARD RULES: all pass
```

The two versions have the same words, chords and pitches (compared token by token). The score stage ran for both with
`--tessitura 67`.

## Doubts

- «Льёт навстречу мягкий свет» is a little literary beside «бросьте пульты».
- «В вечной спешке» opens on a doubled «в» and a «ч»; it sits on a quarter, but a synthetic voice may swallow it.
- The rest between the halves of an A line is now 0.23 s: tighter, with little room for a breath.
- «Вечер / свечи» is not a full rhyme.
- «Наш портрет» comes alive as a picture of playback, not as a claim that portraits are animated.
- The shifted figure still opens all six A lines.
