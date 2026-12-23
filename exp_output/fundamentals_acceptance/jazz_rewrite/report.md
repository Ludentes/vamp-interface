# Jazz song v2: report

Status: all hard rules pass; not heard yet. 132 bpm, 32 bars plus the builder's intro and outro, G minor with a B flat major bridge.

## Lyric and rhythm, line by line

Lengths in eighths; `~` is a rest; `|` splits the two halves of a line.

| | Lyric | Rhythm |
|---|---|---|
| A | Бросьте пульты, бросьте флешки, всё в планшете, всё в одном: | ~1 2 1 2 1 2 1 2 2 ~2 \| 2 2 2 2 1 1 3 ~3 |
| | меньше бега, меньше спешки, зал за залом, день за днём. | ~1 2 1 2 1 2 1 2 2 ~2 \| 3 1 3 1 1 1 3 ~3 |
| A | Шаг направо — свет направо, шаг налево — свет туда, | as line 1 |
| | гость вошёл — витрина: «Браво, есть рассказ — тебе сюда!» | as line 2 |
| B | Связь оборвётся под вечер — зал не заметит потери: | 2 1 1 2 1 1 3 2 ~3 \| 2 1 1 2 1 1 3 2 ~3 |
| | те же портреты и речи, те же открытые двери. | as line 5 |
| A | Кто разбудит сорок залов, свет зажжёт для всех гостей? | as line 1 |
| | Кто ночами ждёт сигналов? Умка держит весь музей! | as line 2, last syllable 4, ~2 |

## Checks

### The song (`jazz_ru_v2.lead`)

Staged validators:
```
validate_plan: 0 violations
validate_harmony: 0 violations
validate_skeleton: 0 violations
validate_rhythm: 0 violations
validate_surface: 0 violations
```
score_spec:
```
jazz_ru_v2                   pass=True  text=0.95 melody=0.88 rhythm=0.76 harmony=0.90
1/1 pass the gates
1 non-dominated: ['jazz_ru_v2']
within 0.05 of best text (0.949): ['jazz_ru_v2']
within 0.05 of best melody (0.875): ['jazz_ru_v2']
within 0.05 of best harmony (0.903): ['jazz_ru_v2']
best rhythm: jazz_ru_v2
```
phrase_check:
```
exp_output/fundamentals_acceptance/jazz_rewrite/jazz_ru_v2.abc: 0/8 lines flagged
  - lines that end over the home or dominant chord: 38 % of lines (real songs: median 71 %; 4 % of real songs this low)
```
check_rules.py (every syllable: `checks/jazz_ru_v2.durations.txt`):
```

bpm 132; 122 syllables; median 0.45 s, mean 0.39, shortest 0.23, longest 0.91
share of sung time on syllables > 1 s: 0%; > 0.7 s: 2%
phrase rates 2.20-2.71 syllables/s; rests 0.45-0.91 s
stresses 60: on beats 48 (1 or 3: 36), pushed 12 (20%)
range MIDI 67-79 (12 st); --tessitura 67: shift -3, range 64-76, median 67
HARD RULES: all pass
```

### The square contrast version (`jazz_ru_v2_square.lead`)

Staged validators:
```
validate_plan: 0 violations
validate_harmony: 0 violations
validate_skeleton: 0 violations
validate_rhythm: 0 violations
validate_surface: 0 violations
```
score_spec:
```
jazz_ru_v2_square            pass=True  text=0.95 melody=0.88 rhythm=0.75 harmony=0.90
1/1 pass the gates
1 non-dominated: ['jazz_ru_v2_square']
within 0.05 of best text (0.949): ['jazz_ru_v2_square']
within 0.05 of best melody (0.875): ['jazz_ru_v2_square']
within 0.05 of best harmony (0.904): ['jazz_ru_v2_square']
best rhythm: jazz_ru_v2_square
```
phrase_check:
```
exp_output/fundamentals_acceptance/jazz_rewrite/jazz_ru_v2_square.abc: 0/8 lines flagged
  - lines that end over the home or dominant chord: 38 % of lines (real songs: median 71 %; 4 % of real songs this low)
```
check_rules.py (every syllable: `checks/jazz_ru_v2_square.durations.txt`):
```

bpm 132; 122 syllables; median 0.45 s, mean 0.40, shortest 0.23, longest 0.91
share of sung time on syllables > 1 s: 0%; > 0.7 s: 2%
phrase rates 2.20-2.71 syllables/s; rests 0.45-0.68 s
stresses 60: on beats 60 (1 or 3: 48), pushed 0 (0%)
range MIDI 67-79 (12 st); --tessitura 67: shift -3, range 64-76, median 67
HARD RULES: all pass
```

The two versions have identical words, chords and pitches (compared token by token) and the same tempo.
Control: the old song breaks 50 rules in `check_rules.py` (`checks/control_old_song.txt`).
The score stage of the builder ran for both with `--tessitura 67` (rc 0, key E minor, sung range E4 to E5); MIDI and
MusicXML are in `build/`. No voice or audio was rendered.

**The one open finding.** Five of eight lines do not end over the home or dominant chord by the checker's count. The question lines
end on a D sung over Bbmaj7 while D7 arrives beneath it, and the bridge's lines are measured against G minor although
the bridge is in B flat. Left as is: moving D7 earlier would remove the brief look into the major.

No validator refused the rhythm. Pushes are 20 % of stresses; the limit is 30 %.

## Rejected alternatives

Rhythm sets in `rhythm.md`; the other choices in `steps/`, one file per decision. Earlier complete drafts:
- `drafts/draft1_two_bar_lines/`: sixteen 2-bar lines. phrase_check flagged 15 of 16 as fragments; two plan and four
  skeleton violations.
- `drafts/draft2_bridge_leaps/`: the 4-bar lines with a bridge that jumped a sixth or more; two skeleton violations.
The build scripts there are records and do not run from that folder.

## Doubts

- Nobody has heard it. The barks are ruled out only as far as the known pattern (a lone short note before a long one).
- The strut is regular: every A opens with the same shifted half. Six times in one minute may be enough or one too many.
- Swing delays the off-beat eighths, so the slip will sound a little milder than written.
- Two-beat rests (0.91 s) occur after the A lines. They are at the limit and are silent in a voice-only guide.
- 98 % of sung time is on syllables of 0.7 s or less, all in a tight low range: closer to talking than to a ballad.
- «Браво» is an odd greeting for a showcase, and «есть рассказ — тебе сюда» is very colloquial. This is the line I trust least.
- «в планшете» begins with three consonants. It sits on a full quarter on beat 2, so it passes the rule, but it is the heaviest spot.
- «сорок залов» is a picture, not a product fact.
- A minor strut sits near the reference's mood; the chords, melody and grouping are ours, but I made no side-by-side score comparison.
