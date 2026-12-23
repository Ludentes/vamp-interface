# Blues v2: report

92 bpm, written in E major, 4/4 shuffle, 36 bars (38 and about 99 s with the build's two-bar intro). Not heard; no audio rendered.
Rebuild and recheck: `run_checks.sh`.

**The band's answers live only in the `.abc` files.** The `.lead` format has no instrumental notes. Running `scripts/music_spec/compose.py` on the
`.lead` alone gives the same song with empty answers; use `build_song.py`, or feed the `.abc` to the build.

## Files

`rhythm.md`; `umka_blues_v2.ru.txt`; `blues_ru_v2.{lead,abc,lyrics.json,stages.json}`; the contrast `blues_ru_v2_plain.*`; `steps/`;
`checks/`; `build/` (score stage only); `build_song.py`, `check_rules.py`, `check_steps.py`, `run_checks.sh`.

## Numbers (as sung, after the 2:1 shuffle)

| | This song | Old blues, same script |
|---|---|---|
| Syllables | 126 | 100 |
| Median / mean | 0.43 / 0.43 s | 1.00 / 1.30 s |
| Shortest / longest | 0.22 / 0.87 s | 0.33 / 3.33 s |
| Sung time on syllables over 1 s | 0 % | 67 % |
| Sung time on syllables over 0.7 s | 8 % | 92 % |
| Syllables per second inside a phrase | 2.12-2.63 | 0.55-1.50 |
| Hard rules broken | 0 | 90 |

Stresses: 46 of 54 on beats, 8 pushed (15 %; the style allows 30 %). Each line is sung in 2.62 bars, the last in 2.88; the band has 3.6 s after each
line but the last. Range E4-D5, ten semitones. `--tessitura 67` moves it up 3 to G4-F5, median 67.

The rule check is the jazz's with four changes: seconds after the shuffle; a phrase may end on 0.4 s where the jazz wanted a quarter; the band's
answer must be 4-8 beats and a rest inside a line at most 1.5; consonant clusters on off-beat eighths are listed as notes and
no longer fail (three: «что», «ска», «ска»). The jazz's version would reject the 0.43 s ends of «пультов», «флешкой», «доктор» and «знает».

## Checks

- Plan 3 refusals, harmony 0, skeleton 0, rhythm 9, surface 9 (below). The same for both versions.
- `score_spec` passes: text 0.99, melody 0.89, rhythm 0.57, harmony 1.00. Rhythm is lower than the jazz's (0.78); I did not trace why.
- `phrase_check`: 0 of 9 lines flagged.
- Score stage runs for both; no chord clashes; the piano has the written answers. `check_steps.py` passes.

## Refusals, and what the validators would have to allow

- **Rhythm and surface, all 9 lines** (expected): no sung note near the chord of bar 4 (and the B7 of bars 12 and 24). To allow it: a line may declare
  its last bars as the band's; chords there need no sung note, and the "last skeleton note" is that of the last sung chord.
- **Plan, lines 3, 6, 9** (new): "parallel lines should share a melody", because the answer has the same or nearly the same stress pattern as the
  complaint. The twelve-bar template itself requires a different melody there. To allow it: skip pairs that the named template puts in different groups.
- **Worked round, not refused:** each stanza has its own melody letters (A A B, C C D, E E F). With the same letters throughout, harmony refused 15
  pairs, because "same melody, new chords" is allowed only inside one stanza. It should hold between stanzas too.

## What the blues texture lacks

- It has no answering part: bass, chords and drums play the same whether or not anybody sings. The answers here are written by hand.
- The answers play at velocity 58, fixed in `patterns.render`, under chords at 80 and backbeats at 110. They may be too quiet for a cover to pick
  up. A guide should raise them.
- `.lead` needs a way to write instrumental notes, or the answers cannot travel with the source.

## The contrast: no blue notes

`blues_ru_v2_plain`, not the straight-four version. The words, rhythm and chords are the same; every blue note (G and D), sung or played, becomes a neighbour in
the plain major scale. In a blues that is the decision a beginner hears at once. Straight fours would mostly repeat the jazz's lesson, and
the shuffle would hide part of the difference.
The chords keep their rough sevenths, so it is not a fully "clean" version. The piano's third answer (the chromatic walk down) had to
be rewritten, not only shifted.

## Doubts

- The tune is narrow on purpose. In stanzas 2 and 3 the complaint sings 10 of its 14 syllables on one note. It may sound like talking, or it may be
  dull, and a flat synthetic guide could make it worse.
- All lines have the same 8 + 6 iambic metre. The rhythm varies, but on paper it can read like a counting rhyme.
- After `--tessitura 67` the lowest note is also the median: the voice sits at the bottom of its range, and the range top is F5.
- «Нам дали» opens in the plural; "I" arrives in line 3. «Мне дали» begins on a consonant cluster in a 0.22 s note.
- «ровно пять», «обычный» and «очень» do some filling. «Обычный» is the weakest.
- «Хочу зажечь обычный свет — а динозавр орёт» needs the listener to infer that the wrong remote started an exhibit.
- «Завис» and «киоск» are staff jargon. Outside a museum «киоск» is a newsstand.
- Several lines enter with one 0.22 s syllable («э-», «ни-», «я») before one three times as long, the limit of the bark rule.
- The answers are an octave above the voice, but ACE could still sing them or drop them. No cover has tested written answers.
