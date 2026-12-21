# Feedback on the Russian MP3 set

Listeners are not named.

## 2026-12-21, a piano player

"1 и 6 хорошенькие" (1 and 6 are nice). The listener's own numbering, confirmed:

| # | file | song | mode | harness |
|---|---|---|---|---|
| 1 | umka_v3b_ru_cover | alternative («Умка, я здесь») | cover of our melody, E4 guide, dry, cs 0.7, seed 3 | kappa 0.32 (0.47 breath-free), recall 0.70, 7 lines flagged skipped |
| 6 | umka_v3_ru_plain | main («Умка светит для тебя») | plain ACE, own melody, capA_dry, seed 115 | recall 0.89; fails start level and buzz |

One liked file per song. For the alternative song the liked take is the cover of our melody, which the harness
ranked below the plain take; the 7 "skipped" lines come from the provisional RU recognition and may be partly
recognition errors. Checked against the RU cover spike (`exp_output/ace_ru_cover/`).

## 2026-12-21, a second listener

"в 1 и 3 окончания слов съедаются; 5 тоже приятная" (in 1 and 3 the word endings are swallowed; 5 is also nice).
Numbering as given by the sender: 1 = umka_v3b_ru_cover, 3 = "v3 runner up", 5 = drums.

| # | file | song | mode | comment |
|---|---|---|---|---|
| 1 | umka_v3b_ru_cover | alternative | cover of our melody | word endings swallowed |
| 3 | umka_v3b_ru_runner_up (the only runner-up in the set; to confirm) | alternative | cover of our melody, cs 1.0, seed 2 | word endings swallowed |
| 5 | umka_v3_ru_drums | main | plain ACE with drums and bass, seed 103 | nice |

If 3 is the alternative-song runner-up, both files with swallowed endings are covers of our alternative melody.
Likely causes to check: line-final syllables on short notes or cut by the next line's onset in the
`v3b_ru_c1f` rhythm; ACE shortening unstressed final syllables. Measure per-word recall of line-final words.
