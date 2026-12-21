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
