# Round 1: writer's responses

Lines are stanza.line of v2; fixes are in `umka_blues_v3.ru.txt` and `blues_ru_v3.lead`. `review-kimi.md` was still empty when this was
finished, so it is not answered. Nobody has re-read v3.

| # | Finding | Answer |
|---|---|---|
| 1 | 3.3 «встАвал» (Major) | **Fixed, with another tune.** «мес», «не» and «вал» start on beats, as offered; «вал» is now higher than «вста» (F#-G#) and three times as long. The offered D4 lies below the voice's floor once the tune is transposed |
| 2 | 3.3 Umka is not heard as a system (Major) | **Fixed, with other words.** «А в Умке видно: третий зал». The product brief supports seeing on the tablet which kiosk froze; it does not mention messages, so «Мне Умка пишет» would promise an unsupported feature. «В Умке видно» is how people speak of a program |
| 3 | 1.1-1.2 «ни один не тот» reads as a supply error (Major) | **Half fixed.** «В музее» is in line 1.1. «Ни один не тот» is **kept**: a grumbler's exaggeration, and funnier than «а нужный кто найдёт» (the ruling left it to me) |
| 4 | 1.3 no cause, «обычный» is padding, "old-timer" reading (Major) | **Fixed, with other words.** «Нажал на кнопку „верхний свет“ — а динозавр орёт!» He presses, and the wrong thing happens. «Включаю» puts the cluster «фкл» on a 0.22 s note. «Орёт» stays: with a button before it, the exhibit is the first reading |
| 5 | 2.1-2.2 why the flash drive (Major) | **Fixed.** «Ношу на флешке новый фильм» / «Опять на флешке новый фильм», the reader's text |
| 6 | Tune of 2.1, 2.2, 3.1, 3.2 (Major) | **Fixed, with other pitches.** See *Tune*. The offered lines use D4 (below the floor), and one spends D5 early |
| 7 | One screen instead of five remotes is never sung (Major) | **Partly fixed, the rest rejected.** 3.3 now shows Umka as the place one looks. The full promise needs a fourth stanza, which the controller ruled out; a stanza 3 about the tablet would lose the frozen kiosk, the clearest story of the three |
| 8 | 3.2 «а что за зал» | **Fixed.** «И где искать — никто не подсказал»; the filler «и» before «не» is gone in both lines |
| 9 | 3.3 «не вставал» as a boast; doctor callback offered | **Rejected.** The ruling keeps the line, and it carries the product's point: he learned the hall from his chair. «Зарыдал» is a good joke, but it hides that |
| 10 | 1.1-1.2 «НЕ тот» | **Fixed.** «Не» is now on the same low note as «тот», which lasts twice as long |
| 11 | 1.3, 2.3 «орёт», «пешком» pushed | **Kept,** as the reader allows: the stressed syllable is higher and twice as long |
| 12 | «этаж ~», «никто ~» scraps | **Fixed, in another way.** They run on from the call with no rest before them. Lengthening the note before to three eighths would give 1.09 s, over the 1.0 s rule |
| 13 | 2.3 «доктор» | **Kept,** as the reader advises |

Also raised in the answers: all nine lines open with the same rhythm. **Kept.** That entry is the song's riff; the two calls and three tails vary after it.

## Tune

- Stanza 1, complaint: «зе», «да» rise to the blue G, so the riff rocks E-G; «не» comes down to E. The words of 1.1 and 1.2 share one tune.
- 2.1 climbs: G B, then B A A B. 2.2 starts the same, then falls: B G E E.
- 3.1 leaps to B on «киоск» and ends up on B, a question. 3.2 leaps at once, on «завис», and ends in a low mutter: G E E E.
- Answers: the first syllable is now below the second, so «нажал», «зато», «а в Умке» lean the right way.
- Last line: «зал» stays up on A before the wait. The song ends on G#, the sweet third; the piano brings it home to E.

## The word-melody check

v2's copy of the jazz check already contained the rule, and v2 passed it through its exception: a weak syllable before the stressed one may
be higher if the stressed one lasts twice as long. «Вал» did, but it was pushed off the beat. The exception now also requires the
stressed syllable to be on a beat. v2 and its plain version each fail once, on «вста-вал» (`checks/word_melody_fails_on_v2.txt`); v3 passes.
The check compares neighbours inside one word only. It cannot see «э» of «этажом» in 2.2 (G on a beat, against E for «жом»).
