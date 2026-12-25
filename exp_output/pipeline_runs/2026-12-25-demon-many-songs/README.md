# DEMON against our chain over ten recordings (2026-12-25)

Kirill: "Our general one test approach is wrong. Let's record 5-10 songs with Demon (different genres, seeds)."

Follows `../2026-12-25-demon-yardstick/README.md` (one blues). DEMON is only a yardstick: its code (AGPL) stays outside
this repository, as does the script that calls it (`~/w/yardsticks/many_songs.py`).

**Material:** ten cells, seeds 1-8: Korobeiniki rock and pop, Ode to Joy pop, Auld Lang Syne rock, the English jazz song,
the genre-scan tune as funk, disco, reggae and bossa nova, the jingle. That is **six different songs**, so six is the number that counts.
Control: our own takes with the same guide, words, caption and seeds. `dm_match` = our recipe; `dm_own` = 8 steps, their
correction on, timbre from the guide. No answers were fixed before the run, and there are twelve measures: read "chance" with care.

## Result

`results/compare.md` (made by `scripts/compare.py` from the table of recordings). At our recipe:

| | Ours | DEMON | Songs where DEMON is higher |
|---|---|---|---|
| Notes right | 0.86 | 0.94 | 6 of 6 |
| Words | 0.89 | 0.88 | 3 higher, 1 lower, 2 equal |
| Buzz number, dB (higher = more buzz) | 11.7 | 15.7 | 6 of 6 |
| AudioBox quality | 8.28 | 8.12 | 0 of 6 |

"6 of 6" comes up by chance 3 times in 100; no smaller chance is possible with six songs.

- **The one-song verdict does not hold.** On the blues DEMON kept fewer notes (79 % against 86 %). Here it keeps more in every song, typically by 8 points. With the blues: six songs up, one down.
- **Words are level.** Korobeiniki and the jingle are weak in both, so the weak spot is the words or the guide, not the program.
- **Buzz and quality number:** worse in every song. The buzz number has not followed the ear before, so this needs a listen.
- `dm_own`: the same direction, smaller for notes (5 of 6 songs), quality level.
- **Speed:** 0.32 s a take (typical, generate and decode; recordings of 20 to 66 s).

## Possible reason, not tested

More notes right together with more buzz is what a start closer to the guide would give: in most of our older runs the buzz
number rises with a later start. "The same recipe" may therefore not be the same amount of noise in both programs. If so,
this is a trade we can also choose, not a better generator. **Next step if wanted:** our chain with K = 3 and 4 on these ten cells, and the
amount of noise at the start read out in both programs.

Not listened to yet.
