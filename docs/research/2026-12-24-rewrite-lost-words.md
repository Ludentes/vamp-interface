---
status: live
topic: music-generation
---

# New words where covers lose them: blues v4, English v3 (2026-12-24)

Kirill, 2026-12-24: "Proceed" (answer to: rewrite the failing places in the blues and the English song, then make new takes with full-length guides). This part is written before any new take exists.

## Why the places fail

Read from what the recogniser wrote for the 16 takes of the rounding test:

| Place | Heard as | Likely cause |
|---|---|---|
| «киоск, и где искать» | «киоски где», «зови в киоски» | «и» joins the end of «киоск»: another real word |
| «этаж за этажом» | «с этажом», «з этажом» | two vowels meet («за э»), so «за» loses its vowel |
| «А в Умке видно» | «вомке», «ломке», «волке» | the name has one short note and stands behind «в» |
| «В музее» at the start | «музее», «музея» | a lone «в» opens the song |
| "museum! Umka's", "see 'em, Umka" | "um cause", "um um god" | "um" stands next to "um" |
| "free 'em", "see 'em" | "free them", "free um" | clipped word on a held note |
| "old remotes" | "all remotes" | another real word |
| "Doors at ten" | "doors attend" | another real word |
| "still in it" | "stillin", "still knit" | three short syllables run together |

## Rules for words, to keep for the next song

- No small vowel word («и», «а», "at", "in") between two consonants where the joined sound is another word.
- No two vowels in a row across a word border when one of them is a word of its own.
- The product name gets a long note and a neighbour that does not sound like it; never "um" before "Umka".
- No clipped words ("'em") on held notes.

These are explanations after the fact. The new takes test the changed places, not the rules one by one.

## New words, same music

| Song | Before | Now |
|---|---|---|
| Blues 1.1 | В музее пультов ровно пять | У нас в музее пультов пять |
| Blues 2.1 | новый фильм, этаж за этажом | новый фильм наверх, весь день бегом |
| Blues 2.2 | новый фильм, этаж за этажом | новый фильм наверх — и вниз бегом |
| Blues 3.1 | Завис киоск, а где завис | Погас экран. Какой экран |
| Blues 3.2 | Завис киоск, и где искать | Погас экран. Куда бежать |
| Blues 3.3 | А в Умке видно: третий зал | Программа «Умка»: третий зал |
| English 1 | Umka's tablet runs the show | Watch how Umka runs the show |
| English 2 | Old remotes? … free 'em | Ten remotes? You'll never need them |
| English 6 | each with its story still in it | each with a story within it |
| English 7 | Doors at ten, the guests come through | Doors swing open, guests come through |
| English 8 (v3) | see 'em, Umka wakes them all for you | see them, lit by Umka, just for you |
| English 8 (v3b) | the same | see them, Umka wakes them all for you |

Five of these are the word reviewer's (`exp_output/fundamentals_acceptance/blues_rewrite/review/v4-words.md`), taken before any take with new words existed. The first versions had «Спросили Умку» (one asks a person, so the cartoon bear is back), "let Umka" (sounds like "let 'em"), "free them" ("freedom"), «фильм, опять» («пять» again) and "run by Umka" ("drop by").

## Test and pass rule

Four settings stay as in the recipe: K = 3, strength 1.0, jitter off, 8 seeds; the CHiAKi guide of the takes above, blues with the bass, English without it. Guides have the new full length. A **control** per song has the old words on a full-length guide, because the length alone changes every take.

- **A new place passes** if its really lost words (not those that only look lost) are missing in at most 2 of 8 takes.
- **A song's new words are adopted** if every new place passes, or is lost in fewer takes than the old place in the control, and the median word recall by sound and the median of right notes are not more than 0.03 below the control, with no more skipped lines and no more dropouts.
- **English line 8:** the version in which "Umka" is heard in more takes; on a tie, v3b, because it is closer to the old text.
- The ear decides last.
