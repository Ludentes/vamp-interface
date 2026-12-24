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

## Results

40 covers: 8 per column, none with a skipped line or a failed gate. Tables: `exp_output/pipeline_runs/2026-12-24-rewrite/results/places.md` and `rank.md`.

| Median | Blues old | Blues new | English old | English v3 | English v3b |
|---|---|---|---|---|---|
| Word recall by sound | 0.906 | **0.975** | 0.902 | 0.933 | 0.944 |
| Notes right | 0.865 | 0.857 | 0.867 | 0.881 | 0.881 |
| SongEval | 4.10 | 4.12 | 4.23 | 4.22 | 4.17 |
| Holes in the sound, 8 takes together | 4 in 3 takes | 5 in 3 takes | 0 | 0 | 0 |

Difference in recall, permutation test over all splits: blues p = .0005, English v3 p = .018, v3b p = .37 (two of its takes are weak).

| Blues place | Old, lost in | New, lost in |
|---|---|---|
| 1.1 У нас в музее пультов пять | 5 of 8 | 0 |
| 2.1 наверх, весь день бегом | 6 | 0 |
| 2.2 наверх — и вниз бегом | 8 | 0 |
| 3.1 Погас экран. Какой экран | 2 | 2 («игра») |
| 3.2 Погас экран. Куда бежать | 7 | 0 |
| 3.3 Программа «Умка» | 5 | 1 |

| English place | Old, lost in | New, lost in (v3 / v3b) |
|---|---|---|
| 1 Watch how Umka runs | 6 of 8 | **7 / 7** ("anka", "unka", "uncle") |
| 2 Ten remotes | 4 | 1 / 0 (the script counts 3 for v3: twice the recogniser wrote "10") |
| 2 You'll never need them | 6 | 0 / 0 |
| 6 with a story within it | 1 | 0 / 0 |
| 7 Doors swing open, guests | 8 | 1 / 6 ("sling", "guess the show") |
| 8 see them | 7 | 0 / 0 |
| 8 Umka, last line | 7 | 6 / 6 ("uncle") |

**Verdict by the rule above:**

- **Blues v4: adopted, waiting for the ear.** All six places pass (at most 2 of 8). One point is not clean: the rule says "no more dropouts", and there is one hole more over eight takes, in the same number of takes. The best take has none.
- **English: not adopted as it stands.** The first "Umka" is still lost. Every other place is lost in fewer takes. The two endings tie on the name, so v3b by the rule. The line 7 difference between v3 and v3b is odd, because their words there are the same: with 8 takes such numbers can differ a lot.
- **The name in English is not a problem of its neighbours.** Two new places with other neighbours did not help. Even in the guide's clean voice the recogniser writes "unka" and "bunker", or loses the name (`results/voice/`). It does not know the word, and "mk" easily becomes "nk". So these numbers cannot say whether a listener hears "Umka": that needs an ear. An earlier test with the spelling "Oomka" did not help either.

**Still weak:** «а динозавр орёт» in the blues: «орёт» is lost in 6 of 8 old and 6 of 8 new takes. It was just under the limit in the rounding test, so it was not on the list. It is the next place to rewrite.

**Tools:** `scripts/music_eval/rank.py` ranks takes (skipped lines, name, holes, gates, lost words, notes right); it replaces `picks.py` for new songs. `exp_output/pipeline_runs/2026-12-24-rewrite/scripts/places.py` counts lost places.

**To fix in the bench:** the recogniser's "10" does not match "ten".

Listening: `exp_output/fundamentals_acceptance/listen_2026-12-24_new_words/`.

## Kirill's verdict on the English, and the synthetic voice (2026-12-24)

"I hear Umka. Voices are a bit synthetic though (more so than russian). Not critical but still"

- **The name is clear to a listener**, so the English words are adopted (v3b; heard take `en_v3b_s2`). The recogniser cannot write "Umka": in English, a lost name is no reason to reject a take.
- **More synthetic than the Russian.** Our buzz number (`hf_hnr_db`, how far the harmonics stand out at 4-8 kHz; higher = more synthetic, a hint only) does not show this between the languages: medians 9.1 (English v3b) and 9.0 (blues v4). It does put the heard English take high in its group (10.1; group 8.6-10.1).
- **A lead: the guide's voice.** Old English words, bench 1.4, medians of 8 takes: Awata 4.1, CHiAKi softer 5.6, CHiAKi plain 7.1. In the blues Awata 4.9, CHiAKi plain 7.7. So covers carry the guide singer's sound, as found on 2026-12-21. Not shown: that a lower number sounds better here. Next test, if wanted: the new English words with CHiAKi plain, CHiAKi softer and Awata, by ear. Awata only as a comparison: it may not be sold.
- **Why English suffers more is not known.** Guesses, untested: the voice bank's English sounds; the higher tempo and shorter notes; the swing caption.

**Correction to bench 1.5:** switching off the pitch reader's random noise also raised the buzz number. Nine takes scored with both versions rise by 0.7 to 1.9 dB (`results/buzz_check/`): the order of the three groups stays. So buzz numbers from 1.4 and 1.5 must not be compared, and the limit of 8, set on the old scale, now fails takes it used to pass. It needs a new limit from takes judged by ear.

## Three guide voices on the new English words

Kirill: "Please do". Same words, notes, settings and seeds; `scripts/voices.sh` in the run folder. Medians of 8 takes, bench 1.5; no skipped lines, holes or failed gates in any.

| Guide voice | Buzz (lower = less synthetic, a hint) | Ringing, dB | Words by sound | Notes right | SongEval |
|---|---|---|---|---|---|
| CHiAKi plain | 9.1 | 7.2 | 0.944 | 0.881 | 4.17 |
| CHiAKi softer | 7.8 | 7.5 | 0.933 | 0.897 | 4.19 |
| Awata | 5.3 | 6.5 | 0.962 | 0.879 | 4.06 |

The buzz order is the same as on the old words, and every Awata take is under every CHiAKi take. Words and tune hardly change. The ear decides: blind set A, B, C with seed 2 of each in `exp_output/fundamentals_acceptance/listen_2026-12-24_english_voices/`.

### Verdict on the three voices, and the tremble

Kirill, blind: "A and C are good. B is decent. B and C have a very slight tremble problem that is the source of 'synthentic'". Key: **A = CHiAKi plain, B = CHiAKi softer, C = Awata**.

- **English guide voice is now CHiAKi plain** (recipe): good, the only one without tremble, and it may be sold with a credit. This is one seed and one song.
- **The buzz number was wrong as a guide:** A has the highest value (10.1) and is one of the two best; B is lower and the weakest. Do not choose voices by it.
- **A is the same take as `english_new_words.mp3`, which had sounded "a bit synthetic" an hour earlier.** So the first remark is not explained by the tremble in B and C alone.
- **Measured** (`scripts/tremble.py`, `tremble_notes.py`): shaking of pitch and loudness on held notes. Over all notes the takes do not differ (pitch at 3-20 Hz, median 15.5, 15.8 and 14.7 cents), so our numbers do not confirm the tremble. On a few short notes (0.45 s) B and C do shake more than A, mostly at about 6 Hz: 6.4, 19.4, 26.7, 48.5 s. These are the top of 42 notes, picked after looking, so only places to listen to.
- **Guess, untested:** we add vibrato of 5-6 Hz to every guide note of a quarter or longer (`add_vibrato.py`). At 132 bpm a quarter lasts 0.45 s, room for two or three waves: that can sound like a tremble instead of vibrato. But A's guide has the same added vibrato, so it cannot be the whole cause. Test: guides with vibrato only on notes over about 0.7 s, or with none. Kirill's verdict of 2026-12-21 already said the added vibrato is not needed in English.

### One listen is not enough

Kirill, on hearing that A was the same take: "Hmm. This maybe a proof that one listen from me is not reliable."

It is one case, not a proof, but a clear warning. The same take was "a bit synthetic" next to the Russian songs and "good" next to two other English voices. The comparison around it changed (and 0.2 dB of loudness), not the take. So a verdict is partly about what was heard beside it. This holds for any listener.

**Rule from now on, for choices between close versions:**

- Blind, same seed, same loudness, as in this test.
- One version is in the set twice, under two letters. If the two get different verdicts, the set decides nothing.
- A setting changes only when a second set, with another seed and another order, says the same.
- Big faults (a bark, a hole, a wrong word) still need only one listen: they can be checked at the named second.

**Settings that rest on one listen, so provisional:** CHiAKi plain in English (it also has the licence on its side), plain before softer, the pitch-model settings of both languages, and the tremble in B and C. Not affected: words and tune, which are counted by programs over 8 takes.
