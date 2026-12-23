# Blues v3: report of the fix round

92 bpm, E major, 36 bars, same form, chords and band answers as v2 (the last piano figure starts an eighth earlier). Not heard; no audio
rendered. v2's song files are unchanged; `steps/`, `rhythm.md` and `check_rules.py` moved on to v3. Answers to the review: `review/round-1/responses.md`. Rebuild and
recheck: `run_checks_v3.sh`. As before, **the band's answers are only in the `.abc`**, not in the `.lead`.

## Checks

| | v2 | v3 | v3 plain |
|---|---|---|---|
| Hard rules | 1 broken (stricter word-melody check) | all pass | all pass |
| Longest syllable | 0.87 s | 0.87 s | 0.87 s |
| Sung time over 0.7 s | 8 % | 6 % | 6 % |
| Syllables per second in a phrase | 2.12-2.63 | 2.09-2.63 | 2.09-2.63 |
| Pushed stresses | 15 % | 20 % | 20 % |
| Range after `--tessitura 67` | 67-77 | 64-74 | 65-74 |
| `score_spec` text / melody / rhythm / harmony | 0.99 / 0.89 / 0.57 / 1.00 | 0.97 / 0.83 / 0.56 / 0.99 | 0.97 / 0.88 / 0.56 / 0.99 |
| `phrase_check` lines flagged | 0 of 9 | 0 of 9 | 0 of 9 |

`phrase_check` notes that the song does not end on the home note. That is intended: the voice ends on the third and the piano on the home note.
Median syllable 0.43 s, shortest 0.22. Five off-beat consonant clusters are listed, not failed: «вму», «что», «ска» twice, «вста».

## Refusals

- Rhythm and surface, 9 lines each: bar 4 belongs to the band, as in v2.
- Plan, lines 3, 6, 9: the answer's stress pattern resembles the complaint's, as in v2.
- **New: skeleton, lines 5 and 7** (and 4 in the plain version): one structural leap over a third. Lines 5 and 7 end on a different note
  from their partner, and a variant may change only "the last bar", which here is the band's. If the band's bars were left out of the skeleton, the
  last sung bar would be the free one and lines 4, 5 and 7 could be written without the leap or judged on the notes really sung.

## Why `score_spec` gives rhythm 0.56 against the jazz's 0.78

The group is the plain mean of three numbers (`rhythm_scores` in `scripts/music_spec/score_spec.py`):

| | Blues v2 | Blues v3 | Jazz v5 |
|---|---|---|---|
| Variety of note lengths | 0.41 | 0.40 | 0.58 |
| Few equal lengths in a row | 0.79 | 0.78 | 0.77 |
| Syncopation | 0.50 | 0.50 | 1.00 |

- **Syncopation is about three quarters of the gap.** It counts notes held off the beat, but skips every stressed syllable that is an allowed push. All the
  blues' off-beat holds are such pushes (8 in v2, 11 in v3), so it counts none, and zero scores 0.5. With 1.0 there, v3 would get 0.73.
- **Length variety is the rest.** 87 of 126 notes are written eighths, because the listener rejected long vowels. The score reads written lengths, so it
  does not see that the shuffle turns those eighths into two different lengths.

So the low number mostly describes the scorer, not a fault I would fix in the song. Scoring after the shuffle and counting pushes as syncopation would be
the changes to consider in `scripts/`.

## Doubts

- «В Умке видно» needs the listener to accept Umka as a program. It is ordinary office Russian, but someone who has never heard of the product gets no other hint.
- The five remotes are never answered in the song.
- «Нажал… — а динозавр орёт» mixes past and present. That is normal in a spoken story, but a strict reader may object.
- 2.2: «э» of «этажом» is on a beat and higher than «жом». Length and position favour «жом»; an ear should confirm.
- The stanza 1 complaint still sits on two notes, E and G, with one A: 8 of 14 syllables are E. It is the riff, and it is the plainest place left.
- «Ношу на флешке новый фильм, этаж за этажом» is slightly elliptical: one carries a film "floor after floor".
- The last word is short (0.65 s) for the end of a song.
- The band's answers are still quiet in the engine (velocity 58 under chords at 80).
