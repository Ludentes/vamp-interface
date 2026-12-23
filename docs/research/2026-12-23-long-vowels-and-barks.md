---
status: live
topic: music-generation
---

# Long vowels, barks and dropouts: the jazz listening verdict (2026-12-23)

Kirill on `exp_output/fundamentals_acceptance/listen_jazz_groove/`:
- A (voice-only guide): "19th second full loss of audio is very strange. Generally mediocre but this is more about how
  words sound and general rythm for this."
- B (band guide, vocal +4 dB): "several barking sounrd (literal barks). For exampl on 0:34"
- C (same take as made): "also has barks. General long vowels are not good. We need to fully rewrite text and more
  importantly chnage the rythm picture."

So none of the three guide types rescues this song. The words-against-groove question is parked: the song itself is
rewritten first.

## What the measurements say

**Long syllables** (from the `.lead` drafts, ties included):

| Song | Median syllable | Longest | Share of sung time on syllables > 1 s | Voice-only (modal: band) K=3 recall |
|---|---|---|---|---|
| Modal | 0.62 s | 0.94 s | 0 % | 0.95 |
| Jazz | 0.75 s | 4.0 s | 69 % | 0.81 |
| Blues (60 bpm) | 1.0 s | 3.5 s | 65 % | 0.49 |

Three songs are a pattern and not a proof, but the ear and the word scores agree. It also gives a second reading of the
blues result: a faster tempo shortened the held syllables as well as the lines, so "line too slow" and "syllables too
long" are not separated yet.

**The bark at 0:34** is in our guide. "Про-" is a lone eighth (0.25 s) after a rest and before the closed "п". In the
guide its 0.1 s levels go −40, −12, −44 dB, and ACE copies the shape. Every line of this draft opens with the same
figure: rest, one eighth at full level, then a long hold. Checked at 0:34 only; the other barks are assumed to be the
same figure.

**The dropout at 0:19** is a silence copied from the voice-only guide (`diagnosis_recall/dropouts.py`): four in that
take, and dropouts in 2 of the 8 voice-only takes. The take was picked on word recall alone; the picks need a dropout
check.

## Rules for the next drafts (first values, to be calibrated by ear)

- No syllable longer than about 1 s; a line's last syllable is at most about 1.2 s.
- No lone short note between a rest and a long note. A pickup is at least two syllables, or it leads into a note at most
  about 3 times its length.
- More syllables, in speech-like groups: about 2–4 per second inside a phrase.
- Length comes from more words or from band bars, never from a stretched vowel.
- Rank takes with a dropout check as well as word recall.

Once a rewritten song passes by ear, these become composer validators in seconds, not beats, so they hold at any tempo.

## Rhythm direction for the jazz rewrite (Kirill, 2026-12-23)

"Can we go for something like putting on the Ritz as far as general rythm goes?" Taken as a general rhythmic idea:
- a short phrase shape repeated so that its accent lands on a different part of the bar each time (groups of 3 or 5
  eighths against 4/4), then a phrase that lands square on the beat;
- clipped, talky syllables, almost nothing held, and a smoother bridge.

This is a technique and not a quotation: our own grouping, melody, words and chords, and no title or artist name in
files, captions or style names. Possible limits to watch: the jazz profile's push cap (30 %), and whether ACE follows
displaced accents, which no cover has tested.

## Pause test: band only between phrases (2026-12-23, `exp_output/fundamentals_acceptance/spike_gap_band/report.md`)

(Counts corrected below: 8, 6 and 4 of 8.) Voice-only covers of the corrected old song had a dropout before the outro in 8 of 8 takes, the gap-only band in 5 of 8,
the carved band without bass in 3 of 8. Only the carved band swings (1.33 against 1.09 and 1.02). Recall was 0.75, 0.72
and 0.67; the differences are not resolved at 8 seeds. So a voice-only guide trades a few words for holes in the sound,
which the word score does not see. For songs with rests, a carved band guide is now the first choice to test.

## First covers of the rewritten jazz

Song `jazz_ru_v2` (words before the lyric review), K=3, 8 seeds per arm, shard. Tables: `exp_output/pipeline_runs/2026-12-23-jazz/results/`.

| Arm | Median recall | Skipped lines | Takes with a dropout | Mix swing |
|---|---|---|---|---|
| r1v, voice-only guide | 0.936 | 0 | 8/8 (14-19 each) | 1.32 |
| r1d, carved band guide | 0.914 | 0 | 0/8 | 1.44 |
| r1sq, carved band, square rhythm | 0.921 | 0 | 0/8 | 1.60 |

- Recall was 0.67-0.82 on the old jazz. Words, tune, tempo and rhythm all changed, so the gain is not pinned to one of them.
- The band guide's cost in words is not resolved here (r1d - r1v: -0.021, sign-flip p 0.45). The voice-only guide drops out in every take. The band guide is the choice for this song.
- ACE keeps the displaced accents. Vocal onset strength in 4 takes per arm, relative to the take's mean: r1d takes 7.4-9.0 at the displaced-only onsets against 0.9-3.9 at the square-only ones; r1sq takes 1.5-1.9 against 5.3-7.0.
- Not checked: barks, and anything by ear.

## Blues: a sung phrase and a band answer

Spike report: `exp_output/fundamentals_acceptance/spike_blues_phrase/report.md`. Lines sung in about 2 bars with a 2-bar fill, voice-only guide, 8 seeds.

| Arm | Median recall | Against T90L (median, sign-flip p) |
|---|---|---|
| T90L, 4-bar lines at 90 bpm | 0.696 | |
| P60 | 0.812 | +0.116, 0.008 |
| P76 | 0.866 | +0.170, 0.023 |
| P90 | 0.857 | +0.161, 0.008 |

- The fills come out empty, about 40 dB under the singing, because the guide is digital silence there. The new blues needs a band guide.
- The gain is confounded: ACE's own band is also much quieter in the phrase arms.
- The composer's `rhythm` and `surface` validators refuse this phrasing, because bar 4 has no sung note near its chord.

## Correction: the dropout check was blind on sparse takes

`dropouts.py` measured silence against the take's median level. When much of a take is silent the median is itself near silence, so it reported none. It now uses the 85th percentile minus 34 dB. The verdicts on listening takes A and C stand; B shows one 0.15 s gap at 2.1 s. The carved-band takes of the old jazz do have gaps the first check missed or undercounted, so the pause test was recounted. Takes with a dropout before 64 s (whole take in brackets): voice-only 8/8 (8/8), band in gaps 6/8 (8/8), carved band 4/8 (6/8). These replace the 8/8, 5/8 and 3/8 given above.

## The product name must be checked by itself (jazz v5)

Word recall counts a lost name like any other word. In jazz v5 the take with one of the best scores (0.91) ends «мука будет
весь музей» for both recognisers. Both hear «Умка» in 1 of 8 shifted takes and 2 of 8 square ones. The sung guide blurs it
as well: in the band guides the recognisers write «умкобудит», «мумка», «унка». The cause is in the song: «ум-ка» was 3 + 1
eighths, so «-ка» had 0.23 s before «бу-». Test version v6 gives it 2 + 2. New check:
`exp_output/pipeline_runs/2026-12-23-jazz/scripts/key_words.py`; to go into `picks.py`.

Rule to test: a name the song cannot lose gets no syllable under 0.4 s and does not run into the next word.

## Blues with a band guide: words kept, holes back

Old blues 0.51. New blues v2 with the carved band guide without bass (b1d, 8 seeds): median recall 0.867, no skipped lines,
the band in the pauses at about the singing level. Every take has 8-22 short dropouts.

- The guide has them too: without the bass the blues texture is short chords with digital silence between them (11 gaps in
  the v2 guide, 29 in v3).
- A guide with the boogie bass kept has none and passes the clearance gate (`scripts/fullband_guide.py`). Covers pending.
- Whether ACE plays the written answers as written is unknown: the chroma match with the right answer (0.92) is almost the
  same as with the other answers (0.90).

Rule: run the dropout check on the guide before any cover. "No bass" is a jazz setting, not a general one.

## Both fixes tested

- **Jazz v6, even notes on the name** (v6d, 8 seeds): both recognisers hear «Умка» in 4 of 8 takes against 1 of 8 for v5.
  Recall is unchanged (0.888 against 0.889, sign-flip p 0.91). Eight seeds do not prove the gain; the direction and the
  mechanism agree.
- **Blues v3 with the bass kept** (b3f) against the comping-only band (b3d), same seeds: dropouts 0-2 per take against 19-31,
  and all but two (s1 at 11.3 s, s7 at 19.2 s) lie before the first or after the last sung note. Recall 0.900 against 0.887 (p 0.94), mix swing 2.07
  against 1.90. So for this blues the bass costs no words, unlike the old jazz, where it was not tested on a good song.
- The bursts before blues phrases are breaths: the dry guide voice has them at the same moments, 33-39 dBFS down.
- Weak spot: «Завис киоск, и где искать» is misheard in every take read (one consonant chain, «ск, и г»). A fix to try:
  «но где искать».

## Kirill's verdict on the listening set, 2026-12-23

- **Jazz A** (v6d_s7, displaced accents) and **jazz C** (v5sq_s2, all accents on beats): likes both. Possible minor
  artifacts, "but that might as well be playback". The new rhythm picture is accepted; long vowels and barks were not
  mentioned.
- **Blues B** (b3f_s3): "very good". This is the reference take for the blues.
- **«Флешки» is mispronounced**: it must be said with a hard consonant, «флэшки».

Cause of the last one, confirmed in both readers: the guide singer was given `f ly e sh ky x` (soft л), and ACE was given
the text «фле́шки». Fix 844bebfd: a small list of such words (`scripts/music_spec/pronounce_ru.py`); the singer gets
`f l e`, ACE gets «флэ́шки», and the lyric files, the score, the page and the word scoring keep the normal spelling. Other
borrowed words in the two songs («планшете», «музей», «портрет») were checked and are read correctly.

Not proven: that the recognisers would have caught this. Word recall counts «флешки» as right either way, so hard and soft
consonants stay a listening check.

## What the blues proves (Kirill's question, 2026-12-23)

"What did we prove with Blues? Syncopations, blue notes?"

| Claim | Status | Evidence (b3f, 8 seeds) |
|---|---|---|
| ACE sings the written blue third, and does not correct it to major | **Shown** | G natural in E major: 225 of 247 measured notes within 50 cents of the written pitch, 4 raised to G#. The written G# notes are sung as G# in 31 of 32, so the two are kept apart |
| The blue seventh (D) | **Not sung** | It occurs once in the song (87.4 s); 0 of 8 takes have it |
| The shuffle survives | **Shown** | Mix swing 2.07 |
| Pushed syllables (20 % of stresses) are sung as pushes | **Not tested here** | No unpushed twin was covered. The jazz pair shows ACE follows displaced accents |
| The blue notes are why it sounds good | **Not tested** | The verdict "very good" is about the whole take. The version without blue notes (`blues_ru_v3_plain`) was never sung |
| ACE plays the written band answers | **Unknown** | See above: chroma match 0.92 against 0.90 |

Method: `scripts/blue_notes.py` in the blues run, median f0 of the separated vocal over each note's middle 60 %. We wrote
plain semitones, not bends, so nothing here is about notes between the keys.

Next: cover `blues_ru_v3_plain` with the same settings and seeds. It answers the fifth row by ear and would give the
playground a blue-note lesson.

## «Флэшки»: the corrected jazz takes

New guides (`jazz_ru_v6_hard`, `jazz_ru_v6_square_hard`), cells v6hd and v6hsq, same settings, 8 seeds each.

- **The consonant changed in the covers, not only in the guide.** F2 at the start of the vowel after «л» was 2392-2555 Hz in the
  three old takes measured and is 1165-2313 Hz in the four new ones (two places per take; `scripts/hard_l.py`,
  `results/hard_l_v6h.txt`). So a hard or soft consonant can be measured, although the recognisers write «флешки» either way.
  Some mid-vowel values are formant-tracking errors; only the start is used.
- **Nothing else got worse:** median recall 0.903 (before 0.888, p 0.40) and 0.896 for the plain rhythm; no dropouts before the
  last sung note, no skipped lines.
- **Picks:** v6hd_s7 and v6hsq_s7, each with «Умка» heard by both recognisers. For listening beside the old ones:
  `exp_output/fundamentals_acceptance/listen_2026-12-23_fleshki/`.

## The corrected blues is accepted

`b3fh_s3` (Blues B's seed, hard «флэшке») replaces `b3f_s3` as the blues reference take. F2 at the vowel start fell from
2638 and 2416 Hz to 1494 and 1244 Hz; 29 of 31 blue thirds are sung as written. One recogniser misheard «а динозавр орёт»
(«один озаворет», recall 0.875 against 0.912); Kirill, asked whether the line sounds clear: "It does" (2026-12-23). So this
drop in recall was the recogniser's, not the singer's.

## The same blues without blue notes

`blues_ru_v3_plain_hard`, cell b3ph, 8 seeds, same settings. 32 of 126 sung notes differ (G to F# 26 times, G to G# 5, D to C# once),
at identical times, and the band's answers change with them. ACE sings the plain notes as written too: in the four takes
measured, 34 of 36 written G# notes are sung as G#. So the melody follows the score in both versions, and the pair is a clean
comparison for the ear.

- Recall 0.857 against 0.887 with blue notes and the same pronunciation (6 of 8 seeds lower, p 0.23): no clear difference.
- Pick: seed 3 (recall 0.91), the seed of the blues Kirill accepted. In `listen_2026-12-23_fleshki/blues_no_blue_notes.mp3`.
- Open, for the ear: do the blue notes make it sound like a blues? If yes, this pair is a playground lesson.

## The English song, first covers

Words v2 on the Russian tune (`jazz_en_v2`), K=3, cs 1.0, `jazz_swing`, plain lyrics, seeds 1-8 with two spellings of the name
sent to ACE: "Umka" (en2d) and "Oomka" (en2oo). Run archive: `exp_output/pipeline_runs/2026-12-23-jazz-en/`.

- **Words:** median Whisper recall 0.869 and 0.870; no dropouts, no skipped lines; "museum" recognised 4 times of 4 in all 16 takes.
  Recognition does not show where its stress falls.
- **The name:** with the plain spelling Whisper wrote umka/umkas in 6 of 16 places, with "Oomka" in none (oomkas, omkas, unka, wonka).
  Whisper's spelling does not say which vowel was sung.
- **The vowel measurement is void here.** It gave OO in 6 of 16 against 10 of 16, but it classified the takes' known "oo" words
  right only 39-43% of the time and called the guide's own OOM-ka "uh" twice of two. Not evidence for either spelling. The ear decides.
- **Provisional pick:** en2d_s8 (recall 0.89), the only take where Whisper wrote both "Umka's tablet runs" and "Umka wakes them".
  Beside it en2oo_s6 for the other spelling: `exp_output/fundamentals_acceptance/listen_2026-12-23_english/`.
- K=2 was not run; the recipe asks for it on new songs.
