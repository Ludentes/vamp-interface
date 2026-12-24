# Adversarial review of the number guide, 2026-12-24

Read in full: README, all nine chapters, claims.md, findings.md; the four earlier reviews and the triage; the version before the rework (`355ee3de`). Consulted: parameters.md, the backlog, the topic page, and the evidence documents named below. CPU only. No chapter was changed.

Short names: `math` = `docs/research/2026-12-22-ace-cover-input-math.md`, `vowels` = `docs/research/2026-12-23-long-vowels-and-barks.md`, `chiaki` = `docs/research/2026-12-23-chiaki-guide-retest.md`, `bench` = `exp_output/music_eval/report.md`, `k3` = `docs/research/2026-12-21-ace-k3-production.md`.

## Summary

| | Must fix | Should fix | Taste | Total |
|---|---|---|---|---|
| Pass 1, claims | 6 | 9 | 0 | 15 |
| Pass 2, assumptions | 1 | 7 | 1 | 9 |
| Pass 3, structure | 3 | 5 | 1 | 9 |
| **Total** | **10** | **21** | **2** | **33** |

The worked numbers are in good shape: `check_path.py` gives 215 checks and `check_generator.py` 87, none wrong. The accepted "wrong" findings of the two maths reviews that I compared with the text are fixed. **The weak part is the step from a number to advice.** Several ideas rest on a reason that our own documents contradict, and those documents are not quoted.

## The five most important problems

1. **Ideas 1 and 6 (push a word, lost-word alarm) leave out our own evidence against them.** «Умка», the word named for the push, already gets a lot of attention and is still misheard. In carved covers ACE's own word score saw nothing wrong while words were lost. (P1)
2. **"Several guide renders, keep the clearest" rests on a link that our CHiAKi test did not find.** The guide's word score was 0.67 and the covers' 0.93; the source says the first does not predict the second. The reason given (0.57 difference) measures random detail, not clearness. (P2)
3. **"The gate is wrong or too strict" is circular, and the evidence that the gate may be right is missing.** Older songs of ours pass it easily (0.69-0.80), and in the blues kappa fell from 0.48 to 0.30 when the singer became CHiAKi. (P3)
4. **"Metallic buzz" is not shown to measure buzz.** The report that made the measure says it "has no clean direction" and is "fooled by noise and vibrato". The guide uses it as a main witness against the authors' rounding and does not repeat the warning. (P4)
5. **The singer comparison shows the good half.** Same test, same table: with CHiAKi the buzz measure doubled (3.5 → 7.1 dB) and kappa fell. The chapter shows words and note starts only. (P5)

## Pass 1: the claims

### SOLID, by label

Generator: start-mix, euler, first-step, words-settled (as worded in claims.md), k-control, seven-needed, sink-empty, sink-cause, sink-harmless, sure-head, lowrank, half-strength, lora-dull, history, distil-engine. Other chapters: render-noise, cymbal, cloud-thin, guide-cut, copy-uneven, frame-reach (one frame), code-bug, code-pitch, cut-change, caption-loud, lyrics-raw, russian-rare (as a guess), ruler, ste-dead, fool-judge (as a guess). `lowrank-why` is dropped and `k-ear` is open; both are labelled correctly.

Not all of these were tested again. I tried hard to break **first-step** and could not: with the constant part of each channel removed, the likeness is still 0.920 (0.935 raw), while the song against itself shifted falls to 0.04-0.07. 12.7 % of the energy is still open after step 1 (`probe_first_step.out`).

### P1. The word push and the alarm: OVERSTATED (must fix)

> README, rank 1: "without these heads there are no words (measured); that a harder push helps is a guess"
> generator.md: "Push a chosen word («Умка») harder in those seven heads"
> README, rank 6: "tells *where*, without a recogniser"

- **Why.** Needed does not mean too weak. The push helps only if words are lost *because* the heads look away. What we have points the other way:
  - findings.md: «Умка» "gets plenty (0.61, 49th of 64) while the recogniser hears it in only 3 of 8 takes".
  - `math`, *Carved guide on jazz*: carved band and voice alone have the same ACE lyric coverage (0.90 and 0.89), but recall 0.65 and 0.82. "The alignment layers are no longer where words go missing."
  - `exp_output/fundamentals_acceptance/spike_blues_phrase/report.md`: line 1 of P60 has 2 path frames and is heard completely.
  - `vowels`, *The product name must be checked by itself*: the document finds the cause of the blurred «Умка» in the note lengths (3 + 1 eighths, «-ка» 0.23 s).
- **Fair to the idea.** Coverage did follow words where whole lines were lost (0.59 with the full band; AUROC 0.91 per line in songs from text). So it can catch a skipped line. A blurred word is another failure.
- **Also missing:** an alarm per line already exists as our node (`docs/research/2026-12-20-ace-lyric-coverage.md`).
- **Recommendation:** put these facts beside both ideas; drop «Умка» as the example; first test whether attention predicts the misses in takes we already have.

### P2. Keep the clearest guide: OVERSTATED (must fix)

> README, rank 3: "two renders with the same settings differ as much as the largest change we tested"
> singer.md: "renders differ, and the recogniser is cheap"
> latent.md: "Check the guide after encoding and decoding: are the words still clear?"

- **Why.** `chiaki`, *What it means*: "The guide's own word score does not predict the cover's here. ACE gets the words from the lyrics." CHiAKi's guide has 0.67 and its covers 0.932; Awata's guide has 0.90 and its covers 0.910.
- The 0.57 is a difference between two mels. The rough picture is 0.42 away; two pictures with independent random detail around it would be 0.42 · √2 = 0.59 apart. We measure 0.57. So the two renders look like the same sound with other grain. This says nothing about clearness.
- **Recommendation:** remove it from the ranked list, or make it a question: do eight renders of one guide give different covers at all? Put the CHiAKi sentence into singer.md; it is one of the most useful facts we have.

### P3. gate-melody: CIRCULAR (must fix)

> judges.md: "Our gate asks for 0.50, and our good songs reach 0.30 to 0.48. So **the gate is wrong or too strict for this music**."
> README, rank 2: "Set the melody gate ... from songs Kirill likes | good songs fail it today"

- **Why circular.** The songs are called good, they fail, so the gate is wrong; then the gate is set so that they pass. A limit set only from liked songs cannot reject anything.
- **Evidence left out:**
  - The limit was checked: right tunes gave at least 0.67, wrong tunes at most 0.11 (`bench`, *Gates*).
  - Our own covers of the Umka song had 0.69-0.80 (`k3`, *Result*).
  - Blues kappa: Awata 0.48, CHiAKi 0.30. In four seeds only 79-86 % of the notes had a readable pitch, against 94-97 % (`chiaki`, *Blues and English*). The gate may be hearing a real weakness.
- **The reason given is not enough.** "A perfect singer who is silent for 18 % of each note gets only 0.72": 0.72 *passes*. My probe: silence plus a slide of 1.5 semitones into *every* note gives 0.46, and with 11 % wrong notes also 0.41 (`probe_kappa_combo.out`). So style can explain a fail, but only with strong slides everywhere. Nobody measured how many slides our takes have.
- **Better idea, already in the backlog** (*Melody gate for humanised guides*): use a gate on notes, "notes right". It has a chance level (17-22 %) and it showed the blues damage (87 → 80 %).
- **Recommendation:** write "the songs or the gate: open". Replace rank 2 with the note gate, checked on good *and* bad takes.

### P4. The buzz measure: OVERSTATED (must fix)

> codes.md: "Buzz rose in all three songs and passed the limit."
> judges.md: "In a buzzing one the harmonics stand out. ... The limit is 8."

- **Why.** `bench`, *Metric set*: noise pushes the number up, ring modulation (a truly metallic damage) pushes it *down*, vibrato blinds it; verdict "has no clean direction". The limit separates a synthetic voice from ACE's.
- 13 of 16 takes of the adopted K = 2 setting fail this limit (`k3`).
- judges.md promises "some come from one verdict by ear, and we say so". The buzz paragraph does not say so. codes.md has "(limit 8)" without "provisional".
- **Effect.** In the two jazz songs the authors' rounding is otherwise level or better: ringing down (p .01, .02), English pitch and note starts up (both p .01). So the case against it is the blues tune plus this measure.
- **Recommendation:** call it "harmonics over noise, 4-8 kHz"; say that it may mean buzz, a clearer voice or a more synthetic one; mark the limit provisional in both chapters.

### P5. The singer table: OVERSTATED by omission (must fix)

> singer.md: "Awata or CHiAKi | Russian jazz | words 0.910 → 0.932; note starts on time 0.80 → 0.70"

- **Left out, from the same table** (`chiaki`): buzz measure 3.5 → 7.1 dB (blues 4.9 → 7.7, English 4.1 → 7.1); kappa 0.42 → 0.34 (blues 0.48 → 0.30); SongEval 3.72 → 4.11.
- The next row then praises 7.1 → 6.3 dB for the softer voice. The reader does not learn that Awata had 3.5.
- The chapter gives no blues row, and the blues is where CHiAKi is weakest.
- **Recommendation:** add these numbers. The licence (Awata's songs may not be sold) is a good reason for CHiAKi, so say that.

### P6. long-vowels and slow lines: UNDERSTATED, evidence missing (must fix)

> score.md: "slow lines may do part of the damage, and we have not separated the two"

- We have gone a good part of the way:
  - Holds: in the slow blues, words kept against longest note correlate 0.01, and lines with 4 s notes keep every word: "a long hold alone does not lose words" (`exp_output/fundamentals_acceptance/spike_blues_words/report.md:41-44`).
  - Lines: at the same 60 bpm, lines sung in about 9 s instead of 16 s bring recall to 0.81. That beats long lines at 90 bpm on 8 of 8 seeds, p .008 (`spike_blues_phrase/report.md`).
- One limit remains: shorter phrases also shorten the notes. So "line length and density" is well supported, not proved.
- The usable rule (warn above 11 s per line or below 1 note per second) stands in parameters.md and is missing in the chapter, the README and findings.md. The chapter offers "Warn about long vowels" instead.
- **Recommendation:** make the line rule the main lesson. Keep "no long vowels" as Kirill's taste.

### Should fix

- **swing-guide: SOFT.** score.md: "only 1.08 with the voice alone". That is the whole mix of one old jazz. The *voice* kept its swing (1.17 against 1.16 with the band); the source blames ACE's own straight band (`math`, *Revelations*). In the new jazz a voice-only guide gave 1.32 (`vowels`, *First covers*). Quote both.
- **carve-words: OVERSTATED.** mix.md: "Carving brings the words back". The chapter's own table: band 12 dB quieter 64 %, carved 65 %, and the quieter band keeps *more* swing (1.26 against 1.15). Any clearing helps; carving alone shows no gain in words. Its good result comes with the bass removed.
- **code-better: "refuted" is too strong.** The rule said "not adopted, ask the ear". Two of three songs lean the other way (see P4). Write "not adopted; mixed".
- **singer-copied: SOFT, two claims in one row.** Split it. Evidence not used: with the seven heads off, the guide still sings «флешки» and no word survives. So the words' identity comes from the lyrics. Whether the *colour* of the l can still come from the guide stays open.
- **stress-jump: prose OVERSTATED.** words.md: "Whenever it changes, it lands at about the same likeness, −0.12 to −0.18". The last row of its own table says 0.06. Then: "That matters: a stress mark is the token most heads ... stare at". generator.md removed this token's content and lost nothing (92 against 94 %). Write "may matter". Worth adding: this mark is unusually short, 0.97, and grows to 5.55 in one of the changed texts (`probe_more.out`).
- **on-time: SOFT.** judges.md: "The covers sing on time." The test compares cover with *guide*. Against the *score* only 0.70 of the note starts are on time (singer.md). Write "as on time as the guide". Also say that 18 of the 30 ms are ComfyUI's cut; findings.md says it, judges.md does not.
- **decoder-push: prose OVERSTATED.** learning.md: "**any** goal we can write as a formula on the sound can be pushed into the latent". One easy goal was tried: louder at 2-4 kHz. A gradient exists for the others; that it helps is not shown.
- **place-from-guide and k-why: SOFT.** "3 %" comes from putting silence into the start. The model never sees such a start in our work, so part of the fall may be confusion. Two heads, one take, one step. Add this limit to the chapter.
- **seven-read: SOFT.** generator.md: "Seven of them follow the sung words closely ... Almost no others do." In English four others beat one of the seven. The chapter says so 20 lines later; put "in Russian" into the first sentence.

## Pass 2: unflagged assumptions

- **More seeds repair lost words (must fix).** README: "two things matter most: what we give the generator, and which seeds we keep"; learning.md: "with 8 takes the chance that none is good is 0.10". Lost words are mostly *the same words* in every take (`probe_lost_words.out`; 8 takes per song, main recogniser):
  - Russian jazz: «будит» lost in 7 of 8, «экраны» 6, «Умка» 5, «гостю» 5.
  - Blues: «музее», «киоск» and «и» in 8 of 8.
  - English: "Umka's" and "'em" in 8 of 8, "Umka" in 7.
  - 61-78 % of all losses are words lost in at least 4 of 8 takes. New seeds rarely repair these; a new line may.
  - Some are spelling, not singing: «будит» is written «будет», «экраны, всё» is written «экран и все». So 0.94 is close to the top of this ruler, and "no difference in words" at this level is weak evidence.
  - **Recommendation:** add this to findings.md, judges.md and learning.md, and score such words by hand once.
- **"In all our covers almost every code was different ... only 0.6 %"** (codes.md; should fix). Counted on one guide. The cause is general, the number is not.
- **"That is why the chain has weak joints"** (learning.md; should fix). No measurement shows that separate training causes our faults. Write "one likely reason".
- **"No part was trained for our goal"** (README; should fix). generator.md says ACE was trained on 17 million samples "for tasks such as covers", and distilled to follow words more strongly. Write "no part was trained on our whole chain".
- **"Stress marks help when ACE is unsure ... and they cost nothing"** (words.md; should fix). The blues row (0.23 → 0.30) comes from a run whose report says "no cause is claimed". It had the guide in the start (K = 3), which is the case where the next sentence says they do little. No p-value. Not tested on a current song.
- **"It sets voice, instruments and room"** (words.md, on the caption; should fix). No source and no mark; parameters.md says "partly tested".
- **SongEval "to spot damage, not to choose the best song"** (judges.md; should fix). Right, but the reason is hidden: on 8 songs it ran *against* Kirill's taste (ρ −0.67, interval −0.98 to +0.10), and reverb raised it (`bench`). Say it, because learning.md and the rounding rule use SongEval.
- **"The stress marks ... end at 0.55"** (words.md; should fix). `probe_lyrics.out` gives 0.23 after the encoder's last normalisation. Check which one the generator reads and quote that.
- **"The guide brings the tune and the place of the words; the seed brings much of the rest"** (README; taste). Plausible, partly measured on two heads. Add *(inferred)*.

## Pass 3: structure

### Two ranked lists that disagree (must fix)

README ranks: word push, melody gate, guide renders, rounding, DCW, alarm, repaint, LoRA. parameters.md (*The settings nobody has turned*) ranks: DCW, word push, repaint, larger model, velocity limits, LoRA, retake. DCW is fifth in one and first in the other. findings.md sends the reader to the second list, README to its own. **Recommendation:** one list, in the README; the other page links to it.

### The ranking itself (must fix)

Three of the first four ideas have a reason that does not hold (P1, P2, P3), and rank 4 leans on the buzz measure (P4). README, rank 4: "buzz rose in all three songs, but the tune got worse only in the blues". That is a reason to wait, not a reason for a switch. What I would put first:

| Rank | What | Why |
|---|---|---|
| 1 | Repair the rulers: note gate, no random noise, consonants, list of misspelled words | every later test is read with them; small |
| 2 | Line rule in the composer (11 s, 1 note per second), and rewrite the words that fail in most takes | the best measured gain in words we have (0.70 → 0.81-0.87) |
| 3 | Kirill's ear on the waiting sets: rounding, CHiAKi in the blues, K = 2 or 3 | free, and it unblocks three decisions |
| 4 | DCW | the authors' default for our model; one clean test of 8 seeds |
| 5 | Repaint | the only listed idea aimed at one bad line in a good take |
| 6 | Word push | cheap, but only after the attention check in P1 |

Guides of full length (the 18 ms fix) can go in at any time.

### K = 2 or K = 3 (must fix)

generator.md: "By the rule we had fixed before the test, K = 2 stayed the default". Every take in this guide uses K = 3, and README's *Symbols* gives K as 3. The guide never says that we work against our own rule, or why. In the rounding test the same kind of rule is obeyed. **Recommendation:** one sentence: K = 3 is used since 2026-12-23, by the numbers, the blind set is unheard.

### Should fix

- **Clocks.** score.md: "All chapters use this clock." latent.md: "The times below are on the clock of the cover", 18 ms away. This sentence came with the rework. Say "all chapters before the latent".
- **Hedges lost on the way from claims.md.** `bass-swing` "a jazz setting, not a rule" is not in mix.md; in one blues the guide without bass gave 19-31 short dropouts per take, with bass 0-2 (`vowels`, *Both fixes tested*). `words-settled` "one take" is missing in generator.md.
- **Stale status.** parameters.md still lists Heun as *never tried*, in the table and in its own entry; its front page says tried and closed.
- **Findings that should change our work but are in no list:** the guide's word score does not predict the cover; the same words fail in every take; the line rule; CHiAKi's unreadable notes in the blues.
- **Too many comparisons.** The rounding test reads about ten measures on three songs. The research note says "a single p of .02 is weak"; codes.md does not. Add half a sentence.

### Taste

- README: "95.5 % of all words found" is the best of eight takes; the median is 94 %. Say which.

### What a sceptic would attack first

- **Audio ML:** the buzz measure, and "words come in through seven heads" shown only by removing all seven at once. The control of equal size answers most of the second point.
- **Statistics:** two or three songs that share one style, one guide each; recall near its top; limits set after seeing the songs.
- **Music:** a tune score that ignores the octave and may bend time by 16 s, used to judge a jazz singer; and no listening result behind most rankings.

## Did the rework hold?

- Fixed as asked, where I compared: soft l and Awata, flow loss for pitch, carve gradient, 32 % of the cells, jitter rows merged, recall without order, caption contents, first-step sentence, discriminator, walls in learning, 60 signs.
- Fixed in one place only: the `singer-copied` row (still two claims); the 18 ms in judges.md; "provisional" for the buzz limit (in findings.md, not in codes.md or judges.md).
- New trouble from the rework: "All chapters use this clock"; "whenever it changes, it lands at ... −0.12 to −0.18" beside a row with 0.06; "a perfect singer ... gets only 0.72" as a reason for failing a limit of 0.50; the reason for README rank 3.

## Verdict

**Ready after small fixes.** The walk through the numbers is sound and can be read now. Do not act on the ideas table before the ten must-fix points are done; nearly all are a sentence, a table row or a new order. No chapter needs a rewrite.

## Files

In `exp_output/number_guide/reviews/path/adversarial/`: `report.md`, `progress.md`, `probe_first_step.py` / `.out`, `probe_kappa_combo.py` / `.out`, `probe_lost_words.py` / `.out`. The lost-word probe counts a word once per take. The made-up voices use a random draw for the wrong notes (one seed).
