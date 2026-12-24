# First-reader report: the number guide

Reader: maths / computer science background, new to audio ML, amateur in music, English not first. Numbers were not checked against code. No Mermaid renderer is installed here, so diagrams were checked by reading only. Chapters were not edited.

Marks: **must fix**, **should fix**, **taste**.

## Most important findings

### The first step: "the guide decides nearly everything" (must fix)

README, *Three things*: "Most of the song is settled at the first of five steps. What the guide says there decides nearly everything. So the best place to improve a song is before the generator."

The generator chapter shows something else. After step 1 the guess is 0.935 like the finished song, but only 0.606 like the guide, and only 0.63 like other seeds. So the **seed** decides a lot at step 1, not only the guide. The second and third sentences do not follow.

Rewrite: "Most of a take is settled at the first of five steps. The guide and the seed together decide it. So two places matter most: what we give the generator, and which seeds we keep."

### Claims in the README that go further than the chapters (must fix)

- Ideas, rank 1: "the heads are proven; lost words are our main fault". The chapter proves the heads are *needed*. It calls the push "guess; done in image models". "Main fault" is not shown anywhere. Rewrite: "Seven heads are needed for the words (measured). Pushing a word harder there is still a guess."
- Rank 3: "two renders differ as much as we could measure". This has no meaning. The singer chapter says: two renders differ as much as the largest change in its table. Write that.
- Rank 8: "the only idea that remembers". A better setting or composer rule also stays. Rewrite: "the only idea that changes the model".

### The rounding test hides one result (must fix)

codes.md: "No. The blues got worse." The table shows the buzz got worse in **all three** songs (7.3→8.8, 7.8→9.6, 7.0→8.9), and all three went over the limit of 8. "Jazz and blues react differently" (codes ideas, README rank 4) is then only half true.

Rewrite: "No. Buzz rose in all three songs and passed the limit. Blues also lost words and notes. Jazz words and notes stayed about the same."

Also: "slightly wrong codes: only 0.6 % of the codes are equal" reads as a contradiction. Rewrite: "Almost every code was different (only 0.6 % are equal), but mostly by one step in a digit, so the hints stayed close (cosine 0.91)."

### Latent: the random noise changes nothing, and also changes the take (must fix)

latent.md: "the cloud is practically a point: a random choice changes nothing". Then in *Turn the knob*: "ComfyUI adds random changes to the network's inner numbers, so the same seed gave another take."

I cannot tell if these are one noise or two. findings.md suggests they are one (the sample from the cloud). Also "inner numbers" there, "guide's latent" in findings.

Rewrite, if it is one noise: "The noise is tiny (0.0003 against 1). It does not change what you hear in the guide and hardly any codes. But the generator passes it on: the same seed then gives a slightly different take (cosine 0.98-0.995). We switch it off."

### Frame 108 has different numbers in two chapters (must fix)

latent.md: "Frame 108 ... first six numbers: (0.0913, ...)", under the heading "The latent of our word". generator.md: frame 108, channel 0: guide −0.717, final −2.033. Neither is 0.0913. A reader following one number stops here. Say which latent it is (guide, final, which take), and best use the same channel-0 number as the generator, so the thread continues.

### The word's clock and shape are not carried through (must fix)

This is what I wanted most and could not get without my own sums.

- "Frame" means at least four things: 11.6 ms (singer mel), 40 ms (latent), 10 ms (CREPE, unnamed), and STFT "window". The README table puts "113 frames × 128 bands" beside "about 33 frames × 64" with no warning.
- The shape flips: latent.md writes 64×1640, its own codes diagram and all later chapters write 1640×64. Choose 1640×64 everywhere and say "rows = time".
- singer.md never gives the README's output "113 frames, 57,856 samples". Add under the phoneme table: "Together 113 frames = 57,856 samples = 1.31 s."
- singer.md outputs 44.1 kHz; mix.md says 48,000 samples per second. The change of rate is never said. Add in mix.md: "First we resample the voice from 44.1 to 48 kHz."
- mix.md diagram: 3,150,545 samples. latent.md: 3,148,800. Add: "The encoder cuts the end to a whole number of frames: 1640 × 1920 = 3,148,800."
- Judges switches to another take (`base_s6`, not `chiA_s6`). Say it in one sentence: "From here we use a twin take; its sound is close but not the same."

Proposed table for the README (one hand-sized example that fixes most of this; please check the ranges):

| Unit | Length | «флешки» (about 3.98-5.30 s) |
|---|---|---|
| singer mel frame | 11.6 ms | 113 frames |
| latent frame | 40 ms | about 99-132 |
| sound token (2 latent frames) | 80 ms | about 49-66 |
| code (5 latent frames) | 200 ms | codes 19-26 |
| recogniser step | 40 ms | letters at 4.35-4.79 |

### Learning: who can teach, and where the wall is (must fix)

- "*This answers a question from above:* yes, a judge can teach". There is no question above. Also the Judges chapter says "No judge teaches ACE". A new reader sees a contradiction.
- "Judge" has two meanings: our measuring programs (chapter Judges) and the GAN discriminator. Use **discriminator** for the second everywhere (latent, singer, learning, generator "second network").
- Rewrite: "So a network that judges can also teach, if the push can pass through it. Our measuring programs of the Judges chapter are not used this way."
- The diagram puts the wall "stops: separate training" between Encoder and Mix. But the chapter defines *frozen* as "the push may still travel through it", and mix.md gives the gradient of the mix. So separate training is not a wall there. The table puts the wall at "Guide singer → ACE". Rewrite the diagram: dotted "possible" from Encoder to Mix and from Mix to Guide singer's sound; wall between the singer's sampler and the score. State one reason for each wall: "cannot pass" or "can pass, but we do not train".
- Walls table: "New noise in every render → fix the seed". singer.md says we **cannot** fix the singer's noise yet (needs a change in OpenUtau). Say which noise is meant. Rewrite: "Generator: fix the seed. Singer: save the audio."

### Judges: two statements the reader can see are wrong (must fix)

- "the letters come later than the sounds. The recogniser waits until it is sure." In the table «и» is at 4.79 s, but the vowel of «ки» starts at 4.83; «к» 4.71 is before 4.73. Only «ф» is clearly late (4.35 against 3.98). The second sentence is a guess. Rewrite: "Some letters come later than their sounds (ф by 0.4 s), others do not. So do not read letter times as sound times."
- "on the first 3.6 seconds" — the word is at 4-5.3 s, so it is not in the first 3.6 s. Probably the phrase clip is meant. Write: "on the 3.6 s clip of the first line (from 1.8 s)", if true.

### Score: which way did the test go? (must fix)

"the same guide at 60 or 90 bpm ... words recognised 51 % → 74 %". Read in order, it says 60 bpm gave 51 % and 90 bpm gave 74 %. The row title says the opposite should happen. Write "90 bpm: 51 %; 60 bpm: 74 %" if that is right. The same table uses K before K exists; write "with 2 of 8 steps skipped (K = 2)".

### Picture `all-heads.png`: titles overlap (must fix)

The two panel titles print over each other ("average over t/On the head's..."). Shorten: "Attention on the sung word" and "Attention on one favourite token".

## Places where I got lost, by chapter

### README

- "six, then hundreds of thousands, then sixteen bits, then thousands again" (should fix). I cannot match these to anything. Sixteen bits is one code; the word has 7-8 codes. Rewrite: "On the way the word is a few notes, then a picture of sound, then 7 short codes, then 2,000 latent numbers, then sound."
- "Read the generator chapter and the front table of each other chapter." (must fix) Only score and generator have an In/Out table. Add the table to each chapter (I recommend this: In, shape, clock; Out, shape, clock) or change the sentence.
- Map diagram: dotted arrow "9. Learning" from Judges to Score (should fix). Learning says the score is a wall and no judge teaches. Remove it, or label it "we read results and change the line". Numbers in the boxes go 1,2,3,4,5,7,4,8 with 6 aside, and the files have no numbers; remove them (your own rule too).
- Ideas table (should fix): "melody gate", "DCW", "repaint", "chunk mask 2", "Heun", "LoRA" are not explained at this point. Add three or four words to each, e.g. "melody gate (the pass mark for tune)".
- Spelling (should fix): the guide says «флешки», but ACE gets «флэ́шки», the singer gets "f l e sh kj E", the recogniser writes «флешки». Say this once, here: four spellings of one word, and why.

### score.md

- Title: "a word becomes six numbers" (must or should fix). Which six? Say: "two notes × (start, length, pitch)".
- Table: "Start, beats 13.044 ... Start in the guide 4.111 s" (should fix). 13.044 beats is 5.929 s, not 4.111. Two clocks in one row. Add a column "Start in the build, s" or say "beats count from the build's start".
- "The guide starts one bar later than the build" (should fix). "Build" is not explained. Rewrite: "The full song has one more bar of intro than the guide file. The guide file starts 1.818 s later, so we subtract 1.818 s."
- Nowhere says that a note's start is the start of its **vowel**. singer.md needs this. Add one line.
- "resolves by step", "chord", "F#m7♭5" (taste). Rewrite: "Our rules allow a note outside the chord if the next note moves one key into the chord."
- "The rhythm of the score is the strongest musical knob we have." (should fix) No comparison of knobs is shown. Write "a very strong knob".
- "Here no network works yet" and later "made by rules and a language model" (taste). Write "no network of this pipeline".

### singer.md

- "The first four each have a small reader of their own ... (13.6 M each for the first three)" (should fix). Is this inside the numbers in the boxes? 3.8 M is smaller than 13.6 M, so no. Then the README's "87 M numbers" leaves them out. Say the true total.
- "weight · x + bias" (should fix). "Bias" is never explained (also latent). Add: "bias: a fixed number added at the end".
- "pitch = note + glide + deviation + vibrato" (should fix). "Glide" is not defined. "Glide: the short slide from one note to the next, 80 ms."
- "At 100 % the tune line is more human, but fewer notes sit on pitch: 89 % within 15 cents, against 100 %." (should fix) Two different "100 %". Rewrite: "With all of the deviation, the line sounds more human, but only 89 % of notes are within 15 cents. With 60 % of it, all notes are."
- Table "Difference" (should fix). Rows "20 steps" and "two renders of ours" are both 0.57; I do not see what differs between them. "differ as much as anything else in this table" → "differ as much as the largest change in this table".
- "shapes it with small filters until its mel fits the picture" (should fix). "Until" says it repeats and checks. If the vocoder runs once, write: "It shapes the wave with small filters. Training taught it to make the mel fit."
- "its second resonance moved from 2392-2555 Hz to 1165-2313 Hz" (should fix). The two ranges almost touch, so what did it show? Explain "resonance" and give medians.
- "words 0.910 → 0.932; note starts on time 0.80 → 0.70; metallic buzz" (should fix). Three measures not yet defined. Add: "(share of words heard; share of notes that start on time; see Judges)".

### mix.md

- "`voice` is smoothed over 9 frequencies and 50 ms on both sides" and "where the voice sings" (should fix). Is "sings" a time test or a cell test? If a cell has almost no voice at a singing moment, the formula cuts the band to nearly zero. The picture shows such a black hole near 4.7 s. Say it: "In a time window where the voice sings, a frequency with little voice loses most of its band."
- The table values "voice 0.257, band 16.27" (taste): say "strength of the cell (no unit)". "−29.9 dB": say against what (full scale?).
- "a bad prompt cannot be repaired by the model" (should fix). Too strong. Cut the note.
- "had holes in the pauses" (taste). Say what a hole is: silence? dropouts?
- "the guide has 1.39" (should fix) against 1.436 in the score chapter. This is the earlier jazz; say its tempo.

### latent.md

- "The filter covers 7 samples ... add all 14 products" (taste). Say "7 left + 7 right".
- "A VAE ... a middle and a width" — fine.
- Stride is defined, but no hand example shows it (see *Missing examples*).
- Picture right: four orange bars are not explained (taste). Add "orange: the four strongest". learning.md relies on them.

### codes.md

- "The digits repeat after 6 or 12 semitones. So the codes say 'G', not 'which G'." (should fix) If they repeat after 6, they cannot even say G (G and C# look the same). Rewrite: "So the codes cannot tell the octave, and sometimes not even notes 6 semitones apart."
- "Slots 0 and 2 carry the note" from 48 % right (should fix). "Carry part of the note". "The rest is texture" is not shown by the test.
- "Slot 0 weighs most here, one of the two that carry the note." (should fix) The other one, slot 2, weighs **least** (0.992). Say it.
- "Silence should give code 35,847 ... in 99.3 % of the frames" (taste): "codes", or explain.
- The diagram shows one code; the README says the word is about 7. One line: "The word covers codes 19-26; we follow code 21."
- "read the five frames" (should fix): each frame of 64 must first become 2048 numbers. Add that box.

### words.md

- "So a stress mark is more than a hint about sound" (should fix). Rows 1 and 2 change a letter (э→е), not the stress. Only rows 2 and 3 show the stress effect. Say: "Rows 2 and 3 differ only by the stress mark."
- "each learns whose stress it is" and "reach 0.34" (should fix). The picture's last point is 0.55; 0.34 is layer 6. Write "fall to 0.34 at layer 6 and end at 0.55". "Learns whose" is a reading, mark it *(inferred)*.
- "The generator evens this out before attention, by bringing keys to a standard length." (should fix) Only keys; content keeps its length. Say so.
- "loss → generator → keys and content of the seven reading heads → lyric encoder" (must or should fix). The gradient goes back through **all** cross-attention heads that read the words. The seven are only those that follow them. Rewrite: "loss → generator → keys and content in cross-attention (the seven reading heads matter most for words) → lyric encoder."
- "A by-hand look at the end of the road, the embedding table" (should fix). Nothing is by hand. And the paragraph before says we do not know if Qwen3 was trained; if it was frozen, no row gets a gradient. "« фл» gets few lessons, « the» millions" is not measured. Rewrite: "If the table was trained, only rows of tokens in a song change. Rare pieces then get few lessons."
- "sound spelling" (should fix): say "written in Latin letters as they sound (like pinyin)".
- "Neutral caption", "K = 0" (should fix): not explained.

### generator.md (the yardstick; small things)

- "«флэ́шки»" appears in *Words you need* without saying why э (taste).
- Diagram *Inside one step*: 1640×192 becomes 820×2048 and later 820×2048 becomes 1640×64. The two matrices that do this are not named (should fix).
- "Small `w` is a share. Later, big `W` is a matrix." Good; do the same for r, α, K (below).

### judges.md

- The time table has one «к»; the picture has two, the second (4.75) with chance 0.68 (should fix). Add the column.
- "the voice sits on our notes" (should fix). At 4.81-4.93 the dots are clearly below the F#4 band. Say: "except the start of «ки», which comes from below".
- "agrees with the tune in 65.7 % of the frames" after "notes right 88 %" and "95 % of frames" (should fix). Three measures of one thing. Say what "agrees" means (within how much?).
- "picked take of 8 had recall 0.92" (should fix): picked by which score? learning.md says it; say it here too.

### learning.md

- "the network must have learned them at a time when they were still inside" (taste): "them" = the weights behind slot 0? Also "a digit cannot learn" (codes.md): digits do not learn; "the network gets no push through this slot".
- "size of the push 0.963, size of the latent 49.7" (taste): repeat "size = square root of sum of squares"; say which part of the latent. "times 4.343" → "(10 / ln 10, to get dB)".
- "a push can travel from the sound back" then "medium: all parts can carry a push" for the recogniser (should fix): our recogniser reads the **separated voice**, so the separation network is also in the chain.
- "LoRA is the way to remember. Our kept takes are the training data it would need." (should fix) generator.md says a take the model made itself teaches little. Say both.

## Words used early, or with two meanings

Explain once, in the README table (should fix):

- **Used before explained:** K (score, words); cosine (latent/words/codes use it; defined in generator); correlation (singer); layer, head, cross-attention, LoRA (words); loss, flow network (singer); gradient (mix); "metallic buzz", "notes right", "recall"/"words 0.91" (singer, mix, codes, before judges); ComfyUI (never explained); OpenUtau, DiffSinger (singer); "build" (score); bias (never).
- **Two or more meanings:** frame (4); gate (mix clearance gate, judges pass mark, generator time gate, melody gate); judge (measuring program, discriminator); token (word token, sound token, code, CLS summary); encoder (sound encoder, lyric encoder, "layers that look at others"); step (Euler step, 8-step schedule, singer's 20 steps, semitone "step"); cell (mel, STFT); noise (random noise, noisy sound like "sh"); memory (356 rows, GPU memory); "words 0.9" (a score) and words.
- **Letters:** r is swing ratio and LoRA rank; α is snake and LoRA volume; "volume" is LoRA α, the time knob and loudness; x is the state, the singer's log-pitch and the sound; K (skip) / k (key). The README *Symbols* table lists only one meaning.

## Jumps between chapters

| From → to | Same shape and clock? |
|---|---|
| Score → Singer | Yes in seconds. Missing: start = vowel start. |
| Singer → Mix | No: 44.1 kHz → 48 kHz not said; 113 frames not said. |
| Mix → Latent | Nearly: 3,150,545 → 3,148,800; mono → "stereo" explained late. |
| Latent → Codes | Shape written 64×1640, then 1640×64. Time matches. |
| Codes → Generator | Yes. |
| Words → Generator | Yes (356×2048). Good. |
| Generator → Latent back | Shape flips again. |
| Latent back → Judges | Another take; separation and resampling for the recogniser only named. |
| Judges → Learning | The "question" and "judge" problem above. |

## Diagrams

No renderer here; these are from reading.

- **Likely render problem, please render and look (must fix if seen):** labels that start like a Markdown list. README `"1. Score..."` to `"9. Learning"`, singer `"1. length of each phoneme"` etc., and score edge labels `"+ 8 beats of intro"`, `"+ 20 ms"`. Newer Mermaid versions can show "Unsupported markdown: list" for such text. Removing the numbers and writing "add 8 beats" avoids it.
- Other syntax looks correct (subgraph, dotted links with labels, `-.-x`).
- **Misleading:** README map (learning arrow); learning (wall place, above); codes small diagram goes "6 digits = 1 code → 1×2048" but the text says the six **values** are multiplied (should fix: add "values" box); latent *You are here* draws C → D with no "hints" label (taste); score *You are here* is fine.

## Pictures: is "what to notice" true?

| Picture | Verdict |
|---|---|
| singer-word | True. Legend "80 ms glide" needs the word in the text. |
| mix-carving | Mostly true. Dotted lines are visible only on the voice panel, so "inside the dotted lines they fade" is hard to see; draw them on the band panels. |
| latent-reach | True. Orange bars unexplained. |
| codes-digits | True, but add: "with the authors' rounding (middle) our guide uses 7 far more than the planner does (201 of 328, planner 62 of 300)". The reader will ask. |
| words-layers | Half: 0.34 is not the end value. |
| state-steps | True. |
| attention-word | True. |
| all-heads | Caption true; titles overlap. |
| attention-two-heads | True ("two faint lines": I see more pieces, fine). |
| gradient | True. |
| judges-word | "Sits on our notes" and "letters come later" only partly true. |
| learning-decoder | True. |

## Passages to cut (taste)

- LLM notes that add nothing: score ("An LLM must learn rhythm from order alone"), mix ("a bad prompt").
- mix *The way back*: three obvious sentences; move one line to learning.
- judges: the SongEval licence sentence (belongs in parameters).
- words: "A by-hand look..." paragraph, or shorten to two sentences.
- codes: the MP3 comparison.
- generator *How ACE itself was trained*: could move to learning, which now only points at it. Keep if the chapter's approval covers it.

## Missing examples, where one helps most

- The unit ruler above (README). This is the first one to add.
- Stride and convolution in latent: sound (3,5,5,2,4,4), filter (1,1), stride 2 → 8, 7, 8. Shows "half as many".
- Kappa exists; add the same style for "recall": our 4 words, heard 3, one "partly" → number.
- Mel: one column, three bands, loudness → natural log.
- Codes: how 5×64 becomes 6 numbers, shapes only, in one line each.
- Singer flow: "30 % noise": 0.3 · noise + 0.7 · rough, with two numbers (same form as the generator's start).

## Five best things; keep them in any rewrite

- The head-off experiment with a **fair control** and the shuffled-tune column. It is the clearest proof in the guide.
- One real number followed by hand at each step: softmax table, Euler table, FSQ table, carving cell, pitch formula. Please do not replace these with summaries.
- Honest negative results: the rounding test with a rule fixed before looking, "the ruler trembles", the melody gate that is probably wrong, two singer renders that differ.
- Toy first, then "for real" (filter, LoRA, CTC, chain rule, straight-through with a slot that gets no push).
- The "Where the numbers come from / How sure we are" opening with *(source)* and *(inferred)*. It is why I could see where claims went too far.

Also very good and worth keeping: the pictures `attention-word` and `state-steps`.

## Files

- This report and `progress.md` in the same folder. No probes or scripts were written.
