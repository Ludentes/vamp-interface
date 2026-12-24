# Maths against code: codes, words, judges, learning, front page

Review of 2026-12-24. Probes are in this folder: CPU, 32-bit, the real checkpoint, and for the rounding the authors' real library (`vector_quantize_pytorch` 1.27.21).

**Counts:** 6 wrong, 8 misleading, 8 minor.

**The rounding finding is true.** ComfyUI and the ACE authors' code really round differently. See *The rounding finding* below.

## Wrong

### W1. judges.md: how recall is counted

> "**Recall for the whole song: 0.955.** We compare word by word in order, and similar words count partly."

- **What is wrong:** 0.955 ignores order and gives no partial credit. It counts exact words, like a bag of words. The in-order, partial-credit comparison exists, but it is used only to find skipped lines.
- **Evidence:** `scripts/music_eval/textnorm.py:86-96` ("Exact-word multiset recall"), used in `evaluate.py:62`. The other method is `completeness.py:22` (`wlcs`). `probe_recall.py` on the same take: exact words without order 0.955; in order with partial credit 0.980. With the heard words shuffled, recall is still 0.955, and the in-order method gives 0.248. The misses are near misses (for example гостю, экраны).
- **Replacement:** "**Recall for the whole song: 0.955.** We count how many of our words the recogniser wrote exactly, in any order. A near miss (гостью for гостю) counts as lost. Skipped lines are found another way: there we compare in order, and similar words count partly."

### W2. judges.md: what kappa forgives, and why good songs fail

> "The voice agrees with the tune in 65.7 % of the frames, after small time shifts are forgiven."

- **What is wrong:** the shifts need not be small. The alignment (DTW) may bend time by up to a quarter of the song, about 16 s here. A key change is forgiven too. That is why a shuffled tune already gets 45 %.
- **Evidence:** `scripts/music_eval/pitch.py`, `melody(band=0.25)` and `_dtw_acc`; librosa takes the radius as a share of the length. `probe_kappa.py`: 328 frames of 50 ms = 16.4 s.

> "Swing and slides cost points that no listener would take off."

- **What is wrong (misleading):** a big cost is not named. A note frame where the voice has no pitch (consonants, gaps between words) counts as a miss. In this take that is 18 % of the note frames (`voicing_recall` 0.823). Swing should cost little: the score we compare with is already swung.
- **Evidence:** `_dtw_acc` counts every score-note frame and needs a voiced one for a hit. `probe_kappa.py`, a voice with perfect pitch and timing: the first 18 % of each note silent gives kappa 0.72, 25 % gives 0.59. A 0.1 s scoop on every note gives 0.73. Everything 80 ms late gives 1.00.
- **Replacement for both:** "The voice agrees with the tune in 65.7 % of the note frames, after the best stretching of time (up to 16 s) and the best key." and "Consonants and gaps have no pitch and count as misses: a perfect singer who is silent for 18 % of each note gets only 0.72. Slides into the notes cost about as much."

### W3. words.md: the neighbour test

> "A test: we changed the word *before*, «пу́льты» into «но́ты». Our «фл» stayed 0.998 the same. So the neighbours fine-tune a token; they do not redefine it."

- **What is wrong:** «пу́льты» is not the word before; «бро́сьте» stands between. And the conclusion fails in the same test: the stress mark of our own word goes from 1 to −0.18. The script printed only «фл», «э» and one late token.
- **Evidence:** `trace_words.py`, `other_first_word`. `probe_lyrics.py`, `probe_more.py`:

| Change | «фл» | «э» | stress mark | «шки» |
|---|---|---|---|---|
| пу́льты → но́ты (the chapter's test) | 0.998 | 0.998 | **−0.18** | 0.999 |
| пу́льты → ка́рты | 0.998 | 0.998 | 1.00 | 0.999 |
| the word directly before: бро́сьте → си́ние | 0.950 | 0.972 | −0.17 | 0.990 |
| the word directly before removed | 0.894 | 0.923 | −0.16 | 0.962 |
| «флэ́шки» alone in the song | 0.21 | 0.20 | 0.06 | 0.28 |

- **Replacement:** "A test: we changed a word two places before, «пу́льты» into «но́ты». «фл», «э» and «шки» stayed 0.998 the same or more. But the stress mark of our word turned round completely (−0.18). A letter token keeps most of itself when one neighbour changes; a stress mark may not. With no other words around it, even «фл» is only 0.21 alike."
- **Worth a line in findings.md:** this stress mark is the token most heads stare at. A change two words away can flip it.

### W4. words.md: long caption rows are not evened out

> "The generator evens this out before attention, by bringing keys to a standard length."

- **What is wrong:** only the *keys* are brought to a standard length. The *contents* are not. After the caption row gets its small share, its content is about 30 times longer than a lyric row's.
- **Evidence:** `ace_step15.py`, `AceStepAttention.forward`: `k_norm` on the keys, nothing on the values. `probe_caption.py`, first step, layer 3: caption gets 1.4 % of the attention; content length 335 against 10; the caption part of the answer is 131 long, the lyric part 108. Layers 2-6: the caption part is 0.6 to 1.2 times the lyric part.
- **Limits:** most of the caption part is the same at every moment (58-95 % of its energy) and points against the lyric part (cosine −0.5 to −0.98), so much of it cancels. In the **seven reading heads** the caption really is small: 0.0-0.9 % of the attention, and an answer 0.00-0.23 times the lyric one. So "the caption does not disturb the reading heads" stands.
- **Replacement:** "The generator evens this out for the keys, so a long row does not win attention. The contents keep their length: a caption row carries about 30 times more than a lyric row."
- **Same trouble in** "In the layers that read the words, only 1-2 % of the attention goes to the caption" → add: "That small share still brings an answer about as large as the words' one, because caption contents are long. Only the seven reading heads almost ignore the caption." `findings.md`, *The caption hardly competes…*, needs the same note.

### W5. README.md: what the first step decides

> "**Most of the song is settled at the first of five steps.** What the guide says there decides nearly everything."

- **What is wrong:** the first sentence is measured, the second is not, and our own numbers speak against it. All seeds get the same guide, yet the first guess of one seed is only 0.63-0.64 like the finished takes of other seeds, and 0.606 like the guide. The noise decides a lot at that step.
- **Evidence:** `generator.md`, *What each step decides*; claim `first-step` in `claims.md`.
- **Replacement:** "**Most of the song is settled at the first of five steps**, by the guide and the noise together. The guide brings the tune and the place of the words; the seed brings much of the rest. So improve the score, singer and mix first, then make several takes."

### W6. learning.md: the loss of the pitch and tension networks

> "| Guide singer: length, pitch, tension | do what the recorded singer did | difference, squared or similar *(source)* |"

- **What is wrong:** true for length only. The pitch and tension networks are flow networks too, like the acoustic one. They walk from noise and learn with the flow loss.
- **Evidence:** DiffSinger `configs/variance.yaml:55` (`mse` for length), `:116` (`diffusion_type: reflow`); `training/variance_task.py:162,174` (`RectifiedFlowLoss`). CHiAKi's own files agree: `pitch.onnx` and `variance.onnx` have an input `steps`, `dur.onnx` has none (`probe_singer_inputs.py`). Also `docs/research/2026-12-21-diffsinger-voicebank-architecture.md`, items 3-4.
- **Replacement, two rows:** "| Guide singer: length | give each sound the recorded length | squared difference *(source)* |" and "| Guide singer: pitch, tension and breath | walk from noise to the recorded curve | flow loss *(source)* |". `singer.md` says "the difference from the recorded singer" for all three and needs the same change.

## Misleading

### M1. codes.md: slot 0 and the note

> "Slot 0 weighs most here, one of the two that carry the note."

- The other note slot, slot 2, weighs *least* in the same table (0.992). And the steps are not equal: one digit is 0.286 in slots 0-2 and 0.5 in slots 3-5.
- **Evidence:** `probe_fsq.py`, all 328 codes, median: 0.966, 0.985, 0.987, 0.979, 0.978, 0.978. With the same step in value (0.5): 0.954, 0.959, 0.959, 0.979, 0.979, 0.978.
- **Replacement:** "Slot 0 weighs most here. Slot 2, the other one that carries the note, weighs least, so this table does not show where the note is. The steps also differ: one digit is 0.29 in the first three slots and 0.5 in the others."

### M2. codes.md and the rounding note: words in the blues

> "| Russian blues | 89 → **85 %** |" and, in the note, "The blues lost words and tune."

- The second recogniser does not confirm the loss of words: Whisper 0.89 → 0.88 (p .44). The same table file has it; neither text says so. The loss of tune is solid.
- **Evidence:** `exp_output/number_guide/rounding/blues/results/table.md`.
- **Replacement:** "The blues got worse: clearly in the tune, and in the words for one recogniser (89 → 85 %) but hardly for the other (89 → 88 %)."

### M3. words.md: the stress mark and our own word

> "So a stress mark is more than a hint about sound: the model gets *other pieces*."

- For our spelling it is not so: «флэ́шки» and «флэшки» have the same pieces, plus the mark. In the table two things change at once, э/е and the mark.
- **Evidence:** `probe_tokens.py`: « фл»+«э»+´+«шки» against « фл»+«э»+«шки». Other words do change: « б»+«рос»+«ьте» → « б»+«ро»+´+«сь»+«те».
- **Replacement:** add the row "| флэшки | « фл», «э», «шки» |" and write: "So a stress mark is often more than a hint about sound: in «фле́шки» or «бро́сьте» the model gets *other pieces*. In our «флэ́шки» it only adds the mark."

### M4. words.md: Latin spelling is not untested

> "| Latin spelling for single words | ACE learned sound spelling for other scripts | small | idea, untested |"

- Latin spelling of whole Russian lyrics was tested (plain ACE, no guide). With accents, recall fell to 0.40 (plain text 0.72); without accents it made no difference. The report says never to feed romanised Russian.
- **Evidence:** `exp_output/ace_stress/report.md`, *Answer*, item 3 and *Recommendation*.
- **Replacement status:** "idea; whole lyrics in Latin letters were tested without a guide and did not help (with accents, words 0.72 → 0.40)".

### M5. words.md: the way back

> "loss → generator → keys and content of the seven reading heads → lyric encoder"

- The push comes through all 384 cross-attention heads. All of them have keys and contents from the lyric rows, and most look mainly at a lyric token. Nobody measured the share of the seven.
- **Replacement:** "loss → generator → keys and content of all 384 cross-attention heads → lyric encoder. How much comes through the seven reading heads we have not measured."

### M6. learning.md: why digits past the limit exist

> "The network must have learned them at a time when they were still inside *(inferred)*."

- Not needed. The six numbers come from one matrix shared by all codes. Its row for slot 0 still gets a push from the 128 of 328 codes that are inside the limit, and that can carry the others past it at any time.
- **Evidence:** `probe_fsq.py`, last line.
- **Replacement:** "The matrix behind slot 0 still learns, because it is shared: 128 of our 328 codes are inside the limit and give it a push. Only code 21 has no say."

### M7. learning.md: two walls that are not walls

> "| Guide singer → ACE | made by other people, trained apart |" and "| New noise in every render | the same input gives another output |"

- These are reasons why nobody trained it, not places where a gradient stops. The vocoder, the mix (adding and scaling) and ACE's encoder all have slopes. Noise is only an added constant once it is drawn; the generator is trained through fresh noise every time. The real walls are the choices in the score, the rounding, and finished text.
- **Replacement:** split the table: "**The push cannot pass:** score, rounding, finished text, 'I like it'. **It could pass, but nobody does it:** guide singer → ACE (separate programs), new noise (fix it, and the push goes through), five generator steps (memory)." In the diagram the x between Encoder and Mix should be "possible, never done".

### M8. learning.md: "one percent"

> "So one percent of change in the right direction gives two decibels."

- The 1 % is measured against 46 frames (1.84 s), but 95 % of the step's energy lands in five. There it is 2.9 % of the latent.
- **Evidence:** `trace_learning.py` (`a0, a1 = 85, 131`); `probe_more.py`.
- **Replacement:** "So a step of one percent of this 1.8 s piece, which is about 3 % in the five frames where it lands, gives two decibels."

## Minor

- **m1. codes.md**, "because most digits miss by one". 54 % of the digits differ and *none* by more than one. Better: "because no digit misses by more than one".
- **m2. codes.md**, "In our 328 codes, 291 are different." The list says it was made with ComfyUI's rounding; 291 is the authors'. ComfyUI's is 289. The hint numbers "−0.175, 1.992, 0.855" are also the authors'; our cover got −0.547, 1.688, 0.691. Say which.
- **m3. codes.md**, "multiplied by a 6 × 2048 matrix" and "by a 2048 × 6 matrix". Both also add a constant (26,630 numbers = two matrices + 6 + 2048). Add "plus a constant".
- **m4. judges.md**, "from a list of 59 letters and signs, or a blank". The list has 60 with the space, plus the blank: 61 chances (`probe_gigaam_vocab.py`). Better: "59 letters and signs, a space, or a blank".
- **m5. words.md**, "The stress marks drift apart and reach 0.34". That is after layer 7 of 8; after the last layer they are back at 0.55. It is 20 of the 40 marks. "Each learns whose stress it is" is a guess: mark it *(inferred)*.
- **m6. words.md**, "only the rows of tokens that occur get a gradient". True only if the table was trained, which the paragraph itself says is unknown. The point about few lessons holds for the lyric encoder. Add "if the table was trained at all".
- **m7. README.md**, "0.955 of all words found". From `base_s6`, the take without jitter, not from the example `chiA_s6`. Add a note.
- **m8. judges.md and codes.md**, "Notes right": 88 % in one, 89 % in the other, for the same eight files. Scoring them twice gave 0.880 and 0.892 (blues 0.877 / 0.873, English 0.888 / 0.876), so the pitch noise moves this median by about one point too. Say so next to the 89 → 91 and 88 → 91.

## The rounding finding

**True, and checked against the real library, not only by reading.**

- Authors: `acestep/models/turbo/modeling_acestep_v15_turbo.py:1199` builds `ResidualFSQ(dim, levels, num_quantizers)`. In the library `bound_hard_clamp=True` is the default and is passed to every FSQ layer, which then clips. ComfyUI's `ResidualFSQ` takes the argument, does the soft squash, but its `FSQ.bound` always uses `tanh`.
- `probe_fsq.py` loads ACE's weights into both. Code 21: 7,4,2,3,0,4 = 52,903 against 6,4,2,3,1,3 = 42,662. Same codes 0.3 % (0.6 % in 16-bit). Hints 0.909 alike. Silence: 99.3 % code 35,847 against 0 % (35,918).
- For inputs from −50 to 50 ComfyUI reaches only digits 1-6 in the 8-level slots; the library reaches 0-7. The 5-level slots reach all digits in both.
- "Plain songs are not touched" and "every cover, stock node or ours" are right (`model_base.py:2697-2718`, `cover_core.py`).
- One limit to state: the authors' files ask for library version 1.27.15 or newer. Which one they trained with is not known. The silence and planner tests cover this gap.

## Checked and right

- **codes.md:** shapes, two layers, learned token in front, 105 million twice; every row of the rounding table; the by-hand example; the code number; 64,000 codes, 16 bits, 80 bits per second, 4000 times; tanh(1.142) = 0.815 → 6.35 → 6. A changed digit moves only frames 105-109 (the trace checked only the later frames; I checked both sides). Probe numbers 48 / 18 / 14 % and the 6 and 12 semitones match `2026-12-21-ace-direct-conditioning.md`.
- **Gradient of code 21, redone** through the authors' library: raw push 0, −0.264, −0.160, −0.015, 0.088, 0.032; loss 2.054. Finite differences on the six values agree to three digits. The chain in the table is right. (The loss is the *mean* squared difference.)
- **words.md:** lyrics use only Qwen3's table, the caption all layers (`ace15.py:343-347`); 269 + 1 + 86 = 356; the token cuts shown; 405 million; the layer curve; lengths 6.2 and 173. The *Turn the knob* table agrees with its four sources. Half of non-Roman lyrics in sound spelling: report, section 2.3; Russian is not named, but Cyrillic is a non-Roman script, so it may be included.
- **judges.md:** CTC reading rule; losses and 3.6 s; noise of up to 0.2 semitones (torchcrepe `dither`, triangular) as the only cause of the wobble; kappa arithmetic; buzz, ringing and click definitions and limits; SongEval 2,399 songs and 16 annotators; the timing test (a separate pitch measure also puts this take 0.05 s early).
- **learning.md:** chain rule, GAN and CTC examples; HiFi-GAN 2 and 45; 0.2 for the rough picture; decoder promise 0.963 · 49.7 · 0.01 · 4.343 = 2.08 dB; 0.75⁸ = 0.10; 0.92 against 0.84 (one of four such tests, the smallest gain).
- **README.md:** sizes of the networks, 60 times smaller, frames, codes and samples per word; seven of 384 heads.

## Not checked

The decoder gradient was not run again (only its arithmetic). Figures were not redrawn. SongEval's training loss is not in the paper text we saved, so "difference to the marks *(source)*" has no source there.
