# Reader review: docs/number-guide/generator.md

I read the chapter once, top to bottom. I then redid the sums by hand and checked my doubts against `trace.pt`, `quoted.json`, the scripts, ComfyUI's `ace_step15.py`, the K=3 study and the ACE paper. I changed nothing in the chapter or in git.

**Verdict.**
- The path is clear, and the printed sums I could redo are right: the Euler table, the attention shares, both toys and the token counts.
- The first half teaches well. The reader gets lost in three places: "Inside one step" (too compressed), the backward section (chain rule never shown), and wherever one letter or word has two meanings.
- One figure mismatch is a real error (first finding).
- Two items the plan requires are missing: a before/after example of a control, and shapes on the diagrams.

## Important

**1. Two figures show a different step than the text around them.**
- `all-heads.png`, `attention-two-heads.png` and "44 % of its attention" come from the **third** step (t = 0.643). `trace_generator.py` line 78 saves `xattn_full` at the "third evaluated step", and I confirmed it matches step 3 exactly.
- The worked example and `attention-word.png` are from the **first** step. The chapter never says so, and a reader will assume the first step everywhere.
- Fix: redraw from step 1, or add to both captions: "This picture is from the third step (t = 0.643). The worked example above is from the first."

**2. "The song is nearly decided at the first step" seems to contradict the figure just above it.**
- The figure still looks like noise after step 3. The figure shows the *state*; the table shows the *guess*.
- Add: "The picture above shows the state, which still contains noise. This table shows the guess, with the noise taken away. After the first step the state still looks like grain, but the guess is already close to the end."
- Row 5 is 1.000 by construction. Add: "The last row is 1.000 because the last step walks all the way to the guess."

**3. Cosine 0.935 and 0.55 have no baseline ("how do you know that is high?").**
- I measured one: the final song against itself shifted by 2 to 33 s gives 0.25–0.29. The final song against the shifted guide gives 0.22–0.24.
- Add: "For scale: the song compared with itself shifted by a few seconds gives about 0.27, and with the shifted guide about 0.23. So 0.55 is a real likeness and 0.935 is very close." Add these numbers to `quoted.json` first.

**4. Letters and words change meaning.** This caused most of my second readings.

| Symbol or word | Meanings in the chapter | Proposed fix |
|---|---|---|
| `v` | velocity; attention value ("w_i v_i"); both in the backward part | Call the value `c_i` ("content") |
| `x` | state of the song; one token; toy input | Use `h` for a token inside the network, so `q = W h` |
| `k`, `K` | step number; steps skipped; key; mask box in the diagram | Rename the step number `n` and the mask box `M` |
| `w`, `W` | share; matrix | Say once: "small w is a share, big W is a matrix" |
| "score" | written music (first map); attention match | Call the first "Written notes" |
| "key" | attention label; musical key | "Not a musical key" |
| "token" | piece of text; 80 ms of sound | Always write "sound token" or "word token" |
| δ | push at the query; y − target in the toy | "In this toy the push at the output is δ = y − target" |

**5. Words used without explanation.** Add a short box, "Words you need", before *You are here*:
- **ACE**: the music generator. **CHiAKi**: the synthetic singer that sings our guide.
- **Guide**: a rough recording with the right notes and timing. **Cover**: the final song ACE makes from it.
- **Take**: one result. **Seed**: the number that chooses the noise.
- **G4, F#4**: note names. F#4 is one semitone below G4, so the word steps down a little.
- **Codes**: the guide rounded to a small set of values (see the codes chapter).
- **Lyric token**: a piece of text, often 1–3 letters. «флэ́шки» is four tokens: «фл», «э», the stress mark, «шки».
- **Layer**: one round of processing. The generator has 24, one after another.
- **Stress mark**: the sign ´ that tells which vowel is strong.

Also unexplained where first used: "correlation", "16-bit numbers", "chain rule", "learning rate" (first seen in the gradient caption), "critic", "jitter" (only in the ideas table).

**6. "Inside one step" is too compressed.** Three gaps:
- *Where q, key and value come from.* The section on heads starts with finished vectors; `q = W x` appears only in the backward part. Add: "Three learned matrices make them. The query is made from the sound token. The key and the value are made from the word token. Training changes these matrices."
- *How 16 heads fit in a token.* Add: "The query of 2048 numbers is cut into 16 heads of 128. Each head searches alone. Their 16 answers are joined and a fourth matrix, the output matrix, mixes them."
- *Time knobs.* "Typical sizes are 0.13, 12.5, 1.19" says nothing without the formula. Add: "Before the block: token · (1 + scale) + shift. After the block: answer · gate, then add it to the token. Gate 0 would switch the block off." By hand: token 2, scale 0.5, shift 1 gives 4; the block answers 3; gate 0.1 gives 0.3; new token 2.3.

**7. The attention output cannot be redone, in the toy or for real.**
- The toy stops at the shares. Add: "Values: a holds (1, 0), b holds (0, 1). The head returns 0.80·(1, 0) + 0.20·(0, 1) = (0.80, 0.20)."
- In the real case only the value of «фл» is printed. Add the others from `quoted.json`: «э» (−1.422, 0.867, −2.109, 0.199), « б» (1.117, 3.750, 0.232, −0.520), « пу» (−1.773, 1.156, −1.305, −1.125).
- Then: "First number: 0.719·0.516 + 0.116·(−1.422) + 0.071·1.117 + 0.045·(−1.773) = 0.205. The head gives 0.194. The other 352 tokens, with 4.9 % of the attention, make the difference."

**8. Why does the head read «фл» at 4.32 s if the vowel started at 4.11 s?**
- The chapter gives both times, so the reader will ask. `findings.md` lists this lag as an open question; the chapter does not mention it.
- The trace has a good answer to show. Same head, same moment, over the five steps: «фл» 72, 69, 55, 42, 32 %; «э» 12, 21, 36, 49, 53 %.
- Add: "At the first step the head is a little late: the vowel started at 4.11 s, but it still reads mostly «фл». By the fourth step «э» leads. We do not know yet why the head is late (see `findings.md`)."

**9. The chain rule is named but never shown.** This is the hardest part and it has no toy. Continue the attention toy (I checked these numbers):
- "We want the head to choose a, so the target share is 1. Loss = ½(0.80 − 1)² = 0.02."
- "Push on the share: 0.80 − 1 = −0.20."
- "Through softmax: 0.80·0.20 = 0.16. Score a gets −0.20·0.16 = −0.032. Score b gets +0.032, because the shares must add up to 1."
- "Through the keys: (−0.032·(2, 1) + 0.032·(0, 1)) / √2 = (−0.045, 0)."
- "We step against the gradient, so the first number of the query grows. That is where key a is big and key b is not. The head will find a more easily."

This also fixes a gap: the formula w(1 − w) covers only a token's own score. Say: "Raising one score also lowers the other shares, by w_i·w_j."

**10. No before/after example of a control (required by the plan).**
- "K = 3 keeps melody and words better" has no number and no clip. The linked recipe lists **K = 2** as the default, so a reader who follows the link sees a contradiction.
- `docs/research/2026-12-21-ace-k3-production.md` has the data, for another Russian song, 8 seeds:

| Start | Guide in the start | Notes hit | Words recognised | Lines skipped in 8 takes | Likeness to the guide's band |
|---|---|---|---|---|---|
| K = 2 | 10 % | 92.1 % | 86.8 % | 16 | 0.855 |
| K = 3 | 17 % | 98.4 % | 92.7 % | 4 | 0.875 |

- Add: "K = 3 holds the song better, but copies a little more of the guide's band. The recipe still lists K = 2 as the default, because K = 3 narrowly missed one check (clicks)." Add clip paths; the study's blind set is in `finals/mp3_k3_ab/`.

**11. Diagrams lack shapes, and the loop is missing.**
- The plan asks for shapes going in and out on the map, and on every arrow of the operation diagram. The first map has none; the layer diagram loses them after "820 tokens × 2048"; the backward diagram has none.
- Nothing shows that the network runs five times. Add a small diagram: "state → network → velocity → Euler step → new state", with a loop arrow "5 times", then "final latent 1640×64".

**12. Claims stated as fact that are inference, or lack a number.**
- "Nobody taught it timing directly. It reads the 17 % of guide in the state and the hints" → "As far as the report says, nobody gave this model letter timings. We think it finds the time from the guide in the state and the hints (inferred)."
- "long stripes are the held vowels": the strongest stripe, channel 29, runs through the whole word, consonants too. → "Long stripes are channels that stay steady while the sound stays steady. Some change between «флеш» and «ки»."
- "nearly every head has a favourite single token": the median head gives its favourite 16 %, the largest 45 %. → "Most heads give 10–25 % to one favourite token, whatever is sung. For 285 of 384 heads it is the same stress mark."
- "Parking is the head's way of saying nothing" is marked inferred in `findings.md`. Mark it here too.
- "That is how a verse can match the verse before it" → add "(inferred)".

**13. The loss 0.624 has no scale.** Add: "A network that always answers 0 would score about 1.92 here (1 for the noise plus 0.92 for the music). So 0.624 means it explains about two thirds." I computed 0.918 as the mean square of the final latent; add it to `quoted.json`.

**14. The LoRA size cannot be redone.** Four 2048 × 2048 matrices would give 4·4096 = 16,384 per attention, not the 14,336 used here. The reason is hidden: key and value matrices are 2048 → 1024, since two heads share one key and one value. Add: "Query and output: 2048 + 2048 = 4096 each. Key and value: 2048 + 1024 = 3072 each, because two heads share one key. Together 14,336 for one attention. Times 2 attentions, times 24 layers = 688,128."

## Minor

- **Sign of the walk.** v = noise − music points *from music to noise*, yet we walk the other way. Add: "t goes down, so (next t − t) is negative. That minus sign turns us towards the music."
- **Start not shown for the real frame.** Add: "Noise −1.675, guide −0.717: 0.833·(−1.675) + 0.167·(−0.717) = −1.516."
- **"We skip the first three (K = 3)"**: say what K is first. "K is the number of steps we skip. We start from the guide instead of pure noise, so the melody is already there." Also list all times: 1, 0.955, 0.9, **0.833, 0.75, 0.643, 0.5, 0.3**, 0.
- **Song length** is never given. Add "1640 frames / 25 = 65.6 s".
- **"33 or so frames"**: add "1.3 s × 25".
- **"even-numbered layers"**: add "counting from 0".
- **`state-steps.png`**: no colour legend; the x label is only "s". Caption: "Red and blue are opposite signs, white is near zero."
- **`attention-word.png`**: caption says "letters", rows are tokens. Explain that «сь» and «те» end the word before, «бро́сьте». « б» and « пу» are in the table but not in the picture; say so.
- **`attention-two-heads.png`**: there are *two* faint lines (top left, bottom right), not one. For the right head add: "The brightest line is token 28, the stress mark. The weaker lines are punctuation." The vertical axis needs "from the first word (bottom) to the last (top)".
- **`all-heads.png`**: the left title does not say "average over all words of the song".
- **`gradient.png`, right**: the vertical scale is squeezed (logarithmic). Add: "Each mark is ten times the one before." The point at 56 % is cut by the top edge.
- **"one direction holds 66 % of the gradient"**: "direction" is undefined, and it is a share of the *squared* size. Add: "A direction is one column times one row, the simplest possible matrix. The share is counted in squared size."
- **Parking numbers.** The chapter says 0.60 against 10.04 (the value in this head); `findings.md` says 0.97 against 6.87 (the encoder vector) and "about a fifth". Both can be true, but a reader of both will stop. Name the vector each time.
- **LoRA toy.** The update rule is missing: "new B = old B − step · gradient = 0 − 0.4·(−1.5) = 0.6". Also: "Now B is not zero, so in the next step A learns too." The toy uses half the squared miss, the real loss does not; add "the half only removes a 2".
- **Correction table.** Say which knob was turned: "learning rate 10, 100 and 1000". The run at learning rate 1 is left out: promised −0.00003, measured −0.00007. Either show it or add "below this size, rounding hides the effect".
- **"the loader uses 1"** → "the loader multiplies by 1 instead of 2".
- **"How ACE itself was trained", point 3** → "The model was rewarded when its attention moved forward through the lyrics, covered all the words and was sharp."
- **"velocity", "gate", "residual"**: one everyday picture each would help. For residual: "like notes added in the margin; the original text stays."
- **Musical meaning is thin after the start.** One sentence per block would help, e.g. self-attention: "if the bass plays G, the voice and piano nearby must fit it" (mark as illustration).
- **"which is what our eight seeds do"**: seeds were never introduced; the box in finding 5 solves it.

**Mermaid.** I read all three blocks and found no syntax errors. Special characters are inside quotes and node names are legal. In the backward diagram the solid and dotted arrows share nodes and may cross; check it once in the real viewer.

## Keep as the pattern for other chapters

1. **"By hand", then "for real".** The 4 → 1 walk followed by the frame 108 table is the best moment in the chapter.
2. **The attention table** (product, ÷ √128, e^score, share), with the total printed so I could check it.
3. **`attention-word.png`.** The staircase explains attention better than any formula.
4. **The LoRA toy.** Every number can be redone, and loss 0.5 → 0.005 feels like learning.
5. **Promised against measured loss change.** It makes "too big a step breaks the model" real.
6. **"What to notice" captions**, the short **Control** paragraphs, and **"Where the gradient cannot go"**.
7. **The ideas table with a "Basis" column** (measured / inferred / guess). Use the same labels inside the text.

**If time is short, fix in this order:** 1 (figure step), 4 (symbols), 7 and 9 (complete the toys), 10 (before/after table), 5 (word box), 2 and 3 (state against guess, baseline).

Progress log: `/home/newub/w/vamp-interface/.superpowers/sdd/2026-12-24-number-guide/reader-progress.md`. My probes were inline Python and were not saved as files. New numbers they produced (not in `quoted.json`): the cosine baselines, the 0.918 mean square, the noise value −1.675, and the per-step «фл»/«э» shares. All can be recomputed from `trace.pt`.