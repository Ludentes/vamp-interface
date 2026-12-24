# Technical review: generator.md and findings.md

**Verdict.** The quoted numbers, equations and toy sums are right, and I found no script bug that changes a printed number. The problems are in the explanations built on the numbers. Two are wrong in a way that would mislead us (Critical), and seven need rewording or a caveat (Important).

I did not edit the docs or commit. Everything ran on CPU. To test causes I ran the real 24-layer decoder in float32. It reproduces the traced third-step velocity to 0.019 rms, against a velocity rms of 1.15.

Paths below are relative to `/home/newub/w/vamp-interface` unless they start with `/`. "Trainer repo" means `docs/research/sources/2026-12-20-conditioned-vocal/repos/ACE-Step-1.5`.

## Critical

### C1. The half-strength trap is the normal case, not an accident
> "The file stores A and B, and α separately. … If the file lost its α, the loader uses 1, and the LoRA works at half strength."

**What is wrong**
- The released LoRA trainer saves in PEFT format: weights in `adapter_model.safetensors`, α only in `adapter_config.json` (trainer repo: `docs/sidestep/Using Your Adapter.md`, "Output Directory Layout"; `acestep/training/lora_checkpoint.py:43-45`).
- ComfyUI maps these keys directly (`/home/newub/w/ComfyUI/comfy/lora.py:402-406`). It looks for α only as a `<key>.alpha` tensor inside the weights file (`lora.py:45-48`). I found no reference to `adapter_config` or `lora_alpha` in `comfy/*.py` or `nodes.py`.
- "The loader uses 1" is also ambiguous. The *multiplier* α/r becomes 1.0 (`/home/newub/w/ComfyUI/comfy/weight_adapter/lora.py:248-251`). An α of 1 at rank 64 would give 1/64.
- The trap also hits the trainer's code default, rank 8 with α 16 (`acestep/training/configs.py`), because α/r is 2 there too.

I read this from code; I did not load a real adapter file.

**Replace with:** "The trainer writes A and B to one file and α to another (`adapter_config.json`). ComfyUI reads only the first, and without α it multiplies the correction by 1 instead of α/r. The trainer's usual settings have α/r = 2, so a LoRA loaded straight into ComfyUI works at half strength: set the strength to 2, or write α into the file."

### C2. "A head that is sure of itself hardly learns" is contradicted by our own measurement
> "For a head that is 99 % sure it is 0.0099, twenty times less. **A head that is sure of itself hardly learns.**"

**What is wrong**
- Head 10 is the surest head in layer 3: its mean top share is 0.72, and the other heads run from 0.12 to 0.46. Yet it receives 8.4 % of the query gradient, above the even share of 6.25 % and fourth of 16 (`backward.json`, `grad_W_share_by_head`).
- Across the 16 heads, gradient size barely tracks unsureness (Spearman 0.28; probe2).
- w(1−w) is only one factor. The push also depends on the blame arriving at the head and on how different the values are. The cross terms −w_i·w_j are left out.
- The damping applies to the query and key matrices only. The value and output matrices are not damped by it.

**Replace with:** "For «фл» at 71.9 % this is 0.202; at 99 % it would be 0.0099. So a very sure head passes less blame to its queries and keys, while its value and output matrices still learn. This is only one factor: in our example head 10, the surest in the layer, still got 8.4 % of the gradient, more than the average head."

## Important

### I1. A low-rank gradient is not why LoRA works
> "one direction holds 66 % of the gradient, 8 hold 84 %, 64 hold 97 %. That is why a thin correction can be enough."
> findings: "That is the reason a small LoRA can work here."

**What is wrong**
- The LoRA paper's argument is about the *total weight change after adaptation*, not one step's gradient (`docs/research/sources/2026-12-24-number-guide/text/lora-pdf.txt:72-73, 211`).
- Much of the concentration is generic. All tokens share a large common part, and 49 % of the gradient's energy lies along the word tokens' average direction (probe4). The top direction has cosine 0.86 with that average (probe2).
- LoRA does not start in those 8 best directions. A is random, and our rank-8 A captured 0.28 % of the gradient's energy (probe2).

**Replace with:** "One direction holds 66 %, 8 hold 84 %, 64 hold 97 %. This fits the idea behind LoRA but does not prove it: it is one song and one step, and about half of it is the part all sound tokens share. LoRA also starts from random directions (ours caught 0.3 % of this gradient) and has to learn the useful ones."

### I2. The step table's first row is inside the 16-bit noise, and the rows that disagreed are not mentioned
> "| 0.56 % | −0.00029 | −0.00022 |" and "the gradient is honest for small steps"

| Step | Predicted | bf16 (`backward.json`) | float32 (probe3) |
|---|---|---|---|
| SGD, 0.056 % | −0.000029 | −0.000073 | −0.000029 |
| SGD, 0.56 % | −0.00029 | −0.00022 | −0.00029 |
| SGD, 5.6 % | −0.0029 | −0.0028 | −0.0029 |
| SGD, 56 % | −0.029 | +0.458 | +0.458 |
| Adam, lr 1e-4 | −0.000046 | **+0.000031** | −0.000047 |

- bf16 noise in the loss is about 0.00003–0.00008. The sign of the 0.56 % row is probably real, but its digits are not.
- The chapter leaves out the 0.056 % row (2.5 times off) and the Adam row (wrong sign).
- The conclusion itself is correct, and float32 supports it better.

**Do:** use the float32 values and add: "Measured in 32-bit. In the 16-bit arithmetic we generate with, loss changes below about 0.0001 are lost in rounding." To make this permanent, have `trace_backward.py` compute the loss sweep in float32.

### I3. Short vectors as the cause of parking: stated as fact in the chapter, and only partly true
> "So heads park on a token whose content is nearly empty … Parking is the head's way of saying nothing."

I changed tokens and re-ran the model (probes 3 and 5):

| Change | Result |
|---|---|
| Baseline | token 28 (the stress mark) gets 15.3 % on average and is the favourite of 285 heads |
| Token 28 lengthened to the median | still the favourite of 264 heads; layer 2 head 4 drops from 44 % to 23 % |
| Two other stress marks and « пу» shortened to 0.97 | favourite of no head; at most 1.5 % on average |
| Token 49 set to exactly zero | favourite of 44 heads, 7.5 % |
| Token 49 replaced by a copy of token 28 | 12.1 % |
| Token 28 replaced by a copy of «э» | heads move to other tokens: a `]` mark (109 heads), `[a` (44), a full stop (42) |

- What attracts the heads is mainly the token's *direction* (its key). Shortness helps, but alone it is not enough.
- The score cannot see length directly, because keys are length-normalised (`k_norm` in `ace_step15.py`).
- Three tokens are shorter than token 28 and are not favourites.
- 0.60 against 10.04 is head 4's own ratio. The typical head's ratio is 0.23, so findings' "about a fifth" is right.

**Replace with (chapter):** "Many heads park on one token that has little content: the vector head 4 would copy from it is 0.60 long, against a median of 10.04 (for a typical head, about a fifth of the median). So parking adds little. Shortness is not the whole cause: when we shortened other tokens to the same length, no head moved to them."

**Findings:** change "that the short vector is the cause is **inferred**" to "**tested: only partly**", with the table above.

### I4. "Whatever is sung" and "never moves" are too strong, and "park" overstates the other heads
> "Whatever is sung, 44 % of its attention sits on the stress mark"; "The right head never moves."; findings: "the rest mostly park"

- Head 4's 44 % is an average. Frame by frame it runs from 6 % to 76 % (standard deviation 12 points; probe4).
- The median head gives its favourite token only 16 %, and only 27 of 384 give more than 30 %. Every head has some favourite by definition; the finding is that 285 *share the same one*.
- The other 377 heads spread over about 40 tokens, and about a third of their attention moves with time. We have not shown that they "have nothing to say".

**Replace with:**
- "On average 44 % of its attention sits on the stress mark (from 6 % to 76 %), and it does not follow the words."
- "On the right: most heads lean on one token, and for 285 of 384 it is the same one."
- Findings heading: "Seven heads read the lyrics; most others lean on one shared token."

### I5. A LoRA can teach notes and timing
> "It cannot add notes or timing the generator is not given: those come from the guide."

**What is wrong:** the same generator writes music from text alone. Its largest training phase was 20 M text-to-music samples with "Source = Silence" (`acestep15-pdf.txt`, Training Strategy). Notes come from the guide only because we supply one.

**Replace with:** "It will not know our melody: exact notes and timing still have to come from the guide. It could change habits such as phrasing or swing (not tested)."

### I6. The distillation description leaves out its main engine
> "The fast student is trained by comparing two models … (*distribution matching*)."

**What is wrong:** ACE uses *Decoupled* DMD2 plus a GAN (report, section 4.1). The decoupled-DMD paper's main result is that guidance augmentation is the "engine", while distribution matching is a "regularizer" (`decoupled-dmd-pdf.txt:28-29, 101-102`). That paper is saved but missing from the chapter's Sources.

**Replace with:** "The fast student is pushed by two forces: one bakes in the strong prompt-following that the slow model gets from guidance (the main engine), the other compares a model of real songs with a model of the student's songs and keeps the student realistic (*distribution matching*)." Add the decoupled-DMD paper to Sources.

### I7. The training example is self-distillation, which the text should say
> "We ran one real training example, with our own take as the song."

- The target is the model's own output, with one noise draw, one `t`, no condition dropout, and plain gradient steps where the trainer uses AdamW.
- It is a fair demonstration of the mechanics. It does not show how big or how concentrated the gradient is for *new* music.
- 0.624 is not a typical training loss. For scale, always guessing zero scores 1.92.

**Add:** "The song is one the model made itself, so there is little new to learn from it. A real recording would give a different, probably larger, loss and gradient."

## Minor

1. **Layer numbering.** "Even-numbered layers look at most 128 tokens" is right only when counting from 0 (`ace_step15.py`, `i % 2 == 0`). ACE's report counts from 1 and says *odd* layers. Add "we count layers and heads from 0".
2. **"The song is nearly decided at the first step."** The comparison has no baseline. All takes from one guide are alike (the guide itself is already 0.55 from the final), so 0.935 may not separate a good take from a bad one. Compare the first-step guess with *other seeds'* finals before building "Drop bad takes after the first step". The 1.000 in row 5 is true by definition, because that guess is the final latent.
3. **`q = W x` skips a step.** The query and key are normalised (`q_norm`, `k_norm`) before the dot product, and the printed vectors are the normalised ones. Add "then normalised".
4. **"With a random `t`."** The two released trainers differ. `training_v2` draws a continuous logit-normal `t`; the original `acestep/training/trainer.py:334-352` picks one of the 8 turbo steps.
5. **"Correlate 0.96" is one song.** The jazz figure is confirmed (0.958). The English re-run matches its saved take at only 0.835 (`tr_en/check.json` in the session scratchpad), so the drift can be larger. Say "0.96 on the jazz".
6. **The seven heads are less clear in English.** Layer 4 head 3 picks the right word 42 % of the time there, below layer 1 head 9 at 57 %. The seven are clear in both Russian songs. In the jazz they hold 90 % of all word-following.
7. **"All measurements: … one step of the generator"** (findings). Say which: the all-heads numbers are from the third step we run, the worked example from the first.
8. **9.8 GB** was measured with a LoRA on one matrix and no optimizer. A full rank-64 LoRA needs somewhat more.

## New findings worth recording

- **The reading heads depend mainly on the guide in the starting state.** First step, attention on the word being sung (probe5):

| Input | Layer 3 head 10 | Layer 5 head 9 |
|---|---|---|
| Guide in state + hints | 0.76 | 0.76 |
| Guide in state, silent hints | 0.35 | 0.56 |
| Silence in state, hints kept | 0.03 | 0.01 |
| Neither | 0.01 | 0.01 |

  The chapter's "It reads the 17 % of guide in the state and the hints" is right, but the state matters far more. This may be part of why K = 3 keeps words better (inferred). Caveat: silence in the state is itself an unusual input.
- **Heads come in pairs that share keys and values** (16 query heads, 8 key/value heads). Layer 3 heads 10 and 11 are one pair, layer 5 heads 8 and 9 another. A LoRA or edit on keys or values there changes both heads; to change one head, act on its query or its score.

## Checked and correct

- **Flow equations and schedule:** t = 0.833 at K = 3, 10 % guide at K = 2, all five Euler rows. The start state splits into 0.833 noise + 0.167 guide, with the implied noise at standard deviation 1.000.
- **Toy examples:** flow, softmax and LoRA sums, recomputed.
- **Attention example:** all scores and shares, 384 heads, the seven heads (the same list as ACE's `_DEFAULT_LAYERS_CONFIG`), and 64 of 64 words.
- **Shapes and sizes:** 269 + 1 + 86 = 356 memory tokens, the all-ones mask, 37.7 M of 62.9 M, 688,128 per rank, the whole LoRA table, and "10 %" for layers 2–6.
- **Clock shift:** the follow score's control (attention at other times) is sound.
- **Jitter:** 0.00045, 30 of 1,968 digits, velocity difference 0.13 to 0.24, and an identical re-run when seeded.
- **Training history:** 20 M, then tasks, then 2 M; 50 to 8 steps; no RL in our turbo model; the trainer uses only the flow-matching loss.
- **Blues and English sinks:** full stop for 300 heads, comma for 273.
- **`check_generator.py`:** 65 checks, 0 wrong. It does not cover 0.60 / 10.04, the head counts, or anything in `findings.md`.

## Files written
- `.superpowers/sdd/2026-12-24-number-guide/maths-progress.md`
- `.superpowers/sdd/2026-12-24-number-guide/maths-probes/`: `probe1` to `probe5`, each `.py` with its `.out`. Run them from the repo root with ComfyUI's Python. `probe4` also reads the blues, English and jitter traces from `/tmp/claude-1000/s/252943243175/scratchpad/tr_*`; copy those somewhere durable if you want to keep that evidence.