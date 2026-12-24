# Citation check: docs/number-guide/generator.md and findings.md

I checked claims about the outside world only: no arithmetic, model code or scripts. I edited no guide files and committed nothing.

**How far I read**
- **In full:** the ACE-Step 1.5 report body.
- **Partly:** Decoupled DMD, sections 1–3 only.
- **Relevant passages only:** everything else, found by keyword search in the saved full text. Appendices and tables were mostly not checked.
- **Abstract only:** marked where it applies.

## Counts

| | FAITHFUL | GENEROUS | MISATTRIBUTED | OVERREACH | UNVERIFIABLE |
|---|---|---|---|---|---|
| Part 1 (13 claims) | 9 | 1 | 1 | 1 | 1 |
| Part 2 (10 claims) | 3 | 3 | 0 | 4 | 0 |

## Top 3 to fix

1. **"It cannot add notes or timing the generator is not given"** (2J). ACE's own report contradicts this: the model was pre-trained on 20M samples with a silent source, so it does make up notes and timing.
2. **How distillation works** (1.3). We describe the mechanism the way ACE's own cited method paper argues against. That paper says distribution matching is the stabiliser, and the main push comes from "CFG augmentation".
3. **"That is the reason a small LoRA can work here"** (2C, findings.md). One low-rank gradient does not show this. Direct counter-evidence exists: full fine-tuning updates were measured as high rank.

Close behind: "A head that is sure of itself hardly learns" (2B) is true for only one of the head's learning paths.

---

# Part 1: claims resting on a published source

### 1.1 Training history: FAITHFUL
> "**Flow matching**, the loss above, on 20 million songs, then on tasks such as covers, then on 2 million selected songs."

- Report §4, p. 6: "pre-training phase uses a 20M-sample foundation dataset (Source = Silence)"; "Omni-Task Protocol with 17M samples"; "curated 2M-sample high-alignment subset".
- §2.4 calls them "text-to-music pairs", so "samples" is safer than "songs".
- The report does not name the pre-training loss. That it is flow matching comes from the released code.

**Replace with:** "Flow matching, the loss above, on about 20 million music samples, then 17 million samples for tasks such as covers and repainting, then 2 million selected ones."

### 1.2 Distillation from 50 to 8 steps: FAITHFUL
> "**Distillation**, 50 steps down to 8."

- §4.1: "The distilled model reduces inference from 50 to 8 steps (Shift=3) without Classifier-Free Guidance".
- No change needed.

### 1.3 How distillation works: OVERREACH
> "The fast student is trained by comparing two models: one knows what real songs look like, the other what the student's songs look like. The difference says which way to move (*distribution matching*)."

- This is the DMD2 picture (2405.14867 §3, "difference of 2 score functions"). In it, the "real" model is the frozen **teacher**, so it knows the teacher's idea of music.
- ACE says it used "Decoupled DMD2 [12, 13]". Reference 13 is 2511.22677, which is saved but not in our source list.
- Its abstract says "the primary driver of few-step distillation is not distribution matching, but … CFG Augmentation", and that distribution matching is "a 'regularizer' that ensures training stability".
- Limits: that evidence is from images, and ACE does not publish its exact recipe.

**Replace with:** "The fast student learns from the slow teacher in two ways. One signal pushes it to follow the words and caption more strongly, so that few steps are enough. The other compares the teacher with a model of the student's own songs, and keeps training stable (*distribution matching*). The authors of the method say the first signal does most of the work."

### 1.4 The critic: FAITHFUL
> "A critic that tries to tell real from generated sharpens the sound."

- §4.1: "augmented with a GAN objective and a ConvNeXt-based discriminator"; "sharpening textures via the discriminator".
- In DMD2, "critic" means a different model (the "fake" one), so the word can mislead.

**Replace with:** "A second network (a *discriminator*), which tries to tell real from generated, sharpens the sound."

### 1.5 Which version got the rewards: MISATTRIBUTED (true, wrong source)
> "From the authors' report (arXiv 2602.00744), in order: … **Rewards**, for a separate version of the model"

- The report does not say "separate version". Its Figure 4 points the other way: the "RLHF" box has the colour of the Turbo release.
- The support is elsewhere:
  - The Hugging Face card lists `acestep-v15-turbo` with RL ❌, and `acestep-v15-turbo-rl` with RL ✅, "To be released".
  - The repo README also marks turbo RL ❌.
  - Report Table 1 says "dynamic distilled DiT (no RL)".
- I found no public turbo-rl weights: the Hugging Face API returned 401, which means private or missing.

**Replace with:** "**Rewards.** The report describes this step, but our model did not get it: the model card marks turbo as 'no RL' and lists a separate `turbo-rl` as 'to be released'."

### 1.6 What the reward was: FAITHFUL
> findings: "ACE's authors used clean lyric attention as a reward in reinforcement learning."
> generator: "clean lyric attention, the staircase you saw above, earns a reward"

- §4.2, Attention Alignment Score: "(1) coverage, the ratio of lyric tokens with significant energy peaks; (2) monotonicity …; (3) path confidence".
- It claims "> 95% correlation with human judgments for lyric-audio synchronization", but gives no method, sample size or table.
- Findings marks "could rank our takes" as a guess. That is too modest: §4.1 mentions "re-ranking of candidate batches using intrinsic rewards", and scoring code ships in `acestep/core/scoring/dit_score.py`.

**Replace with:** "The authors rewarded lyric attention that covers every word, moves forward and is strong. They also suggest using such rewards to rank takes, and a scoring function is in their code. They report 95 % agreement with listeners but do not show how it was measured."

### 1.7 What the released trainer uses: FAITHFUL
> "The released LoRA trainer uses only the first loss. Our model has been through the second."

- Both trainers use a plain `F.mse_loss(decoder_outputs[0], flow)`: `training/trainer.py:529` and `training_v2/fixed_lora_module.py:354`.
- **There are two trainers, and they pick noise levels differently.** The original draws from the 8 turbo steps. The v2 one (from the community tool Side-Step) draws from a continuous curve. The guide cites only v2.

**Add:** "There are two released trainers. Both use this loss, but they choose the noise level differently."

### 1.8 The seven heads: FAITHFUL
> "They are the heads ACE's own lyric score reads."

- Exact match, `lyric_alignment_common.py`: `_DEFAULT_LAYERS_CONFIG = {2: [6], 3: [10, 11], 4: [3], 5: [8, 9], 6: [8]}`. The comment says it is for the 2B model only.
- Our script ranks all 384 heads by itself, so the agreement is independent.
- The report does not say which heads the *training* reward used. Do not join those two claims.

### 1.9 Flow matching: GENEROUS
> "**Flow matching** says: draw a straight line from noise to music, and learn the direction of travel."

- The straight line is one choice within flow matching. Lipman et al. (2210.02747) call it "Example II: Optimal Transport conditional VFs". It is the core of rectified flow (2209.03003, eq. 1).
- The learned path is not straight. Lipman warns the simple paths "by no means imply that the marginal VF is an optimal transport solution".
- Both papers put noise at t = 0; we and ACE put it at t = 1.

**Replace with:** "Flow matching teaches a network which way to move from noise to music. ACE uses the simplest version: a straight line between one noise and one song. The path the network then walks can still bend, because it learns an average over many such lines."

### 1.10 LoRA: FAITHFUL
> "**LoRA** freezes it and learns a thin correction … A starts random and B starts at zero"

- 2106.09685 §4.1: "random Gaussian initialization for A and zero for B … We then scale ∆W x by α/r". No change.

### 1.11 "Known in language models as an attention sink": FAITHFUL
- StreamingLLM (2309.17453): "We term these tokens 'attention sinks'". It blames softmax, which "requires attention scores to sum up to one". Add this citation.

### 1.12 "Nobody taught it timing directly": UNVERIFIABLE
- It fits the report: no timing labels are mentioned, and turbo has no RL. But the report does not say it.

**Replace with:** "The report mentions no timing labels, so it seems to have learned this by itself."

### 1.13 Source list: FAITHFUL, but incomplete
- All five numbers match their titles: 2602.00744, 2210.02747, 2209.03003, 2405.14867, 2106.09685.
- **Add** Decoupled DMD 2511.22677, DiffusionNFT 2509.16117 (the reward method; the report misspells it "DiffusionNTF") and the Hugging Face card.

**For the code reviewer:** the guide says *even* layers use the 128-token window, while report §3.2 says "odd layers utilize Sliding Window Attention". This is probably counting from 0 versus from 1. A short note would help readers.

---

# Part 2: general claims that need a source

### 2A Why heads park: GENEROUS
> generator: "So heads park on a token whose content is nearly empty … Parking is the head's way of saying nothing."
> findings: "that the short vector is the cause is **inferred**"

**For (strong):**
- Bondarenko (2306.12929) saw this in BERT: heads put almost all attention on "[SEP] tokens, and other less informative tokens like dots/commas, while these tokens also have small values". They call it a "(soft) no-update". Our stop and comma match.
- Gu (2410.10781), Table 5, is a **causal test**. As a fixed sink's value vector was made longer, its sink measure fell from 73% to 1.5% (one direction) or 0% (another), and attention moved partly to the first token.
- Kobayashi (2004.10102): weight and vector length are negatively correlated for [SEP], full stops and commas.

**Against, or limits:**
- Gu also says sinks act "more like key biases". A short value makes parking harmless; the *key* is what attracts attention.
- Barbero (2504.02732) gives another purpose: avoiding "over-mixing".
- **A parking token may not be empty.** In the image model Qwen-Image, template tokens carry little prompt meaning at the start, yet become the main sinks and "causally maintain object identity" (2607.19139).
- In SD3 and SDXL, removing the top sink did not hurt text match, but did change the picture (2605.09313).

**Replace with:** "Softmax must give away 100 %, so heads seem to park on a token that adds almost nothing. The same is known in language models, and one experiment there supports it: make the parking token's vector longer, and heads leave it. We have not tested it in ACE. In some image models the parking tokens do carry meaning."

**Cheap test:** set that token's value to zero and listen.

### 2B Sure heads: OVERREACH
> "**A head that is sure of itself hardly learns.**"

- **For:** Vaswani (1706.03762 §3.2.1): large dot products push softmax "into regions where it has extremely small gradients". They write "We suspect".
- **Against:** the formula covers only the path through the *scores* (query and key). The value and output matrices get a push multiplied by the share itself, which is largest when the head is sure. This is plain calculus, no source needed.
- Zhai (2303.06296, abstract and introduction only) links very concentrated attention to *unstable* training, not to quiet heads.

**Replace with:** "A head that is sure where to look hardly changes *where it looks*. It can still learn *what it copies*."

### 2C Low-rank gradient as the reason LoRA works: OVERREACH
> findings: "That is the reason a small LoRA can work here."
> generator: "That is why a thin correction can be enough."

**For:**
- LoRA-GA (2407.05000, App. B.2) shows the same picture for T5: "a few ranks account for nearly all the singular values of the gradient matrix".
- LoRA-One (2502.01235, **abstract only**) proves LoRA lines up with parts of the first full gradient.
- Aghajanyan (2012.13255): 200 trained numbers reach 90% of full performance on one task.

**Against:**
- Biderman (2405.09673, §4.6): "Full finetuning on code and math does not learn low-rank perturbations". The needed rank was "10−100× larger than typical LoRA ranks" and grew with data.
- Shuttleworth (2410.21228): LoRA and full fine-tuning give structurally different weights.
- Song (2405.16002, **abstract only**): a gradient lining up with a few directions can be "spurious". Its directions come from the loss curvature, not one matrix, so it is a warning only.
- The LoRA paper itself: "we do not expect a small r to work for every task or dataset". Its example is a **new language**, which matters for Russian.

**Replace with:** "On this one example most of the gradient lies in a few directions. That fits the idea that a small LoRA can be enough, but does not prove it: in tests on code and maths, full training needed far more directions, and more as the data grew."

### 2D "Seven do nearly all the reading": GENEROUS
- We measured where attention points, not what the song depends on.
- **For:** a few heads that track alignment is a known pattern in Whisper (2509.09987) and speech synthesis (2406.17957, 2404.19723).
- **Against:**
  - Jain & Wallace (1902.10186): attention weights are "frequently uncorrelated" with gradient-based importance. Wiegreffe & Pinter (1908.04626) reply that this "does not disprove the usefulness" of attention. Both studied older recurrent models.
  - Most relevant: in Qwen-Image the heads that look most at the prompt were "**largely causally inert**". Pruning a quarter of all heads, those first, cost 1.4 points (2607.19139). That model uses joint attention, unlike ACE.

**Replace with:** "Seven heads follow the sung words closely; almost no others do. Whether the song needs them is not tested yet."

**Test:** switch off the seven, then seven random heads, and compare word errors. Do this before building the alarm, word push or small LoRA.

### 2E Lost-word alarm: FAITHFUL (marked inferred; more support than we claim)
- Valentini-Botinhao & King (Interspeech 2021) detected gross speech errors from the attention matrix alone. A coverage measure reached F = 0.89 against listeners, and skipping was the most common error.
- LACI (2609.16989) flags a skip when a later stretch of text is covered before an earlier one.
- **Limits:** both are speech models that generate step by step. The choice of heads also matters: Whisper's default fixed set scored 41 where a better choice scored 81 (TIMIT, 50 ms).
- ACE's score is one number for the whole song, so one lost word may barely move it (my inference). Score each word.

**Add:** "Similar alarms work in speech synthesis. Not tested for singing or for this kind of model."

### 2F Where the head gets its timing: OVERREACH
> "It reads the 17 % of guide in the state and the hints, and finds the matching letters."

- This is a statement of cause and we have no test for it. The sources in 2D show why a picture of attention is not enough.

**Replace with:** "It probably finds its place from the 17 % of guide in the state and from the hints. To check, remove one of them and look again."

### 2G Decided at the first step: GENEROUS
> "The song is nearly decided at the first step. The later steps polish"

- **For:**
  - Gandikota & Bau (2503.10637): distilled models "commit to their final image structure almost immediately at the first timestep".
  - Group inference (2508.15773): scores of the early guess match final scores with "r > 0.95 after the first step for distilled models".
- **Limits:** both are about images and start from pure noise. Ours starts with 17% guide, so part of the likeness is given. Cosine over the whole song can also hide one lost word.
- **Missing baseline:** the cosine between two *different* takes. If that is also about 0.9, then 0.935 says little.

**Replace with:** "By this measure the song is mostly settled after the first step. Fast image models behave the same way. We have not checked whether single words are settled too."

### 2H Drop bad takes early: FAITHFUL (marked inferred)
- Group inference does this, including on the distilled FLUX Schnell. Probe-Select (2603.02829) saves over 60% of the cost. Diffusion Probe (2602.23783) predicts image quality from early **cross-attention**, the closest match to our alarm.
- All are image models. Add the first and third as sources.

### 2I LoRA may dull the fast model: FAITHFUL (marked inferred)
- **For:** a community guide on Z-Image-Turbo reports that a standard LoRA "tends to disrupt the model's pre-trained acceleration trajectory". At 8 steps quality "degrades significantly"; at 30 steps it improves. Z-Image uses the same distillation family as ACE. This is a blog post with small demos, not a paper.
- ACE rates turbo "Medium" for fine-tuning, and base and sft "Easy".
- **A way round it:** Gandikota & Bau found that adapters trained on the *slow* image model "transfer seamlessly" to fast versions.

**Add:** "One thing to try: train the LoRA on ACE's slow `sft` model and load it into turbo. This works for image models."

### 2J What a LoRA cannot do: OVERREACH
> "It cannot add notes or timing the generator is not given: those come from the guide."

- §4 of the report: the first 20M samples were trained with "Source = Silence". With no guide, ACE makes up melody and timing itself, so a LoRA could change those habits.
- The "(inferred, not tested)" label does not cover this, because the source says otherwise.

**Replace with:** "It is not a way to give the generator an exact melody: in our setup that comes from the guide. But ACE can invent notes and timing by itself, so a LoRA may also shift those. Check the melody after training."

---

# Files and failed fetches

**Saved** in `docs/research/sources/2026-12-24-number-guide/` (text, cards, log; raw stays git-ignored). arXiv PDFs were too slow for the saver's 60 s limit, so I saved the HTML editions.

**Failed, all logged:**
- PDFs of 2410.10781, 2309.17453 and 2306.12929 timed out. The HTML editions worked.
- 2502.01235 and 2405.16002: full text timed out on arXiv and ar5iv. **Abstract only.**
- core.ac.uk copy of the Interspeech paper: 403. The ISCA copy worked.
- Hugging Face: `acestep-v15-turbo-rl` 401; organisation model page 404.
- I stopped two slow download batches of my own, so a few PDF attempts have no log line.

**Saved but not used as evidence:** attend-and-excite, nmt-coverage, prompt-to-prompt, dp-dmd, padding-tone, active-dormant-heads. Prompt-to-Prompt (2208.01626) is the earlier work to cite for "push a chosen word": it scales one word's attention in an image model.

**Probes:** `.superpowers/sdd/2026-12-24-number-guide/citation-probes/` has `fetch_html.sh` (downloads) and `ctx.py` (finds a phrase in a saved text). Progress is in `citation-progress.md` beside it.
