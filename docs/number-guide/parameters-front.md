# The parameter book

Every setting we can turn, along the path from score to finished song: where it comes from, what it changes, how to use it.

**This page is written by a script.** The entries live in `exp_output/number_guide/parameters/inventory.json`; the first part is `parameters-front.md`. After a code change run
`exp_output/number_guide/parameters/build_inventory.py`, `check_inventory.py` and `scripts/number_guide/build_parameter_book.py`. The checker confirms that every file and line still holds the setting and that every quoted
number stands in the cited document. It cannot check our reading of the evidence. For real runs copy settings from `docs/guides/ace-cover-production-recipe.md`; this book explains them.

## How to read an entry

- **Tested:** we compared at least two values, or checked the threshold on damaged audio. Often it is one comparison, not a full sweep.
- **Authors:** the value comes from the model's authors; we did not test it.
- **Inferred:** follows from the code or from other results.
- **Never tried:** we found no trace of a test. This is our list of possible improvements.
- **Does nothing here:** the setting exists in our workflow but has no effect. These stand in their own section, so nobody wastes time on them.

## What do you hear?

Try the first setting, change one thing at a time, and compare eight seeds. On one take, a word-recall difference below 0.03 can be chance.

| What you hear | Turn first | Then | Basis |
|---|---|---|---|
| A word or a line is missing | [[accompaniment]]: carved band, no holes under the voice | [[noise_start]] 2 → 3; [[seed_count]] | tested |
| A word is there but unclear | [[guide_singer]]: is the word clear in the guide itself? | [[lyric_mode]], [[hard_e_words]] | tested |
| Wrong notes | [[noise_start]] 2 → 3 | [[tessitura]], [[lowest_sung_note]] | tested |
| It sounds too much like the guide | [[noise_start]] down | [[accompaniment]] | tested by numbers, not by ear |
| No swing | [[swing_ratio]] in the guide; the caption cannot do it | [[accompaniment]] | tested |
| Long held notes, single stabs | the score, not the generator: [[max_syllable]] | [[line_density]] | Kirill's ear |
| Voice is breathy or whistling | [[tension]], [[breathiness]] of the guide | [[seed_count]] | tested by numbers, small effect |
| Wrong instruments, too much room | [[caption]] | [[accompaniment]] | partly tested |
| Clicks | another seed: [[seed_count]] | [[noise_start]] 3 had slightly more clicks than 2 | tested, narrow |
| You like a take but want a small change | [[retake]] or [[repaint]] | | never tried |

## The settings nobody has turned

In the order I would try them. All need a comparison on eight seeds, then an ear.

1. **[[sampler]]: Heun instead of Euler.** One word in our workflow. It looks ahead before every step, so five steps follow the path more exactly, at about twice the time.
2. **[[steps]]: more steps after the same start.** Our five steps jump from noise level 0.5 to 0.3 to 0.
3. **[[chunk_mask]]: 2 instead of 1.** The authors send 2 ("decide yourself"), ComfyUI sends 1. We do not know what it changes.
4. **[[dcw]].** A small correction after each step. The authors switch it on for our model; ComfyUI does not have it, so we run without it.
5. **Push the words** in the seven heads that read them (see `findings.md`). Aimed at lost words.
6. **[[repaint]].** Sing one lost line again instead of throwing the take away.
7. **[[checkpoint]]: the larger model** with 4 billion parameters.
8. **[[velocity_limits]].** A limit and a smoothing the authors suggest.
9. **A small LoRA** on the word attention of layers 2-6: [[lora_targets]].
10. **[[retake]].** Close cousins of a take you like.

## Where our own papers disagree

Found while collecting. Each needs a decision or a correction.

- **Guide in the start (K):** the recipe says 2 by default and "try both". All songs since 2026-12-23 used 3 only. By numbers 3 is better for melody and words. The blind listening set was never judged.
- **Melody gate:** it asks for a kappa of 0.50. Our recent songs, with either singer, have medians of 0.30-0.48. Either the gate or the songs are wrong.
- **English singer:** the recipe still says Awata, whose songs may not be sold. CHiAKi scored at least as well on words.
- **Seed ranking (`picks.py`):** it ignores lost words and the product's name, and reads K from the file name.
- **Time signature:** the guide builder loses it on the way to the generator. A song in 3/4 would be sent as 4/4. Harmless so far: all our covers are in 4.
- **Driver defaults** differ from the recipe (K 0, plain lyrics, four seeds, a caption that names a composer). Always pass the recipe's values.

