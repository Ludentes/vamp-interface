# Claims of the generator chapter

Every claim the chapter leans on. **Status:** measured (we have the number) / source (authors or a paper) / code (read from the code) / inferred / guess. The labels never change; a dropped claim stays here with a note.

| Label | Claim | Status | Evidence | What would prove it wrong |
|---|---|---|---|---|
| start-mix | Our start is 0.833 noise + 0.167 guide | measured | `quoted.json`, frame 108; all frames in the maths review | a different split in the trace |
| euler | Each state is the last one plus (next t − t)·v | measured | the five rows; rounding only | a row that does not lead to the next |
| first-step | Most of the song is settled at the first step | measured, four seeds of one song | 0.935 to its own end, 0.63-0.64 to other seeds | equal likeness to other seeds; another song below about 0.8 |
| words-settled | The sound around single words is mostly fixed at the first step | measured, one take | 0.88-0.98 per word, `reviews/adversarial-probes/p2.out` | a lost word that still comes back in later steps |
| k-control | K = 3 holds the tune better than K = 2; words better in the Russian song only | measured, one song in two languages, 8 seeds | `2026-12-21-ace-k3-production.md`; our rule of that day still kept K = 2 | a song where K = 2 wins by more than seed noise |
| k-ear | K = 3 sounds better | **open** | blind set never judged | |
| seven-read | Seven heads follow the sung words | measured, three songs; in English four other heads beat layer 4 head 3 | `heads.json`, `other/*_heads_step3.json` | already partly met in English: the list is not exact for every language |
| seven-needed | The words come in through those seven; the tune does not | measured, three songs, 8 seeds, control of equal size | `heads_off*/results/table.md`, `tune.json` | strong other heads hurting words as much; words surviving without the seven on a new song |
| place-from-guide | They find their place mostly from the guide in the start | measured, two heads, one take | maths review, probe 5 | the same table on another song turned round |
| k-why | That is a reason why K = 3 keeps words better | inferred | the two rows above | same attention at K = 2 and 3 with different word loss |
| sink-empty | Heads lean on a token with little content | measured | 0.60 against 10.04 | |
| sink-cause | The small content alone is the cause | **refuted** | shortened tokens attract nobody | |
| sink-harmless | The song does not need that token's content | measured, one song, 8 seeds | `heads_off`, arm `park` | word loss with the content removed |
| sure-head | A sure head hardly changes where it looks, but still learns what it copies | code (calculus) | w(1 − w); head 10 still got 7.9 % of the query gradient | |
| lowrank | The gradient lies in few directions | measured, one song, one step, one matrix | 64 / 83 / 97 % at rank 1 / 8 / 64 | a varied set needing hundreds of directions |
| lowrank-why | That is why LoRA works | **dropped**: evidence for and against | citation report, 2C | |
| half-strength | The trainer's LoRA loads at half strength in ComfyUI | code | maths review, C1 | loading one with α and seeing the full effect |
| lora-dull | A LoRA may make the fast model duller | inferred; one community report on images | citation report, 2I | a LoRA with no loss of sharpness |
| history | How ACE was trained; no reward step in our model | source | report section 4, model card | |
| distil-engine | The stronger-following signal does most of the work in distillation | source, image models; ACE gives no recipe | 2511.22677 | |

# Claims of the other chapters

| Label | Chapter | Claim | Status | Evidence | What would prove it wrong |
|---|---|---|---|---|---|
| swing-guide | score | ACE takes swing from the guide, not from the caption | measured, 4 seeds, electro-swing | `2026-12-21-electro-swing-acceptance.md` | a caption alone giving a ratio above 1.3 |
| long-vowels | score | Long vowels cost words | inferred, 3 songs side by side | `2026-12-23-long-vowels-and-barks.md` | the same song with short vowels losing as many words |
| render-noise | singer | Two renders with the same settings differ as much as a render from ours | measured, one phrase | `singer.json`, 0.57 and 0.57 | another phrase with a clearly smaller difference |
| rough-closer | singer | The rough picture is closer because it lacks random detail, not because it is better | inferred | 0.42 against 0.57 | listeners preferring the rough picture |
| singer-copied | singer | The singer's pronunciation and note starts reach the cover | measured, 3 old and 4 new takes; 8 seeds | `2026-12-23-long-vowels-and-barks.md`, `2026-12-23-chiaki-guide-retest.md` | a cover with a hard l from a soft guide |
| carve-words | mix | Clearing the consonant range brings the words back | measured, one song, 8 seeds | `2026-12-22-ace-cover-input-math.md` | an uncarved loud cymbal with good recall |
| bass-swing | mix | Removing the bass brings back the swing | measured, one jazz; in one blues the bass did no harm | same, and `2026-12-23-long-vowels-and-barks.md` | already limited: a jazz setting, not a rule |
| cymbal | mix | ACE does not copy the steady cymbal tones | measured, 3 songs, 8 seeds | `mix/cymbal.json` | lines above control in new covers |
| cloud-thin | latent | The random point of the VAE makes no difference | measured | widths about 0.0003; 99.5-100 % same codes | codes changing with the sampled point |
| frame-reach | latent | One frame rules about 0.1 s | measured, one frame | `vae.json` | a frame elsewhere reaching much further |
| code-bug | codes | ComfyUI rounds differently from ACE's authors, and theirs is the trained way | code + two tests | `rounding.json` | a build of ACE trained with two squashes |
| code-better | codes | The right codes make better covers | **refuted for our settings**, 3 songs, 8 seeds | `2026-12-24-comfyui-code-rounding.md` | Kirill's ear may still say otherwise |
| code-pitch | codes | Slots 0 and 2 carry the note, not the octave | measured with ComfyUI's rounding | `2026-12-21-ace-direct-conditioning.md` | the probe repeated with the right rounding |
| cut-change | words | A stress mark or one letter changes the pieces ACE gets | measured | tokenizer | |
| lyrics-raw | words | The lyrics use only Qwen3's table, the caption the whole model | code | `comfy/text_encoders/ace15.py` | |
| russian-rare | words | Few lessons for Russian pieces is one reason for weak Russian | guess | none | a frequent Russian piece failing as often |
| on-time | judges | The covers sing on time | measured, 1 song, 8 seeds | `word_timing.json` | another song late by more than 0.05 s |
| ruler | judges | The melody score of one file moves by about 0.04 | measured, 3 files, 5 runs | `pitch_dither.json` | |
| gate-melody | judges | The melody gate is too strict | inferred: good songs fail it | `parameters-front.md` | songs above 0.50 that Kirill clearly prefers |
| ste-dead | learning | With the authors' rounding a number past the limit gets no push on this path | code + measured | `learning.json`, slot 0 | a non-zero push |
| decoder-push | learning | A goal on the sound can be pushed into the latent | measured, one goal, one place | `learning.json` | |
| fool-judge | learning | Pushing a word through the recogniser may fool it without helping the ear | guess, known from images | none here | a repaired word that Kirill hears |
