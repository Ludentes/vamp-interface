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
| swing-guide | score | ACE takes swing from the guide, not from the caption; how much depends on the band | measured, 4 seeds, electro-swing; 8 seeds, one jazz | `2026-12-21-electro-swing-acceptance.md`, `2026-12-22-ace-cover-input-math.md` | a caption alone giving a ratio above 1.3 |
| long-vowels | score | Long vowels cost words | weak: a blues with 65 % long syllables kept 49 % of the words, but a jazz with 69 % kept 81 % | `2026-12-23-long-vowels-and-barks.md` | the same song with short vowels losing as many words |
| render-noise | singer | Two renders with the same settings differ as much as a render from ours | measured, one phrase | `singer.json`, 0.57 and 0.57 | another phrase with a clearly smaller difference |
| rough-closer | singer | The rough picture is closer because it lacks random detail, not because it is better | inferred | 0.42 against 0.57 | listeners preferring the rough picture |
| guide-clarity | singer | The guide's own word score does not predict the cover's | measured, one jazz, 2 singers, 8 seeds | `2026-12-23-chiaki-guide-retest.md` | several guides where the clearer one wins |
| note-starts | singer | The singer's loose note starts reach the cover | measured, 3 songs, 8 seeds | same | |
| hard-l | singer | The hard l comes from the guide or from the lyrics | open: 3 old and 4 new takes, both changed together | `2026-12-23-long-vowels-and-barks.md`, `2026-12-23-chiaki-guide-retest.md` | soft guide with «флэ́шки» in the lyrics giving a hard l: then it is the lyrics |
| carve-words | mix | Clearing the consonant range brings the words back; carving is not better than turning the band down | measured, one song, 8 seeds | `2026-12-22-ace-cover-input-math.md` | an uncarved loud cymbal with good recall |
| bass-swing | mix | Removing the bass brings back the swing | measured, one jazz, though the measure may hear ACE's own bass; in one blues the bass did no harm | same, and `2026-12-23-long-vowels-and-barks.md` | already limited: a jazz setting, not a rule |
| cymbal | mix | ACE does not copy the three highest cymbal tones; for 4.4 kHz it is open | measured, 3 songs, 8 seeds | `mix/cymbal.json` | lines above control in new covers |
| cloud-thin | latent | The random point of the VAE hardly changes the codes, but it does change the take a little | measured | widths about 0.0003; 99.5-100 % same codes; finished latents 0.98-0.995 alike | |
| guide-cut | latent | ComfyUI cuts 18 ms off the start of our jazz guides | code + measured, cosine 1.0000 | `guide_shift.json` | |
| copy-uneven | latent | The decoder follows the wave below 1 kHz and rewrites it above 4 kHz | measured, one guide | `vae.json`, `snr_by_range` | |
| frame-reach | latent | One frame rules about 0.1 s | measured, one frame | `vae.json` | a frame elsewhere reaching much further |
| code-bug | codes | ComfyUI rounds differently from ACE's authors, and theirs is the trained way | code + two tests; repeated by a reviewer with the authors' library | `rounding.json`, `reviews/path/maths-b/probe_fsq.py` | a build of ACE trained with two squashes |
| code-better | codes | The right codes make better covers | **mixed, not adopted**: worse blues, jazz level or slightly better; 3 songs, 8 seeds | `2026-12-24-comfyui-code-rounding.md` | Kirill's ear may still say otherwise |
| code-pitch | codes | Slots 0 and 2 carry part of the note, not the octave | measured with ComfyUI's rounding | `2026-12-21-ace-direct-conditioning.md` | the probe repeated with the right rounding |
| cut-change | words | A stress mark or one letter changes the pieces ACE gets | measured | tokenizer | |
| stress-jump | words | A word two places away can make the row of a stress mark unrelated to what it was | measured, 3 changes; effect on the song unknown | `probe_lyrics.py`, `probe_more.py` | |
| caption-loud | words | The caption gets little attention but its answer is about as large as the words' | measured, one take, first step | `probe_caption.py` | |
| lyrics-raw | words | The lyrics use only Qwen3's table, the caption the whole model | code | `comfy/text_encoders/ace15.py` | |
| russian-rare | words | Few lessons for Russian pieces is one reason for weak Russian | guess | none | a frequent Russian piece failing as often |
| same-words | judges | Most lost words are lost in most takes, so more seeds do not save them | measured, 3 songs, 8 seeds | `reviews/path/adversarial/probe_lost_words.py` | another song with losses spread evenly |
| line-length | score | Long, sparse lines lose their words | measured, one blues, 8 seeds; note length changed too | `spike_blues_phrase/report.md` | a dense long line failing as often |
| buzz-measure | judges | Our buzz number is not proof of buzz | measured on damaged sounds | `exp_output/music_eval/report.md` | |
| on-time | judges | The covers sing as much on time as the guide | measured, 1 song, 8 seeds | `word_timing.json` | another song late by more than 0.05 s |
| ruler | judges | The melody score of one file moved by about 0.04 (until test bench 1.5) | measured, 3 files, 5 runs | `pitch_dither.json` | |
| gate-melody | judges | 75 % of the notes right separates right tunes from wrong ones | measured, 52 takes of 3 songs, rule written before | `2026-12-24-measure-repair.md`, `calibration.json` | a wrong tune above 75 %, or a take Kirill likes below it |
| ste-dead | learning | With the authors' rounding a number past the limit gets no push on this path | code + measured | `learning.json`, slot 0 | a non-zero push |
| decoder-push | learning | A goal on the sound can be pushed into the latent | measured, one goal, one place | `learning.json` | |
| fool-judge | learning | Pushing a word through the recogniser may fool it without helping the ear | guess for songs; shown for speech by others | arXiv 1801.01944 | a repaired word that Kirill hears |
