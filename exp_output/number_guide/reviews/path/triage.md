# Triage of the chapter reviews

All four reports are in: reader, maths-a (score, singer, mix, latent), maths-b (codes, words, judges, learning, README), citations.
The rework is done. Next: one adversarial review.

## Accepted, must be fixed

- maths-a: all 5 wrong (W1-W5) and all 13 misleading (M1-M13); minor ones with the rework.
- citations: every MISATTRIBUTED, OVERREACH and NO SOURCE FOUND entry; GENEROUS ones by taking the corrected sentence.
- reader: all "must fix" items.

## Where two reports speak about the same sentence

- Soft l (singer): W1 and SG1/SG2. Awata, not CHiAKi, and guide and lyric text changed together, so the guide alone gets no credit. SG2 is the stricter one; use it instead of W1's "ACE followed".
- Pitch and tension losses: M3 and SG6/LE1. Flow loss; only lengths have a plain difference.
- Singer word gains: M1 and SG3. Russian jazz within seed noise; note starts are the real difference.
- Thin cloud: M11 and LA1. The authors' reason is sharper sound; the link to thinness is ours *(inferred)*.
- Cymbal tones: M7 and the citation note. Only the three highest tones are shown not to survive.
- First step: reader and RE1. Guide and seed together decide the take.
- Swing: M5 and SC2. Copied in electro-swing; in jazz it depends on the band.
- Embedding table: reader and WO6/WO7. ACE's released code uses Qwen3's table frozen.

## Done already (scripts and data, not chapters)

- `trace_mix.py`: the 3 x 3 widening step added. 32 % of cells turned down, 27 % by more than 1 dB.
- `trace_vae.py`: starts at sample 872 like ComfyUI, so latent and generator show the same frame 108; error by frequency range added.
- `check_path.py`: GigaAM has 60 signs plus the blank. The checker had the chapter's own mistake (60 - 1) built in, so it could not catch it. It fails on judges.md until the rework.
- `guide_shift.py` and findings.md: ComfyUI cuts 18 ms off the start of our jazz guides.

## To do in the rework besides text

- Paste the lists of `citations/sources-per-chapter.md`; cite the GigaAM v4 README, not the v2 paper.
- Rerun check_path, check_generator, fix_links; redraw latent-reach, mix-carving, all-heads.
- Look for other checks that compute the expected value in the same way as the chapter's sentence.

## maths-b

- All 6 wrong and 8 misleading accepted and fixed. Its probes were run again before their numbers went into the chapters (`probe_*.out`); they agree.
- One wording not taken over: "turned round completely" for the stress mark. Cosine -0.18 means unrelated, not opposite.
- W3, W4 and the made-up voices gave new entries in findings.md (stress mark, caption contents, melody score).

## Left out on purpose

- Reader, "taste" items: moving "How ACE itself was trained" (the generator chapter is approved as it is); two hand examples (mel column, 5 x 64 to 6 numbers).
- Mermaid diagrams were checked by reading only; no renderer is installed here. Labels that began like a list ("1. ", "+ ") are gone.

## adversarial

33 points: 10 must fix, 21 should fix, 2 taste. All ten and the "should fix" ones are worked in.

- Ideas: one ranked list only (README); order changed to its proposal. "Keep the clearest guide render" dropped. Word push and alarm moved down, with the evidence against them.
- Melody gate: "the gate or the songs: open" instead of "the gate is wrong".
- Buzz: described as a weak, provisional measure. Awata against CHiAKi: all measures shown, blues row added.
- New in findings.md: the same words are lost in every take; facts we had and did not use.
- Stress marks: 0.22 alike in what the generator reads (0.55 is before the last normalisation); checked in the trace. The same for «фл»: 0.72, not 0.93.

Still open, not text: does low attention predict lost words; do several guide renders give different covers; does the jump of the stress mark matter; how many slides our takes have.
