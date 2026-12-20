# Code review of the AAS node (v1), 2026-12-20

Reviewer: general-purpose subagent (read-only), asked for correctness bugs against upstream and ComfyUI code.
Saved by the parent from the hand-back. Actions taken are marked.

## HIGH: batch-of-2 forward conditions the two rows differently and wrongly  [FIXED in v2]
ComfyUI `AceStepConditionGenerationModel.forward` (ace_step15.py:1129-1130) sets `refer_audio_order_mask = zeros(B)`.
At B=2, `unpack_timbre_embeddings` (ace_step15.py:453-482) puts both timbre embeddings in batch 0, so the "lm" row
saw lyrics | timbre, timbre | caption and the "dit" row lyrics | 0, 0 | caption (two zero vectors that become bias-only
keys after condition_embedder; unmasked since the decoder passes encoder_attention_mask=None). Upstream
(lyric_score.py:83) concatenates batch-1 encoder states, one real timbre token per row. Effect: softmax denominators
and the decoder states feeding layers 2-6 shift; dit_score silently off. The probe at 0.1-0.3% could not catch it
(stock ComfyUI has the same quirk at batch 2). Fix: two batch-1 apply_model calls. Side note: stock ComfyUI
generation has the same issue whenever CFG batches cond+uncond (B=2); turbo at cfg=1 is unaffected.
Action: two batch-1 passes; guard `enc_len == lyrics + 1 + caption` (regression test for this bug class).

## Verified correct
1. Lyric slice: pack_sequences only concatenates when mask1 is None (always here), lyrics occupy rows [0, len).
2. t convention: multiplier 1.0, CONST.calculate_input identity, identity latent scale; xt = t*n + (1-t)*x0 matches
   upstream; t_last = 1/steps ignores shift=3 exactly as upstream.
3. audio_codes, is_covers, refer_audio and c_crossattn go through the same extra_conds path as sampling.

## MEDIUM: lyrics/conditioning match is a token-count check only  [OPEN]
Different lyrics with the same token count pass; dynamicPrompts differs from the stock encoder ({a|b}).
Suggested: compare conditioning_lyrics with the layer-0 embedding of lyric_ids, or hash ids.

## LOW
- header_ok reported but not enforced  [FIXED: now raises]
- noise drawn fp32 in [1,64,T] vs upstream model dtype [1,T,64]; not bit-comparable; Generator(device) fails on MPS  [documented]
- restore left `forward` in the instance __dict__  [FIXED: del when it was not there before]
- load_models_gpu reserves no activation memory; apply_model bypasses model_function_wrapper  [documented]
- only positive[0] used  [documented]
- per-line split sound; multibyte-split tokens drop out of word_rows (CJK/emoji edge)  [documented]
