# Ready "Sources" lists, one per chapter

Local text copies: `N/` = `docs/research/sources/2026-12-24-number-guide/text/`, `S/` = `docs/research/sources/2026-12-21-diffsinger-architecture/text/`, `A/` = `docs/research/sources/2026-12-20-conditioned-vocal/repos/ACE-Step-1.5/`, `DS/` = `docs/research/sources/2026-12-20-conditioned-vocal/repos/DiffSinger/`. When pasting, spell the paths out once under the list or keep these short forms defined.

## score.md

## Sources

- No paper: this chapter is arithmetic and our own tests.
- Swing: `docs/research/2026-12-21-electro-swing-acceptance.md`. Low notes: `docs/research/2026-12-21-ace-ru-cover-noised-start.md`.
- Line speed: `docs/research/2026-12-22-ace-cover-input-math.md`. Long vowels: `docs/research/2026-12-23-long-vowels-and-barks.md`.

## singer.md

## Sources

- DiffSinger, shallow diffusion: arXiv 2105.02446; `S/ds-bestpractices.txt` ("Shallow diffusion", "variance models").
- DiffSinger (OpenVPI) code and settings: `DS/training/acoustic_task.py`, `DS/training/variance_task.py`, `S/ds-cfg-acoustic.txt`, `S/ds-cfg-variance.txt`.
- CHiAKi vocoder (NSF-HiFiGAN), recipe and data: `N/chiaki-vocoder-notes.txt`, `N/chiaki-vocoder-training-config.txt`.
- HiFi-GAN: arXiv 2010.05646.
- CHiAKi settings: the voicebank's `dsconfig.yaml` and `readme.txt`.
- Singer tests: `docs/research/2026-12-23-chiaki-guide-retest.md`; hard l: `docs/research/2026-12-23-long-vowels-and-barks.md`.

## mix.md

## Sources

- No paper: this chapter is arithmetic and our own tests.
- `docs/research/2026-12-22-ace-cover-input-math.md`, `docs/research/2026-12-23-long-vowels-and-barks.md`.

## latent.md

## Sources

- ACE-Step 1.5, its VAE: arXiv 2602.00744, section 3.1.
- Stable Audio Open, the three training losses: arXiv 2407.14358, section 4.1.
- VAE: arXiv 1312.6114.
- Snake: arXiv 2006.08195; the version with beta: BigVGAN, arXiv 2206.04658, and Stable Audio's use of it, arXiv 2404.10301.
- Generator loss: `A/acestep/models/turbo/modeling_acestep_v15_turbo.py`.

## codes.md

## Sources

- ACE-Step 1.5, codes and planner: arXiv 2602.00744, sections 3.2-3.4.
- FSQ: arXiv 2309.15505. Straight-through estimator: arXiv 1308.3432. BERT [CLS]: arXiv 1810.04805.
- Authors' rounding: `A/acestep/models/turbo/modeling_acestep_v15_turbo.py` and `vector_quantize_pytorch` 1.27.21 (`residual_fsq.py`, `finite_scalar_quantization.py`).
- ComfyUI's rounding: `ComfyUI/comfy/ldm/ace/ace_step15.py`.
- Our tests: `docs/research/2026-12-24-comfyui-code-rounding.md`, `docs/research/2026-12-21-ace-direct-conditioning.md`, `docs/research/2026-12-21-ace-steered-pipeline.md`.

## words.md

## Sources

- ACE-Step 1.5: arXiv 2602.00744, sections 2.3 and 3.2.
- Text model: Qwen3, arXiv 2505.09388; Qwen3 Embedding, arXiv 2506.05176; `N/qwen3-embedding-06b-card.txt`.
- Authors' code: `A/acestep/core/generation/handler/conditioning_embed.py`, `init_service_loader_components.py`, `A/acestep/training/dataset_builder_modules/preprocess_lyrics.py`, `A/acestep/models/turbo/modeling_acestep_v15_turbo.py`.
- ComfyUI: `ComfyUI/comfy/text_encoders/ace15.py`.
- Stress tests: `exp_output/ace_stress/report.md`, `exp_output/ace_ru_cover/report.md`, `docs/research/2026-12-22-fundamentals-acceptance-covers.md`; captions: `docs/research/2026-12-22-ace-cover-input-math.md`.

## judges.md

## Sources

- GigaAM v4 (the version we run): `N/gigaam-v4-readme.txt`. The paper arXiv 2506.01192 describes the older v2.
- Whisper: arXiv 2212.04356. CREPE: arXiv 1802.06182 (we run it through `torchcrepe`, `convert.py` for the added noise).
- SongEval: arXiv 2505.10793; licence: the repository's `README.md`.
- Best of 8: `docs/research/2026-12-20-ace-lyric-coverage.md`. Test bench: `scripts/music_eval/`.

## learning.md

## Sources

- DiffSinger code and settings: `DS/training/`, `S/ds-cfg-acoustic.txt`, `S/ds-cfg-variance.txt`.
- CHiAKi vocoder: `N/chiaki-vocoder-notes.txt`, `N/chiaki-vocoder-training-config.txt`. HiFi-GAN: arXiv 2010.05646.
- Encoder and decoder: arXiv 2407.14358 (Stable Audio Open); arXiv 2602.00744 (ACE).
- Generator, word-attention reward: arXiv 2602.00744, section 4; `A/acestep/core/scoring/dit_score.py`; model table `N/hf-ace-step-15-card.txt`.
- CTC: Graves et al., ICML 2006 (`N/ctc-graves-2006-pdf.txt`). GigaAM: `N/gigaam-v4-readme.txt`. SongEval: arXiv 2505.10793.
- Straight-through: arXiv 1308.3432; FSQ: arXiv 2309.15505.
- Fooling a recogniser: Carlini and Wagner, arXiv 1801.01944.

## README.md

## Sources

- Each chapter lists its own sources. DCW: `A/acestep/inference.py` and `A/acestep/models/turbo/modeling_acestep_v15_turbo.py`.
