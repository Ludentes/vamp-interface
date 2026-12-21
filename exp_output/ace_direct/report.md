# ace_direct: can the score go straight into ACE-Step 1.5?

Research spike, 2026-12-21, CPU and web only (the GPU belonged to the electro-swing run). Question (Kirill): "VoiceBank -
music - ACE. Why not remove the middle man?" Summary doc with the conditioning path, route verdicts and ranking:
`docs/research/2026-12-21-ace-direct-conditioning.md`. Log: `progress.md`. Sources:
`docs/research/sources/2026-12-21-ace-direct-conditioning/`.

## What was run

All on CPU (`CUDA_VISIBLE_DEVICES=""`, `nice -n 15`), using ACE-Step 1.5's own VAE encoder, tokenizer and detokenizer,
built with ComfyUI's classes and weights read straight from `~/w/ComfyUI/models/checkpoints/ace_step_1.5_turbo_aio.safetensors`
(only `vae.*`, `model.diffusion_model.tokenizer.*`, `model.diffusion_model.detokenizer.*`; no DiT, no LM).

| script | venv | does |
|---|---|---|
| `scripts/prep_clips.py` | `.venv-music` | cuts 28 clips (69.1 s, 48 kHz stereo) to `audio/clips/*.npy`; manifest `results/clips.json` |
| `scripts/encode_codes.py` | ComfyUI `.venv` | clip → VAE mean and sampled latent → FSQ indices, digits, pre-quant values, hints → `audio/codes/*.npz` |
| `scripts/make_scale.py` | `.venv-music` | chromatic A2..A5 scales, sine / saw / vowel-like, 0.8 s notes on code boundaries |
| `scripts/analyse_codes.py` | `.venv-music` | pair comparisons, digit-wise agreement, pitch decoding → `results/codes_probe.{md,json}` |
| `scripts/analyse_scale.py` | `.venv-music` | per-note digits and alias intervals on the scales → `results/scale_probe.{md,json}` |

Reproduce:

```
nice -n 15 .venv-music/bin/python -I exp_output/ace_direct/scripts/prep_clips.py
CUDA_VISIBLE_DEVICES="" ACE_DIRECT_CROP_S=40 nice -n 15 ~/w/ComfyUI/.venv/bin/python -I exp_output/ace_direct/scripts/encode_codes.py
nice -n 15 .venv-music/bin/python -I exp_output/ace_direct/scripts/make_scale.py
CUDA_VISIBLE_DEVICES="" nice -n 15 ~/w/ComfyUI/.venv/bin/python -I exp_output/ace_direct/scripts/encode_codes.py scale_sine scale_saw scale_vowel
.venv-music/bin/python -I exp_output/ace_direct/scripts/analyse_codes.py
.venv-music/bin/python -I exp_output/ace_direct/scripts/analyse_scale.py
```

Cost: about 60-120 s and up to 10 GB RAM per 40 s clip on a loaded 12-core machine (the first clip, ru_orig, was encoded
at its full 69 s). The crop is safe because the tokenizer pools each 5-frame window independently, so every code depends
only on its own 200 ms; comparisons use the common length. Logs: `results/encode_log.txt`, `results/encode_scale_log.txt`.

## Clips

- RU s1, 8 lines (F major, E4 median), all on one timeline: the Awata guide (`ru_orig`), the same notes as "la", flute
  and sine guides, the +3-semitone Awata re-render (`ru_t67`), librosa pitch shifts ±1, ±2 of `ru_orig`, `ru_orig`
  delayed 80 ms; ACE takes from `exp_output/ace_ru_cover/`: K=0 cs 1.0 covers of the orig guide (s1-s4), K=0 covers of
  the sine guide (s1, s2), and plain cs 0 takes (s1, s2: ACE's own melody, same lyrics).
- EN main song (first 40 s): E4 and G4 (+3) Awata guides; K=1, K=2 (s1, s2) and K=3 takes of the E4 guide.
- EN alt song (first 40 s): flat-line guide, pexp 60, pexp 100 + vibrato (`exp_output/guide_pitch_p1/`), and the pexp 60
  build's dry vocal alone.

## Results

Full tables: `results/codes_probe.md`, `results/scale_probe.md`. Key numbers (sung frames, reference `ru_orig`):

| pair | exact code | digit 0 | digit 2 | digits 1,3,4,5 (mean) |
|---|---|---|---|---|
| same notes, "la" | 0.006 | 0.53 | 0.58 | 0.29 |
| same notes, flute | 0.019 | 0.47 | 0.62 | 0.32 |
| same notes, sine | 0.000 | 0.41 | 0.42 | 0.25 |
| +3 semitones, re-rendered | 0.000 | 0.03 | 0.08 | 0.23 |
| ACE K=0 take s1 / s2 | 0.000 | 0.53 / 0.62 | 0.68 / 0.63 | 0.19 / 0.21 |
| ACE plain take (own melody) | 0.000 | 0.13 | 0.17 | 0.24 |
| itself shifted 5 s (baseline) | 0.000 | 0.25 | 0.28 | 0.24 |
| delayed 80 ms | 0.000 | 0.60 | 0.71 | 0.22 |

- Pitch decoding (logistic on one-hot digits, leave one clip out, 9 guide clips): see `results/codes_probe.json`
  (`pitch_decoding`): about 45 % exact MIDI from all digits, 48 % from digits 0+2, 18 % from the other four; majority
  14 %. NMI with MIDI per digit about [0.28, 0.04, 0.20, 0.03, 0.02, 0.02]. Trained on guides only, the decoder reads
  the score from ACE-voiced takes at 53-69 % exact (RU K=0 53-57 %, EN K=1-3 65-69 %).
- Scales: digit 0 has a 6-semitone cycle, identical for saw and vowel tones (agreement 0.89); digits 0+2 alias at 6,
  12, 18, 24 semitones; full codes of the vowel tone repeat at 12 and 24. ACE's K=0 errors in
  `exp_output/ace_ru_cover/report.md` are +5/+6 and +12 semitones.
- Hints vs latents: cos 0.23-0.26, R² below 0, norm 10.4 vs 7.9. Hints are a conditioning embedding, not a latent.
- VAE posterior std 0.0003: sampling noise changes 0-0.5 % of codes.

## Interpretation and limits

- Pitch class and half-octave are coded voice-independently in two digits; register is not reliably coded. That is a
  mechanism for ACE's K=0 octave and tritone moves, inferred from the code tables, not tested by an intervention.
- The other digits mix voice, words, accompaniment and onsets; the probe cannot separate those, because every voice
  change in our clips also changed the accompaniment or the words, except the "la"/flute/sine guides.
- Indicative: 1-4 seeds per cell, two songs, a narrow sung range (MIDI 55-69) for the pitch decoder.
- Not done (no GPU): any generation. The first GPU test is in the doc's ranking ("Split the guide").

## Kept outside commits

`audio/` (clips as .npy, codes as .npz) is git-ignored: about 1 GB of clips, regenerable with the commands above.
