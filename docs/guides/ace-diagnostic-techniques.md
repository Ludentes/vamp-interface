# Low-level diagnostics for ACE-Step covers

When a cover loses something (words, register, swing, a line), this guide shows how to find which layer lost it,
from the guide audio through to ACE's output. Each technique below names the layer it checks, the script that runs
it, what it costs, and the control that must pass before its number counts.

This file is mutable. When a new probe proves itself, add it here in the same commit as the dated research doc that
used it. Settings for production runs live in `ace-cover-production-recipe.md`, not here. Kirill, 2026-12-22: "the
very low level diagnostic techniques are a separate interesting item. Let's document that".

## The path a guide takes (what each probe looks at)

| Layer | What it is | Resolution |
|---|---|---|
| Guide mix | `scripts/music_symbolic/guide.py`: `norm(norm(v) + 0.5·norm(piano) + drums)`, drums RMS-matched 6 dB under the vocal; piano is peak-scaled, not loudness-scaled | 48 kHz |
| VAE latent z | Oobleck encoder, nonlinear, near-deterministic | 64-d, 25 Hz |
| Codes | Per 5-frame window, on its own: attention pool, then FSQ to 6 digits; digits 0 and 2 carry pitch class (aliasing at 6 and 12 semitones), digits 1, 3, 4, 5 carry mix texture (voice, words, band, onsets) | 16 bit / 200 ms |
| Hints | Detokenizer: codes expanded back to 25 Hz; this is the DiT source channel for the first int(N·s) steps | 64-d, 25 Hz |
| Noised start | x = σ_K·noise + (1−σ_K)·z, the guide's full latent. With shift 3 and 8 steps: K=2 gives σ 0.90 (10 % guide), K=3 gives σ 0.83 (17 % guide) | 25 Hz |
| Text | Caption via the text encoder; lyrics via Qwen3 layer-0 embeddings plus an 8-layer lyric encoder; a timbre token (silence in our node). All are packed into one cross-attention memory, so caption and lyric tokens share one softmax | tokens |
| DiT | 24 layers (sliding 128 / full attention); cross-attention heads in layers 2–6 do the lyric-to-time alignment | 12.5 Hz patches |
| Output | VAE decode; harness scores | audio |

Architecture and code citations: `docs/research/2026-12-21-ace-direct-conditioning.md`, *How ACE-Step 1.5 is
conditioned*.

## Techniques, layer by layer

**Rebuild control (guide mix).**
- What: rebuild the guide from its stems exactly as `guide.py` mixes it, and correlate with the FLAC on disk. Every
  per-stem probe below depends on this; a mismatch means the probe is measuring a different guide.
- Script: `exp_output/fundamentals_acceptance/diagnosis_recall/make_code_clips.py`.
- Cost: seconds on the CPU.
- Pass: correlation ≥ 0.99. Measured 0.999 on jazz, blues, modal and electro (2026-12-22).

**Voice-vs-band level per code window (guide mix).**
- What: voice level minus band level in dB over sung 200 ms windows, full band and 300–3400 Hz, with the share of
  windows where the band is louder. Answers "is the band simply masking the voice?"
- Script: `diagnosis_recall/band_vs_voice.py`.
- Cost: seconds.
- Bands measured: full spectrum, 300–3400 Hz, 3–8 kHz (consonants), and the kit alone at 3–8 kHz.
- 2026-12-22 result: the whole-spectrum level misled (jazz +5.5 dB looked fine). At 3–8 kHz the jazz kit was 16 dB over
  the voice in every sung window, and that guide lost its words. Always check the consonant band.

**Harness on the guide itself (guide mix).**
- What: score the guide like a take (recall, skipped lines, line coverage). This separates "the guide is already
  unintelligible" from "ACE lost it".
- Script: `diagnosis_recall/run_guides.sh` (harness v1.4).
- Cost: about 1 minute per guide on the CPU.
- Caveat: an ASR reading of the guide does not predict cover recall. The jazz guide reads 0.68 and its covers 0.09;
  the jazz guides of every spike arm read 0.68–0.82 whatever their covers did.

**Note timing (score).**
- What: notes per second, the share of notes under 0.25 s, and the pitch range, from the sung-score MIDI. Flags
  syllable rates or registers outside what earlier songs survived.
- Script: `diagnosis_recall/syllable_rate.py`.

**Latent and code encoding (VAE, codes, hints).**
- What: ACE's own VAE encoder, tokenizer and detokenizer, loaded from the AIO checkpoint and run on the CPU. Writes the
  latent mean, one sample, the code indices, the 6 quantized digits and the hints per clip.
- Script: `exp_output/ace_direct/scripts/encode_codes.py`. Clips go in `exp_output/ace_direct/audio/clips/*.npy` as
  stereo 48 kHz.
- Cost: about 5–10 minutes per minute of audio on the CPU. It keeps the GPU free.
- `--decode-hints` VAE-decodes the hints and the latent so you can hear what the codes alone carry. Treat the hints
  audio as a curiosity: hints are not a reconstruction of the latent (cos 0.23–0.26).

**Code disturbance (codes).**
- What: compare a guide with a variant of itself (band vs voice alone, straight vs swung, another singer) on sung
  windows. Reports latent cosine, hint cosine, pitch-digit agreement (digits 0+2), texture-digit agreement, and exact
  code agreement, against a timing-destroyed baseline (codes shifted by 7 windows).
- Script: `diagnosis_recall/code_disturbance.py`.
- It shows whether a change to the guide reaches what the DiT is told.

**Digit meaning (codes).**
- What: mutual information between each digit and the sung MIDI note, plus a pitch decoder trained leave-one-clip-out.
  Chromatic test scales (saw and vowel-like) show the 6- and 12-semitone aliasing.
- Scripts: `exp_output/ace_direct/scripts/analyse_codes.py`, `make_scale.py`, `analyse_scale.py`.
- Results: `exp_output/ace_direct/results/{codes,scale}_probe.md`.
- Rerun it when a new guide kind (another synth, an instrument) is proposed as a code source.

**Lyric alignment inside the DiT (layers 2–6).**
- What: the ACE lyric-coverage score (`AceStepLyricCoverage`, ComfyUI node `custom_nodes/ace_lyric_coverage`).
  It is upstream's attention alignment score: cross-attention of fixed heads in layers 2–6 on the final latent,
  coverage, monotonicity and confidence, plus per-line coverage and DTW timestamps (ours).
- It is ACE's own view of whether each line landed, independent of the ASR. Per-line coverage locates a skipped line.
- Cost: one extra DiT pass up to layer 6 per take; it runs inside the cover workflow.
- Read with the harness: low coverage with low recall means ACE never placed the words. High coverage with low recall
  means the words were placed but are unclear (articulation, mix, ASR).

**Seed reproduction control (whole path).**
- What: re-make one or two earlier takes before any new arm.
- Pass: bit-identical audio, or recall within about 0.03 (GPU nondeterminism: one jazz take had correlation 0.96 and
  recall 0.09 → 0.16).
- Without it, a difference between arms may just be drift.

**Swing probes (timing).**
- Mix probe: `exp_output/electro_swing/acceptance/probes/timing_probe.py`, the long/short ratio on swung eighths.
- Pass: it must separate the swung guide from the straight one.
- Caveat: unreliable on a vocal-only mix; it found the tempo 143 and the ratio 0.97 on one.
- A measure on the separated vocal is being built in `exp_output/fundamentals_acceptance/spike_thin_band/`.

**Channel-split arms (DiT inputs, GPU).**
- What: because the codes/hints channel and the noised-start channel are separate inputs, feed each from different
  audio (codes from guide A, start latent from guide B). The 2×2 {voice-only, band} × {codes, start} locates which
  channel loses a property. `KSamplerAdvanced` takes any latent, so only the driver changes.
- Planned, not yet run (see *Open*).

**Seed-paired comparison (analysis).**
- What: every arm uses the same production seeds, and seed effects are large (some seeds are weak in every arm). Take
  per-seed differences against a reference arm and run an exact sign-flip test.
- Script: `exp_output/fundamentals_acceptance/diagnosis_recall/paired/paired.py`.
- Why: at 8 seeds a median comparison cannot resolve gaps under about 0.15 (the seed range is about 0.3); paired
  differences resolved 0.07 (p 0.016) on jazz.

**One-factor arms (GPU).**
- What: one change per arm, same 8 seeds, the guide scored too, the enumerated answers written down before the run.
- Template: `exp_output/fundamentals_acceptance/spike_jazz_words/` (brief in the session ledger, report and scripts in
  the folder).

## Order of use

1. Run the cheap CPU checks first: rebuild control, harness on the guide, level per window, note timing.
2. Encode the guide and its variants and compare the code disturbance (CPU).
3. Only then run GPU arms, with the seed control. Use channel-split arms when the question is which input carries a
   property; use one-factor arms when the question is which guide feature causes it.
4. Read the lyric-coverage score with the recall on every take.

## Open

- Whether code disturbance on sung windows predicts cover recall across songs. If it does, it becomes a CPU preflight
  gate before GPU runs. Data so far is in `docs/research/2026-12-22-ace-cover-input-math.md`.
- The channel-split 2×2 on jazz.

## Switch a part off and make the same covers again

Attention pictures show where a head looks, not whether the song needs it. `scripts/number_guide/cover_lab.py` makes the same eight takes with chosen heads off, with random heads off (always include this control), or with one word
token's content removed; `lab_table.py` compares them seed by seed. 40 covers take half a minute, the scoring several minutes. First result: `docs/number-guide/findings.md`, *Seven heads read the lyrics*.

## Which heads read the words

`scripts/number_guide/trace_generator.py` saves a take's inside, `attention_heads.py` ranks all heads. Two traps: compare with the attention while *other* words are sung, and shift the score's clock to the cover's (the intro is trimmed).
