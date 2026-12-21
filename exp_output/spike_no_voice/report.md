# spike_no_voice: does ACE sound less synthetic when Awata is out of the noised start?

Spec: `docs/research/2026-12-21-spike-no-synthetic-voice.md` (section *Revised after the adversarial review* wins).
Review: `adversarial_review.md`. Log: `progress.md`. Audio and weights git-ignored (`.gitignore`).

## Status

CPU prep and the CPU falsifiers are done; GPU arms wait for "GPU free". This report is filled in as results arrive.

## CPU falsifiers

Full tables: `results/falsifiers.md`.

- **Code aliasing (idea 2): confirmed upward, not downward.** Our RU guide shifted +6 or +12 semitones keeps the
  same d0+d2 codes as often as the guide delayed by 80 ms (joint agreement 0.44 / 0.40 vs 0.42); +-1, +-2 are at the
  floor (0.01-0.09); -12 is at the floor too (0.08). ACE's RU errors are all upward, so the codes permit the move and
  a register prior picks it.
- **Pitch-limited LM codes (route 2): dropped.** A d0+d2 mask admits a median 3-4 notes per frame on voice-like tones,
  with a semitone neighbour in 39-58 % of frames.
- **Does the flat line ride the codes (idea 1):** pending GPU separation of the K=0/1/3 takes.

## Build (no node change)

- Guides: `scripts/make_voice_guides.py` rebuilds A0's guide bit-exactly (`recon`) and swaps only the lead; leads are
  RMS-matched to A0's vocal and mixed with A0's own gain, so the accompaniment is identical sample for sample
  (`results/guide_equality.txt`, max diff 3e-5 = FLAC quantisation).
- Carrier: `scripts/make_f0_carrier.py`, a vowel-like harmonic tone along A0's extracted f0 and loudness envelope;
  in-note motion 9.2 c / 48 % vibrating vs A0's vocal 11.5 c / 40 % (`results/carrier_motion.txt`).
- Driver: `scripts/run_cover.py --start-guide` sources the noised-start latent from a second audio; for A0's guide the
  workflow equals the stored A0 takes' (`results/workflow_check.txt`), so A0 takes are reused.

## Arms

See `scripts/sweep_v2.sh`. Results: `results/arms_table.md`.

## Listening

`scripts/make_listening.py` -> `exp_output/music_symbolic/finals/mp3_spike_no_voice/session{1,2,3}/`; key
`results/listen_key.md` (keep from the listener); scoring `scripts/score_listening.py`.
