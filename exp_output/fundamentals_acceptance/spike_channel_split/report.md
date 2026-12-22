# Spike: channel split, which ACE input route carries the band's word cost? (2026-12-22)

Answer: **(d) neither swap differs from the references beyond seed spread**; both arms land at the D2 end (read: no clean route found; (c) not excluded).
S1 (codes voice-only, start latent D2) median recall 0.716; S2 (codes D2, start latent voice-only) 0.694. References: both voice-only A1 0.818 (range
0.68-0.84), both D2 0.705 (range 0.55-0.82). Both arm medians are inside both reference ranges and nearer D2 (S1 0.011 from D2, 0.102 from A1;
S2 0.011 from D2, 0.124 from A1), so neither fits (a) or (b). Giving the codes a clean voice-only guide does not lift recall (S1), and giving the
start latent a clean guide does not either (S2). The A1-to-D2 gap itself (0.11) is only about half the per-arm seed range, so with 8 seeds the
test is weak: a real split of 0.05 per route would not show. S2's low seeds are weaker in Whisper (0.57 median vs 0.81 for S1).

## Medians (8 seeds, K=3; recall = GigaAM word recall; vocal swing = score-guided)
| arm | recall (range) | Whisper | skipped | kappa | aas | mix swing | vocal swing |
|---|---|---|---|---|---|---|---|
| S1 codes voice-only / start D2 | 0.716 (0.48-0.84) | 0.806 | 0 | 0.787 | 0.901 | 1.150 | 1.198 |
| S2 codes D2 / start voice-only | 0.694 (0.55-0.80) | 0.569 | 0 | 0.755 | 0.862 | 1.240 | 1.206 |
| ref A1 (both voice-only) | 0.818 (0.68-0.84) | 0.818 | 0 | 0.712 | 0.888 | 1.08 (spike_jazz_words) | 1.17 |
| ref D2 (both D2) | 0.705 (0.55-0.82) | 0.795 | 0 | 0.776 | 0.895 | 1.361 | 1.095 |

Per-take tables: `results/table.md` (`scripts/aggregate.py`). Per-seed recall: S1 [0.705 0.477 0.795 0.727 0.841 0.705 0.75 0.659];
S2 [0.545 0.568 0.773 0.705 0.795 0.682 0.75 0.659]. Skipped lines S1 0,2,0,0,0,0,0,1; S2 2,2,0,0,0,0,0,1.

## Swing
- Mix swing: S1 1.15 (the start latent carrying the band does not bring swing when the codes are voice-only), S2 1.24 (codes from D2, partly back);
  D2 both routes was 1.36, so the band's swing comes mostly from the codes route (S2 > S1), but neither arm reaches the 1.30 bar. Mix swing is the
  probe on the whole mix (reads ACE's own band), see spike_carve_bass for its caveats.
- Score-guided vocal swing: S1 1.198, S2 1.206 (vs D2 1.095, A1 1.17): flat in both, no route difference.
- aas coverage: S1 0.901 (like voice-only), S2 0.862 (below both references, 0.85 on seeds 1-2 where recall is low). kappa 0.79 / 0.76.

## Control
D2 seed 2 re-made with the scratch driver, `--start-guide` = `--guide` = D2: recall 0.523 vs stored 0.545 (delta 0.022, within 0.03), skipped 3 vs 3.
Passed on the first job of a fresh server.

## Method
- `scripts/run_cover_split.py`: copy of `fundamentals_acceptance/scripts/run_cover.py` (the acceptance driver, port 8244; the earlier spikes ran it through
  their wrappers; the original untouched) with `--start-guide`: LoadAudio 12 + VAEEncodeAudio 15 feed `KSamplerAdvanced.latent_image`; node 11 (`--guide`)
  still feeds the cover node. It refuses when the guides differ in seconds, bpm, keyscale, first_note_s, n_notes, vocal_median, audio frames or sample rate (both
  guides pass: 74.0 s, 120 bpm, Eb major, 81 notes, first note 2.317 s). Takes record `start_guide` and `start_guide_audio`.
- Guides: A1 = `spike_jazz_words/guides/..._a1_tr5_pexp60fixvib_acc-none_full.json`; D2 = `spike_carve_bass/guides/..._d2_acc-texture_full.json`.
  The takes' scoring MIDI is the codes-guide's score (identical sung notes in both).
- Lyrics: `data/song_spec/lyrics/umka_jazz.ru.txt` (stress-fixed), as spike_carve_bass used for D2; the A1 reference (0.818) used the older scratch copy
  `fundamentals_acceptance/lyrics/umka_jazz.ru.txt`, which differs in one stress mark (line 11). Caption jazz_swing, cs 1.0, acute, ACE ts "4".
- Scoring harness v1.4 (`scripts/score.py` with COVER_ARCH), swing via `swing_probe.py`, vocals separated by `scripts/separate_vocals.py` (copy), vocal swing
  `scripts/swing_vocal_score.py` (copy) with the D2 score MIDI. Guides not re-scored (stored: A1 guide 0.75, D2 guide 0.682 recall, 0 skipped).
- ComfyUI 8244 pid 3182560 under systemd-run MemoryMax=32G --cache-none, stopped by PID.

## Concerns
- A1 reference used the older lyrics copy (one stress mark), so S1/S2 versus A1 carries a small lyrics difference.
- Seed spread (about 0.3 per arm) swamps the A1-D2 gap; this design cannot resolve a split smaller than about 0.1 of median recall.
- Only one clean guide per route was tried: "voice-only" in the clean slot is A1 (acc none), not a swung texture guide.
