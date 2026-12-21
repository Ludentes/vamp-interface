# spike_no_voice progress

Spec: docs/research/2026-12-21-spike-no-synthetic-voice.md. Appended after each milestone.

## 2026-12-21 start

- Read spec, ace-direct-conditioning doc + ace_direct report, guide_pitch_ru reports, ace_ru_cover report, guide-voice-humanising doc.
- A0 = exp_output/guide_pitch_ru takes `v3b_ru_c1f_pexp60fixvib_full_ru_acute_capA_dry_cs1.00_ns2_s{1..4}` (exist).
- Anchor "old flat Awata" = exp_output/ace_ru_cover takes `v3b_ru_c1f_full_ru_acute_capA_dry_cs1.00_ns2_s{1..4}` (exist).
- The existing sine/flute guides (ace_ru_cover) are for v3_ru_s1 8-line excerpt (F major), not v3b_ru_c1f full (G major):
  voiceless guides must be rebuilt for v3b_ru_c1f on the A0 guide's timeline with the same steady accompaniment.
- GPU held by electro-swing: CPU only until "GPU free".
- Coordinator: adversarial review running (writes adversarial_review.md, not mine to edit). A3/A4 installs paused until told; continue A1/A2 CPU prep.

## Milestone: A1/A2 CPU prep done

- `scripts/make_voice_guides.py`: rebuilds A0's guide mix with a swapped lead. `recon` reproduces A0's guide audio
  bit for bit (max diff 0). sine and flute leads (ace_ru_cover make_guides synths, from A0's score_sung MIDI) are
  RMS-matched to A0's vocal on sung frames and mixed with A0's own gain, so the accompaniment samples are identical
  (max diff 3e-5 = FLAC quantisation; `probes/guide_equality_check.py`, `results/guide_equality.txt`). Note: a plain
  peak-normalised mix (guide.py's) would have made the sine lead ~3x louder by RMS than Awata and lowered the
  accompaniment; that is why the A0-gain mix is used (`--peak-mix` keeps the old behaviour).
- `scripts/run_cover.py`: copy of guide_pitch_ru's driver, port 8244, `--start-guide G.json` puts a second guide's VAE
  latent into KSamplerAdvanced (nodes 15/16), codes still from `--guide`. No node change needed (answer 8 for A1 ruled out).
- `probes/workflow_check.py` (`results/workflow_check.txt`): for A0's guide the driver's workflow equals the stored A0
  takes' except staging path, output prefix, AAS path -> A0 takes reused. A1 adds only nodes 15/16 and
  6.latent_image; A2 differs only in the guide audio.
- `scripts/sweep_a1a2.sh`: cells A1_sine, A1_flute, A2_sine, A2_flute, seeds 1-4 (16 takes, ~6 s each).
- **Pre-registered carrier rule (before any take):** per arm (A1, A2) the carrier that goes to listening is the one
  with the higher median GigaAM recall over seeds 1-4; tie (within 0.02) -> higher median note hits. Both carriers are
  measured and reported.
- Awata distance / accompaniment similarity: guide_leak.py rows use the A0 (Awata) guide as reference for every arm.

## Redesign after the adversarial review (coordinator message)

- Spec section "Revised after the adversarial review" wins. Now: CPU falsifiers first (K=0 in-note motion, +-6/+-12
  shift encode, d0+d2 candidate-set count) -> results/falsifiers.md; carrier from A0's extracted f0 + loudness envelope;
  arms = 2x2 {codes Awata/carrier} x {start Awata/carrier}, self-cover, ACE-voice timbre ref at K=2. A2 dropped, A3/A4
  paused. Listening: >= 8 forced-choice trials per comparison (pass 7/8), <= 3 comparisons per session, timbre anchor
  A0 K=2 vs K=3, duplicate check kept. Note hits lead over kappa; recall diffs < ~0.07 are noise.
- The pre-registered sine/flute carrier rule above is void; the flat sine/flute guides stay archived (secondary
  "flat carrier" reference only).

## Milestone: f0-following carrier built (CPU)

- `scripts/make_f0_carrier.py`: pyin f0 (10 ms) + RMS envelope of A0's dry vocal stem (pexp60fixvib), gaps <= 60 ms
  bridged, vowel-like additive tone (fixed /a/-like formants, -6 dB/oct, no noise) along that f0 and envelope.
  12144 voiced frames, 270 bridged. Lead -> `guides/v3b_ru_c1f_f0car_*` via make_voice_guides.py guidefile=...;
  accompaniment identical to A0's (3e-5), lead RMS matched (0.1164 vs 0.1165), peak 0.926.
- Falsifier 3 (`probes/mask_candidates.py`, `results/mask_candidates.md`) done; falsifiers 1 and 2 running.
- Self-cover start source (decided before any take): a fresh A0-cell take at seed 5 (outside the listened seeds 1-4,
  so no self-cover trial is compared with its own source take), made by this driver with A0's workflow.

## Milestone: CPU falsifiers 2 and 3 done; 1 deferred to GPU separation

- results/falsifiers.md. F2: upward +6/+12 shifts alias at the 80 ms-delay ceiling (d0+d2 joint 0.44/0.40 vs 0.42),
  downward -12 does not (0.08); asymmetric, matches ACE's all-upward RU errors. F3: d0+d2 mask on voice-like sources
  admits a median 3-4 notes, +-1 neighbour in 39-58 % of frames -> route 2 (pitch-limited LM codes) dropped.
- F1 (K-dose in-note motion): separation of K=0/1/3 takes on CPU ~1.8 h/take at load ~40 -> stopped (killed my own
  k_motion job), reruns with GPU separation after "GPU free".
- A0/ANCHOR measurements on CPU: guide leak vs A0 guide and pitch motion done; note hits running.

## Waiting for "GPU free"

CPU prep done: guides (recon, sine, flute, f0car), driver, sweep_v2.sh, measure.sh, summarize.py, make_listening.py,
score_listening.py. Next on GPU: own ComfyUI on 8244 (systemd-run --user --scope -p MemoryMax=32G, --cache-none),
k_motion with GPU separation, then sweep_v2.sh, score.py, measure.sh, summarize.py, make_listening.py.
- Carrier check (results/carrier_motion.txt): f0car lead 9.2 c in-note, 0.48 held notes vibrating; A0 vocal lead
  11.5 c, 0.40. The carrier inherits A0's pitch motion (slightly smoother: pyin on a clean tone, 60 ms bridges).
- Still waiting for "GPU free" (GPU observed near idle at ~09:20, but no message yet).
- A0/ANCHOR measured on CPU (results/arms_table.md; *_a0_anchor copies): reproduces guide_pitch_ru numbers (A0 hits 0.938, kappa 0.702, recall 0.853; Awata dist 29.6, acc sim 0.859).

## GPU free (coordinator message) — starting ComfyUI 8244
- GPU (10:00-10:30): own ComfyUI 8244 started, falsifier 1 with GPU separation (K=0 as flat as K=2: flat line rides
  the codes), sweep_v2.sh 29 takes, harness on all, measure.sh, summarize.py; ComfyUI stopped (unit
  spike-no-voice-comfy). Listening sessions built (3 x 24 trials). Self-cover source take: hits 0.852.

## Milestone: measured results (listening open)

- results/arms_table.md. Awata-free starts (CawScar, SELF, CawSsine) fail the melody gate 0/4 (hits 0.79-0.88,
  CawScar recall 0.70); carrier codes lose words (recall 0.43-0.49); TREF = A0; A0K3 beats A0 on every measure
  (hits 0.984, recall 0.917, 1 skipped/seed, ring 11.3). Report: report.md. A3/A4 not built (paused by coordinator).
