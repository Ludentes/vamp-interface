# spike_no_voice: does ACE sound less synthetic when Awata is out of the noised start?

Spec: `docs/research/2026-12-21-spike-no-synthetic-voice.md` (its section *Revised after the adversarial review*
wins). Review: `adversarial_review.md`. Log: `progress.md`. Audio and weights are git-ignored (`.gitignore`).
Russian main song v3b_ru_c1f, production cell K=2, cs 1.0, capA_dry, acute lyrics, seeds 1-4, harness v1.4 (GigaAM).

## Outcome in short (measured; the listening verdict is still open)

- **Every arm that takes Awata out of the noised start fails the melody gate.** The f0-following carrier start
  (CawScar) drops note hits to 0.853 and recall to 0.696, with 4-9 skipped lines per seed (A0: 0.938, 0.853, 0-5).
  The self-cover (start from an ACE take of A0) keeps the words (recall 0.843) but loses notes (0.786) and compounds
  its source take's errors (source 0.852). The flat sine start is the same as the carrier start (0.877, 0.676).
- **Carrier codes lose the words**, as predicted: recall 0.43-0.49, 9-15 skipped lines, note hits 0.66-0.68.
- **The ACE-voice timbre reference does nothing measurable**: every number equals A0's within seed noise.
- **K=3 on the pexp60fixvib guide (the timbre anchor) is better than A0 on every measure**: note hits 0.984
  (0.975-0.994), recall 0.917, one skipped line per seed, ringing 11.3 dB (under the 12 dB gate), with the same pitch
  motion (11.9 c / 36 %). Awata distance 30.4 vs 29.6, i.e. barely closer. K=3 was rejected on the old flat guide for
  ringing (12.6 dB); on the pexp guide it passes. Unasked side finding, worth its own check.
- **CPU falsifiers:** the flat in-note line rides the codes (K=0 covers of the flat guide are as flat as K=2), the
  codes alias upward at +6/+12 semitones in the song, and a d0+d2 mask cannot pin the melody (route 2 dropped).
- So the numbers point to **answer 2 at best for the Awata-free starts** (if the listener hears them as less synthetic:
  direction holds, but pitch pinning comes first) and **answer 6/4 if not**; for TREF, answer 5 for that route. Final
  answers wait for the listening sessions.

## Arms (medians over seeds 1-4)

`results/arms_table.md` (`scripts/summarize.py`). Note hits = score-note medians within 50 c
(`probes/take_note_hits.py`); in-note = pitch_motion.py; Awata distance = MFCC distance of the separated vocal to the
A0 (Awata) guide vocal; acc sim = separated accompaniment vs the A0 guide's (`probes/guide_leak.py`). Melody gate per
seed: note hits >= A0's lowest seed (0.883) and recall >= A0's same seed - 0.07 (spec: note hits lead, recall
differences under ~0.07 are noise; kappa reported, not gated).

| arm | codes / start | note hits (min-max) | kappa | recall | skipped s1-s4 | ring dB | in-note c / vib | Awata dist | acc sim | gate |
|---|---|---|---|---|---|---|---|---|---|---|
| ANCHOR | flat Awata / flat Awata | 0.968 (0.950-0.980) | 0.838 | 0.784 | 4,0,4,2 | 12.1 | 5.1 / 0.11 | 31.5 | 0.855 | 2/4 |
| A0 | Awata / Awata (control) | 0.938 (0.883-0.980) | 0.702 | 0.853 | 5,1,1,0 | 10.6 | 9.6 / 0.34 | 29.6 | 0.859 | 4/4 |
| A0K3 | Awata / Awata, K=3 | 0.984 (0.975-0.994) | 0.794 | 0.917 | 1,1,1,1 | 11.3 | 11.9 / 0.36 | 30.4 | 0.875 | 4/4 |
| CawScar | Awata / carrier (A1) | 0.853 (0.822-0.954) | 0.490 | 0.696 | 9,4,6,4 | 11.0 | 13.6 / 0.47 | 37.4 | 0.823 | 0/4 |
| CcarSaw | carrier / Awata | 0.677 (0.613-0.692) | 0.308 | 0.485 | 10,9,4,14 | 10.5 | 12.2 / 0.40 | 26.4 | 0.832 | 0/4 |
| CcarScar | carrier / carrier | 0.662 (0.634-0.730) | 0.110 | 0.426 | 12,15,12,12 | 12.8 | 10.6 / 0.41 | 46.2 | 0.801 | 0/4 |
| SELF | Awata / ACE take (A0 cell, seed 5) | 0.786 (0.736-0.831) | 0.474 | 0.843 | 5,0,4,0 | 10.4 | 14.3 / 0.45 | 33.0 | 0.823 | 0/4 |
| TREF | A0 + ACE-voice timbre ref | 0.938 (0.926-0.967) | 0.698 | 0.853 | 5,1,2,1 | 10.4 | 10.5 / 0.33 | 29.0 | 0.859 | 4/4 |
| CawSsine | Awata / flat sine | 0.877 (0.848-0.951) | 0.549 | 0.676 | 7,5,5,4 | 12.8 | 12.6 / 0.39 | 37.1 | 0.853 | 0/4 |

Per seed (hits / recall / skipped): A0 0.883/0.716/5, 0.951/0.814/1, 0.925/0.892/1, 0.980/0.922/0; CawScar
0.829/0.608/9, 0.878/0.745/4, 0.822/0.735/6, 0.954/0.657/4; SELF 0.762/0.725/5, 0.811/0.931/0, 0.736/0.755/4,
0.831/0.951/0. Self-cover source take (A0 cell, seed 5): hits 0.852, kappa 0.55, recall 0.853, 1 skipped
(`results/take_note_hits_self_source.json`, `results/harness/A0rerun_s5.json`).

Reading:
- **Register needs Awata in the start.** The carrier and the flat sine carry exactly A0's notes (the carrier even
  A0's f0 contour), yet both starts lose about 0.06-0.09 note hits and 0.16-0.18 recall. The start does more than add
  timbre: a voice-like latent at the right register and with syllable-shaped spectra is what ACE's RU voice locks to.
  A harmonic tone with an /a/ spectrum is not enough, with or without pitch motion (carrier 0.853 vs flat sine 0.877).
- **Awata distance follows the start, not the codes** (CcarSaw 26.4): with an Awata start and carrier codes the take is
  *closer* to Awata, and with Awata codes and a carrier start it is farther (37.4). The start carries the voice
  colour more than the codes do, consistent with the review's two-component reading (flatness via codes, colour via
  the start). A falling distance means nothing by itself (spec).
- **In-note motion rises above A0 in every Awata-free start** (13.6-14.3 c vs 9.6), toward ACE's plain 13-17 c.
  That is what a less synthetic take would show, but it may also be ACE drifting off our notes (hits fall at the same
  time); the listening has to say which.
- **TREF:** the timbre token with a separated ACE plain vocal changes nothing measurable, at K=2 as at K=0 (H3).
- **A0K3** passes every gate and beats A0 on hits, recall and skipped lines; if the listener does not hear it as more
  synthetic than A0 (session 1, the timbre anchor), K=3 is a candidate production change for RU (needs EN too).

## CPU falsifiers

Full tables: `results/falsifiers.md` (also `k_motion_table.md`, `shift_codes.md`, `mask_candidates.md`).

- **Idea 1 (synthetic sound enters through the start):** wrong for flatness. K=0 covers of the flat guide (codes
  only) are 5.4-5.9 c in-note, K=2 4.8-5.1 c, ACE plain 13-17 c; the start adds only a small monotone dose (vibrato
  share 0.26 -> 0.11 from K=0 to K=2). Voice colour may still enter through the start (Awata distance, above).
- **Idea 2 (aliasing):** upward yes, downward no. +6/+12 shifts of our guide keep d0+d2 at the 80 ms-delay ceiling
  (joint 0.44/0.40 vs 0.42), +-1/+-2 at the floor (0.01-0.09), -12 at the floor (0.08). ACE's RU errors are all upward:
  the codes permit the move, a register prior picks it.
- **Idea 4 (pitch-limited LM codes):** dropped. A d0+d2 mask on voice-like tones admits a median 3-4 notes per frame,
  a semitone neighbour in 39-58 % of frames.

## Build (no node change)

- Guides: `scripts/make_voice_guides.py` rebuilds A0's guide bit-exactly (`recon`, max diff 0) and swaps only the lead;
  leads are RMS-matched to A0's vocal on sung frames and mixed with A0's own gain, so the accompaniment is identical
  sample for sample (max diff 3e-5, FLAC quantisation; `results/guide_equality.txt`).
- Carrier: `scripts/make_f0_carrier.py`: a vowel-like harmonic tone (fixed /a/-like formants, -6 dB/oct) along A0's
  pyin f0 and RMS envelope; 9.2 c in-note, 48 % held notes vibrating vs A0's vocal 11.5 c / 40 %
  (`results/carrier_motion.txt`).
- Driver: `scripts/run_cover.py --start-guide` puts a second audio's VAE latent into KSamplerAdvanced; codes still come
  from `--guide`. For A0's guide its workflow equals the stored A0 takes' apart from paths
  (`results/workflow_check.txt`), so the A0 and ANCHOR takes are reused. Sweep: `scripts/sweep_v2.sh` (29 takes,
  10-25 s each on the 5090, own ComfyUI on 8244, stopped afterwards).
- Measurements: `scripts/score.py` (harness), `scripts/measure.sh` (leak, pitch motion, note hits), `scripts/summarize.py`.

## Listening (the open part)

`scripts/make_listening.py` -> `exp_output/music_symbolic/finals/mp3_spike_no_voice/session{1,2,3}/`: per comparison 8
blind forced-choice trials (seeds 1-4 x two 40 s excerpts: 3-43 s verse 1 + first chorus lines, 54-94 s verse 2 +
chorus), -18 LUFS, 320 kbps, metadata stripped, trials interleaved and sides drawn at random; 3 comparisons (24
trials, about 32 min) per session. Question: "Which of the two sounds less synthetic (more like a real singer)?"
Pass at 7/8.

- Session 1: timbre anchor (A0 K=3 vs A0), split guide (CawScar vs A0), duplicate (A0 vs A0, other seed).
- Session 2: carrier codes + Awata start (CcarSaw vs A0), self-cover (SELF vs A0), ACE timbre ref (TREF vs A0).
- Session 3 (a later day): split guide repeated (fresh shuffle and sides), no Awata at all (CcarScar vs A0), old
  flat-guide anchor (ANCHOR vs A0).

Fill `answers.md` in each session folder; score with `python3 exp_output/spike_no_voice/scripts/score_listening.py
N exp_output/music_symbolic/finals/mp3_spike_no_voice/sessionN/answers.md` (writes `results/listening_sessionN.md`).
Key: `results/listen_key.md`, keep it from the listener.

How the answers map (spec): session 1's timbre anchor or duplicate failing -> answer 7 for everything. An Awata-free
start (CawScar, SELF, CcarScar) called less synthetic -> answer 2 (fails the melody gate on every seed); called more
synthetic -> 6; no call -> 5 for that route, given the anchor passed. TREF no call -> 5 for the timbre token. A3/A4 were
paused by the coordinator (not built; not answer 8).

## Limits

- Four seeds per arm, one song; the melody gate band (A0's 4 seeds) is wide.
- One carrier design (fixed /a/ formants, no consonants); a better voice-like carrier could hold register better. The
  carrier and the flat sine scored alike, so pitch motion in the carrier did not matter for melody.
- The self-cover source is one ACE take with 0.852 note hits; its errors propagate.
- K=3's ringing (11.3 dB) is close to the 12 dB gate; check on EN before any switch.

## Missed routes (logged, not run)

K=1 on the pexp guide; cs < 1 with K=2; a start from the guide only on low notes; a smoothed guide latent; the hints
as the start (one take). After this run, the most promising is a **mixed start**: Awata latent where register matters
(low notes) and ACE's own take elsewhere, since Awata in the start is what holds register.

## Kept outside commits

Audio (`audio/`: takes, clips, codes, carrier lead; `guides/*.flac`), the 144 listening MP3s (221 MB), ComfyUI
staging copies under `~/w/ComfyUI/input/spike_no_voice/`, and logs matched by the global `*.log` ignore
(`logs/*.log`). All regenerable with the scripts above.
