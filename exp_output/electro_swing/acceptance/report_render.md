# Electro-swing acceptance run: Render stage report

Plan: `docs/superpowers/plans/2026-12-21-electro-swing-acceptance-run.md` (sections *Render the guide*, *Timing spike*,
*Covers*, *Deliver*). Compose stage: `report.md`. Log: `progress.md`. Research doc:
`docs/research/2026-12-21-electro-swing-acceptance.md`. Listening set: `exp_output/music_symbolic/finals/mp3_electro_swing/`.

## Outcome

- **Guides.**
  - EN uses pexp 100 + vibrato. RU uses pexp 60 + the `ru/x`, `ru/y` fix + vibrato; the RU voice is now confirmed by
    listening.
  - Tessitura 67 means no transposition: Gm, vocal C4–C5, median G4.
  - The accompaniment is the electro texture.
  - Tempo is 121.6 bpm (tracked), with the drums 6.0 dB under the vocal and 15/16 (EN) and 10/12 (RU) pushes
    landing where the score puts them.
- **Timing spike.**
  - ACE does not swing from the caption: plain ACE measures 0.98–1.07.
  - In cover mode ACE copies the guide's timing.
  - Ruling: swing is rendered into the guide at score level (`scripts/swing_tempo.py`), and every cover uses that
    guide.
- **Covers.**
  - Score-swung guide, electro_swing caption, cs 1.0, 8 seeds per language, at K=2 (the plan) and K=3 (added).
  - K=2 loses notes on this melody. K=3 holds them, and the vocal timbre moves no closer to the guide voice.
  - All covers swing (1.36–1.74) and keep most pushes (EN 0.75–1.0, RU 0.58–0.83, median 0.875 / 0.75). Plain ACE
    sits at chance (0–0.5).
- **Pass bar.**
  - Kappa ≥ 0.5 is met by 3/8 EN K=3 takes and 3/8 RU K=3 takes; no K=2 take meets it.
  - The guide itself only reads 0.517 (EN) and 0.559 (RU), because DTW chance is 0.50 on this narrow, repetitive
    melody. That makes the bar the guide's own ceiling here, and note hits carry the melody verdict.
  - Recall gates: no skipped lines in 11/16 EN and 16/16 RU takes. 4 takes pass every validated gate (all K=3).
- **Weak-beat twin.**
  - The no-push twin was verified: 0 pushes remain, and only the pushed syllables differ.
  - Seed-matched twin covers were made for the top 4 picks per language.
  - Pushed covers land their syllables at the push onset; the twins land them on the beat.
  - There are 8 blind A/B trials, awaiting listening.

## Tessitura

The brief asked for two things: the melody floor at or above F#4, and nothing higher than the range the v3 finals
used (top C5 = 72). The drafts span exactly an octave (untransposed 60–72), so both cannot hold at once: a floor of
F#4 puts the top at F#5. Chosen: `--tessitura 67`, the v3 finals' `_t67` rule, which targets a median of G4 (the
height final_v3 found ACE holds this voice at, F#4–G4). That gives transpose 0: Gm as composed, C4–C5, median G4. The
default build's -3 (Em, A3–A4) is replaced.

## Guide

`scripts/build_guide.sh DRAFT CFG TESS [SWING]` (env `NOPUSH=1` builds the twin). It is copied from guide_pitch_p1's
`build_arm.sh` and `build_vib_arm.sh`: build from `score` with the voice config, vibrato after the pitch load
(`add_vibrato.py`, OuHeadless with the pitch load off), mix, then `guide.py --acc electro`, then the full-length copy.

| guide | in-note c / held vibrating | notes within 15 c | note hits 50 c | kappa (chance) | recall | ring dB | drums vs vocal |
|---|---|---|---|---|---|---|---|
| EN pexp100vib (straight) | 19.8 / 26 % | 0.868 | 0.984 | 0.517 (0.50) | 0.867 | 6.4 | -6.0 dB |
| RU pexp60fixvib (straight) | 14.8 / 28 % | 0.913 | 0.978 | 0.559 (0.51) | 0.918 | 9.8 | -6.0 dB |

The 15-cent note-fidelity gate (P1) fails here: p95 is 30 c (EN) and 21 c (RU), on short notes at 122 bpm. Note hits
within 50 c are 0.98. The only check the guides fail is the provisional clicks check (EN also metallic_buzz).

## Timing spike (EN, seeds 1–4, K=2)

| arm | swing (mix) | pushes kept | kappa | note hits | recall |
|---|---|---|---|---|---|
| 1 plain ACE, electro_swing caption | 0.98–1.07 | 0.06–0.38 (chance) | -0.06–0.08 | 0.04–0.16 | 0.12–0.36 |
| 2 cover, straight guide | 1.00–1.05 | 0.38–0.94 | 0.19–0.29 | 0.66–0.78 | 0.44–0.81 |
| 3 cover, phase-vocoder swing 1.5 (throwaway) | 1.36–1.63 | 0.75–1.0 | 0.08–0.23 | 0.05–0.51 | 0.65–0.90 |
| 3b cover, score-level swing 1.5 | 1.55–1.74 | 0.81–1.0 | 0.33–0.39 | 0.70–0.76 | 0.90–0.95 |

- **Arm 3.** The phase-vocoder retime damaged the vocal: the guide's own note hits fell to 0.50 and its voiced
  share to 0.79. That arm proved that a swung guide gives a swung cover, but it was not usable as a guide.
- **Arm 3b** (added) swings natively, with no audio warping. `swing_tempo.py` replaces the electro build's flat
  tempo map with alternating eighth tempos, at 101.7 bpm for the first eighth and 152.5 bpm for the second. Every
  beat still lasts 60/122 s, so beats, bars, the kick and clap and the guide's start do not move. OpenUtau and the
  bass/stab render follow the map. `guide_swing.py` wraps guide.py so its breath filter uses the swung map.
- **Diagnostic cells** on the straight guide (`diag_takes.sh`):
  - The capA_dry caption at K=2 gives note hits 0.68–0.79, so the caption is not what costs notes.
  - K=3 gives note hits 0.89–0.94, kappa 0.40–0.52, recall 0.86–0.94 and ringing 7–8 dB.

## Covers (score-swung guide, electro_swing caption, cs 1.0, seeds 1–8)

| cell | kappa med (min–max) | note hits | recall | takes with skipped lines | ring dB | pushes kept | swing | pass all gates | MFCC to guide | accomp sim |
|---|---|---|---|---|---|---|---|---|---|---|
| EN K=2 | 0.334 (0.26–0.39) | 0.744 (0.70–0.77) | 0.902 | 3/8 | 9.8 | 0.875 (0.75–1.0) | 1.63 | 0/8 | 40.2 | 0.73 |
| EN K=3 | 0.477 (0.36–0.53) | 0.863 (0.85–0.93) | 0.886 | 2/8 | 9.0 | 0.875 (0.75–0.94) | 1.56 | 2/8 | 39.1 | 0.80 |
| RU K=2 | 0.379 (0.26–0.47) | 0.784 (0.73–0.87) | 0.869 | 0/8 | 8.6 | 0.75 (0.67–0.83) | 1.54 | 0/8 | 38.6 | 0.74 |
| RU K=3 | 0.467 (0.40–0.58) | 0.887 (0.88–0.92) | 0.877 | 0/8 | 8.3 | 0.75 (0.58–0.83) | 1.49 | 2/8 | 37.1 | 0.83 |
| plain EN (spike, 4) | -0.02 | — | 0.34 | 4/4 | 7.5 | 0.25 (chance) | 1.01 | 0/4 | — | — |
| plain RU (4) | -0.04 | — | 0.63 | 4/4 | 5.1 | 0.21 (chance) | 1.00 | 0/4 | — | — |

- **Failed gate.** The validated gate that fails is melody_shape, which follows kappa. The provisional checks that
  fail are metallic_buzz and clicks, as in every earlier run.
- **Copy check** (`probes/guide_leak.py`). Vocal MFCC distance to the guide voice is about 37–40 in all cells,
  against 29.8 for P1's pexp100vib takes and 40.7 for the P1 baselines. So the vocal is not pulled toward Awata at
  K=3. Accompaniment similarity rises from K=2 to K=3 (EN 0.73 → 0.80, RU 0.74 → 0.83): K=3 copies more of the
  guide's synthetic bass and stabs.
- **Pitch motion in the takes** (`results/pitch_motion_cov.txt`): 12–19 c in-note in every cell, which is ACE's
  natural level.
- **Timing probe caveat.** On-beat control syllables read as "pushed" in 0–50 % of takes (RU noisier). The probe
  separates covers (pushes kept 0.58–1.0) from plain ACE (0–0.5), but a single take's push-kept is coarse.

## Picks (`scripts/picks.py`, `results/picks.md`)

The rank is the final_v3 rule with kappa as a floor. After the kappa tier come the provisional checks, then note
hits, then recall.

| language | rank | take | kappa | note hits | recall | ring dB | pushes kept | swing |
|---|---|---|---|---|---|---|---|---|
| EN | 1 | cov_en_k3_s4 | 0.503 | 0.929 | 0.873 | 8.5 | 14/16 | 1.55 |
| EN | 2 | cov_en_k3_s7 | 0.526 | 0.855 | 0.918 | 8.3 | 14/16 | 1.63 |
| EN | 3 | cov_en_k2_s4 | 0.387 | 0.704 | 0.949 | 9.7 | 13/16 | 1.59 |
| RU | 1 | cov_ru_k3_s4 | 0.524 | 0.924 | 0.891 | 7.6 | 7/12 | 1.43 |
| RU | 2 | cov_ru_k3_s2 | 0.576 | 0.924 | 0.855 | 7.0 | 10/12 | 1.61 |
| RU | 3 | cov_ru_k2_s2 | 0.431 | 0.835 | 0.836 | 7.5 | 10/12 | 1.66 |

Plain baselines in the set are spike1_plain_en_s1 and plain_ru_s3, picked by fewest skipped lines, then fewest gates,
then recall.

## No-push twin

**Build.** `scripts/build_nopush.py` wraps `load_draft`: each push in `check_draft`'s list starts on its felt
beat (same pitch, same note end, so the duration shrinks by the push). In a word-internal push (EN "out-SIDE", RU 6 of
12) the previous syllable is held over the freed eighth, because a rest inside a word fails the phonemizer. The
electro texture voices its stabs against the melody sounding at that moment, so the twin computes its accompaniment
on the pushed song. Everything else is identical: swing 1.5, tessitura 67, voice configs, vibrato, drums.

**Verified** (`probes/verify_twin.py`, `probes/out/verify_twin_*.json`):
- EN: 16/16 pushes moved onto the beat, 0 remaining, 1 previous note held, 17 vocal events changed, no other
  vocal differences.
- RU: 12/12 moved, 0 remaining, 6 previous notes held, 18 events changed, no other differences.
- Accompaniment and drums are identical in both languages.
- Timing probe on the twin guides: syllables found at the old push onsets 0.19 (EN) and 0.42 (RU), against 0.94 and
  0.83 on the pushed guides. Read those twin numbers as the probe's false-positive level on a guide.

**Twin covers.** Same cell (K, electro_swing caption, cs 1.0) and same seed as each of the top 4 picks per language
(`scripts/twin_takes.sh`), scored the same way (`scripts/score_twins.sh`). P is the pushed take, T its twin.
"Pushed-onset hits" means a vocal onset within 80 ms of the push onset; "on-beat" means a vocal onset on the
felt beat.

| pick | kappa P/T | note hits P/T | recall P/T | ring P/T | pushed-onset hits P/T | on-beat P/T | swing P/T | gates failed P/T |
| en_k3_s4 | 0.503 / 0.462 | 0.929 / 0.934 | 0.873 / 0.899 | 8.5 / 6.8 | 0.88 / 0.12 | 0.00 / 0.88 | 1.54 / 1.66 | - / melody_shape |
| en_k3_s7 | 0.526 / 0.478 | 0.855 / 0.843 | 0.918 / 0.892 | 8.3 / 6.2 | 0.88 / 0.19 | 0.00 / 0.75 | 1.62 / 1.62 | - / melody_shape |
| en_k2_s4 | 0.387 / 0.270 | 0.704 / 0.771 | 0.949 / 0.911 | 9.7 / 8.2 | 0.81 / 0.19 | 0.06 / 0.81 | 1.59 / 1.65 | melody_shape / melody_shape |
| en_k3_s6 | 0.481 / 0.414 | 0.909 / 0.903 | 0.905 / 0.899 | 8.2 / 6.7 | 0.75 / 0.25 | 0.00 / 0.75 | 1.58 / 1.65 | melody_shape / melody_shape |
| ru_k3_s4 | 0.524 / 0.567 | 0.924 / 0.944 | 0.891 / 0.882 | 7.6 / 9.2 | 0.58 / 0.17 | 0.00 / 0.83 | 1.43 / 1.55 | - / - |
| ru_k3_s2 | 0.576 / 0.524 | 0.924 / 0.926 | 0.855 / 0.836 | 7.0 / 10.9 | 0.83 / 0.17 | 0.00 / 0.75 | 1.61 / 1.58 | - / - |
| ru_k2_s2 | 0.431 / 0.494 | 0.835 / 0.898 | 0.836 / 0.818 | 7.5 / 11.8 | 0.83 / 0.17 | 0.00 / 0.67 | 1.66 / 1.66 | melody_shape / melody_shape |
| ru_k2_s3 | 0.447 / 0.419 | 0.785 / 0.728 | 0.809 / 0.818 | 7.7 / 12.0 | 0.75 / 0.17 | 0.08 / 0.83 | 1.50 / 1.54 | melody_shape / melody_shape,metallic_ringing |

- **The pushes survive ACE and are what the probe sees.** Every pushed cover lands 0.58 to 0.88 of its syllables at
  the push onset and almost none on the beat (0 to 0.08). Every twin lands 0.12 to 0.25 at the old push onset and
  0.67 to 0.88 on the beat.
- **Melody is unchanged.** Note hits, recall and swing are about equal across each pair.
- **Ringing differs by language.** The EN twins ring 1.5 to 2 dB less. The RU twins ring 1.6 to 4.5 dB more; ru_k2_s3's
  twin fails metallic_ringing. Seed noise or an effect of the change is not separated by one take per seed.
- **Whether the pushes sound better** is for the blind pairs in `finals/mp3_electro_swing/weak_beat_ab/`. The key is in
  `results/weak_beat_ab_key.md`.

## Reproduce

```
A=exp_output/electro_swing/acceptance
bash $A/scripts/build_guide.sh es_en_a1 $A/scripts/cfg_en_pexp100.json 67 [1.5]      # and es_ru_a1 cfg_ru_pexp60fix
NOPUSH=1 bash $A/scripts/build_guide.sh es_en_a1 $A/scripts/cfg_en_pexp100.json 67 1.5   # twins
bash $A/scripts/guide_probes.sh
cd /home/newub/w/ComfyUI && systemd-run --user --scope -p MemoryMax=32G --unit=es-accept-comfy .venv/bin/python main.py \
  --listen 127.0.0.1 --port 8243 --cache-none --output-directory /home/newub/w/vamp-interface/$A/audio
bash $A/scripts/spike_takes.sh; bash $A/scripts/diag_takes.sh; bash $A/scripts/covers.sh; bash $A/scripts/twin_takes.sh en|ru
python3 $A/scripts/score.py 'spike*'; bash $A/scripts/note_hits.sh 'spike*' note_hits_spike; bash $A/scripts/timing_spike_probe.sh
bash $A/scripts/score_covers.sh; bash $A/scripts/score_twins.sh
.venv-music/bin/python -I $A/probes/verify_twin.py es_en_a1 $A/builds/es_en_a1_t67_sw15_pexp100vib $A/builds/es_en_a1_t67_np_sw15_pexp100vib
python3 $A/scripts/make_mp3.py
bash exp_output/music_symbolic/probes/uvrun.sh python -I $A/scripts/make_ab.py cov_en_k3_s4=twin_en_k3_s4 ...   # 8 pairs, see progress.md
```

## Files (all in this folder unless noted)

- `scripts/`:
  - guide builds: `build_guide.sh`, `swing_tempo.py`, `guide_swing.py`, `build_nopush.py`, `retime_swing.py`
    (throwaway), plus `add_vibrato.py`, `ou_env.sh` and the configs `cfg_en_pexp100.json`, `cfg_ru_pexp60fix.json`;
  - takes: `run_cover.py` (with `--plain`), `spike_takes.sh`, `diag_takes.sh`, `covers.sh`, `twin_takes.sh`;
  - scoring and delivery: `score.py`, `note_hits.sh`, `leak.sh`, `timing_spike_probe.sh`, `timing_covers.sh`,
    `guide_probes.sh`, `score_covers.sh`, `score_twins.sh`, `table.py`, `picks.py`, `make_mp3.py`, `make_ab.py`.
- `probes/`:
  - `timing_probe.py` (swing ratio and push landing);
  - `drums_level.py`, `verify_twin.py`;
  - copied from earlier runs: `take_note_hits.py`, `guide_leak.py`, `pitch_motion.py`, `note_fidelity.py`;
  - outputs in `probes/out/`.
- `results/`:
  - harness JSONs and batch CSVs;
  - `note_hits_*.json`, `timing_*.txt`, `leak_cov.json`, `pitch_motion_cov.txt`, `guide_*`;
  - `picks.md`/`.json`, `mp3_set.json`, `weak_beat_ab_key.md`.
- `takes/` (one JSON per take with its workflow), `logs/runs.jsonl`, `guides/*.json` and MIDI, and `builds/*/logs/*.json`.
- Git-ignored (local only): `audio/` (takes), `aas/`, the guides' FLAC, the builds' audio, and the MP3s.
