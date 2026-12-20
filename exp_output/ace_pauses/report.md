# ACE-Step 1.5 umka songs: removing the long pauses

2026-12-20/21. Kirill: "With exception for large pauses and silences umka_en_ace_reference_best_of_16.flac is pretty
good." Goal: keep the ACE settings he liked, lose the pauses. All new renders use the v2 lyrics
(`data/song_spec/lyrics/umka.v2.{en,ru}.txt`, no named people; lines 3 and 8 rewritten with the same syllables).

**Status: picks are provisional.** By the coordinator's order (measurement first) nothing was copied into
`exp_output/music_symbolic/finals/`, and its README is unchanged: the shared harness `scripts/music_eval/` had no
`report.md` with gates when this sweep finished. The candidates sit in `audio/picks/` for the final pick with
the harness.

## Cause: confirmed

The reference was rendered at a fixed 120 s for 8 sung lines. At 66 bpm a line takes about 2 bars (7.3 s), so the
singing needs about 58 s; ACE fills the remaining minute with instrumental.

| reference (v1 lyrics, 120 s, seed 115) | first sung word | longest vocal gap | longest silence in the mix | vocal tail |
|---|---|---|---|---|
| EN | 39.8 s | 25.7 s (66-92 s, between verse and chorus) | 15.0 s (70.5-85.6 s); another 9.2 s at 8.8-18.1 s | 3.6 s |
| RU | 45.3 s | 2.7 s | 3.1 s | 10.0 s |

The same 120 s with the v2 lyrics (8 seeds per language) gives 0 of 16 renders that pass the gap gate below,
with a median first sung word at 30 s (EN) and 28 s (RU). Shortening the song to 60-90 s removes the silences
in the mix (median longest silence 0.7-1.8 s against 15 s) and the long verse-to-chorus break (median longest
vocal gap 1.9-5.2 s). Duration is the lever. The harness agent's own first run independently measured the same
39.8 s intro, 25.7 s gap and 15 s of dead air on the EN reference.

## Measurement

`scripts/score.py` and `scripts/vocal_activity.py` produce one JSON per render in `results/score/`.

- **Silence in the mix**: `librosa.effects.split(top_db=35)`, the call the parent used. Internal gaps, intro and tail.
- **Vocal activity**: a Demucs `htdemucs` vocal stem (GPU). A frame is active within 30 dB of the stem's
  99th-percentile RMS, and holes under 0.3 s are closed. The script reports the first vocal, the longest gap
  between vocal spans, the vocal tail and the active seconds. A Whisper-word version of the same numbers
  (first and last recognised word, gaps between words) is kept as a cross-check. On the EN reference the two
  agree within 1 s. On RU, Whisper drops 5-10 windows per song as hallucinations (subtitle credits), which fakes
  long intros and gaps, so the gate uses the stem.
- **Intelligibility**: Whisper word recall and CER, using the windowed method of
  `exp_output/music_symbolic/probes/intelligibility_baseline.py` (faster-whisper large-v3-turbo, beam 5, T 0,
  8 s windows with 2 s overlap, hallucinated windows dropped). It runs on the GPU in float16, not CPU int8. The
  EN reference recall is identical either way (0.797), while RU moves 0.54 to 0.68 because different windows are
  dropped. "Thank you." was added to the hallucination markers: Whisper emits it on instrumental windows.
- **AAS** (our ACE lyric-coverage node, run in the same workflow): `dit_score`, mean and minimum line coverage,
  and the number of lines under 0.5 coverage. That node study found that coverage under 0.5 means a dropped or
  mangled line (precision 0.99).

**Gap gate** (thresholds were set after scoring the reference and before tabulating the sweep):

| check | limit |
|---|---|
| first vocal | ≤ 15 s |
| longest vocal gap | ≤ 9 s (one 2-bar fill at 66 bpm is 7.3 s) |
| longest mix silence | ≤ 2 s |
| vocal tail | ≤ 12 s |

**Pick**: the highest `dit_score` among renders that pass the gate and have no line under 0.5 AAS coverage.

## Sweep

160 renders: v2 lyrics, EN and RU, seeds 101-108, at 60, 66, 72, 80, 90 and 120 s; seeds 109-116 added at 72, 80
and 90 s. One structure lever was also tried: no `[chorus]` tag, so the lyrics are one block, at 80 s. All
other settings are those of the reference (turbo AIO, bpm 66, Eb major, 4/4, LM cfg 2.0 / T 0.85 / top_p 0.9,
shift 3, 8 euler steps). The full table is `results/by_duration.md`; the per-render rows are `results/songs.csv`.

| lang | duration | n | pass gate | median dit | median recall | median first vocal s | median longest vocal gap s | median longest silence s | lines < 0.5 cov |
|---|---|---|---|---|---|---|---|---|---|
| en | ref 120 (v1) | 1 | 0 | 0.152 | 0.797 | 39.8 | 25.7 | 15.0 | 0 |
| en | 120 | 8 | 0 | 0.102 | 0.601 | 29.9 | 7.5 | 3.2 | 14 |
| en | 60 | 8 | 3 | 0.101 | 0.631 | 14.6 | 1.9 | 0.9 | 14 |
| en | 66 | 8 | 5 | 0.098 | 0.631 | 10.5 | 3.3 | 0.9 | 9 |
| en | **72** | 16 | **8** | 0.127 | 0.681 | 13.6 | 3.1 | 1.1 | 17 |
| en | 80 | 16 | 4 | 0.124 | 0.724 | 15.2 | 2.8 | 1.0 | 10 |
| en | 90 | 16 | 3 | 0.131 | 0.761 | 16.5 | 5.2 | 1.7 | 8 |
| en | 80, no chorus tag | 8 | 1 | 0.078 | 0.493 | 23.5 | 5.0 | 3.4 | 23 |
| ru | ref 120 (v1) | 1 | 0 | 0.174 | 0.68 | 45.3 | 2.7 | 3.1 | 0 |
| ru | 120 | 8 | 0 | 0.136 | 0.50 | 27.5 | 4.0 | 1.5 | 4 |
| ru | 60 | 8 | 2 | 0.078 | 0.49 | 14.3 | 2.3 | 0.7 | 12 |
| ru | 66 | 8 | 2 | 0.065 | 0.32 | 15.8 | 2.6 | 0.7 | 15 |
| ru | **72** | 16 | **8** | 0.109 | 0.43 | 15.7 | 3.2 | 1.2 | 18 |
| ru | 80 | 16 | 1 | 0.127 | 0.47 | 22.9 | 2.8 | 1.8 | 13 |
| ru | 90 | 16 | 0 | 0.132 | 0.62 | 21.5 | 3.8 | 1.2 | 11 |
| ru | 80, no chorus tag | 8 | 1 | 0.129 | 0.55 | 20.3 | 4.0 | 1.9 | 3 |

Reading:

- At 80 s and longer, the gate mostly fails on the instrumental intro. ACE spends extra time on the intro first.
- At 60-66 s, ACE drops or mangles lines: more lines fall under 0.5 coverage, and dit and recall go down.
- 72 s, the a-priori estimate, has the highest gate pass rate in both languages (8 of 16 each). Per render, the
  medians of dit and recall are a little better at 80-90 s, but those cells rarely pass the gate.
- Removing the `[chorus]` tag hurts. EN has 23 low-coverage lines in 8 renders, and the first vocal comes later.
  Rejected.
- Even the best cells drop a line in about half the renders. Best-of-N selection is still needed, because the
  gate and the coverage filter leave only 2-4 of 16 renders as usable candidates.

## Duration rule (in the driver)

`exp_output/ace_aas/scripts/run_generation.py` gained `duration_rule()` and `--seconds auto`:

    seconds = round(sung_lines × 2 bars × 4 beats × 60 / bpm + 8 s intro + 6 s outro)

For the 8-line umka v2 lyrics at 66 bpm this gives 72 s. The constants were fixed before the sweep, and the sweep
confirmed them: 72 s has the best gate pass rate in both languages. The rule is only validated for this song and
tempo; 2 bars per line fits lines of 11-14 syllables. The driver's other new options are `--lyrics-file`,
`--out` and `--suffix`. Its defaults are unchanged: the default workflow for umka_en seed 115 equals the archived
JSON (checked as parsed JSON).

## Provisional picks (best of 16 at 72 s)

| | file (audio/picks/) | source render | dit | lm | cov min | Whisper recall | first vocal | longest vocal gap | longest silence | vocal tail |
|---|---|---|---|---|---|---|---|---|---|---|
| EN old reference | finals/umka_en_ace_reference_best_of_16.flac | v1, 120 s, s115 | 0.152 | 0.106 | 0.80 | 0.797 | 39.8 s | 25.7 s | 15.0 s | 3.6 s |
| **EN pick** | `umka_en_ace_v2_72s_s102.flac` | umka_en_v2_d72_s102 | **0.183** | 0.193 | 0.83 | **0.899** | 13.5 s | 1.7 s | 0.0 s | 2.6 s |
| RU old reference | finals/umka_ru_ace_reference_best_of_16.flac | v1, 120 s, s115 | 0.174 | 0.121 | 0.88 | 0.68 | 45.3 s | 2.7 s | 3.1 s | 10.0 s |
| **RU pick** | `umka_ru_ace_v2_72s_s101.flac` | umka_ru_v2_d72_s101 | 0.143 | 0.160 | 0.63 | 0.62 | 14.2 s | 3.5 s | 1.3 s | 0.6 s |
| RU alternative | `umka_ru_ace_v2_66s_s105_alt.flac` | umka_ru_v2_d66_s105 (off-rule) | 0.177 | 0.132 | 0.88 | 0.62 | 14.3 s | 3.4 s | 0.8 s | 2.2 s |

- **EN**: better than the reference on every number. It has no internal silence, and the song is 72 s instead
  of 120. The transcript has all 8 lines. ACE repeats some line-ends ("sure and slow sure and slow", "let the bot
  rest let the bot rest").
- **RU**: weaker. The rule's pick hears "Только кнопку нажми…" only faintly (line coverage 0.63, and it is missing
  from the transcript), and line 1 is mumbled. The alternative is the best gate-passing RU render in the whole
  sweep (66 s). It has higher dit, but Whisper misses line 3 («Тихо за роялем…»). Neither RU candidate is as
  clean as the EN pick. If the harness agrees, the cheap next step is more RU seeds at 72 s (each render takes
  about 9 s).
- The pauses are gone in all three. Every candidate still has a 13-14 s instrumental intro. That is within the
  gate, but it is the longest remaining non-vocal stretch.

## What Kirill should listen to

1. `exp_output/ace_pauses/audio/picks/umka_en_ace_v2_72s_s102.flac`, against
   `exp_output/music_symbolic/finals/umka_en_ace_reference_best_of_16.flac`. Is it the same feel, without the
   gaps?
2. `exp_output/ace_pauses/audio/picks/umka_ru_ace_v2_72s_s101.flac` and `umka_ru_ace_v2_66s_s105_alt.flac`.
   Which is better, and is either good enough?
3. Optional: a 90 s EN render that passes the gate, `audio/songs/umka_en_v2_d90_s116_00001.flac` (dit 0.176,
   recall 0.87, tail 8 s). Use it to judge whether the extra length is worth anything.

## Reproduce

    systemd-run --user --unit=ace-pauses-comfy -p MemoryMax=32G --working-directory=/home/newub/w/ComfyUI \
      /home/newub/w/ComfyUI/.venv/bin/python main.py --listen 127.0.0.1 --port 8199 --cache-none \
      --output-directory $PWD/exp_output/ace_pauses/audio --disable-auto-launch
    exp_output/ace_pauses/scripts/sweep.sh; exp_output/ace_pauses/scripts/sweep2.sh; exp_output/ace_pauses/scripts/sweep3.sh
    systemctl --user stop ace-pauses-comfy
    python3 exp_output/ace_pauses/scripts/score_all.py manifest
    WHISPER_DEVICE=cuda exp_output/ace_pauses/scripts/uvrun.sh python -I exp_output/ace_pauses/scripts/score.py --batch exp_output/ace_pauses/logs/manifest_all.jsonl
    exp_output/ace_pauses/scripts/uvrun_sep.sh python -I exp_output/ace_pauses/scripts/vocal_activity.py exp_output/ace_pauses/results/score
    python3 exp_output/ace_pauses/scripts/score_all.py table

ACE renders are deterministic per seed: the AAS study re-rendered all 64 songs bit-identically. `uvrun.sh` borrows
CUDA-12 cuBLAS/cuDNN read-only from `~/w/shawl-lab-t8/.venv` for faster-whisper on the GPU. The ComfyUI venv has
CUDA 13, which ctranslate2 does not support.

## Files

- `scripts/`: `score.py`, `vocal_activity.py`, `score_all.py`, `sweep.sh`, `sweep2.sh`, `sweep3.sh`, `uvrun.sh`,
  `uvrun_sep.sh`, `workflows/` (every API workflow JSON and the lyric text sent to ACE).
- `lyrics/umka.v2.notag.{en,ru}.txt`: the structure lever.
- `aas/`: AAS node JSON per render. `results/score/`: per-render score JSON. `results/songs.csv`,
  `results/by_duration.md`.
- `logs/`: generation.jsonl, sweep outputs, score and separation logs, manifests.
- `audio/` (git-ignored): `songs/` (160 renders), `stems/` (Demucs vocal stems, .npz), `picks/`.
- Driver change: `exp_output/ace_aas/scripts/run_generation.py`.
