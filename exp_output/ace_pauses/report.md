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

## Follow-up 2026-12-21: slow start and late reverb

Kirill's verdicts:

- On the EN 72 s pick: "First 40 seconds of very little is still weak." The coordinator measured it: 0-10 s is
  piano only, 10-40 s is a quiet verse, and the chorus at 40-65 s is about 10 dB louder.
- On the RU 66 s alternative `umka_ru_v2_d66_s105`: "a bit much on reverb closer to the end but all in all good."
  That render is the current RU favourite.

**RU duration.** Kirill preferred the 66 s RU render, so the rule's 72 s may be slightly long for RU. The RU
cells below run at 66 and 72 s.

All picks are still provisional. Nothing was copied to `finals/`. ComfyUI ran as `ace-pauses-comfy2` on port 8199
and is stopped.

### What was added

- **Driver**: `run_generation.py` gained `--style` (the caption) and `--rule-intro` (the intro seconds used by
  `--seconds auto`). With neither option set it still reproduces the archived workflows of both earlier runs
  (checked).
- **Slow-start metric** (`scripts/slow_start.py`, output `results/slow_start.md`):
  - time to the first vocal;
  - power of the mix over 0-30 s and 0-40 s, in dB relative to the song's 75th-percentile 1 s level;
  - the same for the Demucs vocal stem, relative to the stem's own 75th percentile;
  - onset density in 0-30 s divided by onset density in the rest of the song.
- **Reverb over time**, two measures:
  - `scripts/reverb_time.py` (output `results/reverb_time.md`) works on the Demucs stem: offset decay, level
    modulation within singing and the noise floor, per 10 s window. **It does not separate the cells**: the cell
    medians differ by about 1 dB, the windows are noisy, and on s105 it barely moved after de-reverb. It is kept
    as a negative result.
  - `scripts/reverb_share.py` (output `results/reverb_share.md`) uses the de-reverb model as the estimator. Per
    10 s window it computes the energy of (wet vocal − noreverb vocal) over the wet vocal's energy. **This one
    shows Kirill's complaint**: on s105 the share is −16.6 to −22 dB through the song and rises to −12.8 dB in
    the last window (60-66 s). Each render costs about 40 s of GPU, so I measured it on the 14 renders listed in
    the table below, not on whole cells.
- **Controls**:
  - (d) `scripts/level.py`: gentle upward levelling (half of the shortfall below the 75th percentile is added
    back, capped at +6 dB), applied to all 32 renders of the 72 s cell (`_v2_d72lev`).
  - (f) `scripts/dereverb_remix.py`: the local Kim MelBand vocals model separates the vocal, the anvuew MelBand
    de-reverb (less aggressive, downloaded to `models/`) removes the reverb, and the result is remixed with the
    render's own accompaniment at the same p90 vocal level. Two versions are written: fully dry and half wet.
    Same chain as `scripts/music_pipeline_shard/clean_vocals.py`.

### Cells (v2 lyrics, seeds 101-108; levelling and de-reverb are applied to existing renders)

Captions, verbatim (also in `scripts/sweep4.sh`, `scripts/sweep5.sh` and `logs/generation.jsonl`):

- base: the shard STYLE, `romantic era art song, Chopin nocturne style, solo grand piano, expressive rubato, flowing arpeggiated left hand, ornamented melody, intimate warm female vocal, gentle, wintry, New Year, 66 bpm`
- capA: `romantic era art song, Chopin nocturne style, solo grand piano, full rich piano texture from the first bar, strong confident vocal entry right at the start, no long intro, flowing arpeggiated left hand, ornamented melody, warm female vocal, bright, wintry, New Year, 66 bpm`
- capB: `romantic art song, Chopin-inspired, grand piano with steady drums and bass throughout, full arrangement from the first bar, strong vocal entry right at the start, no long intro, flowing arpeggiated piano, warm female vocal, wintry, New Year, 66 bpm`
- the `dry` versions replace the vocal phrase with `dry close-mic female vocal, minimal reverb, intimate`. In
  base+dry, that phrase replaces `intimate warm female vocal`.

Column notes:

- **usable**: passes the gap gate and has no line under 0.5 AAS coverage.
- **dB columns**: the level over 0-30 s relative to the song's 75th percentile. Closer to 0 is a stronger start.

| lang | cell | n | usable | med dit | med recall | med cov min | 1st vocal s | mix 0-30 dB | vocal 0-30 dB | onset ratio 0-30/rest |
|---|---|---|---|---|---|---|---|---|---|---|
| en | base 72 | 16 | 4 | 0.13 | 0.68 | 0.51 | 13.6 | -5.7 | -5.0 | 1.09 |
| en | (a) intro 3 s, 67 s | 8 | 2 | 0.09 | 0.59 | 0.23 | 12.5 | -3.2 | -3.8 | 1.26 |
| en | (b) capA 72 | 8 | 3 | 0.09 | 0.76 | 0.56 | 5.8 | -3.4 | -2.5 | 1.34 |
| en | (b) capB (drums) 72 | 8 | 3 | 0.12 | 0.68 | 0.65 | 11.7 | -5.7 | -5.6 | 1.28 |
| en | (c) chorus first 72 | 8 | 0 | 0.08 | 0.52 | 0.13 | 16.7 | -7.8 | -11.3 | 0.83 |
| en | (c) [Intro - short] 72 | 8 | 0 | 0.11 | 0.57 | 0.37 | 17.5 | -5.8 | -4.8 | 0.90 |
| en | (d) base 72 levelled | 16 | 5 | 0.13 | 0.69 | 0.51 | 13.6 | -4.2 | -4.1 | 1.16 |
| en | (e) base+dry 72 | 8 | 3 | 0.10 | 0.70 | 0.50 | 8.0 | -3.6 | -3.6 | 1.19 |
| en | (e) capA+dry 72 | 8 | 2 | 0.15 | 0.81 | 0.85 | 11.2 | -5.7 | -5.7 | 1.13 |
| en | (e) capB+dry 72 | 8 | 4 | 0.13 | 0.70 | 0.82 | 8.0 | -5.7 | -4.0 | 1.31 |
| ru | base 66 | 8 | 2 | 0.06 | 0.32 | 0.28 | 15.8 | -5.9 | -6.8 | 1.00 |
| ru | base 72 | 16 | 3 | 0.11 | 0.43 | 0.34 | 15.7 | -4.8 | -5.6 | 1.17 |
| ru | (a) intro 3 s, 67 s | 8 | 0 | 0.11 | 0.51 | 0.28 | 18.2 | -4.9 | -5.7 | 1.24 |
| ru | (b) capA 72 | 8 | 2 | 0.12 | 0.49 | 0.21 | 18.4 | -6.6 | -7.1 | 0.94 |
| ru | (b) capB (drums) 72 | 8 | 2 | 0.14 | 0.71 | 0.85 | 16.6 | -7.2 | -7.4 | 0.98 |
| ru | (b) capB (drums) 66 | 8 | 3 | 0.14 | 0.55 | 0.83 | 15.9 | -5.8 | -4.9 | 0.97 |
| ru | (c) chorus first 72 | 8 | 0 | 0.06 | 0.40 | 0.12 | 12.9 | -5.5 | -7.1 | 0.81 |
| ru | (c) [Intro - short] 72 | 8 | 2 | 0.13 | 0.46 | 0.43 | 19.7 | -5.4 | -5.9 | 1.01 |
| ru | (d) base 72 levelled | 16 | 3 | 0.11 | 0.44 | 0.34 | 15.6 | -3.8 | -5.4 | 1.19 |
| ru | (e) base+dry 66 | 8 | 1 | 0.08 | 0.41 | 0.17 | 15.7 | -4.8 | -5.5 | 0.86 |
| ru | (e) capA+dry 66 | 8 | 2 | 0.13 | 0.50 | 0.42 | 16.0 | -5.7 | -5.7 | 0.91 |
| ru | (e) capB+dry 66 | 8 | 2 | 0.11 | 0.60 | 0.44 | 9.1 | -5.9 | -4.7 | 1.12 |
| ru | (e) capB+dry 72 | 8 | 5 | 0.14 | 0.64 | 0.79 | 12.8 | -5.8 | -4.7 | 1.16 |

For reference, the old 120 s EN reference has its first vocal at 39.8 s, the mix over 0-30 s at -15 dB and the
vocal at -36.5 dB.

Reading:

- **Structure (c) hurts in both languages and is rejected.** Chorus-first loses lines (EN median minimum coverage
  0.13), and the intro tag delays the vocal.
- **The intro lever (a) moves the voice earlier in EN only** (a few renders sing from about 3 s), and it costs
  coverage.
- **capA (b) gives EN the strongest start of any cell** (vocal at a median 5.8 s, 0-30 s only -2.5 dB below the
  75th percentile) but lowers dit. In RU it does nothing.
- **capB, with drums (b), gives RU the most reliable lyrics of any cell** (minimum coverage 0.85, recall 0.71) but
  changes the style Kirill liked.
- **Adding the dry-vocal phrase (e) raises coverage in EN** (capA+dry minimum coverage 0.85, recall 0.81) and
  produced the driest RU render measured. It does not by itself fix the slow start.
- **Levelling (d)** lifts the first 30 s by 1-1.5 dB and changes nothing else. It does not make a sparse verse
  fuller.
- **De-reverb (f)** on s105 removes little: the model treats the vocal as mostly dry (reverb share about -17 dB
  overall). The remix moves the measures by about 1 dB, so it is a control rather than a fix. The file is in
  picks/.

Reverb share by 10 s window (`results/reverb_share.md`; dB, higher means more reverb, "-" means no vocal):

| render | whole | windows |
|---|---|---|
| ru base 66 s105 (Kirill's favourite) | -16.7 | -16.6 · -22.1 · -18.8 · -17.0 · -18.1 · **-12.8** |
| ru capA+dry 66 s106 | **-20.3** | -23.7 · -24.7 · -28.5 · -19.0 · -16.0 |
| ru capB+dry 66 s105 | -17.1 | -16.9 · -16.0 · -17.1 · -17.1 · -19.3 · -16.9 (flat) |
| ru capB 66 s102 | -15.5 | -21.2 · -18.2 · -16.9 · **-11.3** · -16.0 · -15.8 |
| ru capB+dry 72 s106 | -17.4 | -17.0 · -21.2 · -17.4 · -17.4 · -20.0 · -14.6 |
| en base 72 s102 | -16.5 | -19.2 · -20.5 · -17.7 · -13.5 · -15.6 · -16.0 |
| en base+dry 72 s101 | -17.8 | -17.9 · -19.8 · -20.3 · -16.9 · -19.8 · -14.9 |
| en capA 72 s106 | -13.9 | -20.2 · -19.2 · -21.1 · -15.2 · -15.7 · **-10.2 · -9.9** (a long held note at the end) |
| en intro 3 s 67 s104 | -16.7 | flat -15.3 to -17.8 |

### Follow-up picks (provisional, in `audio/picks/`)

| file | from render | dit | cov min | recall | 1st vocal | mix 0-30 | vocal 0-30 | reverb share | notes |
|---|---|---|---|---|---|---|---|---|---|
| RU `umka_ru_ace_v2r2_66s_capAdry_s106.flac` | ru capA+dry 66 s106 | 0.162 | 0.83 | 0.68 | 14.0 s | -4.1 | -4.0 | -20.3, no late build-up | Solo piano style kept, driest RU render; louder start than s105 (-6.9/-6.9). Whisper hears line 3 «Тихо за роялем…» only partly, as with s105. |
| RU `umka_ru_ace_v2r2_66s_capBdry_drums_s105.flac` | ru capB+dry 66 s105 | 0.146 | 0.88 | 0.70 | 11.1 s | -5.3 | -4.5 | -17.1, flat | All 8 lines audible, including «Тихо за роялем…». Has drums and bass, a style change. |
| EN `umka_en_ace_v2r2_72s_dry_s101.flac` | en base+dry 72 s101 | 0.183 | 0.71 | 0.84 | 14.1 s | -3.8 | -3.8 | -17.8 | Same dit as the first EN pick s102, with a fuller start (s102: -5.9/-5.4) and a drier vocal. The first vocal is still at 14 s. |
| EN `umka_en_ace_v2r2_67s_intro3_s104.flac` | en intro 3 s, 67 s, s104 | 0.156 | 0.83 | 0.83 | 3.0 s | -3.2 | -1.8 | -16.7, flat | Sings almost at once; original caption. |
| control `umka_ru_ace_v2_66s_s105_dereverb_control.flac` | s105 + de-reverb remix | - | - | - | - | - | - | - | Is post-process de-reverb audible at all? |

For Kirill, in this order:

1. The two RU picks against s105: capA+dry should keep the sound he liked with less reverb at the end; capB+dry
   tests whether drums are acceptable.
2. EN dry s101 and intro-3 s104 against s102 for the first 40 s.
