# ace_en_cover: the noised-start cover fix on the English Umka songs

Spike, 2026-12-21. The RU spike (`exp_output/ace_ru_cover/report.md`) found that starting ACE's sampler from the
noised guide latent at step 2 of 8 (`run_cover.py --noise-start 2`) makes covers keep our melody. This spike runs the
same fix on both English songs: main "Umka keeps the light for you" (`umka.v3.en.txt`) and alt "Umka, I'm here"
(`umka.v3b.en.txt`). Full songs only. Plain lyrics, caption capA_dry, cover strength 1.0. Harness:
`scripts/music_eval` v1.4, unchanged. Kappa is scored against the breath-free score MIDI. The log is `progress.md`.
All audio is git-ignored. Per-take settings and the full ComfyUI workflow are in `takes/<tag>.json`.

## Outcome in short

- **K=2 fixes the EN melody on both songs.** Medians of 8 seeds:
  - main song, E4 guide: kappa 0.46 -> **0.82** (steady accompaniment) and **0.86** (piano), recall 0.91 -> 0.95,
    no skipped line in any of the 16 takes;
  - alt song, E4 guide: kappa 0.60 -> **0.85** (both guides), recall 0.80 -> 0.95 (steady guide).
  - Every score note is now sung at pitch: low notes A3-D4 are hit 0.81-0.98 of the time, against 0.15-0.50
    before.
- **On the E4 guide, the main song still rings.** Ringing is 13.6 dB (steady) and 14.0 dB (piano), over the 12 dB
  gate in all 16 takes. K=1 and K=3 do not bring it under 12 dB (cell medians 12.6-15.2 dB; 1 of 16 takes is under). The voice now sings at E4 (f0
  63.9), and at E4 this voice rings.
- **For the main song, the G4 guide with K=2 solves both.** (This cell was an extra, outside the brief's list.)
  - kappa 0.83, recall 0.93, ringing 9.8 dB, f0 66.9;
  - no validated gate fails in any of the 8 takes, and 7 of 8 skip no line.
  - The G4 guide alone (final_v3) lost the opening lines (first vocal 12.3 s, gap 9.4 s). With K=2 the first vocal
    is at 7.5 s and the longest gap is 0.5 s.
  - It still fails the provisional start level (-5.3 dB) and, in 7 of 8, the provisional buzz gate.
- **For the alt song, the E4 steady guide with K=2 is best.**
  - kappa 0.85, recall 0.95, ringing 12.2 dB median: 3 of 8 takes are under 12 dB.
  - Seed 3 fails only buzz (provisional).
  - The alt song on the G4 guide is worse (ringing 15.6 dB, lines skipped in 7 of 8), as in final_v3.
- **Copy check:** K=2 makes a take a little more similar to its guide (mix 0.80 -> 0.83-0.85). The vocal timbre does
  not move toward the Awata guide voice, with one exception: the alt piano guide (MFCC distance 31.4, against 37.5
  for the baseline). Listening has to confirm this.
- **One setting for both languages?** Mostly. The sampler setting is shared: K=2, cs 1.0, capA_dry, 8 seeds, ranked
  with picks.py. What differs is the guide height for the main song: RU uses E4, EN uses G4. Only ringing forces
  this. If the ringing gate is relaxed, the E4 guide with K=2 serves both languages. See *Recommended production
  settings*.

## Cells

Source: `results/cells_en.md`, written by `scripts/cells_en.py`. Medians per cell.
- "skipped" lists the lines Whisper (the EN primary ASR) skipped, per take.
- "start dB" is the start level (`start_mix_rel_db_40`). Its gate is -4 dB and provisional.
- The failed-gates column counts takes. Validated gates are intelligibility, melody_shape, gap, dead air, first
  vocal, reverb and ringing. Provisional gates are start level, buzz, clicks and trailing silence. `no_skipped_line`
  and `no_repeated_line` are content checks.
- Baseline rows (`f3base_`) are the final_v3 takes with the same settings (E4 guide, K=0, capA_dry, plain, cs 1.0),
  re-scored here against the breath-free MIDI. No new baseline takes were made.

**Main song**

| cell | n | kappa (min-max) | recall | skipped per take | ring dB | first s | gap s | start dB | f0 | SongEval | PQ | failed gates (takes) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline K=0, E4 (final_v3) | 4 | 0.464 (0.36-0.57) | 0.905 | 0,0,0,0 | 14.1 | 7.5 | 2.8 | -3.9 | 66.0 | 4.15 | 8.18 | ringing 4, start 2, clicks 2, melody 2 |
| E4 steady, K=1 | 4 | 0.752 (0.73-0.77) | 0.924 | 0,0,0,0 | 13.4 | 7.5 | 1.3 | -4.1 | 64.0 | 4.16 | 8.10 | ringing 4, start 2 |
| **E4 steady, K=2** | 8 | **0.818** (0.77-0.85) | 0.946 | 0 x 8 | 13.6 | 7.5 | 0.7 | -4.2 | 63.9 | 4.19 | 8.08 | ringing 8, start 6, buzz 6 |
| E4 steady, K=3 | 4 | 0.843 (0.83-0.87) | 0.952 | 0,0,0,0 | 12.6 | 7.5 | 0.2 | -4.0 | 63.8 | 4.21 | 8.11 | ringing 4, buzz 4, start 2 |
| E4 piano, K=1 | 4 | 0.885 (0.83-0.90) | 0.933 | 0,0,0,0 | 15.2 | 3.9 | 1.3 | -4.1 | 63.8 | 4.13 | 8.09 | start 4, ringing 4, trailing 1 |
| **E4 piano, K=2** | 8 | **0.860** (0.82-0.89) | 0.952 | 0 x 8 | 14.0 | 3.9 | 0.5 | -4.4 | 63.9 | 4.18 | 8.11 | ringing 8, trailing 6, start 6, buzz 5, clicks 1, reverb decay 1, reverb late 1, dead air 1 |
| E4 piano, K=3 | 4 | 0.871 (0.85-0.88) | 0.940 | 0,0,0,0 | 13.8 | 3.8 | 0.7 | -4.0 | 64.0 | 4.17 | 8.10 | trailing 4, buzz 4, ringing 3, start 2 |
| **G4 steady, K=2** (extra) | 8 | **0.831** (0.78-0.87) | 0.927 | 0,0,0,0,1,0,0,0 | **9.8** | 7.5 | 0.5 | -5.3 | 66.9 | 4.29 | 8.18 | start 8, buzz 7, skipped line 1 |
| for comparison: final_v3 G4, K=0 (its pick cell) | 8 | 0.58 * | 0.75 | - | 9.9 | 12.3 | 9.4 | -7.7 | 67.1 | - | - | - |

\* final_v3 number, scored against the score MIDI with breath notes; not re-scored here.

**Alt song**

| cell | n | kappa (min-max) | recall | skipped per take | ring dB | first s | gap s | start dB | f0 | SongEval | PQ | failed gates (takes) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline K=0, E4 (final_v3) | 4 | 0.597 (0.52-0.67) | 0.801 | 4,0,0,4 | 13.8 | 5.1 | 3.0 | -3.6 | 64.1 | 4.27 | 8.19 | ringing 3, skipped 2, clicks 2, gap 1, buzz 1, start 1 |
| **E4 steady, K=2** | 8 | **0.847** (0.82-0.86) | **0.946** | 3,0,0,0,1,0,0,1 | 12.2 | 4.1 | 0.5 | -3.7 | 63.9 | 4.28 | 8.14 | buzz 8, ringing 5, skipped 3, start 2, clicks 1 |
| E4 piano, K=2 | 8 | 0.855 (0.84-0.91) | 0.838 | 7,4,0,0,8,0,4,6 | 10.8 | 4.1 | 1.3 | -4.2 | 63.9 | 4.27 | 8.14 | trailing 8, buzz 8, skipped 5, start 5, repeated 1, ringing 1 |
| G4 steady, K=2 (extra) | 8 | 0.784 (0.75-0.89) | 0.915 | 2,3,3,1,0,5,2,6 | 15.6 | 4.1 | 0.2 | -4.0 | 66.8 | 4.29 | 8.14 | ringing 8, buzz 8, skipped 7, reverb late 4, start 4, reverb decay 3 |

**Reading:**
- K=2 removes the EN melody problem the same way it did for RU. Kappa rises by 0.25-0.35, and recall rises too.
- K=1 to K=3 change kappa a little (0.75-0.89). None of them changes ringing on the E4 guide enough.
- The piano guide gives the main song a 1-bar intro (first vocal 3.9 s, against 7.5 s) and the highest kappa. But
  it rings more on the main song and skips more lines on the alt song.
- SongEval (4.13-4.29) and PQ (8.08-8.19) are flat across all cells.

## Why the main song rings on E4 and not on G4

- With K=2, ACE sings the main song where the guide is: f0 63.9 on the E4 guide, 66.9 on the G4 guide.
- Ringing follows that height. Per take, it is 11.8-16.3 dB at E4 (31 of 32 takes over 12) and 9.0-11.8 dB at
  G4, over all seeds and K.
- final_v3 saw the same thing without the noised start: E4 guides 14 dB, G4 guides about 10 dB.
- The alt song is the opposite case. On E4 it rings near the gate (12.2), and on G4 it rings much more (15.6). Its
  G4 guide also reaches higher (up to 72, C5).
- So ringing is a property of this voice at certain heights and lines, not of the cover method. K=2 neither causes
  it nor cures it: the main-song baseline rang 14.1 dB at K=0.

## Register probe

Method: `probes/note_register.py` (copied unchanged except the import path). Input `probes/register_rows.csv`,
output `results/note_register.json`. For each score note it takes the share of the note's frames sung within 50
cents, after the harness's global offset, pooled by score pitch. Note counts are in brackets.

| group | 55 G3 | 57 A3 | 58 Bb3 | 59 B3 | 60 C4 | 62 D4 | 64 E4 | 65 F4 | 66 F#4 | 67 G4 | 69 A4 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| main baseline E4 (K=0) | - | 0.49 (40) | 0.38 (56) | - | 0.50 (104) | 0.15 (136) | 0.39 (112) | 0.74 (80) | - | 0.87 (128) | 0.69 (80) |
| main K=2, E4 steady | - | 0.92 | 0.85 | - | 0.81 | 0.90 | 0.85 | 0.90 | - | 0.80 | 0.68 |
| main K=2, E4 piano | - | 0.98 | 0.91 | - | 0.83 | 0.90 | 0.85 | 0.92 | - | 0.86 | 0.77 |
| alt baseline E4 (K=0) | 0.44 (44) | 0.76 (32) | - | 0.61 (120) | 0.10 (52) | 0.64 (80) | 0.67 (144) | - | 0.88 (68) | 0.90 (136) | 0.33 (4) |
| alt K=2, E4 steady | 0.78 | 0.96 | - | 0.82 | 0.88 | 0.93 | 0.88 | - | 0.88 | 0.90 | 0.34 |
| alt K=2, E4 piano | 0.76 | 0.95 | - | 0.79 | 0.82 | 0.93 | 0.86 | - | 0.91 | 0.93 | 0.43 |

On the G4 guides (the score is 3 semitones higher), from 60 to 72:
- main K=0 (final_v3): 0.52-0.86;
- main K=2: 0.76-0.97;
- alt K=2: 0.59-0.95.

The same pattern as RU: the noised start makes ACE sing the guide's notes, including the low ones it used to move
(main D4: 0.15 -> 0.90; alt C4: 0.10 -> 0.88).

## Per-line melody, and the alt song's skipped lines

Method: `probes/line_melody.py` on all 48 K=2 takes. Input `probes/k2_rows.csv`; PNGs and
`plots/k2/line_melody.json` in `plots/k2/`. The summary is `results/line_summary.md`, written by
`scripts/line_summary.py`.

| cell | whole kappa | onset F1 | share of lines >= 0.5 | hook lines: kappa / voiced | bridge lines: kappa / voiced |
|---|---|---|---|---|---|
| main E4 steady | 0.819 | 0.743 | 0.85 | - | - |
| main E4 piano | 0.861 | 0.756 | 0.94 | - | - |
| main G4 steady | 0.831 | 0.748 | 0.85 | - | - |
| alt E4 steady | 0.849 | 0.798 | 0.88 | 0.81 / 1.00 | 0.65 / 0.94 |
| alt E4 piano | 0.856 | 0.839 | 0.85 | 0.82 / 1.00 | 0.60 / 0.87 |
| alt G4 steady | 0.786 | 0.780 | 0.79 | 0.56 / 1.00 | 0.85 / 0.97 |

- **Alt E4 steady:** every skipped line is the 1-bar hook "Umka, I'm here" (seed 1: lines 5, 7, 21; seed 5: line 5;
  seed 8: line 23).
  - Each of these lines is fully voiced, and most are on our tune.
  - So they are probably Whisper misses on a 3-word line, or the hook sung with blurred words.
  - EN has no second ASR in the harness, so this is not confirmed. Listen.
- **Alt E4 piano:** seeds 1, 2, 5 and 7 also skip bridge lines 17-21. These are voiced, and in seed 1 they are on our
  tune (kappa 0.88-0.93): the RU pattern again, the bridge tune without recognisable words. In seeds 5 and 7 they are
  partly unvoiced (0.47-0.79).
- **Main G4 seed 5:** misses chorus line 8 ("Umka keeps the light for you"); voiced 0.90, kappa 0.69.

## Copy check

Method: `probes/guide_leak.py` (unchanged). Input `probes/leak_rows.csv`, output `results/guide_leak.json`, table
`results/leak_table.md` (written by `scripts/leak_summary.py`). Medians. Each take is compared with its own guide.

| row | n | mix sim | accompaniment sim | vocal sim | vocal MFCC distance to Awata |
|---|---|---|---|---|---|
| guide itself (all six guides) | 1 each | 0.992-0.998 | 0.992-0.998 | 1.0 | 0 |
| main: plain EN final pick (ACE's own tune) | 1 | 0.661 | 0.771 | 0.515 | 39.6 |
| main: final_v3 EN cover pick (G4 guide, K=0) | 1 | 0.790 | 0.802 | 0.734 | 52.1 |
| main baseline E4, K=0 | 4 | 0.802 | 0.807 | 0.724 | 34.2 |
| main E4 steady, K=2 | 8 | 0.847 | 0.849 | 0.800 | 45.5 |
| main E4 piano, K=2 | 8 | 0.841 | 0.809 | 0.800 | 41.8 |
| main G4 steady, K=2 | 8 | 0.831 | 0.847 | 0.776 | 50.8 |
| alt: plain EN final pick | 1 | 0.695 | 0.815 | 0.559 | 34.4 |
| alt: final_v3 EN cover pick (E4, K=0) | 1 | 0.802 | 0.798 | 0.777 | 39.5 |
| alt baseline E4, K=0 | 4 | 0.804 | 0.805 | 0.775 | 37.5 |
| alt E4 steady, K=2 | 8 | 0.848 | 0.849 | 0.818 | 40.7 |
| alt E4 piano, K=2 | 8 | 0.837 | 0.829 | 0.823 | 31.4 |
| alt G4 steady, K=2 | 8 | 0.843 | 0.852 | 0.790 | 44.4 |

**Reading:**
- K=2 raises similarity by about 0.03-0.05 over K=0. That is the same size as in RU (0.78 -> 0.85), and far from a
  copy (about 1.0).
- The vocal timbre distance to the Awata guide grows or stays put in five of six K=2 cells. The exception is the alt
  piano cell (31.4 against 37.5): the most Awata-like voice in this set. Listen to `umka_v3b_en_cover_fix_3` for it.
- The accompaniment similarity on the steady guides (0.85) is higher than on the piano guides (0.81-0.83). The
  synthetic arpeggio may leak into the piano, as RU suspected. Listen.

## Picks

Ranked with `scripts/picks.py` (the RU rule: no skipped line, then fewest failed validated gates, then kappa >= 0.5,
then fewest failed provisional gates, then kappa, then recall). Output `results/picks.json`. The MP3s (320 kbps,
metadata stripped) are in `exp_output/music_symbolic/finals/mp3_en_fix/`. The FLACs are at
`exp_output/ace_en_cover/audio/cover/<tag>_00001.flac`.

| MP3 | take | kappa | recall | skipped | ring dB | first s | gap s | start dB | f0 | SongEval / PQ | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `umka_v3_en_cover_fix_1_g4_k2_s8.mp3` | v3_en_c1f_t67_full_en_plain_capA_dry_cs1.00_ns2_s8 | 0.835 | 0.880 | 0 | 9.6 | 7.5 | 0.4 | -5.2 | 67.0 | 4.36 / 8.15 | start_level |
| `umka_v3_en_cover_fix_2_g4_k2_s2.mp3` | v3_en_c1f_t67_full_en_plain_capA_dry_cs1.00_ns2_s2 | 0.869 | 0.943 | 0 | 10.1 | 7.5 | 0.5 | -4.9 | 67.0 | 4.27 / 8.20 | start_level, buzz |
| `umka_v3_en_cover_fix_3_g4_k2_s7.mp3` | v3_en_c1f_t67_full_en_plain_capA_dry_cs1.00_ns2_s7 | 0.843 | 0.949 | 0 | 9.9 | 7.7 | 0.4 | -6.0 | 67.0 | 4.29 / 8.17 | start_level, buzz |
| `umka_v3b_en_cover_fix_1_e4_k2_s3.mp3` | v3b_en_r1f_full_en_plain_capA_dry_cs1.00_ns2_s3 | 0.841 | 0.973 | 0 | 11.4 | 4.1 | 0.6 | -4.0 | 63.7 | 4.25 / 8.13 | buzz |
| `umka_v3b_en_cover_fix_2_e4_k2_s7.mp3` | v3b_en_r1f_full_en_plain_capA_dry_cs1.00_ns2_s7 | 0.828 | 0.959 | 0 | 11.5 | 4.1 | 0.5 | -4.6 | 62.2 | 4.27 / 8.15 | start_level, buzz |
| `umka_v3b_en_cover_fix_3_e4piano_k2_s3.mp3` | v3b_en_r1f_acc-build_en_plain_capA_dry_cs1.00_ns2_s3 | 0.889 | 0.939 | 0 | 9.9 | 4.1 | 1.2 | -4.1 | 63.9 | 4.27 / 8.11 | trailing_silence, start_level, buzz |

None of the six fails a validated gate.

Compare with the current finals in `exp_output/music_symbolic/finals/`:
- `umka_v3_en_cover.flac`: G4, K=0. Kappa 0.76 breath-free, recall 0.86, ringing 9.5, start -6.0.
- `umka_v3b_en_cover.flac`: E4, K=0. Kappa 0.69 breath-free, recall 0.91, ringing 14.4, which fails the gate.

Listen for:
- ringing on the main picks, compared with the alt picks;
- the alt hook "Umka, I'm here" (are the words there?);
- an Awata-like voice or the synthetic arpeggio, above all in `umka_v3b_en_cover_fix_3`;
- the quiet opening of the main picks (start -5 to -6 dB, as in final_v3).

## Recommended production settings

- **Command:**

  ```
  run_cover.py --noise-start 2 --strength 1.0 --caption capA_dry --lyric-mode plain --lang en --seeds 1-8
  ```

  Then score with `score.py` and rank with `picks.py`.
- **Main EN song:** use the G4 guide, `v3_en_c1f_t67` (in this archive: `guides/v3_en_c1f_t67_full.json`).
  - Expect about 7 of 8 takes with no validated gate failed and no skipped line.
  - The E4 guide gives the same melody (0.82-0.86) but rings 13.6-14.0 dB.
  - The start level stays a provisional failure; the captions cannot fix it.
- **Alt EN song:** use the E4 steady guide, `v3b_en_r1f` (`guides/v3b_en_r1f_full.json`).
  - Expect about 3 of 8 takes under the ringing gate, and 5 of 8 with no skipped hook.
  - The piano guide rings less (10.8 dB) but skips more lines, including the bridge in half the seeds.
  - The G4 guide is worse.
- **K:**
  - K=2.
  - K=3 gains about 0.02 kappa and gets closer to the guide.
  - K=1 loses melody on the steady guide (0.75).
- **One setting for both languages:**
  - The sampler and cover settings are the same for EN and RU: K=2, cs 1.0, capA_dry, 8 seeds, picks.py.
  - The lyric mode differs only for continuity (RU acute, EN plain). In RU, plain and acute measured the same.
  - The guide height differs for the main song: RU E4, EN G4. RU K=2 on the G4 guide was not tested. At K=0, the RU
    G4 guides lost lines; K=2 fixed exactly that for EN. So one G4 guide for both languages may work; that needs a
    4-seed RU check.
  - If the ringing gate is relaxed for the main song, the E4 guide with K=2 is a single setting for all four songs.

## Reproduce

Run everything from the repo root.

1. ComfyUI:

   ```
   cd /home/newub/w/ComfyUI && systemd-run --user --scope -p MemoryMax=32G --unit=ace-en-cover-comfy .venv/bin/python main.py --listen 127.0.0.1 --port 8231 --cache-none --output-directory /home/newub/w/vamp-interface/exp_output/ace_en_cover/audio
   ```

2. Guides (`U="bash exp_output/music_symbolic/probes/uvrun.sh python"`, `A=exp_output/ace_en_cover`):

   ```
   $U $A/scripts/make_guides.py exp_output/final_v3/guides/v3_en_c1.json orig $A/guides --name v3_en_c1_full
   $U $A/scripts/make_guides.py exp_output/final_v3/guides/v3b_en_r1f.json orig $A/guides --name v3b_en_r1f_full
   $U $A/scripts/make_guides.py exp_output/final_v3/guides/v3_en_c1f_t67.json orig $A/guides --name v3_en_c1f_t67_full
   $U $A/scripts/make_guides.py exp_output/final_v3/guides/v3b_en_r1f_t67.json orig $A/guides --name v3b_en_r1f_t67_full
   $U exp_output/final_v3/scripts/render_guides.py exp_output/final_v3/builds/v3_en_c1 v3_en_c1 $A/guides --acc build
   $U exp_output/final_v3/scripts/render_guides.py exp_output/final_v3/builds/v3b_en_r1f v3b_en_r1f $A/guides --acc build
   for n in v3_en_c1 v3b_en_r1f; do cp $A/guides/${n}_acc-build_score.mid $A/guides/${n}_acc-build_score_sung.mid; done
   ```

3. Takes:
   - `bash $A/scripts/sweep_en1.sh`: K=2, both songs, both E4 guides, seeds 1-8;
   - `sweep_en2.sh`: K=1 and K=3, main song, both E4 guides, seeds 1-4;
   - `sweep_en3.sh`: K=2, main G4, seeds 1-4;
   - `sweep_en4.sh`: K=2, main G4 seeds 5-8, and alt G4 seeds 1-8.

   One production run:

   ```
   python3 $A/scripts/run_cover.py --guide $A/guides/v3_en_c1f_t67_full.json --lyrics data/song_spec/lyrics/umka.v3.en.txt --lang en --lyric-mode plain --caption capA_dry --strength 1.0 --noise-start 2 --seeds 1-8
   ```

4. Scoring (at most two harness processes at once):
   - `python3 $A/scripts/score.py 'v3_en_c1_*'`, then `'v3b_en_r1f_*'`, `'v3_en_c1_*_ns[13]_*'`,
     `'v3_en_c1f_t67_full_*'` and `'v3b_en_r1f_t67_full_*'`;
   - the baseline re-score:

     ```
     systemd-run --user --scope -p MemoryMax=24G bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate --batch $A/results/batch_f3base.csv --out-dir $A/results/harness
     ```

   - tables and picks:

     ```
     python3 $A/scripts/cells_en.py $A/results/harness 'f3base_*' 'v3_en_c1*' 'v3b_en_r1f*' > $A/results/cells_en.md
     python3 $A/scripts/picks.py
     ```

5. Probes (`P="bash scripts/music_eval/uvrun.sh --with matplotlib python"`):

   ```
   $P $A/probes/line_melody.py $A/probes/k2_rows.csv $A/plots/k2
   $P $A/probes/note_register.py $A/probes/register_rows.csv $A/results/note_register.json
   $P $A/probes/guide_leak.py $A/probes/leak_rows.csv $A/results/guide_leak.json
   python3 $A/scripts/line_summary.py $A/plots/k2/line_melody.json $A/results/harness > $A/results/line_summary.md
   python3 $A/scripts/leak_summary.py $A/results/guide_leak.json > $A/results/leak_table.md
   ```

6. MP3s:

   ```
   ffmpeg -nostdin -i $A/audio/cover/<tag>_00001.flac -map_metadata -1 -codec:a libmp3lame -b:a 320k exp_output/music_symbolic/finals/mp3_en_fix/<name>.mp3
   ```

   The tag-to-name map is in *Picks*.

## Files

Scripts (`scripts/`):
- `run_cover.py`: the RU spike's ACE cover driver. Copied; only the port (8231) and the ComfyUI input subfolder
  (`ace_en_cover`) were changed.
- `score.py`, `cells.py`, `make_guides.py`: copied unchanged. They run the harness batch on a glob, build the cell
  medians table, and make guide variants (here: full-length copies with the breath-free MIDI).
- `picks.py`: the RU ranking. Copied; the song patterns were changed to EN (`v3_en_c1*`, `v3b_en_r1f_*`).
- `cells_en.py` (new): cells.py plus start level, longest gap and failed gates by name.
- `line_summary.py` (new): per-cell line-melody summary, the alt hook and bridge lines, and the per-line numbers of
  each Whisper-skipped line.
- `leak_summary.py` (new): groups the guide_leak rows into the table above.
- `sweep_en1.sh` to `sweep_en4.sh`: the four rounds.

Probes (`probes/`, copied; only the import path was changed):
- `line_melody.py`: whole-song and per-line melody, plus f0-vs-score PNGs;
- `note_register.py`: hit rate by score pitch;
- `guide_leak.py`: take-vs-guide similarity and vocal timbre distance;
- `endings.py`: copied, but not run. It checks the line-final «т» in Russian and its normaliser is RU-only. No EN
  listener report of lost endings exists.
- Inputs: `k2_rows.csv`, `register_rows.csv`, `leak_rows.csv`.

Results:
- `results/harness/`: 72 harness JSONs: 64 new takes and 8 `f3base_` re-scores;
- `results/batch_*.csv`;
- `results/cells_en.md`, `results/picks.json`, `results/note_register.json`, `results/guide_leak.json`,
  `results/leak_table.md`, `results/line_summary.md`.

Other folders:
- `plots/k2/`: 48 PNGs and `line_melody.json`;
- `logs/`: sweeps, harness, probes, ComfyUI, `runs.jsonl`;
- `guides/`: the six guides (git-ignored audio);
- `takes/`: 64 take JSONs;
- `sources/`: empty; nothing was read from the web.

## What failed and why

- **E4 guide on the main song:** the melody is fixed, but the ringing gate fails in all 16 K=2 takes and in 15 of
  16 K=1/K=3 takes; only piano K=3 seed 1 is under the gate, at 11.8 dB. The voice rings at E4 on this song whatever
  K is.
- **Piano guide on the alt song:** lines are skipped in 5 of 8 takes, the bridge among them, and trailing silence
  fails in all 8.
- **G4 guide on the alt song:** ringing 15.6 dB in all 8 takes and skipped hooks in 7.

## Open points

- **Listen** to the six MP3s for ringing, the alt hook words, guide leakage (voice, synthetic arpeggio) and the quiet
  main-song opening. The harness and the copy check are only proxies.
- **RU main song on the G4 guide with K=2** is untested (4 seeds would settle it). If it works, one guide height
  serves both languages.
- **The alt hook "Umka, I'm here"** is flagged as skipped by Whisper in 3 of 8 steady takes while being sung. EN has
  no second ASR in the harness; a GigaAM-style second opinion does not exist for EN here.
- **Start level of the main song** (-5 to -6 dB on G4) is still the main provisional failure. A guide with a 1-bar
  intro at G4 (render_guides with the G4 build) was not tried. On E4 the piano guide's 1-bar intro moved the first
  vocal to 3.9 s, but the start level stayed at -4.4 dB.
- **Buzz** (provisional) fails in most K=2 takes on both songs. It was not investigated.
