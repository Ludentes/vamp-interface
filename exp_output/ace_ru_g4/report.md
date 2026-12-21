# ace_ru_g4: the Russian main Umka song as an ACE cover on the G4 guide

Spike, 2026-12-21. Question: does the Russian main song «Умка светит для тебя» (`umka.v3.ru.txt`) work as an ACE
cover on the G4 guide (`v3_ru_s1_t67`) with the noised-guide start K=2? If yes, one guide height (G4) serves the main
song in both languages, since EN already uses G4 (`exp_output/ace_en_cover/report.md`).

Settings: full song, `run_cover.py --noise-start 2 --strength 1.0 --caption capA_dry --lang ru --lyric-mode acute`,
seeds 1-8. Harness `scripts/music_eval` v1.4, unchanged, with GigaAM as the primary RU ASR. Kappa is scored against
the breath-free score MIDI. The reference is the RU spike's E4 K=2 cell for the same song: its 8 harness JSONs were
copied, not regenerated. The log is `progress.md`. Audio is git-ignored.

## Outcome in short

**Verdict: yes, with a cost. One G4 guide can serve the main song in both languages.** On G4, the RU main song keeps
the melody as well as on E4 or better, and rings less. It gives more takes that pass every validated gate (3 against
2). The cost is the opening: in 3 of 8 seeds GigaAM loses words in lines 1-3, against 0 of 8 on E4. The provisional
buzz gate also fails in 7 of 8 takes, against 0 of 8. Seed ranking with `picks.py` absorbs the opening losses. Buzz
has to be judged by listening (EN on G4 has the same buzz rate).

| | RU main, G4, K=2 (this spike) | RU main, E4, K=2 (RU spike) | RU main, G4, K=0 (final_v3, re-scored) |
|---|---|---|---|
| takes | 8 | 8 | 4 |
| kappa, median (range) | **0.81** (0.74-0.84) | 0.775 (0.74-0.85) | 0.32 (0.29-0.35) |
| word recall (GigaAM) | 0.80 | **0.83** | 0.48 |
| pitch accuracy, 50 cents | 0.865 | 0.836 | - |
| onset F1 | 0.737 | 0.691 | 0.538 |
| share of lines with kappa >= 0.5 | **0.92** | 0.79 | 0.52 |
| takes with a GigaAM-skipped line | 3 of 8 (3, 1, 2 lines) | **1 of 8** (1 line) | 4 of 4 (4-7 lines) |
| ringing, median dB / takes over 12 dB | **10.95** / 3 of 8 | 12.2 / 4 of 8 | 10.3 / 1 of 4 |
| first vocal, median s | 7.45 (one take 12.0) | 7.5 | 12.0 |
| longest gap, median s | 0.73 | 1.12 | 25.3 |
| start level, median dB / takes failing | -4.6 / 7 of 8 | -4.5 / 5 of 8 | -6.8 / 4 of 4 |
| buzz (provisional), takes failing | 7 of 8 | **0 of 8** | 0 of 4 |
| f0 median (MIDI) | 67.0 | 64.0 | 67.5 |
| SongEval / PQ | 4.17 / 8.23 | 4.17 / 8.15 | 4.20 / 8.17 |
| takes that pass every validated gate and skip no line | **3** (s2, s5, s8) | 2 (s1, s2) | 0 |

- **Melody: solved on G4 as well.** K=2 lifts G4 from kappa 0.32 to 0.81. The notes 60-65 (C4-F4), which RU hit only
  0.25-0.36 of the time on G4 at K=0, are now hit 0.78-0.92 of the time (see *Register*).
- **Ringing: G4 is better**, as for EN (EN G4 9.8 dB, RU G4 10.95 dB). Three G4 takes are still at or above 12 dB
  (12.0, 12.3, 12.7).
- **The opening lines are the weak spot on G4.** This is what lost lines at K=0. K=2 fixes it in 5 of 8 seeds:
  - In s1 and s7, lines 1-2 are sung on our tune (per-line kappa 0.74-0.91, voiced 0.93-1.0), but GigaAM finds
    almost no words in them. Whisper agrees for s7.
  - In s6 line 1 is really missing: first vocal 12.0 s, voiced 0.35.
  - E4 has no such loss. Its one skipped line is a chorus line (13) that is sung on tune.
- **Recall is 0.03 lower on G4** (0.80 against 0.83). Inner words are lost more often (median missing 0.21 against
  0.18); line-final words are not.
- **Endings:** no line-final word loses its ending, on either guide (see *Endings*). The main song has no
  alt-song-style «-ит» line ends; its line-final «т» words (свет, идёт, замрёт) are kept.
- **Copy check:** G4 K=2 is as close to its guide as E4 K=2 is to its own (mix 0.83 against 0.84). Its vocal timbre
  is further from the Awata guide voice (MFCC distance 48 against 40).
- **Compared with EN on G4:** kappa is similar (RU 0.81, EN 0.83). RU recall is lower (0.80 against 0.93), as it is
  on every guide. RU has more opening skips (3 of 8 against 1 of 8, a chorus line in EN). Buzz is the same (7 of 8).

## What "one G4 guide for both languages" means in practice

- **Can production switch the RU main song to G4?** Yes, if the listener accepts the buzz. The production command is
  unchanged except for the guide:

  ```
  run_cover.py --guide <v3_ru_s1_t67 full copy> --noise-start 2 --strength 1.0 --caption capA_dry --lang ru --lyric-mode acute --seeds 1-8
  ```

  Then rank with `picks.py`. Expect about 5 of 8 takes with no skipped line, and about 3 of 8 that also pass every
  validated gate. E4 gives about 7 of 8 with no skipped line and 2 of 8 that pass every validated gate.
- **What G4 gives up against E4:** seed yield on the opening, 0.03 recall, and buzz (provisional).
- **What G4 gains:** lower ringing, slightly higher kappa and line-level melody, and one guide height shared with EN.
- **If buzz turns out to be audible on G4,** stay with E4 for RU. Then the main song keeps two guide heights (RU E4,
  EN G4), as the EN spike recommended.

## Cells

Source: `results/cells_g4.md` (written by `scripts/cells_en.py`), `scripts/cells.py` output for pitch accuracy and
onset F1, and the per-take numbers below.
- G4 K=2: `results/harness/v3_ru_s1_t67_full_ru_acute_capA_dry_cs1.00_ns2_s*.json`.
- E4 K=2: `results/ref_e4/` (copied from `exp_output/ace_ru_cover/results/harness/`).
- G4 K=0: `results/harness/f3base_g4k0_s*.json`. These are the final_v3 takes
  `v3_ru_cover_capA_dry_l-acute_g-v3_ru_s1_t67_cs1.00_t-none_s1-4`, re-scored here against the breath-free MIDI
  (`final_v3/guides/v3_ru_s1_t67_score_sung.mid`). This row is an extra, for context; no new K=0 takes were made.

Per take, G4 K=2:

| seed | kappa | recall | GigaAM skipped lines | ring dB | first s | start dB | failed gates |
|---|---|---|---|---|---|---|---|
| 1 | 0.836 | 0.700 | 1, 2, 9 | 12.0 | 7.2 | -5.5 | no_skipped_line, metallic_ringing; start_level, buzz |
| 2 | 0.840 | 0.845 | - | 11.3 | 7.4 | -3.8 | buzz |
| 3 | 0.791 | 0.827 | - | 12.3 | 7.5 | -4.2 | metallic_ringing; start_level, buzz |
| 4 | 0.794 | 0.809 | - | 12.7 | 7.5 | -4.9 | metallic_ringing; start_level, buzz |
| 5 | 0.810 | 0.782 | - | 10.6 | 7.1 | -4.0 | start_level |
| 6 | 0.742 | 0.764 | 3 | 9.8 | 12.0 | -6.1 | no_skipped_line; start_level, buzz |
| 7 | 0.818 | 0.709 | 1, 2 | 10.1 | 7.5 | -6.0 | no_skipped_line; start_level, buzz |
| 8 | 0.810 | 0.809 | - | 10.5 | 7.4 | -4.1 | start_level, buzz |

Per take, E4 K=2 (reference):

| seed | kappa | recall | GigaAM skipped lines | ring dB | first s | start dB | failed gates |
|---|---|---|---|---|---|---|---|
| 1 | 0.825 | 0.891 | - | 11.8 | 7.5 | -4.3 | start_level, clicks |
| 2 | 0.762 | 0.882 | - | 10.3 | 7.9 | -3.5 | clicks |
| 3 | 0.761 | 0.809 | - | 12.7 | 7.9 | -3.8 | metallic_ringing |
| 4 | 0.736 | 0.827 | - | 11.2 | 7.5 | -4.7 | reverb_late; start_level |
| 5 | 0.855 | 0.791 | - | 12.9 | 7.3 | -4.0 | reverb_late, metallic_ringing |
| 6 | 0.788 | 0.891 | - | 12.9 | 7.9 | -5.1 | metallic_ringing; start_level |
| 7 | 0.743 | 0.836 | - | 13.3 | 7.4 | -5.2 | reverb_late, metallic_ringing; start_level |
| 8 | 0.800 | 0.827 | 13 | 8.9 | 7.5 | -5.0 | no_skipped_line; start_level |

Gates before the semicolon are validated (or content) gates; those after it are provisional. Buzz values: G4 7.9-9.3,
E4 6.4-7.5. Line numbers are 1-based. GigaAM and Whisper skipped and garbled lines per take, 0-based, are in
`results/skipped_lines.txt`.

## Register

Method: `probes/note_register.py`. For each score note it takes the share of the note's frames sung within 50 cents,
after the harness's global offset, pooled by score pitch. Input `probes/register_rows.csv`, output
`results/note_register.json`. Note counts are in brackets. The G4 score is the E4 score transposed up 3 semitones, so
each column pair lines up (G4 60 = E4 57, and so on).

| group | lowest (G4 60 / E4 57) | G4 61 / E4 58 | G4 63 / E4 60 | G4 65 / E4 62 | G4 67 / E4 64 | G4 68 / E4 65 | G4 70 / E4 67 | top (G4 72 / E4 69) |
|---|---|---|---|---|---|---|---|---|
| G4, K=2 | **0.92** (80) | **0.87** (112) | **0.84** (208) | **0.78** (272) | 0.85 (224) | 0.90 (160) | 0.82 (256) | 0.55 (160) |
| E4, K=2 | 0.70 (80) | 0.78 (112) | 0.63 (208) | 0.86 (272) | 0.83 (224) | 0.89 (160) | 0.83 (256) | 0.69 (160) |
| G4, K=0 | 0.34 (40) | 0.25 (56) | 0.36 (104) | 0.25 (136) | 0.75 (112) | 0.88 (80) | 0.77 (128) | 0.37 (80) |

- **Do notes 60-65 now hit on G4? Yes:** 0.78-0.92, against 0.25-0.36 at K=0. The sung medians sit on the score
  pitch (60.1, 61.0, 63.1, 65.0).
- On G4 the low end is hit more often than on E4 (0.78-0.92 against 0.63-0.86), probably because those notes sit
  higher in the voice.
- The weak spot moves to the top note, C5 (72). It is hit only 0.55 of the time, against 0.69 for its E4 counterpart
  A4. Its sung median is still 72.0, so ACE reaches it but holds it less steadily.
- The E4 row covers all 8 seeds here. The RU spike's `note_register_ns.json` used 4 seeds (A3 0.75, C4 0.63), so the
  numbers differ a little.

## Per-line melody

Method: `probes/line_melody.py` (per-line pitch.melody on each line's window, ±1.5 s, 10 shuffles). Input
`probes/line_rows.csv`. PNGs (take f0 over score bars) and `line_melody.json` are in `plots/lines/`. The summary is
`results/line_summary.md`, written by `scripts/line_summary_ru.py`.

| cell | whole kappa | onset F1 | voicing recall | lines >= 0.5 | per-line kappa median | opening lines 1-3: kappa / voiced |
|---|---|---|---|---|---|---|
| G4, K=2 | 0.811 | 0.737 | 0.933 | 0.92 | 0.72 | 0.855 / 0.936 |
| E4, K=2 | 0.780 | 0.691 | 0.915 | 0.79 | 0.69 | 0.764 / 0.865 |
| G4, K=0 | 0.319 | 0.538 | 0.695 | 0.52 | 0.50 | 0.099 / 0.581 |

The GigaAM-skipped lines, with their per-line melody (line: kappa, voiced):

| take | skipped lines | reading |
|---|---|---|
| G4 s1 | 1: 0.91, 0.98; 2: 0.87, 1.00; 9: 0.60, 0.94 | sung on tune; GigaAM hears «тыходишьта егни» for lines 1-3: the words are blurred |
| G4 s6 | 3: 0.47, 0.65 | line 1 starts late (first vocal 12.0 s, line 1 voiced 0.35); line 3 partly sung |
| G4 s7 | 1: 0.74, 0.93; 2: 0.91, 0.94 | sung on tune; GigaAM's transcript starts at «шаг ни за…» and Whisper skips lines 1-3: no recognisable words |
| E4 s8 | 13: 0.72, 0.95 | a chorus line «Умка светит для тебя», sung on tune |

- So on G4, 2 of the 3 opening losses are the tune without words: the same pattern as the alt song's bridge in the
  RU spike. 1 is a late start.
- At K=0 the G4 losses were different: lines 9-12 (verse 2) were mostly unsung (voiced 0.27-0.46 where measurable;
  lines 10-11 had no voiced frames in 3 of 4 takes), and the opening was not on tune (kappa -0.03 to 0.35).

## Endings

Method: `probes/endings.py text` on the harness JSONs (GigaAM transcript aligned to the lyric). Output
`results/endings_text.txt`.

| cell | line-final words exact, range | line-final ending lost | inner words exact, range | inner ending lost | inner missing, median |
|---|---|---|---|---|---|
| G4, K=2 | 0.875-0.958 | 0 in every take | 0.62-0.81 | 0.01-0.035 | 0.21 |
| E4, K=2 | 0.625-0.958 | 0 in every take | 0.62-0.87 | 0-0.047 | 0.18 |

- **No line-final «т» is lost on either guide.** The line-final «т» words of the main song (свет, идёт, замрёт) are
  heard exactly.
- Inner losses are the familiar ones from the RU spike: связь -> свя, каждый -> кажд, проснётся -> просне,
  невидим -> неви. They are spread over seeds and are slightly more frequent on G4.

## Copy check

Method: `probes/guide_leak.py` (mean frame cosine of log-mel spectra on the guide's time axis; MFCC distance of the
separated vocal to the Awata guide vocal). Each take is compared with its own guide. Input `probes/leak_rows.csv`,
output `results/guide_leak.json`, table `results/leak_table.md`. Medians.

| row | n | mix sim | accompaniment sim | vocal sim | vocal MFCC distance to Awata |
|---|---|---|---|---|---|
| G4 guide itself | 1 | 0.998 | 0.998 | 1.0 | 0 |
| plain RU final pick (ACE's own tune), against the G4 guide | 1 | 0.637 | 0.766 | 0.433 | 40.4 |
| G4, K=0 (final_v3) | 4 | 0.756 | 0.787 | 0.676 | 46.1 |
| **G4, K=2** | 8 | 0.831 | 0.860 | 0.776 | 48.0 |
| E4, K=2 | 8 | 0.841 | 0.859 | 0.797 | 40.0 |

- K=2 on G4 raises the mix similarity over K=0 by about 0.075 (0.756 -> 0.831), a step similar to E4's (0.781 -> 0.845
  in the RU spike). It stays far from a copy.
- The vocal timbre is further from Awata on G4 (48) than on E4 (40). By this proxy the G4 voice is less Awata-like.
- The accompaniment similarity (0.86) is the same as on E4, so the synthetic arpeggio question from the RU spike
  stands unchanged. Listen.

## Picks

Ranked with `scripts/picks.py` (the RU rule: no GigaAM-skipped line, then fewest failed validated gates, then
kappa >= 0.5, then fewest failed provisional gates, then kappa, then recall). Output `results/picks.json` (groups
`g4`, `e4_ref` and `both`) and `results/picks.txt`. The MP3s are 320 kbps, with metadata stripped (`-map_metadata -1`,
bitexact, no tags). They are in `exp_output/music_symbolic/finals/mp3_ru_g4/`.

| MP3 | take | kappa | recall | skipped | ring dB | first s | start dB | SongEval | failed (all provisional) |
|---|---|---|---|---|---|---|---|---|---|
| `umka_v3_ru_cover_g4_1_s2.mp3` | v3_ru_s1_t67_full_ru_acute_capA_dry_cs1.00_ns2_s2 | 0.840 | 0.845 | 0 | 11.3 | 7.4 | -3.8 | 4.16 | buzz |
| `umka_v3_ru_cover_g4_2_s5.mp3` | v3_ru_s1_t67_full_ru_acute_capA_dry_cs1.00_ns2_s5 | 0.810 | 0.782 | 0 | 10.6 | 7.1 | -4.0 | 4.10 | start_level |
| `umka_v3_ru_cover_g4_3_s8.mp3` | v3_ru_s1_t67_full_ru_acute_capA_dry_cs1.00_ns2_s8 | 0.810 | 0.809 | 0 | 10.5 | 7.4 | -4.1 | 4.30 | start_level, buzz |

- In the combined ranking (`both`), G4 s2 and s5 come first, ahead of the best E4 takes (s2: kappa 0.762, recall
  0.882, clicks; s1: 0.825 / 0.891, start level and clicks). G4 s8 is fifth.
- The FLACs are at `exp_output/ace_ru_g4/audio/cover/<tag>_00001.flac`.

Compare with:
- the E4 K=2 picks of the RU spike: `exp_output/ace_ru_cover/audio/cover/v3_ru_s1_full_ru_acute_capA_dry_cs1.00_ns2_s2_00001.flac`;
- the EN G4 picks: `exp_output/music_symbolic/finals/mp3_en_fix/umka_v3_en_cover_fix_*_g4_k2_*.mp3`.

Listen for:
- buzz: the provisional gate fails in G4 picks 1 and 3, and in 7 of 8 G4 takes;
- the opening lines «Ты входишь в зал, где тишина / Портрет невидим в темноте»: are the words clear?;
- the top note C5 in the choruses (hit 0.55);
- an Awata-like voice or the synthetic arpeggio.

## Reproduce

Run everything from the repo root. `A=exp_output/ace_ru_g4`.

1. ComfyUI:

   ```
   cd /home/newub/w/ComfyUI && systemd-run --user --scope -p MemoryMax=32G --unit=ace-ru-g4-comfy .venv/bin/python main.py --listen 127.0.0.1 --port 8251 --cache-none --output-directory /home/newub/w/vamp-interface/exp_output/ace_ru_g4/audio
   ```

2. Guide (a full-length copy of the final_v3 G4 guide, with the breath-free MIDI):

   ```
   bash exp_output/music_symbolic/probes/uvrun.sh python $A/scripts/make_guides.py exp_output/final_v3/guides/v3_ru_s1_t67.json orig $A/guides --name v3_ru_s1_t67_full
   ```

3. Takes: `bash $A/scripts/sweep_g4.sh`. This is:

   ```
   python3 $A/scripts/run_cover.py --guide $A/guides/v3_ru_s1_t67_full.json --lyrics data/song_spec/lyrics/umka.v3.ru.txt --lang ru --lyric-mode acute --caption capA_dry --strength 1.0 --noise-start 2 --seeds 1-8
   ```

4. Scoring (at most two harness processes at once):

   ```
   python3 $A/scripts/score.py 'v3_ru_s1_t67_full_*'
   systemd-run --user --scope -p MemoryMax=24G bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate --batch $A/results/batch_f3base_g4k0.csv --out-dir $A/results/harness
   cp exp_output/ace_ru_cover/results/harness/v3_ru_s1_full_ru_acute_capA_dry_cs1.00_ns2_s*.json $A/results/ref_e4/
   python3 $A/scripts/cells_en.py $A/results/harness 'v3_ru_s1_t67_full_*' 'f3base_*' > $A/results/cells_g4.md
   python3 $A/scripts/cells_en.py $A/results/ref_e4 '*' >> $A/results/cells_g4.md
   python3 $A/scripts/picks.py > $A/results/picks.txt
   ```

5. Probes (`P="bash scripts/music_eval/uvrun.sh --with matplotlib python"`):

   ```
   $P $A/probes/note_register.py $A/probes/register_rows.csv $A/results/note_register.json
   $P $A/probes/line_melody.py $A/probes/line_rows.csv $A/plots/lines
   $P $A/probes/guide_leak.py $A/probes/leak_rows.csv $A/results/guide_leak.json
   python3 $A/probes/endings.py text $A/results/harness/v3_ru_s1_t67_full_*.json $A/results/ref_e4/*.json > $A/results/endings_text.txt
   python3 $A/scripts/line_summary_ru.py $A/plots/lines/line_melody.json $A/results/harness $A/results/ref_e4 > $A/results/line_summary.md
   python3 $A/scripts/leak_summary.py $A/results/guide_leak.json > $A/results/leak_table.md
   ```

6. MP3s (rank r = 1, 2, 3 for seeds 2, 5, 8):

   ```
   ffmpeg -nostdin -i $A/audio/cover/v3_ru_s1_t67_full_ru_acute_capA_dry_cs1.00_ns2_s<seed>_00001.flac -map_metadata -1 -fflags +bitexact -flags:a +bitexact -codec:a libmp3lame -b:a 320k exp_output/music_symbolic/finals/mp3_ru_g4/umka_v3_ru_cover_g4_<r>_s<seed>.mp3
   ```

## Files

Scripts (`scripts/`):
- `run_cover.py`: the RU spike's driver. Copied; only the port (8251) and the ComfyUI input subfolder (`ace_ru_g4`)
  were changed.
- `score.py`, `cells.py`, `make_guides.py`: copied unchanged.
- `picks.py`: the RU ranking. Copied; the groups were changed (G4, E4 reference, both), and it now saves every
  ranked take, not the top 6.
- `cells_en.py`, `leak_summary.py`: copied unchanged from ace_en_cover.
- `line_summary.py`: copied from ace_en_cover; not used (it is EN-specific).
- `line_summary_ru.py` (new): per-cell line-melody summary with the opening lines and the GigaAM-skipped lines.
- `sweep_g4.sh`: the one round of takes.

Probes (`probes/`): `note_register.py`, `line_melody.py`, `guide_leak.py` and `endings.py`, copied from ace_ru_cover
with only path strings changed. Inputs: `register_rows.csv`, `line_rows.csv`, `leak_rows.csv`.

Results (`results/`):
- `harness/`: 8 G4 K=2 takes and 4 `f3base_g4k0_` re-scores (JSON and md);
- `ref_e4/`: the 8 E4 K=2 JSONs, copied;
- `batch_*.csv`;
- `cells_g4.md`, `skipped_lines.txt`, `picks.json`, `picks.txt`;
- `note_register.json`, `line_summary.md`, `endings_text.txt`, `guide_leak.json`, `leak_table.md`.

Other:
- `plots/lines/`: 20 PNGs and `line_melody.json`;
- `logs/`: ComfyUI, sweep, harness, probes, `runs.jsonl`;
- `guides/`: the G4 full guide (JSON, breath-free MIDI; the FLAC is git-ignored);
- `takes/`: 8 take JSONs with the full workflow;
- `audio/`, `aas/`: git-ignored;
- `sources/`: empty, since nothing was read from the web.

## What failed and why

- **The opening on G4 in 3 of 8 seeds.** At K=0, G4 lost the opening and verse 2. K=2 brings back the tune
  everywhere, but in s1 and s7 the opening words are blurred, and in s6 the voice comes in late. Low notes are not
  the cause, since they are now hit 0.92. The likely cause is that ACE's RU voice starts less cleanly on the G4
  guide, but this was not isolated. The seed ranking removes these takes.
- **Buzz on G4 (provisional):** 7 of 8 takes, against 0 of 8 on E4. Buzz values are 7.9-9.3 on G4 and 6.4-7.5 on
  E4. EN on G4 has the same rate, so buzz follows the guide height, not the language. It was not investigated.
- Nothing else failed. All 8 takes rendered on the first attempt, and no harness run ran out of memory.

## Open points

- **Listen** to the three MP3s against the E4 K=2 picks, for buzz, the opening words, the top C5, and the voice or
  arpeggio leak. The adoption of G4 for RU depends on buzz being inaudible; the harness gate is only provisional.
- **Start level** fails in 7 of 8 G4 takes (-4.6 dB median), the same problem as EN on G4. A G4 guide with a 1-bar
  piano intro (render_guides `--acc build` on the t67 build) was not tried, for either language.
- **The alt song** was not tested on G4 in RU. EN alt on G4 was worse (ringing 15.6 dB, skipped hooks), so the alt
  song should stay on E4 in both languages. "One guide height" therefore means: main song G4, alt song E4, in both
  languages.
- **Opening yield:** 3 of 8 seeds lose opening words on G4. With 8 seeds this leaves about 5 usable takes. If that is
  too few, render 12 seeds; each take costs about 8 s of generation.
