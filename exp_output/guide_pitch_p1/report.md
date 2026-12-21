# guide_pitch_p1: Awata with its DiffSinger pitch model as the ACE guide

Spike, 2026-12-21. The question was whether ACE K=2 covers sound less synthetic when the guide singer (Awata Weak v3)
is rendered with its own pitch model ("Load rendered pitch", expressiveness curve `pexp`), and whether they still
keep our melody. Builds `v3b_en_r1f` (EN) and `v3b_ru_c1f` (RU). Harness `scripts/music_eval` v1.4, unchanged. Design:
`docs/research/2026-12-21-guide-voice-humanising.md` (*Probe design for P1*). Log: `progress.md`. Audio, AAS and
npz files are git-ignored.

## Outcome in short

- **The harness change works, and the default is unchanged.** The new edits key `load_rendered_pitch` runs OpenUtau's
  "Load rendered pitch" before the render (commit `1a09766`). With the key off, the render is byte-identical to the
  old one (v3b_en_r1f, sha256 `787dc755...`, old and new harness DLL).
- **EN: ACE copies the humanised pitch line.** In-note pitch movement in the K=2 takes rises from 3.9 cents
  with 4 % of held notes vibrating (baseline) to:
  - 13.4 cents and 29 % (pexp 100);
  - 13.6 cents and 40 % (pexp 100 + vibrato).

  The target was ACE's own plain takes: 13-17 cents and about 40 %. pexp 100 + vibrato lands on it.
- **EN: the copy check moves the wrong way.** The vocal MFCC distance to the Awata guide falls from 40.7 to
  29.5-29.8, so the takes are closer to Awata's timbre, not farther. Vocal similarity is unchanged (0.82).
  Measured against the unpitched Awata guide, the distance is about 30 as well. Listening has to decide whether this
  reads as "more Awata" or as "more like a real singer".
- **EN: the melody gate fails as written.** Median kappa falls from 0.849 to 0.712 (pexp 100 + vibrato), 0.710
  (pexp 100) and 0.797 (pexp 60). The allowed drop was 0.05, so all three fail; pexp 60 misses by 0.002.
  - Most of this drop is the metric, not lost notes. On the guides themselves, kappa falls from 0.856 to 0.70
    although every guide note is on pitch (note fidelity 0.95-0.97; note hits 1.00).
  - A note-level check on the takes (median f0 per score note, within 50 cents) drops by only 3 points:
    0.972 (baseline), 0.942 (pexp 100 + vibrato), 0.935 (pexp 100), 0.971 (pexp 60).
- **EN: other measures improve or stay level.**
  - Ringing: 12.5 dB (baseline) to 10.0-11.2 dB.
  - Recall: 0.95, unchanged.
  - Skipped lines: 3,0,0,0 per seed (baseline) to 0,0,1,0 (pexp 100 + vibrato).
  - New: the provisional start-level gate fails in 3 of 4 takes of each arm; it failed in none of the baseline seeds
    1-4.
- **RU: every arm moves notes, so no RU takes were made.** Note fidelity is 0.69-0.79, against a gate of 0.95, with
  errors of 3-6 semitones. The cause is an OpenUtau limitation with our RU builds, explained in
  *Why RU fails the note gate*. It is fixable, but not inside this spike.
- **Verdict.** On EN, the pitch model plus a vibrato layer does what P1/P2 set out to do: ACE's in-note movement is
  now in the range of its own singing. Two things block adoption:
  - the kappa gate needs either a ruling (kappa penalises natural pitch motion) or a note-level melody gate;
  - the MFCC copy check says the takes moved toward Awata's timbre.

  The blind A/B listening test decides. The MP3 pairs are ready.

## Guide gates

Source: `results/guide_gates.md`, written by `scripts/guide_table.py`.

Columns:
- In-note movement and vibrato share come from `probes/pitch_motion.py` on the build's dry vocal (held notes are
  voiced runs of 300 ms or more).
- Note fidelity comes from `probes/note_fidelity.py`: the median f0 over the middle 60 % of each sung note, compared
  with the score.
- ASR recall/CER, and kappa on the guide, come from the harness on the guide FLAC (EN Whisper, RU GigaAM).

| guide | in-note cents | held notes vibrating | notes within 15 c | p95 abs dev c | ASR recall | ASR CER | kappa | movement | vibrato | notes | ASR | all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v3b_en_r1f_base | 1.4 | 0.00 | 1.000 | 0.8 | 0.845 | 0.114 | 0.856 | FAIL | FAIL | pass | pass | - |
| v3b_en_r1f_pexp100 | 17.0 | 0.14 | 0.953 | 12.7 | 0.885 | 0.089 | 0.697 | pass | FAIL | pass | pass | FAIL |
| v3b_en_r1f_pexp60 | 8.6 | 0.01 | 0.988 | 10.8 | 0.892 | 0.081 | 0.766 | pass | FAIL | pass | pass | FAIL |
| v3b_en_r1f_pexp100vib | 17.7 | 0.35 | 0.971 | 10.8 | 0.878 | 0.088 | 0.703 | pass | pass | pass | pass | pass |
| v3b_ru_c1f_base | 2.9 | 0.00 | 1.000 | 9.2 | 0.892 | 0.038 | 0.766 | FAIL | FAIL | pass | pass | - |
| v3b_ru_c1f_pexp100 | 19.2 | 0.05 | 0.712 | 337.3 | 0.931 | 0.038 | 0.518 | pass | FAIL | FAIL | pass | FAIL |
| v3b_ru_c1f_pexp60 | 8.6 | 0.02 | 0.794 | 338.9 | 0.873 | 0.050 | 0.604 | pass | FAIL | FAIL | FAIL | FAIL |
| v3b_ru_c1f_pexp100vib | 19.6 | 0.29 | 0.688 | 334.5 | 0.873 | 0.048 | 0.520 | pass | pass | FAIL | FAIL | FAIL |

**Reading:**
- The pitch model alone leaves few held notes vibrating (EN 14 %, RU 5 % at pexp 100), under the 30 % trigger. So
  the "pexp 100 + vibrato" arm was built.
- The pitch model is a diffusion sample, and samples differ run to run. An earlier EN pexp 100 sample (the 03:05
  trial) gave 18.6 cents and 8 %. The arm's saved USTX reproduces its own WAV exactly (`results/ustx_roundtrip/`).
- EN intelligibility improves with the pitch model: recall 0.845 to 0.88-0.89, CER 0.114 to 0.08-0.09.
- **Which arms went to ACE.** Only EN pexp 100 + vibrato passes every gate. EN pexp 100 and pexp 60 fail only the
  vibrato share; they do not move notes. Takes are about 7 s each, so they were run as well, for comparison. The
  brief's skip rule covers only arms that move notes.

### Why RU fails the note gate

- Our RU builds put a whole multi-syllable word on its first note and leave the following melisma notes ("+") with
  no phonemes. For example, note 45 «втемноте» carries 8 phonemes whose vowels fall on notes 46-47.
- The renderer handles this layout. The pitch model does not: `DiffSingerUtils.PaddedNoteTimeline` (OpenUtau,
  used by `DiffSingerPitch`) leaves out notes without phonemes, so the model never sees those notes' pitches.
- It then sings the wrong pitch across them: +549, +169 and +89 cents on notes 45-47, and -371 to -521 on 144-146.
- EN words carry one syllable per note, and EN passes.
- Fix options are in *Open points*.

## ACE takes (EN, production cell)

Cell: K=2 (`--noise-start 2`), cs 1.0, capA_dry, plain lyrics, seeds 1-4. The baseline is the existing
`exp_output/ace_en_cover` takes on the same seeds. Their workflows differ from the new takes only in the guide file,
the tag and the AAS path, and the current guide path reproduces their guide bit-exactly.

Source: `results/takes_en.md`, written by `scripts/summarize_takes.py en pexp100vib pexp100 pexp60`.

| arm | n | kappa (min-max) | recall | skipped per seed 1-4 | ring dB | take in-note cents | take vib share | vocal sim to own guide | vocal MFCC dist to own guide | failed gates (takes) |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 4 | 0.849 (0.84-0.86) | 0.952 | 3,0,0,0 | 12.5 | 3.9 | 0.04 | 0.821 | 40.7 | metallic_buzz 4, metallic_ringing 2 |
| pexp100vib | 4 | 0.712 (0.69-0.77) | 0.956 | 0,0,1,0 | 10.0 | 13.6 | 0.40 | 0.819 | 29.8 | metallic_buzz 4, start_level 3 |
| pexp100 | 4 | 0.71 (0.70-0.75) | 0.939 | 1,0,1,0 | 10.7 | 13.4 | 0.29 | 0.822 | 29.5 | metallic_buzz 4, start_level 3 |
| pexp60 | 4 | 0.797 (0.75-0.84) | 0.949 | 1,2,0,0 | 11.2 | 7.3 | 0.14 | 0.828 | 34.5 | metallic_buzz 4, start_level 3 |

The "take vib share" column is the median per-take share of held notes with vibrato (`share>0.5` in the probe).
`results/take_pitch_motion_en.txt` has every take.

Distance to the unpitched Awata guide (the `_vsbase` rows of the copy check), medians:
- pexp 100 + vibrato: 30.4;
- pexp 100: 30.3;
- pexp 60: 35.2.

### Melody, note by note

Source: `results/take_note_hits_en.json`, from `probes/take_note_hits.py`. A hit is a score note whose median f0
over the middle 60 % is within 50 cents, after a take-wide offset of whole semitones (0 in every take). The voiced
share is the share of notes with at least 3 voiced frames in that window.

| arm | note hits (median) | per seed | voiced share |
|---|---|---|---|
| base | 0.972 | 0.959, 0.979, 0.985, 0.964 | 0.80 |
| pexp100vib | 0.942 | 0.977, 0.958, 0.925, 0.925 | 0.85 |
| pexp100 | 0.935 | 0.939, 0.910, 0.971, 0.931 | 0.84 |
| pexp60 | 0.971 | 0.978, 0.972, 0.970, 0.965 | 0.82 |
| guides (all four) | 1.000 | - | 1.00 |

**Reading:**
- Kappa falls 0.14 on pexp 100 while note hits fall 0.03, and the pitched guides themselves score kappa 0.70 with
  every note on pitch. `dtw_kappa` treats natural in-note motion (scoops, drift, vibrato) as melody error.
- So the brief's kappa limit (at most 0.05 below baseline) cannot tell humanised pitch from lost melody. A ruling is
  needed before it decides this arm.
- The 3-point drop in note hits is real but small. In more notes the take moves more than 50 cents around the
  note's centre.

## Picks and MP3s

Ranked with the ace_*_cover rule (`picks.py` order: no skipped line, validated gates, kappa >= 0.5, provisional gates,
kappa, recall). Output: `results/picks_en.json`.

| MP3 (`exp_output/music_symbolic/finals/mp3_guide_pitch/`) | take | kappa | recall | failed |
|---|---|---|---|---|
| `umka_v3b_en_cover_pexp100vib_s1.mp3` | v3b_en_r1f_pexp100vib_full_en_plain_capA_dry_cs1.00_ns2_s1 | 0.771 | 0.966 | buzz (provisional) |
| `umka_v3b_en_cover_base_s1.mp3` | baseline, same seed (3 lines skipped by Whisper) | | | |
| `umka_v3b_en_cover_pexp100_s4.mp3` | v3b_en_r1f_pexp100_full_en_plain_capA_dry_cs1.00_ns2_s4 | 0.709 | 0.926 | start level, buzz (provisional) |
| `umka_v3b_en_cover_base_s4.mp3` | baseline, same seed | | | |
| `umka_v3b_en_cover_pexp60_s3.mp3` | v3b_en_r1f_pexp60_full_en_plain_capA_dry_cs1.00_ns2_s3 | 0.759 | 0.966 | start level, buzz (provisional) |
| `umka_v3b_en_cover_base_s3.mp3` | baseline, same seed (the ace_en_cover pick `umka_v3b_en_cover_fix_1`) | | | |

The MP3s are 320 kbps, with metadata stripped (`-map_metadata -1 -fflags +bitexact`). The question for the blind A/B
is "which sounds less synthetic?", one pair per seed. Also listen for:
- Awata's timbre coming through (the MFCC check says it is closer);
- the quieter opening (start level);
- whether the vibrato sounds uniform.

No RU MP3s were made: no RU arm passed the note gate.

## Reproduce

Run everything from the repo root. `G=exp_output/guide_pitch_p1`.

1. Harness DLL (the build also rebuilds it when `Program.cs` is newer):

   ```
   source $G/scripts/ou_env.sh
   dotnet build scripts/music_symbolic/ou_headless/OuHeadless.csproj -c Release --artifacts-path /home/newub/w/openutau/harness-artifacts-symbolic
   ```

2. Guides:
   - `bash $G/scripts/build_round1.sh` builds pexp100 and pexp60 for both builds. Each build runs
     `scripts/build_arm.sh`: copy the final_v3 build, run build `--from vocal --to mix` with
     `--voice-config $G/scripts/cfg_pexpN.json`, then `scripts.music_symbolic.guide` (steady accompaniment), then
     `ace_en_cover/scripts/make_guides.py ... orig --name <build>_<arm>_full`.
   - `bash $G/scripts/build_vib_arm.sh v3b_en_r1f` (and `v3b_ru_c1f`): `add_vibrato.py` on the pexp100 USTX,
     rendered from the USTX, then the mix stage and the same guide path.

   The pitch model is a diffusion sample. To reproduce an arm exactly, render its saved `builds/<arm>/openutau/vocal.ustx`
   (load_rendered_pitch off), as `results/ustx_roundtrip/` does.
3. Guide gates:

   ```
   bash $G/scripts/guide_gates.sh pexp100 pexp60
   python3 $G/scripts/guide_table.py > $G/results/guide_gates.md
   ```

   The vibrato arm went through the same probes and the harness batch `results/batch_guides_pexp100vib.csv`.
4. ComfyUI:

   ```
   cd /home/newub/w/ComfyUI && systemd-run --user --scope -p MemoryMax=32G --unit=guide-pitch-p1-comfy .venv/bin/python main.py --listen 127.0.0.1 --port 8241 --cache-none --output-directory /home/newub/w/vamp-interface/exp_output/guide_pitch_p1/audio
   ```

5. Takes: `bash $G/scripts/sweep_en.sh` (EN arms, seeds 1-4).
6. Scoring and probes (harness env `scripts/music_eval/uvrun.sh`):

   ```
   python3 $G/scripts/score.py 'v3b_en_r1f_*'
   bash scripts/music_eval/uvrun.sh python $G/probes/guide_leak.py $G/probes/leak_rows.csv $G/results/guide_leak.json
   ```

   Then:
   - `probes/pitch_motion.py` on each take (label=flac; it reads the harness's separation cache);
   - `probes/take_note_hits.py` (the command line is in `progress.md` and the script docstring);
   - `python3 $G/scripts/summarize_takes.py en pexp100vib pexp100 pexp60`.
7. MP3s:

   ```
   ffmpeg -nostdin -i <take>.flac -map_metadata -1 -fflags +bitexact -flags:a +bitexact -codec:a libmp3lame -b:a 320k <name>.mp3
   ```

## What failed

- **The RU note gate, all three arms.** The cause is the OpenUtau pitch timeline with phoneme-less melisma notes; see
  *Why RU fails the note gate*.
- **The kappa limit on EN.** -0.14 (pexp 100, with or without vibrato) and -0.052 (pexp 60). Read it with
  *Melody, note by note*.
- **The vibrato-share gate on EN pexp 100 and pexp 60.** The pitch model's own vibrato is weak.
- **The first round of builds.** It was lost when the session ended, and the restart then failed on a relative
  config path in `build_arm.sh`. Both are fixed. Nothing was lost.

## Open points

- **Listening:** the blind A/B on the three MP3 pairs. That decides whether the lower MFCC distance means "more
  Awata" or just "more like a singer".
- **A melody gate that tolerates expression.** Either a kappa ruling for humanised guides, or a note-level gate such
  as `take_note_hits.py` (hits at 50 cents, which gives 0.97 for the baseline). This needs the harness owner, since
  the harness was not edited here.
- **RU, three fixes to try:**
  1. Build RU words syllable by syllable on their notes, the EN layout (the stress-hint path in `midi_io`/`stress`).
  2. Patch OpenUtau's `PaddedNoteTimeline` so the pitch model sees phoneme-less notes as slurs (DiffSinger supports
     slurs).
  3. Run the pitch model only on notes with phonemes, and keep the base pitch on the rest.

  Option 1 needs no upstream change.
- **The vibrato layer is parametric:** 5-6 Hz, 20 cents peak ±20 %, on the last 70 % of held notes. Its depth and
  delay were not swept. pexp 100 without it already gives ACE 29 % vibrating notes.
- **The start level** (provisional) newly fails in 3 of 4 takes of every pitched arm. Not investigated.
- **Seeds:** 4 per arm. The kappa and note-hit spreads overlap only for pexp 60.
- **Run-to-run variance of the pitch model:** two EN pexp 100 samples gave 17.0 c / 14 % and 18.6 c / 8 %. Fixing a
  seed in OpenUtau's pitch call, or caching the USTX (as here), keeps a guide reproducible.

## Files

Code (committed, `1a09766`):
- `scripts/music_symbolic/ou_headless/Program.cs`: the `load_rendered_pitch` edits key; NAME.ustx is saved again with
  the PITD curve;
- `scripts/music_symbolic/voice.py`: `VoiceSettings.load_rendered_pitch` and `render_edits()`;
- `scripts/music_symbolic/stages_audio.py`: uses `render_edits()`;
- `tests/music_symbolic/test_voice.py`: two tests.

Archive (this folder):
- `scripts/`:
  - `ou_env.sh`, `build_arm.sh`, `build_round1.sh`, `build_vib_arm.sh`, `add_vibrato.py`;
  - `cfg_pexp100.json`, `cfg_pexp60.json`;
  - `guide_gates.sh`, `guide_table.py`, `sweep_en.sh`, `sweep_takes.sh` (written, not used: RU was skipped);
  - `summarize_takes.py`;
  - `run_cover.py` and `score.py`: copied from `ace_en_cover`; `run_cover.py` changes only the port (8241) and the
    input subfolder.
- `probes/`:
  - `pitch_motion.py` (copied unchanged), `note_fidelity.py`, `take_note_hits.py`;
  - `guide_leak.py` (copied unchanged), `leak_rows.csv`.
- `results/`:
  - `guide_gates.md`, `guide_pitch_motion_*.txt`, `note_fidelity_*.{json,txt}`, `harness_guides/`, `batch_guides_*.csv`;
  - `harness/` (12 take JSONs), `batch_*.csv`;
  - `takes_en.md`, `takes_ru.md` (baseline only), `picks_en.json`, `picks_ru.json`;
  - `guide_leak.json`, `take_pitch_motion_en.txt`, `take_note_hits_en.json`;
  - `identity/` (the default-render byte-identity check; logs, USTX, JSON), `ustx_roundtrip/`.
- `builds/`: six arm builds, with their USTX carrying the PITD curve. Audio is git-ignored; the piano renders were
  deleted (regenerable).
- `guides/`: guide JSONs and score MIDIs (the audio is ignored).
- `takes/`: 12 take JSONs with the full workflows.
- `logs/`: builds, harness, sweeps, ComfyUI, `runs.jsonl`.
- `.gitignore`: audio, npz, aas.
