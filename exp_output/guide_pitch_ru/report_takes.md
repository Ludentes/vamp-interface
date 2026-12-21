# guide_pitch_ru: ACE takes on the pitch-fixed Russian guides

## Outcome

- pexp60fixvib (pexp 60 + vibrato, `pitch_vowels` fix) is at least as good as the baseline on words and completeness
  and carries natural pitch motion into ACE: GigaAM recall 0.853 vs 0.784, skipped lines 7 vs 10 (seeds 1-4), ringing
  10.6 vs 12.1 dB, in-note 9.6 c / 34 % vibrato vs 5.1 c / 11 %. It costs melody points: kappa 0.702 vs 0.838 and
  note hits 0.938 vs 0.968 (one seed, s1, at 0.883). Its pick (s4) passes every gate and every provisional check.
- pexp60fix (no added vibrato) is not as good: recall 0.770, 15 skipped lines, kappa 0.732, note hits 0.954.
- Same pattern as English: pitch motion reaches ACE, the copy distance to the guide voice falls (32.0 -> 29.6),
  kappa drops more than note hits. Adoption waits on the blind listening of the two MP3 pairs.

## Setup

Production cell: noised start K=2, cover strength 1.0, capA_dry caption, RU acute lyrics (umka.v3b.ru.txt), seeds 1-4,
ACE-Step 1.5 turbo (run_cover.py, own ComfyUI on port 8242 under systemd-run MemoryMax=32G, --cache-none; stopped
after the takes). Guides: guides/v3b_ru_c1f_{pexp60fix,pexp60fixvib}_full.json (built in the first session).
Baseline: the existing ace_ru_cover v3b_ru_c1f takes on seeds 1-4, reused. probes/baseline_workflow_check.py shows
their stored workflows equal what run_cover.py sends for the pitched arms except the guide audio (node 10), the
output prefix (node 8) and the AAS save path (node 9); their harness JSONs are v1.4. All score MIDIs are the same
file (md5 b4a6b1a3...). Harness v1.4 unchanged (GigaAM recall for RU).

## Per arm (medians over seeds 1-4)

| arm | in-note cents / vibrato share | kappa (min-max) | note hits (50 c) | GigaAM recall | skipped lines s1-s4 | ring dB | vocal sim / MFCC dist to own guide |
|---|---|---|---|---|---|---|---|
| baseline | 5.1 / 0.11 | 0.838 (0.79-0.85) | 0.968 | 0.784 | 4,0,4,2 | 12.1 | 0.817 / 32.0 |
| pexp60fix | 8.2 / 0.23 | 0.732 (0.58-0.79) | 0.954 | 0.770 | 6,4,4,1 | 10.4 | 0.808 / 29.6 |
| pexp60fixvib | 9.6 / 0.34 | 0.702 (0.66-0.80) | 0.938 | 0.853 | 5,1,1,0 | 10.6 | 0.808 / 29.6 |

Failed checks (takes out of 4): baseline metallic_buzz 4, metallic_ringing 2; pexp60fix metallic_buzz 3,
start_level 2, clicks 1; pexp60fixvib metallic_buzz 3, start_level 1; plus no_skipped_line wherever a line is skipped
(baseline 3, pexp60fix 4, pexp60fixvib 3). Copy distance to the baseline guide instead of the own guide: 30.0 / 30.2,
so the drop is not an artefact of which guide is compared. Note hits per seed: baseline 0.961 0.950 0.980 0.974;
pexp60fix 0.877 0.945 0.988 0.962; pexp60fixvib 0.883 0.951 0.925 0.980. The two s1 takes have the most skipped lines.

Kappa on the guides themselves (first session, results/guide_harness_summary.txt) falls 0.766 -> 0.715 / 0.706 with
every note on pitch, so part of the take kappa drop is the metric reading in-note motion; the take drop (0.11-0.14)
is larger than the guide drop (0.05-0.06), and note hits fall 1.4-3 points, so some melody is lost too.

Sources: results/takes_ru.md, picks_ru.json (summarize_takes.py), takes_ru_notes_leak.md (note_hits_leak_table.py),
take_note_hits_ru.json, take_pitch_motion_ru.txt, guide_leak.json, harness/*.json.

## Listening pairs

exp_output/music_symbolic/finals/mp3_guide_pitch_ru/ (320 kbps, metadata stripped, ffmpeg bitexact):
ru_guide_pitch_pair1_{A,B}.mp3 (pexp60fix vs baseline) and ru_guide_pitch_pair2_{A,B}.mp3 (pexp60fixvib vs baseline).
Each pitched side is its arm's pick by the summarize_takes.py rule; both picks are seed 4, so both pairs share the same
baseline take (the side is drawn at random; by chance it is the same side in both pairs, so a listener comparing
across pairs can spot it). Key: results/mp3_pairs_key_ru.md (keep it from the listener). I cannot listen.

## Reproduce

```
G=exp_output/guide_pitch_ru
python3 $G/probes/baseline_workflow_check.py pexp60fix pexp60fixvib
cd /home/newub/w/ComfyUI && systemd-run --user --scope -p MemoryMax=32G --unit=guide-pitch-ru-comfy .venv/bin/python main.py \
  --listen 127.0.0.1 --port 8242 --cache-none --output-directory /home/newub/w/vamp-interface/$G/audio
bash $G/scripts/sweep_takes.sh pexp60fix pexp60fixvib
python3 $G/scripts/score.py 'v3b_ru_c1f_pexp60fix*'
bash scripts/music_eval/uvrun.sh python $G/probes/guide_leak.py $G/probes/leak_rows.csv $G/results/guide_leak.json
bash scripts/music_eval/uvrun.sh python $G/probes/pitch_motion.py label=TAKE.flac ...      > $G/results/take_pitch_motion_ru.txt
bash scripts/music_eval/uvrun.sh python $G/probes/take_note_hits.py $G/results/take_note_hits_ru.json \
  label=TAKE.flac=exp_output/ace_ru_cover/guides/v3b_ru_c1f_full_score_sung.mid ...
python3 $G/scripts/summarize_takes.py ru pexp60fix pexp60fixvib
python3 $G/scripts/note_hits_leak_table.py
python3 $G/scripts/make_mp3_pairs.py
```
The label lists for pitch_motion and take_note_hits are the 12 takes (baseline from ace_ru_cover/audio/cover, arms from
$G/audio/cover); the exact command is in progress.md's session notes.

## Open

- Blind listening of the two pairs decides adoption of pexp60fixvib for RU.
- Melody gate for humanised guides (kappa vs note-level), as for English: a harness decision, not changed here.
- start_level failures appear on pitched takes in both languages; not investigated.
- Four seeds: the recall and skipped-line gains are within the spread a different seed set could move.
