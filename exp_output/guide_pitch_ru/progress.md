# guide_pitch_ru progress

- 2026-12-21 start. Read P1 progress/scripts, the guide-voice research doc and commit 1a09766. No ComfyUI running; 112 GB free.
- Cause probe (probes/note_rest_probe.py, results/note_rest_probe_ru.txt): P1's stated cause is NOT what happens.
  OpenUtau's NotesForPitch keeps "+" extender notes (extends >= 0), so empty "+" notes are in the pitch timeline.
  The real cause: Awata's pitch-model dictionary (dspitch/dsdict.yaml, the one DsPitch.LoadG2p loads) types ru/x
  (reduced vowel) as "stop" and ru/y (ы) as "semivowel"; the RU duration dictionary (dsdur/dsdict-ru.yaml) types both
  as vowels. A word whose first note holds only ru/x as its vowel is marked rest in note_rest, its "+" extenders copy
  that, and PaddedNoteTimeline overwrites the rest notes' note_midi with a neighbour's pitch. In P1's RU pexp100 guide
  all 30 rest-marked sung notes are off-score and they are 29 of the 30 notes off by more than 50 cents (pexp60: 30/30,
  27/27). With ru/x, ru/y typed as vowels the rule marks 0 notes rest.
- EN melismas (probes/en_melisma_check.py): no EN vowel-type mismatches between the pitch and EN duration dicts; EN
  "+" notes are within 15 c on 21/22 (pexp100) and 22/22 (pexp60). Genuine melismas are fine.
- Consequence for the approaches: two-pass with per-note syllables would not help (the syllables' ru/x vowels would
  still be non-vowels); per-note syllables likewise. The fix is the pitch model's vowel typing: an opt-in edits key
  "pitch_vowels" that retypes listed symbols as vowels in the pitch predictor's dictionary before LoadRenderedPitch.
- 05:32 direct causal probe (probes/direct_fix_probe.sh): P1's RU pexp100 vocal pass re-rendered with ru/x, ru/y retyped
  as vowels in the pitch model: within 15 c 0.712 -> 0.829, p95 |dev| 337 -> 21 c, notes off > 50 c 30 -> 2;
  phonemes.json byte-identical to P1's (diction untouched). Remaining misses are 15-30 c on short (0.455 s) notes.
- Default renders with the new harness: v3b_ru_c1f and v3b_en_r1f vocal_dry.wav sha256-identical to production
  (results/default_identity.txt; USTX differ only in random GUIDs). Tests 514 pass.
- commit edb2e6a (Program.cs pitch_vowels edits key + VoiceSettings.pitch_vowels + 3 tests), pushed.
- 05:40 building RU arms pexp100fix, pexp60fix through the build pipeline (scripts/build_arm.sh, P1's copy).
- 05:50 arms built (pipeline: build_arm.sh / build_vib_arm.sh, P1 copies). All arms' vocal.phonemes.json byte-identical
  to production v3b_ru_c1f (diction untouched). CPU guide gates (results/guide_pitch_motion_*.txt, note_fidelity_*.txt):
  | arm | in-note cents | vib share | within 15 c |
  | base | 2.9 | 0.00 | 1.000 |
  | pexp100fix | 20.5 | 0.08 | 0.835 FAIL |
  | pexp60fix | 10.7 | 0.02 | 0.947 FAIL (1 note) |
  | pexp100fixvib | 20.5 | 0.31 | 0.841 FAIL |
  | pexp60fixvib (extra arm, P2 vibrato on pexp60fix) | 11.5 | 0.39 | 0.947 FAIL (1 note) |
  No rest-note errors left; misses are 15-30 c, mostly short (0.455 s) notes. Supplement probe
  (probes/note_fidelity_vowels.py): vowel frames only, pexp60fix(vib) 0.976, pexp100fix 0.861; 3 of the 9 pexp60
  misses are "всегда" notes whose window holds no vowel (reduced x 110 ms, then g d). EN P1 for scale: pexp100 0.953
  all / 0.965 vowel frames.
- Listening excerpts cut (guides/listen/phrase{1,2,3}_<arm>.flac, approximate spans 21.8-26.4, 40.4-45.6, 53.2-58.6 s);
  I cannot listen: left for Kirill.
- waiting: P1's ComfyUI (port 8241) still running; P1's harness env download (uvrun.sh) still in progress.
- review of edb2e6a (logs/code_review_edb2e6a.md): no blocking bugs; follow-ups folded in as 197ae2b (load-time validation, glide clear). Tests 515 pass.
- 06:00 listening-phrase pitch table (results/listen_phrases_pitch.txt): unfixed P1 pexp100 up to 549 c off on the three phrases; fixed arms max 9-31 c except pexp100 'всегда' -91/-71 c (consonant-only window). ACE scripts ready (run_cover.py port 8242, sweep_takes.sh, score.py, summarize_takes.py copies). Still waiting for P1's ComfyUI to stop.
- 06:25 guide harness v1.4 (results/guide_harness_summary.txt, harness_guides/): GigaAM word recall base 0.892,
  pexp100fix 0.863, pexp60fix 0.902, pexp100fixvib 0.902, pexp60fixvib 0.833 (cer .038/.038/.036/.034/.048). All
  guides fail only the provisional "clicks" check, the baseline too. pexp60fix vs pexp60fixvib (same phonemes, same
  pitch line + vibrato) differ by 0.07 recall: ASR noise on the guide is of that size.
  First harness launch stalled downloading torch (killed my own uv process, relaunched; env then came from cache).
- Gate verdict: no arm passes every guide gate (table in report.md), so per the brief no ACE takes were run; the
  takes scripts are ready (scripts/sweep_takes.sh, port 8242). P1's ComfyUI was still up the whole time.
- commit 1279cba: docs/music-backlog.md entry corrected (cause, fix, open point).

## ACE takes (2026-12-21, second session)

- Baseline reuse check (probes/baseline_workflow_check.py): for seeds 1-4 the stored ace_ru_cover v3b_ru_c1f K=2 cell
  workflows equal what run_cover.py sends for pexp60fix / pexp60fixvib except node 10 audio (the guide), node 8
  filename prefix and node 9 AAS save path. Baseline harness JSONs are v1.4. Baseline takes reused, not rerun.
- Starting own ComfyUI on 8242 (systemd-run --user --scope MemoryMax=32G, --cache-none, unit guide-pitch-ru-comfy).
- 8 takes done (pexp60fix, pexp60fixvib, seeds 1-4; logs/sweep_takes.log, takes/*.json). ComfyUI 8242 stopped.
- harness v1.4 on 8 takes (results/harness/, logs/harness.log).
- 07:00 probes: guide_leak (probes/leak_rows.csv -> results/guide_leak.json), take pitch motion
  (results/take_pitch_motion_ru.txt), note hits vs ace_ru_cover/guides/v3b_ru_c1f_full_score_sung.mid
  (results/take_note_hits_ru.json); tables results/takes_ru.md, takes_ru_notes_leak.md, picks_ru.json.
  Medians base / pexp60fix / pexp60fixvib: kappa 0.838 / 0.732 / 0.702; note hits 0.968 / 0.954 / 0.938; recall
  0.784 / 0.770 / 0.853; skipped lines (sum) 10 / 15 / 7; in-note 5.1 / 8.2 / 9.6 c; vib 0.11 / 0.23 / 0.34;
  MFCC dist to guide 32.0 / 29.6 / 29.6.
- MP3 pairs (scripts/make_mp3_pairs.py): music_symbolic/finals/mp3_guide_pitch_ru/ru_guide_pitch_pair{1,2}_{A,B}.mp3,
  key results/mp3_pairs_key_ru.md. Removed the staged guide copies in ComfyUI/input/guide_pitch_ru (16 MB, regenerable).
  Kept the harness separation cache for the 8 takes (346 MB) for re-probing. Tests 515 pass. Report: report_takes.md.
- Label lists used for pitch_motion / take_note_hits (run from the repo root, G=exp_output/guide_pitch_ru):
  `cell=ru_acute_capA_dry_cs1.00_ns2; for s in 1 2 3 4: t=v3b_ru_c1f_full_${cell}_s$s, f=exp_output/ace_ru_cover/audio/cover/${t}_00001.flac;
  for arm in pexp60fix pexp60fixvib, s in 1-4: t=v3b_ru_c1f_${arm}_full_${cell}_s$s, f=$G/audio/cover/${t}_00001.flac`;
  pitch_motion args `t=f`, take_note_hits args `t=f=exp_output/ace_ru_cover/guides/v3b_ru_c1f_full_score_sung.mid`.
