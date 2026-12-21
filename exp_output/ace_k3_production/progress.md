# ace_k3_production progress

Question: should the ACE-Step cover production cell move from K=2 to K=3 (`--noise-start 3`) for the main Umka songs?
Kirill approved this GPU run (2026-12-21). Own ComfyUI on port 8246 (systemd-run MemoryMax=32G, --cache-none).

## Setup (2026-12-21)

- Songs and guides (adopted guides):
  - RU: `v3b_ru_c1f`, Awata `pexp60fixvib` guide (`exp_output/guide_pitch_ru/guides/v3b_ru_c1f_pexp60fixvib_full.json`),
    acute lyrics `umka.v3b.ru.txt`.
  - EN: `v3b_en_r1f`, Awata `pexp100vib` guide (`exp_output/guide_pitch_p1/guides/v3b_en_r1f_pexp100vib_full.json`),
    plain lyrics `umka.v3b.en.txt`. This is the only EN song with the adopted pexp100 + vibrato guide and the song the
    EN guide-pitch doc names; note that `2026-12-21-ace-en-cover-noised-start.md` called it the "alt" song and
    `v3_en_c1f_t67` (v3 lyrics, G4, no pexp guide) the "main" one. v3b lyrics are current, so v3b_en_r1f is used.
- Cell: cs 1.0, capA_dry, seeds 1-8, K=2 vs K=3, ACE-Step 1.5 turbo, harness v1.4 (unchanged since d84534ff).
- Reused (probes/workflow_check.py -> results/workflow_check.txt, REUSE OK): RU K=2 s1-4 (guide_pitch_ru), RU K=3 s1-4
  (spike_no_voice A0K3), EN K=2 s1-4 (guide_pitch_p1). The guide_pitch_ru staged guide copy was cleaned up; the guide
  file's mtime (05:48) is before those takes (06:39) and the driver copies the current source, so it is the same file.
- New: RU K=2 s5-8, RU K=3 s5-8, EN K=2 s5-8, EN K=3 s1-8 (24 takes).

## Pre-registered decision rule (written before any new take or EN K=3 number exists)

Already seen before writing: RU K=2 vs K=3 on seeds 1-4 (spike_no_voice / guide_singers_ru: K=3 better on hits,
recall, skipped), EN K=2 s1-4. Not seen: RU s5-8 at either K, any EN K=3 take.

Per song, paired by seed over the 8 seeds (d = K3 - K2 on the same seed). K=3 **passes** for a song if all hold:

1. Note hits: median of K3 >= median of K2 - 0.01, and d(hits) >= -0.02 in at least 5 of 8 seeds.
2. Word recall (harness, GigaAM for RU, Whisper for EN): median of K3 >= median of K2 - 0.02, and d(recall) >= -0.03 in
   at least 5 of 8 seeds.
3. Skipped lines: total over 8 seeds K3 < K2; if K2's total is <= 2, K3's total <= K2's total + 1 counts as not worse
   (cannot be fewer than ~0).
4. Guards: K3 median metallic_ringing < 12 dB (validated gate); takes failing any validated ("gate" tier) check: K3 <=
   K2 + 1; clicks failures K3 <= K2 + 1.

Reported, not gated: kappa (DTW kappa reads in-note motion as error on humanised guides), in-note cents / vibrato,
distance to the guide voice, metallic_buzz (provisional; examined separately), start_level.

Accompaniment copying flag (per song): K3 copies more of the guide's synthetic accompaniment if d(acc_sim) > 0 in at
least 7 of 8 seeds (sign test, one-sided p = 0.035). Magnitude reported next to K2's seed-to-seed spread.

Decision:
- **K=3 wins** (MP3 set of top picks in `finals/mp3_k3/`): K=3 passes for both songs and neither song raises the
  accompaniment flag.
- **Close / mixed** (8-trial blind A/B set, needs listening): K=3 passes for at least one song but not both, or passes
  and raises the accompaniment flag (better by the measures, but copies more guide texture: only the ear can say whether
  that matters).
- **K=2 stays**: K=3 passes for neither song.

metallic_buzz: compare hf_hnr_db K2 vs K3 on the same seeds; check the separated-vocal 4-8 kHz spectra of a couple of
takes (K2 vs K3, same seed) and of the guide vocal and a reference to see whether the excess harmonicity is in the
voice or the detector reading leakage. It cannot change the decision unless it is shown to be a real, K3-specific
regression; then the outcome is at most "mixed".

## Log

- 2026-12-21: archive set up, driver copied (port 8246, own input subfolder), reuse check OK, rule written.
- 2026-12-21: 20 new takes made (EN_K3 s1-8, EN_K2 s5-8, RU_K2 s5-8, RU_K3 s5-8), 5-12 s each on the 5090; scripts/sweep.sh, logs/sweep.log. ComfyUI 8246 stopped.
- 2026-12-21: harness v1.4 on the 20 new takes (scripts/score.py; reused takes keep their archives' harness JSONs);
  measure.sh (guide leak, pitch motion; note hits from an identical parallel run, the duplicate stopped).
- 2026-12-21: summarize.py applied the rule mechanically -> **K=2 stays** (RU fails the clicks guard 2 vs 0 takes;
  EN fails skipped lines 5 vs 4, seed 3 misheard hook x4). K=3 better on hits (8/8 seeds both songs), recall, kappa;
  acc flag raised in both songs. results/k_table.md, results/decision.json, results/skipped_lines.md.
- 2026-12-21: buzz check (scripts/buzz.sh, results/buzz_spectra.*, results/buzz_paired.txt): K=3 +0.3-0.4 dB hf_hnr
  (7/8 seeds each), darker HF (8/8), deeper interharmonic troughs, no narrow peaks; guides and plain ACE lower; harness
  f0 jitter up to 0.26 dB. acc_sim reference for plain ACE: results/guide_leak_ref.json.
- 2026-12-21: blind A/B set built after the verdict (narrow failures + acc flag): finals/mp3_k3_ab/ (8 trials, 4 RU +
  4 EN, -18 LUFS), key results/listen_key.md, scorer scripts/score_listening.py. report.md written.
