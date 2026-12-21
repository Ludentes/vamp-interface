# guide_singers_ru/ace progress

ACE covers of v3b_ru_c1f from Oktyabrina B (okt_pexp60vib_var), Oktyabrina A (okt_pexp60vib) and Awata
pexp60fixvib, K=2 and K=3, cs 1.0, capA_dry, acute lyrics, seeds 1-4. Oktyabrina is a private test only.

- 2026-12-21 setup: archive ace/ created; driver = guide_pitch_ru run_cover.py with port 8245 and input subfolder
  guide_singers_ru_ace only (scripts/run_cover.py); harness/probes copied from spike_no_voice (REPO depth only).
  probes/workflow_check.py -> results/workflow_check.txt: REUSE OK. The driver's Awata workflow at K=2 equals the
  stored guide_pitch_ru takes and at K=3 the stored spike_no_voice A0K3 takes except guide staging subfolder (same
  file), output prefix and AAS path; lyrics identical; guide FLAC older than the takes. Oktyabrina workflows differ
  from Awata's only in node 10 (guide audio). All score MIDIs md5 b4a6b1a3... So the 8 Awata takes are reused.
- Takes: scripts/sweep.sh on own ComfyUI (port 8245, systemd-run MemoryMax=32G, --cache-none, unit
  guide-singers-ru-ace-comfy): 16 takes OKB_K2/K3, OKA_K2/K3 x seeds 1-4, all success, ~5 s each. ComfyUI stopped.
- Harness v1.4 (scripts/score.py 'OK*'): 16 JSONs in results/harness; Awata harness JSONs reused from guide_pitch_ru / spike_no_voice.
- Measures (scripts/measure.sh): guide leak vs Awata guide and vs own guide, pitch motion, note hits for 24 takes.
  scripts/summarize.py -> results/arms_table.md. Awata rows reproduce the spike's A0 / A0K3 rows exactly.
  K=3 beats K=2 for all three guides on hits, recall, kappa and skipped lines (best_k.json: K=3 for AW, OKB, OKA).
  OKB_K3: hits 0.997, kappa 0.841 (best) but recall 0.809, skipped 5,1,3,4. OKA_K3: hits 0.984, kappa 0.800,
  recall 0.927, skipped 2,0,1,0, ring 9.8, 4/4 gate: best overall. AW_K3: 0.984 / 0.794 / 0.917 / 1,1,1,1 / 11.3.
- probes/skipped_lines.py: OKB loses the bridge (lines 16-19) in 4/4 K=2 and 3/4 K=3 takes (s2 partly); OKA_K3
  keeps it. Guide harness: both Okt guides sing the bridge (coverage 1/0.75/1/1). probes/bridge_energy.py: OKB
  takes' separated vocal falls in the bridge (-0.7..-10.6 dB vs verse 2; Awata takes +1..+5); both Okt guides have
  bridge = verse level (Awata guide +3 dB), so guide level alone does not explain why B drops it and A does not.
- Listening set (scripts/make_listening.py): OKB_K3 vs AW_K3, 8 trials (seeds 1-4 x P1 3-43 s / P2 54-94 s),
  -18 LUFS, 320k, metadata stripped -> exp_output/music_symbolic/finals/mp3_guide_singers_ru/ (+ answers.md);
  key results/listen_key.{md,json}. The excerpts do not reach the bridge (106-132 s), where B fails.
