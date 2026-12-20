# Review progress
- 2026-12-20T12:58:16-06:00 started; read all modules
- 13:02 code changed under review (room time-resolved, reverb_late gate, VERSION 1.2); snapshot of reviewed code in review/snapshot/ (md5s in findings)
- confirmed in scratch: transposition histogram bin-edge bug (2 cents flat -> transpose -1, transp acc 0); DTW inflates shuffled melody to 0.50-0.70 pitch_acc (gate 0.60); room tail_db drifts with song position (hop 220 vs 220.5 samples)
- 13:10 probes p01-p13 written in review/probes/; 12 fail as intended (bugs), p06 alt-substitution case passes (kept as guard); original suite 20/20 still passes
- MIDI tempo-map parsing cross-checked vs mido playback on en_s5/vocal.mid: max diff 1.4e-14 s (no bug)
- nested uv env leak confirmed (child sees harness scipy/mido)
- 13:20 findings.md written; scratch scripts archived in probes/scratch/
