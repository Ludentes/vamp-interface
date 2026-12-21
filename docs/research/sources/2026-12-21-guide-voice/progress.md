# Guide-voice research progress (2026-12-21)

- Read: exp_output/ace_en_cover/report.md copy check; ace_cover_control docstring; ou_headless/Program.cs; OpenUtau src (RealTimePitchGenerationService, NoteBatchEdits.LoadRenderedPitch, UNote.UVibrato, NotePresets).
- FINDING (local, code-level): our guide renders never run Awata's DiffSinger pitch model. Awata_Weak_DS_v3 ships dspitch/pitch.onnx (use_expr: true), but OpenUtau runs it only via "Load rendered pitch" (batch edit / RealTimePitchMode, default Off). All 194 notes of builds/v3b_en_r1f/openutau/vocal.ustx have vibrato length 0 and default portamento (-40..+40 ticks); PITD curve is declared but empty. So the stepwise, vibrato-free line is our harness default, not the voicebank.
- FINDING: Awata acoustic dsconfig has use_tension/breathiness/energy/voicing_embed all false -> tenc/brec curves are no-ops for Awata.
- Scope additions from coordinator: studio chain section; better guide singer section.
- Probe written: probe/pitch_motion.py (CPU pyin in-note pitch motion baseline), running.
- Probe result (probe/pitch_motion_baseline.txt): in-note pitch std median, cents / share of held notes with vibrato-band dominance:
  Awata dry guide 1.4 / 0.00; ACE plain takes 13.1-16.8 / 0.38-0.41; ACE K=2 cover take 4.4 / 0.16. ACE copies the flat line.
- Sources saved (fetch-log.jsonl): Seed-VC (archived, GPL-3.0), DiffSinger, OpenUtau, RVC, so-vits-svc (archived), DDSP-SVC, SoulX-Singer (Apache-2.0), YingMusic-Singer (CC-BY-NC weights), Vevo1.5 (CC-BY-NC-ND), NNSVS (stale 2023), ENUNU, Saitou 2007/2009, ACE-Step 1.5 paper, SOS/iZotope/Sonarworks vocal chain, Dreamtonics trial + Linux forum.
- Local voicebanks: Awata/Chiaki/Daisuke/Oktyabrina all ship a pitch model (use_expr). Awata has no variance model (no breathiness/tension); Oktyabrina/Daisuke have tension+voicing.
- Next: write report.md.
- report.md written (all three scopes: guide post-processing, studio chain, better guide singer).
