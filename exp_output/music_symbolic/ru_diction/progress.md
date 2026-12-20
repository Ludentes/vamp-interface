# ru_diction progress (append-only)

- 2026-12-20 11:35 — Scope (from Kirill via coordinator): RU diction; lower tessitura (−5/−7/−9/−12, octave); drier mix
  and the "metallic" source; other (lower, male/alto) voices; EN as a full peer; final rebuilds from umka_v2 drafts.
- 11:40 — Harness: `--edits FILE.json` (constant DiffSinger curves per part; phoneme position offsets); phonemes.json
  now carries PhonemeIndex. Found in OpenUtau source: `vel` does nothing for DiffSinger (dummy oto, preutter 0), so
  consonant length can only be set by phoneme offsets; `voic` is unsupported by CHiAKi (use_voicing_embed false);
  `velc` drives the acoustic model's speed embedding (2^((v-100)/100)); `genc` the key-shift (formant) embedding.
- 11:40 — `scripts/music_symbolic/voice.py` (VoiceSettings: curves, unreduce, consonant_min_ms, hints, singer) wired
  into stage_vocal (pass2 phonemes without render → pass3 render with edits). Re-render of ru_s5 base is bit-exact
  vs the v1 vocal_dry.
- 11:42 — Voice survey delegated to a subagent (report: voice_survey.md).
- 11:45 — Timbre: CHiAKi dry renders have 4–8 kHz harmonic-to-inharmonic ratio ≈18 dB (ru_s5, en_s5); YuE vocal
  stems ≈1.2–1.5 dB. Our chain leaves it unchanged (18.2); Freeverb lowers it to 14 in the stem (adds noise) but
  leaves a tail only 10–13 dB under the voice 300 ms after phrase ends. The metallic/buzzy quality is in CHiAKi's
  raw output, not our EQ/de-esser/limiter.
- 11:47 — Reverb: Freeverb replaced by a seeded synthetic plate (RT60 1 s, HF decaying faster) by convolution;
  vocal stem tail −10 dB (v1) → −37 dB (plate −21 dB send) / −42 dB (−26). `--reverb freeverb` keeps v1.
- 11:49 — Transposition rule: `TESSITURA_MEDIAN` (target median, default provisional E4=64) + accompaniment fixes
  for low melodies (narrow-window voicings; arp tones that would cross a low melody note are dropped; sus-chord
  fallback keeps its 4th). Tests: tests/music_symbolic/test_voice.py; 145 pass.
- 11:50 — Transposition batch (4 songs × −3/−5/−7/−9/−12) and factor batch (tenc ±40, brec ±30, genc ±20,
  velc 70/130, consonant 120/160 voiced, 120 all, no hints, unreduce) rendering. GigaAM venv still installing.
- 12:00 — GigaAM v4 (MIT) running from /home/newub/w/gigaam/.venv2 (own deps; torch read from the ComfyUI venv via a
  .pth, nothing installed there). Natural RU speech (GigaAM example): CER 0.013 GigaAM / 0.000 Whisper, voiced 14/14.
  Whole-file calibration (lines located in a chunked transcript): ACE RU best-of-16 GigaAM CER 0.137, voiced 0.93;
  our v1 masters 0.256 (ru_s5) / 0.237 (ru_S3); v1 dry vocals 0.181 / 0.119. Whisper long-form on full mixes is
  unusable (ACE RU 0.556); per-line clips are the main metric.
- 12:10 — Transposition (per-line clips): ru_s5 GigaAM/Whisper CER 0.193/0.511 (base, median A4) → 0.126/0.256 at
  −5 (E4); voiced rate 0.76 → 0.93. Expression factors on ru_s5 at the old key: none beats base on GigaAM beyond
  noise (±0.05). Timbre: 4–8 kHz harmonicity falls with pitch (18 → 14.8 → 10.6 → 7.6 → 5.9 dB at 0/−5/−7/−9/−12;
  metric partly confounded by harmonic density) and with tension −40 (8.9 dB at the old key).
- 12:15 — Voices (ru_s5, v2 lyrics): Awata Weak mature/dark at E4 GigaAM 0.144/0.141, Whisper 0.093/0.107 (best);
  Daisuke (male, octave down) GigaAM 0.081–0.137 but Whisper 0.54–0.93; CHiAKi at E4 0.159/0.248.
- 12:20 — Mix: master diction ru_s5 GigaAM 0.348 (v1 Freeverb −13 dB) → 0.230 (plate −21 dB) ≈ 0.222 (no reverb).
  Combination batch (tenc −20/−40, +consonants 120 ms) at the new keys on the v2 drafts running.
- 13:00 — Defaults set: TESSITURA_MEDIAN 64 (E4), plate reverb −21 dB, vocal +8 LU (`VOCAL_OVER_PIANO_LU`), voice
  tension −20 (`voice.DEFAULTS`). v1 builds copied to `<song>_v1`; the four songs rebuilt from `umka_v2` drafts
  (`reproduce.sh`). ru_s5 QC first failed `master_clicks`: the three "clicks" are к/ть/т releases (present in v1 too,
  masked by reverb); QC now ignores clicks on stop/affricate releases and breath onsets (`qc.consonant_onsets`, test).
  All four pass. Built QC (Whisper turbo) master CER v1 → v2: ru_s5 0.502 → 0.24, ru_S3 0.372 → 0.16,
  en_s5 0.286 → 0.301, en_S2 0.352 → 0.231.
- 13:20 — Voice results with v2 lyrics: Awata Weak (mature) clearest in both languages (RU Whisper 0.09, EN 0.12 vs
  CHiAKi 0.25 / 0.29). Built `ru_s5_awata` and `en_s5_awata` candidates (OU_XDG_DATA = xdg-data-cand). Report
  drafted.
- 13:45 — All builds done and scored; collect.py refreshed finals/ (v2 finals, Awata voice candidates, v1 for A/B).
  Per-line master GigaAM/Whisper CER v1 → v2: ru_s5 0.348/0.511 → 0.226/0.278 (Awata 0.163/0.137); ru_S3
  0.307/0.544 → 0.144/0.304; en_s5 0.497/0.235 → 0.444/0.398 (Awata 0.108/0.096); en_S2 0.741/0.363 → 0.325/0.187.
  tests/music_symbolic 146 passed, tests/music_spec 82 passed. Scoring loops stopped. report.md and tables.md final.
