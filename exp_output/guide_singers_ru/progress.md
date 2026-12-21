# guide_singers_ru progress

- 2026-12-21 setup: archive created. Read OpenUtau's DiffSingerRenderer: when the acoustic model has tension /
  breathiness / voicing / energy inputs, every render runs the variance model and feeds its predicted curves plus the
  user's TENC/BREC/VOIC/ENE curve as an offset (TENC +y/20, BREC +y*12/100 dB, VOIC +(y-100)*12/100 dB; clamped).
  So no new edits key is needed: the existing `curves` key already sets the offsets. Vowel typing probe
  (probes/vowel_types.py, results/vowel_types.txt): no ru/* vowel-type mismatch between the duration, pitch and
  variance dictionaries for Oktyabrina or CHiAKi (Awata: ru/x stop, ru/y semivowel, as known). CHiAKi's pitch model
  has use_note_rest false. Both use DiffSingerRussianPhonemizer with their own dsdur/dsdict-ru.yaml replacements.
- 07:32 okt_pexp60 built (6 min CPU): placement clean (0 syllable/vowel mismatches, 0 phoneme errors, 3 stress
  overrides applied). The pitch model's single speaker "embeds/pitch" triggers a harmless fallback warning.
  Gates (no harness yet): in-note 8.4 c, vibrato 8 %, within 15 c 0.976 (vowel frames 0.982), p95 10.8 c.
- 07:40 chi_pexp60 built (8 min CPU): placement clean, 3 overrides applied. Gates (no harness): in-note 15.4 c,
  vibrato 17 %, within 15 c 1.000 (vowel frames 1.000), p95 10.8 c. CHiAKi's pitch model moves more than Awata's
  at the same pexp and keeps every note centre.
- 07:49 okt_pexp100 built: in-note 15.2 c, vibrato 15 %, but within 15 c 0.865 (vowel frames 0.851, p95 27.7 c):
  fails the note gate, like Awata's pexp100. Queued okt_pexp80 to find the highest pexp that keeps notes.
- 07:57 chi_pexp100 built: in-note 18.3 c, vibrato 44 % from the model alone, but within 15 c 0.888 (vowel frames
  0.906): fails the note gate. CHiAKi arms use pexp 60 (1.000 within 15 c).
- 08:08 okt_pexp80 built: in-note 14.2 c, vibrato 18 %, within 15 c 0.935 (vowel frames 0.929): fails. Oktyabrina
  arms use pexp 60 (0.976). Running CHiAKi A (pexp60 + vibrato) and B (A + tension -20, breathiness +25).
- 08:2x CHiAKi A (chi_pexp60vib: 91 of 194 notes given vibrato, same add_vibrato.py seed 0 as the Awata arm) and
  B (chi_pexp60vib_var: same USTX, tenc -20, brec +25) rendered (8-9 min each, machine load ~25). Oktyabrina A/B
  rendering; harness gates started for base, Awata pexp60fixvib (re-scored on CPU here), CHiAKi A and B.
- 08:33 Oktyabrina A (okt_pexp60vib) and B (okt_pexp60vib_var: tenc -20, voic 85) rendered. Listening clips of the
  first verse (0-32.8 s of each full guide, up to the breath before the first chorus) written to listen/guide_a..e.mp3
  (320k, metadata stripped, order shuffled with seed 20261221; key in results/listen_key.md).
- 09:3x harness (CPU): base 0.892 / Awata pexp60fixvib 0.833 GigaAM recall (same as the earlier GPU scoring).
  CHiAKi A: recall 0.843, Whisper 0.520, kappa 0.648, one line ("умка я здесь", line 21) skipped, metallic_buzz
  10.3 dB (> 8, the known CHiAKi buzz; Awata 4.9), clicks 0 (Awata 8, base 17).
- 09:5x Oktyabrina A: in-note 11.6 c, vibrato 44 %, within 15 c 0.965 (vowel frames 0.988), GigaAM recall 0.882
  (base 0.892, Awata 0.833), Whisper 0.696, kappa 0.754, ring 7.4 dB, buzz 7.4, clicks 0: every harness check
  passes (the first guide here without the clicks failure). Waiting for both B arms.
- 10:0x CHiAKi B (tenc -20, brec +25): buzz 10.3 -> 8.2 dB (still over 8), GigaAM recall 0.843 (same), Whisper
  0.618, kappa 0.634, line 21 still skipped, clicks 4. In-note 19.5 c vs 15.0 on the same pitch line: the
  breathier render moves pYIN's f0 estimate, not the score.
- 10:3x Oktyabrina B (tenc -20, voic 85): GigaAM recall 0.931, Whisper 0.951, cer 0.017, kappa 0.755, buzz 6.4,
  clicks 2, every check passes; pitch gates 12.0 c / 46 % / 0.959. Report written (report.md, results/gate_table.md).
- 10:4x Docs: docs/research/2026-12-21-guide-singers-ru.md, topic index and backlog updated. No tracked code
  changed (no Program.cs / voice.py change was needed); tests 515 passed. Committed (see report).
