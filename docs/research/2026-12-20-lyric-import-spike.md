---
status: live
topic: music-generation
---

# Lyric-import spike: the symbolic route works, with five changes (2026-12-20)

Plan item 2 of `2026-12-20-music-studio-pipeline-design-v2.md`. Full report, numbers, licences and every file:
`exp_output/song_spec/symbolic_spike/report.md` (rerun: `exp_output/song_spec/symbolic_spike/scripts/reproduce.sh`).
Run by a subagent on CPU; input the first verse (8 bars, 51 notes, 26 words) of the staged draft `ru_S1`.

## Verdict

**Go, with changes.** Song spec → MusicXML/MIDI → OpenUtau + DiffSinger CHiAKi (guide vocal) and → Pianist
Transformer → sfizz + Salamander (piano), sharing one rubato tempo map:

| Check | Result |
|---|---|
| Cyrillic syllables on the right notes | 0 of 51 wrong; every vowel starts at its note's onset |
| Tempo map honoured | by MIDI: exact (0.0 ms) in OpenUtau; rendered vocal fits the rubato map (median 8 ms), not flat 66 bpm (191 ms) |
| Piano and vocal onsets agree | piano a constant +27 ms (sample attack); vocal − piano after that: median 13 ms, p95 40 ms (the detector's noise) |
| `<alter>0.5</alter>` | silently truncated by the importer; OpenUtau's per-note `tuning` in cents works (+50 → +49.2 cents) |

Speed on CPU: the 29 s verse renders in about 20 s (vocal), 0.6 s (piano), 5 s (Pianist Transformer).
Nobody has listened yet: `exp_output/song_spec/symbolic_spike/audio/preview_mix.wav` (local, not in git).

## What it took

- **OpenUtau has no command-line render.** A small .NET console app on OpenUtau's core library
  (`exp_output/song_spec/symbolic_spike/scripts/ou_headless/`) uses its own importers, the Russian DiffSinger
  phonemizer and the GUI's export path. It depends on internal APIs of the pinned commit (3e6360b).
- CHiAKi's terms allow commercial works, guide-vocal use with RVC conversion and use inside singing editors;
  extracting its weights is forbidden (not done). Credit "Guide Vocal: CHiAKi (DiffSinger)".

## Changes the next step needs

1. **Tempo by MIDI, not MusicXML**: OpenUtau's MusicXML import keeps one tempo per bar. MusicXML lyrics plus the
   tempo from MIDI is bit-identical to a MIDI import.
2. **Rescale Pianist Transformer's tempo map to the spec bpm**: the model ignores a slow score's tempo (66 bpm
   came back at about 125). One factor keeps the rubato shape. Its map moves on every eighth (56–80 bpm); if that
   sounds jittery, smooth it per beat or half-bar.
3. **Microtones**: read decimal `alter` ourselves and write `tuning` in cents. This is the quarter-tone route.
4. **Russian stress**: the phonemizer misreads about 3 of 26 words (Даша, Шопена, спешит). The `+` marks in our
   lyrics file are dropped by the syllable sidecar; carry them to the vocal as phoneme overrides or a user
   dictionary.
5. **Shift the piano stem by about 27 ms** when mixing.

## Next

Kirill listens to the preview (and `vocal_xml_shared.wav` against `vocal_xml_flat.wav` for the rubato). Then plan
item 3: a full verse through this chain plus fixed RVC, scored with `ab_eval.py`, gated clicks and Whisper WER,
with the stress overrides added first.
