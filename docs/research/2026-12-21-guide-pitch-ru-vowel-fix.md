---
status: live
topic: music-generation
---

# Russian guides with the DiffSinger pitch model: the vowel-type fix

Archive: `exp_output/guide_pitch_ru/` (report.md, progress.md, scripts, probes, results, logs; audio git-ignored).
Commits: edb2e6a, 197ae2b (code), 1279cba (backlog).

## Question

The English pitch-model run (P1) left Russian guides 3–6 semitones off on multi-note words (69–79 % of notes
within 15 cents). Why, and can the Russian guide carry natural pitch movement without wrong notes?

## Cause

Not OpenUtau dropping empty "+" notes, as first thought: `DiffSingerUtils.NotesForPitch` keeps extender notes.
Awata Weak v3's pitch-model dictionary (`dspitch/dsdict.yaml`, loaded by `DsPitch.LoadG2p`) types `ru/x` (the
reduced vowel) as `stop` and `ru/y` (ы) as `semivowel`; the Russian duration dictionary types both as vowels. A note
whose only vowel is `ru/x` is read as a rest, its "+" notes follow, and the pitch model takes a neighbour's pitch.
Probe `probes/note_rest_probe.py` on P1's RU pexp100 guide: the rule marks 30 notes as rests; all 30 are off the
score and they are 29 of the 30 notes more than 50 cents off. Affected words: втемноте, приду, всегда, темно,
прилетит, мигнула. English has no such mismatch (21/22 and 22/22 "+" notes within 15 cents).

## Fix

Opt-in edits key `pitch_vowels` (with `load_rendered_pitch`) in the headless OpenUtau driver: the pitch predictor's
dictionary is rebuilt with the listed symbols typed as vowels; the voicebank files are untouched; mismatches throw.
`VoiceSettings.pitch_vowels` is validated at load time. Default RU and EN renders are byte-identical to production
(sha256). Phonemes are byte-identical, so diction does not change. Retyping on P1's render alone: notes within 15 c
0.712 → 0.829, p95 error 337 → 21 cents.

Config: `{"singer": "Awata Weak v3", "note_exp": {"clr": 4}, "curves": {"pexp": 60}, "load_rendered_pitch": true,
"pitch_vowels": ["ru/x", "ru/y"]}`.

## Guide gates (v3b_ru_c1f)

| arm | in-note cents | held with vibrato | notes within 15 c | GigaAM recall |
|---|---|---|---|---|
| baseline | 2.9 | 0 % | 1.000 | 0.892 |
| pexp100 | 20.5 | 8 % | 0.835 | 0.863 |
| pexp60 | 10.7 | 2 % | 0.947 | 0.902 |
| pexp100 + vibrato | 20.5 | 31 % | 0.841 | 0.902 |
| pexp60 + vibrato | 11.5 | 39 % | 0.947 | 0.833 |

No arm passes every gate, so no ACE takes were run. Remaining misses are 15–30 cents on short notes. On vowel frames
only, pexp60 reaches 0.976 (three of its nine misses are "всегда" windows with no vowel); pexp100 stays at 0.86, so
its deviations are real. Recall moves 0.07 between two arms with identical phonemes and pitch: ASR noise is as large
as the margins. Every guide, the baseline included, fails only the provisional clicks check.

## Open

- Gate the note check on vowel frames (`probes/note_fidelity_vowels.py`) or keep it; try pexp 70–80 with vibrato.
- Run the ACE takes on the best arm: `scripts/sweep_takes.sh ARM` (port 8242), `score.py`, `summarize_takes.py`.
- Listening clips of the three test phrases for every arm: `exp_output/guide_pitch_ru/guides/listen/`.
- Report the `ru/x`, `ru/y` typing to the voicebank's author.
