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

No arm passes every guide gate; ACE takes were run later on both pexp 60 arms (below). Remaining misses are 15–30 cents on short notes. On vowel frames
only, pexp60 reaches 0.976 (three of its nine misses are "всегда" windows with no vowel); pexp100 stays at 0.86, so
its deviations are real. Recall moves 0.07 between two arms with identical phonemes and pitch: ASR noise is as large
as the margins. Every guide, the baseline included, fails only the provisional clicks check.

## ACE takes (K=2, cs 1.0, capA_dry, acute lyrics, seeds 1–4, baseline takes reused on the same seeds)

| Arm | In-note / vibrato | Kappa | Note hits | Recall | Skipped lines | Ring dB | MFCC distance to guide voice |
|---|---|---|---|---|---|---|---|
| Baseline | 5.1 c / 11 % | 0.838 | 0.968 | 0.784 | 10 | 12.1 | 32.0 |
| pexp 60 | 8.2 c / 23 % | 0.732 | 0.954 | 0.770 | 15 | 10.4 | 29.6 |
| pexp 60 + vibrato | 9.6 c / 34 % | 0.702 | 0.938 | 0.853 | 7 | 10.6 | 29.6 |

pexp 60 + vibrato is at least as good as the baseline on words, skipped lines and ringing and carries pitch motion
into ACE; it loses 3 points of note hits and 0.14 kappa (the guides themselves lose 0.06 kappa with every note on
pitch, so part of it is the metric). pexp 60 alone is worse than the baseline. Blind pairs (vs baseline, seed 4):
`exp_output/music_symbolic/finals/mp3_guide_pitch_ru/ru_guide_pitch_pair{1,2}_{A,B}.mp3`; key and details in
`exp_output/guide_pitch_ru/report_takes.md`.

## Open

- Listening verdict on the two RU pairs decides adoption of pexp 60 + vibrato.
- Gate the note check on vowel frames (`probes/note_fidelity_vowels.py`) or keep it; try pexp 70–80 with vibrato.
- Listening clips of the three test phrases for every arm: `exp_output/guide_pitch_ru/guides/listen/`.
- Report the `ru/x`, `ru/y` typing to the voicebank's author.

## Listening verdict on the RU takes (Kirill, 2026-12-21)

Blind pairs in `finals/mp3_guide_pitch_ru/` (key `exp_output/guide_pitch_ru/results/mp3_pairs_key_ru.md`), seed 4:

- Baseline (side A of both pairs): very synthetic.
- pexp60fix: "ok-ish, I'd still hope for better".
- pexp60fixvib: decent.

Adopted for RU guides: pexp60fixvib (also the provisional choice in the electro-swing run). As in English, more motion
sounds better, but RU pexp 100 still moves notes after the vowel fix (0.84 within 15 c), so the next lever is motion
that keeps note centres: see backlog *More natural motion for Russian guides*.
