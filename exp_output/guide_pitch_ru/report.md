# guide_pitch_ru: Russian guides with Awata's DiffSinger pitch model

## Outcome

- The RU pitch errors are fixed at their cause, opt-in, with diction untouched: commits edb2e6a and 197ae2b add the
  edits key / voice setting `pitch_vowels` (`{"load_rendered_pitch": true, "pitch_vowels": ["ru/x", "ru/y"]}`).
  Rest-note errors 30 -> 0; notes off by more than 50 cents 30 -> 0-3; p95 |dev| 337 -> 13-30 cents. Phonemes
  byte-identical to the production build; default RU and EN renders byte-identical.
- No RU arm passes every guide gate, so no ACE takes were run (the brief: takes only for passing arms). Closest:
  pexp 60 + vibrato passes movement (11.5 c) and vibrato (39 %) and misses the note gate by one note (0.947 vs 0.95;
  0.976 on vowel frames), but its GigaAM recall came out 0.833 vs 0.892 baseline; plain pexp 60 passes recall (0.902)
  and movement but has no vibrato (2 %). pexp 100 has real 20-30 cent deviations on short notes (0.84).

## Cause confirmed (it is not the one P1 stated)

P1 wrote that OpenUtau drops "+" notes without phonemes from the pitch timeline. It does not:
`DiffSingerUtils.NotesForPitch` keeps extender notes (`extends >= 0`), so every "+" note's pitch reaches the model.

The real cause is the voicebank's pitch-model dictionary. `DsPitch.LoadG2p` loads `dspitch/dsdict.yaml`, which types
`ru/x` (the reduced vowel) as `stop` and `ru/y` (ы) as `semivowel`; the RU duration dictionary
(`dsdur/dsdict-ru.yaml`) types both as vowels. In `PaddedNoteTimeline` a non-"+" note with no vowel in its span is a
rest, its "+" extenders copy that, and rest notes get a neighbour's `note_midi`. Words whose first note holds only
`ru/x` ("втемноте", "приду", "всегда", "темно", "прилетит", "мигнула") were therefore sung on the neighbours' pitches.

Evidence (probes/note_rest_probe.py, results/note_rest_probe_ru.txt): in P1's RU pexp100 guide the rule marks 30
sung notes rest; all 30 are off-score, and they are 29 of the 30 notes off by more than 50 cents (pexp60: 30/30,
27/27). With `ru/x`, `ru/y` typed as vowels the rule marks none. Direct test (probes/direct_fix_probe.sh): P1's vocal
pass re-rendered with the retyping: within 15 c 0.712 -> 0.829, p95 337 -> 21 c, notes > 50 c off 30 -> 2.

EN melismas: no EN vowel-type mismatch between the pitch and EN duration dictionaries; EN "+" notes within 15 c on
21/22 (pexp100) and 22/22 (pexp60) (probes/en_melisma_check.py). Genuine melismas are fine in either language.

## Approach and why

Neither proposed fix would have worked: a two-pass pitch-only project with a syllable per note, or per-note syllables
in the real USTX, still puts `ru/x`/`ru/y` vowels on notes, and the pitch model still reads them as consonants. The
fix is the vowel typing of the pitch model's dictionary, applied only to the pitch model:

- `Program.cs`: with `load_rendered_pitch`, an edits key `pitch_vowels` rebuilds the pitch predictor's dictionary the
  way `LoadG2p` does, with the listed symbols typed as vowels, and puts it into the singer's `DsPitch` (reflection:
  `DiffSingerSinger` is internal, `DsPitch.g2p` private; mismatches throw). The phonemizer and the acoustic model
  never see it, so phonemes, timing, stress marks and diction are unchanged (phonemes.json byte-identical).
- `voice.py`: `VoiceSettings.pitch_vowels` (default empty; written to the edits and build log only when set; refused
  without `load_rendered_pitch` or when not a list of symbols).
- No voicebank file is changed, so P1's runs and the default path are unaffected.
- Reviewed by a subagent (logs/code_review_edb2e6a.md): no blocking bugs; follow-ups folded into 197ae2b.

## Guide gates (v3b_ru_c1f; gates: in-note 8-20 c, vibrato 25-45 %, >= 95 % notes within 15 c, recall >= baseline)

| arm | in-note cents | held notes with vibrato | within 15 c (all / vowel frames) | p95 dev c | GigaAM recall / cer | verdict |
|---|---|---|---|---|---|---|
| base (production) | 2.9 | 0 % | 1.000 / 1.000 | 9 | 0.892 / 0.038 | reference |
| P1 pexp100 (unfixed, P1) | 19.2 | 5 % | 0.712 / - | 337 | - | fail |
| pexp100fix | 20.5 | 8 % | 0.835 / 0.861 | 29 | 0.863 / 0.038 | fail (vib, notes, recall) |
| pexp60fix | 10.7 | 2 % | 0.947 / 0.976 | 15 | 0.902 / 0.036 | fail (vib; notes by 1) |
| pexp100fixvib | 20.5 | 31 % | 0.841 / 0.855 | 30 | 0.902 / 0.034 | fail (notes; movement by 0.5) |
| pexp60fixvib (extra arm) | 11.5 | 39 % | 0.947 / 0.976 | 14 | 0.833 / 0.048 | fail (notes by 1, recall) |

All guides, baseline included, fail only the harness's provisional "clicks" check; no skipped lines. Sources:
results/guide_pitch_motion_*.txt, note_fidelity_*.txt, note_fidelity_vowels_ru.txt, guide_harness_summary.txt.
The pitch model is a diffusion sample; P1 saw run-to-run spread (EN pexp100 8-14 % vibrato), and pexp60fix vs
pexp60fixvib (same phonemes and pitch line) differ by 0.07 recall, so the recall gate is about as noisy as the
margins here. pexp100 misses are not only measurement: 0.86 even on vowel frames. 3 of the 9 pexp60 misses are
"всегда" notes whose measurement window holds no vowel (reduced x 110 ms, then g d).

Listening: I cannot listen. Excerpts for the 3 phrases ("но втемноте горит экран", "огонёк втемноте до утра",
"позови я приду как всегда"; approximate spans 21.8-26.4, 40.4-45.6, 53.2-58.6 s) for every arm plus base and P1's
unfixed pexp100 are in guides/listen/phrase{1,2,3}_<arm>.flac. Per-note deviations on them
(results/listen_phrases_pitch.txt): unfixed up to 549 c; fixed pexp60 arms at most 31 c; pexp100 arms 21-29 c except
"всегда" (-91 / -71 c, consonant-only window).

## ACE takes

Not run: no arm passed the guide gates, and P1's ComfyUI (port 8241) was up throughout. Ready to run:
`bash exp_output/guide_pitch_ru/scripts/sweep_takes.sh ARM` (ComfyUI on 8242 under systemd-run MemoryMax=32G,
--cache-none, output dir exp_output/guide_pitch_ru/audio), then `scripts/score.py 'v3b_ru_c1f_ARM_*'` and
`scripts/summarize_takes.py ru ARM` (baseline rows from ace_ru_cover harness JSONs). No MP3s were written.

## Default renders unchanged

results/default_identity.txt: the production vocal pass of v3b_ru_c1f and v3b_en_r1f re-rendered with the new harness:
vocal WAV sha256 identical (a40a6828..., 787dc755...); USTX identical apart from random GUIDs. Tests: 515 pass.

## Reproduce

```
G=exp_output/guide_pitch_ru
python3 $G/probes/note_rest_probe.py exp_output/guide_pitch_p1/builds/v3b_ru_c1f_pexp100 \
  exp_output/guide_pitch_p1/results/note_fidelity_pexp100_pexp60.json v3b_ru_c1f_pexp100      # cause
bash $G/probes/default_identity.sh /home/newub/w/openutau/harness-artifacts-symbolic/bin/OuHeadless/release/OuHeadless.dll v3b_ru_c1f
bash $G/scripts/build_arm.sh v3b_ru_c1f pexp60fix $G/scripts/cfg_pexp60fix.json             # arm (CPU, ~7 min)
bash $G/scripts/build_vib_arm.sh v3b_ru_c1f pexp60fix                                        # + vibrato
bash $G/scripts/guide_gates.sh pexp100fix pexp60fix pexp100fixvib pexp60fixvib                # gates
```
Voice config: `{"singer": "Awata Weak v3", "note_exp": {"clr": 4}, "curves": {"pexp": 60}, "load_rendered_pitch": true,
"pitch_vowels": ["ru/x", "ru/y"]}`.

## What failed

- P1's cause (dropped "+" notes) was wrong; both of the brief's preferred fixes would not have changed the outcome.
- The first guide-harness launch stalled downloading torch; relaunched once P1's run had filled the uv cache.

## Open points

- An arm that passes every gate: pexp 70-80 with vibrato, or another pitch sample of pexp 60 + vibrato (sampling
  until a gate passes is selection; better to measure the spread over 3-4 samples first).
- The note gate counts consonant-only windows ("всегда"); a vowel-frame variant (probes/note_fidelity_vowels.py) may
  be the fairer gate. That is the user's decision, not changed here.
- Recall on guides moves ~0.07 between near-identical renders; a recall gate on one guide render is noisy.
- Report the dictionary bug to the voicebank author (dspitch/dsdict.yaml ru/x, ru/y types).
- Shared harness DLL (harness-artifacts-symbolic) was rebuilt by the pipeline with the new Program.cs.
