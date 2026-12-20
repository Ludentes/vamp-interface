# Review: 33f720f, symbolic build v2 defaults

Scope: `git show 33f720f -- scripts/music_symbolic tests/music_symbolic` (score.py, accomp.py, stages_audio.py,
voice.py, ou_headless/Program.cs, build.py, qc.py, collect.py, stress.py). Reviewed 2026-12-20. No code under
review was edited.

Suites: `tests/music_symbolic` 146 passed; `tests/music_spec` 82 passed.

Reproductions: `exp_output/music_symbolic/review/repro_v2_defaults.py`. Each test asserts the behaviour the change
claims or should have, so a failing test is a finding. All 9 tests fail today.

## Findings, ranked

### High: the master click gate can no longer fail on clicks that land after a stop or breath (qc.py:166-180, 309)

The gate now counts only clicks that are "unexplained". A click is excused when any start of a k/g/t/d/p/b/c/ch/ts/tS/jh
phoneme, a palatal `…j` form of one, or an AP phoneme falls in `[t-150 ms, t+30 ms]`. Nothing limits how many
clicks can be excused this way.

- **It decided this release.** The v2 masters have 3, 6, 8, 3 and 7 gated clicks (ru_s5, en_s5, ru_S3, en_S2,
  ru_s5_awata). Under the old gate (at most 2) all five would fail. The v1 masters had 0. After excusal, at most 2
  remain, so all of them pass. `qc_summary` still shows the raw `clicks_master` count, but `pass` hides it.
- **How much it covers.** The excusal windows cover 14–21% of the sung span (ru_s5 21%, en_s5 16%, ru_S3 17%,
  en_S2 14%, ru_s5_awata 18%). A real click at a random sung moment is excused about one time in five.
- **Where real glitches occur.** DiffSinger and vocoder pops at phoneme boundaries fall exactly on these windows:
  stop releases and AP or breath edges. A render that pops on every т passes. In `test_excusal_is_bounded`, ten
  clicks each 100 ms after a т give 0 unexplained clicks.
- **Breath onsets are not sharp releases.** Excusing AP onsets is not supported by the stated rationale.
- **The phoneme set is CHiAKi-only.** Awata Weak, a voice candidate built in this same commit, spells palatal stops
  `ru/ty`, `ru/ky`, `ru/py` and `ru/by`. `onset_phoneme` matches only the `…j` forms (`test_excusal_knows_other_singers_palatal_stops`).
  For other singers the gate is therefore inconsistent: stricter in some places, and it still excuses their `ru/t`.
- **What the data supports.** On these builds the excused clicks do sit 37–190 ms after a stop start, just before
  the next vowel. So the clicks this commit excused are plausibly consonant bursts. The problem is the unbounded
  rule, not today's verdicts.

Suggested fix:
- Cap the excused clicks, either at a fixed number or per minute, and gate on that count too.
- Match the release, not the closure start: the click should fall within about ±25 ms of the following phoneme's
  start.
- Drop AP from the set.
- Derive the stop set from the singer's dsdict, or normalise the `y`/`j` palatal suffixes.
- Keep the old `in_signal` count as an advisory number in the gate output.

### Medium: resuming a build recomputes the key with today's default (build.py:73-80; not caught by any test)

`Ctx.song` rebuilds the song from the current CLI args. It never checks the transposition that the score stage
logged. The default changed from the smallest shift to a target median, so resuming any build made under the old
rule changes its key. This includes the kept `*_v1` dirs and anything built with `--tessitura none`. It happens
with `--from vocal|piano|mix|qc` whenever `--tessitura none` is not passed again.

Concrete case: `build … yue2/ru_s5.abc --out ru_s5_v1 --from vocal`.
- The vocal is re-rendered at −12 (`test_resumed_build_keeps_the_scored_key`: −12 vs the logged −7).
- `midi/piano_score.mid` stays at −7, so voice and piano end up a fourth apart.
- With `--from qc`, `pitch_check` and `sync` compare against the wrong notes.

Fix: store the resolved `semis` in `score.json`, and on resume either reuse it or raise when it disagrees.

### Medium: `--voice-config {}` does not restore the pre-study render (voice.py:122-130; reproduce.sh:15-17)

`reproduce.sh` says to rebuild v1 "with … an empty `--voice-config` ({})". `load_settings` starts from
`DEFAULTS[lang]`, which is `{"curves": {"tenc": -20}}`, and an empty file changes nothing. The "v1" rebuild is
therefore still sung at tension −20 (`test_empty_voice_config_restores_pre_study_render`). To actually get the
pre-study render you need `{"curves": {}}`.

Fix: either make an explicit empty file mean "no defaults", or correct the instructions.

Related: `dict(DEFAULTS[lang])` is a shallow copy. The returned `VoiceSettings.curves` is the same dict object as
`DEFAULTS[lang]["curves"]`, so mutating one setting leaks into later builds in the same process (low severity).

### Medium-low: `--tessitura none` does not reproduce the v1 accompaniment (accomp.py:105-128, 166-168)

The voicing ladder changes behaviour at the old keys too. The first attempt now uses
`hi = min(top_limit, LH_CEIL)` whenever that is at least lo+4. v1 always widened the window to lo+9. Measured at the
v1 keys (`tessitura=None`) against the parent commit's `accomp.left_hand`, the left hand differs:
- yue2/ru_s5: 230 notes;
- en_s5: 28;
- ru_S3: 68;
- en_S2: 68.

This is `test_v1_rule_reproduces_v1_left_hand`. The commit and the report present `--tessitura none --reverb freeverb`
(plus 6 LU) as restoring v1, but the piano part is not v1.

To keep a true v1 path, either gate the ladder on a flag or try the old window first when it already clears the
melody.

### Low: the left-hand "not below melody" rule can no longer fail for arpeggio tones (accomp.py:166-168 vs check_rules 251-253)

`left_hand` now drops any arpeggio tone with `p > min(sounding) - MELODY_GAP`. That is the exact predicate that
`check_rules` counts as `accomp_not_below_melody`. Both the `stage_score` guard and `test_accompaniment_rules`
therefore pass by construction for left-hand arpeggios. If the voicing ladder fails, tones disappear silently
instead of raising.

Measured on the v2 drafts: 0–2 arpeggio tones are dropped per song (the raw slot count is 7–9, but 7 of those are the final
chord's slots, which carry the `final` role, not `arp`), and no non-final chord span is left without an arpeggio. So nothing is audibly wrong today.

Fix: log the count of dropped tones, and fail the build or a test above a small threshold.

### Low: phoneme dump note index resets per part, offsets index the flattened notes (Program.cs:208-210 vs 113-115)

The phoneme dump writes `index = i++` with `i = 0` per voice part. `ApplyEdits` resolves
`offsets[].note` against `parts.SelectMany(p => p.notes)`. In a MIDI with two or more voice parts, the offsets from
`voice.consonant_offsets` land on notes in part 1. Today there is one part, and offsets are off by default
(`consonant_min_ms = 0`).

Within one part the mapping is correct. `PhonemeIndex` is the key that OpenUtau's `DocValidationPipeline` matches
overrides on, and `offset` is in ticks.

### Low: "umka" in the EN lexicon uses AH1, which is /ʌ/ (stress.py:29-30)

Russian «Умка» has /u/. `AH1 M K AH0` sings "UHM-kuh". `UW1 M K AH0`, or `UH1` for a shorter vowel, matches the
name. This is a diction choice rather than a code defect, but it is the word that carries the song.

### Low: collect.py README lists files it does not produce (collect.py:104-106)

The README row for `umka_{ru,en}_ace_reference_best_of_16.flac` is written on every run, but collect never copies
those files. They are in `finals/` today only because they were placed there by hand. A clean `finals/` gets a
README that points at missing files.

## Checked and fine

- **`choose_transpose`.**
  - Every candidate shift keeps every note in `[VOCAL_LOW, VOCAL_HIGH]`.
  - Ties go down.
  - With no target, the result equals the old 0..±12 loop wherever the old loop found a shift (the larger search
    range only matters where the old code raised).
  - The median is the upper median for an even count and is not duration-weighted. That is a choice, not a bug.
- **Key and piano.**
  - `transpose_key` and the chord spelling follow `semis` mod 12.
  - The draft's Ins voice and the intro quote are moved by the same `semis`.
  - On the v2 drafts: ru_s5 Am→Am −12, en_s5 Bb→C −10, ru_S3 Eb→D −1, en_S2 Eb→A −6; vocal medians are all 64.
  - The left hand never rises above 57, and no bass sits at or above a sung note.
  - en_s5's right-hand Ins line now reaches 48 (C3), inside the left hand's register. That is legal under the
    rules but worth a listen.
- **Freeverb path.** `--reverb freeverb` reproduces the v1 send exactly: the same chain, predelays 35/20 ms and
  sends −13/−19 dB.
- **8 LU default.** It is applied regardless of `--reverb`. v1 needs `--vocal-over-piano-lu 6`, which reproduce.sh
  documents.
- **Plate reverb.** The plate keeps the length of its input. The tail is truncated at the input end, as Freeverb's
  was.
- **Vocal render.**
  - The three-pass vocal render computes offsets from the same MIDI and hints that it renders.
  - `applied` is checked against the hints actually sent.
  - `singer_dir` raises when the singer is missing. It does not find nested Singers folders or single-quoted YAML
    names; when that happens it fails loudly.
- **Harness rebuild on a newer `Program.cs`.** This is correct for one process at a time. Parallel builds could race
  `dotnet build`, which was a pre-existing hazard.
- **qc fallback.** When `vocal.phonemes.json` is absent, the gate falls back to the full in-signal count, so it is
  not silently weaker there.
