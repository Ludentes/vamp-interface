# Code review of edb2e6a (opt-in pitch_vowels retyping)

Scope: read-only review; only `pytest tests/music_symbolic/test_voice.py` was run (17 passed). No dotnet builds, no renders. Scratch dir `review_scratch/` created but empty (the one reproduction was an inline python call).

## Verdict
No blocking bugs. The retyping reaches the instance the renderer uses. The default path is unchanged. Findings are low severity.

## (1) Does RetypePitchVowels affect the DsPitch that LoadRenderedPitch uses? Yes, with one residual hazard.
- Same object: `Program.cs:300` (`RetypePitchVowels(singer, ...)`) calls `singer.getPitchPredictor()`, which returns the cached `DiffSingerSinger.pitchPredictor` (DiffSingerSinger.cs:246-256, created once under `SessionLock`). The renderer reads the same field: `DiffSingerRenderer.cs:545` and `:579` call `singer.getPitchPredictor()` on `(DiffSingerSinger)phrase.singer`.
- `phrase.singer` is the singer from `SingerManager`: the harness sets `track.singer = singer.Id` (Program.cs:260), and the singer comes from `SingerManager.Inst.Singers` (Program.cs:225). Same object.
- DsPitch reads `g2p` at call time: `Process` (DiffSingerPitch.cs:~105) uses `g2p.IsValidSymbol`, `g2p.IsVowel` (:139) and `PaddedNoteTimeline(..., g2p.IsVowel)` (:189). The method group is taken from the field on each call, so the swapped value is used. `DsPitch.g2p` is the only g2p in DsPitch.
- Dispose/recreate risk, `FreeMemory` (DiffSingerSinger.cs:295-310) disposes and nulls `pitchPredictor`. Callers:
  - `SingerManager.ReleaseSingersNotInSet` (SingerManager.cs:136-141). It frees only singers that were in `singersUsed` and are no longer in use by a track.
  - `DocManager` calls it on validate/load/SingersChanged (:529, :569, :597).
  - In the harness the singer stays on every track, so it is never freed between the retype (Program.cs:300) and `LoadRenderedPitchAll` (:301). The LoadRenderedPitch edit's own validates also keep the singer in use.
  - `DiffSingerSinger` does not override `Reload()` (USinger.cs:284 is a no-op). The `SingerManager.Refresh` reload queue is filesystem-watch driven and is not triggered in the headless run.
  - Hazard (low): if a singer reload or release ever happened between steps 3b and the render, the patched predictor would be dropped silently and the model would revert to the original dictionary. Nothing in the run does this. A cheap guard: re-read `getPitchPredictor()` inside `LoadRenderedPitchAll` and assert `ReferenceEquals` to the patched instance, or log the DsPitch hash. This only matters if the harness grows.
- Lock: `RetypePitchVowels` writes the private field without `SessionLock` or `Onnx.EnterDmlScope()`, which the real accessors use (DiffSingerSinger.cs:200, :249). It is single-threaded at that point, but the work graph and pre-render may run in the background. Writing the reference is atomic and the next `Process` call picks it up, so this is a theoretical race only (low). Wrapping in `lock (dsSinger.SessionLock)` would need reflection or a public getter; `SessionLock` is public, so `lock(singer.GetType().GetProperty("SessionLock").GetValue(singer))` works.
- `old.IsValidSymbol(v)` validation, built-in "any mismatch throws" behaviour: `GetMethod("getPitchPredictor")` is a public method on an internal type, which reflection finds. Null (no pitch model) throws a clear error.
- Rebuilt dictionary equals `LoadG2p` (DiffSingerPitch.cs:~76-90) for the same file `Location/dspitch/dsdict.yaml` (`rootPath = Location/dspitch`) and adds SP/AP as vowels like it does. It does not call `IgnoreCase()`, same as the original.

## (2) AddSymbol after Load: retypes correctly; Build keeps entries.
- `AddSymbol(symbol, bool)` does `phonemeSymbols[symbol] = isVowel` (G2pDictionary.cs, Builder), which overwrites the existing entry. `IsVowel` reads that dictionary, so `IsVowel("ru/x")` becomes true. The code also asserts this after Build and logs old -> new.
- `Build()` passes the same trie root and symbol dictionary to the new `G2pDictionary`. Entries added in `Load` are kept. Entry phonemes were filtered by `ContainsKey` at Load time and the retyped symbols were already keys, so nothing is lost.
- Minor inconsistency (cosmetic): `AddSymbol(string,bool)` does not touch `glideSymbols`. `ru/y` was loaded as `semivowel`, so it stays in `glideSymbols` and `IsGlide("ru/y")` is still true while `IsVowel` is true. DsPitch never calls `IsGlide` (grep shows IsVowel only in DiffSinger*.cs pitch/variance paths), so no effect today. Using `AddSymbol(v, true, false)` would clear it.
- Side effect to be aware of: retyping also changes `PaddedWordDivAndDur` word splitting (DiffSingerUtils.cs:282-299), not just the rest decision (:190). This is intended (same types for the whole model input) and consistent with the commit's "phonemes unchanged" claim, since the g2p is not used for phoneme choice here.
- The Awata dsdict.yaml does have `ru/x: stop` and `ru/y: semivowel` (openutau/xdg-data-cand/.../Awata_Weak_DS_v3/dspitch/dsdict.yaml:173,177), matching the commit message.

## (3) Does the default path change? No.
- C#: `PitchVowels()` is only reached inside `WantsRenderedPitch` (Program.cs:298-300). Without `load_rendered_pitch` nothing runs. With `load_rendered_pitch` but no `pitch_vowels`, the only added work is re-parsing the edits JSON (no predictor creation, no reflection).
- Python: `as_dict()` and `render_edits()` add keys only when `pitch_vowels` is non-empty (voice.py:53-54, :64-67), so the edits file and the logged `voice_settings` are unchanged by default. Test `test_pitch_vowels_default_absent` pins this. The ValueError only fires for `pitch_vowels` without `load_rendered_pitch`.

## (4) Python and tests

- LOW (robustness): `pitch_vowels` is unvalidated. A bare string from a config JSON (`"pitch_vowels": "ru/x"`) is accepted and expanded char by char. Reproduction (inline, no file written):
  `voice.render_edits(voice.VoiceSettings(load_rendered_pitch=True, pitch_vowels="ru/x"), [])["pitch_vowels"]` returns `['r','u','/','x']`. The C# side then throws `pitch_vowels: r is not a symbol`, but only after the earlier harness passes have run. Fix: in `VoiceSettings.__post_init__` (or `load_settings`) require a list of non-empty str, and move the "needs load_rendered_pitch" check there too.
- LOW (late failure): the "needs load_rendered_pitch" ValueError is raised in `render_edits`, called from stages_audio.py:148 after the `vocal_ph` harness runs (about two OpenUtau launches). It would be cheaper at `load_settings`. Functional either way.
- LOW (C# parse): `PitchVowels()` silently ignores non-array values (`"pitch_vowels": "ru/x"` -> no-op, no error), and `x.GetString()!` on a JSON null element yields null that later throws `ArgumentNullException` in `IsValidSymbol`. Python guards would make this moot.
- INFO: `as_dict()` is only logged (stages_audio.py:159); no cache key depends on it, so adding the key has no invalidation effect. Note for reproducibility that the logged settings now include `pitch_vowels` only when used.
- Tests: test_voice.py passes (17 passed). Coverage is adequate for the Python side: default absent, round trip via `load_settings`, and the error case. Gaps: no test for non-list input, empty list with `load_rendered_pitch` false (works: falsy, so no error), or that `load_settings` per-language form passes `pitch_vowels` through. `import pytest` inside the test function is stylistic only. There is no C# test; the reflection path is covered only by the manual RU render quoted in the commit (30 -> 2 notes off by more than 50 cents), which is not reproducible from the repo as given.
- Robustness note on reflection: it hard-fails if OpenUtau renames `g2p` or `getPitchPredictor`, which is the intended behaviour.

## Files written
- /home/newub/w/vamp-interface/exp_output/guide_pitch_ru/logs/code_review_edb2e6a.md (this report)
- /home/newub/w/vamp-interface/exp_output/guide_pitch_ru/logs/review_scratch/ (empty)
