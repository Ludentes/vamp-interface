# Review of 0e43b96 (extended chord vocabulary)

Scope: scripts/music_spec/spec.py, compose.py, to_musicxml.py, staged.py at 0e43b96. Read and test only; nothing in scripts/ or tests/ was edited.
Probes live in exp_output/song_spec/review/repro-chords/; progress log in exp_output/song_spec/review/progress-chords.md.

## What holds

- Test suite: 57 passed (`uv run --no-project --with pytest --with pronouncing --with numpy --with librosa --with music21 python -I -m pytest tests/music_spec -q`).
- Old triad labels are unchanged. All 15 pre-commit qualities x 35 root spellings (incl. bb/##) x 4 slash basses (2100 symbols) give the same triad, pcs, bass, root and quality in the parent and in HEAD (repro-chords/p3_triad_same.py).
- Scores of existing drafts are unchanged. All 54 `data/song_spec/drafts/*/*.abc` were scored in a worktree at 0e43b96^ and at HEAD. The JSON is byte-identical and so is stdout (repro-chords/p2_score_regression.sh, outputs in p2_out/). The worktree was removed afterwards.
- native_symbol was fuzzed over every table quality, every alias and 32 alteration forms, x 35 roots x 5 slash basses (19250 symbols). Every result is accepted by abc_native.CHORD and is idempotent, and every result keeps the full chord's root, bass and triad label (repro-chords/p4_native_fuzz.py, which also prints the full mapping table at root C). The mapping choices are sensible: 13 -> 7, 6/9 -> 6, maj9 -> maj7, ø -> m7b5, 11 -> 7sus4, m11b5 -> m7b5. The tie between 7 and 6 for 13 chords is broken by QUALITIES order (7 comes first), which is right but implicit.
- Compose round trip works. en_A with Ebmaj9 Cm9 Bb13 Eb6/9 Ebadd9 Abmaj7#11 Fm11 Bb7b9 comes back as the full symbols at the right times, and the ABC holds Ebmaj7 Cm7 Bb7 Eb6 ... (p5 part a).
- These pitch-class sets are standard: 9, m9, maj9, 11 (third omitted, i.e. Bb/C), m11, 13 (11th omitted), maj13, 69, m69, add9, madd9, add11, 7#5 = aug7 = +7, 7b5, maj7#5, maj7#11, 9sus4, 13sus4, 7alt (b9 #9 #11/b5 b13/#5, no natural 5), ø = m7b5. Alterations replace their natural tension (13b9 drops the 9), and the 5ths swap correctly.
- Edge cases resolved correctly: "C6/9" is read as quality 69, not as a slash bass of 9. "C6/9/E" gives bass E. "Cm7b5" hits the table before alteration splitting. "Gsus" -> sus4. "Gb" is a root, not a b alteration. "G7#9b13" -> {0,3,4,7,8,10}.
- The dominant flag is right on everything probed: 7, 9, 11, 13, 7b9, 7#5, 7alt, 7sus4 and 9sus4 are True; maj7, m7, m7b5, dim7, 6 and m(maj7) are False.

## Findings

### High

**H1. A mismatched chord sidecar is silently ignored; the draft is scored on the ABC-native chords and passes every gate.**
- Where: spec.py:283-295 and spec.py:308-311.
- What happens: attach_sidecar assigns note tokens and lines (spec.py:286-288) before it checks `sidecar["chords"]` (spec.py:290). When that check raises SidecarError, load_draft catches it (spec.py:310) on the assumption that "G1 reports the mismatch". G1 cannot see it: the tokens are already attached, so G1 passes. The spec keeps the nearest-native chords (Ebmaj7 for Ebmaj9, Bb7 for Bb7b9, ...), and score_spec, compare, render_preview and to_musicxml all go on with the wrong harmony. Nothing reports it.
- Failing input: build en_A with extended chords. Then do any one of three things to the sidecar: shift one chord time by +0.5, replace Cm9 with Ebmaj9, or drop the last chord. In each case attach_sidecar raises, yet `load_draft` returns chords `['Ebmaj7','Cm7','Bb7']` and `score()` gives `gates={}`, `pass=True`.
- Repro: exp_output/song_spec/review/repro-chords/p5_sidecar_align.py, part (b).
- Suggested fix: validate the chords before touching the notes, and surface the mismatch. Either let it propagate as a ValueError (score_spec already turns that into a G1 "sidecar: ..." failure, score_spec.py:436), or give it a gate of its own.

### Medium

**M1. "Cmaj11" and "CM11" silently drop the major 7th (and the 9th); "CΔ11" drops the 9th.**
- Where: spec.py:36 together with the alteration path at spec.py:53-66.
- What happens: "maj" and "M" are aliases of "" (the major triad), so the remainder "11" is read as an added tension. The result is Cmaj11 -> quality "(11)", intervals {0,4,5,7}, which is an add11 triad. The usual reading is maj7 with 9 and 11 (often with #11). "Cmaj#11" gives {0,4,6,7}. native_symbol then writes plain "C".
- This is not a crash, so a staged LLM draft that writes Cmaj11 gets a wrong harmony with no error. staged_run.py:43 invites extended chords.
- Failing input: `parse_chord(0,"Cmaj11").intervals` == {0,4,5,7}.
- Repro: repro-chords/p1b_parse_more.py.

**M2. "C+9" and "Caug9" lose the b7.**
- Where: the alias "+" -> "aug" at spec.py:36, then alteration 9.
- What happens: the result is {0,2,4,8} with triad "aug" and dominant False. The common lead-sheet meaning of C+9 (and of C9+, which raises an error) is 9#5 = {0,2,4,8,10}. Plain C+7 and Caug7 are aliased correctly.
- Repro: p1b_parse_more.py.

**M3. The MusicXML fallback writes a lossy or wrong `<kind>`; only the text attribute is right.**
- Where: to_musicxml.py:93-96.
- Missing kinds: the mapping has no half-diminished, diminished(-seventh), augmented(-seventh), minor-major-seventh, suspended-second, power, dominant-11th or dominant-13th. It also writes no `<degree>` elements.
- Readers that use `kind` and degrees (playback, analysis, re-import) get a different chord:
  - Bbm7b5 -> kind minor-seventh, text "m7b5" (should be half-diminished).
  - Cm(maj7) -> kind minor (should be major-minor).
  - G11, G13, G13sus4, G7alt, G7(b9,#11), Bb13, Bb7b9/D -> kind "dominant" with no degrees.
  - In the fallback, sus2 and C5 would map to suspended-fourth. Both currently take the music21 path, so this is not reachable today.
- The file is well formed and music21 parses it.
- Repro: repro-chords/p6_musicxml.py, written to p6_out.musicxml with the `<harmony>` elements read back.

### Low

**L1. Flat-root chords with b alterations always take the fallback.**
- Where: to_musicxml.py:86.
- What happens: `c.symbol.replace("b","-")` rewrites every "b", so "Bb7b9" becomes "B-7-9" and "Bbm7b5" becomes "B-m7-5". music21's pitch classes then disagree with ours, and the chord drops to the lossy fallback in M3. G7b9 keeps its `<degree>` but Bb7b9 does not.
- The old code had the same replace and inserted the wrong music21 chord silently, so this commit is an improvement. Replacing only the root accidental fixes it.

**L2. Double-accidental roots and basses are mis-split in to_musicxml.**
- Where: to_musicxml.py:97 and to_musicxml.py:100.
- What happens: "Bbb13" is written with root Bb (should be Bbb = A) and text "b13". The slash regex `/([A-G][#b]?)$` does not match a bass such as "/Bbb" or "/F##". Rare in practice.
- Repro: p6_musicxml.py.

**L3. Unbalanced or malformed parentheses are accepted, and well-formed spacing is rejected.**
- Where: spec.py:58.
- Accepted: "G7(b9" and "G7b9)" both parse as 7(b9). "C7(b9,,#11)" parses.
- Rejected: "G7( b9 , #11 )" and "C7(b9)(#11)".
- Contradictory sets are accepted: "C7(b13,13)" and "C9(#5,b5)". The second is legitimate as alt shorthand; the first is not.
- In compose and staged, chords are split on whitespace, so "G7(b9, #11)" breaks into "G7(b9," (rejected) and "#11)". The second piece makes parse_chord crash with AttributeError on m=None; that crash predates this commit.
- Repro: p1_parse_edges.py, p1b_parse_more.py.

**L4. Common spellings are rejected loudly.**
- Not supported: "C(add9)", "Cm(add9)", "CmMaj7", "CmM9", "Cm(maj9)", "C7sus2", "C7b9sus4", "C6sus4", "Cadd13", "Cadd#11", "C7+5", "Cm7-5", "C9+", "C7no3", "Cdim(maj7)", "Cm7add11", "C7/9".
- These raise a clear ValueError, so nothing is silent. Worth aliasing at least (add9), m(add9), mMaj7 and 7b9sus4, because staged_run asks the LLM for extended chords.
- Repro: p1_parse_edges.py.

**L5. Ambiguous root accidentals are read greedily.**
- What happens: "Cb9" is C-flat 9, "C#9" is C-sharp 9, "Cb5" is a C-flat power chord, and "Ebb9" is E-double-flat 9.
- This matches lead-sheet convention, so it is not a bug. It does mean a bare alteration on a plain triad must be written in parentheses: "C(b9)" works. Worth one line in the handbook or docstring.

**L6. A few pitch-class choices worth a second look.**
- m13 omits the 11 (spec.py:32). For minor 13ths the natural 11 is consonant and is usually included or allowed. Harmless for scoring, since a wider set only adds chord tones.
- 7#5 (aug7) gets triad label "" rather than "aug" (spec.py:104). compare.py therefore treats G+7 like G7, and native_symbol maps Gaug7 -> G7. That adds a natural 5th, which clashes with a melody that sings the #5.
- C5 -> native "C" adds a third that is not in the chord.
- "Csus9" is read as sus4(9) {0,2,5,7}; some books mean 9sus4.

**L7. Behaviour change for an existing native quality.**
- Where: staged.py:544.
- What happens: the seventh_falls rule now also applies to 7sus4, which was native before this commit, and to 11 chords with no third, because `Chord.dominant` covers the sus-4 family. This matches the commit message's intent, but it is a stricter check on chords that were already legal.
- No test pins the 7sus4 case.

## Files written

- exp_output/song_spec/review/subagent-review-chords.md (this report)
- exp_output/song_spec/review/progress-chords.md
- exp_output/song_spec/review/repro-chords/p1_parse_edges.py: table, alias and parse edge cases
- exp_output/song_spec/review/repro-chords/p1b_parse_more.py: maj11, +9, parentheses, slash-after-alteration
- exp_output/song_spec/review/repro-chords/p2_score_regression.sh and p2_out/{before,after}.{json,txt}: draft scores before and after
- exp_output/song_spec/review/repro-chords/p3_triad_same.py: old vs new triad, pcs and bass for 2100 symbols
- exp_output/song_spec/review/repro-chords/p4_native_fuzz.py: native_symbol fuzz and mapping table
- exp_output/song_spec/review/repro-chords/p5_sidecar_align.py: sidecar round trip and the silent-fallback repro (H1)
- exp_output/song_spec/review/repro-chords/p6_musicxml.py and p6_out.musicxml: MusicXML harmony read-back
