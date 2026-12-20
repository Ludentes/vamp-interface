## Verified by code-path inspection

### High

1. **Barlines after the first bar are not recognized as downbeats.**  
   `scripts/music_spec/spec.py:104-108`:
   ```python
   if b[0] <= t < b[0] + b[1] + 1e-9:
   ```
   At `t == 4` in 4/4, the first bar `(0, 4, ...)` still matches. Consequently, `metric_weight(4)` returns `0.5`, not `1.0`. This corrupts `stress_fit`, `downbeat_function`, and the aligner’s metric weights (`score_spec.py:137-152`, `align.py:29`). Every passing draft in `exp_output/song_spec/*.json` has `downbeat_function: 1.0`; the zeros occur only where failed G1 forces all text scores to zero, so this metric currently provides no discrimination among passing drafts.  
   **Failing input:** two 4/4 bars with an unstressed polysyllabic syllable at onset `4`; it is not counted as a downbeat error.  
   **Fix:** use a half-open interval, `b[0] <= t < b[0] + b[1]`, with tolerance applied only when locating a nearby bar start, not by extending the previous bar. Add a test for onset `4` in the second bar; `tests/music_spec/test_scorer.py:45-51` currently tests only the first bar.

2. **`stress_fit` uses duration to break metric-weight ties, contrary to “ties count half.”**  
   `scripts/music_spec/score_spec.py:137-143`:
   ```python
   key = [(spec.metric_weight(f.onset), sum(x.dur for x in run)) ...]
   ```
   Tuple comparison makes a stressed syllable with the same metric weight but longer duration receive `1.0`; a shorter stressed syllable can receive `0.0`. The design requires both equal-weight cases to receive `0.5`.  
   **Failing input:** a two-syllable word whose syllables have equal metric weight, with durations `2` and `1`; the longer stressed syllable gets full rather than half credit.  
   **Fix:** compare only metric weights in `stress_fit`. Keep melisma duration for the separate duration and line-end checks.

3. **G1 never performs the required dictionary/syllable validation, and validly parsed lyrics can crash scoring.**  
   `scripts/music_spec/score_spec.py:47-80` checks token text and counts but never calls `lyrics.dictionary_problems()` (`lyrics.py:110-144`). Then `score_spec.py:138` does:
   ```python
   si = next(i for i, ... if syl.stressed)
   ```
   **Failing input:** lyrics containing `test-ing` without a stress mark and a sidecar containing `test ing`. The global text and counts match, so G1 passes, but `text_scores()` raises `StopIteration`. Wrong Russian vowel/syllable counts and CMUdict disagreements likewise are not gated.  
   **Fix:** run dictionary validation as part of loading/gating and return a G1 failure for every problem. Also ensure each polysyllabic word has exactly one usable stressed syllable before `text_scores()`.

4. **G1 accepts lyric line breaks attached to the wrong notes.**  
   `scripts/music_spec/spec.py:199-210` assigns line indices solely from sidecar token position. `scripts/music_spec/score_spec.py:58-79` compares the global syllable sequence, then checks only:
   ```python
   len(lines_tok) == len(lyr.lines)
   ```
   It never compares each sidecar line with the corresponding lyric line.  
   **Failing input:** for two lyric lines, put all of line 1 plus the first syllable of line 2 in sidecar line 1, and the remainder in sidecar line 2. The global words still match and there are two nonempty line indices, so G1 passes. This also creates false phrase ends and breath resets.  
   **Fix:** validate syllables and words separately for every lyric line, in addition to validating the global sequence.

5. **G5 exempts leaps between lyric lines.**  
   `scripts/music_spec/score_spec.py:104-106`:
   ```python
   if a.line == b.line and abs(b.pitch - a.pitch) > MAX_LEAP:
   ```
   **Failing input:** end one line on MIDI 60 and begin the next on MIDI 84. The 24-semitone leap is ignored even though the design says no leap may exceed 12 semitones. Such a draft can otherwise pass every gate.  
   **Fix:** check every adjacent pair of sounding vocal notes, irrespective of lyric-line boundaries.

6. **The lead-sheet formatter treats every sharp accidental as a comment.**  
   `scripts/music_spec/compose.py:53-55`:
   ```python
   line = raw.split("#", 1)[0].strip()
   ```
   **Failing inputs:**
   - `key: F#m` silently becomes `key: F`.
   - `chords: F#m | ...` silently loses the sharp and remaining text.
   - `a:F#4:4` becomes malformed input and raises while parsing its duration.
   
   This also affects `##`, despite `abc_pitch()` explicitly supporting sharps and double sharps.  
   **Fix:** recognize `#` as a comment only at the beginning of a line or when preceded by whitespace, not inside a token. Add sharp-key, sharp-chord, and sharp-note round-trip tests.

7. **The DP does not actually maximize the scorer’s text-setting score.**  
   There are concrete objective mismatches:
   - `align.py:42-44` rewards a line-ending syllable when the **sum of its melisma** is at least one beat:
     ```python
     run_dur >= beat[last] - 1e-6
     ```
     `score_spec.py:159-161` instead tests only the final note’s `nt.dur`.
   - `align.py:36-40` uses independent additive weight rewards and ignores the duration component currently used by `stress_fit`; it does not compare stressed and unstressed syllables within each word as the scorer does.
   
   **Failing input:** a line-ending syllable split into two half-beat notes with no following rest. The DP receives its `+0.5` line-end reward, but the scorer gives no line-end credit because the final note is only half a beat.  
   **Fix:** make the DP objective implement the same word-level stress and final-note line-end calculations as `text_scores()`, ideally by sharing helper functions. Add a case where the DP’s chosen alignment is compared against an explicitly better alignment.

8. **`compare.py`’s rhythm F1 is not the design’s inter-onset-interval F1.**  
   `scripts/music_spec/compare.py:44-59` aligns absolute onsets after subtracting the first onset and uses each note’s **duration** for tolerance:
   ```python
   oa = [(n.onset - a.notes[0].onset, n.dur) for n in a.notes]
   tol = min(0.125, 0.25 * d)
   ```
   The design requires sequences of consecutive onset intervals, with tolerance based on the reference interval. An inserted note shifts subsequent absolute onsets and is therefore treated differently from an interval-sequence comparison. The values in `comparison.json` are consequently not the stated D.1 rhythm metric.  
   **Example:** reference onsets `[0, 1, 2]`, estimate `[0, 1, 1.5, 2]`; the current absolute-onset matcher can award three hits, while interval comparison distinguishes reference intervals `[1, 1]` from `[1, .5, .5]`.  
   **Fix:** diff each onset sequence, match intervals with an order-preserving one-to-one algorithm, and express tolerance in the intended beat unit.  
   Additionally, `compare.py:27-29` compares pitch **intervals**, whereas design line 35 specifies sounding MIDI pitches. For `[60,64]` versus `[72,76]`, the code reports melody similarity `1.0`; absolute-pitch D.1 similarity would be `0.0`. This transposition-free adaptation is documented in the results doc, but it should either be reflected in the design or renamed rather than presented as the exact D.1 metric.

### Medium

9. **The aligner rejects valid alignments with more than eight notes per syllable.**  
   `scripts/music_spec/align.py:20,26-28` imposes `K = 8`; the design allows one **or more** notes per syllable without a maximum.  
   **Failing input:** one syllable and nine contiguous vocal notes. `align()` returns `None`, leading to G1 failure despite a valid all-melisma alignment.  
   **Fix:** allow runs up to `N - S + 1`, or document and musically justify a gate for maximum melisma length separately rather than disguising it as nonexistent lyric coverage.

10. **Native key changes are parsed and then discarded for all key-based checks.**  
    `scripts/music_spec/spec.py:186-192` retains only:
    ```python
    v.keys[0][1]
    ```
    G3 and cadence subsequently use that initial key everywhere (`score_spec.py:88-91`, `272-276`).  
    **Failing input:** a C-major draft with a native `[K:F]` change and enough B-flat notes in the F-major section. The parser accepts the accidental, but G3 evaluates those notes against C major; a final F chord is also judged non-tonic.  
    **Fix:** retain the key timeline and evaluate each note/chord using the key active at its onset.

11. **The breathless-stretch gate misses final or isolated long notes.**  
    `scripts/music_spec/score_spec.py:107-114` checks duration only inside `zip(notes, notes[1:])`.  
    **Failing input:** a single 24-quarter note at 60 BPM lasts 24 seconds, but there is no adjacent pair and G5 reports no breath problem. A single-note lyric line followed by another line can similarly escape because the line-change branch resets `start` without checking the completed segment.  
    **Fix:** check every completed segment, including at line transitions and after the final note.

12. **Beat length is wrong for non-compound meters with denominator 8.**  
    `scripts/music_spec/spec.py:119-125`:
    ```python
    if d == 8:
        return 0.5 * n
    ```
    In 4/8 this returns `2.0` quarters—the whole bar—instead of an eighth-note beat of `0.5` quarters. This changes metric weights, line-end thresholds, and syncopation.  
    **Failing input:** onset `1` in 4/8 is classified as a subdivision rather than a beat.  
    **Fix:** return `4.0 / d` except for explicitly supported compound meters; add 2/8, 3/8, and 4/8 tests with the intended beat convention.

13. **`chord_tone_fit` assigns an entire held note to the chord at its onset.**  
    `scripts/music_spec/score_spec.py:239-242` selects notes by onset strength and calls `chord_at(n.onset)` once for the whole duration. Notes beginning weakly but sustained across strong beats are omitted altogether.  
    **Failing input:** `"C"E16-"G"E16` in 4/4. The parser merges the tied E into one four-quarter note. E is a C-chord tone for the first half but not a G-chord tone for the second; the code reports fit `1.0` instead of `0.5`.  
    **Fix:** split note durations at chord changes and strong metric positions, then accumulate each segment against its active chord.

14. **Harmonic rhythm mixes an all-score numerator with a sung-bars denominator, disadvantaging drafts with instrumental sections.**  
    `scripts/music_spec/score_spec.py:244-251` counts every chord change, including intros and outros, but divides only by bars containing note onsets. Bars containing only tied vocal continuations are also omitted from the denominator.  
    **Failing input:** three instrumental chord changes followed by one sung bar with one chord gives `4 / 1 = 4` changes per bar and a near-zero score, although the sung music has one change per bar. This systematically affects the YuE2 pool, whose drafts include instrumental bars, unlike the author drafts.  
    **Fix:** use either all bars and all chords, or restrict both numerator and denominator to the same sung spans; include tied continuations when determining sung bars.

15. **Cadence scoring reuses old vocal notes for empty sections and rewards unlisted dominant endings.**  
    At `scripts/music_spec/score_spec.py:263-276`, `last` contains every note before the boundary, not notes in the section being ended. An instrumental outro therefore scores the chorus’s final note again. The same code adds `0.5` for a nonfinal dominant-only ending, although the design defines cadence by a final tonic with a V/IV approach bonus.  
    **Failing input:** chorus followed by a full-rest `% outro`; the chorus cadence is counted twice. A verse ending on G major in C major receives `0.5` without resolving to C.  
    **Fix:** iterate actual section spans, skip sections with no vocal phrase ending there, and implement the declared tonic/approach formula consistently.

16. **Five-semitone leaps are excluded from `leap_recovery`.**  
    `scripts/music_spec/score_spec.py:186-188` uses `abs(i) > 5`; the design’s “above 4 semitones” includes exactly 5.  
    **Failing input:** an ascending perfect fourth followed by a descending step contributes nothing to either the numerator or denominator.  
    **Fix:** use `abs(i) > 4` and add exact 4-, 5-, and 6-semitone boundary tests.

17. **Malformed sidecars abort an entire scoring batch instead of failing one draft.**  
    `scripts/music_spec/spec.py:218-225` lets JSON, missing-key, and lyric-parse exceptions escape; `score_spec.py:377-382` catches only `AbcError`.  
    **Failing input:** malformed `.lyrics.json` or a sidecar missing `"lines"`. No report is produced for any candidate.  
    **Fix:** convert sidecar/lyric loading failures into a G1 result for that candidate and continue scoring the remaining drafts.

18. **`compare.py` crashes when a pool contains a G0 parse failure.**  
    Parse-failure records created at `score_spec.py:380-382` have no `"seconds"` field. `compare.py:75-81` unconditionally evaluates:
    ```python
    statistics.mean(r["seconds"] for r in results)
    ```
    Thus the pool comparison cannot consume the scorer’s own valid output for an invalid draft.  
    **Fix:** handle missing duration explicitly and add a comparison test containing a parse-failed result.

### Low

19. **Preview rendering truncates a final instrumental chord to one quarter note.**  
    `scripts/music_spec/render_preview.py:35-39,48-52` sets the end to `last_chord.time + 1` when the vocal has already ended.  
    **Failing input:** a four-beat final outro bar containing only a chord and rests renders that chord for one beat.  
    **Fix:** default the render end to the end of `spec.bars[-1]`, extending only if notes or chords exceed it.

20. **Reported mean length uses failed drafts while the other pool means use passing drafts.**  
    `scripts/music_spec/compare.py:76-81` computes `seconds_mean` over `results`, but group means over `passed`. This contradicts the comparison document’s statement that the summarized means are over passing drafts and can bias pool-length comparisons with unusually short failed drafts.  
    **Fix:** either compute duration over the same passing subset or label/report separate all-draft and passing-draft means.

21. **Several tests can pass while major parts of the tested behavior are broken.**
    - `tests/music_spec/test_scorer.py:126-134`: only one candidate remains after the melody band, so the test still passes if non-dominated filtering, harmony filtering, and final rhythm selection are removed or broken.
    - `test_scorer.py:167-169`: self-similarity alone would pass an implementation that always returned `1.0`; it does not test the required mismatched control.
    - `test_scorer.py:71-95` calibrates only Silent Night, not every draft/reference as required by the design.
    - `corrupt.py:12-20` moves notes and chords by half a quarter; it does not implement the design’s “lyrics shifted by one note/syllable” corruption. The current prosody calibration therefore does not test token-to-note permutation.
   
   **Fix:** add multi-candidate harmony/rhythm selection cases, nonidentical comparison controls with expected ordering, draft-level calibration parameters, and a true lyric-token shift corruption.

## Plausible findings requiring a design decision

22. **G4 may allow unaccompanied notes before the first chord in a bar.**  
    `scripts/music_spec/score_spec.py:93-96` checks `chord_at()` at the bar’s end. A note at onset `0` with the first chord at onset `2` passes because a chord exists by `4 - ε`.  
    If “every sung bar has an active chord” means coverage while singing, check the first vocal onset and each note segment instead. If one chord anywhere in the bar is sufficient, the current behavior should be stated explicitly.

23. **`development` averages each phrase’s best match, not the mean over phrase pairs.**  
    `scripts/music_spec/score_spec.py:193-199` takes `max(...)` over partners for every phrase. With three phrases, one related pair and one unrelated phrase, this is substantially more generous than averaging all unordered pairs.  
    **Fix:** implement all phrase pairs if design line 145 is literal, or clarify that best-match development is intended.

24. **Syncopation’s denominator and zero case differ from the natural reading of the design.**  
    `scripts/music_spec/score_spec.py:229-236` divides held offbeat onsets by **all notes**, not by all offbeat onsets, and gives zero syncopation a special `0.5` rather than applying `band(0, ...)`. For one qualifying offbeat onset among 20 notes, the code uses `0.05` and awards full credit; a conditional share would be `1.0`.  
    **Fix:** clarify whether the intended population is all notes or offbeat onsets and whether absence of syncopation deserves special neutral credit; then test both cases.
