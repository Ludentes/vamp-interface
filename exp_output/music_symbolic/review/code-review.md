# Code review of scripts/music_symbolic (2026-12-20)

Independent review by a general-purpose subagent: read-only, CPU only. The parent saved its hand-back here, and its
probe scripts sit next to this file (`probe_limiter.py`, `probe_master.py`, `probe_stress.py`). Each finding's
resolution is listed at the end.

## Findings, most severe first

1. **`stages_audio.master_to_target` over-limits by about 3 dB, and the log hides it.**
   - `pedalboard.Limiter` is JUCE's limiter, not a peak ceiling: below its threshold it adds a flat gain of
     (3.75 − threshold) dB, then compresses and clips.
   - `probe_limiter.py` shows the flat gain: +4.75 dB at threshold −1, +6.25 dB at −2.5.
   - On ru_s5 the gain-only true peak was −0.91 dBTP, the trim −4.55 dB and the final true peak −4.32 dBTP. About
     0.2–0.7 dB of reduction was needed; about 3.4 dB was applied.
   - The log claimed `limiter_gr_max_db 0.69`.
2. **The `piano_sync` gate cannot fail.** QC measures the piano with the same detector, against the same expected
   onsets, that set the piano shift, so the residual is about 0 by construction. Only `vocal_piano_sync` is a real
   check.
3. **The gates are looser than the spec.**
   - The true-peak gate was −0.9 dBTP; the spec is −1 dBTP.
   - The master loop can exit after 6 iterations with the peak still above the target, without an error.
4. **`stress._reduced` turns a word-initial unstressed о/а into schwa "ay".** zero_ru writes "a" there
   (`оживёт a zh y vv jo t`). The voicebank maps "a" → ru/A and "ay" → ru/a. No current override word is affected.
5. **The RU override decision uses the base G2P only.** The phonemizer looks words up in the voicebank's own word
   list first. `from_voicebank_dict` is logged but never acted on. No current word is affected.
6. **The iotated stressed forms (ja/je/jo/ju) don't follow zero_ru's choice.** It makes no audible difference:
   the voicebank maps ja/aa, je/ee, jo/oo and ju/uu to the same symbols.
7. **4/4 is hard-coded** in both MIDI files and in the RH strong-beat rule. A 3/4 draft would be wrong.
8. **Test weaknesses.**
   - The G13sus4 assertion is vacuous.
   - The breath test doesn't check the stealing rule.
   - Nothing tests `master_to_target`.
9. **Minor:** a line end off the beat grid can make the line ritardando deeper than `LINE_RIT`.

The reviewer also checked these and found them correct:
- the tick conventions: Pianist Transformer writes 500 ticks per beat, our files 480, and every reader divides by
  the file's own value;
- the tempo maths;
- the OpenUtau lyric conventions (`+`, `+~`, `AP`, hints), checked against the source;
- the MIDI event order;
- the breath placement;
- transposition;
- the accompaniment rule check, which is not vacuous;
- DumpG2p;
- the LUFS, clipping, pitch and line-alignment gates.

## Resolution (parent)

1. **Fixed.** Precompensating pedalboard's makeup gain was tried and failed: it is a maximiser that normalises its
   threshold to 0 dBFS. The limiter was replaced by a deterministic look-ahead peak limiter on a 4x-oversampled
   copy (scipy: the minimum filter of the gain needed, then a moving average of the same width). Material under
   the ceiling passes at unity. The log reports the measured reduction. A test checks a mix that needs about 9 dB
   of reduction: it lands at −14 LUFS and between −2.6 and −1.05 dBTP. In the final build no song needed
   limiting; ru_s5 went from −4.32 to −1.26 dBTP.
2. **Fixed.**
   - `piano_sync` is renamed `piano_latency_measured`: it passes when the measured latency is in 5–60 ms, so the
     measured shift is used and not the fallback.
   - The residual is reported, and the real sync gate is `vocal_piano_sync`.
3. **Fixed.**
   - The true-peak gate is now −1.0 dBTP.
   - `master_to_target` raises if it can't reach the target.
4. **Fixed.** An unstressed а/о outside the first pretonic syllable is "a" when it starts the word, as zero_ru
   writes it. Regression test added.
5. **Fixed.** When the phonemizer's reading differs from the mapped base G2P (a voicebank word-list entry), a
   multi-syllable word with a stress mark always gets a hint built from the base-G2P rewrite, so the marked stress
   is pinned whatever the word list says.
6. **Fixed.** A stressed я/е/ю/ё after a soft consonant or j uses the iotated form, matching zero_ru.
7. **Fixed (fail loudly).** `build_song` rejects any meter but 4/4. Supporting other meters is listed as an open
   item.
8. **Fixed.** The vacuous assertion is replaced, the breath-stealing rule is tested, and a `master_to_target`
   test is added.
9. **Fixed.** The ritardando depth is clamped to `LINE_RIT`.
