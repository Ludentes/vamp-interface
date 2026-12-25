# Code review of 8c2f9ffb (Under the hood: start page and page 1), 2026-12-25

No wrong number found in the export. Listed tests pass: pytest 15, typecheck, vitest 11, e2e 4.
Paths below are under playground/.

## Findings, most serious first

### Medium: on a phone, tapping a square of the map shows nothing
src/hood/HeadMap.tsx:40-42 (panel stacked under the map below `sm`), :95.
The map is 24 rows (about 410-490 px) under a sticky player (bottom edge 183 px). The reading heads are all in rows 2-6, so their panel starts below the screen.
Reproduce: probe_phone.mjs. Map scrolled under the player, tap "Layer 3, head 10": panel top 738 of a 740 px screen (360x740), 783 of 664 (390x664). Only the outline changes.
Fix: on narrow screens put at least the chosen head's name and its two shares above the map, or in a small strip stuck to the bottom.

### Medium: keyboard focus on the head map cannot be seen
src/index.css:232-236.
The chosen square always has `outline: 3px solid var(--changed)`, which replaces the focus ring. The single tab stop is the chosen square, and arrows choose what they focus.
Reproduce: probe_ui.mjs 3a/3b. Computed outline is identical with and without :focus-visible (map-focused.png). Tabbing into the map changes nothing on screen.
Fix: add `.head-map button:focus-visible` with a distinct style (for example a 3px var(--ring) outline with offset 2px plus an inner box-shadow for the selection).

### Medium: most exported numbers can be wrong and no test notices
pipeline/tests/test_hood.py:68-99; pipeline/export_hood.py:121-165.
The data tests recompute songs, strength, off and the map shares only. `looks` (now, other, top) for every head but the seven, `tokens`, `stare`, `notes_with_a_pitch`, `clicks` and all of start.data.json are unchecked. The "refuses differing numbers" guard covers only the songs table, not clicks, 289 or the sizes, although the design says the export refuses numbers that differ from the guide's.
Reproduce: probe_mutation.py corrupts these in a copy; all 13 data test cases still pass. `clicks`, `stare.heads` are spoken in sentences, checked only against the file that would be wrong.
Fix: a test comparing the committed data with `hood.numbers()` (skip when trace.pt is absent; it matches today), plus trace-free checks of `stare.heads` against heads.json and `clicks` against results/harness.

### Medium-low: the browser test of the word clip cannot see a wrong start
e2e/hood.spec.ts:34-38; code under test src/pages/HoodStart.tsx:120.
It waits for `currentTime > 4`, which a clip started at 0 also reaches, within the 5 s poll. Then the stop at 5.29 is the same.
Reproduce: probe_ui.mjs 1, with the `currentTime` setter made a no-op: both polls pass, end 5.294.
Fix: right after the click assert `currentTime >= 3.9` (and < 4.6) on first unpaused reading.

### Low-medium: without the sound, or with one file missing, the crosses cannot be shown
src/pages/HoodWords.tsx:59 (crosses follow the player's version), src/player/Deck.tsx version key `disabled`, src/player/engine.ts setVariant.
B and C are disabled, so the map has 0 crosses while its text says "Crosses mark the heads that are off in the version you have chosen above", and hoodNoAudio says the explanation works without the recordings.
Reproduce: probe_ui.mjs 4: B disabled true, crosses 0. The list under the map still names the heads.
Fix: keep the page's own chosen version for the map, or a small A/B/C switch by the map when the player cannot.

### Low: touch targets of 17-20 px
src/index.css:218-231. 16.9 px at 320 px wide, about 20 px at 360; WCAG 2.5.8 asks 24, and there is 1 px between squares. No other control chooses a head (the list is text only).
Fix: previous/next layer and head buttons, or two selects, beside the map.

### Low: the live region reads the whole panel at every arrow press
src/hood/HeadMap.tsx:95. `role="status"` is atomic and wraps heading, both shares, six rows and their labels (full text in probe_ui.mjs 3d), on top of the focused button's own name. Over 384 squares that is very long.
Fix: move role="status" to a short visually hidden line (head, the two shares, top item), or drop it and rely on the button name.

### Low: crosses under 3:1 on the mid-toned squares
src/hood/HeadMap.tsx:44-50 (colour switch at 0.45). White × on head (2,6) is 2.61:1, on (5,8) 2.78:1 (both are among the seven). The worst possible mix is 2.45:1.
Fix: give the × a dark/light halo (text-shadow), or draw it in a fixed colour on a small white chip.

### Low: two statements in the texts
- public/hood/words.json:52 and the reply under it: "the rhythm is as close to the written one as before" has no claim, is not in the data file or the guide. The harness does support it (melody.onset_f1_100ms median base 0.701, read7 0.715 in the Russian jazz; English 0.726 / 0.713). Export it and claim it, or say "we think".
- words.json:148 "average over the 64 words of the song": 64 is the count of sung groups, where prepositions are joined to the next word ("впланшете"); the recogniser counts 67 words. Say "64 sung words" or similar. Very minor.

### Nit: a test that can hardly fail
src/hood/hood.test.tsx:61-65: a piece with no `word` renders as “x” in “” , which matches neither `undefined` nor empty. Assert that piece and stress tokens have a word.

## Checked and right
- A fresh `numbers()` from trace.pt equals both committed data files.
- Frame windows of `moments()` equal attention_heads.py's `int(a*12.5)` for all 64 words.
- Token layout: header 9 tokens, lyrics 269, voice slot, caption; our word is фл / э / stress / шки; the seven off heads are ACE's list and also the top seven by `follow` in heads.json; C matches arms.json and p1.out's "seven largest non-reading"; 3 and 6 times less match p1.out.
- Song table, tune numbers and shuffled baseline match tune.json, harness files and generator.md.
- songs/umka-jazz/steps/recording.m4a is take chiA_s6 (correlation 0.999, lag 0), so the word times apply to it; words_A matches base_s6.
- Leaving the start page pauses both audio elements (removed from the DOM); switching language keeps playback and state; one sound at a time on the start page.
- Page 1 excerpt loops; player and engine survive the language switch (by code).
- No sideways scroll at 320 px on front, start and page 1.
- Map arrows do not move the music; edges are held.
- Lesson.tsx/Deck.tsx: CheckAnswer moved unchanged; `place` is optional and the lesson/song behaviour is the same without it (by diff and typecheck; their own tests not run, per the brief).
- Front-page link and routes.
- Not checked: listening by ear; a real screen reader; the sound of B at 0:04.

## Files written (all in this folder unless said)
progress.md, report.md;
probe_numbers.py (export reproduces; windows match);
probe_audio.py (recording is chiA_s6);
probe_ui.mjs (clip test hole, unmount, focus ring, live region, no sound, 320 px) with map-unfocused.png, map-focused.png, words-320.png, p5-front-320.png, p5-start-320.png;
probe_phone.mjs with phone-tap-360.png, phone-tap-390.png (panel off screen);
probe_mutation.py (tests pass on corrupted data; its copy is in the session scratchpad);
vite.log. The e2e run itself wrote its usual git-ignored playground/test-results/.
