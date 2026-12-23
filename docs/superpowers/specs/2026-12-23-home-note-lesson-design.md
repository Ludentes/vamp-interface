# Home note lesson: short design

Path: bounded. The lesson page, the exporter and the variant builder are already in `playground/`; this adds one variant
and one lesson. Kirill, 2026-12-23: "Let's continue", answering "Shall I start with the home note lesson?"
Why this lesson first: `docs/research/2026-12-23-missing-theory-lessons.md`.

- **Question:** "What is the home note?" It comes before the dominant lesson, which uses the word "home".
- **One change:** each verse ends on the home note (E). In version B the last note of each verse (bars 10, 18, 34) is the
  next note up in the key (F#). Words, chords, rhythm, band and every other note stay the same.
- **Ruling: the note above, not the note below.** — D# under the chord of E minor sounds like a mistake, and the lesson is
  about "unfinished", not "wrong" — if B sounds too mild to Kirill, change the note in one place and rebuild.
- **Ruling: the chord stays home.** — one change at a time; the dominant lesson changes the chord — if wrong, a third
  version can change both.
- **Voice:** outside the changed notes B must be the same singing as A, or the ear compares two performances. Measure it
  after the build; if they differ, take the unchanged lines from A's recording, cut in the silences between lines.
- **Loop:** bars 31 to 34, the last line. Both languages.
- **Parts:** `variants.with_open_endings`, a field `"endings"` in `check_same_except`, recipe fields `open` and
  `open_base`, variant id `open-end` (last in the list, so the existing lessons' claims keep their numbers), lesson `home`,
  first in `index.json`.
- **Tests:** only those notes change; a draft with no line ending on home is refused; claims hold in both songs; the browser
  run covers the new lesson.

## Result (2026-12-23)

- The changed notes are sung right in both languages: median pitch 63.9 to 64.0 in A, 65.9 to 66.1 in B.
- Two builds of the same line are two performances (waveform correlation about 0 on unchanged lines), so B is A's recording
  with three phrases replaced (`playground/pipeline/voice.py`). In the files the site plays, A and B differ only there, plus
  bursts of 0.1 to 0.2 s of coding noise.
- **Found on the way: the Russian site sang the old v5 words** from 04:49 on 2026-12-23 until this fix, while the score and
  the lessons showed v6. The build folder held both songs' stems and the exporter took the first by name. Stems are now
  found by the draft's name, and a test compares each shipped voice with its build. The English song was not affected.
- **Review fixes:** chord blocks hidden in this lesson; the "Try your ear" question replaced (E also fits the middle's chords,
  so the old one had no clear answer); "home chord" and "home note" told apart in both lessons; B's last note matched to A's
  loudness (it was up to 2.4 dB louder, now within 0.6 dB); a voice that does not sing its lead is refused at export.
