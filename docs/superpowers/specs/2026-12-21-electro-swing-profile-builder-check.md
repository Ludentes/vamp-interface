---
status: live
topic: music-generation
---

# Electro-swing profile design: builder's open questions

A builder's check of `2026-12-21-electro-swing-profile-design.md` against the code in `scripts/music_spec/`,
`scripts/music_symbolic/`, the cover scripts in `exp_output/ace_*_cover/scripts/` and
`exp_output/final_v3/scripts/render_guides.py`, and the research report
`docs/research/sources/2026-12-21-jazz-style/report.md`. Only the questions where a wrong guess would change the
plan are listed, most important first.

## Which accompaniment goes into the guide that ACE covers?

**Question.** Does the cover guide carry the new electro-swing texture, drums included, or does it keep the
current cover setup?

**Why it matters.** The design puts the texture in `accomp.py` and the drums in their own stem, mixed in
`stages_audio.py`. But the cover guides are not the build's mix. They come from
`exp_output/final_v3/scripts/render_guides.py`, which takes the build's dry vocal and adds one of three things:
- `--acc steady`, its own synthetic bass, arpeggio and pad. This is the default and the recommended RU setting.
- `--acc build`, the build's `*_piano.flac` stem only.
- `--acc none`, nothing.

None of the three would pick up a drum stem. If the answer is "the electro-swing texture goes into the guide",
the plan has to cover:
- a new `--acc` mode in `render_guides.py`, or the build's full mix as the guide;
- a decision on how loud the drums are in the guide;
- a copy check that the numpy kick and clap don't leak into the take. The RU report already flags leakage as a
  risk at K=2, and these sounds would leak audibly.

The spike's "measure on the drums" also only makes sense if the guide has drums. If the answer is "keep the
steady accompaniment and let the caption supply the groove", then the texture only matters for listening to the
guide. It drops off the critical path and is built last.

## Is the 0.3 push cap per line or per song?

**Question.** `pushed stressed / all stressed ≤ max_push_share` is listed under `validate_rhythm`, and that
function works line by line. Is the cap meant per line, or over the whole song (or per section)?

**Why it matters.** The Umka v3 lines have 3 or 4 stressed syllables: 4 in the verse and chorus, 3 in the bridge.
With a per-line cap of 0.3:
- a 3-stress line can take no push, because 1/3 > 0.3;
- a 4-stress line can take one.

So the design's own test case ("an electro-swing line with two pushes passes") could never occur in this song.
The bridge could not push at all. The same choice decides what `rhythm_feasible` searches for, because that
search is per line and runs at the plan stage. It also decides where the check lives: a song-level cap needs a
check after the per-line loop and a message naming syllables across lines. The research's 0.3 is a corpus share
(rock SQ 0.228 over 10,433 syllables), which reads as a song-level figure.

## Which chord is a pushed note sung against?

**Question.** A pushed syllable sounds half a beat or a beat before the chord change it belongs to. In
`validate_surface`, is its pitch checked against the chord at its onset (today's `chord_at(x[0])`) or the chord
at its felt position? Do chord changes push with it: the chord symbol, and the stab and bass in the
accompaniment?

**Why it matters.** The research says a pushed syllable "often makes it a chord tone of the next chord". It also
lists pushed chord changes as standard swing arranging. The design lists the push rule's consumers as rhythm,
score_spec text/rhythm, phrase_check and align, but not `validate_surface` or `score_spec.harmony_scores`.
- **If left as is:** a natural anticipation, sung as a tone of the next chord, is judged against the old chord.
  Either it is rejected as an unprepared non-chord tone, or the composer learns to avoid the next chord's tones
  on pushes. Then the push is held as a clash when the change lands under it.
- **If the felt chord applies:**
  - `validate_surface` needs the push rule too;
  - so do the tendency-tone checks (the "seventh falls" chord) and the downbeat dissonance check;
  - the accompaniment has to decide whether the stab and bass anticipate as well;
  - the "no stab note clashes with the melody" test has to define which chord the clash is measured against.

This changes the surface stage's rules and the brief, and it adds tests.

## Smaller points the builder can settle (not blocking)

- Running the stabs through Pianist Transformer (chord asynchrony, pedal) or writing them straight to MIDI. The
  guide must be built with `--tempo flat` anyway (`render_guides.py` requires it), and the numpy drums sit on the
  grid. Deterministic stabs, with no pedal, are the obvious choice.
- Which copy of `run_cover.py` (en or ru) gets the caption template.
- Whether pushes onto beats 2 and 4 count. The rule says weight ≥ 0.5, so they do. The brief steers pushes to
  1 and 3. The research's "≥ 0.7 of pushes before 1 or 3" warning was dropped, which seems deliberate.
