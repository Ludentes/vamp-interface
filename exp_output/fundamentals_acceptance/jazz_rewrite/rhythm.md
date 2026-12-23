# Rhythm picture

**v4:** same rhythm as v3.

**v3 change.** After the lyric review, the Slip ends 3 + 2 with an eighth of rest, not 2 + 2 with a quarter of rest: the weak last
syllable («-ки») moves off beat 3 and is shorter than the stressed one. In v3 the Slip is `~1, 2 1, 2 1, 2 1, 3 2, ~1`; the square
version is `2 2 2 2 1 1 3 2 ~1`; the song's last note is 3 eighths, not 4. Everything below describes v2 and otherwise still holds.

Designed before the words. 4/4 swing, 132 bpm, one eighth = 0.227 s. Direction from Kirill: a strut whose accent keeps
landing somewhere else in the bar, then a snap back to the beat; talky, nothing held; a plainer bridge.

Notation: one column per eighth. `/` accented syllable starts, `x` unaccented syllable starts, `-` still sounding, `.` rest.

| Cell | Bar 1 `1 & 2 & 3 & 4 &` | Bar 2 `1 & 2 & 3 & 4 &` | Lengths in eighths |
|---|---|---|---|
| **Slip** (A, first half) | `. / - x / - x /` | `- x / - x - . .` | ~1, 2 1, 2 1, 2 1, 2 2, ~2 |
| **Snap** (A, first answer) | `/ - x - / - x -` | `/ x / - - . . .` | 2 2 2 2, 1 1 3, ~3 |
| **Strut** (A, closing answer) | `/ - - x / - - x` | `/ x / - - . . .` | 3 1 3 1, 1 1 3, ~3 |
| **Smooth** (bridge) | `/ - x x / - x x` | `/ - - x - . . .` | 2 1 1, 2 1 1, 3 2, ~3 |

Each 8-bar A section is Slip + Snap, Slip + Strut. The bridge is Smooth four times.

## Why each moves

- **Slip.** One long-short pair (three eighths) said four times against a bar of eight. Accents fall on the "and" of 1,
  on 3, on the "and" of 4, then on 2: off, on, off, on, never the same place twice. The entry is late (the band has the
  downbeat alone) and the third accent is a push over the barline. It ends short, with a quarter rest.
- **Snap.** Four plain quarters answer it, then short-short-long. After the slipping accents the square beat is the event.
- **Strut.** The same square accents with dotted long-short steps, so the section's close differs from its middle.
- **Smooth.** Accents only on 1 and 3, long-short-short, stepwise notes. No pushes: the ear rests before the last A.

Every phrase stops at least three eighths before its closing barline, or a quarter before in Slip. Every short note has a neighbour: no cell has a
single note between two rests, and no phrase ends on a note shorter than a quarter.

## How it differs from the song named as a direction

Taken: only the idea that a repeated figure shifts against the bar and is then answered squarely. Ours: a two-syllable
long-short figure in groups of three eighths, starting after an eighth rest; four statements, then a full two-bar answer
of plain quarters; the answer is a full phrase with new words each time, not a title tag. Words, melody and chords are our own. The
comparison is from general knowledge of the style; I did not put the two scores side by side.

## Sets considered

| Set | Verdict |
|---|---|
| Slip + Snap + Strut, Smooth bridge | **Chosen.** Trochaic Russian speech fits long-short pairs, so accents shift without mis-stressing a word |
| Groups of three as three equal eighths (dactyls) | Rejected: a run of 12 equal notes sounds recited; the style allows 4 equal lengths in a row |
| Groups of five (3+2) | Rejected: an accent every 1.14 s leaves 1.8 syllables per second with two syllables per group, under the 2 per second rule |
| Slip in both halves | Rejected: with nothing square to answer it the shift stops being heard as one, and 24 of 60 stresses would be pushes (40 %, over the style's 30 %) |
| Everything on the beat | Kept as the contrast version, `jazz_ru_v2_square.lead` |

The first set I sketched, before the direction arrived (iambic lines with a pickup pair and a push into bar 2), was only
notes and is dropped.

## Limits

12 of 60 stressed syllables are pushed, 20 %; the `jazz_standard` limit (`max_push_share` 0.3) is not hit and nothing was
refused. Two Slips in a row would need about 0.4.

Tempo 132: at 120 this strut sits heavy and a two-beat rest lasts a full second; at 138 a swung off-beat eighth gets
under about 0.18 s, which is short for Russian consonants.
