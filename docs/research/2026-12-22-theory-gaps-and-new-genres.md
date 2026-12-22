---
status: live
topic: music-generation
---

# Theory still missing, and what hip-hop, trance and metal would cost (2026-12-22)

Kirill asked: "Theoretical foundation wise what is left? How easy will it be to add hip hop, or trance, or heavy
metal?" This assessment is based on the fundamentals audit (`2026-12-21-composer-fundamentals-audit.md`,
master table) and on what the composer-fundamentals plan built (Tasks 1–42).

## Built

- Harmony on music21: Roman-numeral readings, applied chords, mixture, N6, augmented sixths, substitutes, cadences
  read on harmonic arrival, and a fair in-key share.
- Modes and scales as data. A key is a tonic plus a mode.
- Keys declared per section (a key change at a section boundary).
- Meter: one beat-weight scale; 2/4, 3/4, 6/8, 12/8, 5/4 and 7/8 groupings; triplets; pickups; lines of 1–8 bars.
- Syncopation as a measure and as style data (pushes, caps, density).
- Style profiles as data, form templates (AAB blues, AABA), and non-functional harmony (vamps, riffs).
- Performance: swing, shuffle and laid-back feel; a pattern engine (walking bass, boogie/riff bass, rootless
  comping, drum kits).
- The guide builder's carve-and-gate, which keeps a band from burying the voice.

## Still missing, by how much it limits new styles

- **Voice types.** There is one female range (A3–A5) and no male range, duet or backing harmony. Most hip-hop and
  metal vocals are male.
- **Instrumental sections.** Intros, breaks, builds, drops and solos are out of scope (Kirill's ruling for the
  acceptance songs). EDM and metal forms are built around them.
- **Dynamics and articulation.** The spec has no accents, staccato or crescendo, and the render uses fixed velocities.
  Builds, drops and palm-muting need them.
- **Modulation inside a section.** There is no pivot chord and no last-chorus lift written as a move; keys change only
  at section boundaries.
- **Melody craft.** Motif and sequence are not stage artifacts; repetition only comes from line groups.
- **Line density for ACE (new, 2026-12-22).** A sung line longer than about 11 s, or slower than about 1 note/s, loses
  its words in ACE (`2026-12-22-ace-cover-input-math.md`, *Blues words*). The composer needs this as a gate.
- Out of scope: non-12-TET.

## Hip-hop: hardest, because of the voice and not the theory

- **The theory is light.** Harmony is a 1–4 chord loop or a sample-style vamp (supported). Meter is 4/4, and
  16th-note and triplet flows are on the grid now.
- **New theory:**
  - flow as rhythm without pitch: rap placed on a 16th grid with stress on the beat;
  - rhyme schemes, including internal and multi-syllable rhymes, for RU and EN;
  - per-language rules for speed (syllables per second).
- **New texture:** boom-bap and trap drums (trap needs 32nd-note hat rolls and an 808 slide bass).
- **The real cost is the guide.** Our guide is a pitched synthetic singer, and rap is rhythmic speech. The guide needs
  a speech voice (TTS placed on the beat grid) or a near-monotone pitched line. Nobody knows how ACE cover mode treats
  a spoken guide: it reads pitch from codes 0 and 2, so a monotone guide may be fine. This needs a spike. Dense lines
  suit ACE's lyric alignment.
- **Estimate:** about 1 week, plus a spike on the guide voice.

## Trance: easiest on the theory side

- **Already supported:**
  - minor-mode vamps such as i–VI–III–VII as non-functional loops;
  - 4/4 at 132–140 bpm, which needs only a profile range;
  - an electronic texture, which electro-swing already has.
- **New:**
  - a 16th-note arpeggiator and gated pad pattern;
  - a four-on-the-floor kick with an off-beat bass;
  - a supersaw-like voice for the guide (or piano; ACE re-voices it anyway);
  - form: breakdown, build and drop.
- **Instrumental sections are the blocker.** A trance song is mostly instrumental. With the ruling as it stands, a vocal
  trance song is possible (verse, breakdown vocal, drop chorus with the vocal hook), but not the classic shape.
- **Vocal lines are long held notes,** but at 138 bpm a 4-bar line is 7 s, under the 11 s limit.
- **Estimate:** 2–3 days for a vocal trance song; add about a week if instrumental sections come into scope.

## Heavy metal: medium

- **Already supported:**
  - modes (Aeolian, Phrygian with bII, harmonic minor);
  - riff and ostinato parts;
  - power chords (`C5` parses);
  - odd meters for progressive metal;
  - fast tempos.
- **New:**
  - power-chord voicing (the voicer prefers thirds and stacks them);
  - palm-muted 8th and 16th chugs;
  - double-kick drums;
  - chromatic riff vocabulary;
  - a distorted-guitar guide voice.
- **Distorted guitars and cymbals are broadband noise at 3–8 kHz,** like the jazz kit. The carve-and-gate in
  `guide.py` exists for this case, and a voice-only guide is the safe default.
- **Clean, belted or male vocals:** needs the voice-type range. Growls and screams are not pitched and are out of
  scope.
- **Estimate:** 3–4 days for clean-sung metal, plus the male voice range.

## The pattern in all three

The music theory is not the bottleneck anymore. The fundamentals (modes, meters, syncopation, non-functional harmony,
patterns) cover most of all three styles. What costs the time:
1. what the guide singer can perform (rap, male voice);
2. the scope ruling on instrumental sections;
3. ACE acceptance per style, which this month showed is where most of the time goes: the right guide, the caption,
   word recall and groove.
