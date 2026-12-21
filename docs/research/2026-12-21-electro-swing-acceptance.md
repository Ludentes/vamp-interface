---
status: live
topic: music-generation
---

# Electro-swing acceptance run: Render and covers (2026-12-21)

Plan: `docs/superpowers/plans/2026-12-21-electro-swing-acceptance-run.md`. Archive with every script, probe and number:
`exp_output/electro_swing/acceptance/` (compose stage `report.md`, render stage `report_render.md`, `progress.md`).
Listening set: `exp_output/music_symbolic/finals/mp3_electro_swing/` (git-ignored audio, README in git).

## Answer

- **The swing has to be in the guide.** ACE-Step 1.5 turbo does not swing from the caption: plain ACE measures 0.98
  to 1.07. In cover mode it copies the guide's timing. A guide swung at score level (1.5) gives covers that measure
  1.36 to 1.74, and the pushes survive.
- **Melody needs K=3 at this tempo.** The plan's K=2 cover loses notes on this 122 bpm melody (note hits 0.70 to
  0.87). K=3 holds them (0.85 to 0.93). The vocal timbre does not move toward the guide voice at K=3, but the
  accompaniment copies more of the guide's synthetic bass and stabs.
- **Pushes survive ACE.** In the seed-matched twin test, pushed covers land 58 to 88 % of their syllables at the
  push onset; twins land 12 to 25 % there and 67 to 88 % on the beat.
- **Whether the pushes sound better is not answered yet.** That is the blind pair test, waiting on listening.
- **The RU guide voice** pexp60 + `ru/x,ru/y` fix + vibrato is **confirmed by listening** (Kirill: baseline "very
  synthetic", pexp60fix "ok-ish", pexp60fixvib "decent"). EN uses pexp100 + vibrato (P1's preferred arm).

## Tessitura

The brief asked for two things that cannot both hold: the melody floor at or above F#4, and no higher than the v3
finals' range, whose top is C5. The drafts span exactly an octave (60 to 72), so a floor of F#4 puts the top at F#5.
Chosen: `--tessitura 67`, the v3 finals' rule (median G4, where ACE held this voice). That means transpose 0, G
minor as composed, vocal C4 to C5.

## Guides

- **Build:** from the score with the P1 voice configs, then vibrato added after the pitch load, then
  `guide.py --acc electro`.
- **Accompaniment:** the bass and stabs from the build, plus a kick on every beat and a clap on 2 and 4, 6.0 dB under
  the vocal. The tracked tempo is 121.6 bpm.
- **Melody on the guides:**
  - Note hits (median pitch within 50 c of the score note): 0.98.
  - P1's 15-cent note-fidelity gate fails (0.87 EN, 0.91 RU), on short notes at this tempo.
  - The kappa ceiling: the guide itself reads only 0.517 (EN) and 0.559 (RU), where DTW chance is about 0.50 on this
    narrow, repetitive melody. The acceptance floor of kappa 0.5 sits at the guide's own ceiling, so note hits
    carry the melody verdict and kappa is a floor in the ranking only.

## Timing spike

Four arms, EN, seeds 1 to 4, K=2:

| arm | swing | pushes at onset | note hits |
|---|---|---|---|
| plain ACE, electro_swing caption | 0.98–1.07 | chance | 0.04–0.16 |
| cover, straight guide | 1.00–1.05 | 0.38–0.94 | 0.66–0.78 |
| cover, phase-vocoder swung guide | 1.36–1.63 | 0.75–1.0 | 0.05–0.51 |
| cover, score-swung guide | 1.55–1.74 | 0.81–1.0 | 0.70–0.76 |

- **The phase-vocoder retime** damaged the guide's own vocal (note hits 0.50).
- **The score-level swing** (`scripts/swing_tempo.py` in the archive) replaces the flat tempo map with alternating
  eighth tempos. Every beat keeps its length, so the beats, the drums and the guide's start do not move; OpenUtau
  and the accompaniment render follow the map.
- **Diagnostic cells:**
  - A drier caption does not recover notes.
  - Starting the cover at K=3 recovers them.

## Covers

Score-swung guide, electro_swing caption, cover strength 1.0, seeds 1 to 8, at K=2 and K=3 per language.

| cell | kappa med | note hits med | recall med | pass all gates | pushes at onset | vocal MFCC to guide | accomp sim to guide |
|---|---|---|---|---|---|---|---|
| EN K=2 | 0.334 | 0.744 | 0.902 | 0/8 | 0.875 | 40.2 | 0.73 |
| EN K=3 | 0.477 | 0.863 | 0.886 | 2/8 | 0.875 | 39.1 | 0.80 |
| RU K=2 | 0.379 | 0.784 | 0.869 | 0/8 | 0.75 | 38.6 | 0.74 |
| RU K=3 | 0.467 | 0.887 | 0.877 | 2/8 | 0.75 | 37.1 | 0.83 |

For comparison, the vocal MFCC distance for P1's pexp100vib takes was 29.8 and for the P1 baselines 40.7: these
covers sit at baseline distance, so the vocal is not pulled toward Awata. Picks are ranked by no skipped lines,
fewest failed gates, kappa at least 0.5, fewest failed provisional checks, then note hits, then recall.

| language | pick | kappa | note hits | recall | ring dB | pushes kept |
|---|---|---|---|---|---|---|
| EN | K=3 seed 4 | 0.503 | 0.929 | 0.873 | 8.5 | 14/16 |
| EN | K=3 seed 7 | 0.526 | 0.855 | 0.918 | 8.3 | 14/16 |
| EN | K=2 seed 4 | 0.387 | 0.704 | 0.949 | 9.7 | 13/16 |
| RU | K=3 seed 4 | 0.524 | 0.924 | 0.891 | 7.6 | 7/12 |
| RU | K=3 seed 2 | 0.576 | 0.924 | 0.855 | 7.0 | 10/12 |
| RU | K=2 seed 2 | 0.431 | 0.835 | 0.836 | 7.5 | 10/12 |

## Pushes survive versus pushes sound right

The two tests answer different questions:
- **Do the pushes survive ACE?** The covers and the push-kept probe answer this.
- **How do the pushes sound?** The twin pairs answer this.

The no-push twin moves every pushed syllable onto its beat, with the same pitch and the same note end; in a
word-internal push the previous syllable is held. Everything else is kept identical, including the accompaniment
voicing. A probe checked the twin: 0 pushes remain, and only those syllables and the held notes differ.

Seed-matched twin covers for the top 4 picks per language:
- Pushed takes: 0.58 to 0.88 of the pushed syllables at the push onset, 0 to 0.08 on the beat.
- Twins: 0.12 to 0.25 at the old push onset, 0.67 to 0.88 on the beat.
- Note hits and swing match within each pair.

That separation also shows the timing probe is specific; on-beat controls alone had suggested it was noisy. There
are eight blind trials in `weak_beat_ab/`: the same 40 s excerpt (intro, verse 1, chorus 1), -16 LUFS, the pushed take
on side A in half of them. The key is in the archive's `results/weak_beat_ab_key.md`. The run tests one push device
only: the eighth anticipation onto beats 1 and 3, in the verses.

## Open

- The blind weak-beat listening (8 trials).
- A listening check on the K=3 takes for copied synthetic accompaniment.
- The RU twins ring more than their pushed takes (1.6 to 4.5 dB) while the EN twins ring less. With one take per seed,
  this cannot be told apart from seed noise.
- Score-level swing belongs in `scripts/music_symbolic/build.py` (today it is an archive script).
- Wider push devices (pickups, offbeat phrase starts, chorus pushes) belong in the fundamentals slices.
