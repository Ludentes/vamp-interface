---
status: live
topic: music-generation
---

# Final songs on lyrics v3 and v3b: results

The four Umka songs (main «Умка светит для тебя» / "Umka keeps the light for you", alternative «Умка, я здесь» /
"Umka, I'm here", each in EN and RU) were composed with the staged composer, rendered with ACE-Step 1.5 in plain
and cover modes, and measured with harness v1.4. Full report: `exp_output/final_v3/report.md`; picks in
`exp_output/music_symbolic/finals/umka_v3*`; blind pack `exp_output/song_spec/listening/final-v3-2026-12-21/`;
verification guide `docs/runbooks/music-final-songs-v3-verification.md`.

## Findings

- **No take passes every gate** (0 of 317). The most common failure is the provisional start-level gate: ACE
  opens the main song sparsely (−4 to −6 dB, against −13 dB for the old reference).
- **The opening and the gaps are fixed relative to the old ACE reference:** first vocal at 4–14 s (was 40–45 s),
  no gap over 7 s (was 25.7 s).
- **One melody serves both languages.** The EN draft fed to the RU run (`--reuse`) kept harmony and pitches; only
  rhythms changed where stress differs (main 14/24 rhythms equal, alternative 18/24).
- **Cover mode works for English:** EN cover picks reach kappa 0.68 / 0.51 (0.76 / 0.69 against the breath-free
  score) with recall 0.86–0.91. Cover strength 0.7–1.0 made little difference.
- **Cover mode does not work for Russian yet:** kappa 0.14–0.32 on every guide, strength and caption. For RU the
  plain ACE takes are better (recall 0.86–0.89).
- **ACE holds this voice at about F#4–G4.** An E4 guide makes it re-pitch the tune, which costs melody and adds
  ringing (14 dB). A G4 guide fixed the main EN song (kappa 0.58–0.67, ringing about 10 dB) but hurt RU and the
  alternative EN song. Vibrato, a reference vocal, piano or no accompaniment did not fix the ringing.
- **Composer bugs on 24-line songs** (repeated-section chords, forced one melody per section, `ending()` treating
  an unpunctuated line as closing) were fixed with regression tests in `tests/music_spec/test_staged_v3.py`.

## Expected best per song, by the harness

- main EN: the cover;
- main RU: plain, or the drums take;
- alternative EN: the cover (plain if the ringing bothers);
- alternative RU: plain.

Kirill's blind ratings decide; the harness ranking is a prior.

## Open

- Russian covers: a Russian-voiced timbre reference, the "lengthen" stress mode on skipped words, the 2-bar hook
  draft `v3b_en_c3`.
- Main-song opening level.
- A lower sung voice needs a lower-voiced reference recording, or the symbolic route.
