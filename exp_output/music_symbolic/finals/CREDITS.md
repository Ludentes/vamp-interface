# Credits and licences: Umka songs, symbolic route (2026-12-20)

Vocal: CHiAKi (DiffSinger)

- **CHiAKi v1.8.1** (DiffSinger voicebank), rendered unmodified through OpenUtau's own DiffSinger renderer. Its
  terms (`terms.txt` in the voicebank) allow making and selling works and use inside singing-voice editors;
  extracting its weights to train, merge or port them is forbidden (not done). Credit line as above.
- **Salamander Grand Piano V3** by Alexander Holm, SFZ edition (sfzinstruments/SalamanderGrandPiano),
  licensed CC-BY 3.0. Credit: "Piano: Salamander Grand Piano by Alexander Holm (CC-BY 3.0)".
- **Pianist Transformer** (yhj137/pianist-transformer-rendering): the piano performance (velocities, timing,
  pedal); Apache-2.0.
- **sfizz** (SFZ player, `sfizz_render`): BSD-2-Clause.
- **OpenUtau** (headless, library use through our harness): MIT.
- Lyrics, melodies and chords: the vamp-interface song spec drafts listed in `README.md`; accompaniment, mix and
  master by `scripts/music_symbolic` (this repository).

Voice candidates `*_awata_*` only: "Vocal: Awata Weak (DiffSinger)", **Awata Weak DS v3** by HHS_kt
(github.com/hhskt/Awata_Weak), "Commercial Use of Voicebank Allowed: Yes", no other terms published; rendered with
the OpenVPI community vocoder it ships with, whose page allows commercial use of output. Not yet used in a final.

No RVC voice conversion is used: the only RVC voice we have (Sayano.pth) has no licence and is internal-test only.
