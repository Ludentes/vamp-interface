# Chord vocabulary review (0e43b96) progress

- 2026-12-20T08:57:04-06:00 started; read diff of spec.py/compose.py/to_musicxml.py/staged.py
- 2026-12-20T08:58:18-06:00 p1/p1b parse probes done: maj11/M11 drops 7th, +9 drops b7, unbalanced parens accepted, ambiguous Cb9/C#9 roots
- 2026-12-20T08:59:11-06:00 p2 scores identical before/after (54 drafts); p3 triad/pcs/bass identical for 2100 old-quality symbols
- 2026-12-20T08:59:52-06:00 found: load_draft swallows the chord-sidecar SidecarError after tokens are assigned -> silent fallback to native chords (to repro in p5)
- 2026-12-20T09:00:45-06:00 p4 native_symbol fuzz: 19250 symbols, all accepted by abc_native.CHORD, idempotent, root/bass/triad kept. p5 confirmed: sidecar chord mismatch -> load_draft silently uses native chords, score pass=True, no gate
- 2026-12-20T09:01:29-06:00 p6 MusicXML: valid round-trip read; fallback kinds lossy (m7b5->minor-seventh, m(maj7)->minor, 11/13 -> dominant, no degrees); flat-root alterations (Bb7b9, Bbm7b5) always fall back; Bbb13 root/text wrong. Worktree removed. Writing report.
- 2026-12-20T09:02:15-06:00 report written: exp_output/song_spec/review/subagent-review-chords.md (1 High, 3 Medium, 7 Low)
