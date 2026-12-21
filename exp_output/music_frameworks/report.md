# Music frameworks comparison: report

Full write-up: `docs/research/2026-12-21-music-frameworks-comparison.md`. This archive holds the evidence:

- `probes/p1_music21_audit_cases.py` / `.json`: music21 10.5.2 on the fundamentals audit's failing cases plus a
  Roman-numeral pass over the approved draft `claude_en_A`. 28 of 29 pass.
- `probes/p2_algebraic_core_sketch.py` / `.json`: the algebraic core (intervals in Z^3 = fifths, octaves,
  quarter-tones; modes as translated windows on the line of fifths; meters as ordered partitions) expressing every
  audit device; 18 of 18 pass, meter weights identical to music21's.
- `probes/p3_music21_cost.py` / `.json`: import, parse and per-draft theory-pass times on the eight rated drafts,
  with the Roman numerals music21 assigns (shows the context-free over-labelling and the enharmonic-key quirk).
- `probes/p4_chordsymbol_sharp_roundtrip.py` / `.out`: sharp chord roots survive music21 MusicXML round-trip.
- `urls1.tsv` ... `urls5.tsv`: every URL fetched with `scripts/research/save_source.py`.
- `progress.md`: milestones, steers, a corrected false lead.

All probes: `CUDA_VISIBLE_DEVICES= nice -n 15 uv run --no-project --with music21==10.5.2 python -I <probe> [args]`.
