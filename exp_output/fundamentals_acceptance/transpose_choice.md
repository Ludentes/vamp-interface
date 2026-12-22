Transpose choice (coordinator ruling: build rule --tessitura 67, median G4, with the vocal floor at or above E4 = MIDI 64,
ACE's Russian voice lifts notes below about E4). Notes below E4 in the draft's melody at each shift, from
scripts.music_spec.spec.load_draft:
- blues (63-75, median 68): tess 67 gives -1 (floor D4, 2 notes under E4); +1 is the nearest shift with the floor at E4
  (64-76, median A4, top E5, 0 under). Chosen +1.
- jazz (58-72, median 63): tess 67 gives +4 (floor D4, 9 notes under E4). +5 is the highest the singer window allows
  (63-77, median G#4, top F5, 3 notes under E4). Chosen +5. +6 would put the top at F#5, outside the window (<= 77).
- modal (68-75, median 72): tess 67 gives -5 (floor D#4, 8 under); -4 gives floor E4 (64-71, median G#4, 0 under). Chosen -4.
The earlier blues build at -1 (cover/builds/blues_ru_a1_tr-1_*) is superseded; kept.
