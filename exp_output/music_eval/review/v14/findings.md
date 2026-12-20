# v14 review findings (correctness only)

Confirmed (repro: exp_output/music_eval/review/v14/repro_clicks.py):
1. clicks(): a click at block offset 0..23 is never detected (residual sliced `[order:]`, lfilter has zero state so the first
   `order` outputs are dropped). Injected at offset 10, 23, 0: no hit; offset 24, 100, 2047: hit. ~1.2% of clicks missed.
2. clicks(): `range(0, len(ch) - block, block)` skips the final block (when len is an exact multiple of block the whole last
   full block; otherwise the partial tail). Click at 39*2048+100 of a 40-block file: no hit; click in partial tail: no hit.
   Up to 2047 samples (~46 ms) unchecked; harmless statistically, but wrong.
   Fix for 1+2: run blocks with overlap (hop=block-order, take e[order:]) and use range(0, max(len-order-1,1), hop), with the
   tail block taken as ch[b0:] if len>order*2; or compute LPC per block but filter ch[b0-order:b0+block].
Not bugs (verified): stereo same click merges to one event; silence+click and quiet-bed click detected; clean synthetic
music gives 0 hits; runtime 2.1 s for 3 min 44.1k stereo (synthetic); dtype fine (cast to float64).
Minor: in the dedup loop `last = t` is updated for every hit, so a train of hits spaced <10 ms collapses to one event
(intended-ish; only the first is counted).

Structure (repro_structure.py): no off-by-one found; lead/trail frame counts are consistent (6 s trail -> 5.95 s because
the last frame is centred). Minor: all-silent input reports leading=trailing=duration+0.05 (10.05 for 10 s, double counted)
and longest_dead_air_s=0, so dead_air passes; the file still fails vocal_present and trailing_silence, so the gate verdict is right.
Cosmetic fix: if no loud frame, set lead=len(silent), trail=0 or dead_air=duration.

Gates: check() returns failed and failed_quality correctly (repro_structure.py last line). evaluate.py flatten/summary_md
read only checks/failed and g.get('tier') - fine; analyse_validation.py reads only gates['failed'] - fine. 35 tests pass.
Note: batch CSV exposes only gate.failed (includes content gates), not failed_quality - a design gap, not a bug.
