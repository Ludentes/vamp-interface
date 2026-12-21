# Task 5 report: probes and ranking

Status: done.

What was done
- src/songfirst/pick.py: rank(takes) and take_row(result, checks, label) (builds a rank row from evaluate() result + gates.check()).
- src/songfirst/measure/probes/: pitch_motion.py (pitch_motion, pitch_motion_from_f0 pure core), guide_leak.py, note_register.py (note_register, pool, f0_of), line_melody.py, __init__.py.
- tests/test_pick.py (2), tests/measure/test_probes.py (5).

RED/GREEN: with pick.py and probes/ moved away, both test files failed at collection (ModuleNotFoundError: songfirst.measure.probes). After restoring: 6 passed (before adding the note_register/line_melody test); full suite 96 passed on CPU, no extras. Note: I wrote the source before the tests, then demonstrated RED by moving it away; the order was not strict TDD.

Rank rule: picks.py matches the brief exactly (sort key: skipped>0, len(failed gate-tier), kappa<0.5, len(failed provisional), -kappa, -recall). No difference. Additions: missing/None kappa, recall or skipped count as worst instead of raising. Failed gates of tier "content" are not counted (same as picks.py). Input dict keys: skipped, failed_gate, failed_provisional, kappa, recall (documented in the docstring). Old picks.py read `v["pass"]`; the new gates use status == "fail", handled in take_row (skipped gates do not count as failed).

Probes
- pitch_motion returns in_note_cents_median and held_vibrato_share (plus p90, band-share median, held_notes). Uses librosa pYIN (base dep, CPU), so tests run the real function on synthetic sines (flat 440 Hz: median < 2 cents; 5.5 Hz +-50 cent vibrato: share > 0.9). Pure core pitch_motion_from_f0 accepts any f0 track.
- guide_leak(take, guide, separate_fn=separate) returns mix_sim, vocal_sim, vocal_mfcc_dist_to_guide; separate_fn injectable (tested with a stub).
- note_register / line_melody take `f0=` injection (tested with a perfect f0 and a mido-built score); real f0 path uses separate + f0_track (models extra, lazy).

Dropped: CSV/CLI drivers and sys.path hacks; old-repo paths (render_guides.midi_notes replaced by pitch.read_midi_notes; score.json/guide JSON line spans replaced by a `line_spans_s` argument); acc_sim (accompaniment similarity, not in the brief's interface); matplotlib plot in line_melody (not a dependency); the old pitch_motion sep-cache lookup in the old repo (pitch_motion takes a dry vocal file).

Concerns: pitch_motion on a mix file needs the caller to pass a separated vocal first (no auto-separation). line_melody/note_register real paths are untested without the models extra. Scrub grep (names, home paths, old song name) is clean.

Fix round (review)
- rank: None for failed_gate/failed_provisional no longer raises (test added).
- test_take_row_counts_by_tier_and_status: fail gate counts, skipped does not, content-tier fail not a gate fail, provisional separate.
- pitch_motion_from_f0 binds f0 with np.asarray once; list input tested.
- Removed the __main__ CLI in pitch_motion.py; tests import load at top; split the two-statement line.
- Full suite: 98 passed.
