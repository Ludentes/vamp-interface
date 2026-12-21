# Composer fundamentals audit: report

Doc: `docs/research/2026-12-21-composer-fundamentals-audit.md` (the full write-up; this is the archive summary).

Probes (read-only, CPU, `.venv-music/bin/python -I`), each writes a `.json` with its results:
- `probes/p1_harmony.py`: chord vocabulary and roles for 37 chromatic devices; validate_harmony on 18 cadence cases;
  validate_surface on 8 chromatic melody cases; scorer gates/harmony on 12 specs; ABC key change; renderer voicings
  for 23 chords.
- `probes/p2_rhythm_meter.py`: weight grids for 9 meters (both weight functions); plan meters per style; 22 rhythm
  cases (anticipations, tresillo, funk, rap, 6/8, hemiola, triplets, pickup); rhythm_feasible; rhythm scores; lead
  sheet build for 6 meters; build_song for 3/4, 6/8, 4/4.
- `probes/p3_form_modal.py`: blues AAB plan/harmony/group rule; modal key names; modal vamp cadences; held tonic after
  V–I; scorer on a Dorian vamp and a 4-bar-per-chord vamp.

Key findings: function from root only; G3 in-key fails chromatic/modal melodies; aug6 false flag; Picardy cadence 0;
held-tonic cadence break; no modes; pushes ES-only; no triplets/pickups/dense 16ths; blues AAB blocked; renderer 4/4,
two textures, no swing; ACE timesignature fixed "4" in `exp_output/ace_cover/scripts/run_cover.py` (ACE accepts 2/3/4/6).
Slices and acceptance order in the doc. Nothing written outside this directory and the sources archive except the doc,
topic index, changelog and backlog entry. Probe temp lyric files go to /tmp/cf_probe*/ (throwaway).
