# Step: checks

**Chosen.** Four checks, run by `../run_checks.sh` for both versions, outputs in `../checks/`:
the staged composer's validators, `score_spec`, `phrase_check`, and our own `check_rules.py` (the brief's rules in seconds,
plus: no one-note phrase, no phrase ending on a note shorter than a quarter).

**Result.** See `../report.md`. The old song breaks 50 of the hard rules in the same script, so the script can fail.

**Alternatives.** Rules in beats would be simpler, but a length that is fine at 132 bpm is a drone at 60.

**What no check says.** Whether the strut is fun, whether it barks once a voice sings it. That is the listener's.
