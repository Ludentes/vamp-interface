"""Probe 3: Chord.triad / pcs / bass for every pre-commit quality x 21 root spellings x slash basses must match the parent.
Run: uv run --no-project --with pronouncing python exp_output/song_spec/review/repro-chords/p3_triad_same.py
(needs the worktree /tmp/wt-chords at 0e43b96^)"""
import json, subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
CODE = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
from scripts.music_spec.spec import parse_chord
OLD = ["", "m", "dim", "aug", "7", "maj7", "m7", "dim7", "m7b5", "sus4", "sus2", "6", "m6", "7sus4", "m(maj7)"]
roots = [l + a for l in "ABCDEFG" for a in ("", "b", "#", "bb", "##")]
out = {}
for r in roots:
    for q in OLD:
        for b in ("", "/E", "/Bb", "/F#"):
            s = r + q + b
            c = parse_chord(0, s)
            out[s] = [c.triad, sorted(c.pcs), c.bass, c.root, c.quality]
print(json.dumps(out))
'''
def run(tree):
    return json.loads(subprocess.check_output([sys.executable, "-c", CODE, str(tree)]))
old, new = run("/tmp/wt-chords"), run(REPO)
diffs = {k: (old[k], new[k]) for k in old if old[k] != new[k]}
print(len(old), "symbols;", len(diffs), "differ")
for k, v in list(diffs.items())[:20]:
    print(k, v)
