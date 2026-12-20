#!/usr/bin/env bash
# Probe 2: score every draft with the parent commit (worktree /tmp/wt-chords at 0e43b96^) and with HEAD; diff.
# Run from the repo root: bash exp_output/song_spec/review/repro-chords/p2_score_regression.sh
set -e
REPO=$(git rev-parse --show-toplevel)
OUT=$REPO/exp_output/song_spec/review/repro-chords/p2_out
mkdir -p "$OUT"
[ -d /tmp/wt-chords ] || git worktree add /tmp/wt-chords 0e43b96^
DRAFTS=$(ls "$REPO"/data/song_spec/drafts/*/*.abc)
(cd /tmp/wt-chords && uv run --no-project --with pronouncing python -m scripts.music_spec.score_spec $DRAFTS --out "$OUT/before.json" > "$OUT/before.txt" 2>&1)
(cd "$REPO" && uv run --no-project --with pronouncing python -m scripts.music_spec.score_spec $DRAFTS --out "$OUT/after.json" > "$OUT/after.txt" 2>&1)
python3 - "$OUT/before.json" "$OUT/after.json" <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
sa, sb = json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True)
print("identical" if sa == sb else "DIFFERENT")
if sa != sb:
    import difflib
    for l in difflib.unified_diff(json.dumps(a, sort_keys=True, indent=1).splitlines(), json.dumps(b, sort_keys=True, indent=1).splitlines(), lineterm="", n=1):
        print(l)
PY
diff "$OUT/before.txt" "$OUT/after.txt" && echo "stdout identical"
