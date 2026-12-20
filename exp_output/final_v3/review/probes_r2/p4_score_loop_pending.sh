#!/usr/bin/env bash
# Probe p4: score_loop.sh's pending rule on a mock tree (no harness run).
#  (a) a take whose harness run raised (evaluate.py writes <label>.error.txt, no <label>.json) stays pending forever,
#      so every 60 s pass re-runs the harness on it (and re-loads the aesthetics models for the batch);
#  (b) the real tree: results/harness/results.csv holds only the last batch's rows, not all JSONs.
set -u
T=$(mktemp -d)
mkdir -p "$T/takes" "$T/results/harness"
echo '{"status":"success"}' > "$T/takes/ok_s1.json"; echo '{}' > "$T/results/harness/ok_s1.json"
echo '{"status":"success"}' > "$T/takes/bad_s1.json"; echo 'Traceback' > "$T/results/harness/bad_s1.error.txt"
A=$T
for pass in 1 2 3; do
  ls $A/takes/*.json | xargs -n1 basename | sed 's/\.json$//' | while read t; do [ -f $A/results/harness/$t.json ] || echo $t; done > $A/results/pending.txt
  echo "pass $pass pending: $(tr '\n' ' ' < $A/results/pending.txt)"
done
rm -rf "$T"
R=/home/newub/w/vamp-interface/exp_output/final_v3/results/harness
echo "real tree: $(ls $R/*.json | wc -l) harness JSONs, results.csv rows: $(($(wc -l < $R/results.csv) - 1))"
