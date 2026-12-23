#!/usr/bin/env bash
# One command per version of the English words: compose, check, wait for the singing engine, build the guides (normal and
# square), check the guides. Usage: version.sh VERSION [TRANSPOSE]    e.g. version.sh v3
# Reads exp_output/fundamentals_acceptance/jazz_en/umka_jazz_en_VERSION.en.txt. TRANSPOSE -3 is the Russian song's (E minor,
# median G4). Runs no covers. Exit: 0 all pass; 3 guides built, but something needs a look (see the last lines); 1 not built.
set -uo pipefail
cd /home/newub/w/vamp-interface; R=exp_output/pipeline_runs/2026-12-23-jazz-en; D=exp_output/fundamentals_acceptance/jazz_en
v=${1:?version, e.g. v3}; tr=${2:--3}; look=0; PY=.venv-music/bin/python
bash $D/run_checks_en.sh $v 2>&1 | tee $R/logs/checks_$v.log; rc=$?; [ $rc = 1 ] && { echo "NOT BUILT: see $R/logs/checks_$v.log"; exit 1; }; [ $rc = 0 ] || look=3
cp $D/umka_jazz_en_$v.en.txt $R/lyrics/
for n in jazz_en_$v jazz_en_${v}_square; do
  cp $D/$n.abc $D/$n.lead $D/$n.lyrics.json $R/drafts/
  bash $R/scripts/wait_engine.sh | tee -a $R/logs/wait_$n.log
  bash $R/scripts/build.sh $n $tr || { echo "BUILD FAILED $n"; tail -5 $R/logs/build_$n.log; exit 1; }
  $PY $R/scripts/check_guide.py $n || look=3
done
echo "VERSION $v built; $([ $look = 0 ] && echo all checks pass || echo 'some checks need a look (above)'). Word tables: $R/results/words_jazz_en_$v*.md"; exit $look
