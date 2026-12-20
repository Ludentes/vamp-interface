#!/usr/bin/env bash
# Probe p6: build_guide.sh's "${targs[@]}" with an empty array under set -u (bash >= 4.4 accepts it).
set -uo pipefail
bash --version | head -1
TESS=; tess=${TESS:-}; targs=(); [ -n "$tess" ] && targs=(--tessitura "$tess")
printf '[%s]' a "${targs[@]}" b; echo "  <- empty TESS: no stray empty arg"
tess=66; targs=(); [ -n "$tess" ] && targs=(--tessitura "$tess"); tag=c1${tess:+_t$tess}
printf '[%s]' a "${targs[@]}" b; echo "  tag=$tag"
