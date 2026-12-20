#!/bin/bash
A=/home/newub/w/vamp-interface/docs/research/sources/2026-12-20-conditioned-vocal/web
for u in "$@"; do python3 /home/newub/w/vamp-interface/scripts/research/save_source.py "$A" "$u" >/dev/null 2>&1; tail -1 "$A/fetch-log.jsonl" | python3 -c "import json,sys;d=json.load(sys.stdin);print(d['http_status'],d.get('bytes'),d['slug'],d.get('error',''))"; done
