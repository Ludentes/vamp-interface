#!/bin/bash
# usage: batch_save.sh < list  (lines: url slug)
cd /home/newub/w/vamp-interface
D=docs/research/sources/2026-12-20-lyric-melody-prior-art
while read -r url slug; do [ -z "$url" ] && continue
  python3 scripts/research/save_source.py $D "$url" "$slug" | python3 -c 'import json,sys;e=json.load(sys.stdin);print(e["slug"],e["http_status"],e.get("bytes"),e.get("error",""))'
done
