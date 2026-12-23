#!/usr/bin/env bash
# Wait until no other song build uses the singing engine: no running build script and no OuHeadless, two checks 30 s apart.
# Only looks; never stops anything. Matches real processes by their arguments, so a shell that merely mentions the names
# (another waiter) does not hold us, and our own waiting does not hold others.
busy() { for p in /proc/[0-9]*; do a=(); mapfile -d '' -t a < $p/cmdline || continue
  case "${a[0]:-}" in *bash|*/sh|sh|*dotnet) case "${a[1]:-}" in build.sh|*/build.sh|*OuHeadless.dll) echo "${p#/proc/}: ${a[*]:1:3}";; esac;; *OuHeadless) echo "${p#/proc/}: ${a[0]}";; esac; done 2>/dev/null; }
free=0; while [ $free -lt 2 ]; do b=$(busy); if [ -n "$b" ]; then free=0; echo "$(date +%T) engine busy: $b"; else free=$((free+1)); fi; [ $free -lt 2 ] && sleep 30; done
echo "$(date +%T) engine free"
