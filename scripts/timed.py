#!/usr/bin/env python3
"""Run a command and append how long it took, and on what machine, to a run's timing log. Standard library only.

    python3 scripts/timed.py --log RUN/logs/timings.jsonl --step voice_korob [--audio-seconds 38.4] [--note TEXT] -- COMMAND ...

The command's output and exit code pass through. Failed steps are logged too. gpu_peak_mib is the whole card, sampled every
0.2 s, so other programs count as well. Rule: every experiment step runs through this (docs/guides/timing-experiments.md)."""
import argparse, datetime, json, os, platform, subprocess, sys, threading, time
from pathlib import Path


def smi(field):
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip().splitlines() if r.returncode == 0 else []
    except (OSError, subprocess.TimeoutExpired):
        return []


def cpu():
    try:
        return next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--step", required=True)
    ap.add_argument("--audio-seconds", type=float)
    ap.add_argument("--note")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        ap.error("no command")
    gpu, peak, stop = smi("name"), [0], threading.Event()

    def watch():
        while not stop.is_set():
            peak[0] = max([peak[0], *(int(x) for x in smi("memory.used") if x.strip().isdigit())])
            stop.wait(0.2)
    w = threading.Thread(target=watch, daemon=True)
    if gpu:
        w.start()
    started, t = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), time.perf_counter()
    try:
        code = subprocess.run(cmd).returncode
    except OSError as e:
        print(f"timed: {e}", file=sys.stderr)
        code = 127
    wall = time.perf_counter() - t
    stop.set()
    d = {"step": a.step, "wall_s": round(wall, 3), "exit": code, "started": started, "cpu": cpu(), "cores": os.cpu_count(),
         "gpu": ", ".join(gpu) or None, "gpu_peak_mib": peak[0] or None}
    if a.audio_seconds:
        d |= {"audio_s": a.audio_seconds, "times_faster_than_playing": round(a.audio_seconds / d["wall_s"], 2) if d["wall_s"] else None}
    if a.note:
        d["note"] = a.note
    a.log.parent.mkdir(parents=True, exist_ok=True)
    with a.log.open("a") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main())
