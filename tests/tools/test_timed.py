import json, subprocess, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
def run(out, *cmd, extra=()):
    return subprocess.run([sys.executable, str(REPO / "scripts/timed.py"), "--log", str(out), "--step", "x", *extra, "--", *cmd], capture_output=True, text=True)
def test_writes_time_machine_and_passes_output_through(tmp_path):
    f = tmp_path / "logs/timings.jsonl"
    r = run(f, sys.executable, "-c", "import time;time.sleep(.3);print('hi')", extra=("--audio-seconds", "3", "--note", "n"))
    assert r.returncode == 0 and "hi" in r.stdout
    d = json.loads(f.read_text())
    assert d["step"] == "x" and .3 <= d["wall_s"] < 3 and d["exit"] == 0 and d["audio_s"] == 3.0 and d["note"] == "n"
    assert d["times_faster_than_playing"] == round(3 / d["wall_s"], 2) and d["cpu"] and "gpu" in d and d["started"]
def test_failure_is_recorded_and_returned(tmp_path):
    f = tmp_path / "t.jsonl"
    assert run(f, sys.executable, "-c", "raise SystemExit(3)").returncode == 3
    assert json.loads(f.read_text())["exit"] == 3
def test_missing_program_is_recorded(tmp_path):
    f = tmp_path / "t.jsonl"
    assert run(f, "no-such-program-xyz").returncode == 127
    assert json.loads(f.read_text())["exit"] == 127
def test_appends(tmp_path):
    f = tmp_path / "t.jsonl"
    for _ in range(2): run(f, "true")
    assert len(f.read_text().splitlines()) == 2
