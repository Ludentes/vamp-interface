"""meter is the one source of metric weights, beats and bar lengths (composer-fundamentals design, *What music21 does
and what is deleted* in the meter slice; plan Task 19)."""
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PATTERN = re.compile(r"\bdef (weight|felt|felt_position)\(|\bMETERS\b|\bbeat_length\b|\bbeat_eighths\b")
# phrase_corpus.weight weights corpus notes from music21's own n.beat (an existing edge use, spec *Boundaries*)
ALLOWED = {("phrase_corpus.py", "def weight(n) -> float:")}


def test_meter_is_the_only_weight_source():
    hits = set()
    for p in sorted((REPO / "scripts/music_spec").glob("*.py")):
        if p.name == "meter.py":
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if PATTERN.search(line):
                hits.add((p.name, line.strip()))
    assert hits == ALLOWED
