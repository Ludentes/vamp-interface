"""Our chord grammar emits spelled music21 chords (composer-fundamentals plan, Task 4; the swappable ruling:
our lead-sheet grammar stays and music21 never parses a symbol string; every later task reaches music21 chords only
through harmony.m21_chord).

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec/test_chord_spelling.py -q
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import harmony  # noqa: E402
from scripts.music_spec.spec import QUALITY_INTERVALS, SPELLINGS, parse_chord  # noqa: E402

# Copied (not loaded) from exp_output/composer_fundamentals_design/probes/d1_chordsymbol_coverage.json: the "sym" of
# every entry in its same (60), differ (12) and error (38) lists = 110.
D1_SYMBOLS = (
    'C', 'C+', 'C+7', 'C+9', 'C5', 'C6', 'C6add9', 'C7', 'C7#5', 'C7+', 'C7b5', 'C7sus', 'C7sus4', 'C7sus4b9', 'C9',
    'C9#5', 'CM', 'CM11', 'CM7', 'CM7#11', 'CM9', 'Cadd11', 'Cadd13', 'Cadd2', 'Cadd9', 'Caug', 'Caug7', 'Caug9',
    'Cdim', 'Cdim7', 'Cdom7', 'Cm', 'Cm11', 'Cm6', 'Cm7', 'Cm7b5', 'Cm9', 'CmM7', 'Cmadd2', 'Cmadd9', 'Cmaj',
    'Cmaj7', 'Cmaj7#11', 'Cmaj7#5', 'Cmin', 'Cmin11', 'Cmin7', 'Cmin9', 'Cminmaj7', 'Co', 'Co7', 'Csus', 'Csus2',
    'Csus4', 'Cø7', 'C7b9', 'C7#9', 'C7#11', 'C7b13', 'C7#9#11', 'C-', 'C-7', 'C-9', 'C11', 'C13', 'C69', 'CM13',
    'Cm13', 'Cmaj#11', 'Cmin13', 'Csus4b9', 'C13b9', 'C(add9)', 'C13sus', 'C13sus4', 'C6/9', 'C7+5', 'C7-5',
    'C7alt', 'C7b9sus4', 'C7sus4(b9)', 'C9+', 'C9+5', 'C9sus', 'C9sus4', 'Calt', 'Cm(M7)', 'Cm(add9)', 'Cm(maj7)',
    'Cm6/9', 'Cm69', 'Cm7-5', 'CmMaj7', 'Cma7', 'Cmaj11', 'Cmaj13', 'Cmaj9', 'Cmi', 'Cmi7', 'Cmmaj7', 'C°', 'C°7',
    'Cø', 'CΔ', 'CΔ#11', 'CΔ11', 'CΔ7', 'CΔ9', 'C7(b9,#11)', 'Cmaj7(#11)',
)


def interval_semitones(name: str) -> int:   # test helper; tests may import music21 (the boundary covers scripts/ only)
    from music21 import interval
    return interval.Interval(name).semitones


def test_d1_symbols_count():
    assert len(D1_SYMBOLS) == 110 and len(set(D1_SYMBOLS)) == 110


@pytest.mark.parametrize("sym", D1_SYMBOLS)
def test_spelled_chord_has_our_pitch_classes(sym):
    c = parse_chord(0.0, sym)
    assert {p.pitchClass for p in harmony.m21_chord(c).pitches} == set(c.pcs)


@pytest.mark.parametrize("q", sorted(QUALITY_INTERVALS))
def test_spelling_agrees_with_semitones(q):
    assert sorted(interval_semitones(n) % 12 for n in SPELLINGS[q]) == sorted(i % 12 for i in QUALITY_INTERVALS[q])


def test_d1_traps():
    assert harmony.m21_chord(parse_chord(0, "Bb7")).root().name == "B-"
    assert harmony.m21_chord(parse_chord(0, "Ebm7")).root().name == "E-"
    assert set(parse_chord(0, "C-").pcs) == {0, 3, 7}                       # our alias: minor, not C-flat
    assert 5 not in parse_chord(0, "G13").intervals                         # no added 11th
    assert {4, 7} <= parse_chord(0, "C69").intervals
    assert harmony.m21_chord(parse_chord(0, "C/E")).bass().name == "E"
    assert parse_chord(0, "G7(b9,#11)").spelling == ("P1", "M3", "P5", "m7", "m9", "A11")


def test_chord_fields_as_written():
    c = parse_chord(0, "Bb7/Ab")
    assert (c.root_name, c.bass_name) == ("Bb", "Ab")
    assert parse_chord(0, "F#m").bass_name == "F#" and parse_chord(0, "Ebbmaj7").root_name == "Ebb"


def test_music21_never_parses_symbols():   # a tripwire, not a proof (an aliased import evades it); reviewers check too
    assert "ChordSymbol(" not in Path(REPO / "scripts/music_spec/harmony.py").read_text()
