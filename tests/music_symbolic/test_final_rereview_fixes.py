"""Final re-review fixes (final-rereview.md N1, N2, N6): a sung alteration of a written tension is a failure, not
"blocked"; the blocked counts reach the build report; a late vocal fails qc; the jazz minor outro.
CPU only.

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_symbolic/test_final_rereview_fixes.py -q
"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests/music_symbolic"))

import test_patterns as tp  # noqa: E402
from test_final_review_fixes import _draft  # noqa: E402
from test_texture_build import _ctx  # noqa: E402

from scripts.music_symbolic import build, patterns as P, qc  # noqa: E402
from scripts.music_symbolic.score import build_song  # noqa: E402
from scripts.music_symbolic.stages_audio import expected_piano_onsets  # noqa: E402

CHORDS = "Dm7 | G7b9 | G7b9 | Cmaj7 | Dm7 | G7b9 | G7b9 | C6"


def _rules(pitches, chords=CHORDS):
    with tempfile.TemporaryDirectory() as d:
        spec = tp.lead(Path(d), "two_five", key="C", style="jazz_standard", bpm=120, chords=chords, pitches=pitches)
        song = build_song(spec, transpose=0)
        notes = P.play(song, "jazz_swing", "comp", P.comp)
        r = P.check_rules(song, notes, [], "jazz_swing")
        return r, P.rules_broken(r)


# ---------------------------------------------------------------- N1
def _eight(sym):
    return " | ".join([sym] * 8)


# (chords, melody pitch, the written tension is contradicted by the sung neighbour?)
N1_CASES = {
    "natural 9 over 7b9": (CHORDS, "A4", True),
    "13 over b13": (_eight("G7b13"), "E4", True),
    "11 over #11": (_eight("C7#11"), "F4", True),
    "major 3rd over m11": (_eight("Cm11"), "E4", True),
    "b7 over maj13": (_eight("Cmaj13"), "Bb4", True),
    "b3 (chord tone) over m9": (_eight("Cm9"), "Eb4", False),
}


@pytest.mark.parametrize("name", list(N1_CASES))
def test_a_sung_neighbour_outside_the_chord_is_a_failure_a_chord_tone_only_blocks(name):
    chords, pitch, contradicted = N1_CASES[name]
    r, broken = _rules([(pitch,) * 4, (pitch,) * 4], chords=chords)
    assert r["written_tensions"] >= 1
    if contradicted:
        assert r["written_tensions_blocked"] == 0, r
        assert r["written_tensions_sounded"] < 1.0 and "written_tensions_sounded" in broken
    else:
        assert r["written_tensions_blocked"] >= 1, r
        assert "written_tensions_sounded" not in broken


# ---------------------------------------------------------------- N2
def test_blocked_counts_reach_the_build_report(tmp_path):
    _draft(tmp_path, "blues", tp.LINE)
    ctx = _ctx(tmp_path / "blues.abc", tmp_path / "out")
    rep = build.stage_score(ctx)
    assert set(rep["blocked"]) >= {"guide_tones_blocked", "written_tensions_blocked"}
    assert rep["blocked"]["guide_tones_blocked"] == rep["rules"]["guide_tones_blocked"]
    assert rep["rules"]["guide_tones_missing"] == 0


# ---------------------------------------------------------------- N6
@pytest.mark.parametrize("extra_ms", [0, 30, 60, 100, 200])
def test_late_vocal_fails_vocal_piano_sync(tmp_path, extra_ms):
    _draft(tmp_path, "two_five", tp.LINE)
    ctx = _ctx(tmp_path / "two_five.abc", tmp_path / "out")
    build.stage_score(ctx)
    shutil.copy(ctx.out / "midi/piano_score.mid", ctx.out / "midi/piano.mid")
    f = lambda q: q * 60.0 / ctx.song.spec.bpm
    sung = [v for v in ctx.song.vocal if v.kind in ("word", "cont", "melisma")]
    stems = ctx.out / "final/stems"
    stems.mkdir(parents=True)
    rng = np.random.default_rng(0)
    n = int((f(ctx.song.end_q) + 2.0) * qc.SR)

    def clicks(times):
        y = np.zeros(n, dtype=np.float32)
        for t in times:
            i = int(round(t * qc.SR))
            k = min(480, n - i)
            y[i:i + k] += (rng.standard_normal(k) * np.exp(-np.arange(k) / 80)).astype(np.float32)
        return y

    sf.write(stems / "two_five_piano.flac", clicks(expected_piano_onsets(ctx)), qc.SR)
    sf.write(stems / "two_five_vocal_dry.flac", clicks([f(v.onset) + extra_ms / 1000 for v in sung]), qc.SR)
    sh = qc.sync(ctx, f)["vocal_minus_piano_shared"]
    ok = sh.get("n", 0) > 0 and abs(sh["median_signed_ms"]) <= qc.THRESHOLDS["vocal_minus_piano_ms_max"]
    assert ok == (extra_ms <= 40)


def test_jazz_minor_key_outro_and_rules(tmp_path):
    chords = "Cm7 | Fm7 | Dm7b5 | G7 | Cm7 | Fm7 | G7 | Cm6"
    spec = tp.lead(tmp_path, "two_five", key="Cm", style="jazz_standard", bpm=120, chords=chords,
                   pitches=[("G4", "Ab4", "G4", "F4"), ("Eb4", "D4", "C4", "Eb4")])
    song = build_song(spec, transpose=0)
    names = [c.symbol for c in song.chords]
    assert names[-2:] == ["Fm7", "Cm6"] and names[-3] == "Cm6", names[-4:]     # style outro ivm7 - im6, added
    assert "Fm7 - Cm6" in song.form["outro"]
    notes = P.play(song, "jazz_swing", "comp", P.comp)
    r = P.check_rules(song, notes, [], "jazz_swing")
    assert P.rules_broken(r) == [], r
