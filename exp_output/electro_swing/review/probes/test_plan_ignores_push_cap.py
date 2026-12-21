"""Review probe: the plan stage's rhythm_feasible lets every line rely on pushes, but the song-level push cap
(max_push_share 0.3, checked only in validate_rhythm) then makes the song impossible. The plan passes; no rhythm
can pass.

Eight lines 'and a l+ong d+ay' (xx//), one bar each, electro_swing (one 8-bar verse). Straight, no 1-bar rhythm
puts both stresses on beats (rhythm_feasible without pushes is False, and with 2 stresses stress_on_beat 0.8
allows none off the beat), so every line needs at least one push: >= 8 of 16 stressed syllables = 50 % > 30 %.
Expected (fails now): validate_plan flags the plan (or rhythm_feasible accounts for the song cap).
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from scripts.music_spec import staged, styles  # noqa: E402

ES = styles.ELECTRO_SWING


def test_plan_passes_a_song_the_push_cap_makes_impossible(tmp_path):
    lyr = tmp_path / "short.en.txt"
    text = "".join("and a l+ong d+ay,\n" if i % 2 == 0 else "and a gr+ey w+ay.\n" for i in range(8))
    lyr.write_text("lang: en\n[verse]\n" + text, encoding="utf-8")
    L = staged.facts(lyr)
    assert all(l.pattern == "xx//" for l in L)
    pat = (False, False, True, True)
    # without pushes no rhythm exists for a line; with pushes one does
    assert not staged.rhythm_feasible(pat, "4/4", 1, ES.max_equal_run, ES.stress_on_beat, ES.max_short_share)
    assert staged.rhythm_feasible(pat, "4/4", 1, ES.max_equal_run, ES.stress_on_beat, ES.max_short_share,
                                  ES.push_offsets)
    a = {"style": "electro_swing",
         "plan": {"meter": "4/4", "key": "C", "bpm": 122, "climax_line": 1,
                  "lines": [{"bars": 1, "group": g} for g in ["A", "A'", "A", "A'", "A", "A'", "A", "A''"]]}}
    v = staged.validate_plan(L, a)
    min_pushes, stressed = len(L), sum(sum(l.stressed) for l in L)
    assert min_pushes / stressed > ES.max_push_share
    assert v, "the plan passes although every rhythm for it breaks the 30 % push cap"   # FAILS
