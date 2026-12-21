"""Scorers on chord readings: the fair G3 in-key share, chord-tone fit, outer parallels held out, modal key drift,
phrase_check degrees (composer-fundamentals design, *Melody rules and the fair in-key share*; plan Task 11).

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec/test_scores_harmony.py -q
"""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import compose, phrase_check  # noqa: E402
from scripts.music_spec.harmony import parse_key  # noqa: E402
from scripts.music_spec.score_spec import gates, held_out_scores, score  # noqa: E402
from scripts.music_spec.spec import load_draft, pitch_class  # noqa: E402

LYRIC = "lang: en\n[verse]\nThe l+ight is l+ow.\nThe n+ight is sl+ow.\n"


def lead(tmp_path, key, chords, line1, line2):
    """A two-line, four-bar 4/4 lead sheet (8 eighths a bar) composed and loaded as a draft."""
    lyr = tmp_path / "t.en.txt"
    lyr.write_text(LYRIC, encoding="utf-8")
    text = (f"meter: 4/4\nkey: {key}\nbpm: 80\nlyrics: {lyr}\n% verse\nchords: {chords}\n"
            f"{line1}\n{line2}\n")
    abc, side = compose.build(text)
    (tmp_path / "d.abc").write_text(abc, encoding="utf-8")
    (tmp_path / "d.lyrics.json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
    return load_draft(tmp_path / "d.abc")


def secondary_dominant_melody(tmp_path):       # C# over A7, F# over D7: applied chords' thirds (old G3: 56 %)
    return lead(tmp_path, "C", "C | A7 | D7 | G7",
                "the:E4:2 light:G4:2 is:C5:4 low:C#5:8", "the:F#4:2 night:A4:2 is:F#4:4 slow:G4:8")


def mixture_melody(tmp_path):                  # Ab and Eb over Fm and Ab borrowed from C minor (old G3: 56 %)
    return lead(tmp_path, "C", "C | Fm | Ab | C",
                "the:E4:2 light:G4:2 is:C5:4 low:Ab4:8", "the:Eb5:2 night:C5:2 is:Ab4:4 slow:C5:8")


def dorian_vamp(tmp_path):  # D dorian: written K:Am (old G3 passed); the mode keeps it
    return lead(tmp_path, "D dorian", "Dm7 | G7 | Dm7 | G7",
                "the:D4:2 light:F4:2 is:A4:4 low:B4:8", "the:A4:2 night:G4:2 is:F4:4 slow:D4:8")


def random_chromatic(tmp_path):
    return lead(tmp_path, "C", "C | G | C | G",
                "the:C#4:2 light:D#4:2 is:F#4:4 low:G#4:8", "the:A#4:2 night:C#5:2 is:D#5:4 slow:C4:8")


def parallel_fifths_draft(tmp_path):           # G A B C over the basses C D E F: fifths at every chord change
    return lead(tmp_path, "C", "C | Dm | Em | F",
                "the:G4:2 light:G4:2 is:G4:4 low:A4:8", "the:B4:2 night:B4:2 is:B4:4 slow:C5:8")


OLD_MAJ = {0: 1, 2: 2, 4: 3, 5: 4, 7: 5, 9: 6, 11: 7}
OLD_MIN = {0: 1, 2: 2, 3: 3, 5: 4, 7: 5, 8: 6, 10: 7, 11: 7}


@pytest.mark.parametrize("key,table", [("C", OLD_MAJ), ("Cm", OLD_MIN), ("Eb", OLD_MAJ), ("F#m", OLD_MIN)])
def test_phrase_check_degree_unchanged(key, table):
    k = parse_key(key)
    t = pitch_class(k.tonic)
    song = phrase_check.Song("x", k)
    assert {pc: phrase_check.degree(song, 60 + (t + pc) % 12) for pc in range(12)} == \
        {pc: table.get(pc) for pc in range(12)}


def test_g3_fair_in_key_share(tmp_path):    # audit p1/p3 cases, as literal lead sheets
    assert gates(secondary_dominant_melody(tmp_path))["G3_key"] is None
    assert gates(mixture_melody(tmp_path))["G3_key"] is None
    assert gates(dorian_vamp(tmp_path))["G3_key"] is None
    assert "only" in gates(random_chromatic(tmp_path))["G3_key"]


def test_outer_parallels_reported_not_scored(tmp_path):
    s = score(parallel_fifths_draft(tmp_path))
    h = s["scores"]["harmony"]
    assert h["outer_parallels"] > 0 and "outer_parallels" not in s["means"]
    assert s["means"]["harmony"] == round(sum(v for k, v in h.items() if k != "outer_parallels") / 4, 4)


def test_modal_key_drift(tmp_path):            # a D dorian window estimated as C major / A minor is the same collection
    assert held_out_scores(dorian_vamp(tmp_path))["key_drift"] == 1.0
