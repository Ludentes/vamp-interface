"""The electro-swing brief's style limits must not change while the harmony theory moves to harmony (composer-
fundamentals plan, Task 8 Step 1b): the literal below is staged_run.style_limits(ELECTRO_SWING) captured on the tree
before Task 8 changed the cadence data it reads. Tasks 13, 28 and 32 keep it passing.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import staged_run  # noqa: E402
from scripts.music_spec.styles import ELECTRO_SWING  # noqa: E402

ELECTRO_BRIEF_BEFORE = (
    "\n- plan: meter 4/4, 115-130 bpm\n- plan: the bars of each lyric section add up to a multiple of 8\n- harmony: a dominant is a seventh chord (V7, not V); the ii is a predominant only as m7, ø7 or a minor triad\n- harmony: also dominants: bII7, bVII7\n- harmony: a closing cadence ends on a stable tonic form: in a major key maj; in a minor key m, m6, m7, maj (chord quality)\n- chord tones besides the chord's own, by quality: maj: 9, 13 (6), #11; dom: 9, 13 (6); m7: 9, 11; m6: 9; hdim7: 11, b13\n- blue notes (colour over tonic or dominant chords, passing by step elsewhere): major key b3, b5, b7; minor key b5\n- rhythm: pushes: a stressed syllable 1 or 0.5 eighth(s) before a beat, held over it (the next syllable not on that beat), counts as on the beat and is sung against the chord on that beat; at most 30% of the song's stressed syllables pushed\n- rhythm: a sung syllable lasts at least 0.11 s"
)


def test_electro_brief_unchanged():
    assert staged_run.style_limits(ELECTRO_SWING) == ELECTRO_BRIEF_BEFORE
