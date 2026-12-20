"""Unit and calibration tests for the song-spec scorer (scripts/music_spec).

Run: uv run --no-project --with pytest --with pronouncing python -I -m pytest tests/music_spec -q
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import corrupt  # noqa: E402
from scripts.music_spec.align import align  # noqa: E402
from scripts.music_spec.lyrics import dictionary_problems, load_lyrics, parse_lyrics  # noqa: E402
from scripts.music_spec.score_spec import edit_sim, key_weight, score, select  # noqa: E402
from scripts.music_spec.spec import attach_sidecar, from_abc, load_draft  # noqa: E402

REF = REPO / "data/song_spec/reference/silent_night.abc"
LYR = REPO / "data/song_spec/lyrics"


@pytest.fixture
def ref():
    return load_draft(REF)


def test_reference_passes_every_gate(ref):
    r = score(ref)
    assert r["pass"], r["gates"]
    assert r["scores"]["text"]["stress_fit"] == 1.0
    assert r["scores"]["harmony"]["chord_tone_fit"] == 1.0


@pytest.mark.parametrize("name", ["silent_night.en", "umka.en", "umka.ru"])
def test_lyrics_files_agree_with_dictionaries(name):
    assert dictionary_problems(load_lyrics(LYR / f"{name}.txt")) == []


def test_russian_proclitic_joins_next_word():
    lyr = parse_lyrics("lang: ru\n[verse]\nК+од и м+у-зы-ка в т+акт\n")
    assert [s.text for s in lyr.syllables] == ["код", "и", "му", "зы", "ка", "втакт"]


def test_metric_weights():
    sixeight = load_draft(REF)
    assert [sixeight.metric_weight(t) for t in (0, 1.5, 0.5, 0.25)] == [1.0, 0.5, 0.25, 0.125]
    head = 'X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=60\nV: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n' \
           'V: Ins clef=treble name="Ins Melody" snm="Inst."\nK:C\nV: Vocal\n"C"c32|\nV: Ins\nZ|\n'
    four = from_abc(head)
    assert [four.metric_weight(t) for t in (0, 2, 1, 0.5, 0.25)] == [1.0, 0.75, 0.5, 0.25, 0.125]


def test_edit_sim_and_key_weights():
    assert edit_sim([1, 2, 3], [1, 2, 3]) == 1.0
    assert edit_sim([1, 2, 3], [1, 3]) == pytest.approx(2 / 3)
    c, g, a, am = 0, 7, 9, 9
    assert key_weight(c, False, c, False) == 1.0
    assert key_weight(g, False, c, False) == 0.5
    assert key_weight(am, True, c, False) == 0.3
    assert key_weight(c, True, c, False) == 0.2
    assert key_weight(2, False, c, False) == 0.0


# --- calibration: each corruption must lower the score it targets (YuE2 report's control idea)

def means(spec):
    return score(spec)


def test_displacement_lowers_stress_fit(ref):
    assert means(corrupt.displace(ref))["scores"]["text"]["stress_fit"] < means(ref)["scores"]["text"]["stress_fit"]


@pytest.mark.parametrize("seed", range(5))
def test_pitch_perturbation_lowers_shape_and_fit(ref, seed):
    a, b = means(ref)["scores"], means(corrupt.perturb_pitches(ref, seed))["scores"]
    assert b["melody"]["conjunct"] < a["melody"]["conjunct"]
    assert b["harmony"]["chord_tone_fit"] < a["harmony"]["chord_tone_fit"]


def test_chord_rotation_lowers_harmony(ref):
    a, b = means(ref)["scores"]["harmony"], means(corrupt.rotate_chords(ref))["scores"]["harmony"]
    assert b["chord_tone_fit"] < a["chord_tone_fit"]
    assert b["cadence"] < a["cadence"]


def test_flat_rhythm_lowers_rhythm_group(ref):
    assert means(corrupt.flatten_rhythm(ref))["means"]["rhythm"] < means(ref)["means"]["rhythm"]


def test_literal_repetition_is_penalised(ref):
    a, b = means(ref)["scores"]["melody"], means(corrupt.repeat_first_phrase(ref))["scores"]["melody"]
    assert b["literal_repeat"] < a["literal_repeat"]
    assert b["development"] < a["development"]


def test_gates_catch_lost_syllable_and_range(ref):
    assert score(corrupt.drop_syllable(ref))["gates"]["G1_lyrics"]
    up = score(corrupt.transpose(ref, 12))
    assert up["gates"]["G2_range"] is None and up["transpose_to_range"] < 0  # fits after transposing down
    wide = corrupt.transpose(ref, 0)
    wide.notes[0].pitch -= 20  # span beyond two octaves cannot be fixed by transposition
    assert score(wide)["gates"]["G2_range"]


def test_aligner_recovers_a_passing_alignment(ref):
    bare = from_abc(REF.read_text(encoding="utf-8"), "bare")
    lyr = load_lyrics(LYR / "silent_night.en.txt")
    lines = align(bare, lyr)
    assert lines is not None
    spec = attach_sidecar(bare, {"lines": lines}, lyr)
    r = score(spec)
    assert r["pass"], r["gates"]
    assert r["scores"]["text"]["stress_fit"] >= 0.9


def test_aligner_refuses_too_few_notes(ref):
    lyr = load_lyrics(LYR / "silent_night.en.txt")
    short = corrupt.drop_syllable(ref)
    for _ in range(5):
        short = corrupt.drop_syllable(short)
    assert align(short, lyr) is None


def test_selection_is_lexicographic():
    def r(name, t, m, h, y, ok=True):
        return {"name": name, "pass": ok, "means": {"text": t, "melody": m, "harmony": h, "rhythm": y}}
    res = [r("a", 0.90, 0.5, 0.5, 0.9), r("b", 0.97, 0.6, 0.6, 0.1), r("c", 0.95, 0.7, 0.4, 0.5),
           r("d", 1.0, 1.0, 1.0, 1.0, ok=False)]
    sel = select(res)
    # a is outside the text band (best 0.97); c is within; c beats b on melody, b beats c on harmony
    # within band? melody band keeps c only (0.7 vs 0.6 > 0.05) -> winner c
    assert sel["winner"] == "c"


def test_syllable_boundary_inside_a_word_is_free(ref):
    import copy
    s = copy.deepcopy(ref)
    # "Si-lent" sung as "Sil-ent": same word, same count -> still passes G1
    toks = [n for n in s.notes if n.token not in ("_",)]
    toks[0].token, toks[1].token = "sil", "ent"
    assert score(s)["gates"]["G1_lyrics"] is None
    toks[1].token = "ant"  # a different word must fail
    assert score(s)["gates"]["G1_lyrics"]


def test_compose_splits_ties_and_places_chords():
    from scripts.music_spec.compose import build
    from scripts.music_spec.spec import from_abc
    lead = """meter: 4/4
key: C
bpm: 60
lyrics: x.txt
% verse
chords: C | F G
a:E4:6 b:F4:4 ~:6
"""
    abc, side = build(lead)
    s = from_abc(abc)
    # the 4-eighth note crosses the barline: one note, tied, lasting 2 quarters
    assert [(float(n.onset), n.pitch, float(n.dur)) for n in s.notes] == [(0.0, 64, 3.0), (3.0, 65, 2.0)]
    assert [(float(c.time), c.symbol) for c in s.chords] == [(0.0, "C"), (4.0, "F"), (6.0, "G")]
    assert side["lines"] == ["a b"]


def test_compare_self_similarity_is_one(ref):
    from scripts.music_spec.compare import similarity
    assert similarity(ref, ref) == {"melody": 1.0, "chords": 1.0, "rhythm_f1": 1.0}
