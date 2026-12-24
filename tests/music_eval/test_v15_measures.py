"""Test bench 1.5: repeatable pitch, a tune score per note, words that are only written differently.
Rules and reasons: docs/research/2026-12-24-measure-repair.md.

    bash scripts/music_eval/uvrun.sh python -m pytest -q tests/music_eval
"""
import numpy as np
import pytest

from scripts.music_eval import gates as G
from scripts.music_eval import pitch as P
from scripts.music_eval import sounds as SO

NOTES = [(1 + 0.5 * i, 1.45 + 0.5 * i, p) for i, p in enumerate([60, 62, 64, 65, 67, 65, 64, 62, 60, 67, 64, 60] * 3)]


def sing(notes, silent=0.0, scoop=0.0, late=0.0, shift=0.0, seconds=20):
    """A made-up voice: every note on pitch, its first `silent` share without a pitch, then a 0.1 s slide from
    `scoop` semitones below."""
    f = np.full(int(seconds * 100), np.nan)
    for a, b, p in notes:
        i0, i1 = int(round((a + late) * 100)), int(round((b + late) * 100))
        i0 += int((i1 - i0) * silent)
        m = np.full(i1 - i0, float(p + shift))
        n = min(10, len(m))
        m[:n] -= scoop * np.linspace(1, 0, n)
        f[i0:i1] = 440 * 2 ** ((m - 69) / 12)
    return f


# --- notes ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [{}, {"silent": .18}, {"silent": .18, "scoop": 1.5}, {"late": .08}, {"shift": 3}])
def test_a_right_tune_is_right_whatever_the_style(kw):
    r = P.melody(sing(NOTES, **kw), NOTES)
    assert r["notes_right"] == 1.0 and r["notes_readable"] == 1.0
    assert r["notes_right_shuffled"] < 0.5


def test_wrong_notes_are_counted_one_by_one():
    wrong = [(a, b, p + (2 if i % 4 == 0 else 0)) for i, (a, b, p) in enumerate(NOTES)]
    assert P.melody(sing(wrong), NOTES)["notes_right"] == pytest.approx(0.75, abs=0.001)


def test_unreadable_notes_are_reported_and_not_called_wrong():
    f = sing(NOTES)
    for a, b, _ in NOTES[::3]:
        f[int(round(a * 100)):int(round(b * 100))] = np.nan
    r = P.melody(f, NOTES)
    assert r["notes_right"] == 1.0 and r["notes_readable"] == pytest.approx(2 / 3, abs=0.001)


def test_no_readable_note_gives_zero_not_a_crash():
    r = P.melody(np.full(2000, np.nan), NOTES)
    assert r["notes_right"] == 0.0 and r["notes_readable"] == 0.0


# --- pitch reader ---------------------------------------------------------------------------------------------
def test_pitch_reader_adds_no_noise():
    pytest.importorskip("torchcrepe")
    import torch
    import torchcrepe
    bins = torch.arange(20, 200)
    before = torchcrepe.convert.dither
    with P.no_dither():
        a, b = torchcrepe.convert.bins_to_cents(bins), torchcrepe.convert.bins_to_cents(bins)
    assert torch.equal(a, b)
    assert torch.allclose(a, torchcrepe.CENTS_PER_BIN * bins + 1997.3794084376191)
    assert torchcrepe.convert.dither is before              # the library is left as it was


# --- words by sound -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("line,heard,same", [
    ("Умка б+у-дит весь му-з+ей", "умка будет весь музей", ["будит"]),            # unstressed и / е
    ("свет, эк-р+а-ны, вс+ё без сп+еш-ки", "свет экран и все без спешки", ["экраны"]),   # moved boundary
    ("ви-тр+и-на р+а-да", "витрина рады", []),                                    # another ending can be heard
    ("г+ос-тю рас-п+ах-ну-ты дв+е-ри", "гостью распахнуты двери", []),            # тю / тью sound different
    ("к+аж-дый з+ал сей-ч+ас", "каждый зол сейчас", []),                          # stressed а / о
    ("всё в план-ш+е-те", "все планшете", []),                                    # «в» is really missing
    ("брось-те фл+еш-ки", "бросьте флэшки", ["флешки"]),                          # stressed е / э
    ("кр+уг-лый г+од", "круглый гот", ["год"]),                                   # voicing at the end of a word
])
def test_russian_words_that_only_look_lost(line, heard, same):
    r = SO.compare([line], heard.split(), "ru")
    assert r["same_sound_words"] == same


def test_lost_words_and_both_recalls():
    r = SO.compare(["Умка б+у-дит весь му-з+ей"], "ука будет весь музей".split(), "ru")
    assert r["lost_words"] == ["умка", "будит"] and r["same_sound_words"] == ["будит"]
    assert r["word_recall_sound"] == 0.75


def test_word_inside_another_word_is_not_the_same():
    assert SO.compare(["it's time to free 'em"], "its time to free them".split(), "en")["same_sound_words"] == []


def test_english_homophones():
    assert SO.compare(["come here and see the sea"], "come hear and see the see".split(), "en")["same_sound_words"] == ["here", "sea"]


def test_everything_found_or_nothing_heard():
    assert SO.compare(["весь му-з+ей"], ["весь", "музей"], "ru")["word_recall_sound"] == 1.0
    assert SO.compare(["весь му-з+ей"], [], "ru") == {"word_recall_sound": 0.0, "lost_words": ["весь", "музей"], "same_sound_words": []}


def test_repeated_word_is_counted_per_place():
    r = SO.compare(["б+у-дит д+ом", "б+у-дит м+ир"], "будит дом будет мир".split(), "ru")
    assert r["lost_words"] == ["будит"] and r["same_sound_words"] == ["будит"] and r["word_recall_sound"] == 1.0


# --- gates ----------------------------------------------------------------------------------------------------
def test_the_tune_gate_reads_notes_and_kappa_gates_nothing():
    ok = G.check({"lang": "ru", "dims": {"melody": {"dtw_kappa": 0.3, "notes_right": 0.8}}})
    bad = G.check({"lang": "ru", "dims": {"melody": {"dtw_kappa": 0.9, "notes_right": 0.74}}})
    assert ok["failed"] == [] and bad["failed"] == ["melody_notes"] and "melody_shape" not in ok["checks"]


def test_old_results_without_the_new_number_are_skipped():
    assert G.check({"lang": "ru", "dims": {"melody": {"dtw_kappa": 0.3}}})["checks"] == {}


# --- words over several takes ---------------------------------------------------------------------------------
def test_words_lost_in_most_takes_are_counted_once_per_take():
    from scripts.music_eval.word_report import report
    take = lambda lost, same: {"dims": {"intelligibility": {"lost_words": lost, "same_sound_words": same}}}
    r = report([take(["умка", "умка", "будит"], ["будит"]), take(["умка"], []), take(["зал", "будит"], ["будит"])])
    assert r == {"takes": 3, "lost_in_most": {"умка": 2}, "only_written_differently": {"будит": 2}}


# --- found in the code review (exp_output/number_guide/reviews/measures/code-review.md) -----------------------
@pytest.mark.parametrize("word,heard", [
    ("л+ук", "люк"), ("р+ад", "ряд"), ("м+ать", "мять"), ("н+ос", "нёс"), ("л+ес", "лос"), ("св+ет", "свод"),      # soft / hard
    ("не-д+е-ля", "недели"), ("п+ес-ня", "песни"), ("и-ст+о-ри-я", "истории"), ("п+о-ля", "поле"),                 # last я
    ("т+от", "метод"), ("о-р+ёт", "прорет"), ("о-р+ёт", "обрарет"), ("н+еч-то", "нешто"),                          # part of another word
])
def test_words_that_do_not_sound_the_same(word, heard):
    assert SO.compare([f"вот {word} там"], f"вот {heard} там".split(), "ru")["same_sound_words"] == []


@pytest.mark.parametrize("word,heard", [("чт+о", "што"), ("чт+о-то", "што то"), ("ви-тр+и-на р+а-да", "витринарада"), ("ки-+оск, а", "киоска"), ("му-з+е-е", "музеи")])
def test_words_that_do(word, heard):
    r = SO.compare([f"вот {word} там"], f"вот {heard} там".split(), "ru")
    assert r["same_sound_words"] == r["lost_words"] != [] and r["word_recall_sound"] == 1.0


def test_one_heard_word_counts_once():
    r = SO.compare(["б+у-дит д+ом", "б+у-дет м+ир"], "будет дом мир".split(), "ru")
    assert r["same_sound_words"] == [] and r["word_recall_sound"] == 0.75


def test_lyrics_without_stress_marks_do_not_call_every_short_word_unstressed():
    assert SO.compare(["вот дом там"], "вот дам там".split(), "ru")["same_sound_words"] == ["дом"]      # unknown stress: maybe
    assert SO.compare(["в+от д+ом т+ам"], "вот дам там".split(), "ru")["same_sound_words"] == []


def test_english_endings_stay_apart():
    assert SO.compare(["see the dancers go"], "see the dances go".split(), "en")["same_sound_words"] == []


def test_three_right_notes_and_silence_do_not_pass():
    m = P.melody(sing(NOTES[:3]), NOTES)
    assert m["notes_right"] == 1.0
    assert "melody_notes_readable" in G.check({"lang": "ru", "dims": {"melody": m}})["failed"]


def test_f0_track_reads_without_noise(monkeypatch):
    torchcrepe = pytest.importorskip("torchcrepe")
    import torch
    seen = []

    def fake(x, *a, **k):
        seen.append(torch.equal(torchcrepe.convert.bins_to_cents(torch.arange(9)), torchcrepe.convert.bins_to_cents(torch.arange(9))))
        return torch.full((1, 100), 220.0), torch.ones(1, 100)
    monkeypatch.setattr(torchcrepe, "predict", fake)
    P.f0_track(np.ones(44100, np.float32) * 0.1, 44100)
    assert seen and all(seen)
