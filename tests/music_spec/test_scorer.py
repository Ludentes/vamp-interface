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
    # Cadences are read on harmonic arrival (composer fundamentals, Task 8): one rotation ends Silent Night
    # "G7 C | C", a held tonic, which is still V7-I; two rotations end on G7 and lose the cadence.
    assert b["cadence"] == a["cadence"]
    c = means(corrupt.rotate_chords(corrupt.rotate_chords(ref)))["scores"]["harmony"]
    assert c["cadence"] < a["cadence"]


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


# Regression tests from the 2026-12-20 subagent review (exp_output/song_spec/review/).

def test_every_downbeat_weighs_one(ref):
    """F1: a barline belongs to the next bar (Silent Night got [1.0, 0.5, 0.5, 0.5])."""
    assert [ref.metric_weight(b[0]) for b in ref.bars] == [1.0] * len(ref.bars)


def test_rhythm_f1_ignores_pickup_and_is_symmetric(ref):
    """F9: the same rhythm after a pickup is the same rhythm; f1(a,b) == f1(b,a)."""
    from scripts.music_spec.compare import ioi_f1
    shifted = ref.copy()
    for n in shifted.notes:
        n.onset += 0.5
    assert ioi_f1(ref, shifted) == 1.0
    flat = corrupt.flatten_rhythm(ref)
    assert ioi_f1(ref, flat) == ioi_f1(flat, ref) < 1.0


def test_g1_rejects_moved_line_break(ref):
    """F3: moving a syllable to the next line passes word checks but must fail G1."""
    s = ref.copy()
    line0 = [n for n in s.notes if n.line == 0]
    line0[-1].line = 1
    assert score(s)["gates"]["G1_lyrics"]


def test_g0_rejects_key_change():
    """A key change between lines needs a pivot chord (composer-fundamentals Task 10): to Gb after a C chord fails;
    to G after the same C chord (diatonic in both keys) passes."""
    def with_key(k):
        abc = REF.read_text(encoding="utf-8")
        # native dialect: K: right after each voice's V: line of a group, same in both voices
        abc = abc.replace("V: Vocal\n\"F\"", f"V: Vocal\nK:{k}\n\"F\"", 1)
        i = abc.index(f"K:{k}")
        j = abc.index("V: Ins", i)
        return abc[:j] + f"V: Ins\nK:{k}" + abc[j + len("V: Ins"):]
    assert "pivot" in score(from_abc(with_key("Gb")))["gates"]["G0_parse"]
    assert score(from_abc(with_key("G")))["gates"]["G0_parse"] is None


def test_harmonic_rhythm_ignores_unsung_intro_chords(ref):
    """F4: chords over instrumental bars must not count as sung-bar changes."""
    import copy
    from scripts.music_spec.score_spec import harmony_scores
    from scripts.music_spec.spec import parse_chord
    s = copy.deepcopy(ref)
    shift = 3 * s.bars[0][1]
    for n in s.notes:
        n.onset += shift
    s.chords = [parse_chord(t, sym) for t, sym in ((0.0, "C"), (1.5, "Am"), (3.0, "F"), (4.5, "G"), (6.0, "Dm"), (7.5, "G7"))] + \
        [parse_chord(c.time + shift, c.symbol) for c in s.chords]
    s.bars = [(i * s.bars[0][1], s.bars[0][1], s.bars[0][2]) for i in range(len(s.bars) + 3)]
    assert harmony_scores(s)["harmonic_rhythm"] == harmony_scores(ref)["harmonic_rhythm"]


def test_compose_reads_sharps_and_rejects_triplets():
    from scripts.music_spec.compose import build
    lead = "meter: 4/4\nkey: F#m\nbpm: 60\nlyrics: x.txt\nchords: F#m\na:F#4:8  # comment\n"
    abc, _ = build(lead)
    assert "K:F#m" in abc and "^F" in abc
    with pytest.raises(ValueError):
        build(lead.replace("a:F#4:8", "a:F#4:0.333"))


# Regression tests from the Kimi K3.1 Pro review of 499e8d2 (exp_output/song_spec/review/kimi-review-scorer-499e8d2.md).

def test_selection_runs_every_stage():
    """K21: harmony band and the rhythm tie-break must both decide something."""
    def r(name, t, m, h, y):
        return {"name": name, "pass": True, "means": {"text": t, "melody": m, "harmony": h, "rhythm": y}}
    res = [r("a", 0.95, 0.80, 0.90, 0.5), r("b", 0.95, 0.80, 0.70, 0.9),   # b loses the harmony band
           r("c", 0.95, 0.80, 0.88, 0.8)]                                  # a and c tie; rhythm picks c
    assert select(res)["winner"] == "c"


def test_unmarked_lyric_fails_g1_without_crashing(ref):
    s = ref.copy()
    lyr = parse_lyrics("lang: en\n[verse]\ntest-ing\n")
    s.lyrics = lyr
    s.notes = s.notes[:2]
    s.notes[0].token, s.notes[1].token, s.notes[0].line, s.notes[1].line = "test", "ing", 0, 0
    out = score(s)
    assert out["gates"]["G1_lyrics"] and "text" in out["means"]


def test_single_long_note_needs_a_breath(ref):
    s = ref.copy()
    s.notes[-1].dur = 40.0  # 40 s at 60 bpm
    assert "single note" in (score(s)["gates"]["G5_singable"] or "")


def test_held_note_is_judged_under_each_chord():
    from scripts.music_spec.score_spec import harmony_scores
    abc = REF.read_text(encoding="utf-8").replace('"C"G6A2G4E12|G6A2G4E12|', '"C"G6A2G4E6"G7"E6|G6A2G4E12|', 1)
    s = from_abc(abc)
    full = harmony_scores(from_abc(REF.read_text(encoding="utf-8")))["chord_tone_fit"]
    assert harmony_scores(s)["chord_tone_fit"] < full


def test_eighth_note_meters():
    from scripts.music_spec.meter import Metre
    assert Metre("4/8").beat_at(0) == 0.5 and Metre("3/8").beat_at(0) == 1.5 and Metre("6/8").beat_at(0) == 1.5


def test_broken_sidecar_fails_one_draft_not_the_batch(tmp_path, capsys):
    from scripts.music_spec.score_spec import main
    good = tmp_path / "good.abc"
    good.write_text(REF.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "good.lyrics.json").write_text(REF.with_suffix(".lyrics.json").read_text(encoding="utf-8"), encoding="utf-8")
    bad = tmp_path / "bad.abc"
    bad.write_text(REF.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "bad.lyrics.json").write_text("{not json", encoding="utf-8")
    out = tmp_path / "r.json"
    main([str(good), str(bad), "--out", str(out)])
    import json
    res = {r["name"]: r["pass"] for r in json.loads(out.read_text())["results"]}
    assert res == {"good": True, "bad": False}


def test_compare_mismatched_control_is_lower(ref):
    from scripts.music_spec.compare import similarity
    other = corrupt.perturb_pitches(ref, seed=0)
    sim = similarity(ref, other)
    assert sim["melody"] < 1.0 and sim["rhythm_f1"] == 1.0


def test_compose_song_form_intro_and_repeat():
    """Song form: an instrumental intro, and a chorus played twice with its own lyric lines."""
    from scripts.music_spec.compose import build
    lead = """meter: 4/4
key: C
bpm: 60
lyrics: x.txt
% intro
chords: C | G7
~:16
% verse
chords: C | F G
a:E4:6 b:F4:4 ~:6
% chorus
chords: Am | G C
c:A4:8 d:G4:8
repeat: chorus
"""
    abc, side = build(lead)
    s = from_abc(abc)
    assert [float(n.onset) for n in s.notes][:1] == [8.0]          # nothing sung in the intro
    assert [c.symbol for c in s.chords] == ["C", "G7", "C", "F", "G", "Am", "G", "C", "Am", "G", "C"]
    assert side["lines"] == ["a b", "c d", "c d"]
    assert abc.count("% chorus") == 2


def test_listening_pack_is_blind_and_gates_render(tmp_path, monkeypatch):
    import csv
    import json
    import shutil
    import wave
    import numpy as np
    from scripts.music_spec import listening_pack as lp
    from scripts.music_spec import yue2_render
    monkeypatch.setattr(lp, "PACKS", tmp_path / "packs")
    monkeypatch.setattr(lp, "APPROVALS", tmp_path / "approvals.json")
    drafts = []
    for pool, stem in (("claude", "en_A"), ("kimi", "en_C")):
        (tmp_path / pool).mkdir()
        for ext in (".abc", ".lyrics.json"):
            shutil.copy(REPO / "data/song_spec/drafts" / pool / (stem + ext), tmp_path / pool / (stem + ext))
        drafts.append(str(tmp_path / pool / (stem + ".abc")))
    out = lp.build(drafts, "t", seed=1)
    wavs = sorted(out.glob("*.wav"))
    assert [p.name for p in wavs] == ["L01.wav", "L02.wav"]                    # names carry no source
    for p in wavs:                                                             # no silent padding at the end
        w = wave.open(str(p))
        tail = np.frombuffer(w.readframes(w.getnframes()), "<i2")[-3 * w.getframerate():]
        assert np.abs(tail).max() > 300
    assert not (out / "KEY.json").exists()                                     # the key lives outside the pack
    key = json.loads(lp.key_path("t").read_text())
    rows = list(csv.reader(open(out / "ratings.csv")))
    assert rows[0][3:6] == ["ends finished (y/n)", "hum a line after one listen (y/n)",
                            "most unfinished line (number or -)"]
    rows[1][1:6] = ["y", "4,5", "y", "n", "3"]                                # a decimal comma is a decimal
    rows[2][1:3] = ["n", "5"]
    csv.writer(open(out / "ratings.csv", "w", newline="")).writerows(rows)
    with pytest.raises(SystemExit):                                            # ratings are never overwritten
        lp.build(drafts, "t", seed=1)
    lp.approve("t", min_score=3)
    yes, no = Path(key["L01"]["draft"]), Path(key["L02"]["draft"])
    assert lp.is_approved(yes) and not lp.is_approved(no)
    rec = json.loads((tmp_path / "approvals.json").read_text())[key["L01"]["draft"]]
    assert (rec["ends_finished"], rec["hummable"], rec["most_unfinished_line"]) == (True, False, "3")
    monkeypatch.setattr(yue2_render, "OUT", tmp_path / "render")
    assert yue2_render.main([str(no), "--tag", "t", "--server", "127.0.0.1:9"]) == 1  # refused, no server needed
    meta = json.loads((tmp_path / "render" / f"t_{no.stem}.refused.json").read_text())
    assert meta["status"].startswith("refused")
    yes.write_text(yes.read_text() + "\n")                                     # an edited draft needs a new listen
    assert not lp.is_approved(yes)


def test_compose_repeat_refuses_bad_form():
    from scripts.music_spec.compose import build
    head = "meter: 4/4\nkey: C\nbpm: 60\nlyrics: x.txt\n"
    with pytest.raises(ValueError, match="barline"):                          # C1: chorus ends mid-bar
        build(head + "% chorus\nchords: C\nc:A4:6\n% tail\nchords: G\n~:2 d:G4:8\nrepeat: chorus\n")
    with pytest.raises(ValueError, match="no earlier section"):               # C2: unknown name
        build(head + "% verse\nchords: C\na:E4:8\nrepeat: chorus\n")


def _sing(spec, path, transpose=0):
    """A sine 'vocal' that sings the spec exactly, for calibrating the adherence check."""
    import wave
    import numpy as np
    from scripts.music_spec.render_preview import SR, midi_hz, tone
    end = max(spec.seconds(n.onset + n.dur) for n in spec.notes)
    y = np.zeros(int(end * SR) + SR)
    for n in spec.notes:
        s = int(spec.seconds(n.onset) * SR)
        t = tone(midi_hz(n.pitch + transpose), spec.seconds(n.dur) - 0.02, 0.3, partials=(1.0, 0.2))
        y[s:s + len(t)] += t
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((y / np.abs(y).max() * 0.8 * 32767).astype("<i2").tobytes())


def test_adherence_rewards_the_written_melody(ref, tmp_path):
    from scripts.music_spec.adherence import measure, spec_track, sung_track
    r, line, on = spec_track(ref)
    _sing(ref, tmp_path / "exact.wav", transpose=12)          # an octave up: one global shift, still exact
    _sing(corrupt.perturb_pitches(ref, seed=0), tmp_path / "wrong.wav")
    exact = measure(r, line, on, sung_track(tmp_path / "exact.wav"))
    wrong = measure(r, line, on, sung_track(tmp_path / "wrong.wav"))
    assert exact["shift_semitones"] == 0 and exact["sung_right"] > 0.8 and exact["coverage"] > 0.8
    assert wrong["sung_right"] < exact["sung_right"] - 0.2


def _frames(spec, keep=1.0, transpose=0):
    """An f0 track (no pYIN) that sings the spec, each note voiced for its first `keep` share."""
    import numpy as np
    from scripts.music_spec.adherence import FPS, spec_track
    r, _, _ = spec_track(spec)
    out = np.full(len(r), np.nan)
    for n in spec.notes:
        a, b = int(spec.seconds(n.onset) * FPS), int(spec.seconds(n.onset + n.dur) * FPS)
        out[a:a + max(1, int((b - a) * keep))] = n.pitch + transpose
    return out


def test_adherence_review_regressions(ref):
    """Review of 02431e0: other keys, nearly silent vocals, unrelated material, a slow take after an intro."""
    import numpy as np
    from scripts.music_spec.adherence import FPS, measure, spec_track
    r, line, on = spec_track(ref)
    for k in (2, 3, 5, 7):                                    # A1: a take in another key is still exact
        m = measure(r, line, on, _frames(ref, transpose=k))
        assert m["shift_semitones"] == k and m["sung_right"] > 0.9, (k, m["sung_right"])
    one = np.full(len(r), np.nan)                             # A2: one voiced frame per note covers little
    one[on] = r[on]
    assert measure(r, line, on, one)["coverage"] < 0.15
    assert measure(r, line, on, np.full(len(r), np.nan))["sung_right"] == 0.0
    chrom = np.repeat(np.tile(np.arange(60, 72), len(r)), 2)[:len(r)].astype(float)
    assert measure(r, line, on, chrom)["sung_right"] < 0.5   # A3: unrelated material scores low
    slow = np.concatenate([np.full(int(20 * FPS), np.nan), np.repeat(_frames(ref), 2)])
    m = measure(r, line, on, slow)                            # A4: a linear take after an intro times well
    assert abs(m["tempo_ratio"] - 2.0) < 0.05 and m["timing_s"] < 0.1 and abs(m["offset_s"] - 20) < 0.5


def _lead_spec(body: str, key: str = "C", meter: str = "4/4"):
    from scripts.music_spec.compose import build
    abc, side = build(f"meter: {meter}\nkey: {key}\nbpm: 60\nlyrics: x.txt\n" + body)
    return attach_sidecar(from_abc(abc), side, None)


def test_sung_preview_holds_a_phrase_and_breathes_at_rests():
    """The sung preview is continuous inside a line (no gaps between notes) and silent at a rest;
    the old plucked preview fades inside every long note."""
    import numpy as np
    from scripts.music_spec.render_preview import SR, render
    s = _lead_spec("% verse\nchords: C | C\na:C4:2 b:D4:2 c:E4:2 d:F4:2 ~:4 e:G4:4\n")
    s.chords = []  # melody only
    y = render(s, sung=True)

    def rms(t0, t1):
        return float(np.sqrt(np.mean(y[int(t0 * SR):int(t1 * SR)] ** 2)))
    # durations are eighths at 60 bpm: notes 1 s each from 0 to 4 s; a rest from 4 to 6 s; G from 6 to 8 s
    for edge in (1.0, 2.0, 3.0):                                 # the joins between notes stay sounding
        assert rms(edge - 0.02, edge + 0.02) > 0.3 * rms(0.2, 3.8)
    assert rms(4.3, 5.7) < 0.01 * rms(0.2, 3.8)                  # silence at the rest
    assert rms(6.2, 7.8) > 0.3 * rms(0.2, 3.8)                   # the next breath sings
    long = _lead_spec("% verse\nchords: C | C\na:C4:16\n")
    long.chords = []
    sung, plucked = render(long, sung=True), render(long, sung=False)

    def ratio(z):
        return float(np.sqrt(np.mean(z[int(3.0 * SR):int(3.5 * SR)] ** 2)) / np.sqrt(np.mean(z[int(0.2 * SR):int(0.7 * SR)] ** 2)))
    assert ratio(sung) > 0.8 and ratio(plucked) < 0.2            # a held note is held, not left to decay


def test_phrase_check_flags_choppy_lines_against_real_songs():
    """Checker findings come from the calibration on real songs: a line that ends on a short off-beat note
    running straight into the next line is flagged; a line that ends long, on the beat, on 1, is not."""
    from scripts.music_spec.phrase_check import check, from_spec, load_calibration
    cal = load_calibration()
    assert cal["counts"]["songs"] > 1000
    good = _lead_spec("% verse\nchords: C | G | C | C\n"
                      "a:E4:2 b:D4:2 c:C4:2 d:D4:2 e:E4:2 f:F4:2 g:E4:2 h:D4:2 i:C4:8 ~:8\n")
    r = check(from_spec(good, "good"), cal)
    assert r["phrases_flagged"] == "0/1" and not r["findings"]
    f = r["phrases"][0]
    assert f["final_degree"] == 1 and f["final_strong"] and f["final_held_beats"] >= 4
    choppy = _lead_spec("% verse\nchords: C | G\na:E4:2 b:G4:2 c:A4:2 d:F4:1 e:B4:1\n"
                        "f:C5:1 g:D5:1 h:G4:1 i:A4:1 j:F4:1 k:B4:1 ~:2\n")
    choppy.notes[4].line = 0  # one line ending on B (leading tone), a short off-beat note,
    for n in choppy.notes[5:]:  # running straight into the next line
        n.line = 1
    r = check(from_spec(choppy, "choppy"), cal)
    line1 = r["phrases"][0]
    assert line1["final_degree"] == 7 and not line1["final_strong"]
    assert any("runs straight on" in x for x in line1["flags"])  # review M1: the short-last-note flag itself fires
    assert any("not end on the home note" in x for x in r["findings"])


def test_phrase_corpus_reads_essen_lines_as_phrases():
    """The corpus builder splits an Essen tune at its notated lines, with ties joined and rests as breath."""
    pytest.importorskip("music21")
    from scripts.music_spec import phrase_corpus as pc
    from scripts.music_spec.phrase_check import phrase_features
    from music21 import converter
    tune = "X:1\nT:t\nM:4/4\nL:1/4\nK:C\nE D C D | E E E2 |\nD D E D | C4 |]\n"
    s = converter.parse(tune, format="abc")
    items = pc.merge_ties(s)
    assert [round(i[0], 2) for i in items][:5] == [0.0, 1.0, 2.0, 3.0, 4.0]   # onsets from the start
    from music21 import key as m21key
    song = pc.to_song("t", m21key.Key("C"), [(items[:7], 0.0, None), (items[7:], 4.0, None)])
    a, b = (phrase_features(song, p) for p in song.phrases)
    assert a["final_beats"] == 2 and a["final_degree"] == 3 and a["bars"] == 2
    assert b["final_degree"] == 1 and b["final_held_beats"] == 8


def test_phrase_check_review_regressions():
    """Review 2026-12-20: song shares that sit at 0 % still flag (M2); repetition and leaps stay inside a
    line (M3); the sung preview never leaves unwritten pitch samples (L2)."""
    import numpy as np
    from scripts.music_spec.harmony import parse_key
    from scripts.music_spec.phrase_check import Phrase, PNote, Song, check, load_calibration, song_features
    from scripts.music_spec.render_preview import render
    cal = load_calibration()
    line = [PNote(1, 60, 1.0), PNote(1, 62, 0.5), PNote(1, 64, 0.5), PNote(0.5, 62, 0.25)]
    off = Song("off", parse_key("C"), [Phrase(list(line), 0.0, 1.0) for _ in range(4)])
    r = check(off, cal)
    assert any("end on a beat" in x for x in r["findings"])        # every line ending between beats is noticed
    assert song_features(off)["repetition"] > 0.5                  # four identical lines repeat
    jump = Song("j", parse_key("C"), [Phrase([PNote(1, 60, 1), PNote(1, 67, 1)], 0, 1),
                                Phrase([PNote(1, 60, 1), PNote(1, 62, 1)], 0, 1)])
    assert song_features(jump)["leap_recovery"] == 1.0             # no leap pairs across the line break
    s = _lead_spec("% verse\nchords: C\na:C4:2 b:D4:2 c:E4:2 d:F4:2\n")
    s.chords = []
    s.notes[1].onset += 1e-7                                       # a start a hair after the previous end
    assert np.isfinite(render(s)).all()


def test_musicxml_export_round_trips_ru_draft(tmp_path):
    """MusicXML export (the import format of OpenUtau and MuseScore): Cyrillic syllables with word-aware
    syllabic, ties across barlines and chord symbols survive a music21 read-back."""
    pytest.importorskip("music21")
    from music21 import converter, harmony
    from scripts.music_spec.to_musicxml import check_roundtrip, to_score
    spec = load_draft(REPO / "data/song_spec/drafts/claude/ru_A.abc")
    path = tmp_path / "ru_A.musicxml"
    to_score(spec).write("musicxml", fp=str(path))
    assert check_roundtrip(spec, path) == []
    xml = path.read_text(encoding="utf-8")
    assert "<text>втём</text>" in xml and "<syllabic>begin</syllabic>" in xml
    back = converter.parse(str(path))
    syms = [c.figure for c in back.recurse().getElementsByClass(harmony.ChordSymbol)]
    assert len(syms) == len(spec.chords) and syms[0] in ("E-", "Eb")


def _staged_fixture(tmp_path):
    """A two-line period: same start, the first line ends open on V (HC), the second home on I (PAC)."""
    lyr = tmp_path / "period.en.txt"
    lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n", encoding="utf-8")
    a = {"plan": {"meter": "4/4", "key": "C", "bpm": 80, "climax_line": 2,
                  "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "A'"}]},
         "harmony": {"lines": [{"chords": "C F | G", "cadence": "HC"}, {"chords": "C F | G C", "cadence": "PAC"}]},
         "skeleton": {"lines": [{"notes": "E4 F4 | D4"}, {"notes": "E4 F4 | D4 C4"}]},
         "rhythm": {"lines": [{"rhythm": "~2 2 2 2 | 6 ~2"}, {"rhythm": "~2 2 2 2 | 4 _2 ~2"}]},
         "surface": {"lines": [{"pitches": "E4 F4 E4 D4"}, {"pitches": "E4 F4 E4 D4 C4"}]}}
    return lyr, a


def test_staged_period_passes_every_stage_and_assembles(tmp_path):
    """A two-line period passes all five stage checks and becomes a lead sheet compose.py accepts."""
    from scripts.music_spec import staged
    from scripts.music_spec.compose import build
    lyr, a = _staged_fixture(tmp_path)
    L = staged.facts(lyr)
    assert [l.end_punct for l in L] == [",", "."] and staged.similar_lines(L) == [(0, 1)]
    for stage in staged.STAGES:
        assert staged.VALIDATORS[stage](L, a) == [], stage
    abc, side = build(staged.assemble(L, a, str(lyr)))
    assert side["lines"][0] == "the light is low" and side["lines"][1].split()[:4] == "the night is long".split()
    s = attach_sidecar(from_abc(abc), side, None)
    assert [n.pitch for n in s.notes] == [64, 65, 64, 62, 64, 65, 64, 62, 60]   # D over V, C on I


def test_staged_checks_catch_the_composer_rules(tmp_path):
    """Each stage rejects the mistake it exists for."""
    import copy
    from scripts.music_spec import staged
    lyr, good = _staged_fixture(tmp_path)
    L = staged.facts(lyr)

    def fails(stage, edit, text):
        a = copy.deepcopy(good)
        edit(a)
        v = staged.VALIDATORS[stage](L, a)
        assert any(text in x for x in v), (stage, v)
    fails("plan", lambda a: a["plan"]["lines"][1].update(group="B"), "should share a melody")
    fails("plan", lambda a: a["plan"]["lines"][1].update(group="A"), "end differently")   # ru_S1: comma vs song end
    fails("harmony", lambda a: a["harmony"]["lines"][0].update(chords="C F | C"), "a HC needs")
    fails("harmony", lambda a: a["harmony"]["lines"][0].update(chords="C F | G C", cadence="PAC"), "ends open")

    def same_group_other_cadence(a):           # ru_S1 deadlock: same melody C, IAC then PAC
        a["plan"]["lines"][1]["group"] = "A"
        a["harmony"]["lines"][0].update(chords="C F | G C", cadence="IAC")
    fails("harmony", same_group_other_cadence, "different cadences")
    fails("skeleton", lambda a: a["skeleton"]["lines"][0].update(notes="E4 G4 | D4"), "not in the chord")
    fails("skeleton", lambda a: a["skeleton"]["lines"][1].update(notes="E4 F4 | G4 C4"), "by step")
    fails("rhythm", lambda a: a["rhythm"]["lines"][0].update(rhythm="2 2 2 8 ~2"), "on the downbeat")
    fails("rhythm", lambda a: a["rhythm"]["lines"][0].update(rhythm="~2 2 2 2 | 0.5 ~7.5"), "is short")
    fails("surface", lambda a: a["surface"]["lines"][0].update(pitches="E4 F4 E4 B3"), "end on its skeleton")
    fails("surface", lambda a: a["surface"]["lines"][1].update(pitches="E4 F4 B4 D4 C4"), "by step")


def test_staged_tendency_tones_resolve(tmp_path):
    """A sung leading tone rises to the tonic; the seventh of V7 in the melody falls by step."""
    from scripts.music_spec import staged
    lyr, a = _staged_fixture(tmp_path)
    L = staged.facts(lyr)
    a["surface"]["lines"][1]["pitches"] = "E4 F4 E4 B3 E4"        # B over G leaps to E over C, not up to C
    assert any("leading tone" in x for x in staged.validate_surface(L, a))
    a["surface"]["lines"][1]["pitches"] = "E4 F4 E4 D4 C4"
    a["harmony"]["lines"][0]["chords"] = "C F | G7"
    a["rhythm"]["lines"][0]["rhythm"] = "~2 2 2 2 | 3 _3 ~2"     # "low" on F (the seventh of G7), then a melisma
    a["surface"]["lines"][0]["pitches"] = "E4 F4 E4 F4 D4"        # F skips down to D: the seventh does not step
    assert any("seventh of G7" in x for x in staged.validate_surface(L, a))
    a["surface"]["lines"][0]["pitches"] = "E4 F4 E4 F4 E4"
    assert not any("seventh" in x for x in staged.validate_surface(L, a))


def test_staged_style_profile_changes_the_rules(tmp_path):
    """Rules come from the style profile: a profile that sings the 9th as a chord tone accepts a skeleton the
    common-practice profile rejects; an unknown style is refused at the plan."""
    import dataclasses
    from scripts.music_spec import staged
    lyr, a = _staged_fixture(tmp_path)
    L = staged.facts(lyr)
    a["skeleton"]["lines"][0]["notes"] = "D4 F4 | D4"                 # D over C: the 9th
    a["skeleton"]["lines"][1]["notes"] = "D4 F4 | D4 C4"
    assert any("not in the chord" in x for x in staged.validate_skeleton(L, a))
    test_style = dataclasses.replace(staged.COMMON_PRACTICE, name="test_ninths", stable_extensions=(2,))
    staged.STYLES[test_style.name] = test_style
    try:
        a["style"] = "test_ninths"
        assert staged.validate_skeleton(L, a) == []
        a["style"] = "bebop"
        assert any("unknown style" in x for x in staged.validate_plan(L, a))
    finally:
        del staged.STYLES[test_style.name]


def test_staged_runner_repairs_and_assembles_with_a_fake_llm(tmp_path, monkeypatch):
    """The runner asks stage by stage, feeds violations back, keeps every prompt/answer, and writes a lead."""
    import json as _json
    from scripts.music_spec import staged, staged_run
    lyr, good = _staged_fixture(tmp_path)
    monkeypatch.setattr(staged_run, "OUT", tmp_path / "out")
    monkeypatch.setattr(staged_run, "DRAFTS", tmp_path / "drafts")
    monkeypatch.setattr(staged, "REPO", tmp_path)
    monkeypatch.setattr(staged_run.staged, "REPO", tmp_path)
    (tmp_path / "data/song_spec/lyrics").mkdir(parents=True)
    (tmp_path / "data/song_spec/lyrics/umka.en.txt").write_text(lyr.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(staged_run, "REPO", tmp_path)
    prompts = []

    def fake(text, log):
        prompts.append(text)
        stage = text.split("Stage now: ")[1].split(".")[0].lower()
        ans = _json.loads(_json.dumps(good[stage]))
        if stage == "harmony" and "FAILED THESE CHECKS" not in text:
            ans["lines"][0]["chords"] = "C F | C"                     # first try: no open ending
        return "thinking...\n```json\n" + _json.dumps(ans) + "\n```\n"
    log = staged_run.run("en", "t1", "", 3, ask=fake)
    assert log.get("lead"), log
    assert [len(log["stages"][s]) for s in staged.STAGES] == [1, 2, 1, 1, 1]
    assert "a HC needs" in prompts[2] and "THEORY AND RULES" in prompts[0]
    assert "How chords resolve" in prompts[1] and "PAC" in prompts[1]
    assert (tmp_path / "out/t1/harmony_1.violations.json").exists()
    assert (tmp_path / "drafts/t1.abc").exists()


def test_repeats_on_parallel_lyric_lines_are_song_form_not_penalised(tmp_path):
    """A period whose two lines share a stress pattern may repeat its melody without losing literal_repeat or
    development (unpaired repeats stay penalised: test_literal_repetition_is_penalised)."""
    from scripts.music_spec import staged
    from scripts.music_spec.compose import build
    from scripts.music_spec.score_spec import melody_scores, parallel_lines
    lyr, a = _staged_fixture(tmp_path)
    L = staged.facts(lyr)
    a["rhythm"]["lines"][1]["rhythm"] = a["rhythm"]["lines"][0]["rhythm"]
    a["surface"]["lines"][1]["pitches"] = a["surface"]["lines"][0]["pitches"]
    from scripts.music_spec.lyrics import load_lyrics
    abc, side = build(staged.assemble(L, a, str(lyr)))
    s = attach_sidecar(from_abc(abc), side, load_lyrics(lyr))
    assert parallel_lines(s) == {frozenset((0, 1))}
    m = melody_scores(s)
    assert m["literal_repeat"] == 1.0 and m["development"] > 0.9


def test_staged_runner_restarts_from_the_plan_when_a_later_stage_stalls(tmp_path, monkeypatch):
    """A skeleton that never passes sends the run back to the plan once, with the stall in the plan prompt;
    a retry never shows the failed answer as a fixed earlier stage."""
    import json as _json
    from scripts.music_spec import staged, staged_run
    lyr, good = _staged_fixture(tmp_path)
    for mod in (staged_run,):
        monkeypatch.setattr(mod, "OUT", tmp_path / "out")
        monkeypatch.setattr(mod, "DRAFTS", tmp_path / "drafts")
        monkeypatch.setattr(mod, "REPO", tmp_path)
    (tmp_path / "data/song_spec/lyrics").mkdir(parents=True)
    (tmp_path / "data/song_spec/lyrics/umka.en.txt").write_text(lyr.read_text(encoding="utf-8"), encoding="utf-8")
    prompts = []

    def fake(text, log):
        prompts.append(text)
        stage = text.split("Stage now: ")[1].split(".")[0].lower()
        ans = _json.loads(_json.dumps(good[stage]))
        if stage == "skeleton" and "STALLED" not in "".join(prompts[:-1]) and sum("Stage now: SKELETON" in p for p in prompts) <= 2:
            ans["lines"][0]["notes"] = "E4 G4 | D4"                   # not a chord tone, twice: stall
        return "```json\n" + _json.dumps(ans) + "\n```"
    log = staged_run.run("en", "t2", "", 2, ask=fake)
    assert log.get("lead") and log["stalls"][0]["stage"] == "skeleton", log
    plan2 = [p for p in prompts if "Stage now: PLAN" in p][1]
    assert "STALLED" in plan2 and "not in the chord" in plan2
    retry = [p for p in prompts if "Stage now: SKELETON" in p][1]
    assert '"skeleton"' not in retry.split("EARLIER STAGES")[1].split("THEORY AND RULES")[0]


def test_staged_repeated_melody_adapts_its_rhythm_to_different_stresses(tmp_path):
    """en_S1 stall: two lines of one melody with equal syllable counts but different stresses may differ in
    rhythm; with identical stresses they must not."""
    from scripts.music_spec import staged
    lyr, a = _staged_fixture(tmp_path)
    lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow,\nBr+ight l+ights are l+ow.\n", encoding="utf-8")
    L = staged.facts(lyr)
    a["plan"]["lines"][1]["group"] = "A"
    assert L[0].pattern != L[1].pattern and len(L[0].tokens) == len(L[1].tokens)
    a["rhythm"]["lines"][1]["rhythm"] = "2 2 2 4 _2 ~4"  # the final C still gets a note (melisma)
    assert staged.validate_rhythm(L, a) == []
    L[1].stressed = list(L[0].stressed)
    v = staged.validate_rhythm(L, a)
    assert any("same rhythm" in x for x in v), v


def test_staged_review_regressions(tmp_path):
    """Findings from exp_output/song_spec/review/subagent-review-staged.md (probes in repro-staged/)."""
    import copy
    from scripts.music_spec import staged, staged_run
    lyr, good = _staged_fixture(tmp_path)
    L = staged.facts(lyr)
    # M7: the octave follows the letter
    assert staged.midi("Cb4") == 59 and staged.midi("B#3") == 60
    # M5: only key names harmony.parse_key reads (Task 13: "A minor" and "C dorian" are now keys)
    for k in ("Ebmin", "Gx"):
        a = copy.deepcopy(good); a["plan"]["key"] = k
        assert any("not a key name" in x for x in staged.validate_plan(L, a)), k
    for k in ("A minor", "C dorian"):
        a = copy.deepcopy(good); a["plan"]["key"] = k
        assert not any("not a key name" in x for x in staged.validate_plan(L, a)), k
    # H3: bars too short for the syllables are refused at the plan
    a = copy.deepcopy(good); a["plan"]["meter"] = "2/4"; a["plan"]["lines"][0]["bars"] = 1
    assert any("do not fit" in x for x in staged.validate_plan(L, a))
    # M3: a melisma after a rest
    a = copy.deepcopy(good); a["rhythm"]["lines"][1]["rhythm"] = "~1 _1 2 2 2 | 4 _2 ~2"
    assert any("melisma slot must follow" in x for x in staged.validate_rhythm(L, a))
    # M4: the optional bar line and 2 vs 2.0 do not make identical rhythms differ
    a = copy.deepcopy(good)
    a["plan"]["lines"][1]["group"] = "A"
    L2 = staged.facts(lyr); L2[1].stressed = list(L2[0].stressed)
    a["rhythm"]["lines"][1]["rhythm"] = "~2.0 2 2 2 6 ~2"
    a["rhythm"]["lines"][0]["rhythm"] = "~2 2 2 2 | 6 ~2"
    assert not any("same rhythm" in x for x in staged.validate_rhythm(L2, a))
    # M6: B as a chord tone of V on a half cadence is not a leading tone into I
    a = copy.deepcopy(good); a["surface"]["lines"][0]["pitches"] = "E4 F4 E4 B3"
    a["skeleton"]["lines"][0]["notes"] = "E4 F4 | B3"
    assert not any("leading tone" in x for x in staged.validate_surface(L, a))
    # M2: a rest on the chord change does not excuse its skeleton note
    a = copy.deepcopy(good); a["surface"]["lines"][0]["pitches"] = "C4 F4 E4 D4"
    assert any("leaves its skeleton" in x for x in staged.validate_surface(L, a))
    # L4: answers the parser must read
    for ans in ('```JSON\n{"a": 1}\n```', 'x ```json {"a": 1}``` y', 'Here: {"a": 1} done',
                '```json\n{"a": 1}\n```\nexample:\n```\nnot json\n```'):
        assert staged_run.parse_json(ans) == {"a": 1}, ans


def test_extended_chord_vocabulary():
    """Jazz and pop extensions parse to the right pitch classes; the triad label and the dominant flag read
    from the intervals, so the old labels stay as they were."""
    from scripts.music_spec.spec import parse_chord
    pcs = {s: sorted(parse_chord(0, s).intervals) for s in
           ("G9", "G13", "Cadd9", "C6/9", "Dm9", "Cmaj9", "CM7", "Bø7", "G13sus4", "G7b9", "G7(b9,#11)", "G13b9",
            "Gaug7", "C5", "Cm(maj7)")}
    assert pcs["G9"] == [0, 2, 4, 7, 10] and pcs["G13"] == [0, 2, 4, 7, 9, 10] and pcs["Cadd9"] == [0, 2, 4, 7]
    assert pcs["C6/9"] == [0, 2, 4, 7, 9] and pcs["Bø7"] == [0, 3, 6, 10] and pcs["CM7"] == [0, 4, 7, 11]
    assert pcs["G7(b9,#11)"] == [0, 1, 4, 6, 7, 10] and pcs["G13b9"] == [0, 1, 4, 7, 9, 10]
    assert pcs["Gaug7"] == [0, 4, 8, 10] and pcs["C5"] == [0, 7]
    c = parse_chord(0, "C6/9/E")
    assert c.bass == 4 and c.quality == "69"
    labels = {s: parse_chord(0, s).triad for s in ("C", "Cm", "Cdim", "Caug", "C7", "Cmaj7", "Cm7", "Cdim7",
                                                   "Cm7b5", "Csus4", "Csus2", "C6", "Cm6", "C7sus4", "Cm(maj7)",
                                                   "C9", "Cm9", "C7alt", "C7#9")}
    assert labels == {"C": "0", "Cm": "0m", "Cdim": "0dim", "Caug": "0aug", "C7": "0", "Cmaj7": "0", "Cm7": "0m",
                      "Cdim7": "0dim", "Cm7b5": "0dim", "Csus4": "0sus", "Csus2": "0sus", "C6": "0", "Cm6": "0m",
                      "C7sus4": "0sus", "Cm(maj7)": "0m", "C9": "0", "Cm9": "0m", "C7alt": "0", "C7#9": "0"}
    assert [parse_chord(0, s).dominant for s in ("G7", "G13", "G7b9", "G9sus4", "Gmaj7", "Gm7", "G6")] == \
        [True, True, True, True, False, False, False]
    with pytest.raises(ValueError, match="unknown chord quality"):
        parse_chord(0, "Cxyz")
    from scripts.music_spec.spec import native_symbol
    assert [native_symbol(s) for s in ("G13sus4", "C6/9", "Cmaj9", "G7b9", "Cadd9", "Dm9", "Bø7", "CM7/E", "G7alt",
                                       "Eb", "Bbmaj9/D")] == \
        ["G7sus4", "C6", "Cmaj7", "G7", "C", "Dm7", "Bm7b5", "Cmaj7/E", "G7", "Eb", "Bbmaj7/D"]


def test_musicxml_keeps_chords_music21_cannot_read(tmp_path):
    """Symbols music21 cannot spell (C6/9, G13sus4, Cmaj9) are written from our parse with their text, not
    dropped; the seventh of any dominant-type chord must fall in the staged surface check."""
    pytest.importorskip("music21")
    from scripts.music_spec import staged
    from scripts.music_spec.compose import build
    from scripts.music_spec.lyrics import load_lyrics
    from scripts.music_spec.to_musicxml import to_score
    lyr, a = _staged_fixture(tmp_path)
    L = staged.facts(lyr)
    a["harmony"]["lines"] = [{"chords": "C6/9 Fmaj9 | G13sus4", "cadence": "HC"},
                             {"chords": "C6/9 Fmaj9 | G13 C6/9", "cadence": "PAC"}]
    abc, side = build(staged.assemble(L, a, str(lyr)))
    spec = attach_sidecar(from_abc(abc), side, load_lyrics(lyr))
    path = tmp_path / "ext.musicxml"
    to_score(spec).write("musicxml", fp=str(path))
    xml = path.read_text(encoding="utf-8")
    assert xml.count("<harmony") == len(spec.chords) == 7
    assert 'text="13sus4"' in xml and 'text="6/9"' in xml
    assert '"G7sus4"' in abc and '"C6"' in abc and "13sus4" not in abc        # the ABC stays YuE2-native
    assert side["chords"][2] == [4.0, "G13sus4"]
    a["rhythm"]["lines"][1]["rhythm"] = "~2 2 2 2 | 3 _3 ~2"     # F (the 7th of G13) then a melisma
    a["surface"]["lines"][1]["pitches"] = "E4 F4 E4 F4 D4"
    assert any("seventh of G13" in x for x in staged.validate_surface(L, a))


def test_chord_review_regressions(tmp_path):
    """Findings from exp_output/song_spec/review/subagent-review-chords.md (probes in repro-chords/)."""
    import json as _json
    from scripts.music_spec import staged
    from scripts.music_spec.compose import build
    from scripts.music_spec.lyrics import load_lyrics
    from scripts.music_spec.spec import parse_chord, native_symbol
    from scripts.music_spec.score_spec import main as score_main
    iv = lambda s: sorted(parse_chord(0, s).intervals)
    # M1, M2: major 11ths keep the 7th and 9th; augmented 9ths keep the b7
    assert iv("Cmaj11") == iv("CM11") == [0, 2, 4, 5, 7, 11] and iv("Cmaj#11") == [0, 4, 6, 7, 11]
    assert iv("C+9") == iv("Caug9") == iv("C9+") == [0, 2, 4, 8, 10]
    # L4: common spellings
    assert iv("C(add9)") == iv("Cadd9") and iv("CmMaj7") == iv("Cm(maj7)") and iv("Cm7-5") == iv("Cm7b5")
    assert iv("C7b9sus4") == [0, 1, 5, 7, 10] and iv("G7( b9 , #11 )") == iv("G7(b9,#11)")
    assert iv("C7(b9,#9)") == [0, 1, 3, 4, 7, 10]
    for bad in ("G7(b9", "G7b9)", "C7(b13,13)"):
        with pytest.raises(ValueError):
            parse_chord(0, bad)
    # L6: an augmented seventh is an augmented chord, and reduces to Caug, not C7 (whose 5th clashes with #5)
    assert parse_chord(0, "C7#5").triad == "0aug" and native_symbol("C7#5") == "Caug"
    # H1: a sidecar whose chords disagree with the ABC fails the gate instead of passing on simplified chords
    lyr, a = _staged_fixture(tmp_path)
    L = staged.facts(lyr)
    a["harmony"]["lines"] = [{"chords": "C6/9 F | G13", "cadence": "HC"}, {"chords": "C6/9 F | G13 C", "cadence": "PAC"}]
    abc, side = build(staged.assemble(L, a, str(lyr)))
    side["chords"][1][0] += 0.5
    (tmp_path / "d.abc").write_text(abc, encoding="utf-8")
    (tmp_path / "d.lyrics.json").write_text(_json.dumps({**side, "lyrics": str(lyr)}), encoding="utf-8")
    score_main([str(tmp_path / "d.abc"), "--out", str(tmp_path / "s.json")])
    r = _json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))["results"][0]
    assert not r["pass"] and "chords do not match" in str(r["gates"])
    # L7: the seventh of a 7sus4 in the melody falls by step too
    a["harmony"]["lines"][0]["chords"] = "C F | G7sus4"
    a["rhythm"]["lines"][0]["rhythm"] = "~2 2 2 2 | 3 _3 ~2"
    a["surface"]["lines"][0]["pitches"] = "E4 F4 E4 F4 D4"
    assert any("seventh of G7sus4" in x for x in staged.validate_surface(L, a))


def test_rhythm_checks_variety_and_singable_skeleton(tmp_path):
    """ru_S1 sang 7-11 equal eighths in a row (rhythm score 0.48); en_S1 stalled at the surface because its
    rhythm put a rest over the last chord, so no melody could carry the skeleton (2026-12-20)."""
    from scripts.music_spec import staged
    lyr, a = _staged_fixture(tmp_path)
    L = staged.facts(lyr)
    assert staged.validate_rhythm(L, a) == []
    b = {**a, "rhythm": {"lines": [a["rhythm"]["lines"][0], {"rhythm": "2 2 2 2 | _2 _2 ~4"}]}}
    assert any("6 notes of the same length in a row" in x for x in staged.validate_rhythm(L, b))
    c = {**a, "rhythm": {"lines": [{"rhythm": "2 2 2 ~4 | ~4 2"}, a["rhythm"]["lines"][1]]}}
    assert any("skeleton cannot be sung" in x and "no note near G at eighth 8" in x
               for x in staged.validate_rhythm(L, c))
    # chords that each have a note nearby but compete for one note are caught too
    pts = [(0, "C", 64), (2, "F", 65), (4, "G", 62)]
    assert staged.skeleton_unsingable([(0, 2, "n", 0), (2, 6, "n", 1)], pts, 2) == []
    assert staged.skeleton_unsingable([(0, 2, "n", 0), (2, 2, "n", 1), (4, 4, "n", 2)], pts, 2) is None


def test_rhythm_review_regressions(tmp_path):
    """Findings from exp_output/song_spec/review/subagent-review-rhythm.md (probes in repro-rhythm/)."""
    from scripts.music_spec import staged
    lyr, a = _staged_fixture(tmp_path)
    L = staged.facts(lyr)
    # M1 (p3): a rest over the last chord used to pass every stage; the last chord may not be missed
    a["rhythm"]["lines"][1]["rhythm"] = "~2 2 2 2 | 3 ~5"
    assert any("skeleton cannot be sung" in x for x in staged.validate_rhythm(L, a))
    a["surface"]["lines"][1]["pitches"] = "E4 F4 D4 C4"
    assert any("last chord's skeleton note" in x for x in staged.validate_surface(L, a))
    # L2 (p8): a rest is a breath and ends a run of equal lengths
    (tmp_path / "b").mkdir()
    lyr2, b = _staged_fixture(tmp_path / "b")
    b["rhythm"]["lines"][1]["rhythm"] = "2 2 ~2 2 | 4 _2 ~2"
    assert not any("same length in a row" in x for x in staged.validate_rhythm(staged.facts(lyr2), b))
    # M2 (p4/p5): a line with no possible varied rhythm is sent back at the plan, not stalled at the rhythm
    en6 = staged.facts("data/song_spec/lyrics/umka.en.txt")[5]
    assert not staged.rhythm_feasible(tuple(en6.stressed), "3/4", 2, 4, 0.8, 0.2)
    assert staged.rhythm_feasible(tuple(en6.stressed), "3/4", 2, 99, 0.8, 0.2)
    assert staged.rhythm_feasible(tuple(en6.stressed), "4/4", 2, 4, 0.8, 0.2)


def test_rhythm_stage_matches_scorer_gates(tmp_path):
    """ru_S2 passed every stage but failed the scorer's G5 (32nd-note syllables at 66 bpm); en_S1 ended lines on
    a melisma's short last note, which the phrase checker flags as running on (2026-12-20)."""
    from scripts.music_spec import staged
    from scripts.music_spec import score_spec
    assert staged.MIN_SYLLABLE_S == score_spec.MIN_SYLLABLE_S and staged.MAX_BREATHLESS_S == score_spec.MAX_BREATHLESS_S
    lyr, a = _staged_fixture(tmp_path)
    L = staged.facts(lyr)
    a["rhythm"]["lines"][1]["rhythm"] = "~2 2 2 2 | 2 _2 _2 ~2"
    assert not any("last note" in x for x in staged.validate_rhythm(L, a))
    a["rhythm"]["lines"][1]["rhythm"] = "~2 2 2 2 | 2 _4 _2"
    assert any("line's last note (the melisma)" in x for x in staged.validate_rhythm(L, a))
    a["plan"]["bpm"] = 140
    a["rhythm"]["lines"][1]["rhythm"] = "~1.5 0.5 2 2 | 6 _2 ~2"
    assert any("lasts 0.11 s at 140 bpm" in x for x in staged.validate_rhythm(L, a))


def test_phrase_check_flags_rest_inside_word():
    """ReLyMe's rest-inside-a-word rule, the one it caught that ours missed (relyme report, 2026-12-20)."""
    from scripts.music_spec.phrase_check import rests_inside_words
    from scripts.music_spec.spec import load_draft
    found = rests_inside_words(load_draft("data/song_spec/drafts/yue2/en_s3.abc"))
    assert any("line 7" in f and "a-lerts" in f for f in found), found
    assert rests_inside_words(load_draft("data/song_spec/drafts/staged/en_S2.abc")) == []
