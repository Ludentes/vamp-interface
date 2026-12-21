"""Grouped and odd meters, triplets and pickups through the staged plan, the lead sheet, the sidecar and G0
(composer-fundamentals design, *Triplets and pickups in the staged format*, *Draft format: what the sidecar carries*;
plan Tasks 21-23).

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec/test_meter_staged.py -q
"""
import contextlib
import dataclasses
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import compose, score_spec, staged, styles  # noqa: E402
from scripts.music_spec.spec import load_draft  # noqa: E402

LYR2 = "lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n"


@contextlib.contextmanager
def meter_style(name="t_meter", **fields):
    st = dataclasses.replace(styles.COMMON_PRACTICE, name=name, **fields)
    styles.STYLES[name] = st
    try:
        yield st
    finally:
        del styles.STYLES[name]


def lines2(tmp_path):
    p = tmp_path / "two.en.txt"
    p.write_text(LYR2, encoding="utf-8")
    return staged.facts(p), p


def plan(meter, groups=None, style="common_practice", bars=2):
    p = {"meter": meter, "key": "C", "bpm": 100, "climax_line": 1,
         "lines": [{"bars": bars, "group": "A"}, {"bars": bars, "group": "A'"}]}
    if groups is not None:
        p["meter_groups"] = groups
    return {"plan": p, "style": style}


def write_draft(tmp_path, lead: str, name="d"):
    abc, side = compose.build(lead)
    (tmp_path / f"{name}.abc").write_text(abc, encoding="utf-8")
    (tmp_path / f"{name}.lyrics.json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
    return tmp_path / f"{name}.abc", abc, side


# ---- Task 21: grouped and odd meters ------------------------------------------------------------------------

def test_plan_accepts_5_4_with_groups_where_allowed(tmp_path):
    L, _ = lines2(tmp_path)
    with meter_style(meters=frozenset({"5/4"}), meter_groups={"5/4": ("3+2",)}):
        assert staged.validate_plan(L, plan("5/4", "3+2", "t_meter")) == []
        v = staged.validate_plan(L, plan("5/4", "2+3", "t_meter"))
        assert v == ["meter must be one of ['5/4'] (groupings: 5/4 as 3+2) in the t_meter style"]


def test_plan_rejects_5_4_in_common_practice(tmp_path):
    L, _ = lines2(tmp_path)
    v = staged.validate_plan(L, plan("5/4", "3+2"))
    assert v == ["meter must be one of ['12/8', '2/4', '3/4', '4/4', '6/8']"]   # today's text
    assert staged.validate_plan(L, plan("5/4")) == v


LEAD_5_4 = """meter: 5/4
groups: 3+2
key: C
bpm: 100
lyrics: {lyr}
% verse
chords: C | G | G7 | C
the:E4:2 light:G4:4 is:F4:4 low:E4:8 ~:2
the:D4:2 night:F4:4 is:E4:4 long:C4:8 ~:2
"""


def test_sidecar_groups_roundtrip(tmp_path):
    _, lyr = lines2(tmp_path)
    path, abc, side = write_draft(tmp_path, LEAD_5_4.format(lyr=lyr))
    assert "M:5/4" in abc.splitlines() and side["meter_groups"] == [[0.0, "3+2"]]
    s = load_draft(path)
    assert s.meter_groups == [(0.0, "3+2")] and s.metre_at(0).group_starts == (0, 3)
    assert s.metric_weight(3.0) == 0.75 and s.metric_weight(5.0 + 3.0) == 0.75
    assert score_spec.gates(s)["G0_parse"] is None


def test_old_draft_without_groups_reads_as_today(tmp_path):
    _, lyr = lines2(tmp_path)
    path, abc, side = write_draft(tmp_path, LEAD_5_4.format(lyr=lyr).replace("groups: 3+2\n", ""))
    s = load_draft(path)
    assert "meter_groups" not in side and s.meter_groups == [] and s.metre_at(0).groups is None
    assert [s.metric_weight(t) for t in range(5)] == [1.0, 0.5, 0.5, 0.5, 0.5]   # the legacy rule


def test_g0_names_bad_groups(tmp_path):
    _, lyr = lines2(tmp_path)
    path, _, side = write_draft(tmp_path, LEAD_5_4.format(lyr=lyr))
    side["meter_groups"] = [[0.0, "2+2"]]
    path.with_suffix(".lyrics.json").write_text(json.dumps(side), encoding="utf-8")
    g0 = score_spec.gates(load_draft(path))["G0_parse"]
    assert g0 and "2+2" in g0 and "5/4" in g0


def test_unknown_groups_rejected_by_the_lead_sheet(tmp_path):
    _, lyr = lines2(tmp_path)
    try:
        compose.build(LEAD_5_4.format(lyr=lyr).replace("groups: 3+2", "groups: 4+1"))
    except ValueError as e:
        assert "3+2" in str(e)
    else:
        raise AssertionError("groups 4+1 accepted")


def test_groups_survive_the_shift(tmp_path):
    """build_song's _shift_spec carries meter_groups like keys: the first from 0 (the intro), later ones by dt (F5).
    test_meter_render.py checks build_song end to end once the renderer takes any meter (Task 24)."""
    from scripts.music_symbolic.score import _shift_spec
    _, lyr = lines2(tmp_path)
    s = load_draft(write_draft(tmp_path, LEAD_5_4.format(lyr=lyr))[0])
    s.meter_groups = [(0.0, "3+2"), (10.0, "2+3")]
    out = _shift_spec(s, 0, 10.0, 2, 0, s.key, [])
    assert out.meter_groups == [(0.0, "3+2"), (20.0, "2+3")] and out.metre_at(13.0).group_starts == (0, 3)


# ---- Task 22: triplets ---------------------------------------------------------------------------------------

from fractions import Fraction as F  # noqa: E402

from scripts.music_spec.meter import Metre  # noqa: E402

TRIPLET = "~4 2/3 2/3 2/3 8 ~2"          # the, light, is as triplet eighths on beat 3; low on beat 4, held


def triplet_arts(r1=TRIPLET):
    return {"plan": {"meter": "4/4", "key": "C", "bpm": 90, "climax_line": 1,
                     "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "B"}]},
            "harmony": {"lines": [{"chords": "C | G", "cadence": "HC"}, {"chords": "G7 | C", "cadence": "PAC"}]},
            "skeleton": {"lines": [{"notes": "E4 | D4"}, {"notes": "D4 | C4"}]},
            "rhythm": {"lines": [{"rhythm": r1}, {"rhythm": "~2 2 2 2 | 6 ~2"}]},
            "surface": {"lines": [{"pitches": "E4 F4 G4 D4"}, {"pitches": "D4 F4 E4 C4"}]}}


def triplet_draft(tmp_path):
    L, lyr = lines2(tmp_path)
    lead = staged.assemble(L, triplet_arts(), str(lyr), "triplet")
    return write_draft(tmp_path, lead, "trip")


def test_old_rhythm_tokens_unchanged():
    assert staged.parse_rhythm("3 1 ~2 _1 0.25 1.5") == [("n", 3.0), ("n", 1.0), ("~", 2.0), ("_", 1.0),
                                                        ("n", 0.25), ("n", 1.5)]
    assert staged.parse_rhythm("2/3 ~4/3 _1/3") == [("n", F(2, 3)), ("~", F(4, 3)), ("_", F(1, 3))]


def test_rhythm_rejects_other_fractions():
    for tok in ("2/5", "0.3", "5/3"):
        try:
            staged.parse_rhythm(tok)
        except ValueError as e:
            assert "2/3" in str(e)
        else:
            raise AssertionError(tok)


def test_triplet_line_roundtrips_exactly(tmp_path):
    path, abc, side = triplet_draft(tmp_path)
    assert side["timing"][:4] == [["2", "1/3"], ["7/3", "1/3"], ["8/3", "1/3"], ["3", "4"]]   # quarters
    s = load_draft(path)
    on = [n.onset for n in s.notes[:4]]
    assert all(abs(o - k / 3) < 1e-9 for o, k in zip(on, (6, 7, 8, 9)))
    assert abs(s.notes[0].dur - 1 / 3) < 1e-9 and s.notes[3].dur == 4.0
    assert score_spec.gates(s)["G0_parse"] is None
    # the ABC itself has the nearest 32nd grid, each beat's sum exact
    from scripts.music_spec.spec import from_abc
    raw = from_abc(abc)
    assert [n.onset for n in raw.notes[:4]] == [2.0, 2.375, 2.625, 3.0]
    # MIDI keeps them exact: ticks 0, 160, 320 from the first triplet note
    import mido
    from scripts.music_symbolic import midi_io
    from scripts.music_symbolic.score import build_song
    song = build_song(s)
    out = tmp_path / "v.mid"
    written = midi_io.write_vocal_midi(song.vocal, [(0.0, 90.0)], {}, out)
    t, ons = 0, []
    for msg in mido.MidiFile(str(out)).tracks[0]:
        t += msg.time
        if msg.type == "note_on":
            ons.append(t)
    i = next(k for k, w in enumerate(written) if w["kind"] == "word")   # after the opening breath
    assert [x - ons[i] for x in ons[i:i + 4]] == [0, 160, 320, 480]


def test_timing_survives_build_song(tmp_path):
    from scripts.music_symbolic.score import build_song
    s = load_draft(triplet_draft(tmp_path)[0])
    song = build_song(s)
    dt = song.intro_q
    assert all(abs(a.onset + dt - b.onset) < 1e-9 and abs(a.dur - b.dur) < 1e-9
               for a, b in zip(s.notes, song.spec.notes))
    assert abs(song.spec.notes[1].onset - song.spec.notes[0].onset - 1 / 3) < 1e-9


def test_triplet_must_fill_its_beat():
    def row(text):
        t, out = F(0), []
        for kind, d in staged.parse_rhythm(text):
            out.append((t, d, kind, None))
            t += F(d)
        return out
    m = Metre("4/4")
    assert staged.tuplet_problems(row(TRIPLET), m) == []
    assert staged.tuplet_problems(row("~5 1/3 1/3 1/3 9"), m) == []          # a sixteenth triplet on a division
    assert staged.tuplet_problems(row("~4 4/3 4/3 4/3 6"), m) == []          # triplet quarters over two beats
    msg = "line 2: a triplet group must start on a beat or a division and fill it exactly"
    assert staged.tuplet_problems(row("~4 2/3 2/3 2/3 2/3 8"), m, 2) == [msg]   # four: ends off the grid
    assert staged.tuplet_problems(row("~4.5 2/3 2/3 2/3 7.5 ~2"), m, 2) == [msg]   # starts off a division
    # final review: a triplet starting on a division must not straddle the beat after it
    assert staged.tuplet_problems(row("~5 2/3 2/3 2/3 9"), m, 2) == [msg]   # and-of-3 to and-of-4: straddles beat 4
    assert staged.tuplet_problems(row("~1 2/3 2/3 2/3 13"), m, 2) == [msg]
    assert staged.tuplet_problems(row("~6 2/3 2/3 2/3 8"), m) == []        # on a beat: fine
    assert staged.tuplet_problems(row("~5 1/3 1/3 1/3 1/3 1/3 1/3 8"), m, 2) == [msg]   # two sixteenth triplets across


def test_validate_rhythm_names_a_bad_triplet(tmp_path):
    L, _ = lines2(tmp_path)
    v = staged.validate_rhythm(L, triplet_arts("~4.5 2/3 2/3 2/3 7.5 ~2"))
    assert "line 1: a triplet group must start on a beat or a division and fill it exactly" in v


def test_timing_disagreement_named(tmp_path):
    path, _, side = triplet_draft(tmp_path)
    side["timing"][1] = ["11/4", "1/3"]         # 3/8 quarter off the ABC's 2.375: more than a 32nd
    path.with_suffix(".lyrics.json").write_text(json.dumps(side), encoding="utf-8")
    g0 = score_spec.gates(load_draft(path))["G0_parse"]
    assert g0 and "sidecar timing differs from the ABC by more than a 32nd at note 2" in g0


def test_no_timing_without_tuplets(tmp_path):
    _, lyr = lines2(tmp_path)
    _, _, side = write_draft(tmp_path, LEAD_5_4.format(lyr=lyr))
    assert "timing" not in side


# ---- Task 23: pickups and longer lines ---------------------------------------------------------------------

LYR4 = "lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong,\nThe r+oad is c+old,\nThe w+ind is str+ong.\n"
STRAIGHT = "~2 2 2 2 | 6 ~2"
PICKUP = "pickup: 2 | 4 2 10"       # 'the' a quarter before the barline, night on the downbeat, long held


def pickup_arts(style, rhythms=(STRAIGHT, PICKUP, STRAIGHT, STRAIGHT)):
    return {"plan": {"meter": "4/4", "key": "C", "bpm": 90, "climax_line": 1,
                     "lines": [{"bars": 2, "group": g} for g in "ABCD"]},
            "harmony": {"lines": [{"chords": "C | G", "cadence": "HC"}, {"chords": "F | C", "cadence": "PC"},
                                  {"chords": "C | G", "cadence": "HC"}, {"chords": "G7 | C", "cadence": "PAC"}]},
            "skeleton": {"lines": [{"notes": "E4 | D4"}, {"notes": "F4 | E4"}, {"notes": "E4 | D4"},
                                   {"notes": "D4 | C4"}]},
            "rhythm": {"lines": [{"rhythm": r} for r in rhythms]},
            "surface": {"lines": [{"pitches": "E4 F4 E4 D4"}, {"pitches": "G4 F4 A4 E4"},
                                  {"pitches": "E4 F4 E4 D4"}, {"pitches": "D4 F4 E4 C4"}]},
            "style": style}


def lines4(tmp_path):
    p = tmp_path / "four.en.txt"
    p.write_text(LYR4, encoding="utf-8")
    return staged.facts(p), p


def test_pickup_slots_have_negative_onsets(tmp_path):
    L, _ = lines4(tmp_path)
    rows = staged.rhythm_slots(L, pickup_arts("common_practice"))
    assert [(s[0], s[1], s[2]) for s in rows[1]] == [(-2.0, 2.0, "n"), (0.0, 4.0, "n"), (4.0, 2.0, "n"),
                                                     (6.0, 10.0, "n")]


def test_pickup_passes_the_stress_rule_where_allowed(tmp_path):
    L, _ = lines4(tmp_path)
    with meter_style(form=styles.Form(pickups=True)):
        assert staged.validate_rhythm(L, pickup_arts("t_meter")) == []


def test_pickup_rejected_in_common_practice(tmp_path):
    L, _ = lines4(tmp_path)
    assert staged.validate_rhythm(L, pickup_arts("common_practice")) == [
        "line 2: pickups are not allowed in the common_practice style"]


def test_pickup_needs_rest_at_the_end_of_the_line_before(tmp_path):
    L, _ = lines4(tmp_path)
    with meter_style(form=styles.Form(pickups=True)):
        v = staged.validate_rhythm(L, pickup_arts("t_meter", ("~2 2 2 2 | 8", PICKUP, STRAIGHT, STRAIGHT)))
        assert "line 2: the pickup needs 2 eighths of rest at the end of line 1" in v
        # the pickup takes line 1's breath: its last note must then be held on its own (the held-end rule)
        v = staged.validate_rhythm(L, pickup_arts("t_meter", ("~6 2 2 2 1 ~3", PICKUP, STRAIGHT, STRAIGHT)))
        assert any(x.startswith("line 1: the line's last note") for x in v), v


def test_pickup_renders_a_quarter_before_the_barline(tmp_path):
    from scripts.music_symbolic.score import build_song
    L, lyr = lines4(tmp_path)
    with meter_style(form=styles.Form(pickups=True)):
        lead = staged.assemble(L, pickup_arts("t_meter"), str(lyr), "pickup")
        path, abc, side = write_draft(tmp_path, lead, "pick")
        s = load_draft(path)
        song = build_song(s)
    the2 = next(n for n in s.notes if n.line == 1)
    assert the2.onset == 7.0 and the2.token == "the"         # bar 2 ends at q8: a quarter before the barline
    v = next(x for x in song.vocal if x.line == 1 and x.kind != "breath")
    assert v.onset == 7.0 + song.intro_q


def test_first_line_pickup_gets_an_intro_bar(tmp_path):
    L, lyr = lines4(tmp_path)
    arts = pickup_arts("t_meter", (PICKUP, STRAIGHT, STRAIGHT, STRAIGHT))
    with meter_style(form=styles.Form(pickups=True)):
        assert staged.validate_rhythm(L, arts) == []
        lead = staged.assemble(L, arts, str(lyr), "pickup1")
        s = load_draft(write_draft(tmp_path, lead, "pick1")[0])
    assert s.notes[0].onset == 3.0 and s.notes[1].onset == 4.0 and len(s.bars) == 9


def test_eight_bar_line_where_allowed(tmp_path):
    L, _ = lines2(tmp_path)
    with meter_style(form=styles.Form(bars_per_line=(1, 8))):
        assert staged.validate_plan(L, plan("4/4", style="t_meter", bars=8)) == []
    assert staged.validate_plan(L, plan("4/4", bars=8)) == ["line 1: bars must be a whole number 1-4",
                                                            "line 2: bars must be a whole number 1-4"]
