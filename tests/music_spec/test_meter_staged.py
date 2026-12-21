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
