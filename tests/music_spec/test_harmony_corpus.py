"""harmony's readings against human Roman-numeral labels: a When in Rome subset (composer-fundamentals plan Task 14).

The fixture is tests/fixtures/when_in_rome/ (SOURCE.md: what, from where, which licence). This test reads each
RomanText analysis with music21 (a test reading a fixture: harmony is not the parser here), turns every chord into
one of our symbols by root, quality and bass, and reads each run of chords in one annotated key with
`harmony.analyse`. On the chords the analyst labelled applied (V/x), mixture or augmented sixth it compares our kind
(and, for applied chords, our target) with theirs.

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec/test_harmony_corpus.py -q -s
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "tests/fixtures/when_in_rome"
if not (FIXTURE / "SOURCE.md").exists():
    pytest.skip("When in Rome fixture pending Kirill's fetch confirmation (plan Task 14, F24)", allow_module_level=True)
sys.path.insert(0, str(REPO))

from music21 import converter, roman  # noqa: E402

from scripts.music_spec.harmony import analyse, our_name, parse_key  # noqa: E402
from scripts.music_spec.spec import QUALITY_INTERVALS  # noqa: E402
from scripts.music_spec.styles import COMMON_PRACTICE as CP  # noqa: E402

FLOOR = 0.69   # measured 2026-12-21 after review fix round 1: 68/98 = 0.694 (applied 39/56, mixture 26/32, aug6 3/10); was 0.56


def symbol(rn) -> str | None:
    """Our chord symbol for a music21 RomanNumeral: the root (music21's first, then each chord tone) whose interval
    set is one of our qualities exactly, or with only the fifth missing (an Italian sixth as a seventh chord);
    "/bass" when the bass is not the root. None when no quality fits (added-note labels and the like)."""
    pcs = {p.pitchClass for p in rn.pitches}
    roots = [rn.root()] + [p for p in rn.pitches if p.name != rn.root().name]
    for root in roots:
        rel = {(pc - root.pitchClass) % 12 for pc in pcs}
        for q, iv in QUALITY_INTERVALS.items():
            full = set(iv)
            if rel == full or (7 in full and rel == full - {7} and len(full) == 4):
                bass = rn.bass()
                name = our_name(root.name)
                return name + q + ("" if bass.name == root.name else "/" + our_name(bass.name))
    return None


def human_kind(rn) -> str | None:
    fig = rn.figure
    if any(t in fig for t in ("It", "Ger", "Fr")):
        return "aug6"
    if rn.secondaryRomanNumeral is not None:
        return "applied"
    if rn.isMixture():
        return "mixture"
    return None


def key_name(k) -> str:
    return our_name(k.tonic.name) + ("m" if k.mode == "minor" else "")


def compare_piece(path: Path) -> list[tuple[str, bool, str]]:
    """[(human kind, agreement, description)] for the labelled chords of one analysis."""
    s = converter.parse(path.read_text(encoding="utf-8"), format="romanText")
    rns = [r for r in s.recurse().getElementsByClass(roman.RomanNumeral)]
    labelled = [(rn, symbol(rn)) for rn in rns]
    labelled = [(rn, sym) for rn, sym in labelled if sym is not None]   # unconvertible labels are left out
    # music21 restates a held chord in every bar; a lead sheet writes it once: merge repeats in one key
    labelled = [x for k, x in enumerate(labelled)
                if k == 0 or (x[0].figure, x[0].key) != (labelled[k - 1][0].figure, labelled[k - 1][0].key)]
    runs: list[list] = []
    for rn, sym in labelled:    # one run per stretch in one annotated key
        if not runs or rn.key != runs[-1][0][0].key:
            runs.append([])
        runs[-1].append((rn, sym))
    out = []
    for k, run in enumerate(runs):
        key = run[0][0].key
        nxt = runs[k + 1][0][1] if k + 1 < len(runs) else None   # the next key's first chord, as across a line end
        readings = analyse([sym for _, sym in run], parse_key(key_name(key)), CP, nxt).readings
        for (rn, sym), r in zip(run, readings):
            want = human_kind(rn)
            if want is None:
                continue
            ok = r.kind == want
            if want == "applied":
                ok = ok and (r.target or "").lower() == rn.secondaryRomanNumeral.figure.lower()
            out.append((want, ok, f"{path.stem}: {rn.figure} in {key_name(key)} as {sym}: {r.kind} {r.figure}"))
    return out


def test_agreement_floor():
    rows = [row for p in sorted(FIXTURE.glob("*.rntxt")) for row in compare_piece(p)]
    assert rows, "no labelled chords found"
    for kind in ("applied", "mixture", "aug6"):
        k = [ok for w, ok, _ in rows if w == kind]
        print(f"{kind}: {sum(k)}/{len(k)} = {sum(k) / len(k):.3f}" if k else f"{kind}: none")
    rate = sum(ok for _, ok, _ in rows) / len(rows)
    print(f"all: {sum(ok for _, ok, _ in rows)}/{len(rows)} = {rate:.3f}")
    for w, ok, d in rows:
        if not ok:
            print("DISAGREE", w, d)
    assert rate >= FLOOR


def test_scripts_never_read_the_corpus():
    hits = [str(p) for p in (REPO / "scripts").rglob("*.py") if "when_in_rome" in p.read_text(encoding="utf-8")]
    assert hits == []
