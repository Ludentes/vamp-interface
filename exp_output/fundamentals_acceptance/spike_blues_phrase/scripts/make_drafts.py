"""Phrase-and-fill re-draft of blues_ru_a1: same words, chords, pitches; only durations change. Runs the composer's five
stage validators (staged.py) on the original artifacts and on the new rhythm at 60/76/90 bpm, assembles the leads and
composes abc + sidecar into drafts/."""
import copy, json, sys
from pathlib import Path
REPO = Path("/home/newub/w/vamp-interface"); sys.path.insert(0, str(REPO))
from scripts.music_spec import staged, compose
SP = REPO / "exp_output/fundamentals_acceptance/spike_blues_phrase"
LYR = "data/song_spec/lyrics/umka_blues.ru.txt"
ART = json.loads((REPO / "exp_output/fundamentals_acceptance/blues/staged/blues_ru_a1/artifacts.json").read_text())
A = "1 1 2 | 1 1 3 1 | 2 2 2 _3 | ~13"                        # lines 1, 2
B = "~1 1 1 1 2 1 1 | 1 _1 2 1 1 4 | ~14"                     # lines 4, 5
C = "~1 1 2 1 1 1 2 | 1 2 2 3 1 | ~14"                        # lines 7, 8
RHYTHM = [A, A,
          "2 1 1 2 1 2 | 1 1 1 2 2 3 | ~13",                  # line 3
          B, B,
          "~1 1 2 1 1 2 | 2 2 1 1 1 1 3 | ~13",               # line 6
          C, C,
          "~1 1 2 2 1 2 | 1 2 1 1 2 3 2 | ~11"]               # line 9
lines = staged.facts(REPO / LYR)

def check(a):
    return {k: f(lines, a) for k, f in staged.VALIDATORS.items()}

def body(t):
    return [l for l in t.splitlines() if l and not l.startswith(("#", "bpm:"))]

report = {}
orig_lead = (REPO / "data/song_spec/drafts/fundamentals/blues_ru_a1.lead").read_text()
assert body(staged.assemble(lines, ART, LYR, "x")) == body(orig_lead), "artifacts do not reproduce the original lead"
report["original_60"] = check(ART)
for bpm in (60, 76, 90):
    a = copy.deepcopy(ART); a["plan"]["bpm"] = bpm
    for l, r in zip(a["rhythm"]["lines"], RHYTHM):
        l["rhythm"] = r
    report[f"phrase_{bpm}"] = check(a)
    name = f"blues_p{bpm}"
    text = staged.assemble(lines, a, LYR, name)
    (SP / "drafts" / f"{name}.lead").write_text(text)
    abc, side = compose.build(text)
    side["written_by"] = "spike_blues_phrase make_drafts.py (blues_ru_a1 with the rhythm rewritten)"
    (SP / "drafts" / f"{name}.abc").write_text(abc)
    (SP / "drafts" / f"{name}.lyrics.json").write_text(json.dumps(side, ensure_ascii=False, indent=1))
    (SP / "drafts" / f"{name}.artifacts.json").write_text(json.dumps(a, ensure_ascii=False, indent=1))
(SP / "results/validators.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
for k, v in report.items():
    print(k, {s: len(x) for s, x in v.items()})
    for s, x in v.items():
        for m in x:
            print("   ", s, "|", m)
