"""Helper for build_inventory.py: finds each line reference by a text snippet in the CURRENT file, so numbers never come from memory."""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE / "inventory.json"
C = "/home/newub/w/ComfyUI/"; N = C + "custom_nodes/ace_cover_control/"; UP = "docs/research/sources/2026-12-20-conditioned-vocal/repos/ACE-Step-1.5/"
R = "docs/research/2026-12-"; FA = "exp_output/fundamentals_acceptance/"; PR = "exp_output/pipeline_runs/"; MS = "scripts/music_symbolic/"; ME = "scripts/music_eval/"; SP = "scripts/music_spec/"
RUN = json.loads((REPO / PR / "2026-12-23-jazz/takes/chiA_s6.json").read_text())
ENTRIES, ERRORS = [], []

def full(p): return Path(p) if p.startswith("/") else REPO / p

def find(p, needle, after, what):
    """path + snippet -> path:line of the first line holding the snippet (after the line holding `after`, if given)"""
    f = full(p)
    if not f.exists():
        ERRORS.append(f"{what}: no file {p}"); return None
    on = not after
    for i, ln in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        on = on or after in ln
        if not on: continue
        if needle in ln: return f"{p}:{i}"
    ERRORS.append(f"{what}: {needle!r} not in {p}"); return None

def walk(o):
    if isinstance(o, dict):
        if "class_type" in o: yield o
        for v in o.values(): yield from walk(v)
    elif isinstance(o, list):
        for v in o: yield from walk(v)

def e(id, stage, name, meaning, value, set_, used, by, affects, how, bad, status, default=None, rng=None, inter=(), ev=(), run=None, dead=None, conflict=None):
    """set_/used = (path, snippet[, start after this text]). ev = [(doc, snippet, number, what was compared, n)]. run = (class_type, input, expected)."""
    d = dict(id=id, stage=stage, name=name, plain_meaning=meaning, our_value=value, default_elsewhere=default, range=rng,
             set_at=find(set_[0], set_[1], set_[2] if len(set_) > 2 else None, id + " set_at"), set_match=set_[1],
             used_at=find(used[0], used[1], used[2] if len(used) > 2 else None, id + " used_at") if used else None, used_match=used[1] if used else None,
             chosen_by=by, affects=affects, interacts_with=list(inter),
             evidence=[dict(doc=find(doc, s, None, id + " evidence"), match=s, number=num, compared=cmp, n=n) for doc, s, num, cmp, n in ev],
             how_to_use=how, too_far_sign=bad, status=status)
    if run:
        got = [x["inputs"].get(run[1]) for x in walk(RUN) if x["class_type"] == run[0]]
        if run[2] not in got: ERRORS.append(f"{id}: run has {got}, not {run[2]!r}")
        d["confirmed_in_run"] = f"{PR}2026-12-23-jazz/takes/chiA_s6.json: {run[0]}.{run[1]} = {json.dumps(run[2], ensure_ascii=False)}"
    if dead: d["dead"] = dead
    if conflict: d["conflict"] = conflict
    ENTRIES.append(d)

def save(stage):
    n = sum(x["stage"] == stage for x in ENTRIES)
    OUT.write_text(json.dumps(ENTRIES, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{stage}: {n}")
    p = HERE / "progress.md"; line = f"- written: {stage} ({n} entries)\n"
    if line not in p.read_text(): p.open("a").write(line)
