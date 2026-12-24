"""Checks inventory.json against the files as they are now. Usage: python3 check_inventory.py   (exit 1 on any problem)
1. every set_at / used_at line exists and holds the recorded snippet, and the set_at snippet (or the lines next to it) holds a word of the
   setting's id or a number of its value; 2. every evidence line exists and holds its snippet, and every number quoted from it stands in that document;
3. values said to be confirmed in the run match the run's workflow; 4. ids are unique, enums are legal, tested entries have evidence."""
import json, re, sys
from pathlib import Path
from inv_lib import full, walk, RUN, OUT
STATUS = {"tested", "authors", "inferred", "never_tried"}; BY = {"authors", "comfyui", "us", "test"}
KEYS = "id stage name plain_meaning our_value default_elsewhere range set_at used_at chosen_by affects interacts_with evidence how_to_use too_far_sign status".split()
E = json.loads(OUT.read_text()); bad, weak = [], []; ids = [x["id"] for x in E]; cache = {}
def lines(p):
    if p not in cache: cache[p] = full(p).read_text(encoding="utf-8", errors="replace").splitlines() if full(p).exists() else None
    return cache[p]
norm = lambda s: s.replace("−", "-").replace("–", "-").replace("\u2011", "-")
nums = lambda s: re.findall(r"\d+(?:\.\d+)?", norm(s).replace(",", ""))
def at(ref, snip, who):
    p, n = ref.rsplit(":", 1); L = lines(p)
    if L is None or int(n) > len(L) or snip not in L[int(n) - 1]: bad.append(f"{who}: {ref} does not hold {snip!r}"); return None
    return L, int(n)
for x in E:
    i = x["id"]
    if [k for k in KEYS if k not in x]: bad.append(f"{i}: missing keys")
    if x["status"] not in STATUS or x["chosen_by"] not in BY: bad.append(f"{i}: illegal status or chosen_by")
    if x["status"] == "tested" and not x["evidence"]: bad.append(f"{i}: tested without evidence")
    for k in x["interacts_with"]:
        if k not in ids: bad.append(f"{i}: interacts_with unknown {k}")
    r = at(x["set_at"], x["set_match"], i) if x["set_at"] else bad.append(f"{i}: no set_at")
    if r:
        L, n = r; near = norm(" ".join(L[max(0, n - 2):n + 3])).lower()
        words = [w for w in re.split(r"[_\W]+", (i + " " + x["name"] + " " + x["our_value"]).lower()) if len(w) > 3]
        same = {float(v) for v in nums(near)} & {float(v) for v in nums(x["our_value"])}
        if not same and not any(w in near for w in words): weak.append(f"{i}: {x['set_at']}")
    if x["used_at"]: at(x["used_at"], x["used_match"], i)
    for v in x["evidence"]:
        r = at(v["doc"], v["match"], i + " evidence")
        if r:
            have = {float(q) for q in nums(" ".join(r[0]))}
            miss = [q for q in nums(v["number"]) if float(q) not in have]
            if miss: bad.append(f"{i}: {miss} not in {v['doc']}")
            near = {float(q) for q in nums(" ".join(r[0][max(0, r[1] - 7):r[1] + 6]))}
            far = [q for q in nums(v["number"]) if float(q) not in near]
            if far: weak.append(f"{i}: {far} in the document but not near {v['doc']}")
    if "confirmed_in_run" in x:
        m = re.search(r": (\S+)\.(\w+) = (.*)$", x["confirmed_in_run"])
        got = [w["inputs"].get(m[2]) for w in walk(RUN) if w["class_type"] == m[1]]
        if json.loads(m[3]) not in got: bad.append(f"{i}: run says {got}")
for i in {i for i in ids if ids.count(i) > 1}: bad.append(f"duplicate id {i}")
print(f"{len(E)} entries, {sum(len(x['evidence']) for x in E)} evidence items, {sum('confirmed_in_run' in x for x in E)} values confirmed in the run")
for t, l in (("PROBLEM", bad), ("LOOK", weak)):
    for b in l: print(t, b)
sys.exit(bool(bad))
