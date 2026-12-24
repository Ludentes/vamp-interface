"""parameters.md#setting_id -> the heading's real anchor, in all chapters. Fails on an unknown id or a dead link."""
import json, re, sys
from pathlib import Path
D = Path("docs/number-guide"); I = {e["id"]: e for e in json.loads(Path("exp_output/number_guide/parameters/inventory.json").read_text())}
slug = lambda t: re.sub(r"[^\w\- ]", "", t.lower()).replace(" ", "-"); heads = lambda p: {slug(l.lstrip("# ")) for l in p.read_text().splitlines() if l.startswith("#")}; H = heads(D / "parameters.md"); bad = []
for p in D.glob("*.md"):
    t = p.read_text(); n = re.sub(r"parameters\.md#(\w+)\)", lambda m: f"parameters.md#{slug(I[m[1]]['name'])})" if m[1] in I else m[0], t)
    if n != t: p.write_text(n)
    for f, a in re.findall(r"\]\(([\w./-]+)(?:#([^)]+))?\)", n):
        q = D / f
        if not q.exists(): bad.append(f"{p.name}: {f}")
        elif a and a not in heads(q): bad.append(f"{p.name}: {f}#{a}")
print("dead links:", bad or "none"); sys.exit(bool(bad))
