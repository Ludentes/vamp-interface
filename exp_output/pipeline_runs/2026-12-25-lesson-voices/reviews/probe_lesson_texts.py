"""Prints every text of the named lessons, en and ru side by side, without the claims' JSON. A choice's `reply` is not printed."""
import json, sys
def walk(n, p=""):
    if isinstance(n, dict):
        if set(n) >= {"en", "ru"}:
            print(f"{p}\n  EN {n['en']}\n  RU {n['ru']}"); return
        for k, v in n.items():
            if k == "claims": print("  claims", [(c["from"], c["value"]) for c in v])
            else: walk(v, f"{p}.{k}")
    elif isinstance(n, list):
        for i, v in enumerate(n): walk(v, f"{p}[{i}]")
    else: print(p, n)
for name in sys.argv[1:]:
    print("=====", name); walk(json.load(open(f"playground/public/lessons/{name}.json")))
