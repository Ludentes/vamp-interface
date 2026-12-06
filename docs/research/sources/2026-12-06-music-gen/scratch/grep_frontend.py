"""Grep the installed ComfyUI frontend bundle for UI strings (menu paths, app mode, import)."""
import sys, re, pathlib
root = pathlib.Path(sys.argv[1])
pats = sys.argv[2:]
for f in sorted(root.glob("*.js")):
    s = f.read_text(errors="replace")
    for p in pats:
        for m in re.finditer(p, s):
            a, b = max(0, m.start()-120), min(len(s), m.end()+120)
            print(f"{f.name}: ...{s[a:b]!r}...")
