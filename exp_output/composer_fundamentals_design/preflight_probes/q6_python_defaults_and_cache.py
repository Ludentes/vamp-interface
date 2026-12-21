"""Pre-flight probe q6 (F15, F12b): (1) which dataclass defaults raise at class creation on this Python
(dict/set literals vs frozenset({...}) and field(default_factory=dict)); (2) an interning constructor pattern for
Metre: __new__ returns the cached instance and __init__ does nothing the second time, so Metre(ts) is Metre(ts).
Run: .venv-music/bin/python -I <this file>"""
import json, pathlib, sys, dataclasses
out = {"python": sys.version.split()[0]}
for label, src in [("dict literal", "x: dict = {}"), ("set literal", "x: frozenset = {'free'}"),
                   ("frozenset call", "x: frozenset = frozenset({'free'})"),
                   ("default_factory", "x: dict = dataclasses.field(default_factory=dict)")]:
    code = f"@dataclasses.dataclass(frozen=True)\nclass T:\n    {src}\n"
    try:
        exec(code, {"dataclasses": dataclasses}); out[label] = "ok"
    except Exception as e:  # noqa: BLE001
        out[label] = f"{type(e).__name__}: {e}"
class Metre:
    _cache: dict = {}
    builds = 0
    def __new__(cls, ts, groups=None):
        key = (ts, groups)
        inst = cls._cache.get(key)
        if inst is None:
            inst = super().__new__(cls); inst._built = False; cls._cache[key] = inst
        return inst
    def __init__(self, ts, groups=None):
        if self._built: return
        Metre.builds += 1; self.ts, self.groups, self._built = ts, groups, True
a, b, c = Metre("4/4"), Metre("4/4"), Metre("5/4", "3+2")
out["interned"] = a is b and a is not c
out["builds_for_three_calls"] = Metre.builds
print(out)
pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
