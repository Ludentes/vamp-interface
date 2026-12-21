"""Pre-flight probe q8 (F12, yue2 meters): does the plan's legacy rule on a 1/12-quarter grid, with off-grid
positions falling to 0.125, reproduce today's Spec.metric_weight and Spec.beat_length for the five allowed
meters and the meters the tracked yue2 drafts use (1/4, 3/8, 5/8, 7/8, 9/8) plus 2/8, 4/8, 2/2? Checked at
every 1/12 point and at every 1/48 point (off-grid positions included). Reads the current (pre-change) spec.py.
Run: .venv-music/bin/python -I exp_output/composer_fundamentals_design/preflight_probes/q8_legacy_rule_vs_spec.py"""
import json, pathlib, sys
from fractions import Fraction as F
REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.music_spec import spec as S
src = pathlib.Path(__file__).with_name("q3_meter_groups.py").read_text().split("def group_rule")[0]
ns = {}; exec(compile(src.split("def m21_grid")[0] + "def legacy" + src.split("def legacy")[1], "q3_legacy", "exec"), ns)
legacy = ns["legacy"]
out = {}
for ts in ["2/4", "3/4", "4/4", "6/8", "12/8", "1/4", "2/8", "3/8", "4/8", "5/8", "7/8", "9/8", "2/2"]:
    n, d = map(int, ts.split("/"))
    bar = F(4 * n, d)
    sp = S.Spec("x", 100, "C", [(0.0, float(bar), (n, d))], [], [])
    table = {F(k, 12): legacy(n, d, F(k, 12)) for k in range(int(bar * 12))}
    def ours(p):
        g = min(table, key=lambda q: abs(q - p))
        return table[g] if abs(g - p) < F(1, 10**6) else 0.125
    bad = [str(F(k, 48)) for k in range(int(bar * 48)) if ours(F(k, 48)) != sp.metric_weight(k / 48)]
    out[ts] = {"mismatches_on_1_48_grid": bad[:5], "n_mismatches": len(bad), "beat_length": sp.beat_length((n, d))}
    print(ts, out[ts])
pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1))
