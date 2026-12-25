"""Takes for the listening set through the node's rounding switch, and its check. takes.py PORT
sw_*: the switch must give the takes made with the test patch again (three cells, seeds 1-8). bl_*: the current Russian blues in both roundings."""
import json, sys, time, urllib.request as u
from pathlib import Path
H = f"http://127.0.0.1:{sys.argv[1]}"; R = Path(__file__).resolve().parents[1]; P = R.parent
JOBS = [("2026-12-25-known-tunes", "korob_rock", "authors", "sw_korob_rock"), ("2026-12-24-rewrite", "en_v3b", "authors", "sw_en_v3b"), ("2026-12-25-jingle", "v1", "authors", "sw_v1"),
        ("2026-12-24-rewrite", "bl_new", "comfyui", "bl_comfyui"), ("2026-12-24-rewrite", "bl_new", "authors", "bl_authors")]
sent = []
for run, song, rounding, cell in JOBS:
    for seed in range(1, 9):
        m = json.loads((P / run / f"takes/{song}_s{seed}.json").read_text()); w = m.pop("workflow"); w.pop("9", None); m.pop("wall_s", None)
        w["20"]["inputs"]["rounding"] = rounding; w["8"]["inputs"]["filename_prefix"] = f"{cell}_s{seed}"
        r = json.load(u.urlopen(u.Request(H + "/prompt", json.dumps({"prompt": w}).encode(), {"Content-Type": "application/json"})))
        sent.append((r["prompt_id"], m, w, dict(tag=f"{cell}_s{seed}", cell=cell, seed=seed, rounding=rounding, control=f"{run}/{song}")))
for pid, m, w, new in sent:
    while pid not in (h := json.load(u.urlopen(f"{H}/history/{pid}"))): time.sleep(.1)
    assert h[pid]["status"]["status_str"] == "success", h[pid]["status"]
    m |= new | {"audio": str(R / "audio" / h[pid]["outputs"]["8"]["audio"][0]["filename"]), "workflow": w}
    (R / f"takes/{new['tag']}.json").write_text(json.dumps(m, ensure_ascii=False, indent=1))
print(len(sent), "takes")
