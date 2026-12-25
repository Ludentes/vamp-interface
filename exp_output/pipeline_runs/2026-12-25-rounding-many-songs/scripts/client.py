"""Send the stored takes of ten cells to a running ComfyUI and save what comes back. client.py ARM PORT"""
import json, sys, time, urllib.request as u
from pathlib import Path
arm, port = sys.argv[1:]; R = Path(__file__).resolve().parents[1]; P = R.parent; H = f"http://127.0.0.1:{port}"
S = {"2026-12-25-known-tunes": ["korob_rock", "korob_pop", "ode_pop", "auld_rock"], "2026-12-24-rewrite": ["en_v3b"],
     "2026-12-25-genre-scan": ["h_funk", "h_disco", "h_reggae", "h_bossa"], "2026-12-25-jingle": ["v1"]}
sent = []
for run, songs in S.items():
    for song in songs:
        for seed in range(1, 9):
            m = json.loads((P / run / f"takes/{song}_s{seed}.json").read_text()); w = json.loads(json.dumps(m["workflow"])); w.pop("9")
            cell = f"{arm}_{song}"; w["8"]["inputs"]["filename_prefix"] = f"{cell}_s{seed}"
            r = u.urlopen(u.Request(H + "/prompt", json.dumps({"prompt": w}).encode(), {"Content-Type": "application/json"}))
            sent.append((json.load(r)["prompt_id"], m, cell, seed, f"{run}/{song}"))
for pid, m, cell, seed, control in sent:
    while pid not in (h := json.load(u.urlopen(f"{H}/history/{pid}"))): time.sleep(.1)
    assert h[pid]["status"]["status_str"] == "success", h[pid]["status"]
    f = R / "audio" / h[pid]["outputs"]["8"]["audio"][0]["filename"]
    m = {k: v for k, v in m.items() if k not in ("workflow", "wall_s")} | dict(tag=f"{cell}_s{seed}", cell=cell, seed=seed, audio=str(f), rounding=arm, control=control)
    (R / f"takes/{cell}_s{seed}.json").write_text(json.dumps(m, ensure_ascii=False, indent=1))
print(arm, len(sent), "takes")
