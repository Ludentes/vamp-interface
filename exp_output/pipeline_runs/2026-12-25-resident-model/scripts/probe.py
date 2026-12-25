"""Time takes on a running ComfyUI from its own stamps, node by node, with memory after each take. Throwaway spike code.

Run with ComfyUI's python (it has aiohttp): probe.py CELL UNIT --takes FILE... --seeds 1-8 [--lean] [--rounds N]
One line per take in results/takes_CELL.jsonl."""
import argparse, asyncio, hashlib, json, subprocess, time, uuid
from pathlib import Path
import aiohttp, av, numpy as np

R = Path(__file__).resolve().parents[1]; RUNS = R.parent; HOST = "127.0.0.1:8244"


def pcm(path):
    with av.open(str(path)) as f:
        return np.concatenate([x.to_ndarray().reshape(-1) for x in f.decode(audio=0)])


def memory(unit):
    ram = int(subprocess.run(["systemctl", "--user", "show", unit, "-p", "MemoryCurrent", "--value"], capture_output=True, text=True).stdout)
    pid = subprocess.run(["systemctl", "--user", "show", unit, "-p", "MainPID", "--value"], capture_output=True, text=True).stdout.strip()
    rss = next(int(l.split()[1]) for l in open(f"/proc/{pid}/status") if l.startswith("VmRSS")) / 2**20
    anon = next(int(l.split()[1]) for l in open(f"/proc/{pid}/status") if l.startswith("RssAnon")) / 2**20
    gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    vram = sum(int(l.split(",")[1]) for l in gpu.splitlines() if l.split(",")[0].strip() == pid)
    return {"unit_gb": round(ram / 2**30, 2), "rss_gb": round(rss, 2), "anon_gb": round(anon, 2), "vram_gb": round(vram / 1024, 2)}


async def one(s, ws, cid, wf):
    t0 = time.time(); nodes, cur = {}, None
    async with s.post(f"http://{HOST}/prompt", json={"prompt": wf, "client_id": cid}) as r:
        d = await r.json(); assert r.status == 200, d
    pid = d["prompt_id"]
    async for m in ws:
        if m.type != aiohttp.WSMsgType.TEXT: continue
        e = json.loads(m.data); x = e.get("data", {})
        if x.get("prompt_id") != pid: continue
        now = time.time()
        if e["type"] == "executing":
            if cur: nodes[cur[0]] = nodes.get(cur[0], 0) + now - cur[1]
            cur = (x["node"], now) if x.get("node") else None
        if e["type"] in ("execution_success", "execution_error", "execution_interrupted"):
            done = now; kind = e["type"]; break
    for _ in range(100):
        async with s.get(f"http://{HOST}/history/{pid}") as r: h = await r.json()
        if pid in h: break
        await asyncio.sleep(0.02)
    ms = {k: v.get("timestamp") for k, v in h[pid]["status"]["messages"]}
    out = h[pid]["outputs"].get("8", {}).get("audio", [None])[0]
    ran = any(wf[k]["class_type"].startswith("KSampler") for k in nodes if k in wf)
    return {"ok": kind == "execution_success" and ran, "request_to_done_s": round(done - t0, 3),
            "comfy_s": round((ms.get("execution_success", 0) - ms["execution_start"]) / 1000, 3),
            "nodes": {f"{k} {wf[k]['class_type']}": round(v, 3) for k, v in nodes.items() if k in wf}}, out


async def main():
    p = argparse.ArgumentParser(); p.add_argument("cell"); p.add_argument("unit"); p.add_argument("--takes", nargs="+", required=True)
    p.add_argument("--seeds", default="1-8"); p.add_argument("--lean", action="store_true"); a = p.parse_args()
    lo, hi = map(int, a.seeds.split("-")); cid = uuid.uuid4().hex; log = open(R / f"results/takes_{a.cell}.jsonl", "w")
    metas = [(t, json.loads((RUNS / t).read_text())) for t in a.takes]
    async with aiohttp.ClientSession() as s, s.ws_connect(f"ws://{HOST}/ws?clientId={cid}", max_msg_size=0) as ws:
        n = 0
        for seed in range(lo, hi + 1):
            for name, m in metas:
                wf = json.loads(json.dumps(m["workflow"])); n += 1; tag = f"{a.cell}_{n:03d}"
                wf["2"]["inputs"]["seed"] = seed; wf["6"]["inputs"]["noise_seed"] = seed
                wf["8"]["inputs"]["filename_prefix"] = tag
                if a.lean: wf.pop("9", None)
                elif "9" in wf: wf["9"]["inputs"]["save_path"] = str(R / f"audio/{tag}_aas.json")
                res, out = await one(s, ws, cid, wf)
                row = {"cell": a.cell, "n": n, "song": Path(name).stem, "seed": seed, "seconds": m["seconds"], **res, **memory(a.unit)}
                if out:
                    x = pcm(R / "audio" / out["filename"]); row["sha"] = hashlib.sha256(x.tobytes()).hexdigest()[:16]
                    old = Path(m["audio"]).with_name(f"{m['cell']}_s{seed}_00001.flac")
                    if old.exists():
                        y = pcm(old); row["same_as_stored"] = bool(x.shape == y.shape and np.array_equal(x, y))
                        if x.shape == y.shape:
                            k = 32768.0 if x.dtype == np.int16 else (2.0**31 if x.dtype == np.int32 else 1.0)
                            row["diff_max"] = float(np.abs(x.astype(np.float64) - y).max() / k)
                log.write(json.dumps(row) + "\n"); log.flush()
                print(n, row["song"], seed, row["ok"], row["request_to_done_s"], row["comfy_s"], row.get("same_as_stored"), row.get("diff_max"), row["rss_gb"], row["vram_gb"], flush=True)

asyncio.run(main())
