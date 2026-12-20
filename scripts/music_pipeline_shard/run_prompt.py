"""Submit one API-format workflow to ComfyUI, time every node via the websocket, fetch outputs.

Usage: uv run --with websocket-client scripts/music_pipeline_shard/run_prompt.py \
         --url http://127.0.0.1:8189 --workflow wf.json --out exp_output/music_pipeline/<run>

Writes <out>/timings.json (per-node wall seconds, status, errors) and downloads every output file.
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import websocket


def http_json(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8189")
    ap.add_argument("--workflow", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=3600)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wf = json.loads(Path(a.workflow).read_text(encoding="utf-8-sig"))
    client_id = uuid.uuid4().hex
    ws_url = a.url.replace("http", "ws", 1) + f"/ws?clientId={client_id}"
    ws = websocket.create_connection(ws_url, timeout=a.timeout)
    deadline = time.monotonic() + a.timeout

    t_submit = time.time()
    resp = http_json(a.url + "/prompt", {"prompt": wf, "client_id": client_id})
    pid = resp["prompt_id"]
    if resp.get("node_errors"):
        print("node_errors:", json.dumps(resp["node_errors"], indent=1))

    nodes, cur, t_cur = {}, None, None
    status, error = "unknown", None

    def close_current(now):
        if cur is not None:
            nodes[cur]["seconds"] = round(now - t_cur, 3)

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            close_current(time.time())
            status, error = "timeout", {"timeout_seconds": a.timeout}
            break
        ws.settimeout(remaining)
        try:
            msg = ws.recv()
        except websocket.WebSocketTimeoutException:
            close_current(time.time())
            status, error = "timeout", {"timeout_seconds": a.timeout}
            break
        if not isinstance(msg, str):
            continue  # binary previews
        m = json.loads(msg)
        typ, d = m.get("type"), m.get("data", {})
        if d.get("prompt_id") not in (None, pid):
            continue
        now = time.time()
        if typ == "execution_cached":
            for n in d.get("nodes", []):
                nodes[n] = {"class": wf.get(n, {}).get("class_type"), "cached": True, "seconds": 0.0}
        elif typ == "executing":
            close_current(now)
            cur = d.get("node")
            t_cur = now
            if cur is None:  # prompt finished
                status = status if status != "unknown" else "success"
                break
            nodes[cur] = {"class": wf.get(cur, {}).get("class_type"), "cached": False}
            print(f"{now - t_submit:8.1f}s  start {cur} {nodes[cur]['class']}", flush=True)
        elif typ == "execution_error":
            close_current(now)
            status, error = "error", {k: d.get(k) for k in ("node_id", "node_type", "exception_message", "traceback")}
            print("ERROR:", d.get("node_type"), d.get("exception_message"))
            break
        elif typ == "execution_interrupted":
            close_current(now)
            status, error = "interrupted", {k: d.get(k) for k in ("node_id", "node_type", "executed")}
            print("INTERRUPTED at", d.get("node_type"))
            break
        elif typ == "execution_success":
            close_current(now)
            status = "success"
            break
    total = round(time.time() - t_submit, 3)
    ws.close()

    hist = http_json(f"{a.url}/history/{pid}").get(pid, {})
    hist_status = hist.get("status", {}).get("status_str")
    if status == "success" and hist_status not in (None, "success"):
        status = f"history:{hist_status}"
    files = []
    for node_id, o in hist.get("outputs", {}).items():
        for kind in ("audio", "images", "gifs"):
            for f in o.get(kind, []):
                q = urllib.parse.urlencode({"filename": f["filename"], "subfolder": f.get("subfolder", ""), "type": f.get("type", "output")})
                sub = f.get("subfolder", "").replace("/", "_").replace("\\", "_")
                dest = out / f"{node_id}_{sub + '_' if sub else ''}{f['filename']}"
                n = 1
                while dest.exists() and any(x["local"] == str(dest) for x in files):
                    dest = dest.with_name(f"{dest.stem}.{n}{dest.suffix}")
                    n += 1
                with urllib.request.urlopen(f"{a.url}/view?{q}", timeout=300) as r:
                    dest.write_bytes(r.read())
                files.append({"node": node_id, "server_file": f, "local": str(dest)})

    rec = {"prompt_id": pid, "status": status, "total_seconds": total, "nodes": nodes,
           "error": error, "files": files, "workflow": a.workflow}
    (out / "timings.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({"status": status, "total_seconds": total, "files": [f["local"] for f in files]}, indent=1))
    raise SystemExit(0 if status == "success" else 1)


if __name__ == "__main__":
    main()
