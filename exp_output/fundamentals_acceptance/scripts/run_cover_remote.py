"""Run run_cover.py against a remote ComfyUI (the Windows 3090 shard, docs/runbooks/comfyui-windows-shard.md).

Same arguments and archive layout as run_cover.py; only I/O is redirected:
- guide audio is uploaded through ComfyUI's /upload/image API (it accepts any file type) into input/fundamentals/;
- after each take the SaveAudio output is downloaded through /view into $COVER_AUDIO (default <archive>/audio), so
  takes/<tag>.json points at a local file exactly as a local run;
- the lyric-coverage node writes its report on the remote box at the same absolute path (Windows maps the leading "/"
  to C:\\), and it is copied back with scp (ssh alias given by --ssh, default "shard").

Usage: python run_cover_remote.py --server 192.168.87.25:8188 [run_cover.py args]
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cover as RC  # noqa: E402

SSH = "shard"
if "--ssh" in sys.argv:
    i = sys.argv.index("--ssh")
    SSH = sys.argv[i + 1]
    del sys.argv[i:i + 2]
SERVER = sys.argv[sys.argv.index("--server") + 1] if "--server" in sys.argv else None
if not SERVER:
    sys.exit("run_cover_remote.py needs --server host:port")


def upload(src: Path) -> str:
    src = Path(src)
    h = hashlib.sha1(str(src.resolve()).encode()).hexdigest()[:8]
    name = f"{src.stem}_{h}{src.suffix}"
    boundary = uuid.uuid4().hex
    body = b"".join([
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"subfolder\"\r\n\r\nfundamentals\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
        "Content-Type: application/octet-stream\r\n\r\n".encode(), src.read_bytes(), f"\r\n--{boundary}--\r\n".encode()])
    req = urllib.request.Request(f"http://{SERVER}/upload/image", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        out = json.loads(r.read())
    return f"{out.get('subfolder', 'fundamentals')}/{out['name']}"


_staged: dict[str, str] = {}


def stage_input(src: Path) -> str:
    key = str(Path(src).resolve())
    if key not in _staged:
        _staged[key] = upload(Path(src))
    return _staged[key]


_run_one = RC.RA.run_one


def run_one(server, wf):
    hist, wall = _run_one(server, wf)
    if hist.get("status", {}).get("status_str") == "success":
        f = hist["outputs"]["8"]["audio"][0]
        dst = Path(os.environ.get("COVER_AUDIO", str(RC.ARCH / "audio"))) / f.get("subfolder", "") / f["filename"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        q = urllib.parse.urlencode({"filename": f["filename"], "subfolder": f.get("subfolder", ""), "type": "output"})
        with urllib.request.urlopen(f"http://{server}/view?{q}", timeout=300) as r:
            dst.write_bytes(r.read())
        for node in wf.values():
            sp = node.get("inputs", {}).get("save_path") if node.get("class_type") == "AceStepLyricCoverage" else None
            if sp:
                for p in (sp, os.path.splitext(sp)[0] + "_mats.npz"):
                    Path(p).parent.mkdir(parents=True, exist_ok=True)
                    subprocess.run(["scp", "-q", f"{SSH}:C:{p}", p], check=False)
    return hist, wall


RC.stage_input = stage_input
RC.RA.run_one = run_one

if __name__ == "__main__":
    RC.main()
