"""Which genre does each take sound like? CLAP (laion/clap-htsat-unfused) picks among the six names plus three decoys.
The free takes (p_*, no guide) and real use of the same captions are the ceiling; a judge that fails there says nothing about the covers.
Usage: genre.py OUT.json AUDIO_GLOB"""
import glob, json, re, sys
import subprocess
import numpy as np, torch
from transformers import ClapModel, ClapProcessor
N = {"pop": "modern pop", "disco": "disco", "bossa": "bossa nova", "funk": "funk", "reggae": "reggae", "rock": "rock",
     "ballad": "piano ballad", "jazz": "jazz swing", "folk": "acoustic folk"}
T = ["This is a {} song.", "{} music", "a {} track with a female singer"]
M = "laion/clap-htsat-unfused"   # larger_clap_music fails the control (judge_control.py)
d = "cuda"; m = ClapModel.from_pretrained(M).to(d).eval(); p = ClapProcessor.from_pretrained(M)
vec = lambda o: torch.nn.functional.normalize(o if torch.is_tensor(o) else o.pooler_output, dim=-1)
out = {}
with torch.no_grad():
    te = torch.stack([vec(m.get_text_features(**p(text=[t.format(v) for t in T], return_tensors="pt", padding=True).to(d))).mean(0) for v in N.values()])
    te = torch.nn.functional.normalize(te, dim=-1)
    for f in sorted(glob.glob(sys.argv[2])):
        y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", f, "-ac", "1", "-ar", "48000", "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)
        w = [y[i:i + 480000] for i in range(0, max(1, len(y) - 240000), 240000)]          # 10 s windows, half overlapped
        a = vec(m.get_audio_features(**p(audio=w, sampling_rate=48000, return_tensors="pt").to(d))).mean(0)
        s = (torch.nn.functional.normalize(a, dim=-1) @ te.T).cpu().numpy()
        out[re.sub(r"_00001.*", "", f.split("/")[-1])] = {k: round(float(x), 4) for k, x in zip(N, s)}
json.dump(out, open(sys.argv[1], "w"), indent=1); print(len(out), "takes judged")
