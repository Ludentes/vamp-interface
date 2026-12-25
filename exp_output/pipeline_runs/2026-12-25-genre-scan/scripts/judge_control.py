"""Control for the genre judge: our own accepted jazz/blues, a piano song, plain noise and a sine, with descriptions a working judge must match."""
import subprocess, sys, glob, numpy as np, torch, transformers
from transformers import ClapModel, ClapProcessor
A = dict(a.split("=", 1) for a in sys.argv[2:]); T = ["jazz with walking bass and swing drums", "blues shuffle", "solo piano", "white noise", "a pure beep tone", "distorted electric guitar rock"]
M = sys.argv[1]; m = ClapModel.from_pretrained(M).eval(); p = ClapProcessor.from_pretrained(M); print(M, transformers.__version__)
V = lambda o: torch.nn.functional.normalize(o if torch.is_tensor(o) else o.pooler_output, dim=-1)
S = {k: np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", "10", "-t", "10", "-i", f, "-ac", "1", "-ar", "48000", "-f", "f32le", "-"], capture_output=True).stdout, np.float32) for k, f in A.items()}
S["noise"] = np.random.default_rng(0).normal(0, .1, 480000).astype("f4"); S["beep"] = (.2 * np.sin(2 * np.pi * 1000 * np.arange(480000) / 48000)).astype("f4")
with torch.no_grad():
    t = V(m.get_text_features(**p(text=T, return_tensors="pt", padding=True)))
    for k, y in S.items():
        try: i = p(audio=[y], sampling_rate=48000, return_tensors="pt")
        except Exception: i = p(audios=[y], sampling_rate=48000, return_tensors="pt")
        s = (V(m.get_audio_features(**i)) @ t.T)[0]; print(f"  {k:7s}", "->", T[int(s.argmax())], [round(float(x), 2) for x in s])
