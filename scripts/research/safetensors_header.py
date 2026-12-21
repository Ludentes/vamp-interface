"""Read a safetensors file's header (tensor names, shapes, metadata such as LoRA alpha) over HTTP range requests, without downloading weights. Usage: safetensors_header.py <url>"""
import sys,struct,json,subprocess
url=sys.argv[1]
b=subprocess.run(["curl","-sL","-r","0-7",url],capture_output=True).stdout
n=struct.unpack("<Q",b[:8])[0]
h=subprocess.run(["curl","-sL","-r",f"8-{7+n}",url],capture_output=True).stdout
d=json.loads(h)
meta=d.pop("__metadata__",None)
ks=sorted(d)
print(url.split('/')[3:5], "n_tensors",len(ks),"meta",str(meta)[:200])
for k in ks[:4]+ks[-2:]: print("  ",k,d[k]["shape"],d[k]["dtype"])
