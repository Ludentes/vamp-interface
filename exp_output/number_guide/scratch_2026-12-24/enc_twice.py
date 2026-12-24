import sys,os,subprocess; sys.argv=sys.argv[:1]; os.chdir("/home/newub/w/ComfyUI"); sys.path.insert(0,"."); import torch,numpy as np,nodes
raw=subprocess.run(["ffmpeg","-v","error","-i","/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/guides/jazz_ru_v6_chiA_d_acc-texture_full_guide.flac","-f","f32le","-ac","2","-ar","48000","-"],capture_output=True).stdout
y=torch.from_numpy(np.frombuffer(raw,np.float32).reshape(1,-1,2).copy())
with torch.no_grad():
    _,_,vae=nodes.CheckpointLoaderSimple().load_checkpoint("ace_step_1.5_turbo_aio.safetensors")
    a=vae.encode(y); b=vae.encode(y); torch.manual_seed(0); c=vae.encode(y); torch.manual_seed(0); d=vae.encode(y)
    n=lambda p,q:float(((p-q)**2).mean()**.5); print("rms z",float(a.pow(2).mean()**.5),"a-b",n(a,b),"seeded c-d",n(c,d))
    x=vae.decode(c); x2=vae.decode(c); print("decode repeat",n(x,x2))
