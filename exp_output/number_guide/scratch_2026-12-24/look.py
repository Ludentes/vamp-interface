import torch
torch.set_printoptions(precision=3,sci_mode=False,linewidth=170)
T=torch.load("exp_output/number_guide/chiA_s6/trace.pt",weights_only=False); a,b=T["token_span"]
s=T["str_lyrics"]; print(len(s),len(T["str_qwen3_06b"]),T["memory"].shape); print([(i,x) for i,x in enumerate(s[:60])]); print("tail",list(enumerate(s))[-6:]); print(repr("".join(T["str_qwen3_06b"])))
f0,f1=int(5.79*25),int(7.11*25)+1; c0,c1=f0//5,f1//5+1
print("codes",c0,c1); print(T["fsq_digits"][0,c0:c1]); print("fsq_in",T["fsq_in"][0,c0:c1]); print("code",T["fsq_code"][0,c0:c1])
print("guide latent frame 150 first 8",T["guide_latent"][0,:8,150],"rms",T["guide_latent"].pow(2).mean().sqrt())
for k,S in enumerate(T["steps"]):
    x,v=S["x"][0],S["v"][0]; t=S["t"]; x0=x-t*v; g=T["guide_latent"][0].T
    print(k,"t",round(t,4),"x rms",round(float(x.pow(2).mean().sqrt()),3),"v rms",round(float(v.pow(2).mean().sqrt()),3),"x0hat rms",round(float(x0.pow(2).mean().sqrt()),3),"cos(x0hat,guide)",round(float(torch.cosine_similarity(x0.flatten(),g.flatten(),0)),3),"cos(x0hat,final)",round(float(torch.cosine_similarity(x0.flatten(),T["final_latent"][0].T.flatten(),0)),3),"frame150 ch0-3 x",x[150,:4],"v",v[150,:4])
print("layer norms step0",[(round(p,1),round(q,1)) for p,q in T["steps"][0]["norms"]])
# lyric tokens of the word = line 1's last-before-comma word
i0=[i for i,x in enumerate(s) if "ф" in x][0]; print("word tokens",[(i,s[i]) for i in range(i0-2,i0+9)])
W=slice(i0,i0+5); best=[]
for k,S in enumerate(T["steps"]):
    for l,w in enumerate(S["xattn"]):
        m=w.float()[:,:,W].sum(-1).mean(-1)
        for h in range(16): best.append((float(m[h]),k,l,h))
best.sort(reverse=True); print(best[:14])
L=len(s); X=T["steps"][2]["xattn"]; print("share of attention lyric/timbre/caption per layer", [(l,round(float(w.float()[:,:,:L].sum(-1).mean()),2),round(float(w.float()[:,:,L:L+1].sum(-1).mean()),2),round(float(w.float()[:,:,L+1:].sum(-1).mean()),2)) for l,w in enumerate(X)])
