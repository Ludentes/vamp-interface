"""Is cosine 0.935 at step 1 inflated by the constant part of each channel? Raw, channel-centred and per-channel numbers; share of variance still open. CPU."""
import torch
d=torch.load("exp_output/number_guide/chiA_s6/trace.pt",map_location="cpu",weights_only=False)
S=d["steps"]; g=d["guide_latent"][0].T.float()
fin=(S[-1]["x"]-S[-1]["t"]*S[-1]["v"])[0].float()
c=lambda a,b:float((a*b).sum()/(a.norm()*b.norm())); z=lambda a:a-a.mean(0)
print("shape",fin.shape,"share of energy in channel means",float((fin.mean(0)**2).sum()*len(fin)/(fin**2).sum()))
for i,s in enumerate(S):
    q=(s["x"]-s["t"]*s["v"])[0].float(); r=(z(q)-z(fin)); ch=[c(z(q)[:,k],z(fin)[:,k]) for k in range(64)]
    print(f"step {i+1} raw {c(q,fin):.3f} centred {c(z(q),z(fin)):.3f} energy left {float((q-fin).pow(2).sum()/fin.pow(2).sum()):.3f} per-channel min/med {min(ch):.2f}/{sorted(ch)[32]:.2f} | vs guide raw {c(q,g):.3f} centred {c(z(q),z(g)):.3f}")
for sh in (25,125,500): print("final vs itself shifted",sh,"frames raw",round(c(fin,fin.roll(sh,0)),3),"centred",round(c(z(fin),z(fin.roll(sh,0))),3))
f=lambda a:a[1:]-a[:-1]
q=(S[0]["x"]-S[0]["t"]*S[0]["v"])[0].float(); print("frame-to-frame changes, step1 vs final",round(c(f(q),f(fin)),3))
