"""Authors' real library against ComfyUI's class: guide and silence codes, how far digits move, one-digit pushes over many codes, gradient at code 21 redone (autograd through the real library + finite differences)."""
from common import *
torch.set_num_threads(16)
tk,de=tok(),detok(); qa,qc=authors(tk),tk.quantizer
print("library bound_hard_clamp",qa.layers[0].bound_hard_clamp,"preserve_symmetry",qa.layers[0].preserve_symmetry,"soft clamp",qa.soft_clamp_input_value)
dg=lambda i:(i.flatten()[:,None].long()//BASE)%torch.tensor(LV)
pool=lambda lat: tk.attention_pooler(tk.audio_acoustic_proj(lat.view(1,-1,5,64)))
with torch.no_grad():
    lat=T["guide_latent"].float().movedim(-1,-2); p=pool(lat); oa,ia=qa(p); oc,ic=qc(p); a,c=dg(ia),dg(ic); print("code21",a[21].tolist(),int(ia[0,21]),c[21].tolist(),int(ic[0,21]))
    m=(a-c).abs(); print("same code",(m.sum(1)==0).float().mean().item(),"digits equal",(m==0).float().mean().item(),"off by 1",(m==1).float().mean().item(),"off by 2+",(m>1).float().mean().item(),"per slot equal",(m==0).float().mean(0).tolist())
    sil=A.get_silence_latent(750,"cpu").float().movedim(-1,-2); ps=pool(sil); sa,sc=qa(ps)[1].flatten(),qc(ps)[1].flatten(); print("silence authors",(sa==35847).float().mean().item(),"comfy",(sc==35847).float().mean().item(),torch.mode(sc).values.item())
    ha,hc=de(oa)[0],de(oc)[0]; print("hint cos",torch.cosine_similarity(ha,hc,-1).median().item(),"min over frames",torch.cosine_similarity(ha,hc,-1).min().item(),"p10",torch.cosine_similarity(ha,hc,-1).quantile(.1).item())
    # range of comfy's class over huge inputs
    big=torch.linspace(-50,50,2001)[:,None].repeat(1,6); s=qc.soft_clamp_input_value; x=(big/s).tanh()*s; print("comfy reachable digits",[sorted(set(((qc.layers[0].bound(x)[:,k]+1)*(l-1)/2).round().int().tolist())) for k,l in enumerate(LV)])
    xa=(big/s).tanh()*s; print("authors reachable digits",[sorted(set(((qa.layers[0].quantize(xa)[:,k]+1)*(l-1)/2).round().int().tolist())) for k,l in enumerate(LV)])
    # one digit by one, over ALL codes: median cosine of the 5 hint frames; also per unit of value (step 2/7 for 8 levels, 1/2 for 5 levels)
    n=torch.tensor(LV)-1.
    for k in range(6):
        d=a.clone(); d[:,k]+=torch.where(d[:,k]<LV[k]-1,1,-1); h=de(qa.project_out(2*d/n-1)[None])[0]; co=torch.cosine_similarity(h.view(-1,320),ha.view(-1,320),-1); print("slot",k,"step in value %.3f"%(2/(LV[k]-1)),"code21 cos %.3f"%co[21],"median all codes %.3f"%co.median(), "p10 %.3f p90 %.3f"%(co.quantile(.1),co.quantile(.9)))
        d2=2*a/n-1; d2=d2.clone(); d2[:,k]+=torch.where(d2[:,k]<.5,.5,-.5); h=de(qa.project_out(d2)[None])[0]; co=torch.cosine_similarity(h.view(-1,320),ha.view(-1,320),-1); print("     same value step .5: code21 %.3f median %.3f"%(co[21],co.median()))
    # locality both ways
    d=a.clone(); d[21,0]-=1; h=de(qa.project_out(2*d/n-1)[None])[0]; df=(h-ha).abs().amax(1); print("frames changed",torch.where(df>0)[0].tolist())
# gradient at code 21
for q in de.parameters(): q.requires_grad_(False)
z=qa.project_in(p)[0,21].detach(); tgt=lat[0,105:110]
def f(z,ste=True):
    x=(z/s).tanh()*s; v=qa.layers[0].quantize(x) if ste else x.clamp(-1,1); return ((de(qa.project_out(v)[None,None])[0]-tgt)**2).mean(),v
zz=z.clone().requires_grad_(True); L,v=f(zz); v.retain_grad(); L.backward(); print("raw",z.tolist(),"loss",L.item()); print("push on value",v.grad.tolist()); print("push on raw",zz.grad.tolist())
v0=v.detach()
with torch.no_grad():
    fd=[]
    for k in range(6):
        e=torch.zeros(6); e[k]=1e-2; g=lambda u:((de(qa.project_out(u)[None,None])[0]-tgt)**2).mean().item(); fd.append((g(v0+e)-g(v0-e))/2e-2)
    print("finite difference on value",fd)
raw=qa.project_in(p)[0].detach(); past=(((raw/s).tanh()*s).abs()>=1); print("share past limit",past.float().mean().item(),past.float().mean(0).tolist()); print("row 0 of project_in still gets a push from",int((~past[:,0]).sum()),"of 328 codes")
