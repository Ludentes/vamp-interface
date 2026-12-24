"""How big is what each arm removes? First step of chiA_s6, contribution of each head AFTER the output matrix, all 820 tokens. CPU."""
import torch, random, json, statistics as st, sys
from safetensors import safe_open
R='/home/newub/w/vamp-interface/exp_output/number_guide/'
T=torch.load(R+'chiA_s6/trace.pt',weights_only=False,map_location='cpu')
f=safe_open(sys.argv[1],'pt'); K=list(f.keys())
pre=[k for k in K if k.endswith('decoder.layers.2.cross_attn.o_proj.weight')][0].split('layers.2.')[0]
mem=T['memory'][0].float(); C={}
for l in range(24):
    V=f.get_tensor(f'{pre}layers.{l}.cross_attn.v_proj.weight').float(); O=f.get_tensor(f'{pre}layers.{l}.cross_attn.o_proj.weight').float()
    val=(mem@V.T).view(-1,8,128).transpose(0,1).repeat_interleave(2,0); w=T['xattn_full'][l].float()
    for h in range(16): C[l,h]=(w[h]@val[h])@O[:,h*128:(h+1)*128].T
READ=[(2,6),(3,10),(3,11),(4,3),(5,8),(5,9),(6,8)]
A=[tuple(x) for x in json.load(open(R+'heads_off/results/arms.json'))['randA']['heads']];B=[tuple(x) for x in json.load(open(R+'heads_off/results/arms.json'))['randB']['heads']]
full={l:sum(C[l,h] for h in range(16)) for l in range(24)}
n=lambda x:x.norm(dim=-1).mean().item()
def size(S):
    ls=sorted({l for l,_ in S}); d={l:sum(C[a,h] for a,h in S if a==l) for l in ls}
    raw=sum(n(d[l])**2 for l in ls)**.5
    var=sum(n(d[l]-d[l].mean(0))**2 for l in ls)**.5       # the part that changes over the song
    return raw,var,{l:round(n(d[l])/n(full[l]),2) for l in ls}
for nme,S in (('read7',READ),('randA',A),('randB',B)): print(nme,size(S))
pool=[(l,h) for l in range(2,7) for h in range(16) if (l,h) not in READ]
rs=[size(random.Random(i).sample(pool,7)) for i in range(300)]
print('300 random sets: raw median %.2f max %.2f; varying median %.2f max %.2f'%(st.median(r[0] for r in rs),max(r[0] for r in rs),st.median(r[1] for r in rs),max(r[1] for r in rs)))
P=sorted(((n(C[k]),n(C[k]-C[k].mean(0)),k) for k in C if 2<=k[0]<=6),key=lambda x:-x[1])
print('largest varying single heads in layers 2-6');[print(' %s size %.2f varying %.2f %s'%(k,a,b,'READ' if k in READ else '')) for a,b,k in P[:20]]
big=[k for a,b,k in P if k not in READ][:7]; print('seven largest non-reading',big,size(big)); 
big=[k for a,b,k in sorted(P,reverse=True) if k not in READ][:7]; print('seven largest by size',big,size(big))
print('percentile of randA, randB among 300 random draws (varying part):',[round(sum(r[1]<size(S)[1] for r in rs)/300,2) for S in (A,B)])
import json as _j; WD=_j.load(open(R+'chiA_s6/heads.json'))['words']; on=torch.zeros(820,dtype=bool)
for w_ in WD: on[int(w_['start']*12.5):int(w_['end']*12.5)]=True
for nme,S in (('read7',READ),('big7',big)):
    ls=sorted({l for l,_ in S}); d={l:sum(C[a,h] for a,h in S if a==l) for l in ls}; print(nme,'while singing',round(sum(n(d[l][on])**2 for l in ls)**.5,1),'elsewhere',round(sum(n(d[l][~on])**2 for l in ls)**.5,1))
