"""CPU probe: constancy of L2H4, blues/English twins, spread of the other heads, jitter runs."""
import torch,json,sys
from collections import Counter
D='exp_output/number_guide/chiA_s6/';S='/tmp/claude-1000/s/252943243175/scratchpad/'
T=torch.load(D+'trace.pt',weights_only=False);w=T['xattn_full'][2][4].float()[:,28];print('L2H4 on tok28 over time: mean',w.mean().item(),'std',w.std().item(),'quantiles',w.quantile(torch.tensor([0,.05,.5,.95,1.])).tolist())
hh=T['steps'][0]['hand'][(2,4)]['w'][:,28];print('first step, in word',hh.mean().item())
X=torch.stack([T['xattn_full'][l].float() for l in range(24)]);n=T['memory_raw'][0].norm(dim=-1);seven={(2,6),(3,10),(3,11),(4,3),(5,8),(5,9),(6,8)};mk=torch.ones(24,16,dtype=bool);[mk.__setitem__(k,False) for k in seven]
m=X.mean(2);sh=n<2;print('tokens with length<2:',int(sh.sum()),'mass on them, other heads: quantiles',m[...,sh].sum(-1)[mk].quantile(torch.tensor([.1,.5,.9])).tolist());ent=torch.exp(-(X.clamp_min(1e-9)*X.clamp_min(1e-9).log()).sum(-1)).mean(2);print('effective tokens per frame: others',ent[mk].quantile(torch.tensor([.1,.5,.9])).tolist(),'seven',ent[~mk].tolist());tv=(X-X.mean(2,keepdim=True)).abs().sum(-1).mean(2)/2;print('share of attention that moves with time: others',tv[mk].quantile(torch.tensor([.1,.5,.9])).tolist(),'seven',tv[~mk].tolist(),'L2H4',tv[2,4].item())
del X
for d in ('tr_blues','tr_en'):
  H=json.load(open(S+d+'/heads.json'))['heads'];c=json.load(open(S+d+'/check.json'));U=torch.load(S+d+'/trace.pt',weights_only=False);nn=U['memory_raw'][0].norm(dim=-1);print(d,c['take'],c['corr'],Counter((r['stare_token'],r['stare_text']) for r in H).most_common(3));k=Counter(r['stare_token'] for r in H).most_common(1)[0][0];print(' sink length',nn[k].item(),'median',nn.median().item(),'rank',(nn<nn[k]).sum().item());print(' seven',[(r['layer'],r['head'],r['on'],r['right_word']) for r in H if (r['layer'],r['head']) in seven],'others>.5',[(r['layer'],r['head'],r['right_word']) for r in H if r['right_word']>=.5 and (r['layer'],r['head']) not in seven])
import numpy as np
R={'main':T}
for d in ('tr_b','tr_c'):R[d]=torch.load(S+d+'/trace.pt',weights_only=False);print(d,json.load(open(S+d+'/check.json')))
a=T
for d in ('tr_b','tr_c'):
  b=R[d];nm=min(a['audio'].shape[1],b['audio'].shape[1]);print(d,'latent rms diff',(a['guide_latent']-b['guide_latent']).pow(2).mean().sqrt().item(),'digits differ',int((a['fsq_digits']!=b['fsq_digits']).sum()),'/',a['fsq_digits'].numel(),'dv',[round((x['v']-y['v']).pow(2).mean().sqrt().item(),3) for x,y in zip(a['steps'],b['steps'])],'corr',np.corrcoef(a['audio'][:,:nm].flatten(),b['audio'][:,:nm].flatten())[0,1])
G=torch.load(D+'backward.pt',weights_only=False);g=G['grad_W'];mx=G['x_in_word'].mean(0);mx/=mx.norm();print('gradient energy along the mean token direction',((g@mx)**2).sum().item()/(g**2).sum().item())
