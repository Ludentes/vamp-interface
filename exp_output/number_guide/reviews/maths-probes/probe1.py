"""CPU probe: noise mix, norms/parking, head shares, gradient structure. Reads the saved trace only."""
import torch, json, math
from safetensors import safe_open
D='exp_output/number_guide/chiA_s6/'
T=torch.load(D+'trace.pt',weights_only=False); H=json.load(open(D+'heads.json')); B=torch.load(D+'backward.pt',weights_only=False)
s=T['str_lyrics']; L=len(s); names=s+['<timbre>']+T['str_qwen3_06b']; print('lyric',L,'caption',len(T['str_qwen3_06b']),'mem',T['memory'].shape)
S=T['steps'][0]; z=T['guide_latent'][0].T; e=(S['x'][0]-S['t']*0-(1-S['t'])*z)/S['t']; print('implied eps mean/std',e.mean().item(),e.std().item(),'corr eps,guide',torch.corrcoef(torch.stack([e.flatten(),z.flatten()]))[0,1].item(),'guide std',z.std().item(),'rms',z.pow(2).mean().sqrt().item())
print('mask ones',T['context'][0,:,64:].unique()); print('context vs hints',(T['context'][0,:,:64]-T['hints'][0]).abs().max().item())
print('cos(start state, final)',torch.cosine_similarity(S['x'].flatten(),T['final_latent'][0].T.flatten(),0).item(),'cos(guide,final)',torch.cosine_similarity(z.flatten(),T['final_latent'][0].T.flatten(),0).item())
# guess steps
for St in T['steps']:
  g=St['x'][0]-St['t']*St['v'][0]; print(round(St['t'],3),'guess std',round(g.std().item(),3),'v rms',round(St['v'].pow(2).mean().sqrt().item(),3))
# heads
R=H['heads']; seven={(2,6),(3,10),(3,11),(4,3),(5,8),(5,9),(6,8)}
R.sort(key=lambda r:-r['follow']); print('TOP FOLLOW');[print(r['layer'],r['head'],r['on'],r['off'],r['follow'],r['right_word'],r['lift'],r['stare'],(r['layer'],r['head']) in seven) for r in R[:22]]
pos=sum(max(r['follow'],0) for r in R); print('share of summed positive follow by seven',sum(r['follow'] for r in R if (r['layer'],r['head']) in seven)/pos)
print('right>=.5',[(r['layer'],r['head'],r['right_word']) for r in R if r['right_word']>=.5])
st=torch.tensor([r['stare'] for r in R]); print('stare quantiles',st.quantile(torch.tensor([.1,.25,.5,.75,.9])),'n>.1',(st>.1).sum(),'n>.3',(st>.3).sum())
from collections import Counter; print(Counter((r['stare_token'],r['stare_text']) for r in R).most_common(8)); print('seven stare',[(r['layer'],r['head'],r['stare'],r['stare_token'],r['stare_text']) for r in R if (r['layer'],r['head']) in seven]); print([r for r in R if (r['layer'],r['head'])==(2,4)])
# value norms
sink=Counter(r['stare_token'] for r in R).most_common(1)[0][0]; print('sink tok',sink,repr(names[sink]))
mn=T['memory_raw'][0].norm(dim=-1); me=T['memory'][0].norm(dim=-1)
print('mem_raw norm sink',mn[sink].item(),'median',mn.median().item(),'rank',(mn<mn[sink]).sum().item(),'shortest',[(int(i),repr(names[i]),round(mn[i].item(),2)) for i in mn.argsort()[:14]])
print('mem embed norm sink',me[sink].item(),'median',me.median().item(),'rank',(me<me[sink]).sum().item())
vn=torch.stack([T['val_norm'][l].float() for l in range(24)]) # [24,16,L]
print('val shape',vn.shape,'L2H4 sink',vn[2,4,sink].item(),'median',vn[2,4].median().item()); rat=vn[...,sink]/vn.median(-1).values; print('ratio sink/median q',rat.flatten().quantile(torch.tensor([0,.1,.5,.9,1.])))
marks=[i for i,x in enumerate(s) if x=='\u0301']; print('marks norms',[(i,round(mn[i].item(),2),round(vn[2,4,i].item(),2),round(T['xattn_full'][2][4].float().mean(0)[i].item(),3)) for i in marks])
# does short predict attention?
A=torch.stack([T['xattn_full'][l].float().mean(1) for l in range(24)]); a=A.mean((0,1)); rk=lambda x:x.argsort().argsort().float()
print('spearman mean attention vs mem_raw norm',torch.corrcoef(torch.stack([rk(a),rk(mn)]))[0,1].item()); print('top attended',[(int(i),repr(names[i]),round(a[i].item(),3),round(mn[i].item(),2)) for i in a.argsort(descending=True)[:12]])
hon=T.get('head_out_norm'); print('head_out L2H4',hon[2][4].item(),'layer2',hon[2].tolist())
