"""(a) percentile of the two random sets; (b) first-step cosine with the shared part removed, and by word; (c) reading-head attention word by word, for Umka; CPU."""
import torch,json,sys,random
R='exp_output/number_guide/'; T=torch.load(R+'chiA_s6/trace.pt',weights_only=False,map_location='cpu'); H=json.load(open(R+'chiA_s6/heads.json'))
fin=T['final_latent'][0].T; s=T['steps']; g1=(s[0]['x']-s[0]['t']*s[0]['v'])[0]; gd=T['guide_latent'][0].T
F=torch.load(R+'other/seeds/finals_5_7_8.pt',weights_only=False,map_location='cpu'); print(type(F),{k:getattr(v,'shape',type(v)) for k,v in F.items()} if isinstance(F,dict) else [getattr(x,'shape',0) for x in F])
O=[]
for v in (F.values() if isinstance(F,dict) else F):
    v=v['samples'] if isinstance(v,dict) else v; v=v.float().squeeze(); O.append(v.T if v.shape[0]==64 else v)
cos=lambda a,b:torch.cosine_similarity(a.flatten(),b.flatten(),0).item()
print('guess1~final',cos(g1,fin),'guess1~others',[round(cos(g1,o),3) for o in O],'final~others',[round(cos(fin,o),3) for o in O])
m=torch.stack(O).mean(0); print('minus mean of the 3 other seeds: guess1~final',cos(g1-m,fin-m))
c=fin.mean(0); print('minus channel means: guess1~final',cos(g1-c,fin-c),'others',[round(cos(g1-c,o-c),3) for o in O])
pf=torch.cosine_similarity(g1,fin,1); print('per-frame cos quantiles',[round(pf.quantile(q).item(),3) for q in (.01,.05,.1,.25,.5)])
print('unexplained energy',((g1-fin)**2).sum().item()/(fin**2).sum().item())
wc=[(round(cos(g1[int(w['start']*25):int(w['end']*25)],fin[int(w['start']*25):int(w['end']*25)]),3),w['text']) for w in H['words']]; print('lowest words',sorted(wc)[:10],'n',len(wc))
READ=[(2,6),(3,10),(3,11),(4,3),(5,8),(5,9),(6,8)]; r=[]
for i,w in enumerate(H['words']):
    f=slice(int(w['start']*12.5),max(int(w['start']*12.5)+1,int(w['end']*12.5))); a=[T['xattn_full'][l][h].float()[f][:,w['tokens']].sum(-1).mean().item() for l,h in READ]; r.append((round(sum(a)/7,3),w['text'],[round(x,2) for x in a]))
print('mean seven-head attention, lowest first'); [print(' ',x) for x in sorted(r)[:12]]; [print('UMKA',x,'rank',sorted(r).index(x)+1,'of',len(r)) for x in r if 'умк' in x[1]]
