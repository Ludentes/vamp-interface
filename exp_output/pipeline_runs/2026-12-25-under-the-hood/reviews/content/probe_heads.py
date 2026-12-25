"""Three questions for the page texts (CPU, reads only): is the stress mark the favourite 'whatever is sung'? who are the 289? how big is every one of the 384 heads?
Usage: python probe_heads.py MODEL.safetensors"""
import sys, json, torch, statistics as st
from safetensors import safe_open
R='/home/newub/w/vamp-interface/exp_output/number_guide/'
T=torch.load(R+'chiA_s6/trace.pt',weights_only=False,map_location='cpu'); S=json.load(open(R+'chiA_s6/heads.json'))
READ=[(2,6),(3,10),(3,11),(4,3),(5,8),(5,9),(6,8)]; BIG=[(3,13),(5,1),(5,4),(5,5),(6,0),(6,1),(6,12)]
H={(h['layer'],h['head']):h for h in S['heads']}
print('trace full_step', T.get('full_step'), 'steps', len(T['steps']))
fav=[k for k,h in H.items() if h['stare_token']==28]; print('favourite on average:',len(fav),'| reading heads among them:',[k for k in READ if k in fav],'| C heads among them:',[k for k in BIG if k in fav])
print('median share on it among those', st.median(H[k]['stare'] for k in fav),'max',max(H[k]['stare'] for k in fav))
fr=[]
for k in fav: fr.append((T['xattn_full'][k[0]][k[1]].float().argmax(-1)==28).float().mean().item())
print('share of moments where it is the top token: median %.2f; heads >=90%%: %d; >=50%%: %d; <10%%: %d'%(st.median(fr),sum(x>=.9 for x in fr),sum(x>=.5 for x in fr),sum(x<.1 for x in fr)))
n=0
for k in fav:
    w=T['xattn_full'][k[0]][k[1]].float(); n+=all(w[int(x['start']*12.5):max(int(x['start']*12.5)+1,int(x['end']*12.5))].mean(0).argmax().item()==28 for x in S['words'])
print('heads whose favourite it is during every one of the 64 words:',n)
for k in READ: print(k,'off-word share on a word %.4f'%H[k]['off'],'right word',H[k]['right_word'],'on',H[k]['on'])
if len(sys.argv)>1:
    f=safe_open(sys.argv[1],'pt'); K=list(f.keys()); pre=[k for k in K if k.endswith('decoder.layers.2.cross_attn.o_proj.weight')][0].split('layers.2.')[0]; mem=T['memory'][0].float(); C={}
    for l in range(24):
        V=f.get_tensor(f'{pre}layers.{l}.cross_attn.v_proj.weight').float(); O=f.get_tensor(f'{pre}layers.{l}.cross_attn.o_proj.weight').float()
        val=(mem@V.T).view(-1,8,128).transpose(0,1).repeat_interleave(2,0); w=T['xattn_full'][l].float()
        for h in range(16):
            c=(w[h]@val[h])@O[:,h*128:(h+1)*128].T; C[l,h]=(c.norm(dim=-1).mean().item(),(c-c.mean(0)).norm(dim=-1).mean().item())
    s=sorted(C,key=lambda k:-C[k][0]); print('top 25 of all 384 by size:',[(k,round(C[k][0],1),'R' if k in READ else 'C' if k in BIG else '') for k in s[:25]])
    print('rank of C heads:',[(k,s.index(k)+1) for k in BIG]); print('rank of reading:',[(k,s.index(k)+1) for k in READ])
    for l in range(24): print(l,'median size %.1f varying %.1f'%(st.median(C[l,h][0] for h in range(16)),st.median(C[l,h][1] for h in range(16))),end='; ')
    print('\nmedian all',st.median(v[0] for v in C.values()),'median of reading',st.median(C[k][0] for k in READ))
