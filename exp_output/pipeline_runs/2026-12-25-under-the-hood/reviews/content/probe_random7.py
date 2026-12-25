"""If seven heads are drawn from ALL 384 (as the page's check question says), how big are they against the reading seven? Same size as p1_removed_size.py. Also chance hits in English B."""
import sys, json, torch, random, statistics as st, re
from safetensors import safe_open
R='/home/newub/w/vamp-interface/exp_output/number_guide/'
T=torch.load(R+'chiA_s6/trace.pt',weights_only=False,map_location='cpu'); f=safe_open(sys.argv[1],'pt'); K=list(f.keys()); pre=[k for k in K if k.endswith('decoder.layers.2.cross_attn.o_proj.weight')][0].split('layers.2.')[0]; mem=T['memory'][0].float(); C={}
READ=[(2,6),(3,10),(3,11),(4,3),(5,8),(5,9),(6,8)]
for l in range(24):
    V=f.get_tensor(f'{pre}layers.{l}.cross_attn.v_proj.weight').float(); O=f.get_tensor(f'{pre}layers.{l}.cross_attn.o_proj.weight').float()
    val=(mem@V.T).view(-1,8,128).transpose(0,1).repeat_interleave(2,0); w=T['xattn_full'][l].float()
    for h in range(16): C[l,h]=(w[h]@val[h])@O[:,h*128:(h+1)*128].T
n=lambda x:x.norm(dim=-1).mean().item()
def size(S,v=False):
    d=[sum(C[k] for k in S if k[0]==l) for l in {l for l,_ in S}]
    return sum(n(x-x.mean(0) if v else x)**2 for x in d)**.5
print('read7',size(READ),size(READ,True))
for name,ls in (('all 24 layers',range(24)),('layers 2-6',range(2,7))):
    pool=[(l,h) for l in ls for h in range(16) if (l,h) not in READ]; a=[random.Random(i).sample(pool,7) for i in range(200)]
    for v in (False,True):
        x=[size(s,v) for s in a]; print(name,'varying' if v else 'raw','median %.1f'%st.median(x),'share at least as big as the reading seven %.2f'%(sum(y>=size(READ,v) for y in x)/len(x)))
top=sorted((k for k in C if k not in READ),key=lambda k:-n(C[k]))[:7]; print('true strongest seven others',top,size(top),size(top,True))
import difflib
txt=re.sub(r'[+\-\[\]]','',"\n".join(l for l in open('/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz-en/lyrics/umka_jazz_en_v2.en.txt').read().splitlines() if l and l[0] not in '#[l' or l.startswith('l+'))).lower(); ref=re.findall(r"[a-z]+",txt.replace("'",""))
for s in range(1,9):
    h=json.load(open(R+f'heads_off_en/results/harness/read7_s{s}.json'))['dims']['intelligibility']['asr']['whisper']['hyp'].split()
    m=[ref[b.a+i] for b in difflib.SequenceMatcher(None,ref,h,autojunk=False).get_matching_blocks() for i in range(b.size)]; print(s,len(ref),m)
    
