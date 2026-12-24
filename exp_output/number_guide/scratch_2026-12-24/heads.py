import torch, json
T=torch.load("exp_output/number_guide/chiA_s6/trace.pt",weights_only=False); s=T["str_lyrics"]; F=T["xattn_full"]
S=json.load(open("exp_output/pipeline_runs/2026-12-23-jazz/builds/jazz_ru_v6_chiA/logs/score.json")); bpm=S["bpm"]; V=S["vocal"]
# map every sung word to its lyric tokens: same order of words in both
import re
words=[]; cur=[]
for i in range(11,267):
    x=s[i]
    if (x.startswith(" ") or "\n" in s[i-1]) and cur: words.append(cur); cur=[]
    if re.search(r"[а-яёА-ЯЁ\u0301]",x): cur.append(i)
if cur: words.append(cur)
txt=["".join(s[i] for i in w).strip() for w in words]; keep=[(w,t) for w,t in zip(words,txt) if re.search("[а-яё]",t.lower())]
sw=[w for w in S["words"]]; print(len(keep),len(sw)); n=0
for (w,t),q in zip(keep,sw):
    if t.replace("\u0301","").replace("э","е").lower().strip()!=q["text"].replace("э","е").lower().strip(): n+=1; print("mismatch",t,q["text"]) if n<6 else None
tt=[(V[q["notes"][0]]["onset_q"]*60/bpm, (V[q["notes"][-1]]["onset_q"]+V[q["notes"][-1]]["dur_q"])*60/bpm) for q in sw]
if len(keep)==len(sw):
    rows=[]
    for l in range(24):
        w=F[l].float(); C=[]
        inn=torch.zeros(16); hit=torch.zeros(16)
        for (ix,_),(a,b) in zip(keep,tt):
            fr=slice(int(a*12.5),max(int(a*12.5)+1,int(b*12.5))); m=w[:,:,ix].sum(-1); inside=m[:,fr].mean(1); out=m.mean(1); inn+=inside; hit+=inside/(out+1e-6)
        for h in range(16): rows.append((round(float(inn[h]/len(keep)),3),round(float(hit[h]/len(keep)),1),l,h))
    print("mass on the sung word | times its average elsewhere | layer | head"); [print(r) for r in sorted(rows,reverse=True)[:12]]
    _,_,l,h=max(r for r in rows if r[1]>5); w=F[l][h].float(); print("best",l,h)
    for j in range(70,92): i=w[j].topk(3); print(j,round(j*.08,2),[(repr((s+['<t>']+T['str_qwen3_06b'])[k]),k,round(float(p),2)) for p,k in zip(i.values,i.indices.tolist())])
