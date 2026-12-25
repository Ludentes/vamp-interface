# Recompute the exported numbers from their sources.
import json, statistics, hashlib
from pathlib import Path
import torch
from playground.pipeline import export_hood as h
G=h.GUIDE
saved=h.read(G/"chiA_s6/heads.json"); tr=torch.load(G/"chiA_s6/trace.pt",weights_only=False)
data=h.read(h.OUT/"words.data.json")
print("frame windows differ (script a*12.5 vs export a/0.08):",[(i,w['text']) for i,w in enumerate(saved['words']) if range(int(w['start']*12.5),max(int(w['start']*12.5)+1,int(w['end']*12.5)))!=h.moments(w)])
print("fresh export == committed:", h.numbers()=={"words":data,"start":h.read(h.OUT/"start.data.json")})
names=tr["str_lyrics"]+["<voice>"]+tr["str_qwen3_06b"]
print("header",names[:10]); print("around voice",names[265:273]); print("word 3 tokens",[names[i] for i in saved['words'][3]['tokens']], "nwords",len(saved['words']))
print("multi-word owners",sorted({t['word'] for t in data['heads']['tokens'].values() if 'word' in t}))
for lay,hd in data['heads']['off']['B']:
    l=data['heads']['looks'][lay*16+hd]; s=[x for x in saved['heads'] if x['layer']==lay and x['head']==hd][0]
    print((lay,hd),"now",l['now'],"other",l['other'],"map",data['heads']['share'][lay][hd],"saved off",s['off'])
for arm in ["base","read7","strong7"]:
    d=h.read(G/f"heads_off/results/harness/{arm}_s6.json")["dims"]
    print(arm,"s6 recall",d["intelligibility"]["word_recall"],"clicks",d["artifacts"]["clicks"],{k:(v if not isinstance(v,(list,dict)) else str(v)[:200]) for k,v in d["intelligibility"].items()})
