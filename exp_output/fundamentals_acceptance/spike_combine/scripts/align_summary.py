"""Summarise results/align.json (python3, repo root or anywhere)."""
import json, statistics as st
d=json.load(open("exp_output/fundamentals_acceptance/spike_combine/results/align.json")); print(d["n_phrases"],"phrases")
for key in ("vocal_v1_vs_inst_d2_ms","vocal_v1_vs_vocal_d2_ms","mix_v1_vs_mix_d2_ms"):
    allv=[];mx=[]
    for s,v in d["seeds"].items():
        l=[p[key][0] for p in v["phrases"] if p[key]]; c=[p[key][1] for p in v["phrases"] if p[key]]
        allv+=l; mx.append((s,round(st.median(l),1),max(abs(x) for x in l),round(st.median(c),2), sum(abs(x)>40 for x in l)))
    print(key,"median lag",st.median(allv),"median|lag|",st.median([abs(x) for x in allv]),"max|lag|",max(abs(x) for x in allv),"n>40ms",sum(abs(x)>40 for x in allv),"of",len(allv))
    for m in mx: print("  ",m)
