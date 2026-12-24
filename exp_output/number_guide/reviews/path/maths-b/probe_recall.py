"""Which recall is the 0.955? Exact-word count without order (textnorm.recall) or in-order with partial credit (completeness.wlcs)?"""
import json,sys,random
sys.path.insert(0,".")
from scripts.music_eval import textnorm as X, completeness as Q
h=json.load(open("exp_output/number_guide/rounding/jazz/results/harness/base_s6.json")); d=h["dims"]
print({k:str(v)[:200] for k,v in d["intelligibility"].items()}); 
a=d["intelligibility"]["asr"]["gigaam"]; hyp=a["hyp"].split(); ref=[w for r in d["completeness"]["by_asr"]["gigaam"]["lines"] for w in r["text"].split()]
s=hyp[:]; random.Random(0).shuffle(s)
print(len(ref),len(hyp),"harness",a["word_recall"],"| exact words, order ignored",round(X.recall(ref,hyp),3),"| in order, partial credit",round(Q.wlcs(ref,hyp)[0]/len(ref),3)); print("same heard words SHUFFLED: exact, order ignored",round(X.recall(ref,s),3),"| in order, partial",round(Q.wlcs(ref,s)[0]/len(ref),3))
print("misses",[(x) for x in ref if x not in hyp])
