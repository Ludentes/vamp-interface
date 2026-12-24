"""Are lost words the same in every take? If so, more seeds cannot save them, and best-of-8 gains little. Base takes, main recogniser. CPU."""
import json,collections,re,statistics as st
W=lambda s:re.findall(r"[a-zа-я']+",s.lower().replace("ё","е").replace("\u0301",""))
for lab in ("heads_off","heads_off_blues","heads_off_en"):
    C=collections.Counter(); per=[]; k=[]; bz=[]
    for s in range(1,9):
        d=json.load(open(f"exp_output/number_guide/{lab}/results/harness/base_s{s}.json"))["dims"]; q=d["intelligibility"]; c=d["completeness"]
        ref=[w for l in c["by_asr"][c["primary"]]["lines"] for w in W(l["text"])]; m=collections.Counter(ref)-collections.Counter(W(q["asr"][q["primary"]]["hyp"]))
        C.update(set(m)); per.append((q["word_recall"],sum(m.values()))); k.append(d["melody"]["dtw_kappa"]); bz.append(d["timbre"]["hf_hnr_db"])
    n=sum(x for _,x in per); r=[a for a,_ in per]
    print(lab,"recall",r,"median",st.median(r),"max",max(r),"| lost words by number of takes:",C.most_common(12),"| words lost in >=6 of 8:",sum(v>=6 for v in C.values()),"share of all losses from words lost in >=4 takes:",round(sum(v for v in C.values() if v>=4)/sum(C.values()),2),"| kappa",k,"| buzz",bz)
