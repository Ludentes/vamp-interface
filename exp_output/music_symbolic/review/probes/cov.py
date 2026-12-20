import json,sys
sys.path.insert(0,'/home/newub/w/vamp-interface')
from scripts.music_symbolic.qc import onset_phoneme
for d in sys.argv[1:]:
    ph=json.load(open(f'{d}/openutau/vocal.phonemes.json'))
    q=json.load(open(f'{d}/qc.json'))
    starts=sorted(p["PositionMs"]/1000 for n in ph["notes"] for p in n["phonemes"] if onset_phoneme(p["Phoneme"]))
    allph=[p for n in ph["notes"] for p in n["phonemes"]]
    first=min(p["PositionMs"] for p in allph)/1000; last=max(p["PositionMs"]+p["DurationMs"] for p in allph)/1000
    iv=[(s-0.03,s+0.15) for s in starts]
    tot=0;cur=None
    for a,b in iv:
        if cur and a<=cur[1]: cur=(cur[0],max(cur[1],b))
        else:
            if cur: tot+=cur[1]-cur[0]
            cur=(a,b)
    if cur: tot+=cur[1]-cur[0]
    from collections import Counter
    c=Counter(p["Phoneme"] for p in allph if onset_phoneme(p["Phoneme"]))
    ap=c.get('AP',0)
    print(d, 'onsets',len(starts),'AP',ap,'singing span %.1fs'%(last-first),'excused %.1fs = %.0f%%'%(tot,100*tot/(last-first)))
    print('   master click times',[round(t,2) for t in q['clicks']['master']['times']])
    for t in q['clicks']['master']['times']:
        near=[(p['Phoneme'],round(p['PositionMs']/1000-t,3)) for p in allph if -0.2<=p['PositionMs']/1000-t<=0.05]
        print('     ',round(t,2),near)
