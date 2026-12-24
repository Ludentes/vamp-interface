import json
for s in ("umka-jazz","umka-jazz-en"):
    d=json.load(open(f"public/songs/{s}/song.json"))
    print("=====",s,[k for k in d],[v['id'] for v in d['variants']], [k for k in d['variants'][0]])
    for k in d:
        if k not in('variants',): print(k, str(d[k])[:500])
    A,B=d['variants'][0],d['variants'][4]
    print("diffs",[(i,x['bar'] if 'bar' in x else x['onset_q']//4+1,x['syllable'] if 'syllable' in x else x,x['pitch'],y['pitch']) for i,(x,y) in enumerate(zip(A['melody'],B['melody'])) if x!=y])
    print(A['melody'][0]); print(A['chords'][0])
    print("chords",[(i,int(c['onset_q']//4)+1,c['onset_q'],c['symbol'],c.get('function'),c['plain']['en'],c.get('arrival')) for i,c in enumerate(A['chords'])])
    from collections import Counter
    print(len(A['melody']),Counter(m['pitch'] for m in A['melody']))
    print([(i,round(m['onset_q'],2),int(m['onset_q']//4)+1,m['dur_q'],m['pitch'],m.get('syllable') or m.get('text')) for i,m in enumerate(A['melody'])])
