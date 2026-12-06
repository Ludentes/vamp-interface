import json,sys,re
d=json.load(open(sys.argv[1]))
print(f"# {d.get('title')} | #{d.get('num')} | {d.get('createdAt','')[:10]} | status={d.get('status')}")
for e in d.get('events',[]):
    if e.get('type')!='comment': continue
    a=(e.get('author') or {}).get('name'); t=e['data'].get('latest',{}).get('raw','')
    r=sum(x.get('count',0) for x in e['data'].get('reactions',[]))
    print(f"\n--- {a} {e.get('createdAt','')[:10]} r={r}\n{t}")
