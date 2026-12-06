import json,sys,html,re
def walk(n,d=0):
    t=n.get('text') or ''
    t=re.sub(r'<[^>]+>',' ',html.unescape(t)).strip()
    if d==0: print(f"# {n.get('title')} pts={n.get('points')} {n.get('created_at')} url={n.get('url')}")
    elif t: print(f"{'  '*(d-1)}- [{n.get('author')} {n.get('created_at','')[:10]} id={n['id']}] {t}")
    for c in n.get('children',[]): walk(c,d+1)
walk(json.load(open(sys.argv[1])))
