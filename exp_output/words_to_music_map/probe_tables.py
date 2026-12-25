# dump tables of PMC7396614 as plain rows. run: python3 -I probe_tables.py <xml>
import sys,re
s=open(sys.argv[1],encoding='utf8',errors='replace').read()
print(len(s), s.rstrip()[-40:])
for m in re.finditer(r'<table-wrap .*?</table-wrap>',s,re.S):
    t=m.group(0); print('=====')
    print(re.sub(r'<[^>]+>',' ',t.split('<table')[1] if 0 else re.search(r'<label>.*?(?=<table)',t,re.S).group(0))[:900])
    for r in re.findall(r'<tr.*?</tr>',t,re.S):
        print(' | '.join(re.sub(r'\s+',' ',re.sub(r'<[^>]+>','',c)).strip() for c in re.findall(r'<t[dh].*?</t[dh]>',r,re.S)))
