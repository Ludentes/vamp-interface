"""Mechanical checks: count changed notes per lesson pair, Cyrillic lookalike letters, bare 'в A/B/C', breakable '26-й', straight quotes."""
import json,re,glob
P='/home/newub/w/vamp-interface/playground/public/'
def walk(o,p=''):
    if isinstance(o,dict):
        if 'en' in o and 'ru' in o and isinstance(o['en'],str): yield p,o
        for k,v in o.items():
            if k!='claims': yield from walk(v,p+'.'+k)
    elif isinstance(o,list):
        for i,v in enumerate(o): yield from walk(v,f'{p}[{i}]')
for id in json.load(open(P+'lessons/index.json')):
    l=json.load(open(P+f'lessons/{id}.json'))
    for p,t in walk(l):
        if re.search(r'(?<![а-яёА-ЯЁ])[АВС](?![а-яёА-ЯЁ])',t['ru']):
            for m in re.finditer(r'(?<![а-яёА-ЯЁ])[АС](?![а-яёА-ЯЁ])',t['ru']): print('cyr?',id,p,t['ru'][max(0,m.start()-8):m.end()+12])
        for m in re.finditer(r'\bв [ABC]\b',t['ru']): print('bare',id,p,t['ru'][max(0,m.start()-15):m.end()+15])
        for m in re.finditer(r'\d-\w+',t['ru']): print('hyph',id,p,m.group())
        if '"' in t['ru']+t['en']: print('quote',id,p)
        if id not in('home','dominant','syncopation') and '\'' in t['en']: print('apos',id,p)
    for lang in('en','ru'):
        s=json.load(open(P+f"songs/{l['song'][lang]}/song.json")); v={x['id']:x for x in s['variants']}
        a=v[l['variants'][0]]['melody']
        for o in l['variants'][1:]:
            b=v[o]['melody']; print(id,lang,o,len(a),'pitch diff',sum(x['pitch']!=y['pitch'] for x,y in zip(a,b)),'onset diff',sum(abs(x['onset_q']-y['onset_q'])>.01 for x,y in zip(a,b)))
