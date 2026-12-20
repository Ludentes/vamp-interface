import sys,re
t=open(sys.argv[1],errors='ignore').read()
i=t.find('From Wikipedia, the free encyclopedia')
if i>0: t=t[i:]
for end in ['\n See also [ edit','\n References [ edit','\n Notes [ edit']:
    j=t.find(end)
    if j>0: t=t[:j]; break
lines=[l for l in t.split('\n') if l.strip() and '\\\\' not in l and 'score' not in l[:20]]
print('\n'.join(l[:1500] for l in lines))
