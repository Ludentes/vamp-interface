import sys,re
t=open(sys.argv[1],errors='ignore').read()
i=t.rfind('definecolor{fillinmathshade}')
if i>0: t=t[i+60:]
j=t.find('This page titled')
if j>0: t=t[:j]
t=re.sub(r'A link to an interactive elements can be found at the bottom of this page\.\s*','',t)
t=re.sub(r'\n\s*\n+','\n',t)
print(t)
