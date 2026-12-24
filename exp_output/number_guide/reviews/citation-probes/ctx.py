"""ctx.py file regex [n] [before] [after]: print matches in a flattened text file."""
import re,sys
t=re.sub(r'\s+',' ',open(sys.argv[1]).read()); n=int((sys.argv+['']*9)[3] or 8); b=int((sys.argv+['']*9)[4] or 200); a=int((sys.argv+['']*9)[5] or 350)
print('#####',sys.argv[1]); last=-1; k=0
for m in re.finditer(sys.argv[2],t,re.I):
    if m.start()<last: continue
    print(f'[{100*m.start()//len(t)}%]',t[max(0,m.start()-b):m.end()+a],'\n'); last=m.end()+a; k+=1
    if k>=n: break
