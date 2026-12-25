# binomial thresholds used in the review's section on tests
from math import comb
def tail(n,k,p): return sum(comb(n,i)*p**i*(1-p)**(n-i) for i in range(k,n+1))
print("chance >=3 of 4:", tail(4,3,.5), " if true rate .8:", tail(4,3,.8), ".7:", tail(4,3,.7))
for n in (12,16,20,24):
    k=min(k for k in range(n+1) if tail(n,k,tail(4,3,.5))<=.05/3)
    print(n,"listeners need",k,"p",round(tail(n,k,tail(4,3,.5)),4),"power at .8:",round(tail(n,k,tail(4,3,.8)),2),"at .7:",round(tail(n,k,tail(4,3,.7)),2))
print("13/16 seeds one-sided", tail(16,13,.5), " 7/8", tail(8,7,.5))
print("one of six words passes by luck:", 1-.95**6)
