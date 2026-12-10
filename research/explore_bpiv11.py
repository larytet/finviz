import numpy as np, itertools
exec(open("explore_bpiv10.py").read().split("C=[(")[0])
def merge2(g,c,M,E,ref):
    bars=[]
    for k in c:
        if not bars: bars.append(k); continue
        last=bars[-1]; seg=g[last:k+1]
        base={"maxe":max(g[last],g[k]),"mine":min(g[last],g[k]),"last":g[last],"cur":g[k],"zero":0}[ref]
        if k-last>M and seg.max()-base>=E: bars.append(k)
    return bars
for Ta,Tb,K in ((7,10,3),):
    C=[(bt,g,cands(g,i,j,Ta=Ta,Tb=Tb,K=K)) for bt,i,j,g in L]
    for ref in ("maxe","mine","last","cur"):
        r=sorted(((np.mean([max(2,len(merge2(g,c,M,E,ref)))==bt for bt,g,c in C]),M,E) for M in (0,3,5,8,10,12) for E in (12,15,18,20,22,25,30)),reverse=True)[:3]
        print(ref,[("%.4f"%a,M,E) for a,M,E in r],flush=True)
