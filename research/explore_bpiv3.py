import numpy as np, itertools, collections
exec(open("explore_bpiv.py").read().split("res={}")[0])
def order(g,k,strict):
    n=len(g); l=0
    cmp=(lambda a,b:a>b) if strict else (lambda a,b:a>=b)
    while k-l-1>=0 and cmp(g[k-l-1],g[k]): l+=1
    r=0
    while k+r+1<n and cmp(g[k+r+1],g[k]): r+=1
    return l,r
def count(g,i,Ta=7,Tb=10,K=3,M=10,strict=False,mergemode="last",first_free=True):
    cand=[]
    for k in range(i,200):
        if -Tb<=g[k]<=Ta:
            l,r=order(g,k,strict)
            if (l>=K or (first_free and k==i)) and r>=K: cand.append(k)
    n=0; last=-999; first=-999
    for k in cand:
        ref=last if mergemode=="last" else first
        if k-ref>M: n+=1; first=k
        last=k
    return n
for kw in ({},{"strict":True},{"mergemode":"first"},{"first_free":False},{"K":3,"M":9},{"K":3,"M":11}):
    print(kw,"%.3f"%np.mean([count(g,i,**kw)==bt for bt,i,g in L]))
E=collections.Counter((bt,count(g,i)-bt) for bt,i,g in L)
for k in sorted(E): print(k,E[k])
