import numpy as np, itertools
exec(open("explore_bpiv7.py").read().split("res={}")[0])
def count3(g,i,j,M,E,mode,Ta=7,Tb=10,K=3,Ta2=9,K2=20):
    cand=[]
    for k in range(i,200):
        if -Tb<=g[k]<=max(Ta,Ta2):
            l,r=order(g,k); l=999 if k==i else l
            if k==j: r=999
            m=min(l,r)
            if (g[k]<=Ta and m>=K) or (g[k]<=Ta2 and m>=K2): cand.append(k)
    n=0; last=None
    for k in cand:
        if last is None: n+=1; last=k; continue
        far=g[last:k+1].max()>=E; gap=k-last>M
        new = (far and gap) if mode=="and" else (far or gap) if mode=="or" else far
        if new: n+=1
        last=k
    return n
res={}
for M,E,mode in itertools.product((5,8,10,12,15,20),(5,8,10,12,15,20,25),("and","or","far")):
    if mode=="far" and M!=10: continue
    res[(M,E,mode)]=np.mean([count3(g,i,j,M,E,mode)==bt for bt,i,j,g in L])
for k,v in sorted(res.items(),key=lambda kv:-kv[1])[:10]: print(k,"%.3f"%v)
