import numpy as np, itertools
exec(open("explore_bpiv3.py").read().split("def count")[0])
def count2(g,i,Ta,Tb,K,M,Ta2,K2):
    cand=[]
    for k in range(i,200):
        if -Tb<=g[k]<=max(Ta,Ta2):
            l,r=order(g,k,False); l = 999 if k==i else l
            m=min(l,r)
            if (g[k]<=Ta and m>=K) or (g[k]<=Ta2 and m>=K2): cand.append(k)
    n=0; last=-999
    for k in cand:
        if k-last>M: n+=1
        last=k
    return n
res={}
for Ta,Ta2,K2 in itertools.product((6,7),(8,9,10,11,12,14),(8,10,15,20,30)):
    res[(Ta,Ta2,K2)]=np.mean([count2(g,i,Ta,10,3,10,Ta2,K2)==bt for bt,i,g in L])
for k,v in sorted(res.items(),key=lambda kv:-kv[1])[:10]: print(k,"%.3f"%v)
