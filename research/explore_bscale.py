import numpy as np, collections, itertools
from hz_common import windows, pxw
from rules import X, gaps_for
from pairs_common import identified_pairs_px
L=[]
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close","high","low")}; sc=300/(w["patternsMaxRange"]-w["patternsMinRange"])
    v=np.abs(np.diff(P["close"])).mean(); rng=np.mean(P["low"]-P["high"])
    for d in identified_pairs_px(w):
        p=d["p"]; top=d["top"]; sg=1 if top else -1; i,j=d["i"],d["j"]; b=d["body"]
        ly=np.floor(b[i])+(np.floor(b[j])-np.floor(b[i]))/(np.floor(X[j])-np.floor(X[i]))*(np.floor(X)-np.floor(X[i]))
        g=sg*(np.floor(b)-ly)
        price=w["close"][-1]; pct=price*sc/100   # px per 1% of last price
        lp=(w["patternsMaxRange"]-ly/sc); pctline=lp*sc/100   # px per 1% of the line price per bar
        L.append((p["bounces"],i,g,v,rng,pct,pctline))
print("lines",len(L))
def cnt(g,i,tolv,M,skip):
    hit=[k for k in range(i,200-skip) if abs(g[k])<=(tolv[k] if hasattr(tolv,'__len__') else tolv)]
    n=0; last=-999
    for k in hit:
        if k-last>M: n+=1
        last=k
    return n
res={}
for M in (5,8):
    for nm,idx,grid in (("v",3,(1,1.5,2,2.5,3,4)),("range",4,(0.5,0.75,1,1.25,1.5)),("pct",5,(0.25,0.5,0.75,1,1.5,2)),("pctline",6,(0.25,0.5,0.75,1,1.5))):
        for a in grid:
            for cap in (None,):
                res[(nm,a,M)]=np.mean([cnt(x[2],x[1],a*x[idx],M,3)==x[0] for x in L])
    for T in (6,7,8): res[("px",T,M)]=np.mean([cnt(x[2],x[1],T,M,3)==x[0] for x in L])
for k,v in sorted(res.items(),key=lambda kv:-kv[1])[:14]: print(k,"%.3f"%v)
