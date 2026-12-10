import numpy as np, collections
from hz_common import windows, X
from rules import order
from pairs_common import identified_pairs
R=collections.Counter(); n=0; RK=collections.Counter()
for w in windows():
    P=identified_pairs(w)
    for top in (True,False):
        D=[d for d in P if d["top"]==top]
        if not D: continue
        s=D[0]["body"]; o=[order(s,k,top) for k in range(200)]; n+=1
        Js={d["j"] for d in D}
        for L in (1,3,5,10,15,20):
            for K in (1,2,3,4,5,6,8,10):
                c=[k for k in range(199,-1,-1) if o[k][0]>=L and o[k][1]>=K]
                R[(L,K)]+= bool(c) and c[0] in Js
                # rank of true j among candidates ordered by recency
        # what rank (by recency) among swings L>=5,K>=3 is the true j?
        c=[k for k in range(199,-1,-1) if o[k][0]>=5 and o[k][1]>=3]
        for j in Js: RK[c.index(j) if j in c else -1]+=1
print("window-sides",n)
for k,v in sorted(R.items(),key=lambda t:-t[1])[:12]: print(f"  latest j with left>={k[0]:2d} right>={k[1]:2d}: {v/n:.3f}")
print("recency rank of true j among swings (L>=5,K>=3):", sorted(RK.items()))
