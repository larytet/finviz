import numpy as np, collections
from hz_common import windows
from rules import order, pxw
from pairs_common import identified_pairs_px
C=collections.Counter(); NC=collections.Counter(); nw=0
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close","high","low")}
    ids=identified_pairs_px(w)
    if not ids: continue
    for top in (True,False):
        D=[d for d in ids if d["top"]==top]
        if not D: continue
        S={"body":np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"]),
           "close":P["close"],"wick":P["high"] if top else P["low"],"mid":(P["open"]+P["close"])/2}
        S["floorbody"]=np.floor(S["body"])
        for nm,s in S.items():
            o=[order(s,k,top) for k in range(200)]
            for K in (5,10,15):
                A=[k for k in range(200) if min(o[k])>=K]; NC[(nm,K)]+=len(A)
                for d in D: C[(nm,K)]+=d["i"] in A
        nw+=1
n=sum(1 for _ in [0])
tot=sum(1 for w in windows() for d in identified_pairs_px(w))
for k in sorted(C): print(k,"anchor recall %.3f"%(C[k]/tot),"candidates/side %.1f"%(NC[k]/nw))
