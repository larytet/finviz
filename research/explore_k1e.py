import numpy as np, collections
from load import load_windows
from feats import px
from explore_zig import order
W = [w for w in load_windows() if w["patterns"]]
C=collections.Counter(); best_rank=[]
for w in W:
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    y=k1[0]["y1"]; o,c,h,l=(px(w[k],w) for k in ("open","close","high","low"))
    m5 = y%5==0
    found=None
    for top in (True,False):
        for sn,s in (("body",np.minimum(o,c) if top else np.maximum(o,c)),("ext",h if top else l)):
            for j in range(200):
                if abs(s[j]-y)<=1.0:
                    od=min(order(s,j,top))
                    if found is None or od>found[0]: found=(od,sn,top,j)
    C[(m5, None if found is None else (found[0]>=10))]+=1
print("(level mult of 5, has major pivot (order>=10) within 1px):", sorted(C.items(), key=str))
