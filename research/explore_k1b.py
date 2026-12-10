import numpy as np, collections
from load import load_windows
from feats import px
W = [w for w in load_windows() if w["patterns"]]
C=collections.Counter(); ex=[]
for w in W:
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    p=k1[0]; o,c,h,l=(px(w[k],w) for k in ("open","close","high","low"))
    y=p["y1"]
    src=[(k,i) for k,v in (("close",c),("open",o),("high",h),("low",l)) for i in np.flatnonzero(np.floor(v)==y)]
    above = c[-1] > y  # pixel: price below level
    side = "level above price(resist)" if c[-1]>y else "level below price(support)"
    cmax, cmin = c.min(), c.max()   # pixel min = highest close
    C[side]+=1
    is_ext = any((k=="close" and (c[i]==cmax or c[i]==cmin)) for k,i in src)
    C[("is global close extreme", is_ext)]+=1
    bars=sorted(set(i for k,i in src))
    near=np.flatnonzero(np.abs(c-y)<=3)
    C[("n closes within 3px", min(len(near),6))]+=1
    ex.append((w["ticker"], y, p["status"], round(p["strength"]), bars[:5], [k for k,i in src][:5], len(near), round(float(c[-1]),1)))
for k,v in sorted(C.items(), key=str): print(k,v)
for e in ex[:20]: print(e)
