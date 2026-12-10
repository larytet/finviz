import numpy as np, collections
from load import load_windows
from feats import px, X
W = [w for w in load_windows() if w["patterns"]]
C=collections.defaultdict(lambda:[0,0])
for w in W:
    o,c=px(w["open"],w),px(w["close"],w)
    for p in w["patterns"]:
        if p["kind"] in (2,3) and p["y1"]!=p["y2"]:
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); ok=np.floor(o[i])==p["y1"] or np.floor(c[i])==p["y1"]
            for key in (("bounces",p["bounces"]),("kind",p["kind"]),("status",p["status"]),("x1<100",p["x1"]<100),("strength>1000",p["strength"]>1000)):
                C[key][0]+=ok; C[key][1]+=1
for k,v in sorted(C.items(),key=str): print(k, f"{v[0]}/{v[1]} = {v[0]/v[1]:.2f}")
