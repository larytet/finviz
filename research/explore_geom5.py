import numpy as np, collections
from load import load_windows
from feats import px, X
W = [w for w in load_windows() if w["patterns"]]
C=collections.Counter(); D=[]
for w in W:
    P={k:px(w[k],w) for k in ("open","close","high","low")}
    for p in w["patterns"]:
        if p["kind"] in (2,3) and p["y1"]!=p["y2"]:
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
            if np.floor(P["open"][i])==p["y1"] or np.floor(P["close"][i])==p["y1"]: continue
            hit=[(k,d) for d in (-2,-1,1,2) for k in P if 0<=i+d<200 and np.floor(P[k][i+d])==p["y1"]]
            hit+= [(k,0) for k in ("high","low") if np.floor(P[k][i])==p["y1"]]
            C[hit[0] if hit else None]+=1
            res=p["kind"]==2; body=min(P["open"][i],P["close"][i]) if res else max(P["open"][i],P["close"][i])
            D.append((body-p["y1"])*(1 if res else -1))   # >0: line is beyond body (above for res)
print(C.most_common(12))
D=np.array(D); print("failing anchors: body - y1 (intact-side positive) quantiles", np.percentile(D,[5,25,50,75,95]).round(1))
