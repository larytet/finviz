import numpy as np, collections
from load import load_windows
W = [w for w in load_windows() if w["patterns"]]
def px(v, w): return (w["patternsMaxRange"] - np.asarray(v, float)) * 300.0 / (w["patternsMaxRange"] - w["patternsMinRange"])
X = np.arange(200)*600/199
C = collections.Counter(); ex=[]
for w in W:
    P = {k: px(w[k], w) for k in ("open","close","high","low")}
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        i = int(np.flatnonzero(np.floor(X)==p["x1"])[0])
        hits = tuple(k for k in ("open","close","high","low") if np.floor(P[k][i])==p["y1"])
        hr = tuple(k for k in ("open","close","high","low") if np.round(P[k][i])==p["y1"])
        C[(p["kind"], hits)] += 1
        if not hits: ex.append((w["ticker"], p["kind"], i, p["y1"], {k: round(float(P[k][i]),2) for k in P}, p["y2"]))
for k,v in sorted(C.items(), key=lambda t:-t[1]): print(k, v)
for e in ex[:15]: print(e)
