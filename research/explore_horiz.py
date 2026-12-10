import numpy as np, collections
from load import load_windows
W = [w for w in load_windows() if w["patterns"]]
def px(v, w): return (w["patternsMaxRange"] - np.asarray(v, float)) * 300.0 / (w["patternsMaxRange"] - w["patternsMinRange"])
X = np.arange(200)*600/199
C=collections.Counter(); anch=collections.Counter()
for w in W:
    P = {k: px(w[k], w) for k in ("open","close","high","low")}
    lv = [p["y1"] for p in w["patterns"] if p["kind"]==1]
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        h = p["y1"]==p["y2"]
        i = int(np.flatnonzero(np.floor(X)==p["x1"])[0])
        on = any(np.floor(P[k][i])==p["y1"] for k in ("open","close"))
        C[(p["kind"], "horiz" if h else "sloped", "eq kind1" if p["y1"] in lv else "")] += 1
        anch[("horiz" if h else "sloped", on)] += 1
print(C); print(anch)
print("kind1 per window:", collections.Counter(sum(p["kind"]==1 for p in w["patterns"]) for w in W))
