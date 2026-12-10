"""Basic facts about kind 1/2/3 records: coordinate granularity, anchors, kind-1 levels."""
import numpy as np, collections
from load import load_windows
W = [w for w in load_windows() if w["patterns"]]
def px(v, w): return (w["patternsMaxRange"] - np.asarray(v, float)) * 300.0 / (w["patternsMaxRange"] - w["patternsMinRange"])
print("x1 mod 3:", collections.Counter(p["x1"] % 3 for w in W for p in w["patterns"] if p["kind"] in (2,3)))
print("x2 values:", collections.Counter(p["x2"] for w in W for p in w["patterns"] if p["kind"] in (1,2,3)).most_common(5))
print("y types:", collections.Counter(type(p["y1"]).__name__ for w in W for p in w["patterns"]))
print("kind1 x1,x2,y1==y2:", collections.Counter((p["x1"], p["x2"], p["y1"]==p["y2"]) for w in W for p in w["patterns"] if p["kind"]==1).most_common(5))
print("kind1 bounces:", collections.Counter(p["bounces"] for w in W for p in w["patterns"] if p["kind"]==1))
print("kind1 status:", collections.Counter(p["status"] for w in W for p in w["patterns"] if p["kind"]==1))
print("kind2/3 bounces:", sorted(collections.Counter(p["bounces"] for w in W for p in w["patterns"] if p["kind"] in (2,3)).items()))
# where do anchors sit: for x1/3 bar, compare y1 with close/high/low px at that bar
for name in ("close","high","low","open"):
    d = []
    for w in W:
        s = px(w[name], w)
        for p in w["patterns"]:
            if p["kind"] in (2,3):
                b = p["x1"]//3
                d.append(p["y1"] - s[min(b,199)])
    d = np.array(d); print(f"y1 - {name}_px at bar x1//3: |d|<=1: {(np.abs(d)<=1).mean():.2f}  median {np.median(d):.2f}")
# rounding: y1 = round(close_px)?
d = []
for w in W:
    s = px(w["close"], w)
    for p in w["patterns"]:
        if p["kind"] in (2,3):
            b = p["x1"]//3
            d.append((p["y1"], s[b], p["x1"] % 3))
d = np.array(d)
for f,n in ((np.round,"round"),(np.floor,"floor"),(np.ceil,"ceil"),(lambda v: np.trunc(v),"trunc")):
    print(n, (f(d[:,1]) == d[:,0]).mean().round(3))
# kind 1 levels vs close
d1 = []
for w in W:
    s = px(w["close"], w)
    for p in w["patterns"]:
        if p["kind"]==1:
            d1.append(np.min(np.abs(s - p["y1"])))
print("kind1: min |close_px - level| quantiles", np.percentile(d1,[25,50,75,90]).round(2))
