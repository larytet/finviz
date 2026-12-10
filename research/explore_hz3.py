"""Largest nice step d (1,2,2.5,5 x 10^n) whose multiple lies in the level's price interval; distribution of d/price and d/u (u = range/10)."""
import collections, numpy as np, math
from hz_common import windows
rng=np.random.default_rng(0)
NICE=sorted({m*10.0**e for e in range(-3,4) for m in (1,2,2.5,5)},reverse=True)
def has_mult(lo,hi,d): return math.floor(hi/d+1e-9)*d >= lo-1e-9
def largest(lo,hi):
    for d in NICE:
        if d<=hi and has_mult(lo,hi,d): return d
    return NICE[-1]
rows=[]
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; u=(M-m)/10; pp=(M-m)/300; c=w["close"][-1]
    for p in w["patterns"]:
        if not (p["kind"]==1 or (p["kind"] in (2,3) and p["y1"]==p["y2"])): continue
        hi=M-p["y1"]*pp; lo=M-(p["y1"]+1)*pp; sh=rng.uniform(0,299); clo,chi=M-(sh+1)*pp, M-sh*pp
        rows.append((largest(lo,hi)/c, largest(lo,hi)/u, largest(clo,chi)/c, largest(clo,chi)/u, pp/c))
a=np.array(rows)
for name,k,kc in (("d / last price",0,2),("d / grid unit",1,3)):
    print(f"{name}: real quantiles 10/25/50/75/90 {np.percentile(a[:,k],[10,25,50,75,90]).round(4)}   control {np.percentile(a[:,kc],[10,25,50,75,90]).round(4)}")
print("pixel size / price quantiles", np.percentile(a[:,4],[10,50,90]).round(5))
print("d/u counts real:", sorted(collections.Counter(np.round(a[:,1],3)).most_common(10)))
