"""Are unanchored lines parallel copies of another line in the same window? Compare slope difference to the nearest-slope other line,
vs a control that pairs each line with the lines of a different (random) window."""
import sys, glob, json, os, collections, numpy as np
X = np.arange(200)*600/199
rng=np.random.default_rng(0)
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
W=[w for d in sys.argv[1:] for w in load(d)]
def pxw(v,w): return (w["patternsMaxRange"]-np.asarray(v,float))*300/(w["patternsMaxRange"]-w["patternsMinRange"])
def sl(p): return (p["y2"]-p["y1"])/(p["x2"]-p["x1"])
def tol(p,q): return 1/(p["x2"]-p["x1"])+1/(q["x2"]-q["x1"])   # slope uncertainty from integer endpoints
R=collections.Counter(); n=collections.Counter()
for wi,w in enumerate(W):
    o,c=pxw(w["open"],w),pxw(w["close"],w)
    L=[p for p in w["patterns"] if p["kind"] in (2,3)]
    other=W[(wi+1+rng.integers(len(W)-1))%len(W)]; Lo=[p for p in other["patterns"] if p["kind"] in (2,3)]
    for p in L:
        if p["y1"]==p["y2"]: continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); anch=np.floor(o[i])==p["y1"] or np.floor(c[i])==p["y1"]
        g="unanchored" if not anch else "anchored"; n[g]+=1
        for label,pool in (("same window",[q for q in L if q is not p]),("other window",Lo)):
            for kindsel in ("opposite kind","same kind"):
                cand=[q for q in pool if (q["kind"]!=p["kind"])==(kindsel=="opposite kind") and q["y1"]!=q["y2"]]
                R[(g,label,kindsel)]+=any(abs(sl(p)-sl(q))<=tol(p,q) for q in cand)
for g in ("unanchored","anchored"):
    print(f"== {g}: {n[g]}")
    for kindsel in ("opposite kind","same kind"):
        print(f"  parallel (within rounding) to a {kindsel} line: same window {R[(g,'same window',kindsel)]/n[g]:.3f}   other window (chance) {R[(g,'other window',kindsel)]/n[g]:.3f}")
