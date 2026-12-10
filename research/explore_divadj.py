"""Hypothesis: lines were built on prices with a different dividend adjustment than the returned bars.
1) Do anchor misses concentrate on bars before an ex-dividend date inside the window?
2) Does (un)applying the dividend adjustment to bars before each ex-date fix the misses?
Also: anchors near the first visible bar (pivot could extend before the window)."""
import numpy as np, collections
from load import load_windows
from feats import X
W = [w for w in load_windows() if w["patterns"]]
def adjusted(w, mode):
    o,c=np.array(w["open"],float),np.array(w["close"],float); d=np.array(w["date"])
    f=np.ones(200)
    if mode!="none":
        for e in w.get("chartEvents") or []:
            if "divid" in e["eventType"]:
                k=int(np.searchsorted(d, e["dateTimestamp"]))   # first bar on/after ex-date
                if 0<k<200:
                    amt=(e.get("ordinary") or 0)+(e.get("special") or 0); r=1-amt/c[k-1]
                    f[:k]*= r if mode=="adjust" else 1/r
    return o*f, c*f, d
def pxw(v,w): return (w["patternsMaxRange"]-v)*300/(w["patternsMaxRange"]-w["patternsMinRange"])
res=collections.Counter(); C=collections.Counter()
for w in W:
    divs=[e for e in (w.get("chartEvents") or []) if "divid" in e["eventType"]]
    d=np.array(w["date"]); exk=[int(np.searchsorted(d,e["dateTimestamp"])) for e in divs]; exk=[k for k in exk if 0<k<200]
    for mode in ("none","adjust","unadjust"):
        o,c,_=adjusted(w,mode); po,pc=pxw(o,w),pxw(c,w)
        for p in w["patterns"]:
            if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
            ok=np.floor(po[i])==p["y1"] or np.floor(pc[i])==p["y1"]
            before = any(i<k for k in exk)
            grp = "no div in window" if not exk else ("anchor before an ex-date" if before else "anchor after all ex-dates")
            res[(mode,grp,ok)]+=1
            if mode=="none": C[("x1 bar<10", i<10, ok)]+=1
for mode in ("none","adjust","unadjust"):
    for grp in ("no div in window","anchor before an ex-date","anchor after all ex-dates"):
        a,b=res[(mode,grp,True)],res[(mode,grp,False)]
        if a+b: print(f"{mode:8s} {grp:26s} anchored {a}/{a+b} = {a/(a+b):.2f}")
print(sorted(C.items()))
