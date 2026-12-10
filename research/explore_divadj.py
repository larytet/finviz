"""Hypothesis: lines were built on prices with a different dividend/split adjustment than the returned bars.
1) Do anchor misses concentrate on start bars before an ex-dividend date inside the window?
2) Does applying or removing the dividend adjustment to bars before each ex-date fix the misses?
Usage: python explore_divadj.py DIR [DIR ...]"""
import sys, glob, json, os, collections, numpy as np
X = np.arange(200)*600/199
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
def factors(w, mode):
    c=np.array(w["close"],float); d=np.array(w["date"]); f=np.ones(200)
    for e in w.get("chartEvents") or []:
        if "divid" in e["eventType"] and mode!="none":
            k=int(np.searchsorted(d, e["dateTimestamp"]))
            if 0<k<200:
                r=1-((e.get("ordinary") or 0)+(e.get("special") or 0))/c[k-1]
                f[:k]*= r if mode=="adjust" else 1/r
    return f
def pxw(v,w): return (w["patternsMaxRange"]-v)*300/(w["patternsMaxRange"]-w["patternsMinRange"])
res=collections.Counter(); pairs=collections.Counter()
for d in sys.argv[1:]:
    for w in load(d):
        dts=np.array(w["date"])
        exk=[int(np.searchsorted(dts,e["dateTimestamp"])) for e in (w.get("chartEvents") or []) if "divid" in e["eventType"]]
        exk=[k for k in exk if 0<k<200]
        split=any("split" in e["eventType"] and 0<int(np.searchsorted(dts,e["dateTimestamp"]))<200 for e in (w.get("chartEvents") or []))
        base={}
        for mode in ("none","adjust","unadjust"):
            f=factors(w,mode); po=pxw(np.array(w["open"])*f,w); pc=pxw(np.array(w["close"])*f,w)
            for n,p in enumerate(w["patterns"]):
                if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
                i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
                ok=bool(np.floor(po[i])==p["y1"] or np.floor(pc[i])==p["y1"])
                grp="no dividend in window" if not exk else ("start before an ex-date" if any(i<k for k in exk) else "start after all ex-dates")
                res[(mode,grp,ok)]+=1; res[(mode,"split in window" if split else "no split",ok)]+=1
                if mode=="none": base[n]=ok
                else: pairs[(mode, base[n], ok)]+=1
for mode in ("none","adjust","unadjust"):
    for grp in ("no dividend in window","start before an ex-date","start after all ex-dates","split in window","no split"):
        a,b=res[(mode,grp,True)],res[(mode,grp,False)]
        if a+b: print(f"{mode:8s} {grp:24s} anchored {a:3d}/{a+b:<3d} = {a/(a+b):.3f}")
print("transitions (mode, ok before, ok after):", sorted(pairs.items()))
