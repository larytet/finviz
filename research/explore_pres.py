import os, sys, glob, json, re, math, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
B=os.path.expanduser("~/fvr/finviz_samples")
C=collections.Counter(); S_extra=[]; info=[]
orig=fp._line_strength; LAST={}
def wrap(gap,line,anchor,tm):
    s=orig(gap,line,anchor,tm); LAST[line.kind]=(s,len(fp._bounce_bars(gap,anchor,line.second)),anchor,line.second); return s
fp._line_strength=wrap
for d in ["","new_2026-12-10","new_2026-12-10b","new_2026-12-10c"]:
    for p in sorted(glob.glob(os.path.join(B,d,"*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$",p): continue
        w=json.load(open(p))
        if "_error" in w or len(w.get("close",[]))!=200 or not w.get("patterns"): continue
        LAST.clear(); mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
        for kind in (2,3):
            f=[q for q in w["patterns"] if q["kind"]==kind]; m=[q for q in mine if q["kind"]==kind]
            key=("finviz" if f else "-", "mine" if m else "-"); C[key]+=1
            if f and not m: info.append(("missing",LAST.get(kind)))
            if m and not f: info.append(("extra",LAST.get(kind)))
print(C)
for t in ("missing","extra"):
    v=[x[1] for x in info if x[0]==t]
    print(t,len(v),"no line selected",sum(x is None for x in v),"strength None",sum(x is not None and x[0] is None for x in v),
          "strength<100",sum(x is not None and x[0] is not None and x[0]<100 for x in v))
    st=[x[0] for x in v if x is not None and x[0] is not None]
    if st: print("   strengths quantiles",np.round(np.quantile(st,[0.1,0.25,0.5,0.75,0.9]),1), "pivots",collections.Counter(x[1] for x in v if x is not None))
F=collections.Counter(); E=collections.Counter(); M=collections.Counter()
for d in ["","new_2026-12-10","new_2026-12-10b","new_2026-12-10c"]:
    for p in sorted(glob.glob(os.path.join(B,d,"*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$",p): continue
        w=json.load(open(p))
        if "_error" in w or len(w.get("close",[]))!=200 or not w.get("patterns"): continue
        mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
        for kind in (2,3):
            f=[q for q in w["patterns"] if q["kind"]==kind]; m=[q for q in mine if q["kind"]==kind]
            for q in f: F[q["status"]]+=1
            if m and not f: E[m[0]["status"]]+=1
            if m and f: M[m[0]["status"]]+=1
print("Finviz kind 2/3 status",sorted(F.items())); print("our extra lines status",sorted(E.items())); print("our lines when Finviz has one",sorted(M.items()))
