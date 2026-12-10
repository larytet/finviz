import os, sys, glob, json, re, math, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
B=os.path.expanduser("~/fvr/finviz_samples")
orig=fp._line_strength; LAST={}
def wrap(gap,line,anchor,tm):
    s=orig(gap,line,anchor,tm)
    LAST[line.kind]=dict(S=s,npv=len(fp._bounce_bars(gap,anchor,line.second)),i=anchor,j=line.second,cb=int((gap[anchor+1:line.second]<-3).sum()),ca=int((gap[line.second+1:]<-3).sum()),flat=line.flat,minbeyond=float(gap[anchor:].min()))
    return s
fp._line_strength=wrap
R={"extra":[],"normal":[]}
for d in ["","new_2026-12-10","new_2026-12-10b","new_2026-12-10c"]:
    for p in sorted(glob.glob(os.path.join(B,d,"*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$",p): continue
        w=json.load(open(p))
        if "_error" in w or len(w.get("close",[]))!=200 or not w.get("patterns"): continue
        LAST.clear(); mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
        for kind in (2,3):
            f=[q for q in w["patterns"] if q["kind"]==kind]; m=[q for q in mine if q["kind"]==kind]
            if m and kind in LAST: R["extra" if not f else "normal"].append(LAST[kind])
for key in ("S","npv","i","j","cb","ca","flat","minbeyond"):
    a=np.array([r[key] for r in R["extra"]],float); b=np.array([r[key] for r in R["normal"]],float)
    print(f"{key:10s} extra median {np.median(a):8.2f} mean {a.mean():8.2f} | normal median {np.median(b):8.2f} mean {b.mean():8.2f}")
