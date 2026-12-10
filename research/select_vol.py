"""Selection (exp. 44) with volume in the anchor choice: tie-break by anchor relative volume, or require / weight volume."""
import sys, collections, glob, json, os, re, numpy as np
from rules import X, pxw, order, gaps_for, same
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$", os.path.basename(p)): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
RULES={"baseline (touches, length)":lambda c:(c[0],c[1]),"touches, then anchor volume":lambda c:(c[0],c[4]),"touches + log anchor volume":lambda c:c[0]+np.log(c[4]),
       "touches, then 2nd-point volume":lambda c:(c[0],c[5])}
for d in sys.argv[1:]:
    R=collections.Counter(); n=0
    for w in load(d):
        v=np.array(w["volume"],float); rv=v/np.median(v); o,c=pxw(w["open"],w),pxw(w["close"],w)
        for kind in (2,3):
            L=[p for p in w["patterns"] if p["kind"]==kind]
            if not L: continue
            n+=1; best=max(L,key=lambda p:p["strength"]); top=kind==2; s=np.minimum(o,c) if top else np.maximum(o,c); sg=1 if top else -1
            ords=[order(s,j,top) for j in range(200)]; js=sorted(range(140,200),key=lambda j:-ords[j][0])
            for jsel,label in ((js[0],"j = most significant recent pivot"),):
                C=[]
                for i in range(0,jsel-2):
                    if min(ords[i])<10: continue
                    a=(s[jsel]-s[i])/(X[jsel]-X[i]); ly=s[i]+a*(X-X[i]); g=sg*(s-ly)
                    if (g[i:]<-3).sum()>6: continue
                    C.append((len(gaps_for(g,i)),600-X[i],int(np.floor(X[i])),ly[-1],rv[i],rv[jsel]))
                for nm,f in RULES.items():
                    if C: k=max(C,key=f); R[nm]+=same(k[2],k[3],best)
            # alternative recent-pivot choice: highest volume among the top-3 most significant recent pivots
    print(f"== {os.path.basename(d.rstrip('/'))}: {n}")
    for k,v in R.items(): print(f"   {k:34s} {v/n:.3f}")
