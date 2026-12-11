import os, numpy as np, collections, json, glob, re
from rules import X
B=os.path.expanduser("~/fvr/finviz_samples")
for d in ["","new_2026-12-10","new_2026-12-10b","new_2026-12-10c"]:
    C=collections.Counter()
    for p in sorted(glob.glob(os.path.join(B,d,"*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$",p): continue
        w=json.load(open(p))
        if "_error" in w or len(w.get("close",[]))!=200 or not w.get("patterns"): continue
        M,m=w["patternsMaxRange"],w["patternsMinRange"]
        o=(M-np.array(w["open"],float))*300/(M-m); c=(M-np.array(w["close"],float))*300/(M-m)
        chan={(q["x1"],q["y1"]) for q in w["patterns"] if q["kind"] in (9,10,11)}|{(q["x3"],q["y3"]) for q in w["patterns"] if q["kind"] in (9,10,11)}
        for q in w["patterns"]:
            if q["kind"] not in (2,3) or (q["x1"],q["y1"]) in chan: continue
            b=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); C["n"]+=1
            for s in (-2,-1,0,1,2):
                k=b+s
                if 0<=k<200: C[s]+= int(np.floor(o[k]))==q["y1"] or int(np.floor(c[k]))==q["y1"]
    print(d or "set1", C["n"], {s:round(C[s]/C["n"],3) for s in (-2,-1,0,1,2)})
