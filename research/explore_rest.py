import sys, glob, json, os, collections, numpy as np
X = np.arange(200)*600/199
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
def pxw(v,w): return (w["patternsMaxRange"]-np.asarray(v,float))*300/(w["patternsMaxRange"]-w["patternsMinRange"])
C=collections.Counter(); Ca=collections.Counter()
for d in sys.argv[1:]:
    for w in load(d):
        o,c=pxw(w["open"],w),pxw(w["close"],w)
        for p in w["patterns"]:
            if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); an=np.floor(o[i])==p["y1"] or np.floor(c[i])==p["y1"]
            mem=sorted({q["kind"] for q in w["patterns"] if 4<=q["kind"]<=11 and ((q["x1"],q["y1"],q["x2"],q["y2"])==(p["x1"],p["y1"],p["x2"],p["y2"]) or (q["x3"],q["y3"],q["x4"],q["y4"])==(p["x1"],p["y1"],p["x2"],p["y2"]))})
            key="channel" if any(k in (9,10,11) for k in mem) else ("other 2-line "+str(mem) if mem else "no 2-line pattern")
            (Ca if an else C)[key]+=1
print("unanchored by membership:", C.most_common()); print("anchored by membership:", Ca.most_common())
