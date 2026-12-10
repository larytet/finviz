"""Horizontal kind 2/3 lines: flattened lines? Hypothesis: original line started on the open/close price of the start bar and was rotated
about the midpoint of x1..600 to slope 0. Reconstruct slope b0 = -2*o/L (o = price px - (y+0.5)); test whether the original line hits a later
body price within 0.5 px (control: o sign flipped). Also list pattern membership and the remaining unexplained sloped lines."""
import sys, glob, json, os, collections, numpy as np
from rules import X, pxw, original_lines
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
R=collections.Counter(); mem=collections.Counter(); rest=collections.Counter(); offs=[]
for d in sys.argv[1:]:
    for w in load(d):
        P={k:pxw(w[k],w) for k in ("open","close")}; O=original_lines(w)
        lv=[p["y1"] for p in w["patterns"] if p["kind"]==1]
        for p in w["patterns"]:
            if p["kind"] not in (2,3): continue
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); top=p["kind"]==2
            body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
            ms=sorted({q["kind"] for q in w["patterns"] if 4<=q["kind"]<=11 and ((q["x1"],q["y1"],q["x2"],q["y2"])==(p["x1"],p["y1"],p["x2"],p["y2"]) or (q["x3"],q["y3"],q["x4"],q["y4"])==(p["x1"],p["y1"],p["x2"],p["y2"]))})
            if p["y1"]==p["y2"]:
                R["n"]+=1; mem[(tuple(ms) if ms else "none", "= kind1 level" if p["y1"] in lv else "")]+=1
                L=600-X[i]
                for sign,lab in ((1,"real"),(-1,"control")):
                    hit=False
                    for k in ("open","close"):
                        o=sign*(P[k][i]-(p["y1"]+0.5)); b0=-2*o/L; line=(p["y1"]+0.5+o)+b0*(X-X[i])
                        m=np.abs(body-line)<=0.5; m[:i+2]=False; hit|=m.any()
                    R[lab]+=hit
                offs.append(min(abs(P["open"][i]-(p["y1"]+0.5)),abs(P["close"][i]-(p["y1"]+0.5))))
            else:
                x0,y0,b=O[id(p)]
                if min(abs(y0-P["open"][i]),abs(y0-P["close"][i]))>0.5+1e-9: rest[tuple(ms) if ms else "none"]+=1
print("horizontal kind 2/3 lines:", R["n"], " membership:", mem.most_common())
print("flattened-line test: original hits later body price  real %.3f  control %.3f" % (R["real"]/R["n"], R["control"]/R["n"]))
print("start offset from nearest open/close px quantiles", np.percentile(offs,[10,25,50,75,90]).round(1))
print("remaining unexplained sloped lines by membership:", rest.most_common())
