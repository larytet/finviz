"""Channel pairs: reconstruct each line's ORIGINAL slope under a rotation-centre hypothesis, then test whether the original line
(through the anchor price) passes through a later body price (within 0.5 px), as normal lines do. Control: offset sign flipped."""
import sys, glob, json, os, collections, numpy as np
X = np.arange(200)*600/199
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
def pxw(v,w): return (w["patternsMaxRange"]-np.asarray(v,float))*300/(w["patternsMaxRange"]-w["patternsMinRange"])
def sl(p): return (p["y2"]-p["y1"])/(p["x2"]-p["x1"])
res=collections.Counter(); n=0
for d in sys.argv[1:]:
    for w in load(d):
        P={k:pxw(w[k],w) for k in ("open","close")}
        for q in w["patterns"]:
            if q["kind"] not in (9,10,11): continue
            for (x1,y1,x2,y2,kind) in ((q["x1"],q["y1"],q["x2"],q["y2"],2),(q["x3"],q["y3"],q["x4"],q["y4"],3)):
                i=int(np.flatnonzero(np.floor(X)==x1)[0]); L=600-X[i]
                anchors=[P[k][i] for k in ("open","close")]
                if any(np.floor(a)==y1 for a in anchors): res["already anchored"]+=1; continue
                n+=1; s=(y2-y1)/(x2-x1); top=kind==2
                body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
                for centre in ("end x=600","midpoint","start (no rotation)"):
                    for sign in (1,-1):
                        hit=False
                        for a in anchors:
                            o=sign*(a-(y1+0.5))
                            s0={"end x=600": s-o/L, "midpoint": s-2*o/L, "start (no rotation)": s}[centre]
                            line=(a if sign==1 else (y1+0.5)-o)+s0*(X-X[i]) if centre!="start (no rotation)" else (y1+0.5)+s*(X-X[i])
                            m=np.abs(body-line)<=0.5; m[:i+2]=False
                            hit|=m.any()
                        res[(centre, "real" if sign==1 else "control")]+=hit
print("unanchored channel lines:", n, "| already anchored:", res["already anchored"])
for centre in ("end x=600","midpoint","start (no rotation)"):
    print(f"  rotation about {centre:20s}: original line hits a later body price  real {res[(centre,'real')]/n:.3f}   control {res[(centre,'control')]/n:.3f}")
