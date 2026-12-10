"""Original (pre-averaging) slope difference of channel pairs, reconstructed with midpoint rotation: d = s_r0 - s_s0 = -2*(o_r/L_r - o_s/L_s)
... with o = anchor price px - (y1+0.5); choose the open/close anchor combination that best satisfies o_r/L_r + o_s/L_s = 0.
Compare with the final slope difference of converging pairs (wedges/triangles)."""
import sys, glob, json, os, numpy as np
X = np.arange(200)*600/199
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
def pxw(v,w): return (w["patternsMaxRange"]-np.asarray(v,float))*300/(w["patternsMaxRange"]-w["patternsMinRange"])
ch=[]; other=[]; ratio_ch=[]
for d in sys.argv[1:]:
    for w in load(d):
        P={k:pxw(w[k],w) for k in ("open","close")}
        for q in w["patterns"]:
            if not 4<=q["kind"]<=11: continue
            sr=-(q["y2"]-q["y1"])/(q["x2"]-q["x1"]); ss=-(q["y4"]-q["y3"])/(q["x4"]-q["x3"])
            if q["kind"] in (9,10,11):
                best=None
                ir=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); is_=int(np.flatnonzero(np.floor(X)==q["x3"])[0]); Lr,Ls=600-X[ir],600-X[is_]
                for ar in (P["open"][ir],P["close"][ir]):
                    for as_ in (P["open"][is_],P["close"][is_]):
                        orr=ar-(q["y1"]+0.5); os_=as_-(q["y3"]+0.5); mis=abs(orr/Lr+os_/Ls)
                        if best is None or mis<best[0]: best=(mis,orr,os_)
                _,orr,os_=best
                # pixel slope (y down) original = s - 2o/L; convert to "up positive" like sr
                d=abs((-( (q["y2"]-q["y1"])/(q["x2"]-q["x1"]) - 2*orr/Lr)) - (-((q["y4"]-q["y3"])/(q["x4"]-q["x3"]) - 2*os_/Ls)))
                ch.append(d)
            else: other.append(abs(sr-ss))
ch=np.array(ch); other=np.array(other)
print(f"channels n={len(ch)}: original slope diff quantiles 50/90/95/100: {np.percentile(ch,[50,90,95,100]).round(4)}")
print(f"wedges/triangles n={len(other)}: slope diff quantiles 0/5/10/50: {np.percentile(other,[0,5,10,50]).round(4)}")
