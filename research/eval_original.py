"""Re-measure start-on-price, bounces and strength using ORIGINAL (de-averaged) channel lines. Usage: python eval_original.py DIR [DIR...]"""
import sys, glob, json, os, math, collections, numpy as np
from rules import X, pxw, original_lines, line_from, gaps_for
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
COEF=np.array([11.817,-3.072,0.741,0.347,-0.757,-1.619])
for d in sys.argv[1:]:
    M=collections.Counter(); sy={"drawn":[], "orig":[]}; sp={"drawn":[], "orig":[]}
    for w in load(d):
        P={k:pxw(w[k],w) for k in ("open","close")}; O=original_lines(w)
        for p in w["patterns"]:
            if p["kind"] not in (2,3): continue
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); top=p["kind"]==2
            body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"]); sg=1 if top else -1
            if p["y1"]!=p["y2"]:
                M["sloped"]+=1
                M["drawn start on price"]+= np.floor(P["open"][i])==p["y1"] or np.floor(P["close"][i])==p["y1"]
                x0,y0,b=O[id(p)]; M["original start on price"]+= min(abs(y0-P["open"][i]),abs(y0-P["close"][i]))<0.5+1e-9
            for label,ly in (("drawn", p["y1"]+0.5+(p["y2"]-p["y1"])/(p["x2"]-p["x1"])*(X-p["x1"])), ("orig", line_from(O[id(p)]))):
                g=sg*(body-ly); reps=gaps_for(g,i); M[f"bounces exact ({label})"]+= len(reps)==p["bounces"]
                if len(reps)==p["bounces"] and len(reps)>=2:
                    t=X[np.array(reps)]; dd=np.diff(t); segs=[g[a:b+1].max() for a,b in zip(reps[:-1],reps[1:])]; L=600-X[i]
                    sy[label].append(math.log(p["strength"])); sp[label].append(COEF@np.r_[1,len(reps),np.log(dd).sum(),np.sum(np.log(np.array(segs)+1)),np.log(L),abs(ly[-1]-ly[i])/L])
            M["lines"]+=1
    print(f"== {d}")
    print(f"  start on open/close price: drawn {M['drawn start on price']}/{M['sloped']} = {M['drawn start on price']/M['sloped']:.3f}   original {M['original start on price']}/{M['sloped']} = {M['original start on price']/M['sloped']:.3f}")
    for lab in ("drawn","orig"):
        y,pr=np.array(sy[lab]),np.array(sp[lab])
        print(f"  [{lab:5s}] bounces exact {M[f'bounces exact ({lab})']}/{M['lines']} = {M[f'bounces exact ({lab})']/M['lines']:.3f};  strength formula R^2 {1-((y-pr)**2).sum()/((y-y.mean())**2).sum():.3f} (n={len(y)})")
