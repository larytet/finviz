"""Unanchored sloped lines: do they pass exactly (within floor rounding of y1,y2) through prices anywhere in the window,
including before the drawn start? Control: same with y1,y2 shifted by +3 px and by -3 px."""
import sys, glob, json, os, collections, numpy as np
X = np.arange(200)*600/199
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
def pxw(v,w): return (w["patternsMaxRange"]-np.asarray(v,float))*300/(w["patternsMaxRange"]-w["patternsMinRange"])
def band(p, i, dy):
    t=(X-X[i])/(600-X[i]); base=(p["y1"]+dy)*(1-t)+(p["y2"]+dy)*t
    return base+np.minimum(0,1-t)+np.minimum(0,t), base+np.maximum(0,1-t)+np.maximum(0,t)
res=collections.defaultdict(collections.Counter); n=collections.Counter()
for d in sys.argv[1:]:
    for w in load(d):
        P={k:pxw(w[k],w) for k in ("open","close","high","low")}
        for p in w["patterns"]:
            if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
            anch=np.floor(P["open"][i])==p["y1"] or np.floor(P["close"][i])==p["y1"]
            g="anchored" if anch else "unanchored"; n[g]+=1
            for dy in (0,3,-3):
                lo,hi=band(p,i,dy)
                for name,keys in (("open/close",("open","close")),("high/low",("high","low")),("any OHLC",("open","close","high","low"))):
                    on=np.zeros(200,bool)
                    for k in keys: on|=(P[k]>=lo-1e-9)&(P[k]<hi)
                    on_ex=on.copy(); on_ex[i]=False
                    res[(g,name,dy)][("before start", min(on_ex[:i].sum(),2))]+=1
                    res[(g,name,dy)][("whole window excl start", min(on_ex.sum(),3))]+=1
for g in ("unanchored","anchored"):
    print(f"== {g} sloped lines: {n[g]}")
    for name in ("open/close","high/low","any OHLC"):
        for part in ("before start","whole window excl start"):
            row=[]
            for dy in (0,3,-3):
                C=res[(g,name,dy)]; tot=sum(v for (pp,_),v in C.items() if pp==part)
                ge2=sum(v for (pp,k),v in C.items() if pp==part and k>=2)/tot; ge1=sum(v for (pp,k),v in C.items() if pp==part and k>=1)/tot
                row.append(f"{ge1:.2f}/{ge2:.2f}")
            print(f"  {name:10s} {part:24s} share with >=1/>=2 bars on line: real {row[0]}  chance(+3) {row[1]}  chance(-3) {row[2]}")
