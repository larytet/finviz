"""Mutually parallel unanchored res/sup pairs: is the pair a regression channel? For each start s, LS fit of a series over bars s..199
(x = bar*600/199); compare slope and midline at x=600 with the pair. Report the best s and the errors; control = a random other window's series."""
import sys, glob, json, os, collections, numpy as np
X = np.arange(200)*600/199
rng=np.random.default_rng(1)
def load(d):
    for p in sorted(glob.glob(os.path.join(d,"daily_*.json"))):
        if "_b" in os.path.basename(p): continue
        w=json.load(open(p))
        if "_error" not in w and len(w.get("close",[]))==200 and w.get("patterns"): yield w
def pxw(v,w): return (w["patternsMaxRange"]-np.asarray(v,float))*300/(w["patternsMaxRange"]-w["patternsMinRange"])
def sl(p): return (p["y2"]-p["y1"])/(p["x2"]-p["x1"])
def anch(w,p):
    i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); return np.floor(pxw(w["open"],w)[i])==p["y1"] or np.floor(pxw(w["close"],w)[i])==p["y1"]
W=[w for d in sys.argv[1:] for w in load(d)]
pairs=[]
for wi,w in enumerate(W):
    R=[p for p in w["patterns"] if p["kind"]==2 and p["y1"]!=p["y2"] and not anch(w,p)]
    S=[p for p in w["patterns"] if p["kind"]==3 and p["y1"]!=p["y2"] and not anch(w,p)]
    for r in R:
        for s in S:
            if abs(sl(r)-sl(s))<=1/(600-r["x1"])+1/(600-s["x1"]): pairs.append((wi,r,s))
print("mutually parallel unanchored res/sup pairs:", len(pairs))
def best(series, r, s):
    b=(sl(r)+sl(s))/2; mid600=((r["y2"]+s["y2"])/2)+0.5; out=[]
    for st in range(0,190):
        x=X[st:]; y=series[st:]; B,A=np.polyfit(x,y,1)
        out.append((abs(B-b)*400+abs(A+B*600-mid600), st, B-b, A+B*600-mid600))
    return min(out)
for sname in ("close","hlc3","body_mid"):
    real=[]; ctrl=[]; info=[]
    for wi,r,s in pairs:
        for target,lst in ((W[wi],real),(W[(wi+1+rng.integers(len(W)-1))%len(W)],ctrl)):
            o,h,l,c=(pxw(target[k],target) for k in ("open","high","low","close"))
            ser={"close":c,"hlc3":(h+l+c)/3,"body_mid":(o+c)/2}[sname]
            bb=best(ser,r,s); lst.append(bb)
            if lst is real: info.append((W[wi]["ticker"], r["x1"], s["x1"], int(np.floor(X[bb[1]])), round(bb[2],4), round(bb[3],2)))
    re=np.array([x[0] for x in real]); ce=np.array([x[0] for x in ctrl])
    print(f"{sname:8s}: best-start combined error median real {np.median(re):.2f} vs control {np.median(ce):.2f}; share <1: real {np.mean(re<1):.2f} control {np.mean(ce<1):.2f}")
    if sname=="close":
        for t in info[:14]: print("   ", t, "(ticker, x1 res, x1 sup, x of best start, slope err, mid err px)")
