import numpy as np, collections, itertools
from hz_common import windows
from rules import X, pxw
import sys; TOL=int(sys.argv[1]); C=collections.Counter()
def lines_for(body,i):
    js=np.arange(i+2,200); x0=np.floor(X[i]); y0=np.floor(body[i])
    return [(x0,y0,(np.floor(body[j])-y0)/(np.floor(X[j])-x0),j) for j in js]
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close")}
    lines={(p["x1"],p["y1"],p["y2"]):p for p in w["patterns"] if p["kind"] in (2,3)}
    for q in w["patterns"]:
        if q["kind"] not in (9,10): continue
        r=lines.get((q["x1"],q["y1"],q["y2"])); s=lines.get((q["x3"],q["y3"],q["y4"]))
        if not r or not s: continue
        C["pairs"]+=1
        ir=int(np.flatnonzero(np.floor(X)==r["x1"])[0]); is_=int(np.flatnonzero(np.floor(X)==s["x1"])[0])
        Br=np.minimum(P["open"],P["close"]); Bs=np.maximum(P["open"],P["close"])
        found={}
        for mode in ("mid_floor","mid_exact"):
            ok=False
            for (a,b) in itertools.product(lines_for(Br,ir),lines_for(Bs,is_)):
                if abs(a[2]-b[2])>=0.1: continue
                avg=(a[2]+b[2])/2; good=True
                for L,p in ((a,r),(b,s)):
                    x0,y0,sl,_=L; mid=(x0+600)/2 if mode=="mid_floor" else (X[ir if L is a else is_]+600)/2
                    ymid=y0+sl*(mid-x0); d0=ymid-avg*(mid-x0); d2=ymid+avg*(600-mid)
                    if not (abs(np.floor(d0+1e-9)-p["y1"])<=TOL and abs(np.floor(d2+1e-9)-p["y2"])<=TOL): good=False; break
                if good: ok=True; break
            C[mode]+=ok
print(dict(C))
