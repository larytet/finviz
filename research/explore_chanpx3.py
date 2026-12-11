import numpy as np, collections, itertools
from hz_common import windows
from rules import X, pxw
C=collections.Counter(); rows=[]
def lines_for(body,i):
    js=np.arange(i+2,200); x0=np.floor(X[i]); y0=np.floor(body[i])
    return [(x0,y0,(np.floor(body[j])-y0)/(np.floor(X[j])-x0)) for j in js]
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close")}
    lines={(p["x1"],p["y1"],p["y2"]):p for p in w["patterns"] if p["kind"] in (2,3)}
    for q in w["patterns"]:
        if q["kind"] not in (9,10): continue
        r=lines.get((q["x1"],q["y1"],q["y2"])); s=lines.get((q["x3"],q["y3"],q["y4"]))
        if not r or not s: continue
        Lr=600-r["x1"]; Ls=600-s["x1"]; sr=(r["y2"]-r["y1"])/Lr; ss=(s["y2"]-s["y1"])/Ls
        # interval of slopes consistent with floors: (y2+[0,1)-(y1+[0,1)))/L
        lo=max((r["y2"]-r["y1"]-1)/Lr,(s["y2"]-s["y1"]-1)/Ls); hi=min((r["y2"]-r["y1"]+1)/Lr,(s["y2"]-s["y1"]+1)/Ls)
        C["pairs"]+=1; C["common slope feasible"]+=lo<hi
        ir=int(np.flatnonzero(np.floor(X)==r["x1"])[0]); is_=int(np.flatnonzero(np.floor(X)==s["x1"])[0])
        Br=np.minimum(P["open"],P["close"]); Bs=np.maximum(P["open"],P["close"])
        # which average definitions land in [lo,hi] for some candidate pair whose midpoints also match within 1px
        hit=collections.Counter()
        for a,b in itertools.product(lines_for(Br,ir),lines_for(Bs,is_)):
            if abs(a[2]-b[2])>=0.1: continue
            # check midpoint consistency for each line: drawn mid y = original mid y within 1
            okm=all(abs((p["y1"]+p["y2"])/2-(L[1]+L[2]*(600-L[0])/2))<=1 for L,p in ((a,r),(b,s)))
            if not okm: continue
            avgs={"mean":(a[2]+b[2])/2,"lenw":(a[2]*Lr+b[2]*Ls)/(Lr+Ls),"angle":np.tan((np.arctan(a[2])+np.arctan(b[2]))/2),"invlen":(a[2]/Lr+b[2]/Ls)/(1/Lr+1/Ls)}
            for k,v in avgs.items():
                if lo-1e-9<=v<=hi+1e-9: hit[k]=1
        for k in hit: C[k]+=1
print(dict(C))
