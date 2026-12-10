import numpy as np, itertools
from hz_common import windows, X, pxw
D=[]
for w in windows():
    C=pxw(w["close"],w); pp=(w["patternsMaxRange"]-w["patternsMinRange"])/300; c=w["close"][-1]
    h,l=np.array(w["high"]),np.array(w["low"]); atr=np.mean(h[-14:]-l[-14:]); atr200=np.mean(h-l)
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        v=(C[-1]-p["y2"]) if p["kind"]==2 else (p["y2"]-C[-1])
        D.append((p["status"],v,v*pp/c*100,v*pp/atr,v*pp/atr200))
D=np.array(D)
def acc(col,a,b,far):
    v=D[:,col]; s=np.where(v>far,2,np.where(v>b,1,np.where(v>=-a,0,np.where(v>=-far,-1,-2)))); return np.mean(s==D[:,0])
for col,nm,grid_ab,grid_far in ((1,"px",np.arange(6,16,1),np.arange(40,61,2)),(2,"% of price",np.arange(0.2,3.01,0.1),np.arange(2,20.1,0.5)),(3,"ATR14",np.arange(0.1,2.01,0.05),np.arange(1,12.1,0.25)),(4,"ATR200",np.arange(0.1,2.01,0.05),np.arange(1,12.1,0.25))):
    best=max((acc(col,a,b,f),a,b,f) for a in grid_ab for b in grid_ab for f in grid_far)
    print(f"  {nm:11s} best acc {best[0]:.4f} (lower band {best[1]:.2f}, upper {best[2]:.2f}, far {best[3]:.2f})")
