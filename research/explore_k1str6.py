import numpy as np, math
from hz_common import windows, X, pxw
rows=[]; ys=[]
def clusters(d,tol=8,gap=8):
    hit=np.flatnonzero(d<=tol); cl=[]; last=-99
    for b in hit:
        if b-last>gap: cl.append([b])
        else: cl[-1].append(b)
        last=b
    return cl
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    fl=[p for p in w["patterns"] if p["kind"] in (2,3) and p["y1"]==p["y2"] and k1 and p["y1"]==k1[0]["y1"]]
    if not fl: continue
    p=fl[0]; y=p["y1"]+0.5; O,C=pxw(w["open"],w),pxw(w["close"],w); top=np.minimum(O,C); bot=np.maximum(O,C)
    i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
    d=np.minimum(np.abs(top-y),np.abs(bot-y)); d[(top<=y)&(bot>=y)]=0
    pre=clusters(d[:i]); post=clusters(d[i:]); same_side=clusters(np.abs((top if p["kind"]==2 else bot)-y)[:i])
    rows.append([1,len(pre),len(same_side),math.log(600/(600-X[i])),len(post),p["bounces"],int(((top<=y)&(bot>=y))[:i].sum())])
    ys.append(math.log(k1[0]["strength"]/p["strength"]))
A=np.array(rows,float); y=np.array(ys)
print("pairs",len(y),"log ratio std",y.std().round(3))
for cols,nm in (([0,1],"touch clusters before x1 (either side)"),([0,2],"same-side clusters before x1"),([0,3],"log length ratio"),([0,1,3],"before + length"),([0,1,3,6],"+ crossing bars before"),([0,1,2,3,4,5,6],"all")):
    b=np.linalg.lstsq(A[:,cols],y,rcond=None)[0]; r=y-A[:,cols]@b; print(f"  {nm:40s} R2 {1-r.var()/y.var():.3f} coef {b.round(2)}")
