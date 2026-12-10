import numpy as np, itertools
from load import load_windows
from feats import px
W = [w for w in load_windows() if w["patterns"]]
items=[]
for w in W:
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    o,c,h,l=(px(w[k],w) for k in ("open","close","high","low"))
    items.append((k1[0],o,c,h,l))
Y=np.arange(0,301)
res=[]
for mode,tol,start in itertools.product(("close","body_in","hl_in","bodyedge","pivots"),(0,1,2,3,5,8),(0,100,150)):
    hit1=hit3=0
    for p,o,c,h,l in items:
        sl=slice(start,200)
        if mode=="close": v=np.array([(np.abs(c[sl]-y)<=tol).sum() for y in Y])
        elif mode=="body_in": lo,hi=np.minimum(o,c)[sl],np.maximum(o,c)[sl]; v=np.array([((lo-tol<=y)&(y<=hi+tol)).sum() for y in Y])
        elif mode=="hl_in": v=np.array([((h[sl]-tol<=y)&(y<=l[sl]+tol)).sum() for y in Y])
        elif mode=="bodyedge": v=np.array([((np.abs(o[sl]-y)<=tol)|(np.abs(c[sl]-y)<=tol)).sum() for y in Y])
        else:
            cc=c[sl]; n=len(cc); piv=[i for i in range(n) if cc[i]==cc[max(0,i-3):i+4].min() or cc[i]==cc[max(0,i-3):i+4].max()]
            v=np.array([sum(abs(cc[i]-y)<=tol for i in piv) for y in Y])
        b=int(Y[np.argmax(v)]); hit1+= abs(b-p["y1"])<=1; hit3+=abs(b-p["y1"])<=3
    res.append((hit1/len(items),hit3/len(items),mode,tol,start))
res.sort(reverse=True)
for r in res[:8]: print(f"argmax within 1px {r[0]:.2f} within 3px {r[1]:.2f}  {r[2]} tol={r[3]} start={r[4]}")
