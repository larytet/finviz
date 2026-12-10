import numpy as np, itertools
from load import load_windows
from feats import px, line_y, X
W = [w for w in load_windows() if w["patterns"]]
items=[]
for w in W:
    o,c,h,l = (px(w[k], w) for k in ("open","close","high","low"))
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        res=p["kind"]==2; ly=line_y(p); i0=int(np.searchsorted(X,p["x1"]-1e-9))
        S={"close":c,"body":np.minimum(o,c) if res else np.maximum(o,c),"extreme":h if res else l}
        items.append((p,i0,{k:((v-ly) if res else (ly-v)) for k,v in S.items()}))
target=np.array([p["bounces"] for p,_,_ in items])
out=[]
for series,tol,mode,k in itertools.product(("close","body","extreme"),(4,6,8,10,12,15),("cluster","excursion"),(6,8,10,12,15,20,25,30)):
    cnt=[]
    for p,i0,G in items:
        g=G[series][i0:]; n=0
        if mode=="cluster":
            hit=np.flatnonzero(np.abs(g)<=tol); last=-999
            for b in hit:
                if b-last>k: n+=1
                last=b
        else:  # excursion: new touch only after gap exceeded k px
            armed=True
            for v in g:
                if armed and abs(v)<=tol: n+=1; armed=False
                elif not armed and v>k: armed=True
        cnt.append(n)
    cnt=np.array(cnt); out.append(((cnt==target).mean(), np.abs(cnt-target).mean(), series,tol,mode,k))
out.sort(key=lambda t:-t[0])
for r in out[:12]: print(f"exact {r[0]:.3f} mae {r[1]:.2f} {r[2]} tol={r[3]} {r[4]} k={r[5]}")
