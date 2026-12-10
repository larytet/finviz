import numpy as np, collections, itertools
from load import load_windows
from feats import px, X, line_y
W = [w for w in load_windows() if w["patterns"]]
def fit_err(xs, ys, p, x1):
    A=np.c_[xs-x1, np.ones(len(xs))]; b,a=np.linalg.lstsq(A,ys,rcond=None)[0]
    return max(abs(np.floor(a)-p["y1"]), abs(np.floor(a+b*(600-x1))-p["y2"]))
res=collections.defaultdict(list)
for w in W:
    P={k:px(w[k],w) for k in ("open","close","high","low")}
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); x1=X[i]
        anch = np.floor(P["open"][i])==p["y1"] or np.floor(P["close"][i])==p["y1"]
        R=p["kind"]==2
        ser={"body":np.minimum(P["open"],P["close"]) if R else np.maximum(P["open"],P["close"]),"close":P["close"],"ext":P["high"] if R else P["low"]}
        ly=line_y(p)
        for (sn,s),tol in itertools.product(ser.items(),(2,4,6,8)):
            m=(np.abs(s-ly)<=tol); m[:i]=False
            if m.sum()<2: res[(anch,sn,tol,"band")].append(99); continue
            res[(anch,sn,tol,"band")].append(fit_err(X[m],s[m],p,x1))
            # pivots only within band
            k=2; piv=np.array([s[j]==(s[max(0,j-k):j+k+1].min() if R else s[max(0,j-k):j+k+1].max()) for j in range(200)])
            mm=m&piv
            res[(anch,sn,tol,"pivband")].append(fit_err(X[mm],s[mm],p,x1) if mm.sum()>=2 else 99)
for key in sorted(res, key=lambda k:(k[0],-np.mean(np.array(res[k])<=1))):
    e=np.array(res[key]); 
    print(key, f"n={len(e)} share endpoints exact(floor) {np.mean(e==0):.2f} <=1 {np.mean(e<=1):.2f}")
