import numpy as np, collections
from load import load_windows
from feats import X, px
from select_eval import candidates, same
W = [w for w in load_windows() if w["patterns"]]
pos=[]; neg=[]
for w in W:
    o,c=px(w["open"],w),px(w["close"],w)
    for kind in (2,3):
        L=[p for p in w["patterns"] if p["kind"]==kind and p["y1"]!=p["y2"]]
        C=candidates(w,kind,2,5)
        for cand in C:
            i,x1,y1,y2,reps,f=cand
            a=(y2-y1)/(600-X[i]); end=y2
            st_gap=(c[-1]-end) if kind==2 else (end-c[-1])
            row=[f[0], 600-x1, X[reps[-1]], X[reps[0]]-X[i], abs(a), st_gap, len(L)]
            (pos if any(same(cand,p) for p in L) else neg).append(row)
pos=np.array(pos); neg=np.array(neg)
names=["touches","L","last_touch_x","first_touch_off","abs_slope","end_gap(intact+)","n_shown"]
print("matched candidates", len(pos), "other", len(neg))
for k,n in enumerate(names[:-1]):
    print(f"{n:18s} shown: p10/50/90 {np.percentile(pos[:,k],[10,50,90]).round(2)}  others {np.percentile(neg[:,k],[10,50,90]).round(2)}")
