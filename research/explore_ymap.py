import numpy as np
from load import load_windows
W = [w for w in load_windows() if w["patterns"]]
def maps(w):
    M,m = w["patternsMaxRange"], w["patternsMinRange"]
    H,L = max(w["high"]), min(w["low"])
    yield "linear range", lambda p: (M-p)*300/(M-m)
    yield "log range", lambda p: (np.log(M)-np.log(p))*300/(np.log(M)-np.log(m))
    yield "linear raw hi/lo", lambda p: (H-p)*300/(H-L)
    yield "log raw hi/lo", lambda p: (np.log(H)-np.log(p))*300/(np.log(H)-np.log(L))
    C = np.asarray(w["close"]); 
    yield "linear close max/min", lambda p: (C.max()-p)*300/(C.max()-C.min())
res = {}
for w in W:
    o,c = np.asarray(w["open"],float), np.asarray(w["close"],float)
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        v = np.maximum(o,c) if p["kind"]==2 else np.minimum(o,c)
        b = int(p["x1"]//3)
        for name,f in maps(w):
            s = f(v)
            # best match within +-1 bar of b
            d = min(abs(s[j]-p["y1"]) for j in range(max(0,b-1),min(200,b+2)))
            res.setdefault(name,[]).append(d)
for k,v in res.items():
    v=np.array(v); print(f"{k:22s} anchor |y1 - body_px| median {np.median(v):.2f}  share<=0.5 {(v<=0.5).mean():.2f}  <=1 {(v<=1).mean():.2f}")
