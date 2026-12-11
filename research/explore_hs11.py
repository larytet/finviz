import numpy as np
from hz_common import windows
from rules import X, pxw, order
for w in windows():
    hs=[q for q in w["patterns"] if q["kind"] in (16,17)]
    if not hs: continue
    q=hs[0]; Po,Pc=pxw(w["open"],w),pxw(w["close"],w); top=q["kind"]==16
    b=np.minimum(Po,Pc) if top else np.maximum(Po,Pc)
    ls=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); hd=int(np.flatnonzero(np.floor(X)==q["x2"])[0]); rs=int(np.flatnonzero(np.floor(X)==q["x3"])[0])
    o=[order(b,k,top) for k in (ls,hd,rs)]
    # LS: is it the extreme of bars [0,hd)?  RS: extreme of (hd,199]?
    pre=b[:hd]; post=b[hd+1:]
    ext=lambda arr: (np.argmin(arr) if top else np.argmax(arr))
    print(w["ticker"], "LS",ls,"ord",o[0],"y %.1f"%b[ls],"| pre-head extreme bar",ext(pre),"y %.1f"%pre[ext(pre)], "| RS",rs,"ord",o[2],"| post-head extreme",hd+1+ext(post),
          "| lines",[(p["kind"],p["x1"],p["y1"],p["y2"]) for p in w["patterns"] if p["kind"] in (1,2,3)])
