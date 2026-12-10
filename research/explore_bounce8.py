import numpy as np, collections
from hz_common import windows, X, pxw
from rules import original_lines, line_from, order
D=[]
for w in windows():
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w); H,L=pxw(w["high"],w),pxw(w["low"],w)
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); top=p["kind"]==2; sg=1 if top else -1
        ly=line_from(O[id(p)])
        for nm,s in (("body",np.minimum(Po,Pc) if top else np.maximum(Po,Pc)),("hl",H if top else L)):
            o=[order(s,k,top) for k in range(200)]
            D.append((nm,p["bounces"],i,sg*(s-ly),o))
res=collections.defaultdict(list)
for nm,b,i,g,o in D:
    for k in (1,2,3,4,5,7):
        for tol in (4,6,8,10,12):
            piv=[t for t in range(i,200) if (min(o[t])>=k or (t>=200-k and o[t][0]>=k) or t==i) and abs(g[t])<=tol]
            # merge pivots closer than 8 bars
            n=0; last=-99
            for t in piv:
                if t-last>8: n+=1
                last=t
            res[(nm,k,tol)].append(n==b)
for key,v in sorted(res.items(),key=lambda t:-np.mean(t[1]))[:10]: print(key, round(np.mean(v),3))
