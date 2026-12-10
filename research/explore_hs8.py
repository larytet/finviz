import numpy as np
from hz_common import windows, X, pxw
from rules import original_lines, gaps_for, line_from, order
rows=[]
for w in windows():
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    hs={(q["x2"],q["kind"]) for q in w["patterns"] if q["kind"] in (16,17)}
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        sg=1 if p["kind"]==2 else -1; top=p["kind"]==2
        body=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); v=-sg*body
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); reps=gaps_for(sg*(body-line_from(O[id(p)])),i)
        if len(reps)<2: continue
        oi=order(body,i,top); r=reps[1]
        Ls=[k for k in range(0,i-5) if order(body,k,top)[1]>=10 and v[k]<v[i]]
        l=max(Ls,key=lambda k:v[k]) if Ls else None
        rows.append(dict(rep=(p["x1"],16 if top else 17) in hs, ext=oi[0]>=i and oi[1]>=199-i, i=i, dr=v[i]-v[r],
            dl=(v[i]-v[l]) if l is not None else -1, lgap=(i-l) if l is not None else 0, rgap=r-i, b=p["bounces"]))
P=sum(r["rep"] for r in rows)
def ev(name,f):
    s=[r for r in rows if f(r)]; tp=sum(r["rep"] for r in s); print(f"{name:40s} sel {len(s):4d} tp {tp}/{P}")
ev("ext",lambda r:r["ext"])
ev("ext,i>=100",lambda r:r["ext"] and r["i"]>=100)
ev("ext,i 100-150",lambda r:r["ext"] and 100<=r["i"]<=150)
ev("+dr>=20",lambda r:r["ext"] and 100<=r["i"]<=150 and r["dr"]>=20)
ev("+dl>=20",lambda r:r["ext"] and 100<=r["i"]<=150 and r["dr"]>=20 and r["dl"]>=20)
ev("+b<=3",lambda r:r["ext"] and 100<=r["i"]<=150 and r["dr"]>=20 and r["dl"]>=2 and r["b"]<=3)
ev("+lgap>=15,rgap<=80",lambda r:r["ext"] and 100<=r["i"]<=150 and r["dr"]>=20 and r["dl"]>=2 and r["b"]<=3 and r["lgap"]>=15 and r["rgap"]<=80)
