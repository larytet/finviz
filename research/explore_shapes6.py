import numpy as np, collections, itertools
from hz_common import windows, X, pxw
rows=[]
for w in windows():
    P=w["patterns"]; sh=[p for p in P if 12<=p["kind"]<=15]
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; pp=(M-m)/300
    o,c=np.array(w["open"]),np.array(w["close"]); bt,bb=np.maximum(o,c),np.minimum(o,c)
    for p in P:
        if p["kind"] not in (2,3) or p["y1"]!=p["y2"] or p["bounces"]<2: continue
        lab=any(q["x1"]==p["x1"] and q["y1"]==p["y1"] for q in sh)
        top=p["kind"]==2; lvl=M-(p["y1"]+0.5)*pp; i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
        def ex(a,b): seg=(bt[a:b].max()-lvl) if top else (lvl-bb[a:b].min()); return seg/pp
        arg=int(np.argmax(bt) if top else np.argmin(bb))
        rows.append(dict(lab=lab,L=600-p["x1"],win=ex(0,200),win198=ex(0,199),after=ex(i,200),after198=ex(i,199),startext=arg==i,i=i,S=p["strength"],b=p["bounces"]))
n=len(rows); res=[]
for feat,T,Lm,nostart in itertools.product(("win","win198","after","after198"),(12,14,15,16,18,20),(380,400,420),(False,True)):
    pr=[r[feat]<=T and r["L"]<=Lm and not (nostart and r["startext"]) for r in rows]
    ok=sum(a==r["lab"] for a,r in zip(pr,rows)); fp=sum(a and not r["lab"] for a,r in zip(pr,rows)); fn=sum((not a) and r["lab"] for a,r in zip(pr,rows))
    res.append((ok/n,fp,fn,feat,T,Lm,nostart))
for r in sorted(res,reverse=True)[:10]: print(f"  acc {r[0]:.3f} fp {r[1]} fn {r[2]}  extreme over {r[3]}, <= {r[4]} px, L <= {r[5]}, exclude lines starting at the extreme: {r[6]}")
