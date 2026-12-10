import numpy as np, collections
from hz_common import windows, X, pxw
from rules import gaps_for
R=[]
for w in windows():
    Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    for q in w["patterns"]:
        if not 12<=q["kind"]<=15: continue
        top=q["kind"] in (12,14); sg=1 if top else -1; y=q["y1"]+0.5
        body=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); g=sg*(body-y)
        i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); reps=gaps_for(g,i)
        if len(reps)<2: continue
        a,b=reps[0],reps[-1]; depth=g[a:b+1].max(); spacing=b-a
        ext=[abs(g[r]) for r in reps]
        pp=(w["patternsMaxRange"]-w["patternsMinRange"])/300; lvl=w["patternsMaxRange"]-y*pp
        R.append(dict(dpct=depth*pp/lvl*100,grade=q["strength"],b=q["bounces"],depth=depth,spacing=spacing,since=199-b,L=600-q["x1"],maxdev=max(ext),status=q["status"],
                      after=g[b:].max() if b<199 else 0, close=sg*(Pc[-1]-y)))
for k in ("b","depth","spacing","since","L","maxdev","status","after","close"):
    print(k, {gr:np.round(np.median([r[k] for r in R if r["grade"]==gr]),1) for gr in (1,2,3)}, " n",{gr:sum(r["grade"]==gr for r in R) for gr in (1,2,3)})
R2=sorted(R,key=lambda r:r["close"])
print(" ".join(f"{r['close']:.0f}:{r['grade']}" for r in R2))
print(" ".join(f"{r['depth']:.0f}:{r['grade']}" for r in sorted(R,key=lambda r:r["depth"])))

print(" ".join(f"{r['dpct']:.1f}:{r['grade']}" for r in sorted(R,key=lambda r:r["dpct"])))
