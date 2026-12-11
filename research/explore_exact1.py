import numpy as np, math
from hz_common import windows
from rules import X, pxw, gaps_for, original_lines, line_from
rows=[]
for w in windows():
    Ol=original_lines(w); P={k:pxw(w[k],w) for k in ("open","close")}
    for q in w["patterns"]:
        if q["kind"] not in (2,3) or q["y1"]!=q["y2"]: continue
        top=q["kind"]==2; sg=1 if top else -1; b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        y=line_from(Ol[id(q)]); g=sg*(b-y); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0])
        if q["bounces"]!=2: continue
        r=gaps_for(g,i,tol=10,gap=3)
        rows.append((q["strength"],i,r,w["ticker"],q["kind"],q["y1"],[round(float(g[k]),1) for k in r],round(float(g[i:].max()),1),int((g[i:]<-3).sum())))
rows.sort()
print(len(rows))
for r in rows[:60]: print(r)
