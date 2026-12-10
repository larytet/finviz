import math, numpy as np, sys
sys.path.insert(0,".."); import finviz_patterns as fp
from hz_common import windows
from rules import X, gaps_for, original_lines, line_from
c=fp.STRENGTH_COEF; rows=[]
for w in windows():
    Ol=original_lines(w)
    P={k:(w["patternsMaxRange"]-np.array(w[k],float))*300/(w["patternsMaxRange"]-w["patternsMinRange"]) for k in ("open","close")}
    pats=[q for q in w["patterns"] if 4<=q["kind"]<=11]
    used={(q["x1"],q["y1"],q["y2"]) for q in pats}|{(q["x3"],q["y3"],q["y4"]) for q in pats}
    shapes={(q["x1"],q["y1"]) for q in w["patterns"] if q["kind"]>=12}
    k1=any(q["kind"]==1 for q in w["patterns"])
    for q in w["patterns"]:
        if q["kind"] not in (2,3): continue
        top=q["kind"]==2; sg=1 if top else -1; b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        g=sg*(b-line_from(Ol[id(q)])); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); reps=gaps_for(g,i,tol=9)
        if len(reps)<2: continue
        d=np.diff(X[np.array(reps)]); e=[max(g[a:bb+1].max(),0) for a,bb in zip(reps[:-1],reps[1:])]
        pred=c[0]+c[1]*len(reps)+c[2]*np.log(d).sum()+c[3]*np.log1p(e).sum()+c[4]*math.log(600-X[i])+c[5]*abs(Ol[id(q)][2])
        nk=sum(p["kind"]==q["kind"] for p in w["patterns"])
        rows.append(dict(res=math.log(q["strength"])-pred, in_pat=(q["x1"],q["y1"],q["y2"]) in used, shape=(q["x1"],q["y1"]) in shapes,
                         kind1=k1, two_of_kind=nk==2, flat=q["y1"]==q["y2"], resist=top, status=q["status"]))
r=np.array([x["res"] for x in rows])
for k in ("in_pat","shape","kind1","two_of_kind","flat","resist"):
    v=np.array([x[k] for x in rows]); print(f"{k:12s} yes {r[v].mean():+.3f} (n {v.sum()})  no {r[~v].mean():+.3f}")
for s in range(-2,3):
    v=np.array([x["status"]==s for x in rows]); print("status",s,"%+.3f n %d"%(r[v].mean(),v.sum()))
