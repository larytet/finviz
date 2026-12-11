import math, numpy as np
from hz_common import windows
from rules import X, gaps_for, original_lines, line_from
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression
A=[];B=[];E=[];y=[]
for w in windows():
    Ol=original_lines(w); t=np.array(w["date"],float)/86400
    ev=[e["dateTimestamp"]/86400 for e in w.get("chartEvents") or [] if "earnings" in e.get("eventType","")]
    P={k:(w["patternsMaxRange"]-np.array(w[k],float))*300/(w["patternsMaxRange"]-w["patternsMinRange"]) for k in ("open","close")}
    for q in w["patterns"]:
        if q["kind"] not in (2,3): continue
        top=q["kind"]==2; sg=1 if top else -1; b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        g=sg*(b-line_from(Ol[id(q)])); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); reps=gaps_for(g,i,tol=9)
        if len(reps)<2: continue
        r=np.array(reps); e=[max(g[a:c+1].max(),0) for a,c in zip(reps[:-1],reps[1:])]
        base=[len(reps),np.log1p(e).sum(),math.log(600-X[i]),abs(Ol[id(q)][2])]
        A.append(base+[np.log(np.diff(X[r])).sum()]); B.append(base+[np.log(np.diff(t[r])).sum()])
        ne=sum(t[i]<=v<=t[-1] for v in ev); nt=sum(any(abs(t[k]-v)<=3 for v in ev) for k in reps)
        E.append(A[-1]+[ne,nt]); y.append(math.log(q["strength"]))
y=np.array(y)
for nm,F in (("px spacing",A),("calendar days",B),("px + earnings",E)):
    print(nm,len(y),"CV R2 %.3f"%cross_val_score(LinearRegression(),np.array(F),y,cv=5,scoring="r2").mean())
