import numpy as np, math
import hz_common
from hz_common import windows
from rules import X, original_lines, line_from, gaps_for
from sklearn.linear_model import LinearRegression
def build(sets,mode):
    hz_common.SETS=sets; R=[]; y=[]
    for w in windows():
        Ol=original_lines(w); M,m=w["patternsMaxRange"],w["patternsMinRange"]
        hi,lo=max(w["high"]),min(w["low"]); bodyhi=max(max(w["open"]),max(w["close"])); bodylo=min(min(w["open"]),min(w["close"]))
        s={"nice":1.0,"hl":(M-m)/(hi-lo),"body":(M-m)/(bodyhi-bodylo),"closepct":(M-m)/w["close"][-1]*10}[mode]
        P={k:(M-np.array(w[k],float))*300/(M-m) for k in ("open","close")}
        for q in w["patterns"]:
            if q["kind"] not in (2,3): continue
            top=q["kind"]==2; sg=1 if top else -1; b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
            g=sg*(b-line_from(Ol[id(q)]))*s; i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); r=gaps_for(g,i,tol=10,gap=3)
            if len(r)<2: continue
            d=np.diff(X[np.array(r)]); e=[max(g[a:c+1].max(),0) for a,c in zip(r[:-1],r[1:])]
            R.append([len(r),np.log(d).sum(),np.log1p(e).sum(),math.log(600-X[i]),abs(Ol[id(q)][2])*s]); y.append(math.log(q["strength"]))
    return np.array(R),np.array(y)
for mode in ("nice","hl","body","closepct"):
    A,ya=build(["1","2","3"],mode); B,yb=build(["5"],mode); m=LinearRegression().fit(A,ya)
    print(f"{mode:9s} train {m.score(A,ya):.3f} fresh {m.score(B,yb):.3f}")
