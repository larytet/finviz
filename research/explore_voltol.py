import numpy as np, math
import hz_common
from hz_common import windows
from rules import X, original_lines, line_from, gaps_for, pxw
from sklearn.linear_model import LinearRegression
def build(sets,k,fixed):
    hz_common.SETS=sets; R=[]; Y=[]
    for w in windows():
        Ol=original_lines(w); P={k_:pxw(w[k_],w) for k_ in ("open","close")}
        v=np.abs(np.diff(P["close"])).mean()
        tol=fixed if fixed else k*v
        for q in w["patterns"]:
            if q["kind"] not in (2,3): continue
            top=q["kind"]==2; sg=1 if top else -1; b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
            g=sg*(b-line_from(Ol[id(q)])); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); r=gaps_for(g,i,tol=tol,gap=3)
            if len(r)<2: continue
            d=np.diff(X[np.array(r)]); e=np.array([max(g[a:c+1].max(),0) for a,c in zip(r[:-1],r[1:])]); tail=max(g[r[-1]:].max(),0)
            R.append([len(r),np.log(d).sum(),np.log1p(e/v).sum(),math.log(600-X[i]),abs(Ol[id(q)][2]),math.log1p(tail/v)]); Y.append(math.log(q["strength"]))
    return np.array(R),np.array(Y)
for k,fixed in ((0,10),(0,8),(0,12),(1.0,0),(1.5,0),(2.0,0),(2.5,0),(3.0,0),(4.0,0)):
    A,ya=build(["1","2","3"],k,fixed); B,yb=build(["5"],k,fixed); m=LinearRegression().fit(A,ya)
    print(f"tol {'%d px'%fixed if fixed else '%.1f v'%k:7s} n {len(ya)} train {m.score(A,ya):.3f} fresh {m.score(B,yb):.3f}")
