import numpy as np, math
import hz_common
from hz_common import windows
from rules import X, original_lines, line_from, gaps_for, pxw
from sklearn.linear_model import LinearRegression
def build(sets):
    hz_common.SETS=sets; R=[]
    for w in windows():
        Ol=original_lines(w); P={k:pxw(w[k],w) for k in ("open","close","high","low")}
        v_win=np.abs(np.diff(P["close"])).mean()
        for q in w["patterns"]:
            if q["kind"] not in (2,3): continue
            top=q["kind"]==2; sg=1 if top else -1; b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
            g=sg*(b-line_from(Ol[id(q)])); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); r=gaps_for(g,i,tol=10,gap=3)
            if len(r)<2: continue
            v=np.abs(np.diff(P["close"][i:])).mean() if i<198 else v_win
            d=np.diff(X[np.array(r)]); e=np.array([max(g[a:c+1].max(),0) for a,c in zip(r[:-1],r[1:])])
            tail=max(g[r[-1]:].max(),0)
            R.append(dict(y=math.log(q["strength"]),n=len(r),sld=np.log(d).sum(),se=np.log1p(e).sum(),L=math.log(600-X[i]),sl=abs(Ol[id(q)][2]),
                 lv=math.log(v+0.1),lvw=math.log(v_win+0.1),sev=np.log1p(e/v).sum(),sevw=np.log1p(e/v_win).sum(),tail=math.log1p(tail),tailv=math.log1p(tail/v),tailvw=math.log1p(tail/v_win)))
    return R
tr=build(["1","2","3"]); te=build(["5"])
ya=np.array([r["y"] for r in tr]); yb=np.array([r["y"] for r in te])
def run(keys):
    A=np.array([[r[k] for k in keys] for r in tr]); B=np.array([[r[k] for k in keys] for r in te]); m=LinearRegression().fit(A,ya)
    print(f"{'+'.join(keys):45s} train {m.score(A,ya):.3f} fresh {m.score(B,yb):.3f}", np.round(m.coef_,3).tolist())
te4=build(["4"]); y4=np.array([r["y"] for r in te4])
def run(keys):
    A=np.array([[r[k] for k in keys] for r in tr]); B=np.array([[r[k] for k in keys] for r in te]); C=np.array([[r[k] for k in keys] for r in te4]); m=LinearRegression().fit(A,ya)
    print(f"{'+'.join(keys):40s} train {m.score(A,ya):.3f} fresh {m.score(B,yb):.3f} set4 {m.score(C,y4):.3f}  int {m.intercept_:.3f}", np.round(m.coef_,3).tolist())
run(["n","sld","se","L","sl"])
run(["n","sld","sevw","L","sl"])
run(["n","sld","sevw","L","sl","tailvw"])
run(["n","sld","se","L","sl","tail","lvw"])
run(["n","sld","sevw","L","sl","tailvw","lvw"])
run(["n","sld","se","L","sl","lvw"])
