import math, numpy as np, sys
sys.path.insert(0,".."); import finviz_patterns as fp
import hz_common
from hz_common import windows
from rules import X, gaps_for, original_lines, line_from
from sklearn.linear_model import LinearRegression
def build(sets):
    hz_common.SETS=sets; F=[]; y=[]
    for w in windows():
        Ol=original_lines(w)
        P={k:(w["patternsMaxRange"]-np.array(w[k],float))*300/(w["patternsMaxRange"]-w["patternsMinRange"]) for k in ("open","close")}
        for q in w["patterns"]:
            if q["kind"] not in (2,3): continue
            top=q["kind"]==2; sg=1 if top else -1; b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
            g=sg*(b-line_from(Ol[id(q)])); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); reps=gaps_for(g,i,tol=9)
            if len(reps)<2: continue
            d=np.diff(X[np.array(reps)]); e=[max(g[a:bb+1].max(),0) for a,bb in zip(reps[:-1],reps[1:])]
            base=[len(reps),np.log(d).sum(),np.log1p(e).sum(),math.log(600-X[i]),abs(Ol[id(q)][2])]
            cl=sg*(P["close"][-1]-line_from(Ol[id(q)])[-1])  # >0 intact side
            beyond=g[i:]<-3; tail=0
            for v in beyond[::-1]:
                if v: tail+=1
                else: break
            ext=[min(cl,0)/50, max(cl,0)/50, float(cl< -12), np.log1p(int(beyond.sum())), np.log1p(tail), np.log1p(int((g[reps[-1]:]<-3).sum()))]
            F.append((base,ext)); y.append(math.log(q["strength"]))
    return F,np.array(y)
tr,ytr=build(["1","2","3"]); te,yte=build(["4"])
for nm,f in (("base",lambda x:x[0]),("base+status/breaks",lambda x:x[0]+x[1])):
    A=np.array([f(x) for x in tr]); B=np.array([f(x) for x in te]); m=LinearRegression().fit(A,ytr)
    print(f"{nm:20s} train R2 {m.score(A,ytr):.3f}  set 4 R2 {m.score(B,yte):.3f}", np.round(m.coef_,3).tolist() if nm!="base" else "")
