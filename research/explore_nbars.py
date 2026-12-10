import numpy as np, math
import hz_common
from hz_common import windows
from rules import X, original_lines, line_from, gaps_for
from sklearn.linear_model import LinearRegression
def build(sets):
    hz_common.SETS=sets; R=[]
    for w in windows():
        Ol=original_lines(w); M,m=w["patternsMaxRange"],w["patternsMinRange"]
        P={k:(M-np.array(w[k],float))*300/(M-m) for k in ("open","close")}
        for q in w["patterns"]:
            if q["kind"] not in (2,3): continue
            top=q["kind"]==2; sg=1 if top else -1; b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
            g=sg*(b-line_from(Ol[id(q)])); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); r=gaps_for(g,i,tol=10,gap=3)
            if len(r)<2: continue
            d=np.diff(X[np.array(r)]); e=[max(g[a:c+1].max(),0) for a,c in zip(r[:-1],r[1:])]
            f={}
            for t in (3,5,7,10,12,15,20):
                f["nb%d"%t]=int((np.abs(g[i:])<=t).sum()); f["nbpos%d"%t]=int(((g[i:]>=-3)&(g[i:]<=t)).sum())
            base=[len(r),np.log(d).sum(),np.log1p(e).sum(),math.log(600-X[i]),abs(Ol[id(q)][2])]
            R.append((math.log(q["strength"]),base,f))
    return R
tr=build(["1","2","3"]); te=build(["5"])
ya=np.array([r[0] for r in tr]); yb=np.array([r[0] for r in te])
def run(nm,fa,fb):
    m=LinearRegression().fit(fa,ya); print(f"{nm:28s} train {m.score(fa,ya):.3f} fresh {m.score(fb,yb):.3f}", np.round(m.coef_,3).tolist())
A=np.array([b for _,b,_ in tr]); B=np.array([b for _,b,_ in te]); run("base",A,B)
for k in ["nb%d"%t for t in (3,5,7,10,12,15,20)]+["nbpos%d"%t for t in (5,10,15,20)]:
    fa=np.c_[A,[f[k] for *_,f in tr]]; fb=np.c_[B,[f[k] for *_,f in te]]; run("base + "+k,fa,fb)
    fa2=np.c_[A[:,1:],[f[k] for *_,f in tr]]; fb2=np.c_[B[:,1:],[f[k] for *_,f in te]]; run("  replace n by "+k,fa2,fb2)
