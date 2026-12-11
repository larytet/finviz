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
            # near-miss: bars not within +-1 of a touch rep, clipped gaps
            mask=np.ones(200,bool); mask[:i]=False
            for t in r: mask[max(t-1,0):t+2]=False
            gg=np.clip(g[mask],0,None) if mask.any() else np.array([99.0])
            after=g[r[-1]+2:] if r[-1]+2<200 else np.array([99.0])
            nm=dict(min_other=gg.min() if len(gg) else 99, min_after=np.clip(after,0,None).min() if len(after) else 99,
                    cnt20=int((gg<20).sum()), cnt15=int((gg<15).sum()), soft=float(np.exp(-gg/10).sum()), soft5=float(np.exp(-gg/5).sum()))
            base=[len(r),np.log(d).sum(),np.log1p(e).sum(),math.log(600-X[i]),abs(Ol[id(q)][2])]
            R.append((math.log(q["strength"]),base,nm))
    return R
tr=build(["1","2","3"]); te=build(["5"])
def M(R,keys,tf=lambda k,v:v): return np.array([b+[tf(k,n[k]) for k in keys] for _,b,n in R])
ya=np.array([r[0] for r in tr]); yb=np.array([r[0] for r in te])
for keys in ([],["min_other"],["min_after"],["cnt20"],["cnt15"],["soft"],["soft5"],["min_other","cnt20"],["soft","min_after"]):
    for tfn,tf in (("raw",lambda k,v:v),("log1p",lambda k,v:math.log1p(min(v,60)))):
        A=M(tr,keys,tf); B=M(te,keys,tf); m=LinearRegression().fit(A,ya)
        print(f"{'+'.join(keys) or 'base':22s} {tfn:6s} train {m.score(A,ya):.3f} fresh {m.score(B,yb):.3f}", np.round(m.coef_[5:],3).tolist())
        if not keys: break
