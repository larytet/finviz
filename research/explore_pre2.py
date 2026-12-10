import numpy as np, math
import hz_common
from hz_common import windows
from rules import X, original_lines, line_from, gaps_for, pxw
from sklearn.linear_model import LinearRegression
def build(sets):
    hz_common.SETS=sets; R=[]; Y=[]
    for w in windows():
        Ol=original_lines(w); P={k:pxw(w[k],w) for k in ("open","close","high","low")}
        v=np.abs(np.diff(P["close"])).mean(); rng=(P["low"]-P["high"]).mean()
        for q in w["patterns"]:
            if q["kind"] not in (2,3): continue
            top=q["kind"]==2; sg=1 if top else -1; b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
            g=sg*(b-line_from(Ol[id(q)])); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); r=gaps_for(g,i,tol=10,gap=3)
            if len(r)<2: continue
            d=np.diff(X[np.array(r)]); e=np.array([max(g[a:c+1].max(),0) for a,c in zip(r[:-1],r[1:])]); tail=max(g[r[-1]:].max(),0)
            pre=g[:i]
            f=dict(base=[len(r),np.log(d).sum(),np.log1p(e/v).sum(),math.log(600-X[i]),abs(Ol[id(q)][2]),math.log1p(tail/v)],
                   pre_mean=math.log1p(np.clip(pre,0,None).mean()/v) if i>0 else 0, pre_cross=math.log1p(int((pre<-3).sum())), pre_min=np.clip(pre.min()/v,-20,20) if i>0 else 0,
                   pre_max=math.log1p(max(pre.max(),0)/v) if i>0 else 0, has_pre=float(i>0), pre_len=math.log1p(i),
                   pre20=math.log1p(np.clip(pre[-20:],0,None).mean()/v) if i>0 else 0, pre20_cross=math.log1p(int((pre[-20:]<-3).sum())),
                   mean_gap=math.log1p(np.clip(g[i:],0,None).mean()/v), rng=math.log(rng/v))
            R.append(f); Y.append(math.log(q["strength"]))
    return R,np.array(Y)
tr,ya=build(["1","2","3"]); te,yb=build(["5"]); t4,y4=build(["4"])
def M(R,keys): return np.array([r["base"]+[r[k] for k in keys] for r in R])
for keys in ([],["pre_mean"],["pre_cross"],["pre_min"],["pre_max"],["pre20"],["pre20_cross"],["pre_mean","pre_cross","pre_len"],["mean_gap"],["rng"],["pre_mean","pre_cross","mean_gap","rng"],["pre20","pre20_cross","mean_gap"]):
    m=LinearRegression().fit(M(tr,keys),ya)
    print(f"{'+'.join(keys) or 'exp 195':36s} train {m.score(M(tr,keys),ya):.3f} fresh {m.score(M(te,keys),yb):.3f} set4 {m.score(M(t4,keys),y4):.3f}", np.round(m.coef_[6:],3).tolist())
