import numpy as np, math
import hz_common
from hz_common import windows
from rules import X, original_lines, line_from, gaps_for, pxw
from sklearn.linear_model import LinearRegression
def build(sets):
    hz_common.SETS=sets; R=[]
    for w in windows():
        Ol=original_lines(w); P={k:pxw(w[k],w) for k in ("open","close","high","low")}
        rng=P["low"]-P["high"]; body=np.abs(P["open"]-P["close"])
        for q in w["patterns"]:
            if q["kind"] not in (2,3): continue
            top=q["kind"]==2; sg=1 if top else -1; b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
            g=sg*(b-line_from(Ol[id(q)])); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); r=gaps_for(g,i,tol=10,gap=3)
            if len(r)<2: continue
            d=np.diff(X[np.array(r)]); e=[max(g[a:c+1].max(),0) for a,c in zip(r[:-1],r[1:])]
            f=dict(rng_line=math.log(rng[i:].mean()), body_line=math.log(body[i:].mean()+0.1), rng_win=math.log(rng.mean()), body_win=math.log(body.mean()+0.1),
                   rng_med=math.log(np.median(rng)+0.1), rng_touch=math.log(rng[np.array(r)].mean()+0.1), absret=math.log(np.abs(np.diff(P["close"])).mean()+0.1),
                   rng_last20=math.log(rng[-20:].mean()+0.1))
            base=[len(r),np.log(d).sum(),np.log1p(e).sum(),math.log(600-X[i]),abs(Ol[id(q)][2])]
            R.append((math.log(q["strength"]),base,f,len(r)))
    return R
tr=build(["1","2","3"]); te=build(["5"])
ya=np.array([r[0] for r in tr]); yb=np.array([r[0] for r in te])
A=np.array([r[1] for r in tr]); B=np.array([r[1] for r in te])
m=LinearRegression().fit(A,ya); print(f"base                train {m.score(A,ya):.3f} fresh {m.score(B,yb):.3f}")
for k in tr[0][2]:
    fa=np.c_[A,[r[2][k] for r in tr]]; fb=np.c_[B,[r[2][k] for r in te]]; m=LinearRegression().fit(fa,ya)
    # also interaction with n (per-touch scale)
    fa2=np.c_[fa,[r[2][k]*r[3] for r in tr]]; fb2=np.c_[fb,[r[2][k]*r[3] for r in te]]; m2=LinearRegression().fit(fa2,ya)
    print(f"+ {k:16s} train {m.score(fa,ya):.3f} fresh {m.score(fb,yb):.3f} coef {m.coef_[-1]:+.3f} | with x n: train {m2.score(fa2,ya):.3f} fresh {m2.score(fb2,yb):.3f} coefs {np.round(m2.coef_[-2:],3).tolist()}")
