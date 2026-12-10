import numpy as np, math
import hz_common
from hz_common import windows
from rules import X, original_lines, line_from, gaps_for, pxw
from sklearn.linear_model import LinearRegression
def build(sets):
    hz_common.SETS=sets; R=[]
    for w in windows():
        Ol=original_lines(w); P={k:pxw(w[k],w) for k in ("open","close","high","low")}
        dc=np.diff(P["close"])
        V=dict(absret=np.abs(dc).mean(), std=dc.std(), medret=np.median(np.abs(dc))+0.05, range=(P["low"]-P["high"]).mean(), body=np.abs(P["open"]-P["close"]).mean()+0.05,
               absret_oc=np.abs(np.r_[P["open"][1:]-P["close"][:-1], P["close"]-P["open"]]).mean())
        for q in w["patterns"]:
            if q["kind"] not in (2,3): continue
            top=q["kind"]==2; sg=1 if top else -1; b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
            g=sg*(b-line_from(Ol[id(q)])); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); r=gaps_for(g,i,tol=10,gap=3)
            if len(r)<2: continue
            ra=np.array(r); d=np.diff(X[ra]); nb=np.diff(ra); e=np.array([max(g[a:c+1].max(),0) for a,c in zip(r[:-1],r[1:])]); tail=max(g[r[-1]:].max(),0); tb=200-r[-1]
            R.append((math.log(q["strength"]),len(r),np.log(d).sum(),math.log(600-X[i]),abs(Ol[id(q)][2]),e,tail,nb,tb,V))
    return R
tr=build(["1","2","3"]); te=build(["5"]); t4=build(["4"])
def F(R,vk,mode):
    out=[]
    for y,n,sld,L,sl,e,tail,nb,tb,V in R:
        v=V[vk]
        if mode=="plain": ee,tt=e/v,tail/v
        elif mode=="sqrt": ee,tt=e/(v*np.sqrt(nb)),tail/(v*math.sqrt(tb))
        out.append([n,sld,np.log1p(ee).sum(),L,sl,math.log1p(tt)])
    return np.array(out)
ys=lambda R:np.array([r[0] for r in R])
for vk in ("absret","std","medret","range","body","absret_oc"):
    for mode in ("plain","sqrt"):
        m=LinearRegression().fit(F(tr,vk,mode),ys(tr)); print(f"{vk:10s} {mode:6s} train {m.score(F(tr,vk,mode),ys(tr)):.3f} fresh {m.score(F(te,vk,mode),ys(te)):.3f} set4 {m.score(F(t4,vk,mode),ys(t4)):.3f}")
