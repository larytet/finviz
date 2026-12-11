import numpy as np
from scipy.stats import spearmanr
from hz_common import windows
from rules import X, original_lines, line_from, pxw
rows=[]
for w in windows():
    Ol=original_lines(w); M,m=w["patternsMaxRange"],w["patternsMinRange"]
    P={k:pxw(w[k],w) for k in ("open","close","high","low")}
    for q in w["patterns"]:
        if q["kind"]!=3 or q["bounces"]!=2: continue
        i=int(np.flatnonzero(np.floor(X)==q["x1"])[0])
        if i not in (21,22,23): continue
        ly=line_from(Ol[id(q)]); b=np.maximum(P["open"],P["close"]); g=-(b-ly); inner=-(np.minimum(P["open"],P["close"])-ly)
        if not (np.abs(g[184:189])<=1).any(): continue
        f=dict(S=q["strength"],e=g[i:187].max(),epos=i+int(np.argmax(g[i:187])),mean=g[i:].mean(),median=np.median(g[i:]),area_after=np.clip(g[187:],0,None).sum(),
               maxafter=g[187:].max(),y2=q["y2"],y1=q["y1"],slope=Ol[id(q)][2],close=-(P["close"][-1]-ly[-1]),lowwick=(-(P["low"]-ly))[i:].min(),
               inner_mean=inner[i:].mean(),bodysize=np.abs(P["open"]-P["close"])[i:].mean(),range_mean=np.abs(P["high"]-P["low"])[i:].mean(),
               pre_min=g[:i].min(),absret=np.abs(np.diff(P["close"])).mean(),absret_line=np.abs(np.diff(P["close"][i:])).mean(),rng_win=np.abs(P["high"]-P["low"]).mean(),pre_mean=g[:i].mean(),U=(M-m),ticker=w["ticker"])
        rows.append(f)

import itertools
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, LeaveOneOut
y=np.log([r["S"] for r in rows]); print("family n",len(y),"log S std %.3f"%y.std())
cands=["e","slope","close","mean","area_after","maxafter","bodysize","range_mean","absret","absret_line","rng_win","inner_mean","pre_mean"]
def f(k,r): return math.log(max(r[k],0.1)) if k in ("bodysize","range_mean","absret","absret_line","rng_win","e","area_after","maxafter","mean","inner_mean","pre_mean") else r[k]
import math
res=[]
for kk in itertools.combinations(cands,2):
    Xm=np.array([[f(k,r) for k in kk] for r in rows]); sc=cross_val_score(LinearRegression(),Xm,y,cv=LeaveOneOut(),scoring="neg_mean_squared_error").mean()
    res.append((1+sc/y.var(),kk))
for kk in cands:
    Xm=np.array([[f(kk,r)] for r in rows]); sc=cross_val_score(LinearRegression(),Xm,y,cv=LeaveOneOut(),scoring="neg_mean_squared_error").mean(); res.append((1+sc/y.var(),(kk,)))
res.sort(reverse=True)
for r in res[:10]: print("LOO R2 %.3f"%r[0], r[1])
