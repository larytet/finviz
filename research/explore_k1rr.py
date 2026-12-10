import numpy as np, math
import hz_common
from hz_common import windows
from rules import X, pxw
from sklearn.linear_model import LinearRegression
from scipy.stats import spearmanr
def feats(w,y):
    P={k:pxw(w[k],w) for k in ("open","close")}; top=np.minimum(P["open"],P["close"]); bot=np.maximum(P["open"],P["close"])
    v=np.abs(np.diff(P["close"])).mean()
    above=bot<=y   # body entirely above level (price higher): level acts as support
    below=top>=y
    strad=~above&~below
    sup_t=above&(y-bot<=8); res_t=below&(top-y<=8)
    # runs: count role segments
    side=np.where(above,1,np.where(below,-1,0)); nz=side[side!=0]; switches=int((np.diff(nz)!=0).sum()) if len(nz)>1 else 0
    return dict(sup=int(sup_t.sum()),res=int(res_t.sum()),strad=int(strad.sum()),switch=switches,near=int((sup_t|res_t).sum()),
                sup_v=int((above&(y-bot<=v)).sum()),res_v=int((below&(top-y<=v)).sum()),tight=float(np.exp(-np.minimum(np.abs(y-bot),np.abs(top-y))[~strad]/3).sum()))
def build(sets):
    hz_common.SETS=sets; R=[];Y=[]
    for w in windows():
        k1=[p for p in w["patterns"] if p["kind"]==1]
        if not k1: continue
        R.append(feats(w,k1[0]["y1"]+0.5)); Y.append(math.log(k1[0]["strength"]))
    return R,np.array(Y)
tr,ya=build(["1","2","3"]); te,yb=build(["5"])
for k in tr[0]: print(f"{k:7s} spearman {spearmanr([r[k] for r in tr],ya).correlation:+.3f}")
keys=list(tr[0]); tf=lambda r:[math.log1p(r[k]) for k in keys]
A=np.array([tf(r) for r in tr]); B=np.array([tf(r) for r in te]); m=LinearRegression().fit(A,ya)
print("linear log1p all: train %.3f fresh %.3f"%(m.score(A,ya),m.score(B,yb)), dict(zip(keys,np.round(m.coef_,2))))
