import os, sys, math, numpy as np
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows, pxw
from scipy.stats import spearmanr
X=fp.X
def side(gap,v):
    near=np.flatnonzero(np.abs(gap)<=7)
    if not len(near): return [0,0,0,0,0,0]
    first=int(near[0]); reps=fp._bounce_bars(gap,first,-1)
    if len(reps)<2: return [len(reps),0,0,0,0,0]
    ex=np.array([max(gap[a:b+1].max(),1.0) for a,b in zip(reps[:-1],reps[1:])]); t=max(gap[reps[-1]:].max(),1.0); m=max(gap[first:].max(),1.0)
    return [len(reps),np.log(ex/v).sum(),math.log(t/m),np.log1p(np.abs(gap[np.array(reps)])).sum(),(199-reps[-1])/60,1.0]
R=[];Y=[];S=[]
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    yl=k1[0]["y1"]+0.5; o,c=pxw(w["open"],w),pxw(w["close"],w); v=max(np.abs(np.diff(c)).mean(),1e-6)
    top=np.minimum(o,c); bot=np.maximum(o,c)
    d=np.where((top<=yl)&(bot>=yl),0.0,np.minimum(np.abs(top-yl),np.abs(bot-yl)))
    straddle=int(((top<=yl)&(bot>=yl)).sum())
    f=side(top-yl,v)+side(yl-bot,v)+[straddle, int((d<=5).sum()), int((d<=10).sum()), abs(c[-1]-yl)/v, math.log(v), yl/300]
    R.append(f); Y.append(math.log(k1[0]["strength"])); S.append(w.get("_set",""))
R=np.array(R,float); Y=np.array(Y)
A=np.c_[np.ones(len(Y)),R]; c,*_=np.linalg.lstsq(A,Y,rcond=None); r=Y-A@c
print("kind 1 windows",len(Y),"linear in-sample R2 %.4f"%(1-r.var()/Y.var()))
idx=np.random.default_rng(0).permutation(len(Y)); h=len(Y)//2
c2,*_=np.linalg.lstsq(A[idx[:h]],Y[idx[:h]],rcond=None); rr=Y[idx[h:]]-A[idx[h:]]@c2; print("half split R2 %.4f"%(1-rr.var()/Y[idx[h:]].var()))
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_score
print("GBM CV R2 %.4f"%cross_val_score(HistGradientBoostingRegressor(max_iter=200,learning_rate=0.05),R,Y,cv=5,scoring="r2").mean())
