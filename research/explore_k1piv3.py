import os, sys, math, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows, pxw
X=fp.X; C=fp.STRENGTH_COEF
def side(gap,v):
    near=np.flatnonzero(np.abs(gap)<=7)
    if not len(near): return -30.0
    first=int(near[0]); reps=fp._bounce_bars(gap,first,-1)
    if len(reps)<2: return -30.0
    sp=np.diff(X[np.array(reps)]); ex=np.array([max(gap[a:b+1].max(),1.0) for a,b in zip(reps[:-1],reps[1:])]); t=max(gap[reps[-1]:].max(),1.0)
    return C[0]+C[1]*len(reps)+np.log(ex/v).sum()+0.5*np.log(sp).sum()+C[2]*math.log(600-X[first])+C[4]*math.log(t)+C[5]*math.log(v)
hits=collections.Counter(); n=0; ranks=[]
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    yt=k1[0]["y1"]; o,c=pxw(w["open"],w),pxw(w["close"],w); v=max(np.abs(np.diff(c)).mean(),1e-6)
    h=np.array(w["high"][-200:]); l=np.array(w["low"][-200:])
    lr,hr=w["patternsMinRange"],w["patternsMaxRange"]; U=fp.nice_unit(h.max(),l.min()); ppp=300/(hr-lr)
    ms=np.arange(math.ceil(lr/(U/2)), math.floor(hr/(U/2))+1); rows=np.floor((hr-ms*U/2)*ppp+1e-9)
    if yt not in rows: continue
    n+=1; top=np.minimum(o,c); bot=np.maximum(o,c)
    S=[]
    for r in rows:
        yl=r+0.5; a=side(top-yl,v); b=side(yl-bot,v); S.append((np.logaddexp(a,b),max(a,b)))
    S=np.array(S); ti=list(rows).index(yt)
    tops,bots=np.maximum(np.array(w["open"][-200:]),np.array(w["close"][-200:])),np.minimum(np.array(w["open"][-200:]),np.array(w["close"][-200:]))
    votes=np.zeros(len(rows))
    for k in range(200):
        for val,tp in ((tops[k],True),(bots[k],False)):
            if min(fp.extremity(-tops if tp else bots,k,True))>=15:
                m=round(val/(U/2)); idx=np.flatnonzero(ms==m)
                if len(idx): votes[idx[0]]+=1
    dist=np.abs(ms*U/2-np.array(w["close"])[-1])*ppp
    for lam in (0.5,0.7,1.0,1.5,2.0,3.0,5.0):
        sc=votes+lam*np.maximum(S[:,0],-30)-1e-6*dist
        hits[("votes+",lam)]+=np.argmax(sc)==ti
    for k,nm in ((0,"sum"),(1,"max")):
        hits[nm]+=np.argmax(S[:,k])==ti
    ranks.append(1+np.sum(S[:,0]>S[ti,0]))
print("on-grid kind 1 windows",n,{k:round(v/n,3) for k,v in hits.items()},"median rank (sum)",np.median(ranks))
