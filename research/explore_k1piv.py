import os, sys, math, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows, pxw
from scipy.stats import spearmanr
X=fp.X; C=fp.STRENGTH_COEF
def side(gap,first,v):
    reps=fp._bounce_bars(gap,first,-1)
    if len(reps)<2: return len(reps),np.nan
    sp=np.diff(X[np.array(reps)]); ex=np.array([max(gap[a:b+1].max(),1.0) for a,b in zip(reps[:-1],reps[1:])]); t=max(gap[reps[-1]:].max(),1.0)
    return len(reps), C[0]+C[1]*len(reps)+np.log(ex/v).sum()+0.5*np.log(sp).sum()+C[2]*math.log(600-X[first])+C[4]*math.log(t)+C[5]*math.log(v)
R=[]
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    y=k1[0]["y1"]+0.5; o,c=pxw(w["open"],w),pxw(w["close"],w); v=max(np.abs(np.diff(c)).mean(),1e-6)
    top=np.minimum(o,c); bot=np.maximum(o,c)
    gr=top-y      # resistance from below: bars below the level have top > y (px), gap>0
    gs=y-bot      # support from above
    feats=[]
    for g in (gr,gs):
        near=np.flatnonzero(np.abs(g)<=7)
        first=int(near[0]) if len(near) else 0
        feats+=list(side(g,first,v))
    nr,lr_,ns,ls_=feats
    R.append((math.log(k1[0]["strength"]),nr,ns,lr_,ls_,np.nanmax([lr_,ls_]) if not (np.isnan(lr_) and np.isnan(ls_)) else np.nan, np.nansum([np.exp(lr_),np.exp(ls_)])))
R=np.array(R,float); y=R[:,0]
for k,nm in enumerate(["n res","n sup","logS res","logS sup","max logS","sum S"],1):
    m=~np.isnan(R[:,k]); x=R[m,k] if nm!="sum S" else np.log(R[m,k]+1e-9)
    print(f"{nm:10s} n {m.sum():4d} spearman {spearmanr(x,y[m])[0]:+.3f}")
print("n total",len(y), "spearman n_res+n_sup %+.3f"%spearmanr(R[:,1]+R[:,2],y)[0])
m=~np.isnan(R[:,3])&~np.isnan(R[:,4]); print("product (both sides) n",m.sum(),"spearman %+.3f"%spearmanr(R[m,3]+R[m,4],y[m])[0])
# combined two-sided distance sequence
R2=[]
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    yl=k1[0]["y1"]+0.5; o,c=pxw(w["open"],w),pxw(w["close"],w); v=max(np.abs(np.diff(c)).mean(),1e-6)
    top=np.minimum(o,c); bot=np.maximum(o,c)
    d=np.where((top<=yl)&(bot>=yl),0.0,np.minimum(np.abs(top-yl),np.abs(bot-yl)))
    out=[math.log(k1[0]["strength"])]
    for tol in (5,7,10):
        reps=[k for k in range(200) if d[k]<=tol and (k==0 or all(d[k-q]>=d[k] for q in range(1,min(3,k)+1))) and all(d[k+q]>=d[k] for q in range(1,min(3,199-k)+1))]
        mg=[]
        for k in reps:
            if not mg or (k-mg[-1]>10 and d[mg[-1]:k+1].max()>=15): mg.append(k)
        if len(mg)>=2:
            sp=np.diff(X[np.array(mg)]); ex=np.array([max(d[a:b+1].max(),1.0) for a,b in zip(mg[:-1],mg[1:])])
            out+=[len(mg), np.log(ex/v).sum()+0.5*np.log(sp).sum()+C[1]*len(mg)]
        else: out+=[len(mg),np.nan]
    R2.append(out)
R2=np.array(R2,float); y2=R2[:,0]
for k,nm in ((1,"n tol5"),(2,"logS tol5"),(3,"n tol7"),(4,"logS tol7"),(5,"n tol10"),(6,"logS tol10")):
    m=~np.isnan(R2[:,k]); print(f"two-sided {nm:10s} n {m.sum():4d} spearman {spearmanr(R2[m,k],y2[m])[0]:+.3f}")
