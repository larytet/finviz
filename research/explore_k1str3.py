import numpy as np
from hz_common import windows, X, pxw
rows=[]; ys=[]
for w in windows():
    K1=[p for p in w["patterns"] if p["kind"]==1]
    if not K1: continue
    y=K1[0]["y1"]+0.5; O,C=pxw(w["open"],w),pxw(w["close"],w); top=np.minimum(O,C); bot=np.maximum(O,C)
    for tol in (4,8):
        d=np.minimum(np.abs(top-y),np.abs(bot-y)); d[(top<=y)&(bot>=y)]=0
        hit=np.flatnonzero(d<=tol); cl=[]; last=-99
        for b in hit:
            if b-last>8: cl.append([b])
            else: cl[-1].append(b)
            last=b
        reps=[min(c,key=lambda b:d[b]) for c in cl]
        if len(reps)>=2:
            dd=np.diff(X[reps]); ex=[d[a:b+1].max() for a,b in zip(reps[:-1],reps[1:])]
            f=[1,len(reps),np.log(dd).sum(),np.log1p(np.array(ex)).sum(),np.log(600-X[reps[0]])]
        else: f=[1,len(reps),0,0,np.log(600)]
        if tol==8: F8=f
        else: F4=f
    rows.append(F8+F4[1:]); ys.append(np.log(K1[0]["strength"]))
A=np.array(rows); y=np.array(ys)
def cv(Z):
    f=np.arange(len(y))%5; pr=np.zeros_like(y)
    for k in range(5):
        tr=f!=k; b=np.linalg.lstsq(Z[tr],y[tr],rcond=None)[0]; pr[~tr]=Z[~tr]@b
    return 1-np.mean((y-pr)**2)/np.var(y)
print("n",len(y),"tol8 line features CV R2",round(cv(A[:,:5]),3),"tol4",round(cv(np.c_[A[:,0],A[:,5:]]),3),"both",round(cv(A),3))
