import os, sys, math, pickle, numpy as np
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
import hz_common
from rules import X, pxw, order, nice_unit, half_grid_index, same
cache="/tmp/sel216.pkl"
if os.path.exists(cache): D=pickle.load(open(cache,"rb"))
else:
    hz_common.SETS=["1","2","3","4"]; D=[]
    for w in hz_common.windows():
        M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
        o,c=pxw(w["open"],w),pxw(w["close"],w); v=max(np.abs(np.diff(c)).mean(),1e-6)
        for kind in (2,3):
            f=[q for q in w["patterns"] if q["kind"]==kind]
            if not f: continue
            st=max(f,key=lambda q:q["strength"])
            top=kind==2; s=np.minimum(o,c) if top else np.maximum(o,c); sg=1 if top else -1; sf=np.floor(s)
            price=M-s*pp; ords=[order(sf,k,top) for k in range(200)]
            I=[k for k in range(200) if min(ords[k])>=fp.ANCHOR_MIN_ORDER]; J=[k for k in range(140,200) if min(ords[k])>=3 or (k>=197 and ords[k][0]>=3)]
            Xg=[];y=[]
            for i in I:
                for j in J:
                    if j-i<5: continue
                    flat=round(price[i]/(U/2))==round(price[j]/(U/2))
                    if flat: ly=np.full(200,(M-round(price[i]/(U/2))*U/2)/pp); a=0.0
                    else:
                        a=(sf[j]-sf[i])/(np.floor(X[j])-np.floor(X[i])); ly=sf[i]+a*(np.floor(X)-np.floor(X[i]))
                    g=sg*(s-ly); cb=int((g[i+1:j]<-3).sum()); ca=int((g[j+1:]<-3).sum())
                    idx=np.flatnonzero(np.abs(g[i:])<=8)+i; t=1+int((np.diff(idx)>8).sum()) if len(idx) else 0
                    ls=fp._log_strength(g,i,j,v,a)
                    Xg.append([np.log1p(cb),np.log1p(ca),t,(600-X[i])/600,np.log1p(min(ords[i])),np.log1p(ords[i][0]),np.log1p(ords[j][1]),(199-j)/60,(j-i)/200,ls if ls is not None else -5.0])
                    y.append(same(int(np.floor(X[i])),np.floor(ly[-1]),st))
            D.append((np.array(Xg),np.array(y)) if Xg else None)
    pickle.dump(D,open(cache,"wb"))
def acc(W): return np.mean([d is not None and d[1][np.argmax(d[0]@W)] for d in D])
W=np.array(fp.PAIR_WEIGHTS,float); best=acc(W); print("has true %.4f"%np.mean([d is not None and d[1].any() for d in D]),"current %.4f"%best,flush=True)
for it in range(8):
    imp=False
    for k in range(len(W)):
        for step in (0.5,0.25,0.1,0.05):
            for sg in (1,-1):
                W2=W.copy(); W2[k]+=sg*step*max(abs(W[k]),0.3); a=acc(W2)
                if a>best: best,W,imp=a,W2,True
    print("iter",it,"%.4f"%best,np.round(W,3).tolist(),flush=True)
    if not imp: break
