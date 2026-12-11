import os, sys, numpy as np, collections, math
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
from pairs_common import identified_pairs_px
from rules import X, pxw, order
FX=np.floor(X)
W=np.array(fp.PAIR_WEIGHTS)
rows=[]; R=collections.Counter(); DS=[]
for w in windows():
    c=pxw(w["close"],w); v=max(np.abs(np.diff(c)).mean(),1e-6)
    for d in identified_pairs_px(w):
        if d["n_j"]!=1: continue
        i,jt,top=d["i"],d["j"],d["top"]; body=d["body"]; sf=np.floor(body); sg=1 if top else -1
        ords=[order(sf,k,top) for k in range(200)]
        J=[k for k in range(120,200) if (min(ords[k])>=3 or (k>=197 and ords[k][0]>=3)) and k-i>=5]
        if jt not in J: R["true j not candidate"]+=1; continue
        F=[];
        for j in J:
            a=(sf[j]-sf[i])/(FX[j]-FX[i]); ly=sf[i]+a*(FX-FX[i]); g=sg*(body-ly)
            cb=int((g[i+1:j]<-10).sum()); ca=int((g[j+1:]<-10).sum())
            idx=np.flatnonzero(np.abs(g[i:])<=8)+i; t=1+int((np.diff(idx)>8).sum()) if len(idx) else 0
            ls=fp._log_strength(g,i,j,v,a)
            f=[np.log1p(cb),np.log1p(ca),t,(600-X[i])/600,np.log1p(min(ords[i])),np.log1p(ords[i][0]),np.log1p(ords[j][1]),(199-j)/60,(j-i)/200,ls if ls is not None else -5.0]
            F.append(f+[min(ords[j]),ords[j][0],cb,ca,int((np.abs(g[i:])<=1.5).sum()),a*sg])
        F=np.array(F); sc=F[:,:10]@W; pick=J[int(np.argmax(sc))]
        R["n"]+=1; R["score picks true j"]+=pick==jt
        k=J.index(jt); kp=J.index(pick)
        DS.append((F,k))
        R["true j most recent cand"]+= jt==J[-1]
        R["true j = max min-order"]+= min(ords[jt])==max(min(ords[x]) for x in J)
        R["true j = max strength"]+= F[k,9]==F[:,9].max()
        R["true j = fewest crossings total, then strength"]+= kp is not None and k==min(range(len(J)),key=lambda q:(F[q,12]+F[q,13],-F[q,9]))
        R["true j: no crossing after"]+= F[k,13]==0
        R["true j: steepest/most extreme slope toward price (max sg*a)"]+= k==int(np.argmax(F[:,15]))
        R["true j: min sg*a"]+= k==int(np.argmin(F[:,15]))
        R["true j: hull (no body beyond after i)"]+= (F[k,12]+F[k,13])==0
for k,v in R.items(): print(f"{k:58s} {v}")

import pickle; pickle.dump(DS,open("/tmp/jchoice.pkl","wb"))
def acc(Wj,cols): return sum(int(np.argmax(F[:,cols]@Wj))==k for F,k in DS)
cols=list(range(16))
Wj=np.r_[W,np.zeros(6)]; best=acc(Wj,cols); print("start",best)
for it in range(5):
    for q in range(16):
        for step in (1,0.5,0.25,0.1):
            for sgn in (1,-1):
                W2=Wj.copy(); W2[q]+=sgn*step*max(abs(Wj[q]),0.3); a=acc(W2,cols)
                if a>best: best,Wj=a,W2
    print("round",it,best,flush=True)
print(np.round(Wj,3).tolist())
