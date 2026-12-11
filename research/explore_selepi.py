import os, sys, math, pickle, numpy as np
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
import hz_common
from rules import X, pxw, order, nice_unit, same, original_lines
def epi(b):
    b=np.asarray(b,int); return int(((b[1:]==1)&(b[:-1]==0)).sum()+(b[0]==1)) if len(b) else 0
def comps(g,reps,anchor,v,a):
    ex=np.array([max(g[p:q+1].max(),1.0) for p,q in zip(reps[:-1],reps[1:])]); tail=max(g[reps[-1]:].max(),1.0); mg=max(g[anchor:].max(),1.0)
    return [len(reps),np.log(ex/v).sum(),math.log(tail/mg),abs(a),np.log1p(np.abs(g[np.array(reps)])).sum(),sum(math.log1p(min(fp._pivot_order(g,k),200)) for k in reps),(199-reps[-1])/60,g[-1]/v]
cache="/tmp/selcomp_epi.pkl"
if os.path.exists(cache): D=pickle.load(open(cache,"rb"))
else:
    hz_common.SETS=["1","2","3","4"]; D=[]
    for w in hz_common.windows():
        M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
        o,c=pxw(w["open"],w),pxw(w["close"],w); v=max(np.abs(np.diff(c)).mean(),1e-6)
        for kind in (2,3):
            f=[q for q in w["patterns"] if q["kind"]==kind]
            if not f: D.append(None); continue
            st=max(f,key=lambda q:q["strength"]); O=original_lines(w); x0,y0,b=O[id(st)]
            st={"x1":st["x1"],"y2":int(np.floor(y0+b*(600-x0)+1e-9))}
            top=kind==2; s=np.minimum(o,c) if top else np.maximum(o,c); sg=1 if top else -1; sf=np.floor(s)
            price=M-s*pp; ords=[order(sf,k,top) for k in range(200)]
            I=[k for k in range(200) if min(ords[k])>=fp.ANCHOR_MIN_ORDER]; J=[k for k in range(120,200) if min(ords[k])>=3 or (k>=197 and ords[k][0]>=3)]
            Xg=[];y=[]
            for i in I:
                for j in J:
                    if j-i<5: continue
                    flat=round(price[i]/(U/2))==round(price[j]/(U/2))
                    if flat: ly=np.full(200,(M-round(price[i]/(U/2))*U/2)/pp); a=0.0
                    else:
                        a=(sf[j]-sf[i])/(np.floor(X[j])-np.floor(X[i])); ly=sf[i]+a*(np.floor(X)-np.floor(X[i]))
                    g=sg*(s-ly); cb=int((g[i+1:j]<-10).sum()); ca=int((g[j+1:]<-10).sum())
                    idx=np.flatnonzero(np.abs(g[i:])<=8)+i; t=1+int((np.diff(idx)>8).sum()) if len(idx) else 0
                    reps=fp._bounce_bars(g,i,j); ok=len(reps)>=2
                    ls=fp._log_strength_of(g,reps,i,v,a) if ok else -5.0
                    cp=comps(g,reps,i,v,a) if ok else [len(reps),0,0,abs(a),0,0,0,g[-1]/v]
                    Xg.append([np.log1p(cb),np.log1p(ca),t,(600-X[i])/600,np.log1p(min(ords[i])),np.log1p(ords[i][0]),np.log1p(ords[j][1]),(199-j)/60,(j-i)/200,ls,float(ok)]+cp+[cb,ca,epi(g[i+1:j]<-10),epi(g[j+1:]<-10),float(np.clip(-g[i+1:j]-10,0,None).max() if j>i+1 else 0),float(np.clip(-g[j+1:]-10,0,None).max() if j<199 else 0)])
                    y.append(same(int(np.floor(X[i])),np.floor(ly[-1]),st))
            D.append((np.array(Xg),np.array(y)) if Xg else None)
    pickle.dump(D,open(cache,"wb"))
N=len([1 for d in D if d is not None or True]); D=[d for d in D if d is not None]; N=2511
def acc(W,cols): return sum(d[1][np.argmax(d[0][:,cols]@W)] for d in D)/N
W0=np.array(fp.PAIR_WEIGHTS,float); base=list(range(10))
W0=np.array(fp.PAIR_WEIGHTS,float)
print("base %.4f"%acc(W0,list(range(10))))
def srch(cols,W):
    best=acc(W,cols)
    for it in range(4):
        for k in range(len(W)):
            for step in (0.5,0.25,0.1,0.05):
                for sg in (1,-1):
                    W2=W.copy(); W2[k]+=sg*step*max(abs(W[k]),0.3); a=acc(W2,cols)
                    if a>best: best,W=a,W2
    return best,W
for D_ in [0]:
    for F,y in D: F[:,21]=np.log1p(F[:,21]); F[:,22]=np.log1p(F[:,22]); F[:,23]=np.log1p(F[:,23]); F[:,24]=np.log1p(F[:,24])
b,W=srch([21,22]+list(range(2,10)),W0.copy()); print("episodes instead of bar counts %.4f"%b,np.round(W,3).tolist(),flush=True)
b,W=srch(list(range(10))+[21,22],np.r_[W0,0,0]); print("bars + episodes %.4f"%b,np.round(W,3).tolist(),flush=True)
b,W=srch(list(range(10))+[23,24],np.r_[W0,0,0]); print("bars + max depth beyond %.4f"%b,np.round(W,3).tolist(),flush=True)
