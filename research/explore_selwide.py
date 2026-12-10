import os, sys, math, pickle, numpy as np
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
import hz_common
from rules import X, pxw, order, nice_unit, same, original_lines
def comps(g,reps,anchor,v,a):
    ex=np.array([max(g[p:q+1].max(),1.0) for p,q in zip(reps[:-1],reps[1:])]); tail=max(g[reps[-1]:].max(),1.0); mg=max(g[anchor:].max(),1.0)
    return [len(reps),np.log(ex/v).sum(),math.log(tail/mg),abs(a),np.log1p(np.abs(g[np.array(reps)])).sum(),sum(math.log1p(min(fp._pivot_order(g,k),200)) for k in reps),(199-reps[-1])/60,g[-1]/v]
cache="/tmp/selcomp_wide.pkl"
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
            I=[k for k in range(200) if min(ords[k])>=4]; J=[k for k in range(120,200) if min(ords[k])>=1 or (k>=197 and ords[k][0]>=1)]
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
                    Xg.append([np.log1p(cb),np.log1p(ca),t,(600-X[i])/600,np.log1p(min(ords[i])),np.log1p(ords[i][0]),np.log1p(ords[j][1]),(199-j)/60,(j-i)/200,ls,float(ok)]+cp+[cb,ca,min(ords[i]),min(ords[j]),ords[j][0],j])
                    y.append(same(int(np.floor(X[i])),np.floor(ly[-1]),st))
            D.append((np.array(Xg),np.array(y)) if Xg else None)
    pickle.dump(D,open(cache,"wb"))
N=len([1 for d in D if d is not None or True]); D=[d for d in D if d is not None]; N=2511
def acc(W,cols): return sum(d[1][np.argmax(d[0][:,cols]@W)] for d in D)/N
W0=np.array(fp.PAIR_WEIGHTS,float); base=list(range(10))
W0=np.array(fp.PAIR_WEIGHTS,float)
for ai,jo in ((7,3),(6,3),(5,3),(7,2),(7,1),(6,2)):
    DD=[]
    for F,y in D:
        jj=F[:,-1]; ok=(F[:,-4]>=ai)&((F[:,-3]>=jo)|((jj>=197)&(F[:,-2]>=jo)))
        if ok.any(): DD.append((F[ok],y[ok]))
    def acc2(W): return sum(y[np.argmax(F[:,:10]@W)] for F,y in DD)/N
    best=acc2(W0); W=W0.copy()
    for it in range(4):
        for k in range(10):
            for step in (0.5,0.25,0.1,0.05):
                for sg in (1,-1):
                    W2=W.copy(); W2[k]+=sg*step*max(abs(W[k]),0.3); a=acc2(W2)
                    if a>best: best,W=a,W2
    print("anchor >=",ai,"j >=",jo,"coverage %.4f"%(sum(y.any() for F,y in DD)/N),"start %.4f"%acc2(W0),"refit %.4f"%best,np.round(W,3).tolist(),flush=True)
