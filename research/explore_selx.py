import os, sys, math, pickle, numpy as np
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
import hz_common
from rules import X, pxw, order, nice_unit, same
XN=["|slope|","lastgap/v","npiv","log mg","beyond10 depth/v","close touches 3px","log1p cross pre-anchor","y2 off canvas","flat","status","log1p oj left","touches 4px","pre-anchor touches 8px","log1p cb10","log1p ca10","bars i..j frac beyond 10"]
cache="/tmp/selx.pkl"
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
                    g=sg*(s-ly); cb=int((g[i+1:j]<-10).sum()); ca=int((g[j+1:]<-10).sum())
                    idx=np.flatnonzero(np.abs(g[i:])<=8)+i; t=1+int((np.diff(idx)>8).sum()) if len(idx) else 0
                    idx4=np.flatnonzero(np.abs(g[i:])<=4)+i; t4=1+int((np.diff(idx4)>8).sum()) if len(idx4) else 0
                    ls=fp._log_strength(g,i,j,v,a)
                    base=[np.log1p(cb),np.log1p(ca),t,(600-X[i])/600,np.log1p(min(ords[i])),np.log1p(ords[i][0]),np.log1p(ords[j][1]),(199-j)/60,(j-i)/200,ls if ls is not None else -5.0]
                    pv=fp._bounce_bars(g,i,j); y2=ly[-1]+a*(600-np.floor(X[-1]))
                    ex=[abs(a),g[-1]/v,len(pv),math.log(max(g[i:].max(),1)),np.clip(-g[i+1:j]-10,0,None).sum()/v,int((np.abs(g[i:])<=3).sum()),np.log1p((g[:i]<-10).sum()),float(y2<0 or y2>300),float(flat),fp.status_from_distance(g[-1]),np.log1p(ords[j][0]),t4,int((np.abs(g[:i])<=8).sum()),np.log1p(cb),np.log1p(ca),cb/max(j-i,1)]
                    Xg.append(base+ex); y.append(same(int(np.floor(X[i])),np.floor(ly[-1]),st))
            D.append((np.array(Xg),np.array(y)) if Xg else None)
    pickle.dump(D,open(cache,"wb"))
W0=np.array(fp.PAIR_WEIGHTS,float); N=len(D)
D=[d for d in D if d is not None]
def acc(W,cols): return sum(d[1][np.argmax(d[0][:,cols]@W)] for d in D)/N
cols=list(range(10)); print("base %.4f"%acc(W0,cols))
diff=[]
for F,y in D:
    if not y.any(): continue
    sc=F[:,cols]@W0; k=np.argmax(sc)
    if y[k]: continue
    t=np.flatnonzero(y)[np.argmax(sc[y])]; diff.append(F[t]-F[k])
diff=np.array(diff)[:,10:]; print("misses with true candidate",len(diff))
for n,col in zip(XN,diff.T): print(f"{n:24s} mean diff {col.mean():+.3f} true>ours {np.mean(col>0):.2f} equal {np.mean(col==0):.2f}")
for e in range(len(XN)):
    c2=cols+[10+e]; best=0;bw=0
    sd=np.std(np.concatenate([d[0][:,10+e] for d in D[:300]]))+1e-9
    for wv in (-2,-1,-0.5,-0.25,-0.1,0.1,0.25,0.5,1,2):
        a=acc(np.r_[W0,wv/sd],c2)
        if a>best: best,bw=a,wv
    print(f"+ {XN[e]:24s} {best:.4f} (w {bw}/sd)",flush=True)
