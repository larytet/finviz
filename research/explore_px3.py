import numpy as np, collections, sys
from scipy.optimize import minimize
from hz_common import windows, X
from rules import order, pxw
from pairs_common import identified_pairs, identified_pairs_px
minA,minJ,recent,FLOOR=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); EXTRA=int(sys.argv[5]) if len(sys.argv)>5 else 0
WK=[None]; TOP=[None,None]
def wickf(i,j):
    s=TOP[1]; top=TOP[0]; sg=1 if top else -1; a=(s[j]-s[i])/(X[j]-X[i]); ly=s[i]+a*(X-X[i]); gw=sg*(WK[0]-ly)
    return [np.log1p(int((gw[i+1:j]<-3).sum())),np.log1p(int((gw[j+1:]<-3).sum())),np.log1p(int((gw[i+1:j]<-8).sum()))]
def extra(g,i,j,o):
    if not EXTRA: return []
    if EXTRA==2:
        sg=1 if TOP[0] else -1; a=(g[i]); gw=sg*(WK[0]-(TOP[1]-sg*g*0))  # placeholder
        return wickf(i,j)
    out=[]
    for K in (3,5,10):
        pv=np.array([k for k in range(i+1,200) if k!=j and min(o[k])>=K],int)
        for t in (3,6):
            out.append(np.log1p(int((np.abs(g[pv])<=t).sum())) if len(pv) else 0.0)
        out.append(np.log1p(int((g[pv]<-3).sum())) if len(pv) else 0.0)
    pvb=np.array([k for k in range(0,i) if min(o[k])>=5],int)
    out.append(np.log1p(int((g[pvb]<-3).sum())) if len(pvb) else 0.0)
    return out
def fx(s,top,i,j,o):
    sg=1 if top else -1; a=(np.floor(s[j])-np.floor(s[i]))/(np.floor(X[j])-np.floor(X[i])) if FLOOR else (s[j]-s[i])/(X[j]-X[i]); ly=(np.floor(s[i])+a*(X-np.floor(X[i]))) if FLOOR else s[i]+a*(X-X[i]); g=sg*(s-ly)
    cb=int((g[i+1:j]<-3).sum()); ca=int((g[j+1:]<-3).sum())
    idx=np.flatnonzero(np.abs(g[i:])<=8)+i; t=1+int((np.diff(idx)>8).sum()) if len(idx) else 0
    return [np.log1p(cb),np.log1p(ca),t,(600-X[i])/600,np.log1p(min(o[i])),np.log1p(o[i][0]),np.log1p(o[j][1]),(199-j)/60,(j-i)/200,np.log1p(o[i][1]),np.log1p(o[j][0]),abs(a),float(min(o[i])>=10),float(min(o[j])>=3)]+extra(g,i,j,o)
def build(sets):
    import hz_common; hz_common.SETS=sets
    data=[]; tot=0
    for w in windows():
        P=identified_pairs_px(w) if FLOOR else identified_pairs(w)
        for top in (True,False):
            T=[(d["i"],d["j"]) for d in P if d["top"]==top]
            if not T: continue
            tot+=1; s=[d for d in P if d["top"]==top][0]["body"]; WK[0]=pxw(w['high'] if top else w['low'],w); TOP[0]=top; TOP[1]=s; o=[order(np.floor(s) if FLOOR else s,k,top) for k in range(200)]
            I=[k for k in range(200) if min(o[k])>=minA]; J=[k for k in range(200-recent,200) if min(o[k])>=minJ or (k>=200-minJ and o[k][0]>=minJ)]
            K=[(i,j) for i in I for j in J if j-i>=5]
            y=np.array([k in T for k in K])
            if y.any(): data.append((np.array([fx(s,top,i,j,o) for i,j in K]),y))
    return data,tot
def nll(b,D):
    t=0
    for Xg,y in D: z=Xg@b; mx=z.max(); t-=np.log(np.exp(z[y]-mx).sum())-np.log(np.exp(z-mx).sum())
    return t+0.01*b@b
data,tot=build(["1","2","3"]); test,ttot=build(["4"]); nf=data[0][0].shape[1]
b=minimize(nll,np.zeros(nf),args=(data,),method="L-BFGS-B").x
h=sum(y[np.argmax(Xg@b)] for Xg,y in test)
print(f"EXTRA {EXTRA}: train {len(data)}/{tot}; set 4 conditional {h/len(test):.3f} ({h}/{len(test)}), end-to-end {h/ttot:.3f}"); print("weights",np.round(b,3).tolist())
