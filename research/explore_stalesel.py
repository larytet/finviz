import numpy as np, collections
from hz_common import windows
from rules import X, pxw, order, W101
from pairs_common import identified_pairs_px
def best_pair(s,top,E,minA=10,minJ=3,W=W101):
    s=s[:E+1]; n=len(s); sg=1 if top else -1; o=[order(s,k,top) for k in range(n)]
    I=[k for k in range(n) if min(o[k])>=minA]; J=[k for k in range(n-60,n) if min(o[k])>=minJ or (k>=n-minJ and o[k][0]>=minJ)]
    best=None
    for i in I:
        for j in J:
            if j-i<5: continue
            a=(s[j]-s[i])/(X[j]-X[i]); ly=s[i]+a*(X[:n]-X[i]); g=sg*(s-ly)
            cb=int((g[i+1:j]<-3).sum()); ca=int((g[j+1:]<-3).sum())
            idx=np.flatnonzero(np.abs(g[i:])<=8)+i; t=1+int((np.diff(idx)>8).sum()) if len(idx) else 0
            sc=(W[0]*np.log1p(cb)+W[1]*np.log1p(ca)+W[2]*t+W[3]*(X[n-1]-X[i])/600+W[4]*np.log1p(min(o[i]))+W[5]*np.log1p(o[i][0])
                +W[6]*np.log1p(o[j][1])+W[7]*(n-1-j)/60+W[8]*(j-i)/200)
            if best is None or sc>best[0]: best=(sc,i,j)
    return best
C=collections.Counter()
for w in windows():
    for d in identified_pairs_px(w):
        C["n"]+=1
        for k in (0,1,2,3,5,10):
            b=best_pair(d["body"],d["top"],199-k)
            if b and b[1]==d["i"] and b[2]==d["j"]: C[k]+=1
print({k:(round(v/C["n"],3) if k!="n" else v) for k,v in C.items()})
