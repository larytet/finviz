import numpy as np, collections
from hz_common import windows, X
from rules import order
from pairs_common import identified_pairs
C=collections.Counter(); n=0; E=collections.Counter(); ne=0
def pick_i(s,top,j,o,tol,mx,minA=10):
    sg=1 if top else -1
    for i in range(0,j-4):
        if min(o[i])<minA: continue
        a=(s[j]-s[i])/(X[j]-X[i]); ly=s[i]+a*(X-X[i]); g=sg*(s-ly)
        if int((g[i+1:j]<-tol).sum())<=mx: return i
    return None
for w in windows():
    P=identified_pairs(w)
    for top in (True,False):
        D=[d for d in P if d["top"]==top]
        if not D: continue
        s=D[0]["body"]; o=[order(s,k,top) for k in range(200)]; T={(d["i"],d["j"]) for d in D}
        ne+=1
        for d in D:
            n+=1
            for tol in (1,2,3,4,5,8):
                for mx in (0,1,2,3,4,6):
                    C[(tol,mx)]+=pick_i(s,top,d["j"],o,tol,mx)==d["i"]
        # end to end: j rule then i rule
        for L,K in ((15,5),(15,8)):
            c=[k for k in range(199,-1,-1) if o[k][0]>=L and o[k][1]>=K]
            if not c: continue
            for tol,mx in ((3,2),(2,2),(3,3),(5,2)):
                i=pick_i(s,top,c[0],o,tol,mx); E[(L,K,tol,mx)]+=(i,c[0]) in T
print("i given true j:")
for k,v in sorted(C.items(),key=lambda t:-t[1])[:8]: print(f"  tol {k[0]} px, max {k[1]} crossings: {v/n:.3f}")
print("end to end (identified window-sides", ne,"):")
for k,v in sorted(E.items(),key=lambda t:-t[1]): print(f"  j: L{k[0]} K{k[1]}; i: tol {k[2]} max {k[3]}: {v/ne:.3f}")
