import numpy as np, collections
from hz_common import windows
from rules import X, gaps_for, original_lines, line_from
from pairs_common import identified_pairs_px
L=[]
for w in windows():
    Ol=original_lines(w)
    for d in identified_pairs_px(w):
        p=d["p"]; sg=1 if d["top"] else -1; i,j=d["i"],d["j"]; b=d["body"]
        ge=sg*(b-line_from(Ol[id(p)]))
        lyp=np.floor(b[i])+(np.floor(b[j])-np.floor(b[i]))/(np.floor(X[j])-np.floor(X[i]))*(np.floor(X)-np.floor(X[i]))
        gp=sg*(np.floor(b)-lyp); gr=sg*(np.floor(b)-np.floor(lyp))
        L.append((p["bounces"],i,ge,gp,gr))
print("lines",len(L))
res={}
for nm,k in (("exact",2),):
    for tol in (6,7,8,9,10):
        for gap in (2,3,4,5,6,8,10,12):
            for skip in (0,2,3,5):
                ok=sum(len(gaps_for(x[k][:200-skip] if skip else x[k],x[1],tol,gap))==x[0] for x in L)
                res[(nm,tol,gap,skip)]=ok/len(L)
for nm in ("exact",):
    best=max((v,k) for k,v in res.items() if k[0]==nm); print(nm,"best %.3f"%best[0],best[1], " tol9 gap8 skip3: %.3f"%res[(nm,9,8,3)])
for k,v in sorted(res.items(),key=lambda kv:-kv[1])[:8]: print(k,"%.3f"%v)
