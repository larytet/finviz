import numpy as np, collections
from hz_common import windows, X
from pairs_common import identified_pairs
def count(g,tol=8,gap=8):
    hit=np.flatnonzero(np.abs(g)<=tol); n=0; last=-999
    for b in hit:
        if b-last>gap: n+=1
        last=b
    return n
C=collections.Counter(); n=0
for w in windows():
    for d in identified_pairs(w):
        p=d["p"]; i,j,s=d["i"],d["j"],d["body"]; sg=1 if d["top"] else -1; n+=1
        a=(s[j]-d["ya"])/(X[j]-X[i]); ly=d["ya"]+a*(X-X[i]); g=sg*(s-ly); b=p["bounces"]
        C["from i"]+=count(g[i:])==b
        for back in (5,10,20,50,200):
            C[f"from i-{back}"]+=count(g[max(0,i-back):])==b
        C["from i, only bars on correct side or within 1px"]+=count(np.where(g>=-1,g,99)[i:])==b
        C["i..j only (+0)"]+=count(g[i:j+1])==b
        C["from i, tol 8, counted until bar 198"]+=count(g[i:199])==b
print(n); [print(f"  {k:50s} {v/n:.3f}") for k,v in C.items()]
