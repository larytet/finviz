import numpy as np, collections
from hz_common import windows, X, pxw
from pairs_common import identified_pairs
from rules import original_lines, line_from
def count(g,tol,gap):
    hit=np.flatnonzero(np.abs(g)<=tol); n=0; last=-999
    for b in hit:
        if b-last>gap: n+=1
        last=b
    return n
C=collections.Counter(); n=0; M=collections.Counter()
for w in windows():
    O=original_lines(w)
    for d in identified_pairs(w):
        p=d["p"]; i,j,s=d["i"],d["j"],d["body"]; sg=1 if d["top"] else -1; n+=1
        a=(s[j]-d["ya"])/(X[j]-X[i]); ly=d["ya"]+a*(X-X[i]); g=sg*(s-ly)[i:]
        g0=sg*(s-line_from(O[id(p)]))[i:]
        for tol in (6,8,10):
            C[f"exact line tol {tol}"]+=count(g,tol,8)==p["bounces"]
        C["orig line tol 8"]+=count(g0,8,8)==p["bounces"]
        # bounces counted only from j? from i? count pivots-on-line
        C["exact, touches only between i and j +1"]+=count(g[:j-i+1],8,8)+1==p["bounces"]
        M[(count(g,8,8),p["bounces"])]+=1
print(n); [print(f"  {k:40s} {v/n:.3f}") for k,v in C.items()]
print(sorted(M.items(),key=lambda t:-t[1])[:12])
