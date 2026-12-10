import collections, numpy as np
from hz_common import windows, X, pxw
from rules import order
from pairs_common import identified_pairs
def order_tol(s,i,top,t):
    sg=1 if top else -1; v=sg*s  # smaller = more extreme for top (pixel)
    l=0
    for k in range(i-1,-1,-1):
        if v[k]<v[i]-t: break
        l+=1
    r=0
    for k in range(i+1,len(s)):
        if v[k]<v[i]-t: break
        r+=1
    return l,r
C=collections.Counter(); n=0
for w in windows():
    Cl=pxw(w["close"],w); Op=pxw(w["open"],w)
    for d in identified_pairs(w):
        n+=1; i,top,s=d["i"],d["top"],d["body"]
        for t in (0,0.5,1,2,3,5):
            C[f"body tol {t}px: min order>=10"]+=min(order_tol(s,i,top,t))>=10
        C["close series order>=10"]+=min(order(Cl,i,top))>=10
        C["anchor-src series order>=10"]+=min(order(Op if d["a_src"]=="open" else Cl,i,top))>=10
        C["body or close >=10"]+=min(order(s,i,top))>=10 or min(order(Cl,i,top))>=10
print(n)
for k,v in C.items(): print(f"  {k:36s} {v/n:.3f}")
