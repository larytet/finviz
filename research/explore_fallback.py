import numpy as np, collections, itertools
from hz_common import windows, X
from rules import order
from pairs_common import identified_pairs
exec(open("explore_two9.py").read().split("C=collections.Counter()")[0])
W=[]
for w in windows():
    P=identified_pairs(w)
    for top in (True,False):
        D=[d for d in P if d["top"]==top]
        if not D: continue
        s,_,sg,o=setup(w,2 if top else 3); W.append((s,sg,o,{(d["i"],d["j"]) for d in D}))
print("window-sides",len(W))
R=collections.Counter()
for s,sg,o,T in W:
    for Lm,K in ((5,3),(10,4),(15,4),(15,8)):
        J=[k for k in range(199,139,-1) if o[k][0]>=Lm and o[k][1]>=K]
        lines=[]
        for j in J:
            i=first_i(s,sg,o,j)
            if i is None: continue
            ly=ok(s,sg,i,j)[1]; g=sg*(s-ly); ca=int((g[j+1:]<-5).sum()); lines.append((i,j,ca,j-i,abs((ly[-1]-ly[0])/600)))
        for camax,mlen in itertools.product((0,1,2,4,99),(10,20,40,60)):
            pick=next(((i,j) for i,j,ca,ln,sl in lines if ca<=camax and ln>=mlen),None)
            R[(Lm,K,camax,mlen)]+=pick in T
for k,v in sorted(R.items(),key=lambda t:-t[1])[:12]: print(f"  j L{k[0]} K{k[1]}, crossings after j <= {k[2]}, j-i >= {k[3]}: {v/len(W):.3f}")
