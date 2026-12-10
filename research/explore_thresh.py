import numpy as np, collections
from hz_common import windows
S1=[]; S2a=[]; S2b=[]; ratio=[]; tot=collections.Counter(); K1=[]
for w in windows():
    n23=0
    for kind in (2,3):
        Lk=sorted([p["strength"] for p in w["patterns"] if p["kind"]==kind],reverse=True)
        n23+=len(Lk)
        if len(Lk)==1: S1.append(Lk[0])
        if len(Lk)==2: S2a.append(Lk[0]); S2b.append(Lk[1]); ratio.append(Lk[1]/Lk[0])
    tot[n23]+=1
    K1+= [p["strength"] for p in w["patterns"] if p["kind"]==1]
q=[0,1,5,25,50,75,95,100]
print("single:",np.percentile(S1,q).round(0)); print("pair strongest:",np.percentile(S2a,q).round(0)); print("pair weaker:",np.percentile(S2b,q).round(0))
print("ratio weaker/stronger:",np.percentile(ratio,q).round(3)); print("total kind 2+3 lines per window:",sorted(tot.items())); print("kind1:",np.percentile(K1,q).round(0))
