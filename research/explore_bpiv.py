import numpy as np, itertools
from hz_common import windows, pxw
from rules import X, gaps_for
from pairs_common import identified_pairs_px
L=[]
for w in windows():
    for d in identified_pairs_px(w):
        p=d["p"]; top=d["top"]; sg=1 if top else -1; i,j=d["i"],d["j"]; b=np.floor(d["body"])
        ly=b[i]+(b[j]-b[i])/(np.floor(X[j])-np.floor(X[i]))*(np.floor(X)-np.floor(X[i]))
        g=sg*(b-ly)
        # order relative to the line (detrended): extreme toward the line = min g
        L.append((p["bounces"],i,g))
def order_min(g,k):
    n=len(g); l=0
    while k-l-1>=0 and g[k-l-1]>=g[k]: l+=1
    r=0
    while k+r+1<n and g[k+r+1]>=g[k]: r+=1
    return l,r
res={}
for T,K,M,skip,right_end in itertools.product((5,7,9,12),(1,2,3,5),(0,5,8),(0,3),(0,1)):
    ok=0
    for bt,i,g in L:
        cand=[]
        for k in range(i,200-skip):
            if abs(g[k])<=T:
                l,r=order_min(g,k)
                if (l>=K or k==i) and (r>=K or (right_end and k+r+1>=200)): cand.append(k)
        n=0; last=-999
        for k in cand:
            if k-last>M: n+=1
            last=k
        ok+=n==bt
    res[(T,K,M,skip,right_end)]=ok/len(L)
for k,v in sorted(res.items(),key=lambda kv:-kv[1])[:10]: print(k,"%.3f"%v)
