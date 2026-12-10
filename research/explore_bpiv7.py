import numpy as np, itertools
from hz_common import windows
from rules import X
from pairs_common import identified_pairs_px
L=[]
for w in windows():
    for d in identified_pairs_px(w):
        p=d["p"]; top=d["top"]; sg=1 if top else -1; i,j=d["i"],d["j"]; b=np.floor(d["body"])
        ly=b[i]+(b[j]-b[i])/(np.floor(X[j])-np.floor(X[i]))*(np.floor(X)-np.floor(X[i]))
        L.append((p["bounces"],i,j,sg*(b-ly)))
def order(g,k):
    n=len(g); l=0
    while k-l-1>=0 and g[k-l-1]>=g[k]: l+=1
    r=0
    while k+r+1<n and g[k+r+1]>=g[k]: r+=1
    return l,r
def count(g,i,j,Ta=7,Tb=10,Tb_after=10,K=3,M=10,Ta2=9,K2=20,jfree=False):
    cand=[]
    for k in range(i,200):
        tb=Tb if k<=j else Tb_after
        if -tb<=g[k]<=max(Ta,Ta2):
            l,r=order(g,k); l=999 if k==i else l
            if jfree and k==j: r=999
            m=min(l,r)
            if (g[k]<=Ta and m>=K) or (g[k]<=Ta2 and m>=K2): cand.append(k)
    n=0; last=-999
    for k in cand:
        if k-last>M: n+=1
        last=k
    return n
res={}
for Tb,Tba,jf in itertools.product((8,10,12,15),(0,1,2,3,5,10),(False,True)):
    res[(Tb,Tba,jf)]=np.mean([count(g,i,j,Tb=Tb,Tb_after=Tba,jfree=jf)==bt for bt,i,j,g in L])
for k,v in sorted(res.items(),key=lambda kv:-kv[1])[:10]: print(k,"%.3f"%v)
